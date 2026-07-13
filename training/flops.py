"""FLOP accounting: turns a per-rung FLOP budget into per-arm step counts.

This module is load-bearing: every arm at a given scale rung must burn the
same total training FLOPs, and byte-level arms see more sequence positions
per document, so token counts are NOT comparable — only FLOPs are.

FLOP model (documented here and in README "FLOP accounting")
=============================================================

Architecture: Llama-style decoder — RMSNorm, SwiGLU MLP (3 matrices), RoPE
(no learned positions), bias-free linears, multi-head attention.

Parameter counts per layer:
    attention:  4 * d_model^2                  (Wq, Wk, Wv, Wo)
    mlp:        3 * d_model * d_ff             (gate, up, down)
    norms:      2 * d_model                    (excluded from matmul FLOPs)
Plus: input embedding V*d (a lookup — no matmul FLOPs), final norm d,
lm_head V*d (a real matmul; counted even if weights were tied). V here is
the PADDED vocab (multiple of `pad_vocab_to`, default 128) — the rows the
trained model actually multiplies; only the byte arm changes (259 -> 384).

Exact per-position training FLOPs, sequence length s:
    N_matmul       = n_layers * (4 d^2 + 3 d d_ff) + V d        # lm_head incl.
    fwd_matmul     = 2 * N_matmul                               # mul+add
    fwd_attnscore  = n_layers * 4 * s * d                       # QK^T + AV
    train_exact(s) = 3 * (fwd_matmul + fwd_attnscore)
                   = 6 * N_matmul + 12 * n_layers * s * d

The factor 3 is forward + backward (backward ≈ 2x forward). The attention
term uses full (unmasked) sequence length s; causal masking would make the
average ~s/2, but we follow the standard convention (PaLM appendix B) and
count full s — consistently across all arms, so it cancels in comparisons
only if seq lengths match, which they don't (byte arms run longer s). Hence
budgets are always computed with train_exact, never 6ND.

6ND check: with N = N_matmul the approximation 6*N per position equals
train_exact minus the attention-score term, exactly. Tests assert this
identity and that the approximation stays within tolerance at short s.

Budget convention:
    D_ref  = tokens_per_param * N_backbone      (N_backbone = attn+mlp only,
                                                 identical across arms)
    budget = D_ref * train_exact(reference arm) # reference: bpe-32k @ its seq
The budget is stored explicitly in each scale config (configs/scales/*.yaml)
so runs are fully determined by their config; `--suggest-budgets` prints the
numbers that were pasted there.

CLI:
    python -m training.flops --grid            # per-run budget table (all arms)
    python -m training.flops --suggest-budgets # per-rung budgets for configs
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass


def padded_vocab(vocab_size: int, multiple: int = 128) -> int:
    """Embedding/lm_head rows the model actually allocates: padded up to a
    multiple of 128 for tensor-core-friendly matmuls. FLOP accounting uses
    THIS (the padded matmul is what runs), fertility/BPB use the true vocab."""
    return -(-vocab_size // multiple) * multiple


@dataclass(frozen=True)
class ModelDims:
    d_model: int
    n_layers: int
    n_heads: int
    d_ff: int
    vocab_size: int

    @classmethod
    def from_config(cls, cfg: dict) -> "ModelDims":
        m = cfg["model"]
        return cls(
            d_model=m["d_model"],
            n_layers=m["n_layers"],
            n_heads=m["n_heads"],
            d_ff=m["d_ff"],
            vocab_size=padded_vocab(
                cfg["segmenter"]["vocab_size"], cfg.get("pad_vocab_to", 128)
            ),
        )


@dataclass(frozen=True)
class ParamCounts:
    embedding: int
    attention: int   # all layers
    mlp: int         # all layers
    norms: int       # all layers + final norm
    lm_head: int
    total: int
    backbone: int    # attention + mlp — identical across arms at a rung
    matmul: int      # backbone + lm_head — the N in 6ND


def param_counts(dims: ModelDims) -> ParamCounts:
    d, L, ff, V = dims.d_model, dims.n_layers, dims.d_ff, dims.vocab_size
    attention = L * 4 * d * d
    mlp = L * 3 * d * ff
    norms = L * 2 * d + d
    embedding = V * d
    lm_head = V * d  # untied; if tied, params drop but logit FLOPs remain
    backbone = attention + mlp
    return ParamCounts(
        embedding=embedding,
        attention=attention,
        mlp=mlp,
        norms=norms,
        lm_head=lm_head,
        total=embedding + attention + mlp + norms + lm_head,
        backbone=backbone,
        matmul=backbone + lm_head,
    )


def train_flops_per_position_6nd(dims: ModelDims) -> float:
    """Standard 6ND approximation with N = matmul params (incl. lm_head)."""
    return 6.0 * param_counts(dims).matmul


def train_flops_per_position_exact(dims: ModelDims, seq_len: int) -> float:
    """Exact per-layer count: 6*N_matmul + 12*L*s*d (see module docstring)."""
    p = param_counts(dims)
    return 6.0 * p.matmul + 12.0 * dims.n_layers * seq_len * dims.d_model


def position_budget(total_flops: float, dims: ModelDims, seq_len: int) -> int:
    """How many training positions (tokens/bytes/patches) the budget buys."""
    return int(total_flops / train_flops_per_position_exact(dims, seq_len))


def step_budget(
    total_flops: float, dims: ModelDims, seq_len: int, batch_positions: int
) -> int:
    """Optimizer steps for the budget at a fixed global batch (in positions)."""
    return max(1, position_budget(total_flops, dims, seq_len) // batch_positions)


def suggest_budget(
    backbone_dims: ModelDims, ref_seq_len: int, tokens_per_param: float = 20.0
) -> float:
    """Chinchilla-style rung budget from the *reference arm* dims.

    `backbone_dims` must carry the reference arm's vocab (bpe-32k). D is set
    from backbone params only, so the budget is arm-independent by design.
    """
    p = param_counts(backbone_dims)
    d_ref = tokens_per_param * p.backbone
    return d_ref * train_flops_per_position_exact(backbone_dims, ref_seq_len)


# ---------------------------------------------------------------------------
# CLI: budget table over the configs/ run grid
# ---------------------------------------------------------------------------

def _fmt(x: float) -> str:
    return f"{x:.3e}"


def _grid_table(configs_dir: str) -> str:
    from pathlib import Path

    from training.config import load_run_config

    rows = []
    for run_file in sorted(Path(configs_dir, "runs").glob("*.yaml")):
        cfg = load_run_config(run_file)
        arm, scale = cfg["arm"], cfg["scale"]
        if cfg["segmenter"]["type"] == "patch":
            rows.append((scale, arm, None, cfg))
            continue
        dims = ModelDims.from_config(cfg)
        rows.append((scale, arm, dims, cfg))

    header = (
        f"{'scale':<6} {'arm':<14} {'params':>9} {'backbone':>9} "
        f"{'FLOPs/pos':>10} {'budget':>10} {'positions':>11} {'steps':>8}"
    )
    lines = [header, "-" * len(header)]
    for scale, arm, dims, cfg in rows:
        budget = float(cfg["flop_budget"])
        if dims is None:
            lines.append(
                f"{scale:<6} {arm:<14} {'—':>9} {'—':>9} {'—':>10} "
                f"{_fmt(budget):>10} {'pending':>11} {'—':>8}"
            )
            continue
        p = param_counts(dims)
        s = cfg["seq_len"]
        fpp = train_flops_per_position_exact(dims, s)
        pos = position_budget(budget, dims, s)
        steps = step_budget(budget, dims, s, cfg["batch_positions"])
        lines.append(
            f"{scale:<6} {arm:<14} {p.total/1e6:>8.1f}M {p.backbone/1e6:>8.1f}M "
            f"{_fmt(fpp):>10} {_fmt(budget):>10} {pos:>11,} {steps:>8,}"
        )
    return "\n".join(lines)


def _suggest_budgets(configs_dir: str) -> str:
    from pathlib import Path

    from training.config import load_yaml

    ref_arm = load_yaml(Path(configs_dir, "arms", "bpe-32k.yaml"))
    out = []
    for scale_file in sorted(Path(configs_dir, "scales").glob("*.yaml")):
        sc = load_yaml(scale_file)
        m = sc["model"]
        dims = ModelDims(
            d_model=m["d_model"], n_layers=m["n_layers"], n_heads=m["n_heads"],
            d_ff=m["d_ff"], vocab_size=ref_arm["segmenter"]["vocab_size"],
        )
        b = suggest_budget(dims, ref_arm["seq_len"])
        out.append(f"{scale_file.stem}: flop_budget: {b:.4e}")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--configs-dir", default="configs")
    ap.add_argument("--grid", action="store_true", help="print run-grid table")
    ap.add_argument("--suggest-budgets", action="store_true")
    args = ap.parse_args()
    if args.suggest_budgets:
        print(_suggest_budgets(args.configs_dir))
    if args.grid:
        print(_grid_table(args.configs_dir))


if __name__ == "__main__":
    main()
