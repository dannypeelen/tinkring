# tokentax — compute-optimal segmentation per language

A controlled measurement harness for one primary question:

> **Given a fixed compute budget and a matched data mix, which segmentation
> scheme is compute-optimal for each language?**

Concretely: hold total training FLOPs constant and the training mix matched
across arms, vary only the segmentation scheme, and read off **quality-per-FLOP
per language** across a scaling ladder. Different languages may have different
compute-optimal segmentations — that is the result we are after, not a single
global winner.

A **secondary** question falls out of the same harness: *how much* of a
low-resource language's gap is the tokenization scheme versus plain data
scarcity? That decomposition is answered by the data-matched ablation
(["Ablations"](#ablations-125m-only)), which holds unique training bytes
constant and varies tokenization — the "tokenization tax with data held
constant" arm. The main grid, being FLOP-matched, answers the compute-optimal
question directly; the ablation isolates the tax.

## Experimental design (fixed)

- **Languages (6):** en, de, tr (agglutinative), fi (agglutinative),
  ta (abugida, high BPE fertility), zh (no whitespace, logographic).
- **Arms (5):**
  - `bpe-32k` — reference; standard 32k byte-level BPE, GPT-2 pre-tokenizer.
  - `bpe-32k-marks` — identical to `bpe-32k` but with the mark-aware
    pre-tokenizer (abugida syllables stay whole). Isolates the
    pre-tokenizer's share of the tax; see ["Pre-tokenizer"](#pre-tokenizer).
  - `bpe-256k` — large-vocab BPE, same pre-tokenizer as the reference.
  - `byte` — raw UTF-8, no merges.
  - `patch-entropy` — BLT-style entropy patching; **built last** (step 6).
- **Scales (3):** ~125M / ~350M / ~760M backbone-class, Llama-style decoder
  (RMSNorm, SwiGLU, RoPE). Scale rungs are defined by **backbone dims**
  (d_model, n_layers, d_ff); total params differ per arm because
  embedding/lm_head size follows the segmenter vocab.
- **Seeds:** 3 seeds per cell at 125M, 1 seed at 350M and 760M. Seed is part
  of the run filename (`{arm}_{scale}_s{seed}`). The across-seed spread at
  125M is the study's noise floor (see ["Analysis plan"](#analysis-plan)).
- **Compute matching:** all arms at a rung burn the same **total training
  FLOPs** (never matched token counts — byte arms see more positions per
  document). Budgets use `train_exact` with each arm's own seq_len and vocab.
- **Data matching:** same **byte count** per language in the training mix
  (`data.bytes_per_language`). Raw-byte-matched by default; cross-language
  comparisons additionally require the **byte-premium correction** below.
- **Context matching:** context is matched in **bytes, not positions** — see
  ["Context matching"](#context-matching).
- **Metric:** bits-per-byte (BPB), never per-token perplexity (incomparable
  across schemes). See ["Evaluation"](#evaluation). Fertility (units/byte) is
  logged per language for every arm as the mechanism variable.

## Byte premium

Same UTF-8 byte count is **not** the same content across scripts: for parallel
text, Tamil UTF-8 runs ~2–3× the bytes of English (3-byte code points for the
Tamil block vs 1 byte for ASCII). So a raw-byte-matched mix silently feeds
high-premium languages *less content* than English, which would confound any
cross-language reading of "quality per byte".

We measure the premium directly on **FLORES-200** (sentence-parallel, so every
language expresses the same content):

```
byte_premium[lang] = bytes[lang] / bytes[en]      # NFC-normalized devtest
python -m eval.byte_premium --write-config data/byte_premiums.yaml
```

[eval/byte_premium.py](eval/byte_premium.py) writes the premiums; the training
mix then allocates per-language byte budgets one of two ways, selected by
`data.byte_matching` in [configs/base.yaml](configs/base.yaml):

- `raw` (default) — exactly `bytes_per_language` for every language. Current
  behavior; identical file sizes; correct for **within-language**, across-arm
  comparisons (which is what the FLOP-matched grid needs per language).
- `premium_corrected` — `bytes_per_language × byte_premium[lang]`, so every
  language contributes the same *content*. **Required for any cross-language
  comparison** — otherwise Tamil's numbers reflect a smaller corpus, not a
  worse segmentation. Consumed by [data/download.py](data/download.py).

Report content-adjusted data quantities (raw bytes ÷ premium) whenever a claim
compares one language to another. Placeholder premiums are 1.0 until the
measurement runs on the full-study corpus in milestone 3.

## Context matching

Sequence length is matched in **bytes, not positions**. The byte arm's
`seq_len` is ~4× the reference arm's (8192 vs 2048), derived from measured
fertility: the byte-balanced sample runs ~3.98 UTF-8 bytes per bpe-32k token
(18 MB / 4.52 M tokens over the six languages), so 8192 bytes ≈ the same span
of source text as 2048 bpe-32k tokens. Matching positions instead would give
the byte arm a ~4× shorter context in content terms and confound the
comparison.

Consequence: the byte (and patch) arms pay more **attention FLOPs per
position** because attention scales with `s`. This does *not* need a
correction — budgets are computed with `train_exact` using each arm's own
seq_len (["FLOP accounting"](#flop-accounting)), so the longer context is
already charged; the byte arm simply buys fewer positions for the same rung
budget. A single **positions-matched ablation** at 125M
(`ablations/byte_125m_posmatched`, seq_len 2048) quantifies how much of the
byte-vs-bpe gap is this context-window confound rather than tokenization.

## FLOP accounting

Defined and tested in [training/flops.py](training/flops.py). Per position,
sequence length `s`:

```
N_matmul       = n_layers*(4·d² + 3·d·d_ff) + V·d      (lm_head included)
train_exact(s) = 6·N_matmul + 12·n_layers·s·d          (fwd + 2× bwd; full-s
                                                        attention convention)
```

The standard `6N` approximation equals `train_exact` minus the
attention-score term (an exact identity, asserted in tests). All budgets use
`train_exact` with each arm's own seq_len and vocab. `V` is the **padded**
vocab (rounded up to `pad_vocab_to`, default 128 — the rows the model
actually multiplies); fertility and BPB always use the true vocab.

Rung budgets (stored explicitly in `configs/scales/*.yaml`):

```
D_ref  = 20 × backbone_params            (arm-independent by construction)
budget = D_ref × train_exact(bpe-32k arm @ seq 2048)
```

Because `D_ref` is set from **backbone** params only, the rung budget is
identical for every arm — adding `bpe-32k-marks` (or any arm) does not change
it. Per-arm step counts: `python -m training.flops --grid` (one row per run,
so the three 125M seeds share a cell). Regenerate budgets after dim changes:
`python -m training.flops --suggest-budgets`.

## Segmenter contract

All arms implement [segmenters/interface.py](segmenters/interface.py):
`encode / decode / vocab_size / fertility`, ids 0/1/2 reserved for
PAD/BOS/EOS in every scheme, and `decode(encode(s)) == s` for **every**
Python string (emoji, combining marks, mixed script — enforced in
[tests/test_segmenters.py](tests/test_segmenters.py)). BPE arms are
byte-level (full 256-byte initial alphabet, no normalizer) so losslessness
holds regardless of training data.

### Pre-tokenizer

The standard GPT-2 split regex matches words with `\p{L}+`, which **excludes
combining marks** — abugida scripts are fragmented at every vowel sign
*before* BPE runs, so no vocab size can give Tamil whole-syllable tokens.
Measured on the byte-balanced sample: Tamil gets 2.1% of a 32k vocab and
fertility 0.276 under `gpt2`, vs **0.106** under the mark-aware `marks`
preset (other languages within ~1%).

This is a real axis of the study, not a caveat: `bpe-32k` keeps `gpt2` (the
tax of standard practice) and `bpe-32k-marks` is the otherwise-identical arm
with `pretokenizer: marks`, so their difference is exactly the
pre-tokenizer's contribution. The `pretokenizer:` field selects the preset
(`gpt2` | `marks` | `marks-digits`, see [segmenters/bpe.py](segmenters/bpe.py));
changing it on any other arm redefines that arm and must be recorded in its
run config.

## Ablations (125M only)

Extra controls run at the small rung, in [configs/ablations/](configs/ablations/),
outside the FLOP-matched main grid:

- **Data-matched** (`{arm}_125m_datamatched`): stop by **unique training bytes**
  seen, not FLOPs — every arm sees the same `data_matched_bytes`, so arm
  differences are the tokenization tax *with data held constant*. This is the
  secondary question's load-bearing arm.
- **Positions-matched** (`byte_125m_posmatched`): the byte arm at seq_len 2048
  (bpe-32k's positions) instead of 8192 (bpe-32k's byte context), to separate
  the tokenization effect from the context-window confound.

## Evaluation

Primary, load-bearing:

- **BPB on FLORES-200 devtest**, per language — parallel across languages, so
  content-comparable (apply the byte-premium correction for cross-language
  claims).
- **BPB on heldout web text**, per language — same source distribution as
  training, disjoint from it.

Both are reported per arm per scale, normalized to training FLOPs.

Secondary, reported-but-not-load-bearing:

- **SIB-200** topic classification (FLORES-derived, parallel across all six
  languages, cheap) — a small-model-friendly per-language accuracy signal.
- **Belebele** reading comprehension — **near chance below ~1B params**, so
  demoted from a primary metric to a sanity number; do not draw conclusions
  from it at these scales.

## Configs

Plain YAML with an `include:` merge chain (base → scale → arm → run file;
later wins). One file per run in `configs/runs/`; every run is fully
determined by its config + seed. Ablation runs live in `configs/ablations/`.
Loader: [training/config.py](training/config.py) (include paths are relative
to the directory holding `base.yaml`).

## Setup

```bash
python3.12 -m venv --system-site-packages .venv   # reuse system CUDA torch
.venv/bin/pip install -r tokentax/requirements.txt
cd tokentax && ../.venv/bin/python -m pytest tests/ -q
```

## Reproduce milestone 1 (segmenters + FLOP accounting)

```bash
# 1. sample corpus: exactly 3,000,000 bytes per language (Wikipedia preset)
python -m data.download --out-dir corpora/sample --bytes-per-language 3000000

# 2. train the reference tokenizer on the multilingual mix
python -m segmenters.bpe --corpus-dir corpora/sample \
    --vocab-size 32768 --out artifacts/segmenters/bpe-32k.json

# 3. fertility per language, byte vs bpe-32k
python -m eval.fertility --corpus-dir corpora/sample \
    --segmenter byte --segmenter bpe-32k=artifacts/segmenters/bpe-32k.json

# 4. FLOP budget table over the run grid
python -m training.flops --grid
```

Full-study corpora use the `fineweb2` preset (FineWeb-2; FineWeb for
English) with `--bytes-per-language 2000000000` — the final BPE tokenizers
must be retrained on that mix, not the 3 MB sample.

## Analysis plan

Report **BPB deltas** relative to the `bpe-32k` reference, per language per
scale, with the **across-seed std from the 125M rung as the noise floor**: a
delta at 350M/760M (single-seed) is only meaningful if it exceeds that floor.
The FLOP-matched grid gives the compute-optimal-segmentation answer per
language; the data-matched ablation splits any gap into tokenization tax vs
data scarcity. Fertility and byte-premium tables accompany every BPB claim so
readers can convert between raw-byte, content-adjusted, and per-FLOP views.

## Status / build order

1. ✅ Segmenter interface + BPE + byte arms, roundtrip tests
2. ✅ FLOP accounting (6ND + exact per-layer, identity-tested), rung budgets
3. ⬜ Data pipeline: dedup/filter, corpus stats, `--dry-run` (10 MB/lang);
   **byte-premium measurement** (FLORES-200) lands here, and `download.py`
   honors `data.byte_matching`
4. ⬜ Training loop (torchrun/FSDP), 10M-param smoke config
5. ⬜ Eval (BPB on FLORES-200 + heldout primary; SIB-200 + Belebele
   secondary) + analysis/plots
6. ⬜ patch-entropy arm (entropy LM + patching; FLOP model finalized then)

Training runs are launched by the operator, not by scripts in this repo;
step 4 will print the exact `torchrun` commands per run config.
