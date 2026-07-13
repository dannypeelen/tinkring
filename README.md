# tokentax — isolating the tokenization tax in low-resource languages

A controlled measurement harness that separates how much of LLM
underperformance on low-resource languages is caused by **tokenization**
versus **data scarcity**. Data is held constant (matched bytes per
language); only the segmentation scheme varies, across a scaling ladder,
reporting **quality-per-FLOP per language**.

## Experimental design (fixed)

- **Languages (6):** en, de, tr (agglutinative), fi (agglutinative),
  ta (abugida, high BPE fertility), zh (no whitespace, logographic).
- **Arms (4):** `bpe-32k`, `bpe-256k`, `byte` (raw UTF-8), `patch-entropy`
  (BLT-style entropy patching; built last).
- **Scales (3):** ~125M / ~350M / ~760M backbone-class, Llama-style decoder
  (RMSNorm, SwiGLU, RoPE). Scale rungs are defined by **backbone dims**
  (d_model, n_layers, d_ff); total params differ per arm because
  embedding/lm_head size follows the segmenter vocab.
- **Matching:** all arms at a rung burn the same **total training FLOPs**
  (never matched token counts — byte arms see more positions per document).
- **Data:** same **byte count** per language in the training mix
  (`data.bytes_per_language` in `configs/base.yaml`). NFC normalization and
  whitespace-artifact collapsing happen at corpus-write time in
  [data/download.py](data/download.py) — never inside segmenters, whose
  lossless-roundtrip contract forbids it. BPB denominators are bytes of the
  normalized corpus, identical treatment for every language and arm.
- **Metric:** bits-per-byte (BPB) per language per arm per scale — never
  per-token perplexity, which is incomparable across schemes. Plus Belebele
  accuracy, all normalized to training FLOPs. Fertility (units/byte) is
  logged per language for every arm as the mechanism variable.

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

Per-arm step counts: `python -m training.flops --grid`.
Regenerate budgets after dim changes: `python -m training.flops --suggest-budgets`.

## Segmenter contract

All arms implement [segmenters/interface.py](segmenters/interface.py):
`encode / decode / vocab_size / fertility`, ids 0/1/2 reserved for
PAD/BOS/EOS in every scheme, and `decode(encode(s)) == s` for **every**
Python string (emoji, combining marks, mixed script — enforced in
[tests/test_segmenters.py](tests/test_segmenters.py)). BPE arms are
byte-level (full 256-byte initial alphabet, no normalizer) so losslessness
holds regardless of training data.

### Pre-tokenizer caveat (measured, load-bearing)

The standard GPT-2 split regex matches words with `\p{L}+`, which **excludes
combining marks** — abugida scripts are fragmented at every vowel sign
*before* BPE runs, so no vocab size can give Tamil whole-syllable tokens.
Measured on the byte-balanced sample: Tamil gets 2.1% of a 32k vocab and
fertility 0.276 under `gpt2`, vs **0.106** under the mark-aware `marks`
preset (other languages within ~1%). The `pretokenizer:` field in the bpe
arm configs selects the preset (`gpt2` | `marks` | `marks-digits`, see
[segmenters/bpe.py](segmenters/bpe.py)); the reference arms keep `gpt2`
because the study measures the tax of standard practice. Any change here
redefines the arm and must be recorded in the run configs.

## Configs

Plain YAML with an `include:` merge chain (base → scale → arm → run file;
later wins). One file per run in `configs/runs/`; every run is fully
determined by its config + seed. Loader: [training/config.py](training/config.py).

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

# 4. FLOP budget table for the 3×4 grid
python -m training.flops --grid
```

Full-study corpora use the `fineweb2` preset (FineWeb-2; FineWeb for
English) with `--bytes-per-language 2000000000` — the final BPE tokenizers
must be retrained on that mix, not the 3 MB sample.

## Status / build order

1. ✅ Segmenter interface + BPE + byte arms, roundtrip tests
2. ✅ FLOP accounting (6ND + exact per-layer, identity-tested), rung budgets
3. ⬜ Data pipeline: dedup/filter, corpus stats, `--dry-run` (10 MB/lang)
4. ⬜ Training loop (torchrun/FSDP), 10M-param smoke config
5. ⬜ Eval (BPB on FLORES-200 + heldout, Belebele) + analysis/plots
6. ⬜ patch-entropy arm (entropy LM + patching; FLOP model finalized then)

Training runs are launched by the operator, not by scripts in this repo;
step 4 will print the exact `torchrun` commands per run config.
