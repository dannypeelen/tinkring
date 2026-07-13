# tokentax — compute-optimal segmentation per language

A controlled measurement harness for one primary question:

> **Given a fixed compute budget and a matched data mix, which segmentation
> scheme is compute-optimal for each language?**

Hold total training FLOPs constant and the data mix matched across arms, vary
only the segmentation scheme, and read off **quality-per-FLOP per language**
across a scaling ladder. Different languages may have different compute-optimal
segmentations — that is the result, not a single global winner.

A **secondary** question falls out of the same harness: how much of a
low-resource language's gap is tokenization versus plain data scarcity? The
[data-matched ablation](#ablations-125m-only) answers it by holding unique
training bytes constant while varying tokenization — the tokenization tax with
data held fixed.

## Design

- **Languages (6):** en, de, tr (agglutinative), fi (agglutinative),
  ta (abugida, high BPE fertility), zh (no whitespace, logographic).
- **Arms (5):**
  - `bpe-32k` — reference; standard 32k byte-level BPE, GPT-2 pre-tokenizer.
  - `bpe-32k-marks` — identical but mark-aware pre-tokenizer (abugida syllables
    stay whole); isolates the [pre-tokenizer's](#segmenters--the-pre-tokenizer-arm) share of the tax.
  - `bpe-256k` — large-vocab BPE, same pre-tokenizer as the reference.
  - `byte` — raw UTF-8, no merges.
  - `patch-entropy` — BLT-style entropy patching; **built last** (step 6).
- **Scales (3):** ~125M / ~350M / ~760M backbone-class, Llama-style decoder
  (RMSNorm, SwiGLU, RoPE). Rungs are defined by **backbone dims**; total params
  differ per arm because embedding/lm_head follows the segmenter vocab.
- **Seeds:** 3 per cell at 125M, 1 at 350M and 760M. Seed is part of the run
  filename (`{arm}_{scale}_s{seed}`); the across-seed spread at 125M is the
  study's noise floor.
- **Metric:** bits-per-byte (BPB), never per-token perplexity (incomparable
  across schemes). Fertility (units/byte) is logged per language per arm as the
  mechanism variable.

## Matching (the three controls)

**Compute** — every arm at a rung burns the same total training FLOPs (never
matched token counts; byte arms see more positions per document). Per position
at sequence length `s`:

```
N_matmul       = n_layers*(4·d² + 3·d·d_ff) + V·d      (lm_head included)
train_exact(s) = 6·N_matmul + 12·n_layers·s·d          (fwd + 2× bwd)
```

Budgets use `train_exact` with each arm's own seq_len and vocab (`V` is the
**padded** vocab, multiple of `pad_vocab_to`=128; fertility/BPB use the true
vocab). Rung budget `= 20 × backbone_params × train_exact(bpe-32k @ 2048)`;
because it is set from **backbone** params only, it is arm-independent — adding
an arm never changes it. Defined and tested in
[training/flops.py](training/flops.py); per-arm steps: `python -m training.flops --grid`.

**Data** — same **byte count** per language (`data.bytes_per_language`). But
equal bytes ≠ equal content: Tamil UTF-8 runs ~2–3× English bytes for parallel
text, so a raw-byte-matched mix under-feeds high-premium languages. `raw`
matching (default) is correct for within-language, across-arm comparisons;
**cross-language** comparisons require the byte-premium correction. Premiums are
measured on FLORES-200 parallel text (`byte_premium[lang] = bytes[lang]/bytes[en]`,
NFC-normalized) by [eval/byte_premium.py](eval/byte_premium.py) and applied via
`data.byte_matching: premium_corrected` (see [configs/base.yaml](configs/base.yaml)).
Placeholders are 1.0 until measured on the full corpus in milestone 3.

**Context** — matched in **bytes, not positions**. The byte arm's `seq_len` is
8192 (~4× the reference's 2048), from the measured ~3.98 UTF-8 bytes per bpe-32k
token on the sample mix — so it sees the same span of source text, not the same
position count. The longer sequence costs more attention FLOPs, but `train_exact`
already charges each arm's own seq_len, so it needs no correction (the byte arm
just buys fewer positions per rung).

## Segmenters & the pre-tokenizer arm

All arms implement [segmenters/interface.py](segmenters/interface.py)
(`encode / decode / vocab_size / fertility`, ids 0/1/2 = PAD/BOS/EOS) with
`decode(encode(s)) == s` for **every** Python string — enforced in
[tests/test_segmenters.py](tests/test_segmenters.py). BPE arms are byte-level
(full 256-byte alphabet, no normalizer) so losslessness holds regardless of data.

The GPT-2 split regex matches words with `\p{L}+`, which **excludes combining
marks**: abugida scripts fragment at every vowel sign *before* BPE runs, so no
vocab size gives Tamil whole-syllable tokens. On the sample, Tamil gets 2.1% of
a 32k vocab and fertility 0.276 under `gpt2` vs **0.106** under the mark-aware
`marks` preset (other languages within ~1%). This is a study axis, not a caveat:
`bpe-32k` keeps `gpt2` (the tax of standard practice) and `bpe-32k-marks` is
otherwise identical with `pretokenizer: marks`, so their difference is exactly
the pre-tokenizer's contribution. See [segmenters/bpe.py](segmenters/bpe.py).

## Ablations (125M only)

Extra controls in [configs/ablations/](configs/ablations/), outside the
FLOP-matched grid:

- **Data-matched** (`{arm}_125m_datamatched`) — stop by unique training bytes,
  not FLOPs; every arm sees the same `data_matched_bytes`, so differences are
  the tokenization tax with data held constant (the secondary question).
- **Positions-matched** (`byte_125m_posmatched`) — byte arm at seq_len 2048
  instead of 8192, to separate tokenization from the context-window confound.

## Evaluation

Primary (load-bearing), per language per arm per scale, normalized to FLOPs:
- **BPB on FLORES-200 devtest** — parallel, content-comparable (apply the
  byte-premium correction for cross-language claims).
- **BPB on heldout web text** — training distribution, disjoint from training.

Secondary (reported, not load-bearing): **SIB-200** topic classification (cheap,
parallel, small-model-friendly); **Belebele** RC — near chance below ~1B params,
kept only as a sanity number.

## Analysis plan

Report **BPB deltas vs the `bpe-32k` reference**, per language per scale, with
the **across-seed std from the 125M rung as the noise floor**: a delta at
350M/760M (single-seed) is meaningful only if it exceeds that floor. The grid
answers compute-optimal segmentation per language; the data-matched ablation
splits any gap into tokenization tax vs data scarcity. Fertility and byte-premium
tables accompany every BPB claim.

## Configs & setup

Plain YAML with an `include:` merge chain (base → scale → arm → run; later
wins). One file per run in `configs/runs/`, ablations in `configs/ablations/`;
every run is fully determined by its config + seed. Loader:
[training/config.py](training/config.py) (includes are relative to the dir
holding `base.yaml`).

```bash
python3.12 -m venv --system-site-packages .venv   # reuse system CUDA torch
.venv/bin/pip install -r tokentax/requirements.txt
cd tokentax && ../.venv/bin/python -m pytest tests/ -q
```

Reproduce milestone 1 (segmenters + FLOP accounting):

```bash
# sample corpus: 3,000,000 bytes per language (Wikipedia preset)
python -m data.download --out-dir corpora/sample --bytes-per-language 3000000
# reference tokenizer on the multilingual mix
python -m segmenters.bpe --corpus-dir corpora/sample \
    --vocab-size 32768 --out artifacts/segmenters/bpe-32k.json
# per-language fertility, byte vs bpe-32k
python -m eval.fertility --corpus-dir corpora/sample \
    --segmenter byte --segmenter bpe-32k=artifacts/segmenters/bpe-32k.json
# FLOP budget table over the run grid
python -m training.flops --grid
```

Full-study corpora use the `fineweb2` preset with `--bytes-per-language
2000000000`; the final BPE tokenizers must be retrained on that mix.

## Status / build order

1. ✅ Segmenter interface + BPE + byte arms, roundtrip tests
2. ✅ FLOP accounting (6ND + exact per-layer, identity-tested), rung budgets
3. ⬜ Data pipeline: dedup/filter, corpus stats, `--dry-run`; **byte-premium
   measurement** (FLORES-200) lands here, `download.py` honors `data.byte_matching`
4. ⬜ Training loop (torchrun/FSDP), 10M-param smoke config
5. ⬜ Eval (BPB on FLORES-200 + heldout primary; SIB-200 + Belebele secondary) + plots
6. ⬜ patch-entropy arm (entropy LM + patching; FLOP model finalized then)

Training runs are launched by the operator; step 4 prints the exact `torchrun`
commands per run config.
