"""Byte-level BPE segmenter (the `bpe-32k` and `bpe-256k` arms).

Uses HF `tokenizers` with a ByteLevel pre-tokenizer/decoder and the full
256-byte initial alphabet, which guarantees lossless roundtrip on arbitrary
Unicode (emoji, combining marks, mixed scripts) with no <unk>. No normalizer
is applied — NFC/NFKC would break decode(encode(s)) == s on combining marks.

Also runnable as a CLI to train a tokenizer from a corpus directory:

    python -m segmenters.bpe --corpus-dir corpora/sample \
        --vocab-size 32768 --out artifacts/segmenters/bpe-32k.json
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Iterator

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from segmenters.interface import SPECIAL_TOKENS, Segmenter


class BPESegmenter(Segmenter):
    name = "bpe"

    def __init__(self, tokenizer: Tokenizer):
        self._tok = tokenizer

    # -- construction --------------------------------------------------

    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int) -> "BPESegmenter":
        """Train byte-level BPE. `vocab_size` includes the 3 specials and
        the 256-byte alphabet."""
        tok = Tokenizer(models.BPE(unk_token=None))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(
            add_prefix_space=False, use_regex=True
        )
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=SPECIAL_TOKENS,  # ids 0,1,2 — added first
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        tok.train_from_iterator(texts, trainer=trainer)
        return cls(tok)

    @classmethod
    def load(cls, path: str | Path) -> "BPESegmenter":
        return cls(Tokenizer.from_file(str(path)))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(path))

    # -- Segmenter interface -------------------------------------------

    def encode(self, text: str) -> list[int]:
        # no post-processor is configured, so no specials are inserted
        return self._tok.encode(text).ids

    def decode(self, ids: list[int]) -> str:
        return self._tok.decode(ids, skip_special_tokens=True)

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()


def _iter_corpus_lines(corpus_dir: Path, max_bytes: int | None) -> Iterator[str]:
    """Yield lines from every *.txt in corpus_dir, up to max_bytes total."""
    seen = 0
    for f in sorted(corpus_dir.glob("*.txt")):
        with f.open(encoding="utf-8") as fh:
            for line in fh:
                yield line
                seen += len(line.encode("utf-8"))
                if max_bytes is not None and seen >= max_bytes:
                    return


def main() -> None:
    ap = argparse.ArgumentParser(description="Train a byte-level BPE segmenter")
    ap.add_argument("--corpus-dir", type=Path, required=True,
                    help="directory of {lang}.txt files (the training mix)")
    ap.add_argument("--vocab-size", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-bytes", type=int, default=None,
                    help="cap on total training bytes (for smoke tests)")
    ap.add_argument("--smoke-test", action="store_true",
                    help="equivalent to --max-bytes 1000000 --vocab-size 1024")
    args = ap.parse_args()

    if args.smoke_test:
        args.max_bytes = 1_000_000
        args.vocab_size = 1024

    seg = BPESegmenter.train(
        _iter_corpus_lines(args.corpus_dir, args.max_bytes), args.vocab_size
    )
    seg.save(args.out)
    print(f"trained vocab={seg.vocab_size} -> {args.out}")


if __name__ == "__main__":
    main()
