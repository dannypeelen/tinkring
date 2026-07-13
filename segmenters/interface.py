"""Common segmenter interface for all arms of the study.

A Segmenter maps text to a sequence of integer ids and back. Every arm
(bpe-32k, bpe-256k, byte, patch-entropy) implements this interface so that
the data pipeline, training loop, and evaluation are scheme-agnostic.

Conventions (shared across all schemes):

- ids 0, 1, 2 are reserved for PAD, BOS, EOS in every scheme, so the
  training loop never needs scheme-specific special-token handling.
- ``encode()`` returns content ids only — no BOS/EOS. Callers add specials.
- ``decode(encode(s)) == s`` must hold exactly for every Python str ``s``
  (losslessness is a hard requirement; see tests/test_segmenters.py).
- ``fertility(text)`` = units per UTF-8 byte, where a "unit" is whatever the
  scheme emits (token, byte, patch). This is the mechanism variable of the
  study: bits-per-byte differences between arms should be explainable by
  per-language fertility differences.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
NUM_SPECIALS = 3
SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>"]


class Segmenter(ABC):
    """Text <-> integer-id codec with a fixed vocabulary."""

    #: short scheme name used in configs and filenames, e.g. "bpe", "byte"
    name: ClassVar[str]

    @abstractmethod
    def encode(self, text: str) -> list[int]:
        """Encode text into content ids (no BOS/EOS)."""

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        """Batch encode. Subclasses override where the backend can
        parallelize (HF tokenizers releases the GIL across a batch)."""
        return [self.encode(t) for t in texts]

    @abstractmethod
    def decode(self, ids: list[int]) -> str:
        """Invert encode(). Special ids (PAD/BOS/EOS) are skipped."""

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        """Total vocabulary size including the 3 reserved specials."""

    def fertility(self, text: str) -> float:
        """Units emitted per UTF-8 byte of input (0.0 for empty text)."""
        n_bytes = len(text.encode("utf-8"))
        if n_bytes == 0:
            return 0.0
        return len(self.encode(text)) / n_bytes

    @abstractmethod
    def save(self, path: str | Path) -> None:
        """Persist to a single file so a run is reproducible from configs."""

    @classmethod
    @abstractmethod
    def load(cls, path: str | Path) -> "Segmenter":
        """Restore a segmenter saved with save()."""


def load_segmenter(spec: dict) -> Segmenter:
    """Instantiate a segmenter from a config dict.

    ``spec`` is the ``segmenter:`` section of a run config, e.g.
    ``{"type": "bpe", "path": "artifacts/segmenters/bpe-32k.json"}`` or
    ``{"type": "byte"}``.
    """
    kind = spec["type"]
    if kind == "byte":
        from segmenters.byte import ByteSegmenter

        return ByteSegmenter()
    if kind == "bpe":
        from segmenters.bpe import BPESegmenter

        return BPESegmenter.load(spec["path"])
    if kind == "patch":
        raise NotImplementedError(
            "patch-entropy segmenter is built last (build-order step 6)"
        )
    raise ValueError(f"unknown segmenter type: {kind!r}")
