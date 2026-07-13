"""Raw UTF-8 byte segmenter (the `byte` arm).

Each UTF-8 byte b maps to id b + NUM_SPECIALS, so ids 0..2 stay reserved for
PAD/BOS/EOS and the vocabulary is exactly 259. Fertility is 1.0 for every
input by construction — this arm is the fertility baseline the other arms
are measured against.
"""

from __future__ import annotations

import json
from pathlib import Path

from segmenters.interface import NUM_SPECIALS, Segmenter


class ByteSegmenter(Segmenter):
    name = "byte"

    _VOCAB_SIZE = 256 + NUM_SPECIALS

    def encode(self, text: str) -> list[int]:
        return [b + NUM_SPECIALS for b in text.encode("utf-8")]

    def decode(self, ids: list[int]) -> str:
        raw = bytearray()
        for i in ids:
            if i < NUM_SPECIALS:
                continue  # PAD/BOS/EOS
            if i >= self._VOCAB_SIZE:
                raise ValueError(f"id {i} out of range for byte vocab")
            raw.append(i - NUM_SPECIALS)
        return raw.decode("utf-8")

    @property
    def vocab_size(self) -> int:
        return self._VOCAB_SIZE

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"type": "byte"}))

    @classmethod
    def load(cls, path: str | Path) -> "ByteSegmenter":
        spec = json.loads(Path(path).read_text())
        if spec.get("type") != "byte":
            raise ValueError(f"{path} is not a byte segmenter spec")
        return cls()
