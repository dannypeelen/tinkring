"""Streaming corpus download with an exact per-language BYTE budget.

The data control of the study: every language contributes the same number of
UTF-8 bytes to the training mix (token counts are scheme-dependent; byte
counts are not). Documents are streamed until the budget is reached; the
last document is trimmed at a character boundary and the file padded with
newlines so every {lang}.txt is byte-for-byte the same size.

    python -m data.download --out-dir corpora/sample --bytes-per-language 3000000
    python -m data.download --smoke-test          # 1 MB/lang into corpora/smoke
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

# preset -> lang -> (hf dataset, hf config). `wikipedia` is ungated and fast
# to stream — used for smoke tests and the milestone-1 fertility sample.
# `fineweb2` is the intended full-study source (FineWeb for English, since
# FineWeb-2 covers everything but English).
SOURCE_PRESETS: dict[str, dict[str, tuple[str, str]]] = {
    "wikipedia": {
        lang: ("wikimedia/wikipedia", f"20231101.{lang}")
        for lang in ["en", "de", "tr", "fi", "ta", "zh"]
    },
    "fineweb2": {
        "en": ("HuggingFaceFW/fineweb", "sample-10BT"),
        "de": ("HuggingFaceFW/fineweb-2", "deu_Latn"),
        "tr": ("HuggingFaceFW/fineweb-2", "tur_Latn"),
        "fi": ("HuggingFaceFW/fineweb-2", "fin_Latn"),
        "ta": ("HuggingFaceFW/fineweb-2", "tam_Taml"),
        "zh": ("HuggingFaceFW/fineweb-2", "cmn_Hani"),
    },
}

DOC_SEPARATOR = "\n\n"


def _trim_to_bytes(text: str, n_bytes: int) -> str:
    """Longest prefix of `text` whose UTF-8 encoding is <= n_bytes."""
    raw = text.encode("utf-8")[:n_bytes]
    return raw.decode("utf-8", errors="ignore")


def download_language(
    lang: str, byte_budget: int, out_path: Path, preset: str = "wikipedia"
) -> int:
    """Stream one language into out_path until exactly byte_budget bytes."""
    from datasets import load_dataset

    dataset, config = SOURCE_PRESETS[preset][lang]
    ds = load_dataset(dataset, config, split="train", streaming=True)

    written = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for doc in ds:
            text = doc["text"].strip()
            if not text:
                continue
            chunk = text + DOC_SEPARATOR
            remaining = byte_budget - written
            n = len(chunk.encode("utf-8"))
            if n > remaining:
                chunk = _trim_to_bytes(chunk, remaining)
                n = len(chunk.encode("utf-8"))
            fh.write(chunk)
            written += n
            if written >= byte_budget - 4:  # <=3 bytes short after char trim
                fh.write("\n" * (byte_budget - written))
                written = byte_budget
                break
    # drop streaming iterators before interpreter exit: fsspec/pyarrow worker
    # threads otherwise abort at shutdown on this datasets version
    del ds
    gc.collect()
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description="Per-language byte-budgeted download")
    ap.add_argument("--out-dir", type=Path, default=Path("corpora/train"))
    ap.add_argument("--bytes-per-language", type=int, default=2_000_000_000)
    ap.add_argument("--languages", nargs="+",
                    default=["en", "de", "tr", "fi", "ta", "zh"])
    ap.add_argument("--preset", choices=SOURCE_PRESETS, default="wikipedia")
    ap.add_argument("--smoke-test", action="store_true",
                    help="1 MB per language into corpora/smoke")
    args = ap.parse_args()

    if args.smoke_test:
        args.bytes_per_language = 1_000_000
        args.out_dir = Path("corpora/smoke")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for lang in args.languages:
        out = args.out_dir / f"{lang}.txt"
        n = download_language(lang, args.bytes_per_language, out, args.preset)
        print(f"{lang}: {n:,} bytes -> {out}")


if __name__ == "__main__":
    main()
