"""Byte premium per language from FLORES-200 parallel text.

Same UTF-8 byte count is not the same content across scripts: FLORES-200 is
sentence-parallel (every language expresses the same 1012 devtest sentences),
so summing NFC-normalized UTF-8 bytes per language and dividing by English
gives the content-adjusted byte cost of each script:

    byte_premium[lang] = bytes[lang] / bytes[en]

A premium of 2.4 for Tamil means a raw-byte-matched mix feeds Tamil ~2.4x
less *content* than English. data/download.py multiplies each language's byte
budget by this premium when data.byte_matching = premium_corrected, so every
language contributes the same content; cross-language BPB/quality comparisons
require the correction (README "Byte premium").

    python -m eval.byte_premium                      # print the table
    python -m eval.byte_premium --write-config data/byte_premiums.yaml
"""

from __future__ import annotations

import argparse
import unicodedata
from pathlib import Path

# our lang code -> FLORES-200 code (script-tagged). zh uses Simplified Han.
FLORES_CODES: dict[str, str] = {
    "en": "eng_Latn",
    "de": "deu_Latn",
    "tr": "tur_Latn",
    "fi": "fin_Latn",
    "ta": "tam_Taml",
    "zh": "zho_Hans",
}


def premiums_from_byte_counts(byte_counts: dict[str, int]) -> dict[str, float]:
    """Normalize per-language byte totals to English (== 1.0). Pure; the CLI
    feeds it FLORES sums, tests feed it hand values."""
    ref = byte_counts["en"]
    if ref <= 0:
        raise ValueError("reference language 'en' has zero bytes")
    return {lang: n / ref for lang, n in byte_counts.items()}


def _flores_byte_counts(langs: list[str], split: str) -> dict[str, int]:
    """Sum NFC-normalized UTF-8 bytes of every FLORES-200 sentence per lang."""
    from datasets import load_dataset

    counts: dict[str, int] = {}
    for lang in langs:
        ds = load_dataset("facebook/flores", FLORES_CODES[lang], split=split)
        total = 0
        for row in ds:
            text = unicodedata.normalize("NFC", row["sentence"])
            total += len(text.encode("utf-8"))
        counts[lang] = total
    return counts


def _render_table(byte_counts: dict[str, int], premiums: dict[str, float]) -> str:
    lines = ["| lang | bytes | premium (vs en) |", "|---|---|---|"]
    for lang in byte_counts:
        lines.append(f"| {lang} | {byte_counts[lang]:,} | {premiums[lang]:.4f} |")
    return "\n".join(lines)


def _write_config(premiums: dict[str, float], path: Path) -> None:
    body = "\n".join(f"  {lang}: {p:.4f}" for lang, p in premiums.items())
    path.write_text(
        "# Byte premium per language (bytes[lang] / bytes[en]) on NFC-normalized\n"
        "# FLORES-200 devtest. Regenerate: python -m eval.byte_premium "
        "--write-config " + str(path) + "\n"
        "byte_premium:\n" + body + "\n",
        encoding="utf-8",
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="FLORES-200 byte premium per language")
    ap.add_argument("--languages", nargs="+", default=list(FLORES_CODES))
    ap.add_argument("--split", default="devtest")
    ap.add_argument("--write-config", type=Path, default=None,
                    help="also write premiums as YAML for data/download.py")
    args = ap.parse_args()

    if "en" not in args.languages:
        ap.error("English ('en') is the premium reference and must be included")

    byte_counts = _flores_byte_counts(args.languages, args.split)
    premiums = premiums_from_byte_counts(byte_counts)
    print(_render_table(byte_counts, premiums))
    if args.write_config:
        _write_config(premiums, args.write_config)
        print(f"\nwrote {args.write_config}")


if __name__ == "__main__":
    main()
