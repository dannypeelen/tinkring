"""Per-language fertility (units per UTF-8 byte) for one or more segmenters.

Fertility is the mechanism variable of the study: an arm that needs more
units per byte in Tamil than in English spends proportionally more sequence
positions — and therefore FLOPs — to model the same content.

    python -m eval.fertility --corpus-dir corpora/sample \
        --segmenter byte --segmenter bpe=artifacts/segmenters/bpe-32k.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from segmenters.interface import Segmenter


def measure_file(seg: Segmenter, path: Path, max_bytes: int | None = None) -> dict:
    text = path.read_text(encoding="utf-8")
    if max_bytes is not None:
        raw = text.encode("utf-8")[:max_bytes]
        text = raw.decode("utf-8", errors="ignore")
    n_bytes = len(text.encode("utf-8"))
    n_units = len(seg.encode(text))
    return {
        "bytes": n_bytes,
        "units": n_units,
        "fertility": n_units / n_bytes if n_bytes else 0.0,
        "bytes_per_unit": n_bytes / n_units if n_units else 0.0,
    }


def _load(spec: str) -> tuple[str, Segmenter]:
    """Parse a --segmenter spec: 'byte' or 'name=path/to/tokenizer.json'."""
    if spec == "byte":
        from segmenters.byte import ByteSegmenter

        return "byte", ByteSegmenter()
    name, _, path = spec.partition("=")
    if not path:
        name, path = Path(spec).stem, spec
    from segmenters.bpe import BPESegmenter

    return name, BPESegmenter.load(path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Per-language fertility table")
    ap.add_argument("--corpus-dir", type=Path, required=True,
                    help="directory of {lang}.txt files")
    ap.add_argument("--segmenter", action="append", required=True,
                    help="'byte' or 'name=path.json' (repeatable)")
    ap.add_argument("--max-bytes", type=int, default=None,
                    help="cap bytes measured per language")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    segs = [_load(s) for s in args.segmenter]
    langs = sorted(p.stem for p in args.corpus_dir.glob("*.txt"))

    results: dict[str, dict[str, dict]] = {}
    for lang in langs:
        path = args.corpus_dir / f"{lang}.txt"
        results[lang] = {
            name: measure_file(seg, path, args.max_bytes) for name, seg in segs
        }

    names = [n for n, _ in segs]
    header = f"| lang | " + " | ".join(
        f"{n} fert. | {n} B/unit" for n in names
    ) + " |"
    sep = "|" + "---|" * (1 + 2 * len(names))
    print(header)
    print(sep)
    for lang in langs:
        cells = []
        for n in names:
            r = results[lang][n]
            cells += [f"{r['fertility']:.4f}", f"{r['bytes_per_unit']:.3f}"]
        print(f"| {lang} | " + " | ".join(cells) + " |")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2))
        print(f"\nwrote {args.json_out}")


if __name__ == "__main__":
    main()
