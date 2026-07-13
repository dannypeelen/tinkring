"""Plain-YAML config loader with an `include:` merge chain.

A run config (configs/runs/*.yaml) lists its parents:

    include:
      - base.yaml
      - scales/125m.yaml
      - arms/bpe-32k.yaml
    run_name: bpe-32k_125m

Parents are merged in order (later wins, dicts merged recursively), then the
run file itself is overlaid. Include paths are relative to the configs root
(the directory containing base.yaml). No other indirection — a run is fully
determined by its file, its parents, and the seed inside them.
"""

from __future__ import annotations

from pathlib import Path

import yaml


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def deep_merge(base: dict, overlay: dict) -> dict:
    out = dict(base)
    for k, v in overlay.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_run_config(path: str | Path) -> dict:
    path = Path(path)
    # includes are relative to the configs root (the dir holding base.yaml).
    # Run files live one level below it (runs/, ablations/, ...); a file placed
    # at the root itself is also supported.
    parent = path.parent
    configs_root = parent if (parent / "base.yaml").exists() else parent.parent
    raw = load_yaml(path)
    merged: dict = {}
    for inc in raw.pop("include", []):
        merged = deep_merge(merged, load_yaml(configs_root / inc))
    return deep_merge(merged, raw)
