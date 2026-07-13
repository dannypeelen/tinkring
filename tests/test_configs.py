"""Every run config must load, be internally consistent, and pin a budget."""

from pathlib import Path

import pytest

from training.config import load_run_config

CONFIGS = Path(__file__).resolve().parent.parent / "configs"
RUN_FILES = sorted((CONFIGS / "runs").glob("*.yaml"))

ARMS = {"bpe-32k", "bpe-256k", "byte", "patch-entropy"}
SCALES = {"125m", "350m", "760m"}


def test_grid_is_complete():
    names = {f.stem for f in RUN_FILES}
    assert names == {f"{a}_{s}" for a in ARMS for s in SCALES}


@pytest.mark.parametrize("run_file", RUN_FILES, ids=lambda f: f.stem)
def test_run_config_is_complete_and_consistent(run_file):
    cfg = load_run_config(run_file)

    for key in ("seed", "arm", "scale", "run_name", "flop_budget",
                "seq_len", "batch_positions", "model", "segmenter", "data"):
        assert key in cfg, f"missing {key}"

    assert cfg["run_name"] == f"{cfg['arm']}_{cfg['scale']}" == run_file.stem
    assert cfg["arm"] in ARMS and cfg["scale"] in SCALES
    # PyYAML parses "1.5e18" (no sign after e) as a STRING; budgets must be
    # written "1.5e+18" so arithmetic on them can never concatenate strings
    assert isinstance(cfg["flop_budget"], float)
    assert cfg["flop_budget"] > 0
    assert cfg["model"]["d_model"] % cfg["model"]["n_heads"] == 0
    assert len(cfg["data"]["languages"]) == 6

    seg = cfg["segmenter"]
    if seg["type"] in ("byte", "patch"):
        assert seg["vocab_size"] == 259
    else:
        assert seg["vocab_size"] in (32768, 262144)
        assert seg["path"].endswith(".json")


def test_scale_budgets_shared_across_arms():
    by_scale = {}
    for f in RUN_FILES:
        cfg = load_run_config(f)
        by_scale.setdefault(cfg["scale"], set()).add(float(cfg["flop_budget"]))
    for scale, budgets in by_scale.items():
        assert len(budgets) == 1, f"{scale}: arms disagree on flop_budget"


def test_overlay_order_scale_then_arm_then_run():
    # the run file must win over arm/scale, and arm over base
    cfg = load_run_config(CONFIGS / "runs" / "byte_125m.yaml")
    assert cfg["seq_len"] == 4096          # from arms/byte.yaml, not base
    assert cfg["scale"] == "125m"          # from scales/125m.yaml
    assert cfg["precision"] == "bf16"      # from base.yaml
