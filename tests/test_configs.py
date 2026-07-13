"""Every run config must load, be internally consistent, and pin a budget."""

from pathlib import Path

import pytest

from training.config import load_run_config

CONFIGS = Path(__file__).resolve().parent.parent / "configs"
RUN_FILES = sorted((CONFIGS / "runs").glob("*.yaml"))
ABLATION_FILES = sorted((CONFIGS / "ablations").glob("*.yaml"))

ARMS = {"bpe-32k", "bpe-256k", "byte", "patch-entropy", "bpe-32k-marks"}
SCALES = {"125m", "350m", "760m"}
# 3 seeds per cell at 125M (across-seed std is the noise floor), 1 at the
# larger rungs. Seed is part of the run filename: {arm}_{scale}_s{seed}.
SEEDS_BY_SCALE = {"125m": (1, 2, 3), "350m": (1,), "760m": (1,)}


def test_grid_is_complete():
    names = {f.stem for f in RUN_FILES}
    assert names == {
        f"{a}_{s}_s{seed}"
        for a in ARMS
        for s in SCALES
        for seed in SEEDS_BY_SCALE[s]
    }


@pytest.mark.parametrize("run_file", RUN_FILES, ids=lambda f: f.stem)
def test_run_config_is_complete_and_consistent(run_file):
    cfg = load_run_config(run_file)

    for key in ("seed", "arm", "scale", "run_name", "flop_budget",
                "seq_len", "batch_positions", "model", "segmenter", "data"):
        assert key in cfg, f"missing {key}"

    assert cfg["run_name"] == f"{cfg['arm']}_{cfg['scale']}_s{cfg['seed']}"
    assert cfg["run_name"] == run_file.stem
    assert cfg["arm"] in ARMS and cfg["scale"] in SCALES
    assert cfg["seed"] in SEEDS_BY_SCALE[cfg["scale"]]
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
    cfg = load_run_config(CONFIGS / "runs" / "byte_125m_s2.yaml")
    assert cfg["seq_len"] == 8192          # from arms/byte.yaml, not base
    assert cfg["seed"] == 2                # from the run file, not base (1234)
    assert cfg["scale"] == "125m"          # from scales/125m.yaml
    assert cfg["precision"] == "bf16"      # from base.yaml


def test_byte_matching_defaults_to_raw():
    # premium correction is opt-in; raw reproduces current equal-byte behaviour
    cfg = load_run_config(CONFIGS / "runs" / "bpe-32k_125m_s1.yaml")
    assert cfg["data"]["byte_matching"] == "raw"
    assert cfg["data"]["byte_premium_path"].endswith(".yaml")


@pytest.mark.parametrize("abl_file", ABLATION_FILES, ids=lambda f: f.stem)
def test_ablation_configs_are_125m_only_and_labelled(abl_file):
    cfg = load_run_config(abl_file)
    assert cfg["scale"] == "125m", "ablations run at the small rung only"
    assert cfg["ablation"] in ("positions_matched", "data_matched")
    if cfg["ablation"] == "positions_matched":
        assert cfg["seq_len"] == 2048          # matched to bpe-32k positions
    else:
        assert cfg["stop_criterion"] == "unique_bytes"
        assert cfg["data_matched_bytes"] > 0


def test_datamatched_arms_share_a_byte_target():
    # data held constant across arms: every data_matched arm sees the same bytes
    targets = {
        load_run_config(f)["data_matched_bytes"]
        for f in ABLATION_FILES
        if load_run_config(f)["ablation"] == "data_matched"
    }
    assert len(targets) == 1
