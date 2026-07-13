"""FLOP accounting tests. A bug here invalidates the whole study, so params
are checked against hand-computed values and the 6ND/exact relationship is
asserted as an exact identity plus a tolerance check."""

import pytest

from training.flops import (
    ModelDims,
    padded_vocab,
    param_counts,
    position_budget,
    step_budget,
    suggest_budget,
    train_flops_per_position_6nd,
    train_flops_per_position_exact,
)

TINY = ModelDims(d_model=8, n_layers=2, n_heads=2, d_ff=16, vocab_size=100)
GRID = [
    ModelDims(768, 12, 12, 2048, 32768),     # 125m / bpe-32k
    ModelDims(1024, 24, 16, 2816, 32768),    # 350m / bpe-32k
    ModelDims(1536, 24, 12, 4096, 259),      # 760m / byte
    ModelDims(768, 12, 12, 2048, 262144),    # 125m / bpe-256k
]


class TestParamCounts:
    def test_tiny_hand_computed(self):
        p = param_counts(TINY)
        assert p.attention == 2 * 4 * 8 * 8          # 512
        assert p.mlp == 2 * 3 * 8 * 16               # 768
        assert p.norms == 2 * 2 * 8 + 8              # 40
        assert p.embedding == 100 * 8                # 800
        assert p.lm_head == 100 * 8                  # 800
        assert p.backbone == 1280
        assert p.matmul == 2080
        assert p.total == 512 + 768 + 40 + 800 + 800

    def test_125m_rung_is_125m_class(self):
        p = param_counts(GRID[0])
        assert 80e6 < p.backbone < 90e6
        assert 120e6 < p.total < 145e6

    def test_backbone_is_arm_independent(self):
        a = param_counts(ModelDims(768, 12, 12, 2048, 32768))
        b = param_counts(ModelDims(768, 12, 12, 2048, 259))
        assert a.backbone == b.backbone


class TestFlopFormulas:
    @pytest.mark.parametrize("dims", GRID, ids=range(len(GRID)))
    @pytest.mark.parametrize("seq", [128, 2048, 4096])
    def test_exact_identity(self, dims, seq):
        # train_exact(s) == 6*N_matmul + 12*L*s*d, exactly
        expected = (
            6 * param_counts(dims).matmul
            + 12 * dims.n_layers * seq * dims.d_model
        )
        assert train_flops_per_position_exact(dims, seq) == expected

    @pytest.mark.parametrize("dims", GRID, ids=range(len(GRID)))
    def test_6nd_agrees_at_short_seq(self, dims):
        # attention-score term vanishes as s -> 0; at s=128 the two counts
        # must agree within 5% for every rung/arm in the grid
        exact = train_flops_per_position_exact(dims, 128)
        approx = train_flops_per_position_6nd(dims)
        assert approx <= exact
        assert (exact - approx) / exact < 0.05

    @pytest.mark.parametrize("dims", GRID, ids=range(len(GRID)))
    def test_exact_grows_with_seq(self, dims):
        assert train_flops_per_position_exact(
            dims, 4096
        ) > train_flops_per_position_exact(dims, 2048)


class TestBudgets:
    def test_position_budget_arithmetic(self):
        dims = GRID[0]
        fpp = train_flops_per_position_exact(dims, 2048)
        assert position_budget(fpp * 1000, dims, 2048) == 1000

    def test_step_budget_arithmetic(self):
        dims = GRID[0]
        fpp = train_flops_per_position_exact(dims, 2048)
        budget = fpp * 524288 * 100  # exactly 100 steps of 2^19 positions
        assert step_budget(budget, dims, 2048, 524288) == 100

    def test_step_budget_floor_is_one(self):
        assert step_budget(1.0, GRID[0], 2048, 524288) == 1

    def test_byte_arm_gets_fewer_positions_than_bpe_gets_tokens(self):
        # same rung budget; byte arm pays longer attention and gains only a
        # tiny lm_head, so its position budget must be smaller
        bpe = ModelDims(768, 12, 12, 2048, 32768)
        byte = ModelDims(768, 12, 12, 2048, 259)
        budget = suggest_budget(bpe, ref_seq_len=2048)
        assert position_budget(budget, byte, 4096) < position_budget(
            budget, bpe, 2048
        )

    def test_budget_scales_superlinearly_with_model(self):
        b125 = suggest_budget(GRID[0], 2048)
        b350 = suggest_budget(GRID[1], 2048)
        assert b350 > 4 * b125  # ~N^2 scaling from D = 20N

    def test_budget_matches_hand_computation_125m(self):
        # D = 20 * 84,934,656; FLOPs/pos = 887,095,296 (see flops.py docstring)
        expected = 20 * 84_934_656 * 887_095_296
        assert suggest_budget(GRID[0], 2048) == pytest.approx(expected)


class TestPaddedVocab:
    def test_rounds_up_to_multiple(self):
        assert padded_vocab(259) == 384
        assert padded_vocab(32768) == 32768
        assert padded_vocab(262144) == 262144
        assert padded_vocab(1) == 128

    def test_from_config_pads_byte_arm(self):
        cfg = {
            "model": {"d_model": 768, "n_layers": 12, "n_heads": 12,
                      "d_ff": 2048},
            "segmenter": {"vocab_size": 259},
            "pad_vocab_to": 128,
        }
        assert ModelDims.from_config(cfg).vocab_size == 384
