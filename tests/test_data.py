"""Corpus normalization and byte-budget trimming (no network needed)."""

import pytest

from data.download import (
    DOC_SEPARATOR,
    _trim_to_bytes,
    normalize_text,
    per_language_budget,
)
from eval.byte_premium import premiums_from_byte_counts


class TestNormalizeText:
    def test_nfc_composes_combining_marks(self):
        assert normalize_text("é") == "é"

    def test_collapses_horizontal_whitespace_only(self):
        assert normalize_text("a  \t  b\nc") == "a b\nc"

    def test_collapses_blank_line_runs_to_paragraph_break(self):
        assert normalize_text("a\n\n\n\n\nb") == "a\n\nb"

    def test_strips_and_preserves_content(self):
        assert normalize_text("  தமிழ் 中文  ") == "தமிழ் 中文"

    def test_idempotent(self):
        s = normalize_text("x é  \n\n\n y")
        assert normalize_text(s) == s


class TestTrimToBytes:
    def test_never_splits_a_character(self):
        # "தமிழ்" is 15 UTF-8 bytes (3 per char); a 10-byte cut must land on
        # a char boundary, not mid-sequence
        out = _trim_to_bytes("தமிழ்", 10)
        assert out == "தமி"
        assert len(out.encode("utf-8")) <= 10
        out.encode("utf-8").decode("utf-8")  # must not raise

    def test_exact_fit_untouched(self):
        s = "abc" + DOC_SEPARATOR
        assert _trim_to_bytes(s, len(s.encode("utf-8"))) == s


class TestPerLanguageBudget:
    def test_raw_is_unchanged_for_every_language(self):
        for lang in ("en", "ta", "zh"):
            assert per_language_budget(2_000_000, lang, None) == 2_000_000

    def test_premium_corrected_scales_by_premium(self):
        premiums = {"en": 1.0, "ta": 2.4}
        assert per_language_budget(2_000_000, "en", premiums) == 2_000_000
        assert per_language_budget(2_000_000, "ta", premiums) == 4_800_000


class TestPremiumsFromByteCounts:
    def test_english_is_the_unit_reference(self):
        p = premiums_from_byte_counts({"en": 1000, "ta": 2400, "zh": 1600})
        assert p["en"] == 1.0
        assert p["ta"] == pytest.approx(2.4)
        assert p["zh"] == pytest.approx(1.6)

    def test_zero_english_is_rejected(self):
        with pytest.raises(ValueError):
            premiums_from_byte_counts({"en": 0, "ta": 10})
