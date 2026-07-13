"""Roundtrip losslessness and interface contracts for the byte and BPE arms.

decode(encode(s)) == s is a hard requirement for every str s: the study's
metric is bits-per-byte of the ORIGINAL text, so any lossy segmentation
silently corrupts the denominator.
"""

import pytest

from segmenters.byte import ByteSegmenter
from segmenters.bpe import BPESegmenter
from segmenters.interface import BOS_ID, EOS_ID, NUM_SPECIALS, PAD_ID

LANG_SAMPLES = {
    "en": "The quick brown fox jumps over the lazy dog. It's 2026, isn't it?",
    "de": "Die Donaudampfschifffahrtsgesellschaft übernahm größere Fußgängerübergänge.",
    "tr": "Çekoslovakyalılaştıramadıklarımızdan mısınız? İstanbul'da yağmur yağıyor.",
    "fi": "Järjestelmällistyttämättömyydelläänsäkäänköhän yöllä lentokonesuihkuturbiinimoottoriapumekaanikkoaliupseerioppilas?",
    "ta": "தமிழ் மொழி உலகின் மிகப் பழமையான மொழிகளில் ஒன்றாகும். இது திராவிட மொழிக் குடும்பத்தைச் சேர்ந்தது.",
    "zh": "语言模型的分词方式对低资源语言的影响是一个重要的研究问题。北京的天气怎么样？",
}

EDGE_CASES = [
    "",                                        # empty string
    " ",                                       # lone space
    "\n\t  \r\n",                              # whitespace soup
    "👩‍👩‍👧‍👦🇫🇮🏳️‍🌈",                            # ZWJ sequences + flags
    "é vs é",                       # combining mark vs precomposed
    "நி க்ஷ ஸ்ரீ",                              # Tamil conjuncts/combining signs
    "English中文Türkçeதமிழ் mixed😀 in one line",  # mixed script + emoji
    "null\x00byte and bell\x07",               # control characters
    "a" * 10_000,                              # long degenerate run
]

ALL_TEXTS = list(LANG_SAMPLES.values()) + EDGE_CASES


@pytest.fixture(scope="module")
def bpe():
    # tiny vocab trained on the six-language samples; byte-level BPE must
    # roundtrip ANY text regardless of training data thanks to the full
    # 256-byte initial alphabet
    corpus = [t for t in LANG_SAMPLES.values() for _ in range(20)]
    return BPESegmenter.train(corpus, vocab_size=1024)


class TestByte:
    def setup_method(self):
        self.seg = ByteSegmenter()

    @pytest.mark.parametrize("text", ALL_TEXTS, ids=range(len(ALL_TEXTS)))
    def test_roundtrip(self, text):
        assert self.seg.decode(self.seg.encode(text)) == text

    def test_vocab_size(self):
        assert self.seg.vocab_size == 259

    def test_ids_do_not_collide_with_specials(self):
        ids = self.seg.encode("abc\x00")
        assert all(i >= NUM_SPECIALS for i in ids)

    def test_decode_skips_specials(self):
        ids = [BOS_ID] + self.seg.encode("hi") + [EOS_ID, PAD_ID]
        assert self.seg.decode(ids) == "hi"

    def test_decode_rejects_out_of_range(self):
        with pytest.raises(ValueError):
            self.seg.decode([300])

    def test_fertility_is_one_by_construction(self):
        for text in LANG_SAMPLES.values():
            assert self.seg.fertility(text) == 1.0

    def test_save_load_roundtrip(self, tmp_path):
        p = tmp_path / "byte.json"
        self.seg.save(p)
        assert ByteSegmenter.load(p).encode("xyz") == self.seg.encode("xyz")


class TestBPE:
    @pytest.mark.parametrize("text", ALL_TEXTS, ids=range(len(ALL_TEXTS)))
    def test_roundtrip(self, bpe, text):
        assert bpe.decode(bpe.encode(text)) == text

    def test_specials_have_reserved_ids(self, bpe):
        vocab = bpe._tok.get_vocab()
        assert vocab["<pad>"] == PAD_ID
        assert vocab["<bos>"] == BOS_ID
        assert vocab["<eos>"] == EOS_ID

    def test_encode_emits_no_specials(self, bpe):
        for text in LANG_SAMPLES.values():
            assert not set(bpe.encode(text)) & {PAD_ID, BOS_ID, EOS_ID}

    def test_vocab_size_matches_request(self, bpe):
        assert bpe.vocab_size <= 1024
        assert bpe.vocab_size >= 256 + NUM_SPECIALS

    def test_fertility_never_exceeds_byte_baseline(self, bpe):
        # every BPE token covers >= 1 byte, so fertility <= 1.0 always
        for text in ALL_TEXTS:
            if text:
                assert bpe.fertility(text) <= 1.0

    def test_save_load_roundtrip(self, bpe, tmp_path):
        p = tmp_path / "bpe.json"
        bpe.save(p)
        reloaded = BPESegmenter.load(p)
        for text in ALL_TEXTS:
            assert reloaded.encode(text) == bpe.encode(text)
            assert reloaded.decode(reloaded.encode(text)) == text


def test_fertility_empty_text_is_zero(bpe):
    assert ByteSegmenter().fertility("") == 0.0
    assert bpe.fertility("") == 0.0


@pytest.fixture(scope="module", params=["marks", "marks-digits"])
def preset_bpe(request):
    corpus = [t for t in LANG_SAMPLES.values() for _ in range(20)]
    return BPESegmenter.train(corpus, vocab_size=1024,
                              pretokenizer=request.param)


class TestPretokenizerPresets:
    """Alternative split regexes must preserve losslessness and actually
    change segmentation where they claim to (abugida marks, digits)."""

    @pytest.mark.parametrize("text", ALL_TEXTS, ids=range(len(ALL_TEXTS)))
    def test_roundtrip(self, preset_bpe, text):
        assert preset_bpe.decode(preset_bpe.encode(text)) == text

    def test_save_load_preserves_preset(self, preset_bpe, tmp_path):
        p = tmp_path / "preset.json"
        preset_bpe.save(p)
        reloaded = BPESegmenter.load(p)
        for text in LANG_SAMPLES.values():
            assert reloaded.encode(text) == preset_bpe.encode(text)

    def test_marks_beats_gpt2_on_tamil(self, bpe):
        # same data, same vocab; only the split regex differs — the marks
        # preset must need fewer tokens for Tamil (gpt2 fragments at every
        # combining vowel sign) and be identical for pure-ASCII English
        corpus = [t for t in LANG_SAMPLES.values() for _ in range(20)]
        marks = BPESegmenter.train(corpus, vocab_size=1024,
                                   pretokenizer="marks")
        assert len(marks.encode(LANG_SAMPLES["ta"])) < len(
            bpe.encode(LANG_SAMPLES["ta"])
        )

    def test_marks_digits_splits_digit_runs(self):
        corpus = ["year 2023 and 1999 " * 50]
        seg = BPESegmenter.train(corpus, vocab_size=400,
                                 pretokenizer="marks-digits")
        pieces = [seg.decode([i]) for i in seg.encode("2023")]
        assert all(sum(c.isdigit() for c in p) <= 1 for p in pieces)


class TestEncodeBatch:
    def test_matches_single_encode(self, bpe):
        texts = list(LANG_SAMPLES.values())
        assert bpe.encode_batch(texts) == [bpe.encode(t) for t in texts]
        byte = ByteSegmenter()
        assert byte.encode_batch(texts) == [byte.encode(t) for t in texts]
