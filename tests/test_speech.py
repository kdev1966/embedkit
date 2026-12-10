"""Tests for the diacritization and speech tasks (fake models offline, real ones if installed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from embedkit import EmbedkitError, store
from embedkit.bench import _dummy_inputs
from embedkit.registry import Registry
from embedkit.tasks.diacritize import Diacritizer, clean, typed_marks
from embedkit.tasks.tts import MAX_TOKENS, SpeechSynthesizer, _token_windows

REAL_CACHE = store.cache_dir()  # where the real models of this machine are
FATHA, KASRA, SUKUN = "َ", "ِ", "ْ"


class FakeTagger:
    """Stands for the CATT graph: tag 13 (fatha) on every position."""

    def __init__(self):
        self.calls: list[tuple[int, ...]] = []

    def run(self, feed):
        src, mask = feed["src"], feed["src_mask"]
        assert src.dtype == np.int64 and mask.dtype == bool
        assert mask.shape == (1, 1, src.shape[1], src.shape[1])
        self.calls.append(src.shape)
        logits = np.zeros((1, src.shape[1], 18), dtype=np.float32)
        logits[..., 13] = 1
        return [logits]

    def close(self):
        pass


def test_clean_keeps_arabic_letters_and_marks_only():
    assert clean("قال: «مرحبًا» Hello 42 ـــ!") == "قال مرحبًا"
    assert clean("ﻻ") == "لا"  # lam-alif ligature expanded


def test_typed_marks_follow_their_letter():
    assert typed_marks("مَرحبًا") == [FATHA, "", "", "ً", ""]


def test_tier0_diacritizer_returns_cleaned_text():
    d = Diacritizer.load(tier=0, registry=Registry(include_builtin=False))
    assert d.tier == 0 and d("ذهب، الولد!") == "ذهب الولد"


def test_typed_marks_win_over_the_model_letter_by_letter():
    d = Diacritizer(None)
    d.model = FakeTagger()  # type: ignore[assignment]
    out = d("ذهبْ ولد")
    assert out == f"ذ{FATHA}ه{FATHA}ب{SUKUN} و{FATHA}ل{FATHA}د{FATHA}"


def test_long_text_is_cut_at_word_boundaries():
    d = Diacritizer(None)
    fake = FakeTagger()
    d.model = fake  # type: ignore[assignment]
    out = d(" ".join(["كتاب"] * 200))
    assert len(fake.calls) > 1 and all(n[1] <= 400 for n in fake.calls)
    assert out.split() == [f"ك{FATHA}ت{FATHA}ا{FATHA}ب{FATHA}"] * 200


def test_tier0_speech_is_silent():
    tts = SpeechSynthesizer.load(tier=0, registry=Registry(include_builtin=False))
    assert tts.tier == 0 and tts("مرحبا").size == 0


def test_phonemes_from_typed_tashkeel_without_models():
    tts = SpeechSynthesizer(None)
    symbols, stress = tts.phonemes("كَتَبَ الوَلَدُ.")
    assert symbols[0] == "<bos>" and symbols[-1] == "<eos>" and "." in symbols
    assert ["k", "a", "t", "a", "b", "a"] == symbols[1:7]
    assert (
        len(stress) == len(symbols) and sum(stress) >= 2
    )  # one stressed vowel per word
    assert tts.phonemes("Hello 😀") == ([], [])


def test_token_windows_cut_long_sequences_at_spaces():
    symbols = (["b", "a", "<sp>"] * 400)[:-1]
    windows = _token_windows(symbols)
    assert windows[0][0] == 0 and windows[-1][1] == len(symbols)
    assert all(b - a <= MAX_TOKENS for a, b in windows)
    assert all(symbols[a] == "<sp>" for a, _ in windows[1:])
    assert _token_windows([]) == []


def test_bench_builds_sequence_inputs():
    m = Registry().get("catt-eo-int8")
    specs = [
        ("src", ["batch", "n"], "tensor(int64)"),
        ("src_mask", ["batch", 1, "n", "n"], "tensor(bool)"),
    ]
    feed, shape = _dummy_inputs(m, specs)
    assert shape == [1, 64] and feed["src_mask"].shape == (1, 1, 64, 64)
    assert feed["src"].min() >= 3 and feed["src"].max() < 40
    v = Registry().get("tiny-voca-arabic-v2.1")
    feed, _ = _dummy_inputs(
        v, [("voice", [1], "tensor(int64)"), ("speed", [1], "tensor(float)")]
    )
    assert feed["voice"][0] < 8 and feed["speed"][0] == 1.0


def test_voice_model_needs_explicit_licence_consent(monkeypatch):
    monkeypatch.setenv(store.ENV_OFFLINE, "1")
    monkeypatch.delenv("EMBEDKIT_ALLOW_NONCOMMERCIAL", raising=False)
    with pytest.raises(EmbedkitError, match="usage commercial"):
        SpeechSynthesizer.load("tiny-voca-arabic-v2.1")


def _installed(model_id: str) -> bool:
    m = Registry().get(model_id)
    return all(
        (REAL_CACHE / m.id / m.source.revision[:12] / Path(f).name).is_file()
        for f in [m.source.file, *(e.file for e in m.extras)]
    )


@pytest.mark.skipif(
    not _installed("catt-eo-int8"),
    reason="catt-eo-int8 non installé (embedkit models pull)",
)
def test_real_catt_vowels_a_sentence(monkeypatch):
    monkeypatch.setenv(store.ENV_CACHE, str(REAL_CACHE))
    with Diacritizer.load("catt-eo-int8") as d:
        assert d("ذهب الولد إلى المدرسة") == "ذَهَبَ الْوَلَدُ إلَى الْمَدْرَسَةِ"


@pytest.mark.skipif(
    not (_installed("tiny-voca-arabic-v2.1") and _installed("catt-eo-int8")),
    reason="tiny-voca-arabic-v2.1 non installé (embedkit models pull --allow-noncommercial)",
)
def test_real_tiny_voca_speaks(monkeypatch):
    monkeypatch.setenv(store.ENV_CACHE, str(REAL_CACHE))
    with SpeechSynthesizer.load(
        "tiny-voca-arabic-v2.1", allow_noncommercial=True
    ) as tts:
        assert len(tts.voices) == 8 and tts.sample_rate == 24000
        audio = tts("مرحبا بكم. هذا اختبار قصير.", voice="sm3")
    seconds = audio.size / 24000
    assert 1.0 < seconds < 8.0 and audio.dtype == np.float32
    assert abs(float(np.abs(audio).max()) - 0.9) < 1e-3
