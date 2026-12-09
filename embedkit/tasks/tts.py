"""Speech synthesis: Arabic text in, mono float32 audio out.

Tier 1 runs a tiny-voca ONNX model (phonemes + stress + voice -> waveform). The text goes
through numbers -> diacritizer -> MSA phoneme rules (the model's own front end, vendored in
``_arabic_tts``). Tier 0 has no voice: it returns empty audio, and the caller keeps subtitles.
"""

from __future__ import annotations

import json
import re
import sys

import numpy as np

from .. import EmbedkitError, store
from ..registry import Manifest, Registry
from ..runtimes.onnx import OnnxModel
from ._arabic_tts import arabic_frontend as af
from ._arabic_tts.numbers import expand_numbers
from .diacritize import Diacritizer

PUNCT_MAP = {"،": ",", ",": ",", ".": ".", "؟": "?", "?": "?", "!": "!", "؛": ";", ";": ";", ":": ":", "…": "…"}  # fmt: skip
PUNCTUATION = set(PUNCT_MAP.values())
MAX_TOKENS = 480  # the model takes at most 500 phonemes per call
PEAK = 0.9  # voices differ in loudness: every result is scaled to this peak
GAP_S = 0.12  # silence between two calls of one text
_SENTENCE = re.compile(r"(?<=[.!?؟…])\s+")


class SpeechSynthesizer:
    """``SpeechSynthesizer.load()`` then ``tts(text, voice=0) -> float32 samples``.

    ``voices`` lists the voice names (index = ``voice``); ``sample_rate`` is in Hz.
    Text with nothing to pronounce (Latin only, symbols) gives an empty array.
    """

    def __init__(
        self,
        manifest: Manifest | None,
        diacritizer: Diacritizer | None = None,
        engine: str = "auto",
        threads: int | None = None,
    ):
        self.manifest = manifest
        self.diacritizer = diacritizer or Diacritizer(None)
        self.model = (
            OnnxModel(store.model_path(manifest), engine, threads) if manifest else None
        )
        self.voices: list[str] = []
        self.sample_rate = 24000
        self._symbol_id: dict[str, int] = {}
        if manifest is not None:
            config = json.loads(
                store.extra_path(manifest, "config").read_text(encoding="utf-8")
            )
            self.voices = list(config["voices"])
            self.sample_rate = int(config["sample_rate"])
            self._symbol_id = {s: i for i, s in enumerate(config["symbols"])}
            missing = (set(af.CONSONANTS) | set(af.VOWELS)) - set(self._symbol_id)
            if missing:
                raise EmbedkitError(
                    f"Le modèle « {manifest.id} » ne connaît pas les phonèmes "
                    f"{sorted(missing)} : front end incompatible."
                )

    @classmethod
    def load(
        cls,
        model: str | None = None,
        tier: int | str = "auto",
        registry: Registry | None = None,
        allow_noncommercial: bool | None = None,
        diacritizer: str | None = None,
        engine: str = "auto",
        threads: int | None = None,
    ) -> SpeechSynthesizer:
        """Choose and fetch the voice model and its diacritizer; tier 0 needs no model.

        ``diacritizer``: a model id, or None for the one named in the voice's manifest.
        """
        from . import resolve_model

        registry = registry or Registry()
        m = resolve_model("tts", model, tier, registry, allow_noncommercial)
        dia = None
        if m is not None:
            store.pull(m)
            name = diacritizer or m.io.get("diacritizer")
            dia = Diacritizer.load(name, tier, registry, engine=engine, threads=threads)
        return cls(m, dia, engine, threads)

    @property
    def tier(self) -> int:
        return self.manifest.tier if self.manifest else 0

    def voice_index(self, voice: int | str) -> int:
        if isinstance(voice, str):
            if voice not in self.voices:
                raise ValueError(
                    f"voix inconnue « {voice} » ({', '.join(self.voices)})"
                )
            return self.voices.index(voice)
        if not 0 <= voice < max(len(self.voices), 1):
            raise ValueError(f"voix {voice} hors de 0..{len(self.voices) - 1}")
        return voice

    # -- text -> phonemes --------------------------------------------------------------

    def phonemes(self, text: str) -> tuple[list[str], list[int]]:
        """(symbols, stress) for one sentence, in the model's alphabet; empty if nothing to say."""
        text = expand_numbers(text)
        parts = af.split_phrases(text)
        if not parts:
            return [], []
        dia = [self.diacritizer(phrase) for phrase, _ in parts]
        if not any(dia):
            return [], []
        res = af.phonemize(text, dia)  # re-splits ``text`` into the same phrases
        symbols: list[str] = []
        stress: list[int] = []
        for x in res.phones:
            if x.p == "^":
                s = "<bos>"
            elif x.p == "$":
                s = "<eos>"
            elif x.p == " ":
                s = "<sp>"
            elif x.word < 0:
                s = PUNCT_MAP.get(x.p, ",")
            else:
                s = x.p
            if s in PUNCTUATION and symbols and symbols[-1] in PUNCTUATION:
                continue
            if s in PUNCTUATION and symbols and symbols[-1] == "<sp>":
                symbols.pop()
                stress.pop()
            symbols.append(s)
            stress.append(x.stress)
        if not any(s in af.VOWELS or s in af.CONSONANTS for s in symbols):
            return [], []
        return symbols, stress

    # -- synthesis ---------------------------------------------------------------------

    def _run(self, symbols: list[str], stress: list[int], voice: int, speed: float,
             pitch_shift: float, pitch_range: float) -> np.ndarray:  # fmt: skip
        assert self.model is not None
        one = lambda v: np.array([v], dtype=np.float32)  # noqa: E731
        ids = [self._symbol_id.get(s, self._symbol_id["<unk>"]) for s in symbols]
        audio = self.model.run(
            {
                "tokens": np.array([ids], dtype=np.int64),
                "stress": np.array([stress], dtype=np.int64),
                "voice": np.array([voice], dtype=np.int64),
                "speed": one(speed),
                "pitch_shift": one(pitch_shift),
                "pitch_range": one(pitch_range),
            }
        )[0]
        return np.asarray(audio, dtype=np.float32).reshape(-1)

    def __call__(
        self,
        text: str,
        voice: int | str = 0,
        speed: float = 1.0,
        pitch_shift: float = 0.0,
        pitch_range: float = 1.0,
    ) -> np.ndarray:
        """Mono float32 samples at ``sample_rate``, peak-normalised; empty if nothing to say.

        ``speed`` > 1 is faster; ``pitch_shift`` is added to log F0 (0.058 ≈ one semitone).
        """
        if self.model is None or not text.strip():
            return np.zeros(0, dtype=np.float32)
        v = self.voice_index(voice)
        pieces: list[np.ndarray] = []
        for sentence in _SENTENCE.split(text.strip()):
            try:
                symbols, stress = self.phonemes(sentence)
            except (ValueError, IndexError, KeyError) as exc:  # front-end rule gaps
                print(
                    f"Attention : phrase non prononçable ignorée ({exc}) : {sentence[:40]}",
                    file=sys.stderr,
                )
                continue
            for a, b in _token_windows(symbols):
                sym, st = symbols[a:b], stress[a:b]
                if sym[0] != "<bos>":  # a window cut from a long sentence
                    sym, st = ["<bos>", *sym], [0, *st]
                if sym[-1] != "<eos>":
                    sym, st = [*sym, "<eos>"], [*st, 0]
                pieces.append(self._run(sym, st, v, speed, pitch_shift, pitch_range))
        pieces = [p for p in pieces if p.size]
        if not pieces:
            return np.zeros(0, dtype=np.float32)
        gap = np.zeros(int(GAP_S * self.sample_rate), dtype=np.float32)
        audio = np.concatenate([x for p in pieces for x in (p, gap)][:-1])
        peak = float(np.abs(audio).max())
        return (audio * (PEAK / peak)).astype(np.float32) if peak > 0 else audio

    def close(self) -> None:
        if self.model:
            self.model.close()
        self.diacritizer.close()

    def __enter__(self) -> SpeechSynthesizer:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _token_windows(symbols: list[str]) -> list[tuple[int, int]]:
    """Cut a long phoneme sequence at word boundaries into calls the model accepts."""
    if len(symbols) <= MAX_TOKENS:
        return [(0, len(symbols))] if symbols else []
    out, start = [], 0
    while len(symbols) - start > MAX_TOKENS:
        cut = max(
            (
                k
                for k in range(start + 1, start + MAX_TOKENS)
                if symbols[k] in ("<sp>", ",", ";", ":")
            ),
            default=start + MAX_TOKENS,
        )
        out.append((start, cut))
        start = cut
    out.append((start, len(symbols)))
    return out
