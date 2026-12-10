"""Text recognition of one text line (CTC models such as PaddleOCR recognisers).

Finding the lines is the caller's job (a balloon, a caption…): this task reads one line.
Tier 0 has no model: it returns no text, and the user types it (PRD: manual entry).
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field

import cv2
import numpy as np

from .. import store
from ..registry import Manifest, Registry
from ..runtimes.onnx import OnnxModel

_LATIN_RUN = re.compile(r"[a-zA-Z0-9 :*./%+,'’\-]")
_ARABIC = re.compile("[\u0600-\u06ff\u0750-\u077f\ufb50-\ufdff\ufe70-\ufeff]")


def reverse_arabic_runs(text: str) -> str:
    """PaddleOCR's rule for Arabic models: reverse the runs, keep Latin and digit runs forward.

    A line without any Arabic letter is left as it is (it is left-to-right text).
    """
    if not _ARABIC.search(text):
        return text
    runs: list[str] = []
    latin = ""
    for ch in text:
        if _LATIN_RUN.match(ch):
            latin += ch
            continue
        if latin:
            runs.append(latin)
            latin = ""
        runs.append(ch)
    if latin:
        runs.append(latin)
    return "".join(reversed(runs))


def ctc_decode(probs: np.ndarray, charset: list[str]) -> tuple[str, float]:
    """Greedy CTC decoding: (text, mean probability of the emitted characters)."""
    chars = ctc_emissions(probs, charset)
    text = "".join(c for _, c, _ in chars)
    return text, (float(np.mean([p for _, _, p in chars])) if chars else 0.0)


def ctc_emissions(
    probs: np.ndarray, charset: list[str]
) -> list[tuple[int, str, float]]:
    """Greedy CTC decoding, keeping where each character was read: [(frame, char, prob)].

    Frames run left to right over the line image (visual order).
    """
    best = probs.argmax(axis=1)
    out, prev = [], -1
    for t, i in enumerate(best):
        if i != prev and i != 0 and i < len(charset):
            out.append((t, charset[i], float(probs[t, i])))
        prev = int(i)
    return out


@dataclass
class LineReading:
    """One line read: text in reading order, mean confidence, and the characters as read.

    ``chars`` are (frame, char, prob) in visual order, before any reordering; ``frames`` is
    the number of frames the model cut the line into (each covers the same width).
    """

    text: str
    confidence: float
    chars: list[tuple[int, str, float]] = field(default_factory=list)
    frames: int = 0


class TextRecognizer:
    """``TextRecognizer.load()`` then ``rec(line_image) -> (text, confidence)``.

    ``line_image``: one text line, grey or BGR uint8, dark text on a light background.
    """

    def __init__(
        self,
        manifest: Manifest | None,
        engine: str = "auto",
        threads: int | None = None,
    ):
        self.manifest = manifest
        self.model = (
            OnnxModel(store.model_path(manifest), engine, threads) if manifest else None
        )
        self.charset: list[str] = []
        if manifest:
            words = (
                store.extra_path(manifest, "dict")
                .read_text(encoding="utf-8")
                .splitlines()
            )
            self.charset = ["<blank>", *words, " "]

    @classmethod
    def load(
        cls,
        model: str | None = None,
        tier: int | str = "auto",
        registry: Registry | None = None,
        allow_noncommercial: bool | None = None,
        engine: str = "auto",
        threads: int | None = None,
    ) -> TextRecognizer:
        """Choose and fetch the model (downloads it unless offline); tier 0 needs no model."""
        from . import resolve_model

        m = resolve_model("ocr", model, tier, registry, allow_noncommercial)
        if m is not None:
            store.pull(m)
        return cls(m, engine, threads)

    @property
    def tier(self) -> int:
        return self.manifest.tier if self.manifest else 0

    def _preprocess(self, line: np.ndarray, manifest: Manifest) -> np.ndarray:
        spec = manifest.io.get("input", {})
        height = int(spec.get("height", 48))
        rgb = (
            cv2.cvtColor(line, cv2.COLOR_GRAY2RGB)
            if line.ndim == 2
            else cv2.cvtColor(line, cv2.COLOR_BGR2RGB)
        )
        h, w = rgb.shape[:2]
        width = max(16, round(w * height / max(h, 1)))
        x: np.ndarray = (
            cv2.resize(rgb, (width, height), interpolation=cv2.INTER_CUBIC).astype(
                np.float32
            )
            / 255.0
        )
        x = (x - np.array(spec.get("mean", [0.5] * 3), np.float32)) / np.array(
            spec.get("std", [0.5] * 3), np.float32
        )
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None])

    def read(self, line: np.ndarray) -> LineReading:
        """The line's text with the characters as read (see LineReading)."""
        if (
            line.dtype != np.uint8
            or line.ndim not in (2, 3)
            or min(line.shape[:2]) == 0
        ):
            raise ValueError("line must be a non-empty uint8 grey or BGR image")
        if self.model is None or self.manifest is None:
            return LineReading("", 0.0)
        probs = self.model.run(self._preprocess(line, self.manifest))[0][0]
        chars = ctc_emissions(probs, self.charset)
        text = "".join(c for _, c, _ in chars)
        if self.reversed_runs:
            text = reverse_arabic_runs(text)
        conf = float(np.mean([p for _, _, p in chars])) if chars else 0.0
        return LineReading(text.strip(), conf, chars, int(probs.shape[0]))

    @property
    def reversed_runs(self) -> bool:
        """True if the model reads right-to-left runs reversed (PaddleOCR Arabic models)."""
        return bool(
            self.manifest
            and self.manifest.io.get("output", {}).get("order")
            == "arabic_runs_reversed"
        )

    def __call__(self, line: np.ndarray) -> tuple[str, float]:
        r = self.read(line)
        return r.text, r.confidence

    def close(self) -> None:
        if self.model:
            self.model.close()

    def __enter__(self) -> TextRecognizer:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


_HAS_LETTER = re.compile("[A-Za-zÀ-ɏ]")
_HAS_ALNUM = re.compile("[0-9A-Za-zÀ-ɏ]")


class MixedTextRecognizer:
    """A line mixing a script and Latin words or numbers, read by two models together.

    The main model (Arabic, for instance) reads the whole line; it reads Latin words and
    digits poorly. A Latin model reads the same line, its Latin words and numbers well and
    the other script as spaces. Both cut the line into the same frames, so each Latin run the
    Latin model is sure of (LATIN_MIN, NUMBER_MIN for a number) replaces what the main model
    read over those frames (MARGIN frames wider). Without a Latin model, or if the two models
    do not share frames, the main model reads alone.

    ``MixedTextRecognizer.load()`` then ``rec(line) -> (text, confidence)``, like
    TextRecognizer; ``rec.read(line)`` gives a LineReading.
    """

    LATIN_MIN = 0.8
    NUMBER_MIN = 0.5
    MARGIN = 1

    def __init__(self, main: TextRecognizer, latin: TextRecognizer | None = None):
        self.main = main
        self.latin = latin if latin is not None and latin.tier > 0 else None

    @classmethod
    def load(
        cls,
        main: str | None = None,
        latin: str | None = "paddleocr-latin-v5-rec",
        tier: int | str = "auto",
        registry: Registry | None = None,
        allow_noncommercial: bool | None = None,
        engine: str = "auto",
        threads: int | None = None,
    ) -> MixedTextRecognizer:
        """The main model as TextRecognizer.load() picks it, plus the Latin model if usable."""
        from .. import EmbedkitError

        first = TextRecognizer.load(
            main, tier, registry, allow_noncommercial, engine, threads
        )
        second = None
        if latin and first.tier > 0:
            try:
                second = TextRecognizer.load(
                    latin, tier, registry, allow_noncommercial, engine, threads
                )
            except EmbedkitError as exc:
                print(
                    f"Modèle latin indisponible ({exc}) : lecture avec le seul modèle principal.",
                    file=sys.stderr,
                )
        return cls(first, second)

    @property
    def tier(self) -> int:
        return self.main.tier

    def read(self, line: np.ndarray) -> LineReading:
        main = self.main.read(line)
        if self.latin is None or main.frames == 0:
            return main
        latin = self.latin.read(line)
        if latin.frames != main.frames:
            return main
        runs = self._sure_latin_runs(latin.chars)
        if not runs:
            return main
        kept = [
            (t, c)
            for t, c, _ in main.chars
            if not any(a - self.MARGIN <= t <= b + self.MARGIN for a, b, _ in runs)
        ]
        tokens = sorted(kept + [((a + b) / 2, f" {text} ") for a, b, text in runs])
        visual = "".join(c for _, c in tokens)
        text = reverse_arabic_runs(visual) if self.main.reversed_runs else visual
        probs = [p for _, _, p in main.chars] or [1.0]
        return LineReading(
            " ".join(text.split()), float(np.mean(probs)), main.chars, main.frames
        )

    def _sure_latin_runs(
        self, chars: list[tuple[int, str, float]]
    ) -> list[tuple[int, int, str]]:
        """(first frame, last frame, text) of each Latin run read with enough confidence."""
        runs: list[list[tuple[int, str, float]]] = [[]]
        for (
            ch
        ) in chars:  # a run ends at a space: the Latin model reads other scripts so
            if ch[1] == " ":
                runs.append([])
            else:
                runs[-1].append(ch)
        out = []
        for run in runs:
            text = "".join(c for _, c, _ in run).strip()
            if not _HAS_ALNUM.search(text) or (len(text) == 1 and not text.isdigit()):
                continue  # punctuation alone, or one letter: a look-alike of another script
            need = self.LATIN_MIN if _HAS_LETTER.search(text) else self.NUMBER_MIN
            if float(np.mean([p for _, _, p in run])) >= need:
                out.append((run[0][0], run[-1][0], text))
        return out

    def __call__(self, line: np.ndarray) -> tuple[str, float]:
        r = self.read(line)
        return r.text, r.confidence

    def close(self) -> None:
        self.main.close()
        if self.latin:
            self.latin.close()

    def __enter__(self) -> MixedTextRecognizer:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
