"""Arabic diacritization (tashkeel): add the short vowels that Arabic text usually omits.

Tier 1 runs a CATT encoder-only ONNX model (letters in Buckwalter ids, one tag per letter).
Tier 0 returns the text unchanged: speech then follows the bare spelling.
Marks typed in the text win over the model, letter by letter, so a reader can fix a reading.
"""

from __future__ import annotations

import re

import numpy as np

from .. import store
from ..registry import Manifest, Registry
from ..runtimes.onnx import OnnxModel

# Arabic letter -> Buckwalter, the transliteration CATT was trained on.
_BUCKWALTER = {
    "ء": "'", "آ": "|", "أ": ">", "ؤ": "&", "إ": "<", "ئ": "}", "ا": "A", "ب": "b",
    "ة": "p", "ت": "t", "ث": "v", "ج": "j", "ح": "H", "خ": "x", "د": "d", "ذ": "*",
    "ر": "r", "ز": "z", "س": "s", "ش": "$", "ص": "S", "ض": "D", "ط": "T", "ظ": "Z",
    "ع": "E", "غ": "g", "ف": "f", "ق": "q", "ك": "k", "ل": "l", "م": "m", "ن": "n",
    "ه": "h", "و": "w", "ى": "Y", "ي": "y",
}  # fmt: skip
# CATT's tables (abjadai/catt, Apache-2.0): input letters and the 18 output tags.
_LETTERS = ["<PAD>", "<BOS>", "<EOS>", " ", "$", "&", "'", "*", "<", ">", "A", "D", "E",
            "H", "S", "T", "Y", "Z", "b", "d", "f", "g", "h", "j", "k", "l", "m", "n", "p",
            "q", "r", "s", "t", "v", "w", "x", "y", "z", "|", "}", "<MASK>"]  # fmt: skip
_LETTER_ID = {c: i for i, c in enumerate(_LETTERS)}
SHADDA = "ّ"
_FATHA, _DAMMA, _KASRA, _SUKUN = "َ", "ُ", "ِ", "ْ"
_FATHATAN, _DAMMATAN, _KASRATAN = "ً", "ٌ", "ٍ"
# Tag index -> marks written after the letter ("" = none; PAD/BOS/EOS count as none).
_TAG_MARKS = ["", "", "", "",
              SHADDA + _DAMMA, SHADDA + _DAMMATAN, SHADDA + _FATHA, SHADDA + _FATHATAN,
              SHADDA + _KASRA, SHADDA + _KASRATAN,
              _FATHATAN, _KASRATAN, _DAMMATAN, _FATHA, _KASRA, _SUKUN, _DAMMA, SHADDA]  # fmt: skip
MARKS = frozenset("ًٌٍَُِّْٰ")
_LIGATURES = {"ﻻ": "لا", "ﻷ": "لأ", "ﻵ": "لآ", "ﻹ": "لإ"}
_NOT_ARABIC = re.compile(r"[^ء-غف-ْٰ ]")
MAX_LETTERS = 400  # longer phrases are cut at word boundaries


def clean(text: str) -> str:
    """Arabic letters, marks and single spaces only (what the model reads)."""
    for lig, pair in _LIGATURES.items():
        text = text.replace(lig, pair)
    text = text.replace("ـ", "").replace("ٱ", "ا")  # tatweel, alif wasla
    return " ".join(_NOT_ARABIC.sub(" ", text).split())


def typed_marks(word: str) -> list[str]:
    """Marks written after each letter of ``word`` ("" when none)."""
    out: list[str] = []
    for c in word:
        if c in MARKS:
            if out:
                out[-1] += c
        else:
            out.append("")
    return out


def strip_marks(text: str) -> str:
    return "".join(c for c in text if c not in MARKS)


def _chunks(words: list[str]) -> list[list[str]]:
    out: list[list[str]] = [[]]
    size = 0
    for w in words:
        if out[-1] and size + len(w) + 1 > MAX_LETTERS:
            out.append([])
            size = 0
        out[-1].append(w)
        size += len(w) + 1
    return out


class Diacritizer:
    """``Diacritizer.load()`` then ``diacritizer(text) -> text with tashkeel``.

    Output keeps only Arabic letters, marks and spaces (punctuation and Latin are dropped),
    like the model's own pre-processing.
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

    @classmethod
    def load(
        cls,
        model: str | None = None,
        tier: int | str = "auto",
        registry: Registry | None = None,
        allow_noncommercial: bool | None = None,
        engine: str = "auto",
        threads: int | None = None,
    ) -> Diacritizer:
        """Choose and fetch the model (downloads it unless offline); tier 0 needs no model."""
        from . import resolve_model

        m = resolve_model("diacritize", model, tier, registry, allow_noncommercial)
        if m is not None:
            store.pull(m)
        return cls(m, engine, threads)

    @property
    def tier(self) -> int:
        return self.manifest.tier if self.manifest else 0

    def _tags(self, words: list[str]) -> list[list[str]]:
        """Marks predicted for each letter of each (bare) word."""
        assert self.model is not None
        letters = " ".join(words)
        ids = np.array(
            [[_LETTER_ID.get(_BUCKWALTER.get(c, " "), 0) for c in letters]],
            dtype=np.int64,
        )
        n = ids.shape[1]
        mask = np.ones((1, 1, n, n), dtype=bool)
        logits = self.model.run({"src": ids, "src_mask": mask})[0][0]
        tags = logits.argmax(axis=-1)
        out, k = [], 0
        for w in words:
            out.append([_TAG_MARKS[int(t)] for t in tags[k : k + len(w)]])
            k += len(w) + 1
        return out

    def __call__(self, text: str) -> str:
        words = clean(text).split()
        if not words or self.model is None:
            return " ".join(words)
        bare = [strip_marks(w) for w in words]
        result = list(words)
        for chunk_start, chunk in self._indexed_chunks(bare):
            for j, predicted in enumerate(self._tags(chunk)):
                i = chunk_start + j
                typed = typed_marks(words[i])
                result[i] = "".join(
                    c + (t or m)
                    for c, t, m in zip(bare[i], typed, predicted, strict=True)
                )
        return " ".join(result)

    @staticmethod
    def _indexed_chunks(words: list[str]) -> list[tuple[int, list[str]]]:
        out, start = [], 0
        for chunk in _chunks(words):
            out.append((start, chunk))
            start += len(chunk)
        return out

    def close(self) -> None:
        if self.model:
            self.model.close()

    def __enter__(self) -> Diacritizer:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
