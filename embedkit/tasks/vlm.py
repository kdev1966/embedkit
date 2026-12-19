"""Vision-language questions: an image and a prompt in, text or checked JSON out (EK-8).

Tier 1 runs a GGUF model with llama.cpp (``llama-mtmd-cli``), generation constrained by a
JSON schema, then checked again (``embedkit.schema``). Tier 0 has no model: ``ask`` returns
None and the application keeps its own rules.
"""

from __future__ import annotations

import json
import os
import tempfile

import cv2
import numpy as np

from .. import store
from ..registry import Manifest, Registry
from ..runtimes.llamacpp import LlamaCppError, MtmdModel
from ..schema import SchemaError, validate


class VLMError(LlamaCppError):
    """No usable answer (program failure, invalid JSON); the message is in French."""


class VLM:
    """``VLM.load()`` then ``vlm.ask(image, prompt, schema=...)``.

    ``image``: NumPy HxWx3 uint8 BGR. With ``schema`` (a JSON Schema subset, see
    ``embedkit.schema``) the answer is a checked dict, else the raw text.
    """

    def __init__(
        self,
        manifest: Manifest | None,
        threads: int | None = None,
        image_tokens: int = 128,
    ):
        self.manifest = manifest
        self.model = (
            MtmdModel(
                store.model_path(manifest),
                store.extra_path(manifest, "mmproj"),
                threads,
                image_tokens,
            )
            if manifest
            else None
        )

    @classmethod
    def load(
        cls,
        model: str | None = None,
        tier: int | str = "auto",
        registry: Registry | None = None,
        allow_noncommercial: bool | None = None,
        threads: int | None = None,
        image_tokens: int = 128,
    ) -> VLM:
        """Choose and fetch the model (downloads it unless offline); tier 0 needs no model."""
        from . import resolve_model

        m = resolve_model("vlm", model, tier, registry, allow_noncommercial)
        if m is not None:
            store.pull(m)
        return cls(m, threads, image_tokens)

    @property
    def tier(self) -> int:
        return self.manifest.tier if self.manifest else 0

    def ask(
        self,
        image: np.ndarray,
        prompt: str,
        schema: dict | None = None,
        max_tokens: int = 256,
    ) -> dict | str | None:
        if self.model is None:
            return None
        ok, png = cv2.imencode(".png", image)
        if not ok:
            raise VLMError("Image illisible pour le modèle vision-langage.")
        # written through the descriptor: cv2.imwrite fails on a non-ASCII path on Windows
        fd, path = tempfile.mkstemp(suffix=".png")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(png.tobytes())
            text = self.model.ask(path, prompt, schema, max_tokens)
        finally:
            os.remove(path)
        if schema is None:
            return text
        try:
            data = json.loads(text)
            validate(data, schema)
        except (ValueError, SchemaError) as exc:
            raise VLMError(f"Réponse du modèle inutilisable : {exc}") from exc
        return data

    def close(self) -> None:
        if self.model:
            self.model.close()

    def __enter__(self) -> VLM:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


__all__ = ["VLM", "VLMError", "SchemaError"]
