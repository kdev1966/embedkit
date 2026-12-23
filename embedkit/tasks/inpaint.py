"""Inpainting: fill the masked part of an image from its surroundings.

Tier 1 runs an ONNX model: either a whole pipeline such as MI-GAN's (image + mask in,
image out, any size) or a fixed-size network such as LaMa's (512x512): the area is then
padded to a square, scaled to the network's size and the fill scaled back.
Tier 0 is OpenCV's Telea inpainting: smooth, fine for thin areas, smeary for large ones.
"""

from __future__ import annotations

import cv2
import numpy as np

from .. import store
from ..registry import Manifest, Registry
from ..runtimes.onnx import OnnxModel

TELEA_RADIUS = 5
FIXED = "nchw_rgb_float01_512"  # io.input.image of a fixed-size network (LaMa)
FIXED_SIDE = 512


class Inpainter:
    """``Inpainter.load()`` then ``fill(image, mask) -> image``.

    ``image``: HxWx3 uint8 BGR. ``mask``: HxW, non-zero where the image must be filled.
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
    ) -> Inpainter:
        """Choose and fetch the model (downloads it unless offline); tier 0 needs no model."""
        from . import resolve_model

        m = resolve_model("inpaint", model, tier, registry, allow_noncommercial)
        if m is not None:
            store.pull(m)
        return cls(m, engine, threads)

    @property
    def tier(self) -> int:
        return self.manifest.tier if self.manifest else 0

    def __call__(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("image must be HxWx3 uint8 (BGR)")
        if mask.shape[:2] != image.shape[:2]:
            raise ValueError("mask must have the image's height and width")
        hole = (mask > 0).astype(np.uint8)
        if not hole.any():
            return image.copy()
        if self.model is None:
            return cv2.inpaint(image, hole, TELEA_RADIUS, cv2.INPAINT_TELEA)
        if self._fixed():
            return self._fill_fixed(image, hole)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None]
        keep = ((1 - hole) * 255).astype(np.uint8)[None, None]
        out = self.model.run(
            {"image": np.ascontiguousarray(rgb), "mask": np.ascontiguousarray(keep)}
        )[0][0]
        result = cv2.cvtColor(
            np.ascontiguousarray(out.transpose(1, 2, 0)), cv2.COLOR_RGB2BGR
        )
        return np.where(
            hole[..., None] > 0, result, image
        )  # untouched outside the hole

    def _fixed(self) -> bool:
        io = self.manifest.io if self.manifest else {}
        return (io.get("input") or {}).get("image") == FIXED

    def _fill_fixed(self, image: np.ndarray, hole: np.ndarray) -> np.ndarray:
        """Pad to a square (reflected), scale to FIXED_SIDE, fill, scale back, paste."""
        assert self.model is not None
        h, w = hole.shape
        n = max(h, w)
        square = cv2.copyMakeBorder(image, 0, n - h, 0, n - w, cv2.BORDER_REFLECT)
        sq_hole = np.pad(hole, ((0, n - h), (0, n - w)))
        side = (FIXED_SIDE, FIXED_SIDE)
        small = cv2.resize(square, side, interpolation=cv2.INTER_AREA)
        # a hole thinner than a scaled pixel must not vanish: any covered pixel counts
        small_hole = cv2.resize(
            sq_hole.astype(np.float32), side, interpolation=cv2.INTER_AREA
        )
        small_hole = cv2.dilate(
            (small_hole > 0).astype(np.uint8), np.ones((3, 3), np.uint8)
        )
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        out = self.model.run(
            {
                "image": np.ascontiguousarray(rgb.transpose(2, 0, 1)[None]),
                "mask": np.ascontiguousarray(small_hole.astype(np.float32)[None, None]),
            }
        )[0][0]
        filled = np.clip(out.transpose(1, 2, 0), 0, 255).astype(np.uint8)
        filled = cv2.cvtColor(filled, cv2.COLOR_RGB2BGR)
        result = cv2.resize(filled, (n, n), interpolation=cv2.INTER_CUBIC)[:h, :w]
        return np.where(
            hole[..., None] > 0, result, image
        )  # untouched outside the hole

    def close(self) -> None:
        if self.model:
            self.model.close()

    def __enter__(self) -> Inpainter:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
