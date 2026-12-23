"""Tests for the ONNX runtime, the depth task and the bench (tiny generated models, no network)."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
import pytest
import yaml
from onnx import TensorProto, helper

from embedkit import EmbedkitError, licenses, store
from embedkit.bench import measure, run_isolated
from embedkit.cli import main
from embedkit.registry import Registry
from embedkit.runtimes.onnx import OnnxModel, RuntimeLoadError
from embedkit.tasks import DepthEstimator, resolve_model

REAL_CACHE = store.cache_dir()  # where the real models of this machine are


def toy_depth_model(path: Path) -> Path:
    """[1,3,H,W] -> mean over channels -> [1,H,W]: brighter = 'closer' (disparity)."""
    x = helper.make_tensor_value_info(
        "pixel_values", TensorProto.FLOAT, [1, 3, "h", "w"]
    )
    y = helper.make_tensor_value_info(
        "predicted_depth", TensorProto.FLOAT, [1, "h", "w"]
    )
    node = helper.make_node(
        "ReduceMean", ["pixel_values"], ["predicted_depth"], axes=[1], keepdims=0
    )
    graph = helper.make_graph([node], "toy_depth", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, path)
    return path


def install_toy(
    folder: Path, model_id: str = "toy-depth", commercial=True, tier: int = 1
) -> str:
    """Write a manifest for the toy model and place the file in the (isolated) cache."""
    src = toy_depth_model(folder / f"{model_id}.onnx")
    data = {
        "id": model_id,
        "task": "depth",
        "tier": tier,
        "runtime": "onnx",
        "source": {"repo": "org/toy", "file": "model.onnx", "revision": "b" * 40},
        "sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "size_mb": 0.001,
        "license": {"code": "MIT", "weights": "MIT", "commercial": commercial},
        "io": {
            "input": {
                "name": "pixel_values",
                "size": 28,
                "mean": [0, 0, 0],
                "std": [1, 1, 1],
            }
        },
    }
    (folder / f"{model_id}.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    m = Registry([folder], include_builtin=False).get(model_id)
    dest = store.model_path(m)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(src.read_bytes())
    return model_id


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv(store.ENV_CACHE, str(tmp_path / "cache"))
    monkeypatch.setenv(
        store.ENV_OFFLINE, "1"
    )  # nothing in these tests may touch the network
    for var in ("EMBEDKIT_MODELS_PATH", licenses.ENV_ALLOW):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def models(tmp_path) -> Path:
    folder = tmp_path / "models"
    folder.mkdir()
    return folder


def image_with_bright_bottom(h: int = 60, w: int = 40) -> np.ndarray:
    img = np.full((h, w, 3), 30, np.uint8)
    img[h // 2 :] = 220
    return img


# --- runtime ------------------------------------------------------------------------


@pytest.mark.parametrize("engine", ["onnxruntime", "opencv", "auto"])
def test_engines_agree(tmp_path, engine):
    path = toy_depth_model(tmp_path / "m.onnx")
    x = np.random.default_rng(1).standard_normal((1, 3, 8, 6)).astype(np.float32)
    with OnnxModel(path, engine) as model:
        out = model.run(x)[0]
        assert model.engine == ("onnxruntime" if engine == "auto" else engine)
    assert np.allclose(np.squeeze(out), x.mean(axis=1)[0], atol=1e-5)
    assert model.engine is None  # closed


def test_fallback_to_opencv_when_onnxruntime_missing(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)  # import fails
    model = OnnxModel(toy_depth_model(tmp_path / "m.onnx")).load()
    assert model.engine == "opencv"
    assert "repli sur OpenCV DNN" in capsys.readouterr().err


def test_unloadable_model(tmp_path):
    bad = tmp_path / "bad.onnx"
    bad.write_bytes(b"not onnx")
    with pytest.raises(RuntimeLoadError, match="Impossible de charger"):
        OnnxModel(bad).load()
    with pytest.raises(RuntimeLoadError, match="introuvable"):
        OnnxModel(tmp_path / "missing.onnx").load()


def test_lazy_loading(tmp_path):
    model = OnnxModel(toy_depth_model(tmp_path / "m.onnx"))
    assert model.engine is None
    model.run(np.zeros((1, 3, 4, 4), np.float32))
    assert model.engine == "onnxruntime"


# --- model choice -------------------------------------------------------------------


def test_resolve_model(models):
    install_toy(models)
    install_toy(models, "nc-depth", commercial=False, tier=2)
    reg = Registry([models], include_builtin=False)
    assert resolve_model("depth", tier=2, registry=reg).id == "toy-depth"  # nc skipped
    assert (
        resolve_model("depth", tier=2, registry=reg, allow_noncommercial=True).id
        == "nc-depth"
    )
    assert resolve_model("depth", tier=0, registry=reg) is None
    with pytest.raises(licenses.LicenseError):
        resolve_model("depth", model="nc-depth", registry=reg)
    with pytest.raises(EmbedkitError, match="sert à la tâche"):
        resolve_model("ocr", model="toy-depth", registry=reg)


def test_offline_skips_models_not_installed(models):
    install_toy(models)
    reg = Registry([models], include_builtin=False)
    store.model_path(reg.get("toy-depth")).unlink()
    assert resolve_model("depth", tier=1, registry=reg) is None


# --- depth task ---------------------------------------------------------------------


def test_depth_with_model(models):
    install_toy(models)
    img = image_with_bright_bottom()
    with DepthEstimator.load(
        tier=1, registry=Registry([models], include_builtin=False)
    ) as est:
        assert est.tier == 1
        d = est(img)
    assert d.shape == img.shape[:2] and d.dtype == np.float32
    assert 0.0 <= d.min() and d.max() <= 1.0
    assert d[-5:].mean() > 0.9 and d[:5].mean() < 0.1  # bright bottom = closest


def test_depth_classic_tier0():
    est = DepthEstimator.load(tier=0, registry=Registry(include_builtin=False))
    d = est(np.zeros((10, 4, 3), np.uint8))
    assert est.tier == 0 and d[0, 0] == 0.0 and d[-1, 0] == 1.0


def test_depth_rejects_bad_image(models):
    install_toy(models)
    est = DepthEstimator.load(
        tier=1, registry=Registry([models], include_builtin=False)
    )
    with pytest.raises(ValueError):
        est(np.zeros((10, 10), np.uint8))


# --- bench --------------------------------------------------------------------------


def test_bench_in_process_and_isolated(models):
    install_toy(models)
    m = Registry([models], include_builtin=False).get("toy-depth")
    r = measure(m, runs=3)
    assert (
        r["engine"] == "onnxruntime"
        and r["infer_ms"] >= 0
        and r["input"] == [1, 3, 28, 28]
    )
    r = run_isolated(m, runs=2, models_path=[str(models)])
    assert "error" not in r and r["peak_ram_mb"] > 0


def test_cli_bench(models, capsys):
    install_toy(models)
    assert main(["--models-path", str(models), "models", "bench", "--runs", "2"]) == 0
    out = capsys.readouterr().out
    assert "toy-depth" in out and "onnxruntime" in out


# --- real model (local only) --------------------------------------------------------


def _real_depth_installed() -> bool:
    try:
        m = Registry().get("depth-anything-v2-small")
    except EmbedkitError:
        return False
    return (REAL_CACHE / m.id / m.source.revision[:12] / m.filename).is_file()


@pytest.mark.skipif(
    not _real_depth_installed(),
    reason="Depth Anything V2 Small non installé (embedkit models pull)",
)
def test_real_depth_anything(monkeypatch):
    monkeypatch.setenv(store.ENV_CACHE, str(REAL_CACHE))
    img = image_with_bright_bottom(200, 150)
    img[: img.shape[0] // 2] = 30
    with DepthEstimator.load(model="depth-anything-v2-small") as est:
        d = est(img)
    assert d.shape == (200, 150) and np.isfinite(d).all()


# --- OCR task -----------------------------------------------------------------------


def test_reverse_arabic_runs_keeps_latin_forward():
    from embedkit.tasks.ocr import reverse_arabic_runs

    # model output is in visual order: Arabic letters come reversed, Latin runs do not
    assert reverse_arabic_runs("ريمب") == "بمير"
    assert reverse_arabic_runs("ابCash") == "Cashبا"
    assert reverse_arabic_runs("Hello") == "Hello"
    assert (
        reverse_arabic_runs("Are you profitable?") == "Are you profitable?"
    )  # LTR line untouched


def test_ctc_decode_merges_repeats_and_drops_blanks():
    from embedkit.tasks.ocr import ctc_decode

    charset = ["<blank>", "a", "b", " "]
    path = [1, 1, 0, 1, 2, 2, 0, 0, 3]  # a a _ a b b _ _ space -> "aab "
    probs = np.full((len(path), 4), 0.01, np.float32)
    for t, i in enumerate(path):
        probs[t, i] = 0.97
    text, conf = ctc_decode(probs, charset)
    assert text == "aab " and conf > 0.9


def test_text_recognizer_tier0_returns_nothing():
    from embedkit.tasks import TextRecognizer

    rec = TextRecognizer.load(tier=0, registry=Registry(include_builtin=False))
    assert rec.tier == 0 and rec(np.full((20, 60), 255, np.uint8)) == ("", 0.0)


def test_ctc_emissions_keep_the_frame_of_each_character():
    from embedkit.tasks.ocr import ctc_emissions

    charset = ["<blank>", "a", "b", " "]
    path = [0, 1, 1, 0, 2, 3]
    probs = np.full((len(path), 4), 0.01, np.float32)
    for t, i in enumerate(path):
        probs[t, i] = 0.97
    assert [(t, c) for t, c, _ in ctc_emissions(probs, charset)] == [
        (1, "a"),
        (4, "b"),
        (5, " "),
    ]


class _FakeLines:
    """Stands for a TextRecognizer: answers a fixed LineReading."""

    def __init__(self, chars, frames, reversed_runs, tier=1):
        self.chars, self.frames = chars, frames
        self.reversed_runs, self.tier = reversed_runs, tier

    def read(self, line):
        from embedkit.tasks.ocr import LineReading, reverse_arabic_runs

        text = "".join(c for _, c, _ in self.chars)
        text = reverse_arabic_runs(text) if self.reversed_runs else text
        return LineReading(text, 0.9, self.chars, self.frames)

    def close(self):
        pass


def _chars(text, start, prob=0.95):
    return [(start + 2 * k, c, prob) for k, c in enumerate(text)]


def test_mixed_reading_takes_latin_words_and_numbers_from_the_latin_model():
    from embedkit.tasks import MixedTextRecognizer

    # the line drawn (left to right): "14 ... دينار ... Cash"; the Arabic model reads the
    # Arabic, misreads the number and mangles the Latin word; the Latin model reads the
    # Arabic as spaces
    arabic = _FakeLines(
        _chars("C", 0) + _chars(" ", 4) + _chars("رانيد", 10) + _chars(" ", 22),
        frames=30,
        reversed_runs=True,
    )
    latin = _FakeLines(
        _chars("Cash", 0) + _chars(" ", 9) + _chars("14", 25, prob=0.6),
        frames=30,
        reversed_runs=False,
    )
    rec = MixedTextRecognizer(arabic, latin)  # type: ignore[arg-type]
    text, conf = rec(np.full((20, 60), 255, np.uint8))
    assert text == "14 دينار Cash" and conf > 0.5


def test_mixed_reading_ignores_unsure_or_lone_latin_letters():
    from embedkit.tasks import MixedTextRecognizer

    arabic = _FakeLines(_chars("رانيد", 0), frames=12, reversed_runs=True)
    latin = _FakeLines(
        _chars("J", 0) + _chars(" ", 2) + _chars("Ab", 6, prob=0.4),
        frames=12,
        reversed_runs=False,
    )
    rec = MixedTextRecognizer(arabic, latin)  # type: ignore[arg-type]
    assert rec(np.full((20, 60), 255, np.uint8))[0] == "دينار"


def test_mixed_reading_falls_back_to_the_main_model():
    from embedkit.tasks import MixedTextRecognizer

    arabic = _FakeLines(_chars("رانيد", 0), frames=12, reversed_runs=True)
    other_frames = _FakeLines(_chars("Cash", 0), frames=20, reversed_runs=False)
    line = np.full((20, 60), 255, np.uint8)
    assert MixedTextRecognizer(arabic, None)(line)[0] == "دينار"  # type: ignore[arg-type]
    assert MixedTextRecognizer(arabic, other_frames)(line)[0] == "دينار"  # type: ignore[arg-type]


def test_mixed_reading_tier0_returns_nothing():
    from embedkit.tasks import MixedTextRecognizer

    rec = MixedTextRecognizer.load(tier=0, registry=Registry(include_builtin=False))
    assert rec.tier == 0 and rec(np.full((20, 60), 255, np.uint8)) == ("", 0.0)


@pytest.mark.skipif(
    not store.is_installed(Registry().get("paddleocr-latin-v5-rec")),
    reason="modèle OCR latin non installé (embedkit models pull paddleocr-latin-v5-rec)",
)
def test_latin_model_reads_french_and_numbers(monkeypatch):
    from embedkit.tasks import TextRecognizer

    monkeypatch.setenv(store.ENV_CACHE, str(REAL_CACHE))
    line = np.full((60, 420), 255, np.uint8)
    cv2.putText(line, "Commande 300", (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0,), 3)
    with TextRecognizer.load(model="paddleocr-latin-v5-rec") as rec:
        text, conf = rec(line)
    assert "300" in text and "Comm" in text and conf > 0.8


# --- inpainting task ----------------------------------------------------------------


def _picture_with_hole():
    img = np.zeros((120, 160, 3), np.uint8)
    img[:, :80] = (200, 50, 50)
    img[:, 80:] = (50, 50, 200)
    mask = np.zeros((120, 160), np.uint8)
    mask[40:80, 60:100] = 1
    img[40:80, 60:100] = (0, 255, 0)  # what must disappear
    return img, mask


def test_inpainter_tier0_fills_only_the_hole():
    from embedkit.tasks import Inpainter

    img, mask = _picture_with_hole()
    inp = Inpainter.load(tier=0, registry=Registry(include_builtin=False))
    out = inp(img, mask)
    assert inp.tier == 0 and out.shape == img.shape
    assert out[60, 70, 1] < 200  # the green patch is gone
    assert np.array_equal(out[mask == 0], img[mask == 0])  # untouched elsewhere
    assert np.array_equal(inp(img, np.zeros_like(mask)), img)


def test_inpainter_rejects_bad_input():
    from embedkit.tasks import Inpainter

    inp = Inpainter.load(tier=0, registry=Registry(include_builtin=False))
    with pytest.raises(ValueError):
        inp(np.zeros((10, 10), np.uint8), np.zeros((10, 10), np.uint8))
    with pytest.raises(ValueError):
        inp(np.zeros((10, 10, 3), np.uint8), np.zeros((5, 5), np.uint8))


def _real_migan_installed() -> bool:
    try:
        m = Registry().get("migan-512")
    except EmbedkitError:
        return False
    return (REAL_CACHE / m.id / m.source.revision[:12] / m.filename).is_file()


@pytest.mark.skipif(
    not _real_migan_installed(),
    reason="MI-GAN non installé (embedkit models pull migan-512)",
)
def test_real_migan_fills_the_hole(monkeypatch):
    from embedkit.tasks import Inpainter

    monkeypatch.setenv(store.ENV_CACHE, str(REAL_CACHE))
    img, mask = _picture_with_hole()
    with Inpainter.load(model="migan-512") as inp:
        out = inp(img, mask)
    assert out[60, 70, 1] < 150  # no more bright green
    assert np.array_equal(out[mask == 0], img[mask == 0])


class _FixedNet:
    """A stand-in for LaMa: checks its 512x512 inputs, fills everything with grey."""

    def __init__(self):
        self.seen = None

    def run(self, feeds):
        self.seen = feeds
        return [np.full((1, 3, 512, 512), 128.0, np.float32)]


def test_a_fixed_size_network_gets_a_square_and_fills_only_the_hole():
    from embedkit.tasks import Inpainter
    from embedkit.tasks.inpaint import FIXED

    lama = Registry().get("lama-512")
    assert lama.io["input"]["image"] == FIXED
    inp = Inpainter(None)
    inp.manifest, inp.model = lama, _FixedNet()
    img, mask = _picture_with_hole()  # 120x160: not a square
    out = inp(img, mask)
    image, hole = inp.model.seen["image"], inp.model.seen["mask"]
    assert image.shape == (1, 3, 512, 512) and image.dtype == np.float32
    assert 0.0 <= image.min() and image.max() <= 1.0
    assert hole.shape == (1, 1, 512, 512) and set(np.unique(hole)) == {0.0, 1.0}
    assert out.shape == img.shape
    assert (out[50:70, 70:90] == 128).all()  # the hole: what the network gave
    assert np.array_equal(out[mask == 0], img[mask == 0])  # untouched elsewhere


def test_lama_is_never_chosen_on_its_own():
    """Unknown commercial terms: never picked automatically; MI-GAN stays the default."""
    from embedkit import licenses

    lama = Registry().get("lama-512")
    assert lama.license.commercial is None
    with pytest.raises(licenses.LicenseError):
        licenses.check(lama, allow_noncommercial=False)


def _real_lama_installed() -> bool:
    try:
        m = Registry().get("lama-512")
    except EmbedkitError:
        return False
    return (REAL_CACHE / m.id / m.source.revision[:12] / m.filename).is_file()


@pytest.mark.skipif(
    not _real_lama_installed(),
    reason="LaMa non installé (embedkit models pull lama-512 --allow-noncommercial)",
)
def test_real_lama_fills_the_hole(monkeypatch):
    from embedkit.tasks import Inpainter

    monkeypatch.setenv(store.ENV_CACHE, str(REAL_CACHE))
    img, mask = _picture_with_hole()
    with Inpainter.load(model="lama-512", allow_noncommercial=True) as inp:
        out = inp(img, mask)
    assert out[60, 70, 1] < 150  # no more bright green
    assert np.array_equal(out[mask == 0], img[mask == 0])


# --- segmentation -----------------------------------------------------------------------


def _picture_with_disc() -> np.ndarray:
    img = np.full((160, 200, 3), (200, 180, 160), np.uint8)
    img[::8] = (190, 170, 150)  # faint texture in the background
    import cv2

    cv2.circle(img, (100, 80), 40, (30, 40, 220), -1)
    return img


def test_segmenter_tier0_cuts_the_clicked_object():
    from embedkit.tasks import Segmenter

    seg = Segmenter.load(tier=0, registry=Registry(include_builtin=False))
    img = _picture_with_disc()
    emb = seg.embed(img)
    masks, scores = seg.segment(emb, points=[(100, 80, 1)], box=(50, 30, 150, 130))
    assert seg.tier == 0 and masks.shape == (1, 160, 200) and scores.shape == (1,)
    assert masks[0, 80, 100] == 1 and masks[0, 5, 5] == 0
    assert masks[0].sum() < 2 * 3.1416 * 40 * 40  # roughly the disc, not the box
    masks, _ = seg.segment(emb, points=[(100, 80, 1)])  # a click alone works too
    assert masks[0, 80, 100] == 1


def test_segmenter_rejects_empty_prompts():
    from embedkit.tasks import Segmenter

    seg = Segmenter.load(tier=0, registry=Registry(include_builtin=False))
    with pytest.raises(ValueError):
        seg.segment(seg.embed(_picture_with_disc()))
    with pytest.raises(ValueError):
        seg.embed(np.zeros((10, 10), np.uint8))


def _real_mobilesam_installed() -> bool:
    try:
        m = Registry().get("mobilesam")
    except EmbedkitError:
        return False
    folder = REAL_CACHE / m.id / m.source.revision[:12]
    return (folder / m.filename).is_file() and all(
        (folder / Path(e.file).name).is_file() for e in m.extras
    )


@pytest.mark.skipif(
    not _real_mobilesam_installed(),
    reason="MobileSAM non installé (embedkit models pull mobilesam)",
)
def test_real_mobilesam_cuts_the_clicked_object(monkeypatch):
    from embedkit.tasks import Segmenter

    monkeypatch.setenv(store.ENV_CACHE, str(REAL_CACHE))
    with Segmenter.load(model="mobilesam") as seg:
        img = _picture_with_disc()
        masks, scores = seg.segment(seg.embed(img), points=[(100, 80, 1)])
    assert masks.shape[1:] == (160, 200) and len(scores) == len(masks)
    best = masks[int(scores.argmax())]
    assert best[80, 100] == 1 and best[5, 5] == 0


def test_cpu_provider_by_default(tmp_path, monkeypatch):
    from embedkit.runtimes.onnx import ENV_PROVIDERS

    path = toy_depth_model(tmp_path / "m.onnx")
    monkeypatch.delenv(ENV_PROVIDERS, raising=False)
    model = OnnxModel(path, engine="onnxruntime")
    model.load()
    assert model._session.get_providers() == ["CPUExecutionProvider"]
    monkeypatch.setenv(ENV_PROVIDERS, "NoSuchProvider")  # unknown: back to the CPU
    other = OnnxModel(path, engine="onnxruntime")
    other.load()
    assert other._session.get_providers() == ["CPUExecutionProvider"]
