"""Tests for the JSON schema check and the vision-language task (fake program offline)."""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import numpy as np
import pytest

from embedkit import store
from embedkit.registry import Registry
from embedkit.runtimes.llamacpp import (
    CONTEXT,
    CPU_ONLY,
    LlamaCppError,
    MtmdModel,
    exit_code,
    failure_line,
)
from embedkit.schema import SchemaError, validate
from embedkit.tasks.vlm import VLM, VLMError

SCHEMA = {
    "type": "object",
    "properties": {
        "speaker": {"type": ["string", "null"], "maxLength": 10},
        "emotion": {"enum": ["joy", "anger"]},
        "pause": {"type": "number", "minimum": 0, "maximum": 3},
        "sfx": {"type": "array", "items": {"type": "string"}, "maxItems": 2},
    },
    "required": ["speaker", "emotion"],
    "additionalProperties": False,
}


def test_schema_accepts_and_refuses():
    validate({"speaker": None, "emotion": "joy", "pause": 1, "sfx": ["door"]}, SCHEMA)
    bad = [
        ({"emotion": "joy"}, "manquant"),
        ({"speaker": "x", "emotion": "calm"}, "hors de la liste"),
        ({"speaker": 3, "emotion": "joy"}, "type attendu"),
        ({"speaker": "x" * 11, "emotion": "joy"}, "trop long"),
        ({"speaker": "x", "emotion": "joy", "pause": 4}, "supérieur"),
        ({"speaker": "x", "emotion": "joy", "pause": True}, "type attendu"),
        ({"speaker": "x", "emotion": "joy", "sfx": ["a", "b", "c"]}, "trop d'éléments"),
        ({"speaker": "x", "emotion": "joy", "sfx": [1]}, r"sfx\[0\]"),
        ({"speaker": "x", "emotion": "joy", "mood": 1}, "inattendu"),
    ]
    for value, message in bad:
        with pytest.raises(SchemaError, match=message):
            validate(value, SCHEMA)


def fake_program(tmp_path: Path, answer: str, code: int = 0) -> str:
    """A stand-in for llama-mtmd-cli: logs its arguments, prints ``answer``."""
    script = tmp_path / "fake-mtmd"
    script.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        f"open({str(tmp_path / 'args.json')!r}, 'w').write(json.dumps(sys.argv[1:]))\n"
        f"sys.stdout.buffer.write({answer!r}.encode('utf-8'))\n"  # as llama.cpp
        "sys.stderr.write('ggml log\\nboom\\n')\n"
        f"sys.exit({code})\n",
        encoding="utf-8",
    )
    if os.name == "nt":  # no shebang on Windows: a .cmd wrapper runs the script
        wrapper = tmp_path / "fake-mtmd.cmd"
        wrapper.write_text(f'@"{sys.executable}" "{script}" %*\n', encoding="utf-8")
        return str(wrapper)
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script)


def fake_vlm(tmp_path: Path, answer: str, code: int = 0) -> VLM:
    vlm = VLM(None)
    vlm.model = MtmdModel(
        "m.gguf", "p.gguf", 2, 96, fake_program(tmp_path, answer, code)
    )
    return vlm


def test_ask_passes_image_prompt_and_schema(tmp_path):
    vlm = fake_vlm(tmp_path, '\n{"speaker": "مريم", "emotion": "joy"}\n')
    image = np.zeros((40, 60, 3), np.uint8)
    assert vlm.ask(image, "Qui parle ?", SCHEMA) == {
        "speaker": "مريم",
        "emotion": "joy",
    }
    args = json.loads((tmp_path / "args.json").read_text())
    opt = dict(zip(args[::2], args[1::2], strict=False))
    assert opt["-m"] == "m.gguf" and opt["--mmproj"] == "p.gguf"
    assert opt["-p"] == "Qui parle ?" and opt["-t"] == "2" and opt["--temp"] == "0"
    assert args[args.index("-c") + 1] == str(CONTEXT)
    assert args[args.index("--image-max-tokens") + 1] == "96"
    assert json.loads(args[args.index("--json-schema") + 1]) == SCHEMA
    start = args.index(CPU_ONLY[0])
    assert args[start : start + len(CPU_ONLY)] == CPU_ONLY  # never on a GPU
    image_path = args[args.index("--image") + 1]
    assert image_path.endswith(".png") and not os.path.exists(image_path)  # cleaned up


def test_ask_without_schema_returns_text(tmp_path):
    vlm = fake_vlm(tmp_path, "Une case de BD.\n")
    assert vlm.ask(np.zeros((8, 8, 3), np.uint8), "Décris") == "Une case de BD."
    assert "--json-schema" not in json.loads((tmp_path / "args.json").read_text())


@pytest.mark.parametrize(
    ("answer", "code", "error", "message"),
    [
        ("pas du json", 0, VLMError, "inutilisable"),
        ('{"speaker": "x", "emotion": "calm"}', 0, VLMError, "hors de la liste"),
        ("", 1, LlamaCppError, "boom"),
    ],
)
def test_bad_answers_raise(tmp_path, answer, code, error, message):
    vlm = fake_vlm(tmp_path, answer, code)
    with pytest.raises(error, match=message):
        vlm.ask(np.zeros((8, 8, 3), np.uint8), "?", SCHEMA)


def test_the_error_line_is_reported_not_the_last_log_line():
    stderr = (
        "1.11.155.958 W ggml_vulkan: Failed to allocate pinned memory\n"
        "1.11.772.943 E ggml_vulkan: device lost on Vulkan0\n"
        "1.11.800.000 I cmn init: llama threadpool init, n_threads = 4\n\n"
    )
    assert failure_line(stderr) == "1.11.772.943 E ggml_vulkan: device lost on Vulkan0"
    assert failure_line("load_model: ok\nsampling\n") == "sampling"
    assert failure_line("") == "erreur inconnue"


def test_windows_crash_codes_are_hexadecimal():
    assert exit_code(3221226505) == "0xC0000409"
    assert exit_code(1) == "1" and exit_code(-11) == "-11"


def test_tier0_has_no_model():
    vlm = VLM.load(tier=0, registry=Registry(include_builtin=False))
    assert vlm.tier == 0 and vlm.ask(np.zeros((8, 8, 3), np.uint8), "?") is None


def test_manifest_declares_the_projector():
    m = Registry().get("qwen3-vl-2b")
    assert (m.task, m.runtime, m.tier, m.license.commercial) == (
        "vlm",
        "llamacpp",
        1,
        True,
    )
    assert store.extra_path(m, "mmproj").name.startswith("mmproj-")


@pytest.mark.skipif(
    not store.is_installed(Registry().get("qwen3-vl-2b")),
    reason="Qwen3-VL non installé",
)
def test_real_qwen3_vl_answers_in_json():
    vlm = VLM.load("qwen3-vl-2b", image_tokens=64)
    image = np.full((200, 200, 3), 255, np.uint8)
    image[50:150, 50:150] = (0, 0, 255)  # a red square (BGR)
    schema = {
        "type": "object",
        "properties": {"color": {"enum": ["red", "green", "blue"]}},
        "required": ["color"],
    }
    assert vlm.ask(image, "What color is the square?", schema, 32) == {"color": "red"}


@pytest.mark.parametrize("folder", ["bin", "Scripts", "Library/bin"])
def test_find_program_next_to_python(tmp_path, monkeypatch, folder):
    from embedkit.runtimes import llamacpp

    name = llamacpp.PROGRAM + (".exe" if os.name == "nt" else "")
    exe = tmp_path / folder / name
    exe.parent.mkdir(parents=True)
    exe.write_text("", encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    assert llamacpp.find_program() == str(exe)
