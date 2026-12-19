"""llama.cpp vision-language models, run by the ``llama-mtmd-cli`` program (ADR 0002, 0013).

One call per question, as a subprocess: no server, no daemon. ``llama-cpp-python`` is not
used: the only build installable on the reference Mac (0.3.16) embeds a llama.cpp too old
for Qwen3-VL. The model files stay in the OS file cache between calls, so a warm load
takes about a second.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .. import EmbedkitError

PROGRAM = "llama-mtmd-cli"
CONTEXT = 4096  # tokens; the model's own default (262 k) would reserve ~7 GB of cache


class LlamaCppError(EmbedkitError):
    """The program is missing or failed; the message is in French."""


def find_program() -> str:
    """``llama-mtmd-cli`` next to this Python first (``bin/`` of a conda env or a venv,
    ``Scripts/`` or ``Library/bin/`` on Windows), then on the PATH."""
    name = PROGRAM + (".exe" if os.name == "nt" else "")
    prefix = Path(sys.prefix)
    for folder in (prefix / "bin", prefix / "Scripts", prefix / "Library" / "bin"):
        local = folder / name
        if local.is_file() and os.access(local, os.X_OK):
            return str(local)
    found = shutil.which(PROGRAM)
    if not found:
        raise LlamaCppError(
            f"{PROGRAM} introuvable : installez llama.cpp "
            "(conda install -c conda-forge llama.cpp, ou les binaires publiés par "
            "llama.cpp, dossier ajouté au PATH)."
        )
    return found


class MtmdModel:
    """A GGUF language model and its vision projector, asked one image at a time."""

    def __init__(
        self,
        model: str | os.PathLike,
        mmproj: str | os.PathLike,
        threads: int | None = None,
        image_tokens: int = 128,
        program: str | None = None,
    ):
        self.model = Path(model)
        self.mmproj = Path(mmproj)
        self.threads = threads
        self.image_tokens = image_tokens
        self.program = program

    def command(
        self,
        image: str | os.PathLike,
        prompt: str,
        schema: dict | None = None,
        max_tokens: int = 256,
    ) -> list[str]:
        from ..hardware import probe

        cmd = [
            self.program or find_program(),
            "-m", str(self.model), "--mmproj", str(self.mmproj),
            "--image", str(image), "-p", prompt,
            "--temp", "0", "--seed", "0", "-n", str(max_tokens),
            "-t", str(self.threads or max(1, probe().physical_cores)),
            "-c", str(CONTEXT), "--image-max-tokens", str(self.image_tokens),
        ]  # fmt: skip
        if schema is not None:
            cmd += ["--json-schema", json.dumps(schema)]
        return cmd

    def ask(
        self,
        image: str | os.PathLike,
        prompt: str,
        schema: dict | None = None,
        max_tokens: int = 256,
        timeout: float = 600,
    ) -> str:
        """The model's answer to ``prompt`` about the image file (text on stdout)."""
        try:
            out = subprocess.run(
                self.command(image, prompt, schema, max_tokens),
                capture_output=True,
                text=True,
                encoding="utf-8",  # llama.cpp writes UTF-8, whatever the code page
                errors="replace",
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise LlamaCppError(
                f"{PROGRAM} : pas de réponse en {timeout:.0f} s"
            ) from exc
        if out.returncode:
            last = (out.stderr.strip().splitlines() or ["erreur inconnue"])[-1]
            raise LlamaCppError(f"{PROGRAM} a échoué : {last}")
        return out.stdout.strip()

    def close(self) -> None:
        """Nothing stays loaded between calls (kept for the EK-7 interface)."""
