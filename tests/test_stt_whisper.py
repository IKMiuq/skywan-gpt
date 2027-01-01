"""Local Whisper STT adapter (no key). Uses the installed CLI when there is one."""
import shutil
import wave

import pytest

from skywan.audio import stt as stt_module
from skywan.audio.stt import WhisperCLI, make_stt, mlx_whisper_model, pcm_to_wav
from skywan.config import Config


def test_make_stt_whisper_spec(monkeypatch):
    monkeypatch.setenv("SKYWAN_WHISPER_CLI", "/usr/bin/true")
    stt = make_stt("whisper:small", Config())
    assert isinstance(stt, WhisperCLI) and stt.model == "small" and stt.name == "whisper:small"


def test_missing_cli_is_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.delenv("SKYWAN_WHISPER_CLI", raising=False)
    monkeypatch.setattr(shutil, "which", lambda _: None)
    monkeypatch.setattr(stt_module.sys, "executable", str(tmp_path / "bin" / "python"))
    with pytest.raises(RuntimeError, match="no local Whisper"):
        WhisperCLI("small")


def test_whisper_cli_is_found_beside_the_venv_python(monkeypatch, tmp_path):
    """The app starts .venv/bin/python without activating it: its bin is not on PATH."""
    bindir = tmp_path / "venv" / "bin"
    bindir.mkdir(parents=True)
    exe = bindir / "mlx_whisper"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    monkeypatch.delenv("SKYWAN_WHISPER_CLI", raising=False)
    monkeypatch.setattr(stt_module.sys, "executable", str(bindir / "python"))
    monkeypatch.setattr(stt_module.shutil, "which", lambda _name: None)
    assert stt_module.local_whisper_cli() == str(exe)
    assert WhisperCLI("small").cli == str(exe)


def test_mlx_whisper_maps_short_model_names():
    assert mlx_whisper_model("small") == "mlx-community/whisper-small-mlx"
    assert mlx_whisper_model("large-v3-turbo") == "mlx-community/whisper-large-v3-turbo"
    # Explicit repos and local paths pass through unchanged.
    assert mlx_whisper_model("org/custom-whisper") == "org/custom-whisper"
    assert mlx_whisper_model("/models/whisper") == "/models/whisper"


def test_whisper_cli_passes_mlx_repo_not_short_alias(monkeypatch):
    import asyncio

    seen = {}

    class Proc:
        returncode = 0

        async def communicate(self):
            return b"", b""

    async def fake_exec(*cmd, **kwargs):
        seen["cmd"] = cmd
        return Proc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    stt = WhisperCLI("small", cli="/tmp/mlx_whisper")
    assert asyncio.run(stt.transcribe(b"\0\0" * 160, 16000)) == ""
    cmd = list(seen["cmd"])
    assert cmd[cmd.index("--model") + 1] == "mlx-community/whisper-small-mlx"


@pytest.mark.skipif(not shutil.which("whisper"), reason="openai-whisper CLI not installed")
def test_real_whisper_transcribes_a_wav(tmp_path):
    """Real: 1.5 s of a 440 Hz tone is silence for Whisper (empty or short)."""
    import asyncio
    import math
    import struct

    pcm = b"".join(struct.pack("<h", int(2000 * math.sin(2 * math.pi * 440 * t / 16000))) for t in range(24000))
    assert pcm_to_wav(pcm, 16000)[:4] == b"RIFF"
    stt = WhisperCLI("small")  # cached on this Mac; tiny would download
    text = asyncio.run(stt.transcribe(pcm, 16000))
    assert isinstance(text, str) and len(text) < 40
    assert stt.last_ms > 0
