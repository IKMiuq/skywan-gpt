"""Local Whisper STT adapter (no key). Uses the installed CLI when there is one."""
import asyncio
import os
import shutil
import wave
from pathlib import Path

import pytest

from skywan.audio import stt as stt_module
from skywan.audio.stt import WhisperCLI, make_stt, mlx_whisper_model, normalize_transcript, pcm_to_wav
from skywan.config import Config


def _write_fake_transcript(cmd, text=""):
    """Put the result file where the real Whisper CLI would have written it."""
    if "--output-dir" in cmd:
        directory = Path(cmd[cmd.index("--output-dir") + 1])
    elif "--output_dir" in cmd:
        directory = Path(cmd[cmd.index("--output_dir") + 1])
    else:
        directory = Path(cmd[cmd.index("-of") + 1]).parent
    (directory / "audio.txt").write_text(text, encoding="utf-8")


def test_make_stt_whisper_spec(monkeypatch):
    monkeypatch.setenv("SKYWAN_WHISPER_CLI", "/usr/bin/true")
    stt = make_stt("whisper:small", Config())
    assert isinstance(stt, WhisperCLI) and stt.model == "small" and stt.name == "whisper:small"


def test_defaults_are_local_whisper_small_in_russian(monkeypatch):
    monkeypatch.setenv("SKYWAN_WHISPER_CLI", "/usr/bin/true")
    for key in ("SKYWAN_WHISPER_LANGUAGE", "SKYWAN_WHISPER_PROMPT"):
        monkeypatch.delenv(key, raising=False)
    cfg = Config()
    assert (cfg.stt, cfg.stt_language) == ("whisper:small", "ru")
    assert "Orca" in cfg.stt_prompt and "YouTube" in cfg.stt_prompt
    stt = make_stt(cfg.stt, cfg)
    assert stt.language == "ru" and stt.initial_prompt == cfg.stt_prompt


def test_russian_brand_aliases_fix_local_transcripts():
    assert normalize_transcript("попроси орку открыть ютуб и чат гпт") == "попроси Orca открыть YouTube и ChatGPT"
    assert normalize_transcript("дип сик и заметка") == "DeepSeek и заметка"
    # Whisper with the Latin brand prompt often produces mixed scripts.
    assert normalize_transcript("попроси Orку и Oркой") == "попроси Orca и Orca"
    # Whole words only; ordinary Russian text is not rewritten.
    assert normalize_transcript("оркестр, орки и ютубчик") == "оркестр, орки и ютубчик"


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


def test_clean_path_launch_still_finds_mlx_whisper_in_this_venv(monkeypatch):
    """Finder starts the app without activation, SKYWAN_* variables or a user PATH."""
    import sys
    from pathlib import Path

    expected = Path(sys.executable).parent / "mlx_whisper"
    if not expected.is_file():
        pytest.skip("mlx-whisper is not installed in this test venv")
    monkeypatch.setenv("PATH", "/usr/bin:/bin:/usr/sbin:/sbin")
    monkeypatch.delenv("SKYWAN_WHISPER_CLI", raising=False)
    assert WhisperCLI("small").cli == str(expected)


def test_mlx_whisper_maps_short_model_names():
    assert mlx_whisper_model("small") == "mlx-community/whisper-small-mlx"
    assert mlx_whisper_model("large-v3-turbo") == "mlx-community/whisper-large-v3-turbo"
    # Explicit repos and local paths pass through unchanged.
    assert mlx_whisper_model("org/custom-whisper") == "org/custom-whisper"
    assert mlx_whisper_model("/models/whisper") == "/models/whisper"


def test_whisper_cli_passes_mlx_repo_not_short_alias(monkeypatch):
    seen = {}

    class Proc:
        returncode = 0

        async def communicate(self):
            return b"", b""

    async def fake_exec(*cmd, **kwargs):
        seen["cmd"] = cmd
        _write_fake_transcript(cmd)
        return Proc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    stt = WhisperCLI("small", cli="/tmp/mlx_whisper")
    assert asyncio.run(stt.transcribe(b"\0\0" * 160, 16000)) == ""
    cmd = list(seen["cmd"])
    assert cmd[cmd.index("--model") + 1] == "mlx-community/whisper-small-mlx"


def test_whisper_prompt_reaches_an_adapter_that_supports_it(monkeypatch):
    seen = []

    class Proc:
        returncode = 0

        async def communicate(self):
            return b"", b""

    async def fake_exec(*cmd, **kwargs):
        seen.append(list(cmd))
        _write_fake_transcript(cmd)
        return Proc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    mlx = WhisperCLI("small", cli="/tmp/mlx_whisper", language="ru", initial_prompt="Orca, ChatGPT, YouTube")
    legacy = WhisperCLI("small", cli="/tmp/whisper", language="ru", initial_prompt="Orca, ChatGPT, YouTube")
    asyncio.run(mlx.transcribe(b"\0\0" * 160, 16000))
    asyncio.run(legacy.transcribe(b"\0\0" * 160, 16000))
    assert "--language" in seen[0] and "ru" in seen[0]
    assert seen[0][seen[0].index("--initial-prompt") + 1] == "Orca, ChatGPT, YouTube"
    assert seen[1][seen[1].index("--initial_prompt") + 1] == "Orca, ChatGPT, YouTube"


def test_whisper_child_gets_local_tools_with_a_clean_app_path(monkeypatch, tmp_path):
    """Finder gives the brain /usr/bin:/bin:...; ffmpeg lives in Homebrew."""
    seen = {}

    class Proc:
        returncode = 0

        async def communicate(self):
            return b"", b""

    async def fake_exec(*cmd, **kwargs):
        _write_fake_transcript(cmd, "Мира, открой браузер.")
        seen["env"] = kwargs["env"]
        return Proc()

    tools = tmp_path / "tools"
    tools.mkdir()
    ffmpeg = tools / "ffmpeg"
    ffmpeg.write_text("#!/bin/sh\n")
    ffmpeg.chmod(0o755)
    monkeypatch.setenv("PATH", "/usr/bin:/bin:/usr/sbin:/sbin")
    monkeypatch.setattr(stt_module, "whisper_tool_dirs", lambda: [str(tools)])
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    stt = WhisperCLI("small", cli="/tmp/mlx_whisper")
    assert asyncio.run(stt.transcribe(b"\0\0" * 160, 16000)) == "Мира, открой браузер."
    child_path = seen["env"]["PATH"].split(os.pathsep)
    assert child_path[:4] == ["/usr/bin", "/bin", "/usr/sbin", "/sbin"]
    assert str(tools) in child_path
    assert shutil.which("ffmpeg", path=seen["env"]["PATH"]) == str(ffmpeg)


def test_whisper_missing_transcript_is_an_error_not_silence(monkeypatch):
    """mlx_whisper exits 0 after skipping the file when ffmpeg is absent."""
    class Proc:
        returncode = 0

        async def communicate(self):
            return b"", b"Skipping audio.wav due to FileNotFoundError: ffmpeg"

    async def fake_exec(*cmd, **kwargs):
        return Proc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    stt = WhisperCLI("small", cli="/tmp/mlx_whisper")
    with pytest.raises(RuntimeError, match="ffmpeg"):
        asyncio.run(stt.transcribe(b"\0\0" * 160, 16000))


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
