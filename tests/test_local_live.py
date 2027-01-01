"""Local Live (local Whisper -> wake word -> planner), without hardware."""
from __future__ import annotations

import array
import asyncio
import math
from io import BytesIO

from PIL import Image

from skywan.config import Config
from skywan.live import local as local_live
from skywan.live.local import LocalLiveBackend
from skywan.server.session import HEADER, Session
from skywan.types import Frame


def jpeg(w=320, h=200):
    b = BytesIO()
    Image.new("RGB", (w, h), "black").save(b, "JPEG")
    return b.getvalue()


def tone(seconds, amp=0.3, rate=24000):
    a = array.array("h", (int(amp * 32767 * math.sin(2 * math.pi * 220 * i / rate))
                          for i in range(int(seconds * rate))))
    return a.tobytes()


def silence(seconds, rate=24000):
    return b"\0" * (int(seconds * rate) * 2)


class ScriptedSTT:
    name = "scripted-local"
    supports_partials = False

    def __init__(self, *texts):
        self.texts = list(texts)
        self.rates = []

    async def transcribe(self, pcm, rate):
        self.rates.append(rate)
        return self.texts.pop(0) if self.texts else ""


async def until(pred, timeout=5.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while not pred():
        assert asyncio.get_running_loop().time() < deadline, "condition not reached in time"
        await asyncio.sleep(0.005)


async def feed(session, text="Мира, открой браузер", *, chunk_ms=40):
    """One voiced utterance followed by enough silence to close the VAD."""
    pcm = tone(0.6) + silence(1.2)
    step = 24000 * chunk_ms // 1000 * 2
    for i in range(0, len(pcm), step):
        session.media(HEADER.pack(2, 0.0, 0) + pcm[i:i + step])
        await asyncio.sleep(0.002)


def make_session(monkeypatch, tmp_path, stt, *, script='done "готово"\n', ttft_ms=None):
    script_file = tmp_path / "script.txt"
    script_file.write_text(script, encoding="utf-8")
    monkeypatch.setenv("SKYWAN_FAKE_SCRIPT_FILE", str(script_file))
    if ttft_ms is not None:
        monkeypatch.setenv("SKYWAN_FAKE_TTFT_MS", str(ttft_ms))
    seen = {}

    def fake_stt(spec, config):
        seen["stt_spec"] = spec
        return stt

    monkeypatch.setattr(local_live, "make_stt", fake_stt)
    # Mirror the app's defaults: the decider is OpenAI, but local Live must
    # start and run with neither OpenAI nor Gemini keys in the environment.
    for key in ("OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    cfg = Config(provider="fake:local-live", decider="openai:gpt-6-luna", grounder="",
                 live_provider="gemini-live:gemini-4-live", local_live_stt="whisper:small")
    s = Session(cfg)
    s.ring.push(Frame(jpeg(), 320, 200, s.clock.now()))
    return s, seen


def spy_start(s):
    calls = []
    original = s.start

    async def start(text, *args, **kwargs):
        calls.append(text)
        return await original(text, *args, **kwargs)

    s.start = start
    return calls


def test_local_live_uses_local_whisper_and_strips_the_default_wake_word(monkeypatch, tmp_path):
    async def run():
        stt = ScriptedSTT("Мира, открой браузер")
        s, seen = make_session(monkeypatch, tmp_path, stt)
        calls = spy_start(s)
        # Explicit local spec: the config default (Gemini Live) must be ignored
        # and no realtime/API key is involved.
        await s.live_start("local:whisper")
        backend = s.live.backend
        assert isinstance(backend, LocalLiveBackend)
        assert backend.wake == "Мира" and backend.name == "local:whisper"
        assert seen["stt_spec"] == "whisper:small"

        await feed(s)
        await until(lambda: s.tasks.list() and s.current is None and s.job is not None and s.job.done())
        await until(lambda: s.live.user_text == "открой браузер")

        assert calls == ["открой браузер"]
        assert s.tasks.list()[-1].title == "открой браузер"
        assert s.tasks.list()[-1].status == "done"
        assert stt.rates and set(stt.rates) == {16000}  # the app's 24 kHz was resampled locally
        await s.live_stop()

    asyncio.run(run())


def test_speech_without_the_wake_word_never_reaches_the_planner(monkeypatch, tmp_path):
    async def run():
        stt = ScriptedSTT("открой браузер", "Компьютер, открой калькулятор")
        s, _ = make_session(monkeypatch, tmp_path, stt)
        calls = spy_start(s)
        # The custom wake word also proves the default is replaceable and
        # matching is case-insensitive/Unicode-aware.
        await s.live_start("local:whisper", "компьютер")
        await feed(s)
        await until(lambda: s.live.backend.voice.counts["utterances"] >= 1)
        await asyncio.sleep(0.05)
        assert calls == [] and s.job is None

        await feed(s)
        await until(lambda: s.tasks.list() and s.current is None and s.job is not None and s.job.done())
        assert calls == ["открой калькулятор"]
        assert s.tasks.list()[-1].title == "открой калькулятор"
        await s.live_stop()

    asyncio.run(run())


def test_russian_stop_word_cancels_the_running_local_live_task(monkeypatch, tmp_path):
    async def run():
        stt = ScriptedSTT("Мира, открой браузер", "Мира, стоп")
        s, _ = make_session(monkeypatch, tmp_path, stt, ttft_ms=5000)
        await s.live_start("local:whisper")
        await feed(s)
        await until(lambda: s.job is not None and not s.job.done())
        assert len(s.tasks.list()) == 1

        await feed(s)
        await until(lambda: s.live.backend.voice.counts["utterances"] >= 2)
        await until(lambda: s.job is not None and s.job.done())
        assert len(s.tasks.list()) == 1
        assert s.describe(s.tasks.list()[0])["state"] == "stopped"
        assert s.current is None
        await s.live_stop()

    asyncio.run(run())


def test_new_addressed_request_replaces_the_running_local_live_task(monkeypatch, tmp_path):
    async def run():
        stt = ScriptedSTT("Мира, открой браузер", "Мира, открой калькулятор")
        s, _ = make_session(monkeypatch, tmp_path, stt, ttft_ms=5000)
        await s.live_start("local:whisper")
        await feed(s)
        await until(lambda: s.job is not None and not s.job.done())
        assert len(s.tasks.list()) == 1

        await feed(s)
        await until(lambda: s.live.backend.voice.counts["utterances"] >= 2)
        await until(lambda: len(s.tasks.list()) == 2 and s.current is not None)
        tasks = s.tasks.list()
        assert [t.title for t in tasks] == ["открой браузер", "открой калькулятор"]
        assert s.describe(tasks[0])["state"] == "stopped"
        assert s.describe(tasks[1])["state"] == "active"
        await s.stop()
        await s.live_stop()

    asyncio.run(run())
