"""Local Live (local Whisper -> wake word -> planner), without hardware."""
from __future__ import annotations

import array
import asyncio
import json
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


class FakeWS:
    def __init__(self):
        self.text = []

    async def send(self, message):
        self.text.append(json.loads(message))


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
        stt = ScriptedSTT("Мира, составь план поездки")
        s, seen = make_session(monkeypatch, tmp_path, stt)
        calls = spy_start(s)
        # Explicit local spec: the config default (Gemini Live) must be ignored
        # and no realtime/API key is involved.
        await s.live_start("local:whisper")
        backend = s.live.backend
        assert isinstance(backend, LocalLiveBackend)
        assert backend.wake == "Мира, Мера" and backend.name == "local:whisper"
        assert seen["stt_spec"] == "whisper:small"

        await feed(s)
        await until(lambda: s.tasks.list() and s.current is None and s.job is not None and s.job.done())
        await until(lambda: s.live.user_text == "составь план поездки")

        assert calls == ["составь план поездки"]
        assert s.tasks.list()[-1].title == "составь план поездки"
        assert s.tasks.list()[-1].status == "done"
        assert any(active for _, active in s.live.metrics.speech_events)  # barge-in signal for app TTS
        assert stt.rates and set(stt.rates) == {16000}  # the app's 24 kHz was resampled locally
        await s.live_stop()

    asyncio.run(run())


def test_voice_debug_is_opt_in(monkeypatch, capsys):
    monkeypatch.delenv("SKYWAN_DEBUG_VOICE", raising=False)
    local_live._debug("private phrase")
    assert "private phrase" not in capsys.readouterr().out
    monkeypatch.setenv("SKYWAN_DEBUG_VOICE", "1")
    local_live._debug("private phrase")
    assert "local live: private phrase" in capsys.readouterr().out


def test_followup_echo_guard_does_not_swallow_a_plausible_answer():
    assert local_live._echo_of("Какой текст?", "Какой текст?")
    assert local_live._echo_of("Какой текст?", "какой текс")
    assert not local_live._echo_of("Какой текст?", "какой-то текст")


def test_local_live_takes_the_answer_to_its_question_without_wake_word(monkeypatch, tmp_path):
    async def run():
        stt = ScriptedSTT("Мира, настрой отчёт", "Какой формат?", "подробный")
        s, _ = make_session(monkeypatch, tmp_path, stt, script='say "Какой формат?"\n')
        calls = spy_start(s)
        await s.live_start("local:whisper")
        await feed(s)
        await until(lambda: len(calls) == 1 and s.current is None and s.job is not None and s.job.done())
        await until(lambda: s.live.backend._pending is not None)
        task = s.tasks.list()[0]
        assert task.title == "настрой отчёт"
        assert s.describe(task)["state"] == "done"
        assert s.live.backend._speaking()

        # Skywan's own question coming back through the microphone is not an answer.
        await feed(s)
        await until(lambda: s.live.backend.voice.counts["utterances"] >= 2)
        await asyncio.sleep(0.05)
        assert len(calls) == 1 and s.live.backend._pending is not None

        # Once the spoken question has finished, a normal answer is accepted.
        s.live.backend._tts_until = 0.0
        (tmp_path / "script.txt").write_text('done "набрал"\n', encoding="utf-8")
        await feed(s)
        await until(lambda: len(calls) == 2 and s.current is None and s.job is not None and s.job.done())
        assert calls[1] == (
            "настрой отчёт. Уточнение: ты спросил «Какой формат?», пользователь ответил: "
            "«подробный». Выполни исходную задачу с этим уточнением."
        )
        assert s.tasks.list()[1].title == calls[1]
        await s.live_stop()

    asyncio.run(run())


def test_local_live_asks_for_text_and_types_the_answer_without_a_second_model_turn(monkeypatch, tmp_path):
    async def run():
        stt = ScriptedSTT("Мира, введи текст", "привет")
        s, _ = make_session(monkeypatch, tmp_path, stt)
        calls = spy_start(s)
        typed = []

        def start_instant(text, intent, *args, **kwargs):
            typed.append((text, intent.kind, intent.text))
            return {"task_id": 99, "title": text, "state": "active"}

        s.start_instant = start_instant
        await s.live_start("local:whisper")
        await feed(s)
        await until(lambda: s.live.backend._pending is not None)
        assert calls == []
        assert s.live.backend._pending["kind"] == "type"
        assert s.live.backend._speaking()

        s.live.backend._tts_until = 0.0
        await feed(s)
        await until(lambda: typed)
        assert calls == []
        assert typed == [("Ввести текст: привет", "type", "привет")]
        assert s.live.backend._pending is None
        assert s.live.backend._typed_tail == "привет"
        await s.live_stop()

    asyncio.run(run())


def test_local_live_types_everything_after_the_word_text_in_one_shot(monkeypatch, tmp_path):
    async def run():
        stt = ScriptedSTT("Мира, введи текст.\nПривет, как дела?")
        s, _ = make_session(monkeypatch, tmp_path, stt)
        calls = spy_start(s)
        typed = []

        def start_instant(text, intent, *args, **kwargs):
            typed.append((text, intent.kind, intent.text))
            return {"task_id": 99, "title": text, "state": "active"}

        s.start_instant = start_instant
        await s.live_start("local:whisper")
        await feed(s)
        await until(lambda: typed)
        # Whisper's sentence newline is not a command separator: everything
        # after the keyword is typed as one piece.
        assert calls == ["введи текст. Привет, как дела"]
        assert typed == [("введи текст. Привет, как дела", "type", "Привет, как дела")]
        assert s.live.backend._pending is None
        assert s.live.backend._typed_tail == "Привет, как дела"
        await s.live_stop()

    asyncio.run(run())


def test_default_wake_word_also_accepts_the_whisper_spelling_mera(monkeypatch, tmp_path):
    async def run():
        stt = ScriptedSTT("Мера, введи текст привет")
        s, _ = make_session(monkeypatch, tmp_path, stt)
        typed = []

        def start_instant(text, intent, *args, **kwargs):
            typed.append((intent.kind, intent.text))
            return {"task_id": 99, "title": text, "state": "active"}

        s.start_instant = start_instant
        await s.live_start("local:whisper")
        await feed(s)
        await until(lambda: typed)
        assert typed == [("type", "привет")]
        await s.live_stop()

    asyncio.run(run())


def test_local_live_removes_a_named_suffix_of_text_it_typed(monkeypatch, tmp_path):
    async def run():
        stt = ScriptedSTT("Мира, введи текст привет мир", "Мира, удали текст мир")
        s, _ = make_session(monkeypatch, tmp_path, stt)
        calls = []

        def start_instant(text, intent, *args, **kwargs):
            calls.append((text, intent.kind, intent.text, intent.count))
            return {"task_id": 99, "title": text, "state": "active"}

        s.start_instant = start_instant
        await s.live_start("local:whisper")
        await feed(s)
        await until(lambda: len(calls) == 1)
        assert calls[0][1:3] == ("type", "привет мир")
        assert s.live.backend._typed_tail == "привет мир"

        await feed(s)
        await until(lambda: len(calls) == 2)
        assert calls[1][1:] == ("backspace", "", 4)  # «мир» plus the separator
        assert calls[1][0] == "Удалить текст: мир"
        assert s.live.backend._typed_tail == "привет"
        assert s.live.backend._pending is None
        await s.live_stop()

    asyncio.run(run())


def test_local_live_focuses_the_named_input_field_without_the_planner(monkeypatch, tmp_path):
    async def run():
        stt = ScriptedSTT("Мира, поставь курсор в поле для вода в приложении DeepSeek Harness")
        s, _ = make_session(monkeypatch, tmp_path, stt)
        seen = []
        queries = 0

        async def ax_query(app=None):
            nonlocal queries
            queries += 1
            seen.append(("query", app))
            if queries == 1:
                return []  # Electron builds the AX tree shortly after it is enabled
            return [
                {"role": "AXButton", "label": "Send", "x": 0, "y": 0, "w": 10, "h": 10},
                {"role": "AXTextField", "placeholder": "Search", "x": 0, "y": 0, "w": 100, "h": 20},
                {"role": "AXTextArea", "placeholder": "Отправьте сообщение", "x": 100, "y": 500, "w": 400, "h": 80},
            ]

        async def live_act(lines):
            seen.append(("act", list(lines)))
            return ["click 300 540 (ok)"]

        s.ax_query = ax_query
        s.live_act = live_act
        monkeypatch.setattr(local_live, "enable_manual_accessibility", lambda _app: {"pid": 1})
        monkeypatch.setattr(local_live, "activate_app", lambda _app: {"activated": True})
        calls = spy_start(s)
        await s.live_start("local:whisper")
        await feed(s)
        await until(lambda: any(kind == "act" for kind, _ in seen))
        assert seen == [("query", "DeepSeek Harness"), ("query", "DeepSeek Harness"), ("act", ["click 300 540"])]
        assert calls == []
        assert s.live.backend._pending is None
        await s.live_stop()

    asyncio.run(run())


def test_local_live_activates_a_named_app_without_the_planner(monkeypatch, tmp_path):
    async def run():
        stt = ScriptedSTT("Мира, сделай активным приложение Orca")
        s, _ = make_session(monkeypatch, tmp_path, stt)
        activated = []
        monkeypatch.setattr(local_live, "activate_app", lambda app: activated.append(app) or {"pid": 123, "app": app})
        calls = spy_start(s)
        await s.live_start("local:whisper")
        await feed(s)
        await until(lambda: activated)
        assert activated == ["Orca"]
        assert calls == []
        assert s.live.backend._typed_tail is None
        await s.live_stop()

    asyncio.run(run())


def test_speech_without_the_wake_word_never_reaches_the_planner(monkeypatch, tmp_path):
    async def run():
        stt = ScriptedSTT("сделай заметку", "Компьютер, составь список покупок")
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
        assert calls == ["составь список покупок"]
        assert s.tasks.list()[-1].title == "составь список покупок"
        await s.live_stop()

    asyncio.run(run())


def test_russian_stop_word_cancels_the_running_local_live_task(monkeypatch, tmp_path):
    async def run():
        stt = ScriptedSTT("Мира, составь план поездки", "Мира, стоп")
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
        stt = ScriptedSTT("Мира, составь план поездки", "Мира, составь список покупок")
        s, _ = make_session(monkeypatch, tmp_path, stt, ttft_ms=5000)
        await s.live_start("local:whisper")
        await feed(s)
        await until(lambda: s.job is not None and not s.job.done())
        assert len(s.tasks.list()) == 1

        await feed(s)
        await until(lambda: s.live.backend.voice.counts["utterances"] >= 2)
        await until(lambda: len(s.tasks.list()) == 2 and s.current is not None)
        tasks = s.tasks.list()
        assert [t.title for t in tasks] == ["составь план поездки", "составь список покупок"]
        assert s.describe(tasks[0])["state"] == "stopped"
        assert s.describe(tasks[1])["state"] == "active"
        await s.stop()
        await s.live_stop()

    asyncio.run(run())


def test_local_live_voice_orca_uses_the_configured_bridge_and_reports_status(monkeypatch, tmp_path):
    from skywan.orca_bridge import OrcaReceipt
    import skywan.server.session as session_module

    async def run():
        calls = []

        async def fake_send(text, *, config, runner=None, timeout_s=12.0, status_timeout_s=6.0, dry_run=False):
            calls.append((text, dry_run))
            return OrcaReceipt(target="orca_session_id:abc", request_id="req-42")

        monkeypatch.setattr(session_module, "send_orca_instruction", fake_send)
        stt = ScriptedSTT("Мира, попроси Orca создать заметку: отпуск")
        s, _ = make_session(monkeypatch, tmp_path, stt)
        s.modes.add("background")
        s.mode = "background"
        ws = FakeWS()
        s.ws = ws
        await s.live_start("local:whisper")
        await feed(s)
        await until(lambda: calls and s.tasks.list() and s.current is None and s.job is not None and s.job.done())
        assert calls == [("создать заметку: отпуск", False)]
        says = [event["data"]["text"] for event in ws.text if event["type"] == "say"]
        assert "Orca: поручение отправлено (запрос req-42)" in says
        assert any(event["type"] == "task.updated" and event["data"]["state"] == "done" for event in ws.text)
        await s.live_stop()

    asyncio.run(run())


def test_local_live_orca_without_target_is_a_clear_error(monkeypatch, tmp_path):
    async def run():
        stt = ScriptedSTT("Мира, попроси Orca создать заметку: отпуск")
        s, _ = make_session(monkeypatch, tmp_path, stt)
        ws = FakeWS()
        s.ws = ws
        await s.live_start("local:whisper")
        await feed(s)
        await until(lambda: s.tasks.list() and s.current is None and s.job is not None and s.job.done())
        errors = [event["data"]["message"] for event in ws.text if event["type"] == "error"]
        assert errors and "orca_target" in errors[-1] and "~/.config/skywan/config.toml" in errors[-1]
        await s.live_stop()

    asyncio.run(run())
