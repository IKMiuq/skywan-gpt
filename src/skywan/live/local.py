"""Local, always-on Live: microphone -> local Whisper -> wake word -> planner.

This is the Live transport for ``local:<model>`` sessions.  It deliberately
reuses the same pieces as ``skywan run --voice --continuous``:

    mic PCM -> EnergyVAD -> local Whisper -> wake word -> Session.start()

Only the text after the wake word goes to the selected planner (for example
ChatGPT plan).  No realtime audio/video provider is contacted and no
``GEMINI_API_KEY`` or ``OPENAI_API_KEY`` is needed.  Screen frames still reach
the local brain, so the planner can act on them as usual, but this backend
never forwards them anywhere itself.

The class implements the small backend surface consumed by ``LiveAgent``.
Final addressed utterances directly call the same ``Session.start`` used by
typed requests, which keeps task state, safety checks, confirmations and the
client command path identical.  Barge-in uses the planner's soft interrupt:
speech first pauses a running task; a new addressed request then replaces it,
while a stop word cancels it.  Unaddressed speech lets the task resume.
"""
from __future__ import annotations

import asyncio
import difflib
import os
import re
import time
from typing import AsyncIterator, Sequence

from .. import instant
from ..ax_access import activate_app, enable_manual_accessibility
from ..audio.continuous import STOP, ContinuousVoice, media_pause_word, stop_word
from ..audio.stt import make_stt
from ..types import Frame, ToolSpec
from .base import LiveEvent, resample_pcm16

RATE = 16000
FOLLOW_UP_WINDOW_S = 45.0


def _debug(message: str) -> None:
    """Opt-in local diagnosis; off unless the owner started with this flag."""
    if os.environ.get("SKYWAN_DEBUG_VOICE") == "1":
        print(f"local live: {message}", flush=True)


class _DebugSTT:
    """Log the audio duration and text returned by the local recognizer."""

    def __init__(self, inner):
        self.inner = inner
        self.name = inner.name
        self.supports_partials = getattr(inner, "supports_partials", True)

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        try:
            text = await self.inner.transcribe(pcm, rate)
        except Exception as exc:
            _debug(f"stt failed: {type(exc).__name__}: {str(exc)[:200]}")
            raise
        _debug(f"stt {len(pcm) / 2 / rate:.2f}s at {rate}Hz -> {text!r}")
        return text


def _question_said(said: Sequence[str]) -> str:
    """The last spoken question, if the planner ended its turn by asking one."""
    for line in reversed(said):
        text = " ".join(line.split())
        if "?" in text or "？" in text:
            return text
    return ""


def _words(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


def _echo_of(question: str, heard: str) -> bool:
    """Whether `heard` is Skywan's own spoken question coming back via the mic."""
    q, h = _words(question), _words(heard)
    if not q or not h:
        return False
    # Be strict: "какой-то текст" is a plausible answer to "Какой текст?",
    # while the echo repeats the question (possibly with one recognition slip).
    if q == h:
        return True
    return len(h) >= max(3, int(len(q) * 0.9)) and difflib.SequenceMatcher(None, q, h).ratio() >= 0.92


def _follow_up_task(previous: str, question: str, answer: str) -> str:
    """Carry the clarification into the planner: Session.start is one-shot."""
    previous = " ".join(previous.split())
    question = " ".join(question.split())
    answer = " ".join(answer.split())
    return (
        f"{previous[:300]}. Уточнение: ты спросил «{question[:200]}», пользователь ответил: "
        f"«{answer}». Выполни исходную задачу с этим уточнением."
    )


def _tts_seconds(text: str) -> float:
    """Upper estimate of the on-device speech duration for `text`.

    Calibrated against the Russian macOS voice at the app's default rate
    (0.853 s for «Какой текст?», 3.49 s for a 46-character sentence). The
    small margin covers synthesizer start-up, so the app is not interrupted
    while it is still saying a question.
    """
    if not text.strip():
        return 0.0
    return min(30.0, 0.35 + 0.065 * len(text) + 0.035 * len(text.split()))


class LocalLiveBackend:
    """Local Whisper + VAD + wake word behind the LiveAgent interface."""

    def __init__(
        self,
        config,
        session,
        *,
        model: str = "local",
        wake: str | None = None,
        silence_ms: int | None = None,
    ):
        self.config = config
        self.session = session
        self.model = model or "local"
        self.name = f"local:{self.model}"
        self.max_fps = 1.0
        self.audio_rate = 24000
        self.prefers_crops = False
        self.idle_s = 0.0
        self.wake = (wake or getattr(config, "live_wake", "") or "Мира").strip() or "Мира"
        wake_words = [part.strip() for part in self.wake.split(",") if part.strip()]
        if any(part.casefold() == "мира" for part in wake_words) and not any(
            part.casefold() == "мера" for part in wake_words
        ):
            wake_words.append("Мера")  # a frequent Russian Whisper spelling of the default
        self.wake = ", ".join(wake_words) or "Мира"
        self.silence_ms = int(silence_ms if silence_ms is not None else getattr(config, "live_silence_ms", 800))
        self.stt = None
        self.voice: ContinuousVoice | None = None
        self._audio: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._events: asyncio.Queue[LiveEvent | None] = asyncio.Queue()
        self._worker: asyncio.Task | None = None
        self._closed = False
        self._turn_seq = 0
        self._pending: dict[str, float | str] | None = None
        self._typed_tail: str | None = None  # the last text Skywan typed here
        self._tts_until = 0.0
        self._started_in_tts = False

    # ------------------------------------------------------------ lifecycle
    async def connect(self, system: str, tools: Sequence[ToolSpec]) -> None:
        if self._closed:
            raise RuntimeError("local live backend is closed")
        if self._worker is not None:
            return
        # This is intentionally not cfg.stt: normal push-to-talk may use a cloud
        # recognizer, while local Live must work without any API key. Do not put
        # the wake word in Whisper's prompt: on near-silence Whisper can echo its
        # prompt back, which would look exactly like a wake-word command.
        stt = make_stt(getattr(self.config, "local_live_stt", "whisper:small"), self.config)
        if os.environ.get("SKYWAN_DEBUG_VOICE") == "1":
            stt = _DebugSTT(stt)
        self.stt = stt
        self.voice = ContinuousVoice(
            self._source(),
            self.stt,
            wake=self.wake,
            end_of_speech_s=max(0.8, self.silence_ms / 1000),
            max_utterance_s=60.0,  # long dictation such as a paragraph to type
            on_speech_start=self._speech_started,
        )
        _debug(f"listening for wake word={self.wake!r} stt={self.stt.name}")
        self._worker = asyncio.create_task(self._run_voice(), name="skywan-local-live")

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.voice is not None:
            self.voice.stop()
        self._audio.put_nowait(None)
        if self._worker is not None:
            self._worker.cancel()
            await asyncio.gather(self._worker, return_exceptions=True)
            self._worker = None
        self._events.put_nowait(None)

    # ------------------------------------------------------------- playback
    def note_say(self, text: str) -> None:
        """`Session.emit('say')` tells us what the app is about to voice."""
        seconds = _tts_seconds(text)
        if seconds:
            self._tts_until = max(time.monotonic(), self._tts_until) + seconds
            _debug(f"speech window {seconds:.2f}s for {text!r}")

    def _speaking(self) -> bool:
        return time.monotonic() < self._tts_until

    # ------------------------------------------------------------- transport
    async def send_audio(self, pcm: bytes, rate: int) -> None:
        if self._closed or not pcm:
            return
        # The app sends 24 kHz for realtime backends; Whisper and the continuous
        # voice pipeline use 16 kHz.  One 40 ms chunk becomes 30 ms here.
        if rate != RATE:
            pcm = resample_pcm16(pcm, rate, RATE)
        if pcm:
            self._audio.put_nowait(pcm)

    async def send_frame(self, frame: Frame, note: str = "") -> bool:
        # Frames stay in the local Session ring for the planner.  A local
        # backend must never ship them to a realtime provider.
        return False

    async def send_text(self, text: str) -> None:
        """No model conversation to accept notes for; kept for LiveBackend."""
        return None

    async def send_tool_result(self, call_id: str, name: str, result: dict) -> None:
        return None

    async def events(self) -> AsyncIterator[LiveEvent]:
        while True:
            event = await self._events.get()
            if event is None:
                return
            yield event

    # ---------------------------------------------------------------- voice
    async def _source(self) -> AsyncIterator[tuple[bytes, int]]:
        while True:
            pcm = await self._audio.get()
            if pcm is None:
                return
            yield pcm, RATE

    def _running(self) -> bool:
        job = self.session.job
        return job is not None and not job.done()

    def _speech_started(self) -> None:
        """Pause a running planner softly; only a real request replaces it."""
        _debug("speech started (VAD)")
        self._started_in_tts = self._speaking()
        if self._started_in_tts:
            # Do not tell the client to stop speaking: this is its own voice
            # arriving through the microphone, not the user interrupting.
            return
        # Let the client stop its local TTS as soon as the user starts talking,
        # the same barge-in the realtime backends get from their VAD events.
        self._events.put_nowait(LiveEvent("activity", active=True))
        brain = getattr(self.session, "current_brain", None)
        if brain is not None and self._running():
            brain.interrupt("voice: the user started speaking")

    def _since_speech(self) -> float:
        return self.voice.since_speech() if self.voice is not None else 0.0

    async def _stop_current(self) -> None:
        if self._running():
            await self.session.stop()
            await self.session.label("Listening")
        else:
            # No job to cancel; drop a stale soft-interrupt flag left by speech start.
            brain = getattr(self.session, "current_brain", None)
            if brain is not None and brain.interrupted.is_set():
                brain.interrupted.clear()

    async def _submit(self, text: str, *, base_task: str | None = None) -> None:
        """Run the text through the ordinary Session task path.

        A new final request replaces a running task; this is the barge-in end
        of the contract.  Session.start handles instant commands before any
        planner call, so those still skip the model.
        """
        s = self.session
        self._turn_seq += 1
        turn_seq = self._turn_seq
        self._pending = None  # a new user turn supersedes an unanswered question
        if self._running():
            await s.stop()
        try:
            await s.start(text)
        except ValueError:
            # The previous job may have finished between the check and start.
            if self._running():
                await s.stop()
                await s.start(text)
            else:
                raise
        brain = getattr(s, "current_brain", None)
        if brain is not None:
            # The planner waits for real silence after a soft interrupt.
            brain.user_idle = self._since_speech
            job = s.job
            if job is not None:
                job.add_done_callback(
                    lambda done, b=brain, seq=turn_seq, base=base_task or text: self._finished(done, b, seq, base)
                )

    def _finished(self, job: asyncio.Task, brain, seq: int, base_task: str) -> None:
        """After a spoken question, allow one answer without the wake word."""
        if seq != self._turn_seq or job.cancelled():
            return
        question = _question_said(brain.said)
        if question:
            self._pending = {
                "kind": "question",
                "question": question,
                "base_task": base_task,
                "expires": time.monotonic() + FOLLOW_UP_WINDOW_S,
            }
            _debug(f"waiting for an answer to {question!r}")

    def _pending_follow_up(self) -> dict[str, float | str] | None:
        pending = self._pending
        if pending is None:
            return None
        if time.monotonic() >= float(pending["expires"]):
            self._pending = None
            return None
        return pending

    async def _submit_type(self, text: str) -> None:
        """Type the answer directly; no second model turn can loop on it."""
        s = self.session
        self._turn_seq += 1
        self._pending = None
        self._typed_tail = text
        if self._running():
            await s.stop()
        s.start_instant(f"Ввести текст: {text}", instant.Intent("type", text=text))

    async def _delete_text(self, target: str) -> bool:
        """Delete a suffix of the text Skywan just typed, character-exactly."""
        typed = self._typed_tail
        if not typed or not typed.casefold().endswith(target.casefold()):
            return False
        remove = len(target)
        prefix = typed[:-len(target)]
        if prefix and prefix[-1].isspace():
            remove += 1  # do not leave a dangling separator before the cut
            prefix = prefix[:-1]
        s = self.session
        self._turn_seq += 1
        self._pending = None
        if self._running():
            await s.stop()
        self._typed_tail = prefix or None
        s.start_instant(f"Удалить текст: {target}", instant.Intent("backspace", count=remove))
        return True

    async def _focus_input(self, app: str | None, hint: str | None = None) -> bool:
        """Find the most likely input field through AX and click it."""
        s = self.session
        target_app = app
        if not target_app:
            front = self.session.state.get("frontmost_app") if isinstance(self.session.state, dict) else None
            if front and str(front).casefold() not in {"skywan", "ai.skywan.app"}:
                target_app = str(front)
        if target_app:
            _debug(f"manual AX enable for {target_app}: {enable_manual_accessibility(target_app)}")
            _debug(f"activate for input focus {target_app}: {activate_app(target_app)}")
            await asyncio.sleep(0.25)
        text_roles = {"AXTextField", "AXTextArea", "AXSearchField", "AXComboBox"}
        hints = ("сообщ", "ввод", "введите", "спрос", "ask", "message", "prompt", "search", "поиск")
        hint_tokens = set(re.findall(r"\w+", hint.casefold())) if hint else set()
        candidates = []
        for attempt in range(6):
            try:
                elements = await s.ax_query(target_app) or []
            except Exception as exc:
                _debug(f"input focus query failed: {type(exc).__name__}: {str(exc)[:160]}")
                return False
            candidates = []
            for element in elements:
                if not isinstance(element, dict) or element.get("role") not in text_roles:
                    continue
                try:
                    x, y, w, h = (int(element.get(k, 0) or 0) for k in ("x", "y", "w", "h"))
                except (TypeError, ValueError):
                    continue
                if w <= 1 or h <= 1:
                    continue
                label = " ".join(
                    str(element.get(k) or "") for k in ("title", "label", "placeholder", "id", "value")
                ).casefold()
                matched = len(hint_tokens & set(re.findall(r"\w+", label)))
                candidates.append(
                    (matched, any(token in label for token in hints), w * h, x, y, w, h, element.get("role"))
                )
                _debug(
                    f"AX text candidate {element.get('role')} at {x},{y} {w}x{h} "
                    f"label={label[:80]!r} hint_matches={matched}"
                )
            _debug(
                f"AX query for {target_app or 'the frontmost app'} attempt {attempt + 1}: "
                f"{len(elements)} elements, {len(candidates)} text fields"
            )
            if candidates:
                break
            await asyncio.sleep(0.35)
        if not candidates:
            return False
        candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        _, _, _, x, y, w, h, role = candidates[0]
        cx, cy = x + w // 2, y + h // 2
        self._turn_seq += 1
        self._pending = None
        if self._running():
            await s.stop()
        try:
            result = await s.live_act([f"click {cx} {cy}"])
        except Exception as exc:
            _debug(f"input focus click failed: {type(exc).__name__}: {str(exc)[:160]}")
            return False
        _debug(f"focused {role} at {cx},{cy} -> {result}")
        return not any(
            word in str(item).lower()
            for item in (result or [])
            for word in ("error", "denied", "busy", "no_target_app", "off_target")
        )

    async def _run_voice(self) -> None:
        assert self.voice is not None
        try:
            async for utterance in self.voice.events():
                _debug(
                    f"utterance addressed={utterance.addressed} command={utterance.is_command!r} "
                    f"text={utterance.text!r}"
                )
                # Whisper puts a newline between sentences; voice commands are
                # one line and everything after «текст» is literal body text.
                text = " ".join(utterance.text.split())
                if self._started_in_tts:
                    _debug(f"ignored speech from the playback window: {text!r}")
                    continue
                if self._closed:
                    continue
                if utterance.is_command == STOP:
                    self._pending = None
                    await self._events.put(LiveEvent("transcript_in", text=text, final=True))
                    if self._running():
                        await self._stop_current()
                    elif media_pause_word(text):
                        # No Skywan task is active: "stop" is the quick media
                        # pause (Space), never a planner call.
                        await self._submit("пауза")
                    continue
                if not text:
                    continue
                pending = self._pending_follow_up()
                if not utterance.addressed and pending is None:
                    continue
                if pending is not None and not utterance.addressed and stop_word(text):
                    self._pending = None
                    _debug("follow-up cancelled")
                    continue
                # An explicit wake-word instant command starts a new task; all
                # other speech while a question is pending is its answer, with
                # or without the wake word.
                new_command = utterance.addressed and utterance.is_command is not None
                if pending is not None and not new_command:
                    if _echo_of(str(pending["question"]), text):
                        _debug("ignored our own question echoed back by the microphone")
                        continue
                    self._pending = None
                    await self._events.put(LiveEvent("transcript_in", text=text, final=True))
                    try:
                        if pending.get("kind") == "type":
                            _debug(f"typing the answer {text!r}")
                            await self._submit_type(text)
                        else:
                            follow_up = _follow_up_task(
                                str(pending["base_task"]), str(pending["question"]), text
                            )
                            _debug(f"follow-up answer {text!r} -> {follow_up!r}")
                            self._typed_tail = None
                            await self._submit(follow_up, base_task=str(pending["base_task"]))
                    except Exception as exc:
                        message = f"Local voice could not start the task: {type(exc).__name__}: {str(exc)[:160]}"
                        _debug(message)
                        await self._events.put(LiveEvent("error", text=message))
                        await self.session.emit("error", code="live", message=message)
                    continue
                if utterance.addressed:
                    app_to_activate = instant.activate_app_command(text)
                    if app_to_activate is not None:
                        self._turn_seq += 1
                        self._pending = None
                        self._typed_tail = None
                        if self._running():
                            await self._stop_current()
                        await self._events.put(LiveEvent("transcript_in", text=text, final=True))
                        result = activate_app(app_to_activate)
                        _debug(f"activate app {app_to_activate!r}: {result}")
                        if result.get("pid"):
                            await self.session.emit(
                                "live.transcript", role="agent", text=f"Активно: {result.get('app') or app_to_activate}.",
                                final=True,
                            )
                        else:
                            await self.session.emit(
                                "say", text=f"Не нашла приложение {app_to_activate}. Проверьте название и повторите."
                            )
                        continue
                    focus, app = instant.focus_input_command(text)
                    if focus:
                        _debug(f"focus input field in {app or 'the frontmost app'}")
                        if await self._focus_input(app, instant.focus_input_hint(text)):
                            await self._events.put(LiveEvent("transcript_in", text=text, final=True))
                            self._typed_tail = None
                            await self.session.emit(
                                "live.transcript", role="agent", text="Курсор в поле ввода.", final=True
                            )
                            continue
                        _debug("AX input focus unavailable; falling back to the planner")
                    target = instant.delete_text_target(text)
                    if target is not None:
                        await self._events.put(LiveEvent("transcript_in", text=text, final=True))
                        _debug(f"delete text suffix {target!r} from {self._typed_tail!r}")
                        if not await self._delete_text(target):
                            await self.session.emit(
                                "say",
                                text="Я могу удалить только текст в конце введённого мной. "
                                "Скажите «очисти поле», чтобы удалить всё.",
                            )
                        continue
                    if instant.asks_for_text(text):
                        if self._running():
                            await self._stop_current()
                        self._turn_seq += 1
                        self._pending = {
                            "kind": "type",
                            "question": "Какой текст?",
                            "base_task": text,
                            "expires": time.monotonic() + FOLLOW_UP_WINDOW_S,
                        }
                        await self._events.put(LiveEvent("transcript_in", text=text, final=True))
                        _debug(f"asking which text to type after {text!r}")
                        await self.session.emit("say", text="Какой текст?")
                        continue
                    intent = instant.match(text)
                    if intent is not None and intent.kind == "type":
                        self._typed_tail = intent.text
                    else:
                        self._typed_tail = None
                # Show exactly what the planner receives: wake word removed.
                await self._events.put(LiveEvent("transcript_in", text=text, final=True))
                try:
                    _debug(f"submit {text!r}")
                    await self._submit(text)
                except Exception as exc:
                    message = f"Local voice could not start the task: {type(exc).__name__}: {str(exc)[:160]}"
                    _debug(message)
                    await self._events.put(LiveEvent("error", text=message))
                    await self.session.emit("error", code="live", message=message)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            message = f"Local voice stopped: {type(exc).__name__}: {str(exc)[:160]}"
            await self._events.put(LiveEvent("error", text=message))
        finally:
            self._events.put_nowait(None)


def create(model: str, config, **kwargs):
    """Factory used by :func:`skywan.live.make_backend`."""
    session = kwargs.pop("session", None)
    if session is None:
        raise ValueError("local live needs the Session it runs in")
    wake = kwargs.pop("wake", None)
    silence_ms = kwargs.pop("silence_ms", None)
    return LocalLiveBackend(config, session, model=model, wake=wake, silence_ms=silence_ms)
