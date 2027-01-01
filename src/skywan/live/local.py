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
import os
from typing import AsyncIterator, Sequence

from ..audio.continuous import STOP, ContinuousVoice, media_pause_word
from ..audio.stt import make_stt
from ..types import Frame, ToolSpec
from .base import LiveEvent, resample_pcm16

RATE = 16000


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
        self.silence_ms = int(silence_ms if silence_ms is not None else getattr(config, "live_silence_ms", 800))
        self.stt = None
        self.voice: ContinuousVoice | None = None
        self._audio: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._events: asyncio.Queue[LiveEvent | None] = asyncio.Queue()
        self._worker: asyncio.Task | None = None
        self._closed = False

    # ------------------------------------------------------------ lifecycle
    async def connect(self, system: str, tools: Sequence[ToolSpec]) -> None:
        if self._closed:
            raise RuntimeError("local live backend is closed")
        if self._worker is not None:
            return
        # This is intentionally not cfg.stt: normal push-to-talk may use a cloud
        # recognizer, while local Live must work without any API key. Put the
        # configured wake word in the prompt too: a custom word may otherwise be
        # transcribed phonetically and never match.
        prompt = os.environ.get("SKYWAN_WHISPER_PROMPT") or getattr(self.config, "stt_prompt", "") or ""
        if self.wake and self.wake.casefold() not in prompt.casefold():
            prompt = f"{self.wake}, {prompt}".strip(", ")
        stt = make_stt(
            getattr(self.config, "local_live_stt", "whisper:small"), self.config, initial_prompt=prompt or None
        )
        if os.environ.get("SKYWAN_DEBUG_VOICE") == "1":
            stt = _DebugSTT(stt)
        self.stt = stt
        self.voice = ContinuousVoice(
            self._source(),
            self.stt,
            wake=self.wake,
            end_of_speech_s=max(0.8, self.silence_ms / 1000),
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

    async def _submit(self, text: str) -> None:
        """Run the text through the ordinary Session task path.

        A new final request replaces a running task; this is the barge-in end
        of the contract.  Session.start handles instant commands before any
        planner call, so those still skip the model.
        """
        s = self.session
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

    async def _run_voice(self) -> None:
        assert self.voice is not None
        try:
            async for utterance in self.voice.events():
                _debug(
                    f"utterance addressed={utterance.addressed} command={utterance.is_command!r} "
                    f"text={utterance.text!r}"
                )
                if self._closed or not utterance.addressed:
                    continue
                if utterance.is_command == STOP:
                    await self._events.put(LiveEvent("transcript_in", text=utterance.text, final=True))
                    if self._running():
                        await self._stop_current()
                    elif media_pause_word(utterance.text):
                        # No Skywan task is active: "stop" is the quick media
                        # pause (Space), never a planner call.
                        await self._submit("пауза")
                    continue
                if not utterance.text:
                    continue
                # Show exactly what the planner receives: wake word removed.
                await self._events.put(LiveEvent("transcript_in", text=utterance.text, final=True))
                try:
                    _debug(f"submit {utterance.text!r}")
                    await self._submit(utterance.text)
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
