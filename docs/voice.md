# Voice / 语音

Skywan's `run --voice` records the microphone, transcribes partial results while you talk and plans a task from the final transcript. With `--continuous` the microphone stays open for a hands-free session that works with any chat model (GLM, OpenAI, Anthropic, Gemini, local...): nothing in it needs a realtime API.

## Continuous sessions / 连续对话

```
skywan run --voice --continuous [--provider glm:glm-5.4] [--wake "skywan"] [--end-of-speech 0.8] [--idle-exit 120] [--barge-ack "好的"] [--no-tts]
```

| flag | default | meaning |
|---|---|---|
| `--continuous` | off | the microphone stays open; every utterance becomes a command or a task. With `--voice-file` the WAV file is the microphone (for tests). Does not change the mode: add `--live` to act, otherwise it is a dry run that prints what it would do |
| `--wake WORD[,WORD]` | none | only utterances that contain the wake word go to the agent; the wake word is stripped (`"Hey, skywan, open Safari"` → `open Safari`). Without it, every utterance goes to the agent |
| `--end-of-speech SECONDS` | 0.8 | silence that ends an utterance |
| `--idle-exit SECONDS` | 120 | exit when nothing was said for this long while no task runs (`0` = never) |
| `--barge-ack TEXT` | off | speak this when your speech interrupts a running task, e.g. `好的` |
| `--no-tts` | off | do not speak the model's `say "..."` replies (`say` on macOS, System.Speech on Windows, espeak elsewhere) |

What happens to each utterance, in order:

1. **Stop word** (`停`, `停下`, `等一下`, `暂停`, `stop`, `wait`, `hold on`, `cancel`, `never mind`...): the running task is cancelled, nothing is queued. Phrases that only start like one ("wait for the download to finish") are tasks.
2. **Instant command** (`向下滚动`, `open Safari`, `открой браузер`, `пауза`, `next tab`, `press cmd+t`...; the same grammar as `instant.py`, Chinese and Russian included): runs at once without the model.
3. **Anything else**: a planner task (`brain.run`). Only one task runs at a time; further utterances are queued.

**Barge-in.** The moment you start speaking while a task runs, the brain gets its soft interrupt (the same one typed input triggers: lines in flight are skipped, held keys are released; the kill switch is not used). When the utterance ends, the running task is cancelled and the new one starts; a stop word cancels with nothing queued; speech that is not addressed to the agent (no wake word) lets the task resume. `Esc` twice still stops everything.

**Replies.** `say "..."` lines the model wrote are played through the local TTS after the task. Speaking cuts playback short; a blip that dies out within 150 ms after playback stopped is the speaker's own echo and is dropped, not transcribed into a task.

**Russian quick commands.** `открой браузер` opens Safari directly (the built-in macOS browser) without a planner call; `открой калькулятор` opens Calculator, and similar aliases cover Notes, Terminal, System Settings, Mail, Calendar and Finder. `пауза` / `поставь видео на паузу` sends **Space** without a planner call. A bare `стоп`/`stop`/`pause` cancels a running Skywan task; when no Skywan task is running, it sends the same Space pause for media. This means the media pause stays fast while a video is playing, while a new addressed request still replaces a running task.

## Live in the macOS app: local Whisper + ChatGPT plan

This is the always-on path for the windowed app when **ChatGPT plan** is the selected planner:

1. Install the local Whisper command in the Skywan environment. `make app` installs `mlx-whisper` on Apple Silicon through the `voice` extra; in an existing environment run `.venv/bin/python -m pip install mlx-whisper==0.4.3` (or use `openai-whisper` / `whisper-cli`), and make sure `codex login` is signed in with ChatGPT. `mlx-whisper` and `openai-whisper` also require `ffmpeg` (`brew install ffmpeg`). Skywan adds Homebrew's usual folders to the Whisper process's `PATH`, so Live also works when the app is launched from Finder with a clean `PATH`.
2. In Settings → Models, turn on **Use my ChatGPT plan**. Skywan selects `local:whisper` for Live instead of Gemini Live, so neither `GEMINI_API_KEY` nor `OPENAI_API_KEY` is required.
3. In Settings → Voice → **Live voice**, set the wake word. The default is `Мира`; matching is case-insensitive, and a comma-separated list adds alternatives. The default also accepts `Мера`, a frequent Russian Whisper spelling of it. An empty field falls back to `Мира`.
4. Open the popover and turn **Live** on. The microphone stays open. Audio is segmented by the energy VAD and transcribed on this Mac; only a final transcript containing the wake word is passed to the planner, with the wake word removed.

If the menu-bar icon is hidden under the camera notch because the menu bar is full, turn Live on from a terminal with `open "skywan://live?on=1"` (off: `skywan://live?on=0`, toggle: `skywan://live`). `skywan://settings` opens Settings and `skywan://composer` opens the top bar without needing the icon. These URLs are handled by the running app; no rebuild is needed.

Defaults for the local Live/CLI path are `stt = "whisper:small"`, `stt_language = "ru"`, and a Russian brand prompt (`Orca, ChatGPT, DeepSeek, YouTube, браузер, заметка.`). The prompt is passed to local CLIs that accept it, and [the adapter](../src/skywan/audio/stt.py) also corrects common Cyrillic spellings of those names (`орка → Orca`, `ютуб → YouTube`, `дип сик → DeepSeek`). If `SKYWAN_WHISPER_CLI` is not set, Skywan first checks `PATH`, then the bin folder of the Python interpreter running the brain (`.venv/bin`). This is what makes a normal Finder launch of `Skywan.app` work without activating a venv or setting environment variables.

With ChatGPT plan the app starts the brain with the **local** verifier (`--decider local`): completion checks use the offline decision model, not OpenAI Decisions, so the path needs neither an OpenAI nor a Gemini API key. The `step_done returned no verdict` error means an external verifier was configured but failed to answer; it is unrelated to Whisper or the microphone.

Say **«Мира, открой браузер»** and Safari opens immediately without a planner call. Say **«Мира, пауза»** (or bare **«Мира, стоп»** while no Skywan task runs) to send Space and pause the playing video without a planner call. To bring an app forward without the planner, say **«Мира, сделай активным приложение Orca»** or **«Мира, активируй Orca»**; this works even when the screen frame is stale. To place the caret without clicking, say **«Мира, поставь курсор в поле для ввода»** (optionally **«в приложении DeepSeek Harness»**): Skywan brings the named/frontmost app forward, enables Electron's accessibility tree when needed, finds the likely input field through Accessibility and clicks it, with no planner call. Then to type in one phrase, say **«Мира, введи текст привет»**: everything after the word «текст» is typed literally into the focused field without a planner call, including long dictation (Whisper's sentence newlines are treated as spaces). Say **«Мира, удали текст»** or **«Мира, очисти поле»** to select all and delete the text in the focused field (Undo still works); **«Мира, удали последнее слово»** sends Option-Backspace. To remove a named ending of text Skywan has just typed, say **«Мира, удали текст мир»**: it removes that suffix (and its preceding space) with Backspace; for the whole field use «очисти поле». **«Мира, отправь текст»**, **«Мира, нажми кнопку Отправить»**, **«Мира, нажми на стрелочку рядом с корзиной»** and **«Мира, отправь сообщение по стрелочке рядом с корзиной»** press Return, the standard send shortcut in a focused chat field (no coordinate guessing). Bare **«Мира, введи текст»** still works as a two-step request: Skywan asks «Какой текст?» and the next answer is accepted without the wake word and typed directly. A longer request such as **«Мира, включи видео про …»** goes to the ChatGPT plan planner, which can use the screen to open and play it; a new addressed request replaces a running planner task. A reply with no action is treated as an answer, so a question is not repeated until the turn limit. When the planner asks a question, the next answer is accepted without the wake word for 45 seconds and is attached to the original request as a clarification (say **«стоп»** to cancel that wait). Other speech without the wake word does not reach the planner. While a local spoken question is playing, microphone segments from that playback are ignored, so Skywan neither stops its own question nor mistakes the echo for the user's answer; a matching echo is also rejected after playback. Replies use the voice chosen under Settings → Voice → Spoken replies (on-device by default), are not double-spoken while local Live is active, and stop as soon as the user starts speaking.

Nothing is sent to Gemini Live on this path, and the local backend itself forwards neither mic audio nor screen frames to a realtime provider. As with typed tasks, the planner receives the newest screenshot and the request only when a task runs; with ChatGPT plan that goes through the user's own Codex sign-in. The first real Whisper run downloads its model once; later runs are offline.

**Permissions.** In the app, allow **Microphone** for Live and **Screen Recording** so the planner can see the screen. Acting (typing, clicking, opening apps) also needs **Accessibility**, and global stop/takeover shortcuts need **Input Monitoring** where the app asks for them. A CLI/test process launched without Screen Recording will report `no frames captured`; that is a permission problem, not a speech-to-text problem.

**Shortcut conflict.** Skywan's push-to-talk is **Control-Space**. macOS uses the same default for switching the input source, so if Control-Space opens the Skywan bar instead of switching your keyboard layout, change one of them: either give Skywan another shortcut, or in **System Settings → Keyboard → Keyboard Shortcuts → Input Sources** disable or move "Select the previous input source" away from Control-Space. If the screen has stopped refreshing and tasks report `waiting for a fresh frame`, restart Skywan; a task that needs a fresh screenshot cannot safely use the stale one.

## Orca bridge

An explicitly configured existing Orca agent can receive an instruction through the Orca CLI only (no MCP, no OpenSkydive, no clicks in the Orca window). Keep the real Orca running and pick a dedicated Codex/chat session:

```bash
/Applications/Orca.app/Contents/Resources/bin/orca status
/Applications/Orca.app/Contents/Resources/bin/orca agent list --json
```

Copy the chosen agent's Orca session id into the trusted user config `~/.config/skywan/config.toml`:

```toml
orca_target = "orca_session_id:..."
# Optional; "" means: find `orca` in PATH, then fall back to the Orca.app bundle.
# orca_bin = "/Applications/Orca.app/Contents/Resources/bin/orca"
```

`agent list --json` prints the id as `result.agents[].orcaSessionId` (a UUID); prefix it with `orca_session_id:` in `orca_target`. Restart Skywan (or the standalone brain) after editing the config so the new value is loaded. Do not put the handle in the voice request or commit the config with private data; `orca_target` is only a local session id.

`SKYWAN_ORCA_TARGET` and `SKYWAN_ORCA_BIN` are environment equivalents. A plain `orca` on `PATH` is preferred, with `/Applications/Orca.app/Contents/Resources/bin/orca` as the absolute fallback. The bridge refuses to send when `orca_target` is empty, when Orca is not running, or when the CLI rejects the target; it never chooses an agent by itself. The brain passes the target through the trusted config, not through the voice request.

Then say **«Мира, попроси Orca создать заметку: <текст>»** or **«Мира, отправь в Orca: <текст>»** (English `ask Orca to …` / `send to Orca: …` also work; `Орка/Орку` are accepted). For an `orca_session_id:` target the bridge runs the documented `orca agent send --id <id> --text <text> --json`; for a terminal handle starting with `term_` it uses `orca orchestration send --to <handle> --type handoff --subject "Skywan voice request" --body <text> --json`. The agent receives the instruction and continues its own work; Skywan waits only for the acceptance reply, not for the note/file to be created. The UI and spoken voice show **«Orca: поручение отправлено (запрос …)»**, or a plain error (missing target / Orca not running / rejected).

Dry-run validates the target and running Orca but sends nothing; Guide mode never sends. In the CLI, `--dry-run` likewise only validates and `--live` is required to actually send. There is no MCP server involved. Configure and verify manually with a dedicated Orca session before relying on the voice phrase; the automatic tests use a fake subprocess runner and a fake voice bridge.

To check the configured handle and a running Orca without sending a message:

```bash
.venv/bin/python -c 'import asyncio; from skywan.config import load_config; from skywan.orca_bridge import send_instruction; print(asyncio.run(send_instruction("создать заметку: проверка", config=load_config(), dry_run=True)).message)'
```

It should print `Orca: dry-run — поручение не отправлено`; a missing target or closed Orca prints the corresponding error. After that, use a dedicated agent for the real phrase and confirm the note/file in that agent's workspace.

## API

```python
from skywan.audio import ContinuousVoice, ContinuousSession, TTSSpeaker, Utterance, classify, split_wake, stop_word

voice = ContinuousVoice(source, stt, wake="skywan", end_of_speech_s=0.8, on_partial=print)
async for utt in voice.events():          # Utterance(text, addressed, is_command, t, intent)
    ...                                    # is_command: "stop" | an instant kind ("scroll", ...) | None
voice.stop()

session = ContinuousSession(voice, brain, printer=print, tts=TTSSpeaker(default_tts_command()), ack="好的")
await session.run()                        # drives brain.run / brain.run_instant / brain.interrupt
```

- `ContinuousVoice.events()` segments speech with `EnergyVAD` (an `energy` callable can be injected, as the tests do, so no microphone is needed), transcribes partials every `partial_every_s`, and classifies each final transcript. While `voice.busy` (a task runs) or `voice.tts_active` (a reply plays), speech fires `on_speech_start`; while busy it also fires `on_barge_in`.
- `ContinuousSession` keeps one task at a time, queues utterances, cancels on barge-in and stop words, speaks `say` lines beside the loop, and exits on idle or when the audio source ends (`run()` returns 0), on the kill switch (1) or when the audio input fails (2).
- `EnergyVAD(energy=..., min_zcr=..., max_zcr=...)`: loudness of a chunk is pluggable; an optional zero-crossing band rejects hum and hiss without webrtcvad.
