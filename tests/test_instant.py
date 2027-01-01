"""Instant commands: matched before any model call, run through the safety
gate and the session's mode. No TCP, no model, no key, no real input."""

import asyncio
import json
import socket
import statistics
import time
from contextlib import asynccontextmanager
from io import BytesIO
from tempfile import TemporaryDirectory

import pytest
from PIL import Image
from websockets.asyncio.client import unix_connect
from websockets.asyncio.server import unix_serve

from skywan import instant
from skywan.commands import Command, Rejected, parse_line
from skywan.config import Config
from skywan.safety.gate import SafetyGate
from skywan.server import Hub
from skywan.server.session import HEADER


# ------------------------------------------------------------------ grammar
@pytest.mark.parametrize(
    "text, kind, extra",
    [
        ("scroll down", "scroll", dict(dy=360)),
        ("Scroll up 5", "scroll", dict(dy=-600)),
        ("scroll down by 2 notches", "scroll", dict(dy=240)),
        ("scroll down a bit", "scroll", dict(dy=120)),
        ("scroll up a lot", "scroll", dict(dy=-960)),
        ("please scroll down.", "scroll", dict(dy=360)),
        ("next tab", "press", dict(keys=("control", "tab"))),
        ("go to the previous tab", "press", dict(keys=("control", "shift", "tab"))),
        ("zoom in", "press", dict(keys=("cmd", "="))),
        ("zoom out", "press", dict(keys=("cmd", "-"))),
        ("press cmd+t", "press", dict(keys=("cmd", "t"))),
        ("press command shift t", "press", dict(keys=("cmd", "shift", "t"))),
        ("press return", "press", dict(keys=("return",))),
        ("click", "click", dict(count=1, button="left")),
        ("double click", "click", dict(count=2)),
        ("right-click here", "click", dict(button="right")),
        ("type hello world", "type", dict(text="hello world")),
        ('type "see you at 5, ok"', "type", dict(text="see you at 5, ok")),
        ("open Safari", "open", dict(text="Safari")),
        ("open the Downloads folder", "open", dict(text="Downloads")),
        ("open System Settings", "open", dict(text="System Settings")),
        ("open ~/Projects", "open", dict(text="~/Projects")),
        ("открой браузер", "open", dict(text="Safari")),
        ("введи текст привет", "type", dict(text="привет")),
        ("веди текст привет", "type", dict(text="привет")),
        ("ввести текст: привет, как дела?", "type", dict(text="привет, как дела?")),
        ("напечатай текст Привет, мир", "type", dict(text="Привет, мир")),
        ("набери в поле текст привет", "type", dict(text="привет")),
        ("запусти калькулятор", "open", dict(text="Calculator")),
        ("пауза", "press", dict(keys=("space",))),
        ("поставь видео на паузу", "press", dict(keys=("space",))),
        ("удали текст", "clear", dict()),
        ("удали введенный текст", "clear", dict()),
        ("очисти поле", "clear", dict()),
        ("удали последнее слово", "press", dict(keys=("option", "backspace"))),
        ("отправь текст", "press", dict(keys=("return",))),
        ("отправить текст", "press", dict(keys=("return",))),
        ("нажми на кнопку «Отправить»", "press", dict(keys=("return",))),
        ("нажми кнопку отправить", "press", dict(keys=("return",))),
        ("кликни мышкой на кнопку «Отправить»", "press", dict(keys=("return",))),
        ("нажми на кнопку стрелочка рядом с корзиной", "press", dict(keys=("return",))),
        ("нажми на кнопку стрелочку рядом с корзиной", "press", dict(keys=("return",))),
        ("отправь сообщение по стрелочке рядом с корзиной", "press", dict(keys=("return",))),
        ("нажми на кнопку со стрелочкой рядом с корзиной", "press", dict(keys=("return",))),
        ("нажми на стрелку вверх", "press", dict(keys=("return",))),
        ("кликни мышкой на кнопку стрелка рядом с мусоркой", "press", dict(keys=("return",))),
        ("попроси Orca создать заметку: отпуск", "orca", dict(text="создать заметку: отпуск")),
        ("отправь в Orca: сделай заметку", "orca", dict(text="сделай заметку")),
        ("попроси Орку создать заметку про отпуск", "orca", dict(text="создать заметку про отпуск")),
        ("попроси Orку создать заметку про отпуск", "orca", dict(text="создать заметку про отпуск")),
    ],
)
def test_grammar_matches(text, kind, extra):
    m = instant.match(text)
    assert m is not None and m.kind == kind
    for k, v in extra.items():
        assert getattr(m, k) == v


@pytest.mark.parametrize(
    "text",
    [
        "find the cheapest flight to Lisbon",
        "open settings and turn on dark mode",
        "open a new tab",
        "open the file in Preview",
        "type a reply to Anna",
        "type thanks, see you then",
        "press the blue button",
        "scroll down and click buy",
        "scroll down 500",
        "click the Send button",
        "again",  # no scroll yet
        "a little more",
        "",
        "   ",
        "type",
        "open",
    ],
)
def test_everything_else_goes_to_the_model(text):
    assert instant.match(text) is None


@pytest.mark.parametrize(
    "text, expected",
    [
        ("введи текст", True),
        ("ввести текст", True),
        ("веди текст", True),
        ("напечатай слово", True),
        ("набери текст сюда", True),
        ("введи мне текст, пожалуйста", True),
        ("введи текст привет", False),
        ("напечатай сообщение в поле поиска", False),
        ("напиши текст", False),
        ("открой текст", False),
        ("type text", False),
    ],
)
def test_only_an_incomplete_type_request_asks_for_its_text(text, expected):
    assert instant.asks_for_text(text) is expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("удали текст мир", "мир"),
        ("удали слово мир", "мир"),
        ("удали только текст «мир»", "мир"),
        ("удали текст привет мир", "привет мир"),
        ("удали текст", None),
        ("удали введенный текст", None),
        ("удали последнее слово", None),
        ("очисти поле", None),
    ],
)
def test_delete_text_target_is_only_the_named_suffix(text, expected):
    assert instant.delete_text_target(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("поставь курсор в поле для ввода", (True, None)),
        ("поставь курсор в поле для вода в приложении DeepSeek Harness", (True, "DeepSeek Harness")),
        ("поставь курсор в поле ввода", (True, None)),
        ("сфокусируйся на поле ввода", (True, None)),
        ("фокус на поле ввода", (True, None)),
        ("поставь курсор, в поле для ввода с надписью «Видите ответ»", (True, None)),
        ("поставь курсор, в поле для водотекста в DeepSeek, в поле введите ответ", (True, "DeepSeek Harness")),
        ("приложение открыто. Поставь курсор вода в поле для вода с надписью «Видите ответ»", (True, None)),
        ("введи текст привет", (False, None)),
        ("открой поле ввода", (False, None)),
    ],
)
def test_focus_input_prefers_the_named_application(text, expected):
    assert instant.focus_input_command(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("поставь курсор, в поле для ввода с надписью «Видите ответ»", "Видите ответ"),
        ("поставь курсор в поле для водотекста в DeepSeek, в поле введите ответ", "ответ"),
        ("поставь курсор в поле для ввода", None),
    ],
)
def test_focus_input_extracts_the_named_field_hint(text, expected):
    assert instant.focus_input_hint(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("сделай активным приложение Orca", "Orca"),
        ("активируй Orca", "Orca"),
        ("переключись на приложение Orca", "Orca"),
        ("разверни приложение Orca", "Orca"),
        ("открой приложение Orca", None),
        ("введи текст Orca", None),
    ],
)
def test_activate_app_command(text, expected):
    assert instant.activate_app_command(text) == expected


def test_again_and_a_little_more_only_within_15_s_of_a_scroll():
    last = (100.0, 0, 360)
    again = instant.match("again", last_scroll=last, now=114.9)
    assert again.kind == "repeat" and again.scale == 1.0
    more = instant.match("a little more", last_scroll=last, now=101)
    assert more.kind == "repeat" and more.scale == 0.5
    assert instant.plan(more, 200, 100) == ["scroll 100 50 0 180"]
    assert instant.plan(again, 200, 100) == ["scroll 100 50 0 360"]
    assert instant.match("again", last_scroll=last, now=115.1) is None
    assert instant.match("keep going", last_scroll=(0, 0, -120), now=3).dy == -120
    # Half of a one-line scroll is still one line, same direction.
    assert instant.plan(instant.match("a bit more", last_scroll=(0, 0, -40), now=1), 10, 10) == ["scroll 5 5 0 -40"]


def test_plan_lines_parse_and_pass_through_the_gate():
    lines = []
    for text in ["scroll down", "next tab", "zoom in", "press cmd+t", "type hi", "open Safari"]:
        lines += instant.plan(instant.match(text), 640, 400)
    assert lines == [
        "scroll 320 200 0 360", "press control+tab", "press cmd+=", "press cmd+t", 'type "hi"', 'open "Safari"',
    ]
    for line in lines:
        assert isinstance(parse_line(line, width=640, height=400), Command)
    # The click needs the pointer; outside the frame it is refused.
    click = instant.match("click")
    assert instant.plan(click, 640, 400, (10, 20)) == ["click 10 20"]
    assert instant.plan(instant.match("right click"), 640, 400, (10, 20)) == ["click 10 20 right"]
    assert instant.plan(instant.match("double click"), 640, 400, (10, 20)) == ["double 10 20"]
    with pytest.raises(instant.InstantError):
        instant.plan(click, 640, 400, None)
    with pytest.raises(instant.InstantError):
        instant.plan(click, 640, 400, (700, 20))
    # Scrolls land at the pointer when it is over the frame.
    assert instant.plan(instant.match("scroll up"), 640, 400, (5, 6)) == ["scroll 5 6 0 -360"]


def test_clear_text_selects_all_then_deletes():
    lines = instant.plan(instant.match("удали введенный текст"), 640, 400)
    assert lines == ["press cmd+a", "press backspace"]
    assert all(isinstance(parse_line(line, width=640, height=400), Command) for line in lines)


def test_backspace_intent_plans_exact_character_deletions():
    lines = instant.plan(instant.Intent("backspace", count=4), 640, 400)
    assert lines == ["press backspace"] * 4
    assert all(isinstance(parse_line(line, width=640, height=400), Command) for line in lines)


def test_russian_browser_and_media_pause_plan_supported_commands():
    browser = instant.match("открой браузер")
    assert instant.plan(browser, 640, 400) == ['open "Safari"']
    assert isinstance(parse_line('open "Safari"', width=640, height=400), Command)
    pause = instant.match("поставь видео на паузу")
    assert instant.plan(pause, 640, 400) == ["press space"]
    assert isinstance(parse_line("press space", width=640, height=400), Command)
    # An explicit "отправь в Orca" is a bridge instruction, never a GUI command.
    orca = instant.match("отправь в Orca: сделай заметку")
    assert orca.kind == "orca" and orca.text == "сделай заметку"
    with pytest.raises(instant.InstantError, match="Orca bridge"):
        instant.plan(orca, 640, 400)


def test_open_is_a_gated_command():
    cmd = parse_line('open "Safari"')
    assert isinstance(cmd, Command) and cmd.verb == "open" and cmd.args["text"] == "Safari"
    assert isinstance(parse_line('open ""'), Rejected)
    assert SafetyGate().needs_risk_check(cmd)
    # Scrolls and the tab and zoom combos are navigation: no risk call.
    for text in ["scroll down", "next tab", "previous tab", "zoom in", "zoom out"]:
        line = instant.plan(instant.match(text), 640, 400)[0]
        assert not SafetyGate().needs_risk_check(parse_line(line, width=640, height=400)), line
    # Dangerous text typed instantly is still denied by the gate's rules.
    deny = asyncio.run(SafetyGate().check(parse_line(instant.plan(instant.match('type "sudo rm -rf /"'), 10, 10)[0])))
    assert deny.action == "deny"


def test_pointer_maps_through_region_or_display():
    class F:
        width, height = 128, 96
        meta = {"display": 7}

    displays = {7: {"id": 7, "width_pt": 64, "height_pt": 48, "scale": 2, "origin": [100, 50]}}
    assert instant.pointer_in_frame(110, 60, F, displays) == (20, 20)
    assert instant.pointer_in_frame(99, 60, F, displays) is None
    assert instant.pointer_in_frame(110, 60, F, {}) is None
    F.meta = {"display": 7, "region": [0, 0, 256, 192]}
    assert instant.pointer_in_frame(128, 96, F, displays) == (64, 48)
    assert instant.pointer_in_frame(float("nan"), 1, F, displays) is None


# ------------------------------------------------------------- session wire
def frame(seq=17):
    buf = BytesIO()
    Image.new("RGB", (128, 96), "white").save(buf, "JPEG")
    return HEADER.pack(1, 0.5, seq) + buf.getvalue()


async def send(ws, kind, **data):
    await ws.send(json.dumps(dict(type=kind, data=data)))


async def until(ws, kind, **fields):
    async with asyncio.timeout(3):
        while True:
            event = json.loads(await ws.recv())
            data = event["data"]
            if event["type"] == kind and fields.items() <= data.items():
                return data


class NoNetwork:
    """Fails and counts any attempt to reach the network (unix sockets pass)."""

    def __init__(self, monkeypatch):
        self.calls = []
        real_connect = socket.socket.connect
        real_connect_ex = socket.socket.connect_ex
        me = self

        def connect(sock, address):
            if sock.family in (socket.AF_INET, socket.AF_INET6):
                me.calls.append(("connect", address))
                raise AssertionError(f"network call to {address}")
            return real_connect(sock, address)

        def connect_ex(sock, address):
            if sock.family in (socket.AF_INET, socket.AF_INET6):
                me.calls.append(("connect_ex", address))
                raise AssertionError(f"network call to {address}")
            return real_connect_ex(sock, address)

        def getaddrinfo(*args, **kwargs):
            me.calls.append(("getaddrinfo", args[:2]))
            raise AssertionError("DNS lookup")

        def no_model(*args, **kwargs):
            me.calls.append(("model", args[:1]))
            raise AssertionError("a model was built")

        monkeypatch.setattr(socket.socket, "connect", connect)
        monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
        monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
        monkeypatch.setattr("skywan.server.session.get_provider", no_model)


@asynccontextmanager
async def client(mode="dry-run", **cfg):
    # A real provider and decider spec with no key set: instant commands must
    # not need either.
    config = Config(**{"provider": "openai:gpt-6-luna", "decider": "openai:gpt-6-luna", "stt": "fake:search", **cfg})
    hub = Hub(config)
    with TemporaryDirectory(dir="/tmp") as tmp:
        path = tmp + "/ws"
        async with unix_serve(hub.websocket, path), unix_connect(path, uri="ws://localhost/v1/session") as ws:
            await send(
                ws, "session.create", mode=mode, modes=["dry-run", "background", "drive"], drive_consent=True,
                displays=[dict(id=7, width_pt=64, height_pt=48, scale=2, origin=[100, 50])],
            )
            await until(ws, "computer.label.updated", label="Listening")
            await ws.send(frame())
            await send(ws, "media.frame.meta", seq=17, display=7)
            s = next(iter(hub.sessions))
            await s.ring.wait_first()
            yield ws, s


async def ack(ws, c, ok=True, error=None):
    r = dict(cmd_id=c["cmd_id"], at=1, ok=ok)
    if error:
        r["error"] = error
    await send(ws, "computer.command.results", results=[r])


def test_done_check_scroll_down_text_to_posted_event_under_50_ms_no_network(monkeypatch):
    """Done check: typed "scroll down" -> `computer.commands` posted to the
    client and acknowledged, under 50 ms, with zero network calls."""
    for name in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    net = NoNetwork(monkeypatch)
    to_command, to_ack = [], []

    async def run():
        async with client("dry-run") as (ws, s):
            for i in range(7):
                t0 = time.perf_counter()
                await send(ws, "input.text.append", text="scroll down")
                c = (await until(ws, "computer.commands"))["cmds"][0]
                to_command.append((time.perf_counter() - t0) * 1000)
                assert c["line"] == "scroll 64 48 0 360" and c["mode"] == "dry-run"
                await ack(ws, c)
                report = await until(ws, "clock.report", cmd_id=c["cmd_id"])
                to_ack.append((time.perf_counter() - t0) * 1000)
                assert report["inf"] is not None
                await until(ws, "computer.label.updated", label="Listening")
                await asyncio.wait_for(s.job, 1)

    asyncio.run(run())
    print(f"\ninstant scroll: text->posted median {statistics.median(to_command):.1f} ms "
          f"(max {max(to_command):.1f}), text->acknowledged median {statistics.median(to_ack):.1f} ms "
          f"(max {max(to_ack):.1f}), network calls {len(net.calls)}")
    assert net.calls == []
    assert statistics.median(to_command) < 50
    assert statistics.median(to_ack) < 50


def test_instant_runs_through_gate_and_mode(monkeypatch):
    NoNetwork(monkeypatch)

    async def run():
        async with client("background") as (ws, s):
            await send(ws, "input.text.append", text="next tab")
            safety = await until(ws, "computer.safety.finished")
            assert safety["outcome"] == "allow"  # control+tab is a safe navigation combo
            c = (await until(ws, "computer.commands"))["cmds"][0]
            assert c["line"] == "press control+tab" and c["mode"] == "background"
            await ack(ws, c)
            done = await until(ws, "task.updated", state="done")
            assert done["title"] == "next tab"
            await asyncio.wait_for(s.job, 1)

            # The gate's rules apply: dangerous text is denied, nothing is sent.
            await send(ws, "input.text.append", text='type "sudo rm -rf ~"')
            assert (await until(ws, "computer.safety.finished"))["outcome"] == "block"
            err = await until(ws, "error", code="instant")
            assert "did not run" in err["message"]
            await asyncio.wait_for(s.job, 1)
            assert not any(v == "type" for _, v, _ in s.acted)

    asyncio.run(run())


def test_again_repeats_the_last_scroll_and_click_uses_the_pointer(monkeypatch):
    NoNetwork(monkeypatch)

    async def run():
        async with client("drive") as (ws, s):
            await send(ws, "input.text.append", text="scroll down 2", pointer=dict(x=110, y=60))
            c = (await until(ws, "computer.commands"))["cmds"][0]
            assert c["line"] == "scroll 20 20 0 240" and c["mode"] == "drive"
            await ack(ws, c)
            await asyncio.wait_for(s.job, 1)
            # No pointer with this request (typed): the frame centre.
            await send(ws, "input.text.append", text="a little more")
            c = (await until(ws, "computer.commands"))["cmds"][0]
            assert c["line"] == "scroll 64 48 0 120"
            await ack(ws, c)
            await asyncio.wait_for(s.job, 1)
            # A typed "click" has no pointer: nothing is clicked.
            await send(ws, "input.text.append", text="click")
            assert "pointer" in (await until(ws, "error", code="instant"))["message"]
            await asyncio.wait_for(s.job, 1)
            await send(ws, "input.text.append", text="click", pointer=dict(x=110, y=60))
            c = (await until(ws, "computer.commands"))["cmds"][0]
            assert c["line"] == "click 20 20" and c["target"] == dict(x=20, y=20, display=7)
            await ack(ws, c)
            await asyncio.wait_for(s.job, 1)
            # Outside the frame: no click, a plain-words error.
            await send(ws, "input.text.append", text="click", pointer=dict(x=10, y=10))
            assert "pointer" in (await until(ws, "error", code="instant"))["message"]
            await asyncio.wait_for(s.job, 1)
            # A client refusal ends the instant task with its reason.
            await send(ws, "input.text.append", text="open Nonexistent App")
            c = (await until(ws, "computer.commands"))["cmds"][0]
            assert c["line"] == 'open "Nonexistent"'
            await ack(ws, c, ok=False, error="open_not_found")
            assert "no app or folder" in (await until(ws, "error", code="instant"))["message"]

    asyncio.run(run())


def test_spoken_click_lands_at_the_pointer_from_push_to_talk(monkeypatch):
    """Voice: synthesized PCM and a fake recognizer, never the microphone."""
    NoNetwork(monkeypatch)

    async def run():
        async with client("dry-run", stt="fake:click") as (ws, s):
            await ws.send(HEADER.pack(2, 0, 1) + bytes(4800))
            await send(ws, "input.audio.end", pointer=dict(x=132, y=74))
            c = (await until(ws, "computer.commands"))["cmds"][0]
            assert c["line"] == "click 64 48" and c["mode"] == "dry-run"
            await ack(ws, c)
            await until(ws, "task.updated", title="click", state="done")

    asyncio.run(run())


def test_unmatched_text_still_goes_to_the_model(monkeypatch):
    built = []

    class Planner:
        name = "fake:test"
        timing = None

        async def stream(self, *a, **kw):
            yield 'done "ok"\n'

    def provider(*args, **kwargs):
        built.append(args[0])
        return Planner()

    monkeypatch.setattr("skywan.server.session.get_provider", provider)

    async def run():
        async with client("dry-run", decider="fake") as (ws, s):
            await send(ws, "input.text.append", text="find the cheapest flight")
            await until(ws, "computer.label.updated", label="Thinking")
            await ack(ws, (await until(ws, "computer.commands"))["cmds"][0])  # the model's done line
            await asyncio.wait_for(s.job, 3)
            # "again" with no scroll in the last 15 s is not instant either.
            await send(ws, "input.text.append", text="again")
            await until(ws, "computer.label.updated", label="Thinking")
            await ack(ws, (await until(ws, "computer.commands"))["cmds"][0])
            await asyncio.wait_for(s.job, 3)

    asyncio.run(run())
    assert built == ["openai:gpt-6-luna", "openai:gpt-6-luna"]


def test_russian_browser_and_pause_use_the_instant_gate_with_a_fake_client(monkeypatch):
    """The client is the fake executor: no real app, key or input event is touched."""
    NoNetwork(monkeypatch)

    async def run():
        async with client("dry-run") as (ws, s):
            for text, line in (("открой браузер", 'open "Safari"'), ("пауза", "press space")):
                await send(ws, "input.text.append", text=text)
                c = (await until(ws, "computer.commands"))["cmds"][0]
                assert c["line"] == line and c["mode"] == "dry-run"
                await ack(ws, c)
                await until(ws, "task.updated", title=text, state="done")
                await asyncio.wait_for(s.job, 1)

    asyncio.run(run())
