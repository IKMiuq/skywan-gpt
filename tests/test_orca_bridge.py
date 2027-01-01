"""Orca bridge: only the documented CLI, a fake subprocess runner in tests."""
from __future__ import annotations

import asyncio
import json

import pytest

from skywan import orca_bridge as bridge
from skywan.config import Config


@pytest.fixture(autouse=True)
def _isolated_orca_env(monkeypatch):
    monkeypatch.delenv("SKYWAN_ORCA_TARGET", raising=False)
    monkeypatch.delenv("SKYWAN_ORCA_BIN", raising=False)


class Proc:
    def __init__(self, out: str, err: str = "", returncode: int = 0, hang: bool = False):
        self._out = out.encode()
        self._err = err.encode()
        self.returncode = returncode
        self._hang = hang
        self.killed = False

    async def communicate(self):
        if self._hang:
            await asyncio.Event().wait()
        return self._out, self._err

    def kill(self):
        self.killed = True

    async def wait(self):
        return -9


class Runner:
    def __init__(self, *responses: Proc):
        self.responses = list(responses)
        self.calls: list[list[str]] = []

    async def __call__(self, *argv, **kwargs):
        self.calls.append(list(argv))
        assert kwargs["stdout"] == asyncio.subprocess.PIPE
        return self.responses.pop(0)


def status(running: bool = True, reachable: bool = True) -> str:
    return json.dumps({
        "id": "local-status", "ok": True,
        "result": {"app": {"running": running}, "runtime": {"reachable": reachable}},
    })


def sent(request_id: str = "req-1") -> str:
    return json.dumps({"id": "send", "ok": True, "result": {"requestId": request_id, "accepted": True}})


def test_finds_orca_on_path_or_in_the_app_bundle(monkeypatch, tmp_path):
    cfg = Config()
    assert bridge.find_orca_binary(cfg, which=lambda _: "/opt/bin/orca") == "/opt/bin/orca"
    bundle = tmp_path / "Orca.app/Contents/Resources/bin/orca"
    bundle.parent.mkdir(parents=True)
    bundle.write_text("#!/bin/sh\n")
    bundle.chmod(0o755)
    monkeypatch.setattr(bridge, "ORCA_BUNDLE", bundle)
    monkeypatch.setattr(bridge, "ORCA_USER_BUNDLE", tmp_path / "missing/orca")
    assert bridge.find_orca_binary(cfg, which=lambda _: None) == str(bundle)
    monkeypatch.setattr(bridge, "ORCA_BUNDLE", tmp_path / "missing/orca")
    with pytest.raises(bridge.OrcaError, match="Orca CLI not found"):
        bridge.find_orca_binary(cfg, which=lambda _: None)


def test_configured_binary_must_exist(tmp_path):
    with pytest.raises(bridge.OrcaError, match="configured path"):
        bridge.find_orca_binary(Config(orca_bin=str(tmp_path / "missing")))


def test_unconfigured_target_is_a_clear_error():
    with pytest.raises(bridge.OrcaNotConfigured, match="orca_target"):
        bridge.configured_target(Config())
    # A target is explicit; the bridge never guesses an agent.
    assert bridge.configured_target(Config(orca_target="orca_session_id:abc")) == "orca_session_id:abc"


def test_sends_to_a_chat_codex_session_by_id(monkeypatch):
    async def run():
        runner = Runner(Proc(status()), Proc(sent("req-7")))
        monkeypatch.setattr(bridge, "find_orca_binary", lambda config: "/fake/orca")
        cfg = Config(orca_target="orca_session_id:abc")
        receipt = await bridge.send_instruction("создать заметку: отпуск", config=cfg, runner=runner)
        assert receipt.message == "Orca: поручение отправлено (запрос req-7)"
        assert runner.calls == [
            ["/fake/orca", "status", "--json"],
            ["/fake/orca", "agent", "send", "--id", "orca_session_id:abc",
             "--text", "создать заметку: отпуск", "--json"],
        ]

    asyncio.run(run())


def test_terminal_handle_uses_orchestration_handoff(monkeypatch):
    async def run():
        runner = Runner(Proc(status()), Proc(sent()))
        monkeypatch.setattr(bridge, "find_orca_binary", lambda config: "/fake/orca")
        cfg = Config(orca_target="term_abc")
        await bridge.send_instruction("сделай заметку", config=cfg, runner=runner)
        command = runner.calls[1]
        assert command[:5] == ["/fake/orca", "orchestration", "send", "--to", "term_abc"]
        assert "--type" in command and command[command.index("--type") + 1] == "handoff"
        assert command[command.index("--body") + 1] == "сделай заметку"
        assert "--json" in command

    asyncio.run(run())


def test_dry_run_checks_target_and_orca_but_sends_nothing(monkeypatch):
    async def run():
        runner = Runner(Proc(status()))
        monkeypatch.setattr(bridge, "find_orca_binary", lambda config: "/fake/orca")
        receipt = await bridge.send_instruction("текст", config=Config(orca_target="orca_session_id:abc"),
                                               runner=runner, dry_run=True)
        assert receipt.dry_run and "dry-run" in receipt.message
        assert len(runner.calls) == 1

    asyncio.run(run())


def test_orca_not_running_is_reported_before_any_send(monkeypatch):
    async def run():
        runner = Runner(Proc(status(running=False)))
        monkeypatch.setattr(bridge, "find_orca_binary", lambda config: "/fake/orca")
        with pytest.raises(bridge.OrcaNotRunning, match="not running"):
            await bridge.send_instruction("текст", config=Config(orca_target="orca_session_id:abc"), runner=runner)
        assert len(runner.calls) == 1 and "agent" not in runner.calls[0]

    asyncio.run(run())


def test_orca_rejection_is_a_plain_error(monkeypatch):
    async def run():
        error = json.dumps({"id": "e", "ok": False,
                            "error": {"code": "agent_unknown", "message": "No agent on this Orca."}})
        runner = Runner(Proc(status()), Proc(error, returncode=1))
        monkeypatch.setattr(bridge, "find_orca_binary", lambda config: "/fake/orca")
        with pytest.raises(bridge.OrcaError, match="No agent on this Orca"):
            await bridge.send_instruction("текст", config=Config(orca_target="orca_session_id:missing"), runner=runner)
        assert len(runner.calls) == 2

    asyncio.run(run())


def test_orca_timeout_kills_the_cli(monkeypatch):
    async def run():
        proc = Proc("", hang=True)
        runner = Runner(proc)
        monkeypatch.setattr(bridge, "find_orca_binary", lambda config: "/fake/orca")
        with pytest.raises(bridge.OrcaError, match="did not answer"):
            await bridge.send_instruction("текст", config=Config(orca_target="orca_session_id:abc"),
                                          runner=runner, status_timeout_s=0.01)
        assert proc.killed

    asyncio.run(run())


def test_orca_settings_are_trusted_user_config(tmp_path):
    from skywan.config import CWD_CONFIG_UNTRUSTED, load_config

    assert {"orca_target", "orca_bin"} <= CWD_CONFIG_UNTRUSTED
    path = tmp_path / "config.toml"
    path.write_text('orca_target = "orca_session_id:abc"\n', encoding="utf-8")
    cfg = load_config(path)
    assert cfg.orca_target == "orca_session_id:abc"
    assert "orca_target" not in cfg.public_dict()  # a local handle is not written to logs
