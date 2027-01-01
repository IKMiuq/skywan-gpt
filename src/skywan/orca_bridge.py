"""A small bridge from Skywan's local voice loop to an existing Orca agent.

Only the Orca CLI is used (no MCP, no UI automation).  A chat/Codex session is
addressed by its Orca session id with ``orca agent send``; a terminal agent
handle uses ``orca orchestration send --type handoff``.  The caller must
configure the target explicitly (``orca_target`` in the trusted config); the
bridge never guesses an agent to message.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Sequence

ORCA_BUNDLE = Path("/Applications/Orca.app/Contents/Resources/bin/orca")
ORCA_USER_BUNDLE = Path.home() / "Applications/Orca.app/Contents/Resources/bin/orca"
MAX_TARGET_CHARS = 512
MAX_TEXT_CHARS = 8000


class OrcaError(RuntimeError):
    """A plain-words failure that is safe to show and speak back."""


class OrcaNotConfigured(OrcaError):
    pass


class OrcaNotRunning(OrcaError):
    pass


@dataclass(frozen=True)
class OrcaReceipt:
    target: str
    request_id: str = ""
    dry_run: bool = False

    @property
    def message(self) -> str:
        if self.dry_run:
            return "Orca: dry-run — поручение не отправлено"
        tail = f" (запрос {self.request_id})" if self.request_id else ""
        return f"Orca: поручение отправлено{tail}"


class _ProcessResult:
    def __init__(self, returncode: int, stdout: bytes | str, stderr: bytes | str):
        self.returncode = int(returncode)
        self.stdout = _text(stdout)
        self.stderr = _text(stderr)


def _text(value: bytes | str | None) -> str:
    if value is None:
        return ""
    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else str(value)


def find_orca_binary(
    config=None,
    *,
    which: Callable[[str], str | None] = shutil.which,
    is_executable: Callable[[str], bool] = lambda p: os.path.isfile(p) and os.access(p, os.X_OK),
) -> str:
    """Configured binary, then PATH, then the normal Orca.app bundle."""
    configured = (getattr(config, "orca_bin", "") or os.environ.get("SKYWAN_ORCA_BIN", "")).strip()
    if configured:
        path = Path(configured).expanduser()
        if not path.is_absolute():
            found = which(configured)
            if found:
                return found
            raise OrcaError(f"Orca CLI not found: {configured!r} (configure an absolute path or add it to PATH)")
        if is_executable(str(path)):
            return str(path)
        raise OrcaError(f"Orca CLI not found at configured path: {path}")
    found = which("orca")
    if found:
        return found
    for candidate in (ORCA_BUNDLE, ORCA_USER_BUNDLE):
        if is_executable(str(candidate)):
            return str(candidate)
    raise OrcaError(
        "Orca CLI not found. Install Orca.app (expected /Applications/Orca.app/Contents/Resources/bin/orca) "
        "or add its orca command to PATH."
    )


def configured_target(config) -> str:
    target = (getattr(config, "orca_target", "") or os.environ.get("SKYWAN_ORCA_TARGET", "")).strip()
    if not target:
        raise OrcaNotConfigured(
            "Orca target is not configured. Run `orca agent list` and put the chosen agent's session id "
            "into ~/.config/skywan/config.toml as: orca_target = \"orca_session_id:...\""
        )
    if (
        len(target) > MAX_TARGET_CHARS
        or not target.isprintable()
        or "\x00" in target
        or any(ch.isspace() for ch in target)
    ):
        raise OrcaNotConfigured("Orca target is invalid. Use one Orca agent session id or terminal handle.")
    return target


def build_command(binary: str, target: str, text: str) -> list[str]:
    """The documented Orca CLI invocation for the configured target kind."""
    if target.startswith("term_"):
        return [
            binary, "orchestration", "send", "--to", target, "--type", "handoff",
            "--subject", "Skywan voice request", "--body", text, "--json",
        ]
    return [binary, "agent", "send", "--id", target, "--text", text, "--json"]


def instruction_text(text: str) -> str:
    clean = text.strip()
    if not clean:
        raise OrcaError("There is no instruction to send to Orca.")
    if len(clean) > MAX_TEXT_CHARS or "\x00" in clean:
        raise OrcaError(f"The Orca instruction is too long (maximum {MAX_TEXT_CHARS} characters).")
    return clean


async def _run(
    argv: Sequence[str],
    *,
    runner: Callable[..., Awaitable[Any]] | None,
    timeout_s: float,
) -> _ProcessResult:
    spawn = runner or asyncio.create_subprocess_exec
    try:
        proc = await spawn(
            *argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout_s)
        except TimeoutError:
            proc.kill()
            await asyncio.gather(proc.wait(), return_exceptions=True)
            raise OrcaError(
                f"Orca did not answer within {timeout_s:g} s. Check that Orca.app is running and try again."
            ) from None
        return _ProcessResult(proc.returncode, out, err)
    except OrcaError:
        raise
    except (OSError, ValueError) as exc:
        raise OrcaError(f"Could not run the Orca CLI: {type(exc).__name__}: {exc}") from None


def _decode_json(result: _ProcessResult) -> dict[str, Any]:
    try:
        value = json.loads(result.stdout.strip() or "{}")
    except json.JSONDecodeError:
        value = None
    return value if isinstance(value, dict) else {}


def _error_message(result: _ProcessResult, payload: dict[str, Any]) -> str:
    error = payload.get("error")
    if isinstance(error, dict):
        message = error.get("message") or error.get("code")
        if message:
            return str(message)[:500]
    detail = result.stderr.strip() or result.stdout.strip()
    return detail[:300] if detail else f"Orca CLI exited with status {result.returncode}"


async def _status(binary: str, *, runner, timeout_s: float) -> dict[str, Any]:
    result = await _run([binary, "status", "--json"], runner=runner, timeout_s=timeout_s)
    payload = _decode_json(result)
    if not payload:
        raise OrcaNotRunning(
            "Orca is not running or its runtime is not reachable. Open Orca.app and try again."
        )
    if result.returncode != 0 or payload.get("ok") is False:
        message = _error_message(result, payload)
        raise OrcaNotRunning(f"Orca is not running or unavailable: {message}")
    data = payload.get("result") if isinstance(payload.get("result"), dict) else payload
    app = data.get("app") if isinstance(data.get("app"), dict) else {}
    runtime = data.get("runtime") if isinstance(data.get("runtime"), dict) else {}
    if not app.get("running") or not runtime.get("reachable"):
        raise OrcaNotRunning(
            "Orca is not running (or its runtime is not reachable). Open Orca.app and try again."
        )
    return data


def _receipt(payload: dict[str, Any], target: str) -> OrcaReceipt:
    data = payload.get("result") if isinstance(payload.get("result"), dict) else payload
    request_id = ""
    for key in ("requestId", "request_id", "id"):
        if isinstance(data.get(key), str) and data[key]:
            request_id = data[key]
            break
    return OrcaReceipt(target=target, request_id=request_id)


async def send_instruction(
    text: str,
    *,
    config,
    runner: Callable[..., Awaitable[Any]] | None = None,
    timeout_s: float = 12.0,
    status_timeout_s: float = 6.0,
    dry_run: bool = False,
) -> OrcaReceipt:
    """Send one instruction and return after Orca accepts it (not after the work ends)."""
    target = configured_target(config)
    clean = instruction_text(text)
    binary = find_orca_binary(config)
    try:
        await _status(binary, runner=runner, timeout_s=status_timeout_s)
    except OrcaNotRunning:
        raise
    if dry_run:
        return OrcaReceipt(target=target, dry_run=True)
    argv = build_command(binary, target, clean)
    result = await _run(argv, runner=runner, timeout_s=timeout_s)
    payload = _decode_json(result)
    if result.returncode != 0 or payload.get("ok") is False:
        message = _error_message(result, payload)
        if "not running" in message.lower() or "runtime" in message.lower():
            raise OrcaNotRunning(
                f"Orca is not running or unavailable: {message}"
            )
        raise OrcaError(f"Orca rejected the instruction: {message}")
    if not payload:
        raise OrcaError("Orca returned an unreadable reply; the instruction may not have been accepted.")
    return _receipt(payload, target)
