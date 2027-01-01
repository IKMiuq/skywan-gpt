"""Enable Chromium/Electron accessibility trees from a trusted Mac process.

Electron apps such as DeepSeek Harness keep their AX tree off until an
assistive client asks for it. The brain is launched by Skywan.app and inherits
its Accessibility trust, so it can set AXManualAccessibility on the app.
"""
from __future__ import annotations

import sys


def _running_app(AppKit, name: str | None, pid: int | None):
    workspace = AppKit.NSWorkspace.sharedWorkspace()
    if pid is not None:
        return AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(int(pid))
    if not name:
        return workspace.frontmostApplication()
    wanted = name.strip().casefold()
    for candidate in workspace.runningApplications():
        names = {
            str(candidate.bundleIdentifier() or "").casefold(),
            str(candidate.localizedName() or "").casefold(),
        }
        executable = candidate.executableURL()
        if executable is not None:
            names.add(str(executable.lastPathComponent() or "").casefold())
        if wanted in names:
            return candidate
    return None


def enable_manual_accessibility(app: str | None = None, *, pid: int | None = None) -> dict:
    """Resolve the named/frontmost app and turn its manual AX tree on.

    Returns {"pid", "app", "manual", "enhanced"} or {"error"}. The call is
    best-effort; unsupported attributes are reported but do not raise.
    """
    if sys.platform != "darwin":
        return {"error": "macOS only"}
    try:
        import AppKit
        import ApplicationServices as AS
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {str(exc)[:160]}"}
    try:
        target = _running_app(AppKit, app, pid)
        if target is None:
            return {"error": "application not found"}
        pid = int(target.processIdentifier())
        element = AS.AXUIElementCreateApplication(pid)
        manual = AS.AXUIElementSetAttributeValue(element, "AXManualAccessibility", True)
        enhanced = AS.AXUIElementSetAttributeValue(element, "AXEnhancedUserInterface", True)
        return {
            "pid": pid,
            "app": str(target.localizedName() or ""),
            "manual": int(manual or 0),
            "enhanced": int(enhanced or 0),
        }
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {str(exc)[:160]}"}


def activate_app(app: str | None = None, *, pid: int | None = None) -> dict:
    """Bring the named (or frontmost) app forward for an explicit focus command."""
    if sys.platform != "darwin":
        return {"error": "macOS only"}
    try:
        import AppKit
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {str(exc)[:160]}"}
    try:
        target = _running_app(AppKit, app, pid)
        if target is None:
            return {"error": "application not found"}
        options = (
            getattr(AppKit, "NSApplicationActivateAllWindows", 1)
            | getattr(AppKit, "NSApplicationActivateIgnoringOtherApps", 2)
        )
        activated = bool(target.activateWithOptions_(options))
        return {"pid": int(target.processIdentifier()), "app": str(target.localizedName() or ""), "activated": activated}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {str(exc)[:160]}"}
