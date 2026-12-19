"""Auto-discovery and quick presets for popular Windows applications."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from wakeupsnap.core.models import AppTarget


def _find_first_existing(candidates: list[Path]) -> str:
    for path in candidates:
        try:
            if path.exists():
                return str(path)
        except OSError:
            continue
    return ""


def _search_start_menu(keywords: tuple[str, ...]) -> str:
    """Search Windows Start Menu folders for a matching ``.lnk`` shortcut."""
    roots: list[Path] = []
    for env_var in ("APPDATA", "PROGRAMDATA"):
        base = os.environ.get(env_var)
        if base:
            roots.append(Path(base) / "Microsoft" / "Windows" / "Start Menu" / "Programs")

    lowered = tuple(k.lower() for k in keywords)
    for root in roots:
        if not root.exists():
            continue
        try:
            for lnk in root.rglob("*.lnk"):
                stem = lnk.stem.lower()
                if any(k in stem for k in lowered):
                    return str(lnk)
        except OSError:
            continue
    return ""


def discover_antigravity_path() -> str:
    """Best-effort discovery of the Antigravity desktop executable or shortcut."""
    local_app = Path(os.environ.get("LOCALAPPDATA", ""))
    prog_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    prog_files_x86 = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))

    candidates = [
        local_app / "Programs" / "Antigravity" / "Antigravity.exe",
        local_app / "Antigravity" / "Antigravity.exe",
        local_app / "Programs" / "Google Antigravity" / "Antigravity.exe",
        prog_files / "Antigravity" / "Antigravity.exe",
        prog_files / "Google" / "Antigravity" / "Antigravity.exe",
        prog_files_x86 / "Antigravity" / "Antigravity.exe",
    ]
    found = _find_first_existing(candidates)
    if found:
        return found

    for cmd in ("antigravity", "Antigravity.exe", "agy"):
        which = shutil.which(cmd)
        if which:
            return which

    return _search_start_menu(("antigravity",))


def discover_vscode_path() -> str:
    local_app = Path(os.environ.get("LOCALAPPDATA", ""))
    prog_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    found = _find_first_existing(
        [
            local_app / "Programs" / "Microsoft VS Code" / "Code.exe",
            prog_files / "Microsoft VS Code" / "Code.exe",
        ]
    )
    if found:
        return found
    return shutil.which("code") or _search_start_menu(("visual studio code",))


def discover_chrome_path() -> str:
    local_app = Path(os.environ.get("LOCALAPPDATA", ""))
    prog_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    prog_files_x86 = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
    found = _find_first_existing(
        [
            prog_files / "Google" / "Chrome" / "Application" / "chrome.exe",
            prog_files_x86 / "Google" / "Chrome" / "Application" / "chrome.exe",
            local_app / "Google" / "Chrome" / "Application" / "chrome.exe",
        ]
    )
    return found or (shutil.which("chrome") or "")


def get_builtin_presets() -> list[AppTarget]:
    """Return built-in application presets with auto-detected paths when installed."""
    return [
        AppTarget(
            name="Antigravity",
            executable=discover_antigravity_path(),
            focus_existing=True,
            window_title_hint="Antigravity",
        ),
        AppTarget(
            name="Visual Studio Code",
            executable=discover_vscode_path(),
            focus_existing=True,
            window_title_hint="Visual Studio Code",
        ),
        AppTarget(
            name="Windows Terminal",
            executable=shutil.which("wt.exe") or "wt.exe",
            focus_existing=True,
            window_title_hint="Terminal",
        ),
        AppTarget(
            name="Google Chrome",
            executable=discover_chrome_path(),
            focus_existing=True,
            window_title_hint="Google Chrome",
        ),
        AppTarget(
            name="Notepad",
            executable=shutil.which("notepad.exe") or "notepad.exe",
            focus_existing=True,
            window_title_hint="Notepad",
        ),
    ]
