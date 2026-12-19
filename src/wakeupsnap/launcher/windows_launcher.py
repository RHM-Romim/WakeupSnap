"""Windows application launcher with optional existing-window focus."""

from __future__ import annotations

import logging
import os
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from wakeupsnap.core.models import AppTarget

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LaunchResult:
    """Outcome of attempting to focus or launch the configured application."""

    success: bool
    action: str  # "focused", "launched", "error"
    message: str


def _try_focus_window_windows(title_hint: str, exe_stem: str = "") -> bool:
    """Attempt to bring an existing matching top-level Windows window to the front."""
    if sys.platform != "win32":
        return False

    hint = title_hint.strip().lower()
    stem = exe_stem.strip().lower()
    if not hint and not stem:
        return False

    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32

        WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        SW_RESTORE = 9
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

        matches: list[int] = []

        def _get_exe_stem(hwnd: int) -> str:
            pid = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            if not pid.value:
                return ""
            hproc = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
            if not hproc:
                return ""
            try:
                buf_len = wintypes.DWORD(1024)
                buf = ctypes.create_unicode_buffer(1024)
                if kernel32.QueryFullProcessImageNameW(hproc, 0, buf, ctypes.byref(buf_len)):
                    return Path(buf.value).stem.lower()
                return ""
            finally:
                kernel32.CloseHandle(hproc)

        def _enum_cb(hwnd: int, _lparam: int) -> bool:
            if not user32.IsWindowVisible(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.strip()
            if not title or "wakeupsnap" in title.lower():
                return True

            title_low = title.lower()
            if hint and hint in title_low:
                matches.append(hwnd)
                return False
            if stem and _get_exe_stem(hwnd) == stem:
                matches.append(hwnd)
                return False
            return True

        user32.EnumWindows(WNDENUMPROC(_enum_cb), 0)
        if not matches:
            return False

        hwnd = matches[0]
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, SW_RESTORE)

        # Allow foreground switch reliably even when WakeupSnap is unfocused
        fg_hwnd = user32.GetForegroundWindow()
        cur_tid = kernel32.GetCurrentThreadId()
        fg_tid = user32.GetWindowThreadProcessId(fg_hwnd, None) if fg_hwnd else 0
        attached = False
        if fg_tid and fg_tid != cur_tid:
            attached = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
        try:
            user32.BringWindowToTop(hwnd)
            user32.SetForegroundWindow(hwnd)
        finally:
            if attached:
                user32.AttachThreadInput(cur_tid, fg_tid, False)
        return True
    except Exception as exc:
        logger.debug("Window focus attempt failed: %s", exc)
        return False


def _is_uri(target_str: str) -> bool:
    return "://" in target_str or (
        ":" in target_str and not Path(target_str).drive and not target_str.startswith("\\")
    )


def resolve_executable(executable: str) -> str | None:
    """Resolve an executable path, shortcut, URI, or command on PATH."""
    raw = executable.strip().strip('"')
    if not raw:
        return None
    expanded = os.path.expandvars(os.path.expanduser(raw))
    if _is_uri(expanded):
        return expanded
    path = Path(expanded)
    if path.exists():
        return str(path)
    which = shutil.which(expanded)
    if which:
        return which
    return None


class WindowsAppLauncher:
    """Launches or focuses a configured Windows application safely."""

    def launch(self, target: AppTarget) -> LaunchResult:
        """Focus an existing matching window (if enabled) or launch ``target``."""
        raw_exe = target.executable.strip()
        if not raw_exe:
            return LaunchResult(
                success=False,
                action="error",
                message="No target application configured. Select an app first.",
            )

        exe_stem = Path(raw_exe).stem if not _is_uri(raw_exe) else ""
        if target.focus_existing:
            hint = target.window_title_hint or target.name
            if _try_focus_window_windows(hint, exe_stem=exe_stem):
                msg = f"Focused running window for {target.name}"
                logger.info(msg)
                return LaunchResult(success=True, action="focused", message=msg)

        resolved = resolve_executable(raw_exe)
        if not resolved:
            msg = f"Application not found: {raw_exe}"
            logger.warning(msg)
            return LaunchResult(success=False, action="error", message=msg)

        try:
            # Shortcuts (.lnk), scripts, or URI schemes are best opened via ShellExecute/startfile
            lower = resolved.lower()
            if _is_uri(resolved) or lower.endswith((".lnk", ".url", ".appref-ms")):
                if hasattr(os, "startfile"):
                    os.startfile(resolved)  # type: ignore[attr-defined]
                else:
                    subprocess.Popen([resolved])
                msg = f"Launched {target.name} ({Path(resolved).name if not _is_uri(resolved) else resolved})"
                logger.info(msg)
                return LaunchResult(success=True, action="launched", message=msg)

            args_list = shlex.split(target.arguments, posix=False) if target.arguments.strip() else []
            cmd = [resolved, *args_list]

            cwd = target.working_dir.strip() or None
            if cwd is None and Path(resolved).is_file():
                cwd = str(Path(resolved).parent)

            creationflags = 0
            if sys.platform == "win32":
                creationflags = (
                    getattr(subprocess, "DETACHED_PROCESS", 0)
                    | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                )

            subprocess.Popen(
                cmd,
                cwd=cwd,
                creationflags=creationflags,
                close_fds=True,
            )
            msg = f"Launched {target.name}"
            logger.info("%s (%s)", msg, resolved)
            return LaunchResult(success=True, action="launched", message=msg)
        except Exception as exc:
            msg = f"Failed to launch {target.name}: {exc}"
            logger.exception(msg)
            return LaunchResult(success=False, action="error", message=msg)
