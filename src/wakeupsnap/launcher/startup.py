"""Windows per-user startup registration via HKCU Run registry key."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from wakeupsnap import APP_NAME

logger = logging.getLogger(__name__)

RUN_KEY_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"


def get_startup_command() -> str:
    """Build the command string used to launch WakeupSnap at Windows sign-in."""
    if getattr(sys, "frozen", False):
        return f'"{Path(sys.executable).resolve()}"'

    exe = Path(sys.executable)
    pythonw = exe.with_name("pythonw.exe")
    launcher = pythonw if pythonw.exists() else exe
    return f'"{launcher.resolve()}" -m wakeupsnap'


def is_startup_enabled() -> bool:
    """Return True if WakeupSnap is registered to start with Windows."""
    if sys.platform != "win32":
        return False
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY_PATH, 0, winreg.KEY_READ) as key:
            val, _ = winreg.QueryValueEx(key, APP_NAME)
            return bool(str(val).strip())
    except FileNotFoundError:
        return False
    except OSError as exc:
        logger.debug("Unable to read Windows startup key: %s", exc)
        return False


def set_startup_enabled(enabled: bool) -> bool:
    """Enable or disable per-user Windows sign-in auto-start. Returns success status."""
    if sys.platform != "win32":
        return False
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY_PATH, 0, winreg.KEY_SET_VALUE) as key:
            if enabled:
                winreg.SetValueEx(key, APP_NAME, 0, winreg.REG_SZ, get_startup_command())
            else:
                try:
                    winreg.DeleteValue(key, APP_NAME)
                except FileNotFoundError:
                    pass
        return True
    except OSError as exc:
        logger.warning("Failed to update Windows startup registry key: %s", exc)
        return False
