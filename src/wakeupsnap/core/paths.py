"""Application data and configuration paths (Windows & PyInstaller safe)."""

from __future__ import annotations

import os
from pathlib import Path

from wakeupsnap import APP_NAME


def get_data_dir() -> Path:
    """Return the persistent user data directory for WakeupSnap.

    Supports overriding via the ``WAKEUPSNAP_DATA_DIR`` environment variable
    (useful for automated tests or portable installs).
    """
    override = os.environ.get("WAKEUPSNAP_DATA_DIR")
    if override:
        path = Path(override)
    else:
        appdata = os.environ.get("APPDATA")
        if appdata:
            path = Path(appdata) / APP_NAME
        else:
            path = Path.home() / f".{APP_NAME.lower()}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_config_path(data_dir: Path | None = None) -> Path:
    """Return the path to ``config.json``."""
    base = data_dir if data_dir is not None else get_data_dir()
    base.mkdir(parents=True, exist_ok=True)
    return base / "config.json"


def get_calibration_path(data_dir: Path | None = None) -> Path:
    """Return the path to ``calibration.json``."""
    base = data_dir if data_dir is not None else get_data_dir()
    base.mkdir(parents=True, exist_ok=True)
    return base / "calibration.json"


def get_log_path(data_dir: Path | None = None) -> Path:
    """Return the path to the application log file."""
    base = data_dir if data_dir is not None else get_data_dir()
    base.mkdir(parents=True, exist_ok=True)
    return base / "wakeupsnap.log"
