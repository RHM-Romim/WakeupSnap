"""Atomic JSON persistence for WakeupSnap settings and calibration profiles."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

from wakeupsnap.core.models import AppConfig, CalibrationProfile
from wakeupsnap.core.paths import get_calibration_path, get_config_path, get_data_dir

logger = logging.getLogger(__name__)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via a temporary file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class ConfigManager:
    """Loads and saves ``AppConfig`` and ``CalibrationProfile``."""

    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = data_dir if data_dir is not None else get_data_dir()
        self.config_path = get_config_path(self.data_dir)
        self.calibration_path = get_calibration_path(self.data_dir)

    def load_config(self) -> AppConfig:
        """Load configuration from disk, returning defaults if missing or invalid."""
        if not self.config_path.exists():
            return AppConfig()
        try:
            raw = json.loads(self.config_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("Config root is not a JSON object")
            return AppConfig.from_dict(raw)
        except Exception as exc:
            logger.warning("Failed to load config from %s: %s", self.config_path, exc)
            return AppConfig()

    def save_config(self, config: AppConfig) -> None:
        """Persist configuration atomically to disk."""
        _atomic_write_json(self.config_path, config.to_dict())

    def load_calibration(self) -> CalibrationProfile | None:
        """Load personalized calibration profile if present and valid."""
        if not self.calibration_path.exists():
            return None
        try:
            raw = json.loads(self.calibration_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("Calibration root is not a JSON object")
            return CalibrationProfile.from_dict(raw)
        except Exception as exc:
            logger.warning("Failed to load calibration from %s: %s", self.calibration_path, exc)
            return None

    def save_calibration(self, profile: CalibrationProfile) -> None:
        """Persist calibration profile atomically to disk."""
        _atomic_write_json(self.calibration_path, profile.to_dict())

    def clear_calibration(self) -> None:
        """Delete saved calibration profile if it exists."""
        try:
            self.calibration_path.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Failed to delete calibration file: %s", exc)
