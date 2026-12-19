"""Tests for atomic configuration and calibration persistence."""

from __future__ import annotations

from pathlib import Path

from wakeupsnap.core.config import ConfigManager
from wakeupsnap.core.models import AppConfig, AppTarget, TriggerMode


def test_config_roundtrip_and_corrupt_fallback(tmp_path: Path) -> None:
    mgr = ConfigManager(data_dir=tmp_path)

    # Missing file returns defaults cleanly
    default_cfg = mgr.load_config()
    assert default_cfg.trigger_mode == TriggerMode.SINGLE
    assert default_cfg.sensitivity == 0.5

    # Save custom settings
    custom = AppConfig(
        target=AppTarget(
            name="Antigravity",
            executable=r"C:\Apps\Antigravity.exe",
            arguments="--new-window",
            focus_existing=False,
            window_title_hint="Antigravity",
        ),
        trigger_mode=TriggerMode.DOUBLE,
        sensitivity=0.72,
        cooldown_sec=4.5,
        minimize_to_tray=False,
    )
    mgr.save_config(custom)

    loaded = mgr.load_config()
    assert loaded.target.executable == r"C:\Apps\Antigravity.exe"
    assert loaded.target.arguments == "--new-window"
    assert loaded.target.focus_existing is False
    assert loaded.trigger_mode == TriggerMode.DOUBLE
    assert abs(loaded.sensitivity - 0.72) < 1e-6
    assert loaded.cooldown_sec == 4.5
    assert loaded.minimize_to_tray is False

    # Corrupt file falls back cleanly without crashing
    mgr.config_path.write_text("{not valid json", encoding="utf-8")
    recovered = mgr.load_config()
    assert recovered.trigger_mode == TriggerMode.SINGLE
