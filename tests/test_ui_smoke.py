"""Offscreen PySide6 smoke tests covering modernized tabs, controls, and dialogs."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from .conftest import make_finger_snap_window, make_speech_plosive_window
from wakeupsnap.audio.capture import CandidateTransient
from wakeupsnap.core.config import ConfigManager
from wakeupsnap.launcher.windows_launcher import LaunchResult
from wakeupsnap.ui.calibration_dialog import CalibrationDialog
from wakeupsnap.ui.main_window import MainWindow
from wakeupsnap.ui.theme import DARK_STYLESHEET


def _get_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
        app.setStyleSheet(DARK_STYLESHEET)
    assert isinstance(app, QApplication)
    return app


def test_main_window_tabs_controls_and_detection_flow(tmp_path: Path) -> None:
    _get_qapp()
    mgr = ConfigManager(data_dir=tmp_path)
    fake_launcher = MagicMock()
    fake_launcher.launch.return_value = LaunchResult(
        success=True, action="launched", message="Launched Antigravity"
    )

    win = MainWindow(config_manager=mgr, launcher=fake_launcher)
    assert win.windowTitle().startswith("WakeupSnap")

    # Test switching through all 3 tabs
    for tab_idx in (0, 1, 2, 0):
        win._switch_tab(tab_idx)
        assert win._pages.currentIndex() == tab_idx

    # Test modernized segmented trigger toggle, sensitivity slider, and double-snap window
    win._double_mode_btn.click()
    win._sens_slider.setValue(65)
    win._double_max_spin.setValue(750)
    win._auto_listen_checkbox.setChecked(True)

    saved = mgr.load_config()
    assert saved.trigger_mode.value == "double"
    assert abs(saved.sensitivity - 0.65) < 1e-6
    assert abs(saved.double_snap_max_sec - 0.75) < 1e-6
    assert saved.auto_listen_on_start is True

    # Switch back to single-snap mode and feed a synthetic snap & speech transient directly
    win._single_mode_btn.click()
    sr = 44100
    peak_idx = int(round(0.030 * sr))

    speech_win = make_speech_plosive_window(sample_rate=sr, peak=0.45)
    win._on_transient_ui(
        CandidateTransient(
            timestamp=1.0,
            window=speech_win,
            sample_rate=sr,
            peak_index=peak_idx,
            peak_amplitude=0.45,
            hf_peak_amplitude=0.05,
            noise_floor_rms=0.003,
        )
    )
    assert win._sounds_ignored_count == 1
    assert win._launches_count == 0
    fake_launcher.launch.assert_not_called()

    snap_win = make_finger_snap_window(sample_rate=sr, peak=0.50)
    win._on_transient_ui(
        CandidateTransient(
            timestamp=2.0,
            window=snap_win,
            sample_rate=sr,
            peak_index=peak_idx,
            peak_amplitude=0.50,
            hf_peak_amplitude=0.48,
            noise_floor_rms=0.003,
        )
    )
    assert win._snaps_detected_count == 1
    assert win._launches_count == 1
    fake_launcher.launch.assert_called_once()

    # Calibration dialog smoke test across all 4 steps
    dlg = CalibrationDialog(parent=win)
    assert dlg.windowTitle().startswith("WakeupSnap")
    for step in range(4):
        dlg._stack.setCurrentIndex(step)
        dlg._update_stepper(step)
    dlg.close()

    win._quitting = True
    win.close()
