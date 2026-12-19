"""Modern 3-tab PySide6 dashboard window for WakeupSnap."""

from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QAction, QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from wakeupsnap import APP_NAME, __version__
from wakeupsnap.audio.capture import (
    AudioDeviceInfo,
    AudioStreamEngine,
    CandidateTransient,
    list_input_devices,
)
from wakeupsnap.audio.classifier import SnapClassifier
from wakeupsnap.audio.features import extract_features
from wakeupsnap.audio.trigger import TriggerEngine
from wakeupsnap.core.config import ConfigManager
from wakeupsnap.core.models import (
    AppConfig,
    AppTarget,
    CalibrationProfile,
    DetectionResult,
    TriggerMode,
)
from wakeupsnap.launcher.presets import get_builtin_presets
from wakeupsnap.launcher.startup import is_startup_enabled, set_startup_enabled
from wakeupsnap.launcher.windows_launcher import WindowsAppLauncher
from wakeupsnap.ui.calibration_dialog import CalibrationDialog
from wakeupsnap.ui.theme import create_app_icon, create_app_pixmap
from wakeupsnap.ui.widgets.level_meter import AudioLevelMeter
from wakeupsnap.ui.widgets.toggle_switch import ToggleSwitch

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    """Primary desktop interface for configuring, calibrating, and running WakeupSnap."""

    _sig_level = Signal(float, float)
    _sig_transient = Signal(object)
    _sig_audio_error = Signal(str)

    def __init__(
        self,
        config_manager: ConfigManager,
        launcher: WindowsAppLauncher | None = None,
    ) -> None:
        super().__init__()
        self._config_manager = config_manager
        self._launcher = launcher if launcher is not None else WindowsAppLauncher()
        self._presets = get_builtin_presets()

        self._config: AppConfig = self._config_manager.load_config()
        self._ensure_default_target()

        self._profile: CalibrationProfile | None = self._config_manager.load_calibration()
        self._classifier = SnapClassifier(
            profile=self._profile,
            sensitivity=self._config.sensitivity,
        )
        self._trigger = TriggerEngine(
            mode=self._config.trigger_mode,
            cooldown_sec=self._config.cooldown_sec,
            double_snap_min_sec=self._config.double_snap_min_sec,
            double_snap_max_sec=self._config.double_snap_max_sec,
        )

        self._devices: list[AudioDeviceInfo] = []
        self._engine: AudioStreamEngine | None = None
        self._quitting = False
        self._loading_ui = True

        # Session statistics for Activity tab
        self._snaps_detected_count = 0
        self._sounds_ignored_count = 0
        self._launches_count = 0

        self._sig_level.connect(self._on_level_ui)
        self._sig_transient.connect(self._on_transient_ui)
        self._sig_audio_error.connect(self._on_audio_error_ui)

        self.setWindowTitle(f"{APP_NAME} v{__version__}")
        self.setWindowIcon(create_app_icon(listening=False))
        self.setMinimumSize(780, 580)
        self.resize(850, 630)

        self._build_ui()
        self._setup_tray()
        self._populate_devices()
        self._apply_config_to_ui()
        self._refresh_calibration_card()
        self._refresh_target_summary()
        self._loading_ui = False

        self._status_timer = QTimer(self)
        self._status_timer.setInterval(250)
        self._status_timer.timeout.connect(self._poll_status_pill)
        self._status_timer.start()

        self._log("WakeupSnap ready. Calibrate once for crisp snap-vs-voice accuracy.")
        if self._config.auto_listen_on_start:
            QTimer.singleShot(300, self.start_listening)

    def _ensure_default_target(self) -> None:
        if not self._config.target.executable and self._presets:
            antigravity = self._presets[0]
            if antigravity.executable:
                self._config.target = AppTarget(
                    name=antigravity.name,
                    executable=antigravity.executable,
                    focus_existing=antigravity.focus_existing,
                    window_title_hint=antigravity.window_title_hint,
                )
                self._config_manager.save_config(self._config)

    # --- UI construction ---

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(14)

        # 1. Hero Header
        header_row = QHBoxLayout()
        header_row.setSpacing(12)

        self._logo_lbl = QLabel()
        self._logo_lbl.setFixedSize(40, 40)
        self._logo_lbl.setPixmap(create_app_pixmap(size=40, listening=False))

        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        title_line = QHBoxLayout()
        title_line.setSpacing(8)
        title_lbl = QLabel(APP_NAME)
        title_lbl.setObjectName("TitleLabel")
        ver_lbl = QLabel(f"v{__version__}")
        ver_lbl.setObjectName("VersionPill")
        title_line.addWidget(title_lbl)
        title_line.addWidget(ver_lbl)
        title_line.addStretch(1)

        subtitle_lbl = QLabel("Snap your fingers to launch or focus your Windows apps")
        subtitle_lbl.setObjectName("SubtitleLabel")
        title_col.addLayout(title_line)
        title_col.addWidget(subtitle_lbl)

        self._status_pill = QLabel("Stopped")
        self._status_pill.setObjectName("StatusPill")
        self._status_pill.setProperty("state", "stopped")
        self._status_pill.setFixedHeight(30)
        self._status_pill.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._listen_btn = QPushButton("Start Listening")
        self._listen_btn.setObjectName("PrimaryButton")
        self._listen_btn.setMinimumWidth(155)
        self._listen_btn.clicked.connect(self.toggle_listening)

        header_row.addWidget(self._logo_lbl)
        header_row.addLayout(title_col, stretch=1)
        header_row.addWidget(self._status_pill)
        header_row.addWidget(self._listen_btn)
        root.addLayout(header_row)

        # 2. Modern Navigation Bar
        nav_frame = QFrame()
        nav_frame.setObjectName("NavBar")
        nav_layout = QHBoxLayout(nav_frame)
        nav_layout.setContentsMargins(6, 6, 6, 6)
        nav_layout.setSpacing(6)

        self._nav_buttons: list[QPushButton] = []
        for idx, label in enumerate(("Dashboard", "App && Settings", "Activity Log")):
            btn = QPushButton(label)
            btn.setObjectName("NavTab")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked=False, i=idx: self._switch_tab(i))
            nav_layout.addWidget(btn)
            self._nav_buttons.append(btn)
        nav_layout.addStretch(1)
        root.addWidget(nav_frame)

        # 3. Stacked Tab Pages
        self._pages = QStackedWidget()
        self._pages.addWidget(self._build_dashboard_page())
        self._pages.addWidget(self._build_settings_page())
        self._pages.addWidget(self._build_activity_page())
        root.addWidget(self._pages, stretch=1)

        self._switch_tab(0)

    def _build_dashboard_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)

        # Card A: Live Microphone & Snap Radar
        mic_card = QFrame()
        mic_card.setObjectName("Card")
        mic_layout = QVBoxLayout(mic_card)
        mic_layout.setContentsMargins(16, 14, 16, 14)
        mic_layout.setSpacing(10)

        mic_top = QHBoxLayout()
        mic_top.setSpacing(8)
        mic_title = QLabel("Microphone & Snap Radar")
        mic_title.setObjectName("SectionTitle")

        self._device_combo = QComboBox()
        self._device_combo.setMinimumWidth(0)
        self._device_combo.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self._device_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._device_combo.currentIndexChanged.connect(self._on_device_changed)

        refresh_btn = QPushButton("Refresh")
        refresh_btn.setObjectName("GhostButton")
        refresh_btn.clicked.connect(self._refresh_devices)

        mic_settings_btn = QPushButton("Mic Settings")
        mic_settings_btn.setObjectName("GhostButton")
        mic_settings_btn.setToolTip(
            "Open Windows Sound Settings to adjust input volume or turn off AI Noise Cancellation"
        )
        mic_settings_btn.clicked.connect(self._open_windows_mic_settings)

        mic_top.addWidget(mic_title)
        mic_top.addSpacing(8)
        mic_top.addWidget(self._device_combo, stretch=1)
        mic_top.addWidget(refresh_btn)
        mic_top.addWidget(mic_settings_btn)

        self._level_meter = AudioLevelMeter(bar_count=52)
        self._last_detection_lbl = QLabel("Idle — click Start Listening to monitor your microphone.")
        self._last_detection_lbl.setObjectName("DetectionPill")
        self._last_detection_lbl.setProperty("kind", "ignored")

        mic_layout.addLayout(mic_top)
        mic_layout.addWidget(self._level_meter)
        mic_layout.addWidget(self._last_detection_lbl)
        layout.addWidget(mic_card)

        # Row B: 2 equal modern cards
        row = QHBoxLayout()
        row.setSpacing(14)

        # Left Card: Trigger Mode, Sensitivity & Active Target
        ctrl_card = QFrame()
        ctrl_card.setObjectName("Card")
        ctrl_layout = QVBoxLayout(ctrl_card)
        ctrl_layout.setContentsMargins(16, 14, 16, 14)
        ctrl_layout.setSpacing(12)

        ctrl_title = QLabel("Trigger & Target App")
        ctrl_title.setObjectName("SectionTitle")
        ctrl_layout.addWidget(ctrl_title)

        # Segmented trigger mode switch
        seg_frame = QFrame()
        seg_frame.setObjectName("SegmentGroup")
        seg_layout = QHBoxLayout(seg_frame)
        seg_layout.setContentsMargins(4, 4, 4, 4)
        seg_layout.setSpacing(4)

        self._single_mode_btn = QPushButton("Single Snap")
        self._single_mode_btn.setObjectName("SegmentBtn")
        self._single_mode_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._single_mode_btn.clicked.connect(lambda: self._set_trigger_mode(TriggerMode.SINGLE))

        self._double_mode_btn = QPushButton("Double Snap")
        self._double_mode_btn.setObjectName("SegmentBtn")
        self._double_mode_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._double_mode_btn.clicked.connect(lambda: self._set_trigger_mode(TriggerMode.DOUBLE))

        seg_layout.addWidget(self._single_mode_btn, stretch=1)
        seg_layout.addWidget(self._double_mode_btn, stretch=1)
        ctrl_layout.addWidget(seg_frame)

        # Sensitivity slider
        sens_header = QHBoxLayout()
        sens_lbl = QLabel("Detection Sensitivity")
        self._sens_value_lbl = QLabel("Balanced · 50%")
        self._sens_value_lbl.setObjectName("Chip")
        sens_header.addWidget(sens_lbl)
        sens_header.addStretch(1)
        sens_header.addWidget(self._sens_value_lbl)
        ctrl_layout.addLayout(sens_header)

        self._sens_slider = QSlider(Qt.Orientation.Horizontal)
        self._sens_slider.setRange(0, 100)
        self._sens_slider.valueChanged.connect(self._on_sensitivity_changed)
        ctrl_layout.addWidget(self._sens_slider)

        # Active target summary strip
        target_box = QFrame()
        target_box.setObjectName("InnerCard")
        tb_layout = QHBoxLayout(target_box)
        tb_layout.setContentsMargins(12, 10, 12, 10)
        tb_layout.setSpacing(8)

        tb_text_col = QVBoxLayout()
        tb_text_col.setSpacing(2)
        self._target_name_lbl = QLabel("Antigravity")
        self._target_name_lbl.setStyleSheet("font-weight: 700; color: #F8FAFC;")
        self._target_path_lbl = QLabel("Not configured")
        self._target_path_lbl.setObjectName("MutedText")
        tb_text_col.addWidget(self._target_name_lbl)
        tb_text_col.addWidget(self._target_path_lbl)

        quick_test_btn = QPushButton("Test")
        quick_test_btn.clicked.connect(self._test_launch)
        change_app_btn = QPushButton("Configure")
        change_app_btn.setObjectName("GhostButton")
        change_app_btn.clicked.connect(lambda: self._switch_tab(1))

        tb_layout.addLayout(tb_text_col, stretch=1)
        tb_layout.addWidget(quick_test_btn)
        tb_layout.addWidget(change_app_btn)
        ctrl_layout.addStretch(1)
        ctrl_layout.addWidget(target_box)

        # Right Card: Calibration Status
        cal_card = QFrame()
        cal_card.setObjectName("Card")
        cal_layout = QVBoxLayout(cal_card)
        cal_layout.setContentsMargins(16, 14, 16, 14)
        cal_layout.setSpacing(12)

        cal_title = QLabel("Snap vs. Voice Calibration")
        cal_title.setObjectName("SectionTitle")
        self._cal_status_lbl = QLabel("")
        self._cal_status_lbl.setWordWrap(True)

        cal_chips = QHBoxLayout()
        cal_chips.setSpacing(6)
        self._cal_chip_snaps = QLabel("0 Snaps")
        self._cal_chip_snaps.setObjectName("Chip")
        self._cal_chip_voice = QLabel("0 Voice")
        self._cal_chip_voice.setObjectName("Chip")
        self._cal_chip_thresh = QLabel("Default")
        self._cal_chip_thresh.setObjectName("Chip")
        cal_chips.addWidget(self._cal_chip_snaps)
        cal_chips.addWidget(self._cal_chip_voice)
        cal_chips.addWidget(self._cal_chip_thresh)
        cal_chips.addStretch(1)

        self._cal_detail_lbl = QLabel("")
        self._cal_detail_lbl.setWordWrap(True)
        self._cal_detail_lbl.setObjectName("MutedText")

        cal_btn_row = QHBoxLayout()
        cal_btn_row.setSpacing(8)
        self._calibrate_btn = QPushButton("Calibrate (8 Snaps + 15s Voice)")
        self._calibrate_btn.setObjectName("AccentButton")
        self._calibrate_btn.clicked.connect(self.open_calibration_wizard)
        self._reset_cal_btn = QPushButton("Reset")
        self._reset_cal_btn.setObjectName("GhostButton")
        self._reset_cal_btn.clicked.connect(self._reset_calibration)
        cal_btn_row.addWidget(self._calibrate_btn, stretch=1)
        cal_btn_row.addWidget(self._reset_cal_btn)

        cal_layout.addWidget(cal_title)
        cal_layout.addWidget(self._cal_status_lbl)
        cal_layout.addLayout(cal_chips)
        cal_layout.addWidget(self._cal_detail_lbl)
        cal_layout.addStretch(1)
        cal_layout.addLayout(cal_btn_row)

        row.addWidget(ctrl_card, stretch=1)
        row.addWidget(cal_card, stretch=1)
        layout.addLayout(row, stretch=1)
        return page

    def _build_settings_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)

        # Card 1: Target Application
        app_card = QFrame()
        app_card.setObjectName("Card")
        app_layout = QGridLayout(app_card)
        app_layout.setContentsMargins(16, 14, 16, 14)
        app_layout.setHorizontalSpacing(10)
        app_layout.setVerticalSpacing(10)
        app_layout.setColumnStretch(1, 1)

        app_title = QLabel("Target Application")
        app_title.setObjectName("SectionTitle")
        app_layout.addWidget(app_title, 0, 0, 1, 3)

        app_layout.addWidget(QLabel("Quick Preset:"), 1, 0)
        self._preset_combo = QComboBox()
        self._preset_combo.setMinimumWidth(0)
        self._preset_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._preset_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        for preset in self._presets:
            suffix = "" if preset.executable else " (browse to locate)"
            self._preset_combo.addItem(f"{preset.name}{suffix}", preset)
        self._preset_combo.addItem("Custom Application", None)
        self._preset_combo.currentIndexChanged.connect(self._on_preset_selected)
        app_layout.addWidget(self._preset_combo, 1, 1, 1, 2)

        app_layout.addWidget(QLabel("App Path / Command:"), 2, 0)
        self._exe_edit = QLineEdit()
        self._exe_edit.setPlaceholderText(r"e.g. C:\Users\...\Antigravity.exe or .lnk shortcut")
        self._exe_edit.editingFinished.connect(self._on_target_fields_changed)
        browse_btn = QPushButton("Browse...")
        browse_btn.clicked.connect(self._browse_target_app)
        app_layout.addWidget(self._exe_edit, 2, 1)
        app_layout.addWidget(browse_btn, 2, 2)

        app_layout.addWidget(QLabel("Arguments (optional):"), 3, 0)
        self._args_edit = QLineEdit()
        self._args_edit.setPlaceholderText("Optional CLI flags")
        self._args_edit.editingFinished.connect(self._on_target_fields_changed)
        app_layout.addWidget(self._args_edit, 3, 1, 1, 2)

        app_layout.addWidget(QLabel("Window Title Hint:"), 4, 0)
        self._title_hint_edit = QLineEdit()
        self._title_hint_edit.setPlaceholderText("Substring to focus an already open window (e.g. Antigravity)")
        self._title_hint_edit.editingFinished.connect(self._on_target_fields_changed)
        app_layout.addWidget(self._title_hint_edit, 4, 1, 1, 2)

        bottom_app_row = QHBoxLayout()
        self._focus_checkbox = ToggleSwitch("Focus existing window if already open")
        self._focus_checkbox.toggled.connect(self._on_target_fields_changed)
        self._test_launch_btn = QPushButton("Test Launch")
        self._test_launch_btn.setObjectName("PrimaryButton")
        self._test_launch_btn.clicked.connect(self._test_launch)
        bottom_app_row.addWidget(self._focus_checkbox)
        bottom_app_row.addStretch(1)
        bottom_app_row.addWidget(self._test_launch_btn)
        app_layout.addLayout(bottom_app_row, 5, 0, 1, 3)

        layout.addWidget(app_card)

        # Card 2: Timing & System Preferences
        pref_card = QFrame()
        pref_card.setObjectName("Card")
        pref_layout = QVBoxLayout(pref_card)
        pref_layout.setContentsMargins(16, 14, 16, 14)
        pref_layout.setSpacing(12)

        pref_title = QLabel("Timing & System Preferences")
        pref_title.setObjectName("SectionTitle")
        pref_layout.addWidget(pref_title)

        timing_row = QHBoxLayout()
        timing_row.setSpacing(16)

        cool_lbl = QLabel("Launch Cooldown:")
        self._cooldown_spin = QDoubleSpinBox()
        self._cooldown_spin.setRange(0.5, 15.0)
        self._cooldown_spin.setSingleStep(0.5)
        self._cooldown_spin.setSuffix(" s")
        self._cooldown_spin.valueChanged.connect(self._on_cooldown_changed)

        dbl_lbl = QLabel("Double-Snap Window:")
        self._double_max_spin = QSpinBox()
        self._double_max_spin.setRange(250, 1200)
        self._double_max_spin.setSingleStep(50)
        self._double_max_spin.setSuffix(" ms")
        self._double_max_spin.valueChanged.connect(self._on_double_window_changed)

        timing_row.addWidget(cool_lbl)
        timing_row.addWidget(self._cooldown_spin)
        timing_row.addSpacing(12)
        timing_row.addWidget(dbl_lbl)
        timing_row.addWidget(self._double_max_spin)
        timing_row.addStretch(1)
        pref_layout.addLayout(timing_row)

        self._tray_checkbox = ToggleSwitch("Minimize to system tray when closing window")
        self._tray_checkbox.toggled.connect(self._on_tray_pref_changed)

        self._auto_listen_checkbox = ToggleSwitch("Start listening automatically when WakeupSnap opens")
        self._auto_listen_checkbox.toggled.connect(self._on_auto_listen_changed)

        self._startup_checkbox = ToggleSwitch("Launch WakeupSnap automatically when Windows starts")
        self._startup_checkbox.toggled.connect(self._on_startup_changed)

        pref_layout.addWidget(self._tray_checkbox)
        pref_layout.addWidget(self._auto_listen_checkbox)
        pref_layout.addWidget(self._startup_checkbox)
        pref_layout.addStretch(1)

        layout.addWidget(pref_card, stretch=1)
        return page

    def _build_activity_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)

        # Stats row
        stats_row = QHBoxLayout()
        stats_row.setSpacing(12)

        self._stat_snaps_lbl = self._make_stat_card(stats_row, "Snaps Matched", "#34D399")
        self._stat_ignored_lbl = self._make_stat_card(stats_row, "Sounds Ignored", "#94A3B8")
        self._stat_launches_lbl = self._make_stat_card(stats_row, "Apps Launched", "#38BDF8")
        layout.addLayout(stats_row)

        # Log card
        log_card = QFrame()
        log_card.setObjectName("Card")
        log_layout = QVBoxLayout(log_card)
        log_layout.setContentsMargins(16, 12, 16, 14)
        log_layout.setSpacing(10)

        log_header = QHBoxLayout()
        log_title = QLabel("Live Detection & Launch Log")
        log_title.setObjectName("SectionTitle")
        self._log_ignored_toggle = ToggleSwitch("Log ignored sounds")
        self._log_ignored_toggle.setChecked(False)
        clear_log_btn = QPushButton("Clear Log")
        clear_log_btn.setObjectName("GhostButton")
        clear_log_btn.clicked.connect(self._clear_log)

        log_header.addWidget(log_title)
        log_header.addStretch(1)
        log_header.addWidget(self._log_ignored_toggle)
        log_header.addSpacing(8)
        log_header.addWidget(clear_log_btn)

        self._log_view = QPlainTextEdit()
        self._log_view.setObjectName("LogView")
        self._log_view.setReadOnly(True)
        self._log_view.setMaximumBlockCount(400)

        log_layout.addLayout(log_header)
        log_layout.addWidget(self._log_view, stretch=1)
        layout.addWidget(log_card, stretch=1)
        return page

    @staticmethod
    def _make_stat_card(parent_layout: QHBoxLayout, label: str, accent_hex: str) -> QLabel:
        card = QFrame()
        card.setObjectName("Card")
        v = QVBoxLayout(card)
        v.setContentsMargins(14, 10, 14, 10)
        v.setSpacing(2)
        val_lbl = QLabel("0")
        val_lbl.setObjectName("MetricValue")
        val_lbl.setStyleSheet(f"font-size: 22px; font-weight: 700; color: {accent_hex};")
        cap_lbl = QLabel(label)
        cap_lbl.setObjectName("MetricLabel")
        v.addWidget(val_lbl)
        v.addWidget(cap_lbl)
        parent_layout.addWidget(card, stretch=1)
        return val_lbl

    def _switch_tab(self, index: int) -> None:
        self._pages.setCurrentIndex(index)
        for i, btn in enumerate(self._nav_buttons):
            btn.setProperty("active", "true" if i == index else "false")
            self._repolish(btn)

    def _setup_tray(self) -> None:
        self._tray: QSystemTrayIcon | None = None
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return

        tray = QSystemTrayIcon(create_app_icon(listening=False), self)
        tray.setToolTip(f"{APP_NAME} — Stopped")

        menu = QMenu()
        show_action = QAction("Open WakeupSnap", self)
        show_action.triggered.connect(self._restore_from_tray)
        self._tray_toggle_action = QAction("Start Listening", self)
        self._tray_toggle_action.triggered.connect(self.toggle_listening)
        cal_action = QAction("Calibrate (8 Snaps + 15s Voice)...", self)
        cal_action.triggered.connect(self._open_calibration_from_tray)
        quit_action = QAction("Quit WakeupSnap", self)
        quit_action.triggered.connect(self._quit_application)

        menu.addAction(show_action)
        menu.addAction(self._tray_toggle_action)
        menu.addAction(cal_action)
        menu.addSeparator()
        menu.addAction(quit_action)

        tray.setContextMenu(menu)
        tray.activated.connect(self._on_tray_activated)
        tray.show()
        self._tray = tray

    def _refresh_devices(self) -> None:
        was_listening = self._engine is not None and self._engine.is_running
        if was_listening:
            self.stop_listening()
        self._populate_devices(reinit=True)
        self._log("Refreshed microphone device list.")
        if was_listening:
            self.start_listening()

    def _populate_devices(self, reinit: bool = False) -> None:
        was_loading = self._loading_ui
        self._loading_ui = True
        self._devices = list_input_devices(reinit=reinit)
        self._device_combo.clear()
        self._device_combo.addItem("System Default Microphone", None)

        selected_row = 0
        for dev in self._devices:
            self._device_combo.addItem(dev.display_name, dev.index)
            if (
                self._config.input_device_index is not None
                and dev.index == self._config.input_device_index
            ) or (
                self._config.input_device_name
                and dev.name == self._config.input_device_name
            ):
                selected_row = self._device_combo.count() - 1

        self._device_combo.setCurrentIndex(selected_row)
        self._loading_ui = was_loading

    def _apply_config_to_ui(self) -> None:
        self._update_trigger_segment_ui(self._config.trigger_mode)

        sens_pct = int(round(self._config.sensitivity * 100))
        self._sens_slider.setValue(sens_pct)
        self._update_sensitivity_label(sens_pct)

        self._cooldown_spin.setValue(self._config.cooldown_sec)
        self._double_max_spin.setValue(int(round(self._config.double_snap_max_sec * 1000)))
        self._tray_checkbox.setChecked(self._config.minimize_to_tray)
        self._auto_listen_checkbox.setChecked(self._config.auto_listen_on_start)
        self._startup_checkbox.setChecked(is_startup_enabled())

        self._exe_edit.setText(self._config.target.executable)
        self._args_edit.setText(self._config.target.arguments)
        self._title_hint_edit.setText(self._config.target.window_title_hint)
        self._focus_checkbox.setChecked(self._config.target.focus_existing)

        matched_idx = self._preset_combo.count() - 1
        for i in range(len(self._presets)):
            if self._presets[i].name.lower() == self._config.target.name.lower():
                matched_idx = i
                break
        self._preset_combo.setCurrentIndex(matched_idx)

    def _refresh_target_summary(self) -> None:
        name = self._config.target.name or "No App Selected"
        exe = self._config.target.executable.strip()
        self._target_name_lbl.setText(name)
        if exe:
            short = exe if len(exe) <= 44 else f"...{exe[-41:]}"
            self._target_path_lbl.setText(short)
            self._target_path_lbl.setToolTip(exe)
        else:
            self._target_path_lbl.setText("Click Configure to choose an app")
            self._target_path_lbl.setToolTip("")

    def _refresh_calibration_card(self) -> None:
        if self._profile is None:
            self._cal_status_lbl.setText(
                "<span style='color:#FCD34D; font-weight:700;'>Not Calibrated — Default Heuristic Active</span>"
            )
            self._cal_chip_snaps.setText("0 Snaps")
            self._cal_chip_voice.setText("0 Voice")
            self._cal_chip_thresh.setText("Default")
            self._cal_detail_lbl.setText(
                "Run the quick 25-second calibration (8 finger snaps + 15s talking) so WakeupSnap "
                "learns your room and ignores speech."
            )
            self._reset_cal_btn.setEnabled(False)
        else:
            p = self._profile
            if p.separation_margin >= 0.30:
                quality, color = "Excellent Separation", "#6EE7B7"
            elif p.separation_margin >= 0.08:
                quality, color = "Good Separation", "#7DD3FC"
            else:
                quality, color = "Low Separation — Recalibrate", "#FCA5A5"
            self._cal_status_lbl.setText(
                f"<span style='color:{color}; font-weight:700;'>Calibrated · {quality}</span>"
            )
            self._cal_chip_snaps.setText(f"{p.snap_count} Snaps")
            self._cal_chip_voice.setText(f"{p.voice_sample_count} Voice")
            self._cal_chip_thresh.setText(f"{p.decision_threshold * 100:.0f}% Thresh")
            self._cal_detail_lbl.setText(
                f"Trained on {p.voice_duration_sec:.0f}s voice + {p.snap_count} snaps "
                f"(margin {p.separation_margin * 100:+.1f}%)."
            )
            self._reset_cal_btn.setEnabled(True)

    # --- Settings event handlers ---

    def _save_config(self) -> None:
        self._config_manager.save_config(self._config)

    def _on_device_changed(self) -> None:
        if self._loading_ui:
            return
        dev_idx = self._device_combo.currentData()
        self._config.input_device_index = dev_idx
        self._config.input_device_name = ""
        if dev_idx is not None:
            for dev in self._devices:
                if dev.index == dev_idx:
                    self._config.input_device_name = dev.name
                    break
        self._save_config()

        if self._engine is not None and self._engine.is_running:
            self.stop_listening()
            self.start_listening()

    def _update_trigger_segment_ui(self, mode: TriggerMode) -> None:
        self._single_mode_btn.setProperty("active", "true" if mode == TriggerMode.SINGLE else "false")
        self._double_mode_btn.setProperty("active", "true" if mode == TriggerMode.DOUBLE else "false")
        self._repolish(self._single_mode_btn)
        self._repolish(self._double_mode_btn)

    def _set_trigger_mode(self, mode: TriggerMode) -> None:
        self._update_trigger_segment_ui(mode)
        if self._loading_ui:
            return
        self._config.trigger_mode = mode
        self._trigger.configure(mode=mode)
        self._save_config()
        self._log(f"Trigger mode switched to: {mode.value.title()} Snap.")

    def _update_sensitivity_label(self, pct: int) -> None:
        tag = "Strict" if pct < 35 else "Sensitive" if pct > 65 else "Balanced"
        self._sens_value_lbl.setText(f"{tag} · {pct}%")

    def _on_sensitivity_changed(self, value: int) -> None:
        self._update_sensitivity_label(value)
        if self._loading_ui:
            return
        sens = value / 100.0
        self._config.sensitivity = sens
        self._classifier.set_sensitivity(sens)
        self._save_config()

    def _on_cooldown_changed(self, value: float) -> None:
        if self._loading_ui:
            return
        self._config.cooldown_sec = float(value)
        self._trigger.configure(cooldown_sec=float(value))
        self._save_config()

    def _on_double_window_changed(self, value_ms: int) -> None:
        if self._loading_ui:
            return
        sec = value_ms / 1000.0
        self._config.double_snap_max_sec = sec
        self._trigger.configure(double_snap_max_sec=sec)
        self._save_config()

    def _on_tray_pref_changed(self, checked: bool) -> None:
        if self._loading_ui:
            return
        self._config.minimize_to_tray = checked
        self._save_config()

    def _on_auto_listen_changed(self, checked: bool) -> None:
        if self._loading_ui:
            return
        self._config.auto_listen_on_start = checked
        self._save_config()

    def _on_startup_changed(self, checked: bool) -> None:
        if self._loading_ui:
            return
        ok = set_startup_enabled(checked)
        if ok:
            state = "enabled" if checked else "disabled"
            self._log(f"Windows sign-in auto-start {state}.")
        else:
            self._loading_ui = True
            self._startup_checkbox.setChecked(not checked)
            self._loading_ui = False
            self._log("Could not update Windows startup setting.")

    def _on_preset_selected(self) -> None:
        if self._loading_ui:
            return
        preset = self._preset_combo.currentData()
        if isinstance(preset, AppTarget):
            self._loading_ui = True
            self._config.target = AppTarget(
                name=preset.name,
                executable=preset.executable,
                arguments=preset.arguments,
                focus_existing=self._focus_checkbox.isChecked(),
                window_title_hint=preset.window_title_hint,
            )
            self._exe_edit.setText(preset.executable)
            self._args_edit.setText(preset.arguments)
            self._title_hint_edit.setText(preset.window_title_hint)
            self._loading_ui = False
            self._refresh_target_summary()
            self._save_config()
            self._log(f"Selected preset: {preset.name}")

    def _browse_target_app(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Application to Launch",
            "",
            "Applications (*.exe *.lnk *.bat *.cmd);;All Files (*.*)",
        )
        if not file_path:
            return
        stem = Path(file_path).stem
        self._loading_ui = True
        self._exe_edit.setText(file_path)
        self._title_hint_edit.setText(stem)
        self._preset_combo.setCurrentIndex(self._preset_combo.count() - 1)
        self._loading_ui = False
        self._config.target = AppTarget(
            name=stem,
            executable=file_path,
            arguments=self._args_edit.text().strip(),
            focus_existing=self._focus_checkbox.isChecked(),
            window_title_hint=stem,
        )
        self._refresh_target_summary()
        self._save_config()
        self._log(f"Target application set to: {file_path}")

    def _on_target_fields_changed(self) -> None:
        if self._loading_ui:
            return
        exe = self._exe_edit.text().strip()
        args = self._args_edit.text().strip()
        hint_raw = self._title_hint_edit.text().strip()
        preset = self._preset_combo.currentData()
        if isinstance(preset, AppTarget) and preset.executable == exe:
            name = preset.name
            hint = hint_raw or preset.window_title_hint
        else:
            name = Path(exe).stem if exe else "Custom App"
            hint = hint_raw or name

        self._config.target = AppTarget(
            name=name,
            executable=exe,
            arguments=args,
            focus_existing=self._focus_checkbox.isChecked(),
            window_title_hint=hint,
        )
        self._refresh_target_summary()
        self._save_config()

    def _test_launch(self) -> None:
        self._on_target_fields_changed()
        res = self._launcher.launch(self._config.target)
        self._log(f"[Test Launch] {res.message}")
        if not res.success:
            QMessageBox.warning(self, "Launch Failed", res.message)

    # --- Listening lifecycle ---

    def toggle_listening(self) -> None:
        if self._engine is not None and self._engine.is_running:
            self.stop_listening()
        else:
            self.start_listening()

    def start_listening(self) -> None:
        if self._engine is not None and self._engine.is_running:
            return

        self._trigger.reset()
        self._engine = AudioStreamEngine(
            sample_rate=self._config.sample_rate,
            device_index=self._config.input_device_index,
            min_peak_threshold=0.006,
            snr_ratio=4.0,
            onset_mode="highpass",
            on_level=self._on_level_thread,
            on_transient=self._on_transient_thread,
            on_error=self._on_error_thread,
        )
        try:
            sr = self._engine.start()
        except Exception as exc:
            self._engine = None
            QMessageBox.critical(self, "Microphone Error", str(exc))
            self._log(f"ERROR: {exc}")
            return

        self._listen_btn.setText("Stop Listening")
        self._listen_btn.setObjectName("StopButton")
        self._repolish(self._listen_btn)
        self._set_status_pill("Listening", "listening")
        self._set_detection_pill("Listening for finger snaps...", "ignored")
        self._logo_lbl.setPixmap(create_app_pixmap(size=40, listening=True))
        self.setWindowIcon(create_app_icon(listening=True))
        if self._tray is not None:
            self._tray.setIcon(create_app_icon(listening=True))
            self._tray.setToolTip(f"{APP_NAME} — Listening ({self._config.trigger_mode.value} snap)")
            self._tray_toggle_action.setText("Stop Listening")

        self._log(
            f"Listening started ({sr} Hz, {self._config.trigger_mode.value} snap mode, "
            f"{'calibrated' if self._classifier.is_calibrated else 'default profile'})."
        )

    def stop_listening(self) -> None:
        if self._engine is not None:
            self._engine.stop()
            self._engine = None
        self._level_meter.reset()
        self._listen_btn.setText("Start Listening")
        self._listen_btn.setObjectName("PrimaryButton")
        self._repolish(self._listen_btn)
        self._set_status_pill("Stopped", "stopped")
        self._set_detection_pill("Stopped — click Start Listening to resume.", "ignored")
        self._logo_lbl.setPixmap(create_app_pixmap(size=40, listening=False))
        self.setWindowIcon(create_app_icon(listening=False))
        if self._tray is not None:
            self._tray.setIcon(create_app_icon(listening=False))
            self._tray.setToolTip(f"{APP_NAME} — Stopped")
            self._tray_toggle_action.setText("Start Listening")
        self._log("Listening stopped.")

    # --- Calibration ---

    def open_calibration_wizard(self) -> None:
        was_listening = self._engine is not None and self._engine.is_running
        if was_listening:
            self.stop_listening()

        dialog = CalibrationDialog(
            device_index=self._config.input_device_index,
            sample_rate=self._config.sample_rate,
            parent=self,
        )
        if dialog.exec() == CalibrationDialog.DialogCode.Accepted and dialog.result_profile:
            self._profile = dialog.result_profile
            self._classifier.set_profile(self._profile)
            self._config_manager.save_calibration(self._profile)
            self._refresh_calibration_card()
            self._log(
                f"Calibration saved ({self._profile.snap_count} snaps + "
                f"{self._profile.voice_sample_count} voice samples, "
                f"margin {self._profile.separation_margin * 100:+.1f}%)."
            )

        if was_listening:
            self.start_listening()

    def _reset_calibration(self) -> None:
        self._profile = None
        self._classifier.set_profile(None)
        self._config_manager.clear_calibration()
        self._refresh_calibration_card()
        self._log("Calibration profile cleared (reverted to default heuristic).")

    # --- Audio callbacks (worker thread -> Qt signals) ---

    def _on_level_thread(self, rms: float, peak: float) -> None:
        self._sig_level.emit(rms, peak)

    def _on_transient_thread(self, candidate: CandidateTransient) -> None:
        self._sig_transient.emit(candidate)

    def _on_error_thread(self, message: str) -> None:
        self._sig_audio_error.emit(message)

    def _on_level_ui(self, rms: float, peak: float) -> None:
        self._level_meter.set_level(rms, peak)

    def _on_transient_ui(self, candidate: object) -> None:
        if not isinstance(candidate, CandidateTransient):
            return
        features = extract_features(
            candidate.window,
            sample_rate=candidate.sample_rate,
            peak_index=candidate.peak_index,
        )
        detection: DetectionResult = self._classifier.classify(
            features, timestamp=candidate.timestamp
        )
        status = self._trigger.process_detection(detection)

        conf_pct = detection.confidence * 100.0
        centroid_hz = int(round(features.spectral_centroid_khz * 1000.0))
        snap_band_pct = int(round(features.snap_band_ratio * 100.0))

        if detection.is_snap:
            self._snaps_detected_count += 1
            self._stat_snaps_lbl.setText(str(self._snaps_detected_count))
            self._level_meter.flash_snap()
            self._set_detection_pill(
                f"Snap matched · {conf_pct:.0f}% conf · {centroid_hz} Hz · {snap_band_pct}% snap band",
                "snap",
            )
        else:
            self._sounds_ignored_count += 1
            self._stat_ignored_lbl.setText(str(self._sounds_ignored_count))
            self._set_detection_pill(
                f"Ignored · {conf_pct:.0f}% conf · {centroid_hz} Hz · {detection.reason}",
                "ignored",
            )
            if self._log_ignored_toggle.isChecked():
                self._log(
                    f"IGNORED ({conf_pct:.0f}%, {centroid_hz} Hz): {detection.reason}"
                )

        if status.state == "awaiting_second_snap":
            self._set_status_pill("Snap 1/2 — Waiting...", "awaiting")
            self._log(f"Snap 1/2 heard ({conf_pct:.0f}% conf) — snap again to launch.")
        elif status.triggered and status.event is not None:
            self._set_status_pill("Triggered!", "triggered")
            self._log(f"TRIGGERED: {status.message}")
            launch_res = self._launcher.launch(self._config.target)
            if launch_res.success:
                self._launches_count += 1
                self._stat_launches_lbl.setText(str(self._launches_count))
            self._log(f"ACTION: {launch_res.message}")
            if self._tray is not None and not self.isVisible():
                self._tray.showMessage(
                    APP_NAME,
                    launch_res.message,
                    QSystemTrayIcon.MessageIcon.Information,
                    2500,
                )
            QTimer.singleShot(1200, self._poll_status_pill)
        elif detection.is_snap and status.state == "cooldown":
            self._log(status.message)

    def _on_audio_error_ui(self, message: str) -> None:
        self.stop_listening()
        self._log(f"AUDIO ERROR: {message}")
        QMessageBox.warning(self, "Audio Stream Interrupted", message)

    def _poll_status_pill(self) -> None:
        if self._engine is None or not self._engine.is_running:
            return
        if self._trigger.is_awaiting_second_snap():
            self._set_status_pill("Snap 1/2 — Waiting...", "awaiting")
        else:
            self._set_status_pill("Listening", "listening")

    # --- Helpers & tray management ---

    def _set_status_pill(self, text: str, state: str) -> None:
        self._status_pill.setText(text)
        self._status_pill.setProperty("state", state)
        self._repolish(self._status_pill)

    def _set_detection_pill(self, text: str, kind: str) -> None:
        self._last_detection_lbl.setText(text)
        self._last_detection_lbl.setProperty("kind", kind)
        self._repolish(self._last_detection_lbl)

    @staticmethod
    def _repolish(widget: QWidget) -> None:
        widget.style().unpolish(widget)
        widget.style().polish(widget)
        widget.update()

    def _open_windows_mic_settings(self) -> None:
        try:
            if hasattr(os, "startfile"):
                os.startfile("ms-settings:sound")  # type: ignore[attr-defined]
        except Exception as exc:
            self._log(f"Could not open Windows Sound Settings: {exc}")

    def _clear_log(self) -> None:
        self._log_view.clear()
        self._snaps_detected_count = 0
        self._sounds_ignored_count = 0
        self._launches_count = 0
        self._stat_snaps_lbl.setText("0")
        self._stat_ignored_lbl.setText("0")
        self._stat_launches_lbl.setText("0")

    def _log(self, message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self._log_view.appendPlainText(f"[{ts}] {message}")

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self._restore_from_tray()

    def _restore_from_tray(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def _open_calibration_from_tray(self) -> None:
        self._restore_from_tray()
        self.open_calibration_wizard()

    def _quit_application(self) -> None:
        self._quitting = True
        self._on_target_fields_changed()
        self.stop_listening()
        if self._tray is not None:
            self._tray.hide()
        QApplication.quit()

    def closeEvent(self, event: QCloseEvent) -> None:
        self._on_target_fields_changed()
        if (
            not self._quitting
            and self._config.minimize_to_tray
            and self._tray is not None
            and self._tray.isVisible()
        ):
            event.ignore()
            self.hide()
            self._tray.showMessage(
                APP_NAME,
                "WakeupSnap is still running in the system tray.",
                QSystemTrayIcon.MessageIcon.Information,
                2000,
            )
            return

        self.stop_listening()
        if self._tray is not None:
            self._tray.hide()
        event.accept()
