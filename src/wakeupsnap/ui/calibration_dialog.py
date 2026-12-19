"""Guided 4-step Calibration Wizard (Mic Check -> 8 Snaps -> 15s Voice -> Summary)."""

from __future__ import annotations

import logging
import os

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from wakeupsnap.audio.calibration import (
    TARGET_SNAP_COUNT,
    TARGET_VOICE_DURATION_SEC,
    CalibrationSession,
)
from wakeupsnap.audio.capture import AudioStreamEngine, CandidateTransient
from wakeupsnap.core.models import CalibrationProfile
from wakeupsnap.ui.widgets.level_meter import AudioLevelMeter
from wakeupsnap.ui.widgets.snap_dots import SnapProgressDots

logger = logging.getLogger(__name__)


def _open_windows_sound_settings() -> None:
    try:
        if hasattr(os, "startfile"):
            os.startfile("ms-settings:sound")  # type: ignore[attr-defined]
    except Exception as exc:
        logger.debug("Unable to open Windows Sound Settings: %s", exc)


class CalibrationDialog(QDialog):
    """Interactive wizard that records 8 snaps and 15 seconds of normal speech."""

    _sig_level = Signal(float, float)
    _sig_transient = Signal(object)
    _sig_voice_progress = Signal(float, float)
    _sig_error = Signal(str)

    def __init__(
        self,
        device_index: int | None = None,
        sample_rate: int = 44100,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("WakeupSnap — Snap & Voice Calibration")
        self.setModal(True)
        self.setMinimumSize(640, 540)
        self.resize(660, 560)

        self._device_index = device_index
        self._sample_rate = sample_rate
        self._session = CalibrationSession(
            target_snaps=TARGET_SNAP_COUNT,
            target_voice_sec=TARGET_VOICE_DURATION_SEC,
            sample_rate=sample_rate,
        )
        self._engine: AudioStreamEngine | None = None
        self._mode: str = "idle"  # "idle" | "preview" | "snaps" | "voice"
        self._preview_started = False
        self.result_profile: CalibrationProfile | None = None

        self._sig_level.connect(self._on_level_ui)
        self._sig_transient.connect(self._on_transient_ui)
        self._sig_voice_progress.connect(self._on_voice_progress_ui)
        self._sig_error.connect(self._on_audio_error_ui)

        self._build_ui()
        self._update_stepper(0)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(12)

        header = QLabel("Snap & Voice Calibration")
        header.setObjectName("TitleLabel")
        subtitle = QLabel(
            "Teach WakeupSnap the acoustic signature of your finger snaps vs. your speaking voice."
        )
        subtitle.setObjectName("SubtitleLabel")
        subtitle.setWordWrap(True)
        root.addWidget(header)
        root.addWidget(subtitle)

        # 4-step visual stepper bar
        stepper_row = QHBoxLayout()
        stepper_row.setSpacing(8)
        self._step_badges: list[QLabel] = []
        for label in ("1. Mic Check", "2. 8 Snaps", "3. 15s Voice", "4. Summary"):
            badge = QLabel(label)
            badge.setObjectName("StepBadge")
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            stepper_row.addWidget(badge, stretch=1)
            self._step_badges.append(badge)
        root.addLayout(stepper_row)

        self._stack = QStackedWidget()
        root.addWidget(self._stack, stretch=1)

        self._stack.addWidget(self._build_intro_page())
        self._stack.addWidget(self._build_snap_page())
        self._stack.addWidget(self._build_voice_page())
        self._stack.addWidget(self._build_summary_page())

        # Shared live microphone visualizer
        meter_card = QFrame()
        meter_card.setObjectName("Card")
        meter_layout = QVBoxLayout(meter_card)
        meter_layout.setContentsMargins(14, 10, 14, 12)
        meter_layout.setSpacing(8)

        meter_top = QHBoxLayout()
        meter_label = QLabel("Live Microphone Input")
        meter_label.setObjectName("SectionTitle")
        sound_btn = QPushButton("Windows Mic Settings")
        sound_btn.setObjectName("GhostButton")
        sound_btn.setToolTip(
            "Open Windows Sound Settings if your laptop AI Noise Cancellation suppresses finger snaps"
        )
        sound_btn.clicked.connect(_open_windows_sound_settings)
        meter_top.addWidget(meter_label)
        meter_top.addStretch(1)
        meter_top.addWidget(sound_btn)

        self._meter = AudioLevelMeter(bar_count=40)
        meter_layout.addLayout(meter_top)
        meter_layout.addWidget(self._meter)
        root.addWidget(meter_card)

    def _build_intro_page(self) -> QWidget:
        page = QFrame()
        page.setObjectName("Card")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        step1 = QLabel(
            f"<b>Step 1 — Record {TARGET_SNAP_COUNT} Finger Snaps</b><br>"
            "<span style='color:#94A3B8;'>Snap clearly from your normal desk distance, "
            "pausing ~1 second between snaps.</span>"
        )
        step1.setWordWrap(True)

        step2 = QLabel(
            f"<b>Step 2 — Record {int(TARGET_VOICE_DURATION_SEC)} Seconds of Normal Speech</b><br>"
            "<span style='color:#94A3B8;'>Speak naturally (include crisp consonants like "
            "<i>'pop', 'check', 'test', 'Antigravity'</i>) so talking never false-triggers.</span>"
        )
        step2.setWordWrap(True)

        tip_box = QFrame()
        tip_box.setObjectName("InnerCard")
        tip_layout = QVBoxLayout(tip_box)
        tip_layout.setContentsMargins(12, 10, 12, 10)
        tip = QLabel(
            "<span style='color:#FCD34D;'><b>Laptop Mic Tip:</b></span> "
            "Try snapping right now and watch the waveform below. If snaps barely move the bars, "
            "click <b>Windows Mic Settings</b> → select your mic → set <b>Audio enhancements</b> to <b>Off</b>."
        )
        tip.setWordWrap(True)
        tip_layout.addWidget(tip)

        layout.addWidget(step1)
        layout.addWidget(step2)
        layout.addWidget(tip_box)
        layout.addStretch(1)

        btn_row = QHBoxLayout()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.setObjectName("GhostButton")
        cancel_btn.clicked.connect(self.reject)
        start_btn = QPushButton("Start Snap Training →")
        start_btn.setObjectName("PrimaryButton")
        start_btn.clicked.connect(self._enter_snap_phase)
        btn_row.addWidget(cancel_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(start_btn)
        layout.addLayout(btn_row)
        return page

    def _build_snap_page(self) -> QWidget:
        page = QFrame()
        page.setObjectName("Card")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)

        title = QLabel(f"Snap Your Fingers {TARGET_SNAP_COUNT} Times")
        title.setObjectName("SectionTitle")
        desc = QLabel(
            "Snap cleanly at your normal working distance and stay quiet between snaps. "
            "Low-frequency bumps and speech are automatically skipped."
        )
        desc.setWordWrap(True)
        desc.setObjectName("MutedText")

        self._snap_dots = SnapProgressDots(total=TARGET_SNAP_COUNT)

        self._snap_feedback = QLabel("Listening for snap 1 of 8...")
        self._snap_feedback.setObjectName("DetectionPill")
        self._snap_feedback.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._snap_feedback.setWordWrap(True)

        self._snap_hint = QLabel("")
        self._snap_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._snap_hint.setWordWrap(True)
        self._snap_hint.setStyleSheet("color: #FCD34D; font-size: 11.5px;")

        layout.addWidget(title)
        layout.addWidget(desc)
        layout.addSpacing(4)
        layout.addWidget(self._snap_dots)
        layout.addWidget(self._snap_feedback)
        layout.addWidget(self._snap_hint)
        layout.addStretch(1)

        btn_row = QHBoxLayout()
        undo_btn = QPushButton("Undo Last")
        undo_btn.setObjectName("GhostButton")
        undo_btn.clicked.connect(self._undo_snap)
        reset_btn = QPushButton("Restart")
        reset_btn.setObjectName("GhostButton")
        reset_btn.clicked.connect(self._reset_snaps)
        self._to_voice_btn = QPushButton("Next: Voice Training →")
        self._to_voice_btn.setObjectName("PrimaryButton")
        self._to_voice_btn.setEnabled(False)
        self._to_voice_btn.clicked.connect(self._enter_voice_phase)

        btn_row.addWidget(undo_btn)
        btn_row.addWidget(reset_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self._to_voice_btn)
        layout.addLayout(btn_row)
        return page

    def _build_voice_page(self) -> QWidget:
        page = QFrame()
        page.setObjectName("Card")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        title = QLabel(f"Speak Naturally for {int(TARGET_VOICE_DURATION_SEC)} Seconds")
        title.setObjectName("SectionTitle")
        desc = QLabel(
            "Click Start and talk normally (e.g. \"please open Antigravity, check tasks, "
            "test microphone, pop, click, talk normally\") — do NOT snap during this step."
        )
        desc.setWordWrap(True)
        desc.setObjectName("MutedText")

        self._voice_countdown = QLabel(f"{TARGET_VOICE_DURATION_SEC:.1f}s remaining")
        self._voice_countdown.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._voice_countdown.setStyleSheet("font-size: 24px; font-weight: 700; color: #38BDF8;")

        self._voice_progress = QProgressBar()
        self._voice_progress.setRange(0, 100)
        self._voice_progress.setValue(0)

        self._voice_status = QLabel("Ready to record your voice sample.")
        self._voice_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._voice_status.setObjectName("MutedText")

        layout.addWidget(title)
        layout.addWidget(desc)
        layout.addWidget(self._voice_countdown)
        layout.addWidget(self._voice_progress)
        layout.addWidget(self._voice_status)
        layout.addStretch(1)

        btn_row = QHBoxLayout()
        back_btn = QPushButton("← Back")
        back_btn.setObjectName("GhostButton")
        back_btn.clicked.connect(self._enter_snap_phase)
        self._start_voice_btn = QPushButton("Start 15s Recording")
        self._start_voice_btn.setObjectName("PrimaryButton")
        self._start_voice_btn.clicked.connect(self._start_voice_recording)

        btn_row.addWidget(back_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self._start_voice_btn)
        layout.addLayout(btn_row)
        return page

    def _build_summary_page(self) -> QWidget:
        page = QFrame()
        page.setObjectName("Card")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        title = QLabel("Calibration Ready")
        title.setObjectName("SectionTitle")

        self._summary_badge = QLabel("")
        self._summary_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._summary_badge.setWordWrap(True)

        chips_row = QHBoxLayout()
        chips_row.setSpacing(8)
        self._chip_snaps = QLabel("Snaps: 8")
        self._chip_snaps.setObjectName("Chip")
        self._chip_snaps.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._chip_voice = QLabel("Voice Samples: 0")
        self._chip_voice.setObjectName("Chip")
        self._chip_voice.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._chip_thresh = QLabel("Threshold: 0%")
        self._chip_thresh.setObjectName("Chip")
        self._chip_thresh.setAlignment(Qt.AlignmentFlag.AlignCenter)
        chips_row.addWidget(self._chip_snaps, stretch=1)
        chips_row.addWidget(self._chip_voice, stretch=1)
        chips_row.addWidget(self._chip_thresh, stretch=1)

        self._summary_details = QLabel("")
        self._summary_details.setWordWrap(True)
        self._summary_details.setObjectName("MutedText")

        layout.addWidget(title)
        layout.addWidget(self._summary_badge)
        layout.addLayout(chips_row)
        layout.addWidget(self._summary_details)
        layout.addStretch(1)

        btn_row = QHBoxLayout()
        retry_btn = QPushButton("Recalibrate")
        retry_btn.setObjectName("GhostButton")
        retry_btn.clicked.connect(self._restart_all)
        self._save_btn = QPushButton("Save & Activate Profile")
        self._save_btn.setObjectName("AccentButton")
        self._save_btn.clicked.connect(self.accept)
        btn_row.addWidget(retry_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self._save_btn)
        layout.addLayout(btn_row)
        return page

    def _update_stepper(self, active_step: int) -> None:
        for idx, badge in enumerate(self._step_badges):
            if idx < active_step:
                state = "done"
            elif idx == active_step:
                state = "active"
            else:
                state = "pending"
            badge.setProperty("stepState", state)
            badge.style().unpolish(badge)
            badge.style().polish(badge)
            badge.update()

    def showEvent(self, event: object) -> None:
        super().showEvent(event)  # type: ignore[arg-type]
        if not self._preview_started and os.environ.get("QT_QPA_PLATFORM") != "offscreen":
            self._preview_started = True
            if self._ensure_audio_started(silent=True):
                self._mode = "preview"

    # --- Audio lifecycle ---

    def _ensure_audio_started(self, silent: bool = False) -> bool:
        if self._engine is not None and self._engine.is_running:
            return True
        self._engine = AudioStreamEngine(
            sample_rate=self._sample_rate,
            device_index=self._device_index,
            min_peak_threshold=0.006,
            snr_ratio=4.0,
            onset_mode="highpass",
            on_level=self._on_level_thread,
            on_transient=self._on_transient_thread,
            on_raw_chunk=self._on_raw_chunk_thread,
            on_error=self._on_error_thread,
        )
        try:
            actual_sr = self._engine.start()
            self._session.sample_rate = actual_sr
            return True
        except Exception as exc:
            self._engine = None
            if not silent:
                QMessageBox.critical(
                    self,
                    "Microphone Error",
                    f"Could not open microphone for calibration:\n{exc}",
                )
            return False

    def _stop_audio(self) -> None:
        self._mode = "idle"
        if self._engine is not None:
            self._engine.stop()
            self._engine = None
        self._meter.reset()

    def _on_level_thread(self, rms: float, peak: float) -> None:
        self._sig_level.emit(rms, peak)

    def _on_transient_thread(self, candidate: CandidateTransient) -> None:
        if self._mode == "snaps":
            self._sig_transient.emit(candidate)

    def _on_raw_chunk_thread(self, chunk: np.ndarray, sample_rate: int) -> None:
        if self._mode == "voice":
            progress = self._session.append_voice_chunk(chunk, sample_rate)
            self._sig_voice_progress.emit(progress, self._session.voice_elapsed_sec)

    def _on_error_thread(self, message: str) -> None:
        self._sig_error.emit(message)

    # --- UI phase transitions ---

    def _enter_snap_phase(self) -> None:
        if not self._ensure_audio_started():
            return
        self._mode = "snaps"
        self._stack.setCurrentIndex(1)
        self._update_stepper(1)
        self._sync_snap_ui()

    def _undo_snap(self) -> None:
        self._session.undo_last_snap()
        self._mode = "snaps"
        self._sync_snap_ui("Removed last snap — snap again when ready.")

    def _reset_snaps(self) -> None:
        self._session.reset_snaps()
        self._mode = "snaps"
        self._snap_hint.setText("")
        self._sync_snap_ui("Snap count reset — listening for snap 1...")

    def _sync_snap_ui(self, message: str | None = None, accepted: bool = False) -> None:
        self._snap_dots.set_progress(self._session.snaps_collected, self._session.target_snaps)
        self._to_voice_btn.setEnabled(self._session.snaps_complete)
        if message is not None:
            self._snap_feedback.setText(message)
        elif self._session.snaps_complete:
            self._snap_feedback.setText(
                f"All {self._session.target_snaps} snaps captured! Click Next to train your voice."
            )
        else:
            self._snap_feedback.setText(
                f"Listening for snap {self._session.snaps_collected + 1} of {self._session.target_snaps}..."
            )

        self._snap_feedback.setProperty("kind", "snap" if accepted or self._session.snaps_complete else "ignored")
        self._snap_feedback.style().unpolish(self._snap_feedback)
        self._snap_feedback.style().polish(self._snap_feedback)

        if self._session.snaps_collected > 0:
            self._snap_hint.setText("")
        elif self._session.rejected_low_freq_count >= 2:
            self._snap_hint.setText(
                "Tip: Only low frequencies are arriving. Click 'Windows Mic Settings' below "
                "and turn OFF Audio Enhancements / AI Noise Cancellation."
            )

    def _enter_voice_phase(self) -> None:
        self._mode = "preview"
        self._session.reset_voice()
        self._voice_progress.setValue(0)
        self._voice_countdown.setText(f"{TARGET_VOICE_DURATION_SEC:.1f}s remaining")
        self._voice_status.setText("Click Start and talk normally for 15 seconds.")
        self._voice_status.setStyleSheet("color: #94A3B8; font-size: 12px;")
        self._start_voice_btn.setEnabled(True)
        self._stack.setCurrentIndex(2)
        self._update_stepper(2)

    def _start_voice_recording(self) -> None:
        if not self._ensure_audio_started():
            return
        self._session.reset_voice()
        self._start_voice_btn.setEnabled(False)
        self._voice_status.setText("Recording voice... Speak naturally now!")
        self._voice_status.setStyleSheet("color: #38BDF8; font-size: 12px;")
        self._mode = "voice"

    def _finalize_calibration(self) -> None:
        self._stop_audio()
        try:
            profile = self._session.finalize()
        except Exception as exc:
            logger.exception("Calibration training failed: %s", exc)
            QMessageBox.warning(self, "Calibration Failed", str(exc))
            self._enter_voice_phase()
            return

        self.result_profile = profile
        margin = profile.separation_margin
        if margin >= 0.30:
            badge_text = "Excellent Snap vs. Voice Separation"
            badge_style = "background-color: #064E3B; color: #6EE7B7; border: 1px solid #10B981;"
            extra_note = ""
        elif margin >= 0.08:
            badge_text = "Good Snap vs. Voice Separation"
            badge_style = "background-color: #0C4A6E; color: #7DD3FC; border: 1px solid #38BDF8;"
            extra_note = ""
        else:
            badge_text = "Low Separation — Recalibration Recommended"
            badge_style = "background-color: #7F1D1D; color: #FECACA; border: 1px solid #EF4444;"
            extra_note = (
                "<br><br><span style='color:#FCA5A5;'><b>Tip:</b> Verify Windows "
                "<b>Audio enhancements</b> is <b>Off</b> and snap crisply without speaking during Step 1, "
                "then click <b>Recalibrate</b>.</span>"
            )

        self._summary_badge.setText(badge_text)
        self._summary_badge.setStyleSheet(
            f"font-size: 14px; font-weight: 700; padding: 10px; border-radius: 10px; {badge_style}"
        )

        self._chip_snaps.setText(f"{profile.snap_count} Snaps")
        self._chip_voice.setText(f"{profile.voice_sample_count} Voice Samples")
        self._chip_thresh.setText(f"Threshold {profile.decision_threshold * 100:.0f}%")

        self._summary_details.setText(
            f"<b>Lowest snap score:</b> {profile.snap_score_min * 100:.1f}%  ·  "
            f"<b>Highest voice score:</b> {profile.voice_score_max * 100:.1f}%<br>"
            f"<b>Separation margin:</b> {profile.separation_margin * 100:+.1f}%  ·  "
            f"<b>Min snap HF peak:</b> {profile.min_snap_hf_peak:.4f}"
            f"{extra_note}"
        )
        self._stack.setCurrentIndex(3)
        self._update_stepper(3)

    def _restart_all(self) -> None:
        self.result_profile = None
        self._session.reset_snaps()
        self._session.reset_voice()
        self._snap_hint.setText("")
        self._enter_snap_phase()

    # --- Slots on GUI thread ---

    def _on_level_ui(self, rms: float, peak: float) -> None:
        self._meter.set_level(rms, peak)
        if self._mode == "voice":
            if rms >= 0.008 or peak >= 0.025:
                self._voice_status.setText("Hearing your voice clearly! Keep speaking naturally...")
                self._voice_status.setStyleSheet("color: #6EE7B7; font-size: 12px;")
            elif rms >= 0.002:
                self._voice_status.setText("Recording room & soft voice...")
                self._voice_status.setStyleSheet("color: #94A3B8; font-size: 12px;")

    def _on_transient_ui(self, candidate: object) -> None:
        if self._mode != "snaps" or not isinstance(candidate, CandidateTransient):
            return
        feedback = self._session.record_snap_candidate(candidate)
        if feedback.accepted:
            self._meter.flash_snap()
        self._sync_snap_ui(feedback.message, accepted=feedback.accepted)
        if self._session.snaps_complete:
            self._mode = "preview"

    def _on_voice_progress_ui(self, progress: float, elapsed: float) -> None:
        if self._mode != "voice":
            return
        pct = int(round(progress * 100))
        remaining = max(0.0, self._session.target_voice_sec - elapsed)
        self._voice_progress.setValue(pct)
        self._voice_countdown.setText(f"{remaining:.1f}s remaining")
        if self._session.voice_complete:
            self._mode = "idle"
            self._voice_status.setText("Training personalized snap vs. voice model...")
            self._finalize_calibration()

    def _on_audio_error_ui(self, message: str) -> None:
        self._stop_audio()
        QMessageBox.warning(self, "Audio Input Error", message)

    def accept(self) -> None:
        self._stop_audio()
        super().accept()

    def closeEvent(self, event: object) -> None:
        self._stop_audio()
        super().closeEvent(event)  # type: ignore[arg-type]

    def reject(self) -> None:
        self._stop_audio()
        super().reject()
