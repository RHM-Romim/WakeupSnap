"""Typed domain models for WakeupSnap."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

import numpy as np


class TriggerMode(str, Enum):
    """How many snaps are required to launch the configured application."""

    SINGLE = "single"
    DOUBLE = "double"


CALIBRATION_SCHEMA_VERSION = 2

# Scale-invariant acoustic shape features used by the snap-vs-voice classifier.
# Deliberately excludes raw peak_amplitude / rms_total so loud speech cannot
# overpower acoustic shape and trick the model into treating loud voice as a snap.
CLASSIFIER_FEATURE_NAMES: tuple[str, ...] = (
    "crest_factor",
    "hf_crest_factor",
    "attack_time_ms",
    "decay_ratio_40ms",
    "decay_ratio_90ms",
    "energy_concentration",
    "pre_silence_ratio",
    "low_band_ratio",
    "mid_band_ratio",
    "snap_band_ratio",
    "high_band_ratio",
    "hf_to_lf_log_ratio",
    "spectral_centroid_khz",
    "spectral_flatness",
    "zero_crossing_rate",
)

# Backwards-compatible alias
FEATURE_NAMES: tuple[str, ...] = CLASSIFIER_FEATURE_NAMES


@dataclass(frozen=True)
class FeatureVector:
    """Acoustic features extracted from a candidate transient window.

    Separates short, broadband, high-frequency finger-snap impulses from human
    speech (including plosives such as 'p', 't', 'k', 'ch') and desk/room noise.
    """

    peak_amplitude: float
    hf_peak_amplitude: float
    rms_total: float
    crest_factor: float
    hf_crest_factor: float
    attack_time_ms: float
    decay_ratio_40ms: float
    decay_ratio_90ms: float
    energy_concentration: float
    pre_silence_ratio: float
    low_band_ratio: float
    mid_band_ratio: float
    snap_band_ratio: float
    high_band_ratio: float
    hf_to_lf_log_ratio: float
    spectral_centroid_khz: float
    spectral_flatness: float
    zero_crossing_rate: float

    @classmethod
    def feature_names(cls) -> tuple[str, ...]:
        return CLASSIFIER_FEATURE_NAMES

    def to_array(self) -> np.ndarray:
        """Return scale-invariant classifier features in canonical order."""
        return np.array(
            [
                self.crest_factor,
                self.hf_crest_factor,
                self.attack_time_ms,
                self.decay_ratio_40ms,
                self.decay_ratio_90ms,
                self.energy_concentration,
                self.pre_silence_ratio,
                self.low_band_ratio,
                self.mid_band_ratio,
                self.snap_band_ratio,
                self.high_band_ratio,
                self.hf_to_lf_log_ratio,
                self.spectral_centroid_khz,
                self.spectral_flatness,
                self.zero_crossing_rate,
            ],
            dtype=np.float64,
        )

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass
class CalibrationProfile:
    """Personalized snap-vs-voice acoustic model learned during calibration."""

    sample_rate: int
    feature_names: list[str]
    scaler_mean: list[float]
    scaler_std: list[float]
    weights: list[float]
    bias: float
    snap_centroid: list[float]
    snap_spread: list[float]
    max_snap_distance: float
    decision_threshold: float
    noise_floor_rms: float
    min_snap_peak: float
    min_snap_hf_peak: float
    snap_count: int
    voice_sample_count: int
    voice_duration_sec: float
    snap_score_min: float
    voice_score_max: float
    separation_margin: float
    version: int = CALIBRATION_SCHEMA_VERSION
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalibrationProfile:
        version = int(data.get("version", 1))
        if version != CALIBRATION_SCHEMA_VERSION:
            raise ValueError(
                f"Incompatible calibration profile schema v{version} (expected v{CALIBRATION_SCHEMA_VERSION})"
            )
        feature_names = list(data["feature_names"])
        if feature_names != list(CLASSIFIER_FEATURE_NAMES):
            raise ValueError("Calibration profile feature list does not match current model")

        return cls(
            version=version,
            created_at=str(data.get("created_at", "")),
            sample_rate=int(data["sample_rate"]),
            feature_names=feature_names,
            scaler_mean=[float(x) for x in data["scaler_mean"]],
            scaler_std=[float(x) for x in data["scaler_std"]],
            weights=[float(x) for x in data["weights"]],
            bias=float(data["bias"]),
            snap_centroid=[float(x) for x in data["snap_centroid"]],
            snap_spread=[float(x) for x in data["snap_spread"]],
            max_snap_distance=float(data["max_snap_distance"]),
            decision_threshold=float(data["decision_threshold"]),
            noise_floor_rms=float(data["noise_floor_rms"]),
            min_snap_peak=float(data["min_snap_peak"]),
            min_snap_hf_peak=float(data.get("min_snap_hf_peak", 0.005)),
            snap_count=int(data["snap_count"]),
            voice_sample_count=int(data["voice_sample_count"]),
            voice_duration_sec=float(data["voice_duration_sec"]),
            snap_score_min=float(data["snap_score_min"]),
            voice_score_max=float(data["voice_score_max"]),
            separation_margin=float(data["separation_margin"]),
        )


@dataclass
class DetectionResult:
    """Classification result for a single candidate transient event."""

    timestamp: float
    is_snap: bool
    confidence: float
    raw_score: float
    distance: float
    peak_amplitude: float
    reason: str
    calibrated: bool
    features: FeatureVector | None = None


@dataclass
class TriggerEvent:
    """Emitted when the trigger state machine fires an application launch."""

    timestamp: float
    mode: TriggerMode
    snap_count: int
    confidence: float


@dataclass
class AppTarget:
    """Configured Windows application to launch or focus on snap trigger."""

    name: str = "Antigravity"
    executable: str = ""
    arguments: str = ""
    working_dir: str = ""
    focus_existing: bool = True
    window_title_hint: str = "Antigravity"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppTarget:
        return cls(
            name=str(data.get("name", "Custom App")),
            executable=str(data.get("executable", "")),
            arguments=str(data.get("arguments", "")),
            working_dir=str(data.get("working_dir", "")),
            focus_existing=bool(data.get("focus_existing", True)),
            window_title_hint=str(data.get("window_title_hint", "")),
        )


@dataclass
class AppConfig:
    """Persistent application configuration."""

    target: AppTarget = field(default_factory=AppTarget)
    trigger_mode: TriggerMode = TriggerMode.SINGLE
    sensitivity: float = 0.5
    cooldown_sec: float = 3.0
    double_snap_min_sec: float = 0.12
    double_snap_max_sec: float = 0.65
    input_device_index: int | None = None
    input_device_name: str = ""
    minimize_to_tray: bool = True
    auto_listen_on_start: bool = False
    sample_rate: int = 44100

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target.to_dict(),
            "trigger_mode": self.trigger_mode.value,
            "sensitivity": float(self.sensitivity),
            "cooldown_sec": float(self.cooldown_sec),
            "double_snap_min_sec": float(self.double_snap_min_sec),
            "double_snap_max_sec": float(self.double_snap_max_sec),
            "input_device_index": self.input_device_index,
            "input_device_name": self.input_device_name,
            "minimize_to_tray": bool(self.minimize_to_tray),
            "auto_listen_on_start": bool(self.auto_listen_on_start),
            "sample_rate": int(self.sample_rate),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppConfig:
        raw_mode = str(data.get("trigger_mode", TriggerMode.SINGLE.value))
        try:
            mode = TriggerMode(raw_mode)
        except ValueError:
            mode = TriggerMode.SINGLE

        target_data = data.get("target")
        target = AppTarget.from_dict(target_data) if isinstance(target_data, dict) else AppTarget()

        dev_idx = data.get("input_device_index")
        if dev_idx is not None:
            try:
                dev_idx = int(dev_idx)
            except (TypeError, ValueError):
                dev_idx = None

        return cls(
            target=target,
            trigger_mode=mode,
            sensitivity=float(min(1.0, max(0.0, data.get("sensitivity", 0.5)))),
            cooldown_sec=float(max(0.5, data.get("cooldown_sec", 3.0))),
            double_snap_min_sec=float(max(0.05, data.get("double_snap_min_sec", 0.12))),
            double_snap_max_sec=float(max(0.25, data.get("double_snap_max_sec", 0.65))),
            input_device_index=dev_idx,
            input_device_name=str(data.get("input_device_name", "")),
            minimize_to_tray=bool(data.get("minimize_to_tray", True)),
            auto_listen_on_start=bool(data.get("auto_listen_on_start", False)),
            sample_rate=int(data.get("sample_rate", 44100)),
        )
