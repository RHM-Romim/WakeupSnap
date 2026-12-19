"""Personalized snap-vs-voice classifier with uncalibrated acoustic fallback."""

from __future__ import annotations

import math
import time

import numpy as np

from wakeupsnap.core.models import CalibrationProfile, DetectionResult, FeatureVector


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class SnapClassifier:
    """Classifies candidate transient feature vectors as finger snap vs. non-snap.

    Uses strictly scale-invariant acoustic shape features (so loud speech cannot
    masquerade as a snap), combined with a gentle high-frequency peak floor gate
    and a diagonal Mahalanobis in-distribution guard around the user's learned
    snap cluster.
    """

    def __init__(
        self,
        profile: CalibrationProfile | None = None,
        sensitivity: float = 0.5,
    ) -> None:
        self.profile = profile
        self.sensitivity = float(min(1.0, max(0.0, sensitivity)))

    @property
    def is_calibrated(self) -> bool:
        return self.profile is not None

    def set_profile(self, profile: CalibrationProfile | None) -> None:
        self.profile = profile

    def set_sensitivity(self, sensitivity: float) -> None:
        self.sensitivity = float(min(1.0, max(0.0, sensitivity)))

    def classify(
        self,
        features: FeatureVector,
        timestamp: float | None = None,
    ) -> DetectionResult:
        """Classify a single extracted ``FeatureVector``."""
        ts = time.monotonic() if timestamp is None else float(timestamp)
        if self.profile is not None:
            return self._classify_calibrated(features, ts, self.profile)
        return self._classify_heuristic(features, ts)

    def _classify_calibrated(
        self,
        features: FeatureVector,
        timestamp: float,
        profile: CalibrationProfile,
    ) -> DetectionResult:
        x = features.to_array()
        mean = np.asarray(profile.scaler_mean, dtype=np.float64)
        std = np.maximum(np.asarray(profile.scaler_std, dtype=np.float64), 1e-6)
        weights = np.asarray(profile.weights, dtype=np.float64)
        centroid = np.asarray(profile.snap_centroid, dtype=np.float64)
        spread = np.maximum(np.asarray(profile.snap_spread, dtype=np.float64), 0.5)

        z = (x - mean) / std
        logit = float(np.dot(weights, z) + profile.bias)
        prob = _sigmoid(logit)

        diff = (z - centroid) / spread
        distance = float(np.sqrt(np.mean(diff * diff)))

        # Sensitivity: 0.0 (strict) .. 0.5 (balanced) .. 1.0 (sensitive)
        # Keep the loudness gate gentle so snapping from further back in your chair still works.
        peak_factor = 0.25 - 0.18 * self.sensitivity  # 0.25 .. 0.16 .. 0.07
        min_hf_peak = max(min(profile.min_snap_hf_peak * peak_factor, 0.06), 0.004)

        eff_threshold = min(
            0.96,
            max(0.25, profile.decision_threshold + (0.5 - self.sensitivity) * 0.30),
        )
        dist_mult = 0.85 + 0.65 * self.sensitivity
        max_dist = profile.max_snap_distance * dist_mult

        if features.hf_peak_amplitude < min_hf_peak:
            return DetectionResult(
                timestamp=timestamp,
                is_snap=False,
                confidence=prob * 0.4,
                raw_score=logit,
                distance=distance,
                peak_amplitude=features.peak_amplitude,
                reason="Rejected: snap high-frequency impulse too quiet",
                calibrated=True,
                features=features,
            )

        if prob < eff_threshold:
            return DetectionResult(
                timestamp=timestamp,
                is_snap=False,
                confidence=prob,
                raw_score=logit,
                distance=distance,
                peak_amplitude=features.peak_amplitude,
                reason="Rejected: acoustic signature resembles voice/noise",
                calibrated=True,
                features=features,
            )

        if distance > max_dist:
            return DetectionResult(
                timestamp=timestamp,
                is_snap=False,
                confidence=prob * 0.7,
                raw_score=logit,
                distance=distance,
                peak_amplitude=features.peak_amplitude,
                reason="Rejected: outside calibrated snap profile",
                calibrated=True,
                features=features,
            )

        return DetectionResult(
            timestamp=timestamp,
            is_snap=True,
            confidence=prob,
            raw_score=logit,
            distance=distance,
            peak_amplitude=features.peak_amplitude,
            reason="Matched calibrated finger snap",
            calibrated=True,
            features=features,
        )

    def _classify_heuristic(
        self,
        features: FeatureVector,
        timestamp: float,
    ) -> DetectionResult:
        """Uncalibrated fallback scoring based on general snap vs. speech acoustics."""
        min_hf_peak = 0.014 - 0.009 * self.sensitivity  # 0.014 .. 0.0095 .. 0.005
        if features.hf_peak_amplitude < min_hf_peak:
            return DetectionResult(
                timestamp=timestamp,
                is_snap=False,
                confidence=0.05,
                raw_score=-3.0,
                distance=0.0,
                peak_amplitude=features.peak_amplitude,
                reason="Rejected: too quiet in snap band (default profile)",
                calibrated=False,
                features=features,
            )

        score = 0.0
        # High-frequency snap band vs. vocal low band
        score += 3.4 * (features.snap_band_ratio - 0.30)
        score += 1.2 * (features.high_band_ratio - 0.04)
        score += 0.9 * (features.hf_to_lf_log_ratio - 0.20)
        score -= 4.2 * max(0.0, features.low_band_ratio - 0.18)
        score -= 1.6 * max(0.0, features.mid_band_ratio - 0.38)

        # Spectral centroid (snaps typically 1.6..5.5 kHz, voice 0.35..1.3 kHz)
        score += 1.0 * (features.spectral_centroid_khz - 1.5)

        # Impulsive envelope: high crest, sharp attack, fast decay, tight energy
        score += 0.30 * (features.crest_factor - 4.2)
        score += 0.25 * (features.hf_crest_factor - 4.2)
        score += 2.8 * (features.energy_concentration - 0.48)
        score -= 0.22 * max(0.0, features.attack_time_ms - 6.0)
        score -= 3.0 * max(0.0, features.decay_ratio_40ms - 0.38)
        score -= 3.8 * max(0.0, features.decay_ratio_90ms - 0.24)
        score -= 2.0 * max(0.0, features.pre_silence_ratio - 0.35)

        prob = _sigmoid(score)
        threshold = 0.72 - 0.30 * self.sensitivity  # 0.72 .. 0.57 .. 0.42
        is_snap = prob >= threshold
        reason = (
            "Matched finger snap (default profile)"
            if is_snap
            else "Rejected: does not match snap acoustics (default profile)"
        )
        return DetectionResult(
            timestamp=timestamp,
            is_snap=is_snap,
            confidence=prob,
            raw_score=score,
            distance=0.0,
            peak_amplitude=features.peak_amplitude,
            reason=reason,
            calibrated=False,
            features=features,
        )
