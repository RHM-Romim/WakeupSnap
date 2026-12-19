"""8-snap + 15-second voice calibration session and regularized model training."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from wakeupsnap.audio.capture import CandidateTransient, TransientSegmenter
from wakeupsnap.audio.features import WINDOW_MS, extract_features
from wakeupsnap.core.models import (
    CLASSIFIER_FEATURE_NAMES,
    CalibrationProfile,
    FeatureVector,
)

TARGET_SNAP_COUNT = 8
TARGET_VOICE_DURATION_SEC = 15.0


@dataclass(frozen=True)
class SnapSampleFeedback:
    """Result of evaluating a single snap recorded during Phase 1 calibration."""

    accepted: bool
    count: int
    target_count: int
    message: str
    features: FeatureVector | None = None
    low_freq_rejected: bool = False


def harvest_voice_features(
    voice_audio: np.ndarray,
    sample_rate: int,
    max_sliding_windows: int = 40,
) -> tuple[list[FeatureVector], float]:
    """Extract negative (voice + ambient) feature vectors and noise floor from a clip.

    Combines:
    1. High-pass (>1200 Hz) transient segmentation to capture sharp consonants
       and sibilants ('t', 'k', 'p', 's', 'ch') that could trigger the live
       high-pass onset detector.
    2. Broadband transient segmentation to capture normal vocal syllable bursts.
    3. Evenly-spaced active speech windows covering sustained vowels.
    """
    signal = np.asarray(voice_audio, dtype=np.float64).reshape(-1)
    if signal.size == 0:
        return [], 0.004

    frame_len = max(1, int(round(0.025 * sample_rate)))
    n_frames = signal.size // frame_len
    if n_frames >= 4:
        frames = signal[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
        noise_floor_rms = float(max(0.0005, np.percentile(frame_rms, 20)))
    else:
        noise_floor_rms = float(max(0.0005, np.sqrt(np.mean(signal * signal))))

    features: list[FeatureVector] = []
    block_size = 512

    # 1. Harvest high-frequency speech bursts (plosives, sibilants, clicks)
    hf_seg = TransientSegmenter(
        sample_rate=sample_rate,
        min_peak_threshold=0.004,
        snr_ratio=2.6,
        onset_mode="highpass",
        refractory_ms=65.0,
    )
    for offset in range(0, signal.size, block_size):
        chunk = signal[offset : offset + block_size]
        for cand in hf_seg.process_chunk(chunk, timestamp=offset / sample_rate):
            features.append(
                extract_features(cand.window, sample_rate=sample_rate, peak_index=cand.peak_index)
            )

    # 2. Harvest broadband speech onsets
    bb_seg = TransientSegmenter(
        sample_rate=sample_rate,
        min_peak_threshold=max(0.012, noise_floor_rms * 2.2),
        snr_ratio=2.2,
        onset_mode="broadband",
        refractory_ms=80.0,
    )
    for offset in range(0, signal.size, block_size):
        chunk = signal[offset : offset + block_size]
        for cand in bb_seg.process_chunk(chunk, timestamp=offset / sample_rate):
            features.append(
                extract_features(cand.window, sample_rate=sample_rate, peak_index=cand.peak_index)
            )

    # 3. Harvest evenly spaced active-speech windows across the clip
    win_samples = max(64, int(round((WINDOW_MS / 1000.0) * sample_rate)))
    hop_samples = max(win_samples // 2, int(round(0.25 * sample_rate)))
    active_starts: list[tuple[float, int]] = []
    for start in range(0, max(1, signal.size - win_samples), hop_samples):
        seg = signal[start : start + win_samples]
        seg_rms = float(np.sqrt(np.mean(seg * seg)))
        if seg_rms >= noise_floor_rms * 1.4:
            active_starts.append((seg_rms, start))

    if active_starts:
        step = max(1, len(active_starts) // max_sliding_windows)
        chosen = [s for _, s in active_starts[::step][:max_sliding_windows]]
        for start in chosen:
            seg = signal[start : start + win_samples]
            features.append(extract_features(seg, sample_rate=sample_rate))

    if len(features) < 8 and signal.size >= win_samples:
        indices = np.linspace(0, signal.size - win_samples, num=8, dtype=int)
        for start in indices:
            seg = signal[int(start) : int(start) + win_samples]
            features.append(extract_features(seg, sample_rate=sample_rate))

    return features, noise_floor_rms


def _sigmoid_vec(z: np.ndarray) -> np.ndarray:
    z_clipped = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def train_calibration_profile(
    snap_features: list[FeatureVector],
    voice_features: list[FeatureVector],
    noise_floor_rms: float,
    sample_rate: int,
    voice_duration_sec: float = TARGET_VOICE_DURATION_SEC,
    l2_reg: float = 0.005,
) -> CalibrationProfile:
    """Fit a personalized snap-vs-voice classifier from recorded calibration samples."""
    if len(snap_features) < 4:
        raise ValueError(
            f"At least 4 snap samples are required for calibration (got {len(snap_features)})"
        )
    if len(voice_features) < 4:
        raise ValueError(
            f"At least 4 voice/ambient samples are required (got {len(voice_features)})"
        )

    x_snap = np.vstack([f.to_array() for f in snap_features])
    x_voice = np.vstack([f.to_array() for f in voice_features])
    x_all = np.vstack([x_snap, x_voice])

    n_snap = x_snap.shape[0]
    n_voice = x_voice.shape[0]
    n_features = x_all.shape[1]

    scaler_mean = np.mean(x_all, axis=0)
    scaler_std = np.maximum(np.std(x_all, axis=0), 1e-4)

    z_snap = (x_snap - scaler_mean) / scaler_std
    z_voice = (x_voice - scaler_mean) / scaler_std
    z_all = np.vstack([z_snap, z_voice])

    y_all = np.concatenate(
        [np.ones(n_snap, dtype=np.float64), np.zeros(n_voice, dtype=np.float64)]
    )

    sample_weights = np.concatenate(
        [
            np.full(n_snap, 0.5 / n_snap, dtype=np.float64),
            np.full(n_voice, 0.5 / n_voice, dtype=np.float64),
        ]
    )

    def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:-1]
        b = params[-1]
        logits = z_all @ w + b
        probs = _sigmoid_vec(logits)
        log_loss = np.logaddexp(0.0, logits) - y_all * logits
        loss = float(np.sum(sample_weights * log_loss) + 0.5 * l2_reg * np.dot(w, w))
        diff = sample_weights * (probs - y_all)
        grad_w = (z_all.T @ diff) + l2_reg * w
        grad_b = float(np.sum(diff))
        grad = np.empty_like(params)
        grad[:-1] = grad_w
        grad[-1] = grad_b
        return loss, grad

    init_params = np.zeros(n_features + 1, dtype=np.float64)
    result = minimize(
        _loss_and_grad,
        init_params,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 400, "ftol": 1e-10},
    )
    weights = result.x[:-1]
    bias = float(result.x[-1])

    snap_probs = _sigmoid_vec(z_snap @ weights + bias)
    voice_probs = _sigmoid_vec(z_voice @ weights + bias)

    snap_score_min = float(np.min(snap_probs))
    voice_score_max = float(np.max(voice_probs))
    separation_margin = snap_score_min - voice_score_max

    if separation_margin > 0.02:
        decision_threshold = voice_score_max + 0.56 * separation_margin
        decision_threshold = float(min(0.92, max(0.50, decision_threshold)))
    else:
        voice_p98 = float(np.percentile(voice_probs, 98))
        decision_threshold = float(min(0.92, max(0.55, voice_p98 + 0.04)))

    snap_centroid = np.mean(z_snap, axis=0)
    snap_spread = np.maximum(np.std(z_snap, axis=0), 0.75)
    snap_dists = np.sqrt(np.mean(((z_snap - snap_centroid) / snap_spread) ** 2, axis=1))
    max_snap_distance = float(max(2.2, float(np.max(snap_dists)) * 1.45))

    min_snap_peak = float(min(f.peak_amplitude for f in snap_features))
    min_snap_hf_peak = float(min(f.hf_peak_amplitude for f in snap_features))

    return CalibrationProfile(
        sample_rate=int(sample_rate),
        feature_names=list(CLASSIFIER_FEATURE_NAMES),
        scaler_mean=[float(v) for v in scaler_mean],
        scaler_std=[float(v) for v in scaler_std],
        weights=[float(v) for v in weights],
        bias=bias,
        snap_centroid=[float(v) for v in snap_centroid],
        snap_spread=[float(v) for v in snap_spread],
        max_snap_distance=max_snap_distance,
        decision_threshold=decision_threshold,
        noise_floor_rms=float(noise_floor_rms),
        min_snap_peak=min_snap_peak,
        min_snap_hf_peak=min_snap_hf_peak,
        snap_count=n_snap,
        voice_sample_count=n_voice,
        voice_duration_sec=float(voice_duration_sec),
        snap_score_min=snap_score_min,
        voice_score_max=voice_score_max,
        separation_margin=separation_margin,
    )


class CalibrationSession:
    """Orchestrates the 2-phase interactive calibration (8 snaps + 15s voice)."""

    def __init__(
        self,
        target_snaps: int = TARGET_SNAP_COUNT,
        target_voice_sec: float = TARGET_VOICE_DURATION_SEC,
        sample_rate: int = 44100,
    ) -> None:
        self.target_snaps = int(target_snaps)
        self.target_voice_sec = float(target_voice_sec)
        self.sample_rate = int(sample_rate)

        self.snap_features: list[FeatureVector] = []
        self._voice_chunks: list[np.ndarray] = []
        self._voice_samples_collected: int = 0
        self.rejected_low_freq_count: int = 0

    @property
    def snaps_collected(self) -> int:
        return len(self.snap_features)

    @property
    def snaps_complete(self) -> bool:
        return len(self.snap_features) >= self.target_snaps

    @property
    def voice_elapsed_sec(self) -> float:
        if self.sample_rate <= 0:
            return 0.0
        return self._voice_samples_collected / self.sample_rate

    @property
    def voice_progress(self) -> float:
        if self.target_voice_sec <= 0:
            return 1.0
        return min(1.0, self.voice_elapsed_sec / self.target_voice_sec)

    @property
    def voice_complete(self) -> bool:
        return self.voice_elapsed_sec >= self.target_voice_sec

    def reset_snaps(self) -> None:
        self.snap_features.clear()
        self.rejected_low_freq_count = 0

    def undo_last_snap(self) -> None:
        if self.snap_features:
            self.snap_features.pop()

    def reset_voice(self) -> None:
        self._voice_chunks.clear()
        self._voice_samples_collected = 0

    def record_snap_candidate(self, candidate: CandidateTransient) -> SnapSampleFeedback:
        """Validate and store a candidate snap during Phase 1."""
        if self.snaps_complete:
            return SnapSampleFeedback(
                accepted=False,
                count=self.snaps_collected,
                target_count=self.target_snaps,
                message="All snaps already recorded.",
            )

        self.sample_rate = candidate.sample_rate
        feat = extract_features(
            candidate.window,
            sample_rate=candidate.sample_rate,
            peak_index=candidate.peak_index,
        )
        centroid_hz = int(round(feat.spectral_centroid_khz * 1000.0))
        snap_pct = int(round(feat.snap_band_ratio * 100.0))

        # Gate 1: Must have detectable high-frequency impulse energy
        if feat.hf_peak_amplitude < 0.005:
            return SnapSampleFeedback(
                accepted=False,
                count=self.snaps_collected,
                target_count=self.target_snaps,
                message=f"Too quiet in snap band ({centroid_hz} Hz) — snap crisper or closer to mic.",
                features=feat,
            )

        # Gate 2: Reject obvious low-frequency rumble/voice so it never poisons snap training
        if feat.low_band_ratio > 0.65 and feat.snap_band_ratio < 0.10:
            self.rejected_low_freq_count += 1
            return SnapSampleFeedback(
                accepted=False,
                count=self.snaps_collected,
                target_count=self.target_snaps,
                message=(
                    f"Ignored low-frequency sound ({centroid_hz} Hz, {snap_pct}% snap band) — "
                    "looks like voice/rumble, not a finger snap."
                ),
                features=feat,
                low_freq_rejected=True,
            )

        # Gate 3: Must be impulsive rather than sustained humming/speech
        if feat.crest_factor < 2.4 and feat.hf_crest_factor < 2.8:
            return SnapSampleFeedback(
                accepted=False,
                count=self.snaps_collected,
                target_count=self.target_snaps,
                message="Sound was too sustained — make a short, crisp finger snap.",
                features=feat,
            )

        self.snap_features.append(feat)
        count = self.snaps_collected
        remaining = self.target_snaps - count
        msg = (
            f"Snap {count}/{self.target_snaps} captured! ({centroid_hz} Hz, {snap_pct}% snap band)"
            if remaining > 0
            else f"All {self.target_snaps} snaps captured! ({centroid_hz} Hz, {snap_pct}% snap band)"
        )
        return SnapSampleFeedback(
            accepted=True,
            count=count,
            target_count=self.target_snaps,
            message=msg,
            features=feat,
        )

    def append_voice_chunk(self, chunk: np.ndarray, sample_rate: int) -> float:
        """Append audio during Phase 2 (15s voice & background recording)."""
        if self.voice_complete:
            return 1.0
        self.sample_rate = int(sample_rate)
        arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return self.voice_progress

        target_samples = int(round(self.target_voice_sec * self.sample_rate))
        remaining = max(0, target_samples - self._voice_samples_collected)
        if remaining > 0:
            trimmed = arr[:remaining].copy()
            self._voice_chunks.append(trimmed)
            self._voice_samples_collected += trimmed.size
        return self.voice_progress

    def finalize(self) -> CalibrationProfile:
        """Train and return the personalized ``CalibrationProfile``."""
        if not self.snaps_complete:
            raise RuntimeError(
                f"Need {self.target_snaps} snaps before finalizing (have {self.snaps_collected})"
            )
        if not self._voice_chunks:
            raise RuntimeError("No voice/background audio recorded before finalizing")

        voice_audio = np.concatenate(self._voice_chunks).astype(np.float64)
        voice_features, noise_floor_rms = harvest_voice_features(
            voice_audio, sample_rate=self.sample_rate
        )
        return train_calibration_profile(
            snap_features=self.snap_features,
            voice_features=voice_features,
            noise_floor_rms=noise_floor_rms,
            sample_rate=self.sample_rate,
            voice_duration_sec=self.voice_elapsed_sec,
        )
