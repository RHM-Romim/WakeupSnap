"""Shared synthetic acoustic signal generators for deterministic WakeupSnap tests."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import butter, filtfilt


def make_finger_snap_window(
    sample_rate: int = 44100,
    peak: float = 0.45,
    center_freq: float = 2900.0,
    decay_ms: float = 7.5,
    noise_floor: float = 0.003,
    seed: int = 42,
) -> np.ndarray:
    """Synthesize a realistic 160 ms finger-snap impulse peaked at 30 ms."""
    rng = np.random.default_rng(seed)
    n = int(round(0.160 * sample_rate))
    peak_idx = int(round(0.030 * sample_rate))
    t = (np.arange(n) - peak_idx) / sample_rate

    sig = rng.normal(0.0, noise_floor, size=n)

    # Ultra-fast attack (~1.2 ms) + fast exponential decay (~6-10 ms)
    env = np.zeros(n, dtype=np.float64)
    pre_mask = (t >= -0.002) & (t < 0.0)
    env[pre_mask] = np.exp(t[pre_mask] / 0.0006)
    post_mask = t >= 0.0
    env[post_mask] = np.exp(-t[post_mask] / (decay_ms / 1000.0))

    # Palm-cavity resonance (2.0..4.5 kHz) + crisp high-frequency skin click
    carrier = (
        0.65 * np.sin(2.0 * np.pi * center_freq * t)
        + 0.35 * np.sin(2.0 * np.pi * (center_freq * 1.42) * t + 0.7)
        + 0.45 * rng.normal(0.0, 1.0, size=n)
    )
    b, a = butter(3, [1500.0 / (0.5 * sample_rate), 6500.0 / (0.5 * sample_rate)], btype="bandpass")
    band_carrier = filtfilt(b, a, carrier)
    impulse = band_carrier * env
    max_abs = float(np.max(np.abs(impulse))) or 1.0
    sig += (impulse / max_abs) * peak
    return sig


def make_speech_plosive_window(
    sample_rate: int = 44100,
    peak: float = 0.35,
    f0: float = 155.0,
    noise_floor: float = 0.004,
    seed: int = 101,
) -> np.ndarray:
    """Synthesize a tricky 160 ms speech plosive ('pa'/'ta'/'ka') followed by vowel."""
    rng = np.random.default_rng(seed)
    n = int(round(0.160 * sample_rate))
    peak_idx = int(round(0.030 * sample_rate))
    t = (np.arange(n) - peak_idx) / sample_rate

    sig = rng.normal(0.0, noise_floor, size=n)

    # Brief plosive burst at t=0 followed immediately by sustained harmonic vowel (0..120 ms)
    plosive_env = np.where((t >= -0.003) & (t <= 0.015), np.exp(-np.abs(t) / 0.006), 0.0)
    vowel_env = np.where(t >= 0.005, np.minimum(1.0, (t - 0.005) / 0.015) * np.exp(-t / 0.14), 0.0)

    # Voiced harmonic vowel dominated by F0 (155 Hz) + F1 (450 Hz) + F2 (1100 Hz)
    vowel = (
        0.55 * np.sin(2.0 * np.pi * f0 * t)
        + 0.45 * np.sin(2.0 * np.pi * (2.0 * f0) * t + 0.3)
        + 0.35 * np.sin(2.0 * np.pi * (3.0 * f0) * t + 0.8)
        + 0.25 * np.sin(2.0 * np.pi * 1050.0 * t + 1.1)
    )
    burst = rng.normal(0.0, 0.5, size=n)
    raw = 0.35 * burst * plosive_env + 0.85 * vowel * vowel_env
    max_abs = float(np.max(np.abs(raw))) or 1.0
    sig += (raw / max_abs) * peak
    return sig


def make_desk_thump_window(
    sample_rate: int = 44100,
    peak: float = 0.55,
    seed: int = 202,
) -> np.ndarray:
    """Synthesize a loud low-frequency desk bump / thump (~140 Hz)."""
    rng = np.random.default_rng(seed)
    n = int(round(0.160 * sample_rate))
    peak_idx = int(round(0.030 * sample_rate))
    t = (np.arange(n) - peak_idx) / sample_rate

    sig = rng.normal(0.0, 0.003, size=n)
    env = np.where(t >= 0.0, np.exp(-t / 0.032), np.exp(t / 0.004))
    thump = (
        0.8 * np.sin(2.0 * np.pi * 140.0 * t)
        + 0.35 * np.sin(2.0 * np.pi * 260.0 * t)
    ) * env
    max_abs = float(np.max(np.abs(thump))) or 1.0
    sig += (thump / max_abs) * peak
    return sig


def make_voiced_speech_clip(
    duration_sec: float = 15.0,
    sample_rate: int = 44100,
    seed: int = 7,
) -> np.ndarray:
    """Synthesize a 15-second conversational speech + pause + plosive audio clip."""
    rng = np.random.default_rng(seed)
    n = int(round(duration_sec * sample_rate))
    clip = rng.normal(0.0, 0.0035, size=n)

    cursor = int(0.25 * sample_rate)
    idx = 0
    while cursor < n - int(0.25 * sample_rate):
        f0 = float(rng.uniform(115.0, 230.0))
        amp = float(rng.uniform(0.12, 0.38))
        syllable = make_speech_plosive_window(
            sample_rate=sample_rate,
            peak=amp,
            f0=f0,
            noise_floor=0.0,
            seed=seed + idx,
        )
        end = min(n, cursor + syllable.size)
        clip[cursor:end] += syllable[: end - cursor]
        gap_sec = float(rng.uniform(0.18, 0.48))
        cursor += int(gap_sec * sample_rate)
        idx += 1

    return clip


@pytest.fixture
def sample_rate() -> int:
    return 44100
