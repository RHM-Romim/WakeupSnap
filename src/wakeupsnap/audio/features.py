"""Acoustic DSP feature extraction for separating finger snaps from speech."""

from __future__ import annotations

from functools import lru_cache
import math

import numpy as np
from scipy.signal import butter, filtfilt, lfilter

from wakeupsnap.core.models import FeatureVector

# Standard transient analysis window around the peak: 30 ms pre + 130 ms post = 160 ms
PRE_PEAK_MS = 30.0
POST_PEAK_MS = 130.0
WINDOW_MS = PRE_PEAK_MS + POST_PEAK_MS
HF_CUTOFF_HZ = 1200.0


@lru_cache(maxsize=16)
def _butter_highpass_coeffs(sample_rate: int, cutoff_hz: float) -> tuple[np.ndarray, np.ndarray]:
    nyquist = 0.5 * sample_rate
    norm_cutoff = min(max(cutoff_hz / nyquist, 1e-4), 0.45)
    b, a = butter(2, norm_cutoff, btype="highpass")
    return b, a


def highpass_filter(signal: np.ndarray, sample_rate: int, cutoff_hz: float = 65.0) -> np.ndarray:
    """Remove DC offset and frequencies below ``cutoff_hz`` using a zero-phase Butterworth filter."""
    x = np.asarray(signal, dtype=np.float64)
    if x.size == 0:
        return x
    x = x - float(np.mean(x))
    b, a = _butter_highpass_coeffs(int(sample_rate), float(cutoff_hz))
    if x.size > 15:
        return filtfilt(b, a, x)
    return lfilter(b, a, x)


def _rms(arr: np.ndarray) -> float:
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(arr * arr)))


def _ms_to_samples(ms: float, sample_rate: int) -> int:
    return max(1, int(round((ms / 1000.0) * sample_rate)))


def extract_features(
    window: np.ndarray,
    sample_rate: int,
    peak_index: int | None = None,
) -> FeatureVector:
    """Extract scale-invariant snap-vs-speech acoustic features from a transient window.

    Parameters
    ----------
    window:
        1-D mono audio segment centered around a candidate transient (ideally 160 ms
        with peak near 30 ms).
    sample_rate:
        Sampling frequency in Hz (e.g. 44100 or 48000).
    peak_index:
        Optional known index of the transient peak inside ``window``. If omitted,
        the maximum absolute sample inside the filtered window is used.
    """
    x = highpass_filter(window, sample_rate, cutoff_hz=65.0)
    n = x.size
    if n == 0:
        raise ValueError("Cannot extract features from an empty audio window")

    hf = highpass_filter(window, sample_rate, cutoff_hz=HF_CUTOFF_HZ)

    abs_x = np.abs(x)
    abs_hf = np.abs(hf)
    if peak_index is None or not (0 <= peak_index < n):
        p_idx = int(np.argmax(abs_x))
    else:
        p_idx = int(peak_index)

    eps = 1e-9
    peak_amp = float(np.max(abs_x))
    hf_peak_amp = float(np.max(abs_hf))
    rms_total = _rms(x)
    hf_rms = _rms(hf)
    crest_factor = float(peak_amp / (rms_total + eps))
    hf_crest_factor = float(hf_peak_amp / (hf_rms + eps))

    # --- 1. Attack sharpness (ms from 15% envelope to peak) ---
    env_win = _ms_to_samples(1.0, sample_rate)
    if env_win > 1:
        kernel = np.ones(env_win, dtype=np.float64) / env_win
        envelope = np.convolve(abs_x, kernel, mode="same")
    else:
        envelope = abs_x

    env_peak = float(max(envelope[p_idx], abs_x[p_idx] * 0.5, eps))
    thresh_15 = 0.15 * env_peak
    max_lookback = _ms_to_samples(25.0, sample_rate)
    start_search = max(0, p_idx - max_lookback)
    attack_samples = p_idx - start_search
    for idx in range(p_idx, start_search - 1, -1):
        if envelope[idx] <= thresh_15:
            attack_samples = p_idx - idx
            break
    attack_time_ms = float((attack_samples / sample_rate) * 1000.0)

    # --- 2. Temporal envelope ratios (core vs pre-silence vs post-decay) ---
    def _slice_ms(arr: np.ndarray, start_ms: float, end_ms: float) -> np.ndarray:
        s = max(0, p_idx + int(round((start_ms / 1000.0) * sample_rate)))
        e = min(n, p_idx + int(round((end_ms / 1000.0) * sample_rate)))
        if e <= s:
            return np.zeros(1, dtype=np.float64)
        return arr[s:e]

    core_seg = _slice_ms(x, -5.0, 20.0)
    pre_seg = _slice_ms(x, -30.0, -8.0)
    decay_40_seg = _slice_ms(x, 20.0, 60.0)
    decay_90_seg = _slice_ms(x, 50.0, 125.0)
    energy_core_seg = _slice_ms(x, -8.0, 22.0)

    core_rms = _rms(core_seg) + eps
    pre_silence_ratio = float(min(3.0, _rms(pre_seg) / core_rms))
    decay_ratio_40ms = float(min(3.0, _rms(decay_40_seg) / core_rms))
    decay_ratio_90ms = float(min(3.0, _rms(decay_90_seg) / core_rms))

    total_energy = float(np.sum(x * x)) + eps
    core_energy = float(np.sum(energy_core_seg * energy_core_seg))
    energy_concentration = float(min(1.0, core_energy / total_energy))

    # --- 3. Spectral features on the 32 ms impulse core ---
    spec_seg = _slice_ms(x, -6.0, 26.0)
    if spec_seg.size < 16:
        spec_seg = x

    hann = np.hanning(spec_seg.size)
    windowed = spec_seg * hann
    n_fft = max(2048, 1 << int(np.ceil(np.log2(max(2, spec_seg.size)))))
    spectrum = np.fft.rfft(windowed, n=n_fft)
    power = (spectrum.real * spectrum.real) + (spectrum.imag * spectrum.imag)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)

    valid_mask = freqs >= 80.0
    total_spec_power = float(np.sum(power[valid_mask])) + eps

    def _band_ratio(f_low: float, f_high: float) -> float:
        mask = (freqs >= f_low) & (freqs < f_high)
        if not np.any(mask):
            return 0.0
        return float(np.sum(power[mask]) / total_spec_power)

    low_band_ratio = _band_ratio(80.0, 500.0)
    mid_band_ratio = _band_ratio(500.0, 1500.0)
    snap_band_ratio = _band_ratio(1500.0, 6000.0)
    high_band_ratio = _band_ratio(6000.0, min(12000.0, 0.49 * sample_rate))

    hf_to_lf_log_ratio = float(
        math.log10((snap_band_ratio + high_band_ratio + 1e-4) / (low_band_ratio + 1e-4))
    )

    spectral_centroid_hz = float(np.sum(freqs[valid_mask] * power[valid_mask]) / total_spec_power)
    spectral_centroid_khz = spectral_centroid_hz / 1000.0

    # Spectral flatness (Wiener entropy) in 300..8000 Hz
    flat_mask = (freqs >= 300.0) & (freqs <= min(8000.0, 0.48 * sample_rate))
    flat_power = power[flat_mask] + 1e-18
    if flat_power.size > 0:
        geo_mean = float(np.exp(np.mean(np.log(flat_power))))
        arith_mean = float(np.mean(flat_power))
        spectral_flatness = float(min(1.0, max(0.0, geo_mean / (arith_mean + 1e-18))))
    else:
        spectral_flatness = 0.0

    # --- 4. Zero-crossing rate in impulse core ---
    zcr_seg = _slice_ms(x, -6.0, 24.0)
    if zcr_seg.size >= 2:
        signs = np.signbit(zcr_seg)
        crossings = np.count_nonzero(signs[1:] != signs[:-1])
        zero_crossing_rate = float(crossings / (zcr_seg.size - 1))
    else:
        zero_crossing_rate = 0.0

    return FeatureVector(
        peak_amplitude=peak_amp,
        hf_peak_amplitude=hf_peak_amp,
        rms_total=rms_total,
        crest_factor=crest_factor,
        hf_crest_factor=hf_crest_factor,
        attack_time_ms=attack_time_ms,
        decay_ratio_40ms=decay_ratio_40ms,
        decay_ratio_90ms=decay_ratio_90ms,
        energy_concentration=energy_concentration,
        pre_silence_ratio=pre_silence_ratio,
        low_band_ratio=low_band_ratio,
        mid_band_ratio=mid_band_ratio,
        snap_band_ratio=snap_band_ratio,
        high_band_ratio=high_band_ratio,
        hf_to_lf_log_ratio=hf_to_lf_log_ratio,
        spectral_centroid_khz=spectral_centroid_khz,
        spectral_flatness=spectral_flatness,
        zero_crossing_rate=zero_crossing_rate,
    )
