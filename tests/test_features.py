"""Unit tests for DSP acoustic feature extraction."""

from __future__ import annotations

from .conftest import (
    make_desk_thump_window,
    make_finger_snap_window,
    make_speech_plosive_window,
)

from wakeupsnap.audio.features import extract_features
from wakeupsnap.core.models import FEATURE_NAMES


def test_snap_vs_speech_feature_separation(sample_rate: int) -> None:
    snap = extract_features(make_finger_snap_window(sample_rate=sample_rate), sample_rate)
    speech = extract_features(make_speech_plosive_window(sample_rate=sample_rate), sample_rate)
    thump = extract_features(make_desk_thump_window(sample_rate=sample_rate), sample_rate)

    # Canonical array dimension check
    arr = snap.to_array()
    assert arr.shape == (len(FEATURE_NAMES),)

    # Finger snaps concentrate energy in 1.5..6 kHz with very little sub-500 Hz voice energy
    assert snap.snap_band_ratio > 0.65
    assert snap.low_band_ratio < 0.10
    assert snap.spectral_centroid_khz > 2.0

    # Speech plosive + vowel has strong low-band energy and sustained post-peak tail
    assert speech.low_band_ratio > 0.35
    assert speech.decay_ratio_90ms > snap.decay_ratio_90ms * 2.5
    assert snap.energy_concentration > speech.energy_concentration

    # Desk thump is dominated by low frequencies
    assert thump.low_band_ratio > 0.70
    assert thump.spectral_centroid_khz < 0.7
