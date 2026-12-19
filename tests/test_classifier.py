"""Tests for heuristic and personalized calibrated snap classification."""

from __future__ import annotations

from .conftest import (
    make_desk_thump_window,
    make_finger_snap_window,
    make_speech_plosive_window,
    make_voiced_speech_clip,
)

from wakeupsnap.audio.calibration import harvest_voice_features, train_calibration_profile
from wakeupsnap.audio.classifier import SnapClassifier
from wakeupsnap.audio.features import extract_features


def test_uncalibrated_heuristic_separates_snaps_from_speech(sample_rate: int) -> None:
    clf = SnapClassifier(profile=None, sensitivity=0.5)

    snap_feat = extract_features(make_finger_snap_window(sample_rate=sample_rate), sample_rate)
    speech_feat = extract_features(make_speech_plosive_window(sample_rate=sample_rate), sample_rate)
    thump_feat = extract_features(make_desk_thump_window(sample_rate=sample_rate), sample_rate)

    snap_res = clf.classify(snap_feat, timestamp=1.0)
    speech_res = clf.classify(speech_feat, timestamp=2.0)
    thump_res = clf.classify(thump_feat, timestamp=3.0)

    assert snap_res.is_snap is True
    assert snap_res.calibrated is False
    assert speech_res.is_snap is False
    assert thump_res.is_snap is False


def test_calibrated_classifier_accepts_snaps_and_rejects_speech_and_thumps(sample_rate: int) -> None:
    # 8 training snaps with natural desk-distance variation
    train_snaps = [
        extract_features(
            make_finger_snap_window(
                sample_rate=sample_rate,
                peak=0.32 + 0.03 * i,
                center_freq=2500.0 + 180.0 * i,
                decay_ms=6.5 + 0.5 * (i % 4),
                seed=100 + i,
            ),
            sample_rate,
        )
        for i in range(8)
    ]

    # 15 seconds of synthetic speech with plosives + vowels
    voice_clip = make_voiced_speech_clip(duration_sec=15.0, sample_rate=sample_rate, seed=55)
    voice_feats, noise_floor = harvest_voice_features(voice_clip, sample_rate=sample_rate)
    assert len(voice_feats) >= 20

    profile = train_calibration_profile(
        snap_features=train_snaps,
        voice_features=voice_feats,
        noise_floor_rms=noise_floor,
        sample_rate=sample_rate,
        voice_duration_sec=15.0,
    )
    assert profile.separation_margin > 0.35

    clf = SnapClassifier(profile=profile, sensitivity=0.5)

    # Unseen finger snaps must all be accepted
    for i in range(10):
        unseen_snap = extract_features(
            make_finger_snap_window(
                sample_rate=sample_rate,
                peak=0.28 + 0.025 * i,
                center_freq=2650.0 + 140.0 * (i % 5),
                decay_ms=7.0 + 0.4 * (i % 3),
                seed=500 + i,
            ),
            sample_rate,
        )
        res = clf.classify(unseen_snap, timestamp=float(i))
        assert res.is_snap is True, f"Unseen snap {i} rejected: {res.reason} (conf={res.confidence:.2f})"

    # Unseen speech plosives must all be rejected (0% false positive rate!)
    for i in range(12):
        unseen_speech = extract_features(
            make_speech_plosive_window(
                sample_rate=sample_rate,
                peak=0.25 + 0.03 * (i % 6),
                f0=120.0 + 15.0 * i,
                seed=800 + i,
            ),
            sample_rate,
        )
        res = clf.classify(unseen_speech, timestamp=100.0 + i)
        assert res.is_snap is False, f"Speech {i} false-triggered! (conf={res.confidence:.2f})"

    # Low-frequency desk thump must also be rejected
    thump_feat = extract_features(make_desk_thump_window(sample_rate=sample_rate), sample_rate)
    assert clf.classify(thump_feat, timestamp=200.0).is_snap is False

    # Scale-invariance check: loud speech (0.85 peak) must be rejected while quiet snap (0.05 peak) passes
    loud_speech = extract_features(
        make_speech_plosive_window(sample_rate=sample_rate, peak=0.85, f0=165.0, seed=910),
        sample_rate,
    )
    assert clf.classify(loud_speech, timestamp=250.0).is_snap is False

    quiet_snap = extract_features(
        make_finger_snap_window(sample_rate=sample_rate, peak=0.055, center_freq=3000.0, seed=911),
        sample_rate,
    )
    assert clf.classify(quiet_snap, timestamp=251.0).is_snap is True
