"""Tests for the 8-snap + 15-second voice CalibrationSession workflow."""

from __future__ import annotations

import numpy as np
from .conftest import (
    make_desk_thump_window,
    make_finger_snap_window,
    make_speech_plosive_window,
    make_voiced_speech_clip,
)

from wakeupsnap.audio.calibration import CalibrationSession
from wakeupsnap.audio.capture import CandidateTransient, TransientSegmenter
from wakeupsnap.core.models import CalibrationProfile


def test_calibration_step1_rejects_low_frequency_voice_and_thumps(sample_rate: int) -> None:
    session = CalibrationSession(target_snaps=8, target_voice_sec=15.0, sample_rate=sample_rate)
    speech_win = make_speech_plosive_window(sample_rate=sample_rate, peak=0.45)
    thump_win = make_desk_thump_window(sample_rate=sample_rate, peak=0.60)
    peak_idx = int(round(0.030 * sample_rate))

    for win in (speech_win, thump_win):
        cand = CandidateTransient(
            timestamp=1.0,
            window=win,
            sample_rate=sample_rate,
            peak_index=peak_idx,
            peak_amplitude=float(np.max(np.abs(win))),
            hf_peak_amplitude=0.02,
            noise_floor_rms=0.002,
        )
        fb = session.record_snap_candidate(cand)
        assert fb.accepted is False
        assert fb.low_freq_rejected is True

    assert session.snaps_collected == 0
    assert session.rejected_low_freq_count == 2


def test_full_calibration_session_workflow(sample_rate: int) -> None:
    session = CalibrationSession(target_snaps=8, target_voice_sec=15.0, sample_rate=sample_rate)
    segmenter = TransientSegmenter(sample_rate=sample_rate, min_peak_threshold=0.03, snr_ratio=3.5)

    # Stream 8 snaps separated by quiet padding through the real TransientSegmenter
    pad = np.zeros(int(0.35 * sample_rate), dtype=np.float64)
    for idx in range(8):
        snap_win = make_finger_snap_window(
            sample_rate=sample_rate,
            peak=0.38 + 0.02 * idx,
            center_freq=2600.0 + 120.0 * idx,
            seed=300 + idx,
        )
        stream = np.concatenate([pad, snap_win, pad])
        captured_this_round = 0
        for pos in range(0, stream.size, 512):
            cands = segmenter.process_chunk(stream[pos : pos + 512], timestamp=idx + pos / sample_rate)
            for cand in cands:
                fb = session.record_snap_candidate(cand)
                if fb.accepted:
                    captured_this_round += 1
        assert captured_this_round == 1

    assert session.snaps_complete is True
    assert session.snaps_collected == 8

    # Verify undo works and re-capturing brings back to 8
    session.undo_last_snap()
    assert session.snaps_collected == 7
    assert session.snaps_complete is False

    # Re-add 8th snap
    snap_win = make_finger_snap_window(sample_rate=sample_rate, peak=0.42, seed=999)
    stream = np.concatenate([pad, snap_win, pad])
    for pos in range(0, stream.size, 512):
        for cand in segmenter.process_chunk(stream[pos : pos + 512], timestamp=20.0 + pos / sample_rate):
            session.record_snap_candidate(cand)
    assert session.snaps_complete is True

    # Phase 2: Stream 15 seconds of speech audio in realistic chunks
    voice_clip = make_voiced_speech_clip(duration_sec=15.2, sample_rate=sample_rate, seed=77)
    for pos in range(0, voice_clip.size, 512):
        session.append_voice_chunk(voice_clip[pos : pos + 512].astype(np.float32), sample_rate)

    assert session.voice_complete is True
    assert session.voice_progress == 1.0

    profile = session.finalize()
    assert profile.snap_count == 8
    assert profile.voice_sample_count >= 20
    assert profile.separation_margin > 0.30

    # Round-trip serialization check
    restored = CalibrationProfile.from_dict(profile.to_dict())
    assert restored.decision_threshold == profile.decision_threshold
    assert restored.weights == profile.weights
    assert restored.snap_count == 8
