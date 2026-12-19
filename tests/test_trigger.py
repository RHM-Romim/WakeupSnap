"""Tests for single-snap and double-snap trigger state machine."""

from __future__ import annotations

from wakeupsnap.audio.trigger import TriggerEngine
from wakeupsnap.core.models import DetectionResult, TriggerMode


def _det(ts: float, is_snap: bool = True, conf: float = 0.92) -> DetectionResult:
    return DetectionResult(
        timestamp=ts,
        is_snap=is_snap,
        confidence=conf,
        raw_score=3.0 if is_snap else -3.0,
        distance=0.8,
        peak_amplitude=0.4,
        reason="snap" if is_snap else "voice",
        calibrated=True,
    )


def test_single_snap_mode_and_cooldown() -> None:
    engine = TriggerEngine(mode=TriggerMode.SINGLE, cooldown_sec=3.0)

    # Non-snap is ignored
    res0 = engine.process_detection(_det(1.0, is_snap=False))
    assert res0.triggered is False
    assert res0.state == "ignored"

    # First snap triggers immediately
    res1 = engine.process_detection(_det(2.0, is_snap=True))
    assert res1.triggered is True
    assert res1.event is not None
    assert res1.event.mode == TriggerMode.SINGLE
    assert res1.event.snap_count == 1

    # Snap inside cooldown is suppressed
    res2 = engine.process_detection(_det(3.5, is_snap=True))
    assert res2.triggered is False
    assert res2.state == "cooldown"

    # Snap after cooldown triggers again
    res3 = engine.process_detection(_det(5.2, is_snap=True))
    assert res3.triggered is True


def test_double_snap_mode_timing_echo_and_timeout() -> None:
    engine = TriggerEngine(
        mode=TriggerMode.DOUBLE,
        cooldown_sec=2.5,
        double_snap_min_sec=0.12,
        double_snap_max_sec=0.65,
    )

    # Snap 1 enters awaiting state
    r1 = engine.process_detection(_det(10.0))
    assert r1.triggered is False
    assert r1.state == "awaiting_second_snap"
    assert engine.is_awaiting_second_snap(10.2) is True

    # Too-close echo (0.05s) does NOT trigger
    r_echo = engine.process_detection(_det(10.05))
    assert r_echo.triggered is False
    assert r_echo.state == "awaiting_second_snap"

    # Valid second snap 0.30s after first triggers!
    r2 = engine.process_detection(_det(10.30, conf=0.88))
    assert r2.triggered is True
    assert r2.event is not None
    assert r2.event.mode == TriggerMode.DOUBLE
    assert r2.event.snap_count == 2

    # Cooldown suppresses snaps right after double-snap launch
    r_cool = engine.process_detection(_det(11.0))
    assert r_cool.triggered is False
    assert r_cool.state == "cooldown"

    # After cooldown, a lone snap that times out becomes a fresh pending snap on next snap
    r3 = engine.process_detection(_det(15.0))
    assert r3.state == "awaiting_second_snap"
    assert engine.is_awaiting_second_snap(16.0) is False

    r4 = engine.process_detection(_det(16.2))
    assert r4.triggered is False
    assert r4.state == "awaiting_second_snap"

    r5 = engine.process_detection(_det(16.5))
    assert r5.triggered is True
