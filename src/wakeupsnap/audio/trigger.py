"""Single-snap and double-snap trigger state machine with cooldown and debounce."""

from __future__ import annotations

import time
from dataclasses import dataclass

from wakeupsnap.core.models import DetectionResult, TriggerEvent, TriggerMode


@dataclass(frozen=True)
class TriggerStatus:
    """Outcome of feeding a single ``DetectionResult`` to ``TriggerEngine``."""

    triggered: bool
    event: TriggerEvent | None
    state: str  # "ignored", "cooldown", "awaiting_second_snap", "triggered"
    message: str


class TriggerEngine:
    """Converts classified snap events into debounced application-launch triggers."""

    def __init__(
        self,
        mode: TriggerMode = TriggerMode.SINGLE,
        cooldown_sec: float = 3.0,
        double_snap_min_sec: float = 0.12,
        double_snap_max_sec: float = 0.65,
    ) -> None:
        self.mode = mode
        self.cooldown_sec = float(max(0.2, cooldown_sec))
        self.double_snap_min_sec = float(max(0.05, double_snap_min_sec))
        self.double_snap_max_sec = float(max(self.double_snap_min_sec + 0.05, double_snap_max_sec))

        self._last_trigger_ts: float = -1e9
        self._pending_snap_ts: float | None = None
        self._pending_snap_conf: float = 0.0

    def configure(
        self,
        *,
        mode: TriggerMode | None = None,
        cooldown_sec: float | None = None,
        double_snap_min_sec: float | None = None,
        double_snap_max_sec: float | None = None,
    ) -> None:
        if mode is not None and mode != self.mode:
            self.mode = mode
            self._pending_snap_ts = None
            self._pending_snap_conf = 0.0
        if cooldown_sec is not None:
            self.cooldown_sec = float(max(0.2, cooldown_sec))
        if double_snap_min_sec is not None:
            self.double_snap_min_sec = float(max(0.05, double_snap_min_sec))
        if double_snap_max_sec is not None:
            self.double_snap_max_sec = float(
                max(self.double_snap_min_sec + 0.05, double_snap_max_sec)
            )

    def reset(self) -> None:
        self._last_trigger_ts = -1e9
        self._pending_snap_ts = None
        self._pending_snap_conf = 0.0

    def cooldown_remaining(self, now: float | None = None) -> float:
        ts = time.monotonic() if now is None else float(now)
        return max(0.0, self.cooldown_sec - (ts - self._last_trigger_ts))

    def is_awaiting_second_snap(self, now: float | None = None) -> bool:
        if self.mode != TriggerMode.DOUBLE or self._pending_snap_ts is None:
            return False
        ts = time.monotonic() if now is None else float(now)
        if ts - self._pending_snap_ts > self.double_snap_max_sec:
            self._pending_snap_ts = None
            return False
        return True

    def process_detection(self, result: DetectionResult) -> TriggerStatus:
        """Process a ``DetectionResult`` and return whether an app launch should fire."""
        ts = result.timestamp
        if not result.is_snap:
            return TriggerStatus(
                triggered=False,
                event=None,
                state="ignored",
                message=result.reason,
            )

        remaining = self.cooldown_remaining(ts)
        if remaining > 0.0:
            return TriggerStatus(
                triggered=False,
                event=None,
                state="cooldown",
                message=f"Snap detected during cooldown ({remaining:.1f}s remaining)",
            )

        if self.mode == TriggerMode.SINGLE:
            self._last_trigger_ts = ts
            self._pending_snap_ts = None
            event = TriggerEvent(
                timestamp=ts,
                mode=TriggerMode.SINGLE,
                snap_count=1,
                confidence=result.confidence,
            )
            return TriggerStatus(
                triggered=True,
                event=event,
                state="triggered",
                message=f"Single snap triggered ({result.confidence * 100:.0f}% confidence)",
            )

        # DOUBLE SNAP mode
        if self._pending_snap_ts is None:
            self._pending_snap_ts = ts
            self._pending_snap_conf = result.confidence
            return TriggerStatus(
                triggered=False,
                event=None,
                state="awaiting_second_snap",
                message="First snap heard — waiting for second snap...",
            )

        dt = ts - self._pending_snap_ts
        if dt < self.double_snap_min_sec:
            # Echo / double peak from the same snap
            return TriggerStatus(
                triggered=False,
                event=None,
                state="awaiting_second_snap",
                message="Ignored echo (< double-snap min interval)",
            )

        if dt <= self.double_snap_max_sec:
            avg_conf = 0.5 * (self._pending_snap_conf + result.confidence)
            self._pending_snap_ts = None
            self._pending_snap_conf = 0.0
            self._last_trigger_ts = ts
            event = TriggerEvent(
                timestamp=ts,
                mode=TriggerMode.DOUBLE,
                snap_count=2,
                confidence=avg_conf,
            )
            return TriggerStatus(
                triggered=True,
                event=event,
                state="triggered",
                message=f"Double snap triggered ({dt * 1000:.0f} ms apart, {avg_conf * 100:.0f}% conf)",
            )

        # Previous pending snap timed out; this snap becomes the new first snap
        self._pending_snap_ts = ts
        self._pending_snap_conf = result.confidence
        return TriggerStatus(
            triggered=False,
            event=None,
            state="awaiting_second_snap",
            message="First snap heard — waiting for second snap...",
        )
