"""Real-time microphone visualizer with scrolling level bars and snap flash."""

from __future__ import annotations

from collections import deque
import math

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import QWidget


class AudioLevelMeter(QWidget):
    """Sleek live audio bar visualizer with decaying peak hold and snap flash pulse."""

    def __init__(self, bar_count: int = 44, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._bar_count = max(16, int(bar_count))
        self._history: deque[float] = deque([0.0] * self._bar_count, maxlen=self._bar_count)
        self._level: float = 0.0
        self._peak_hold: float = 0.0
        self._flash_alpha: float = 0.0
        self.setMinimumHeight(44)
        self.setMaximumHeight(52)

    def set_level(self, rms: float, peak: float) -> None:
        norm_rms = min(1.0, max(0.0, math.log1p(rms * 30.0) / math.log1p(30.0)))
        norm_peak = min(1.0, max(0.0, math.log1p(peak * 15.0) / math.log1p(15.0)))

        self._level = max(norm_rms, self._level * 0.68)
        self._peak_hold = max(norm_peak, self._peak_hold * 0.88)
        self._history.append(max(norm_rms * 0.85, norm_peak * 0.95))
        if self._flash_alpha > 0.0:
            self._flash_alpha = max(0.0, self._flash_alpha - 0.12)

        # Skip repaint when hidden (e.g. minimized to system tray) for near-zero idle CPU
        if self.isVisible():
            self.update()

    def flash_snap(self) -> None:
        """Briefly highlight the visualizer emerald when a valid finger snap is detected."""
        self._flash_alpha = 1.0
        if self.isVisible():
            self.update()

    def reset(self) -> None:
        self._level = 0.0
        self._peak_hold = 0.0
        self._flash_alpha = 0.0
        self._history = deque([0.0] * self._bar_count, maxlen=self._bar_count)
        if self.isVisible():
            self.update()

    def paintEvent(self, _event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0)
        painter.setBrush(QColor("#080E1A"))

        border = QColor("#1E293B")
        if self._flash_alpha > 0.05:
            border = QColor(
                int(30 + (16 - 30) * self._flash_alpha),
                int(41 + (185 - 41) * self._flash_alpha),
                int(59 + (129 - 59) * self._flash_alpha),
            )
        painter.setPen(QPen(border, 1.4))
        painter.drawRoundedRect(rect, 10, 10)

        # Subtle center baseline
        mid_y = rect.center().y()
        painter.setPen(QPen(QColor("#162136"), 1.0))
        painter.drawLine(int(rect.left() + 10), int(mid_y), int(rect.right() - 10), int(mid_y))

        pad_x = 10.0
        pad_y = 7.0
        inner_w = max(10.0, rect.width() - 2 * pad_x)
        inner_h = max(8.0, rect.height() - 2 * pad_y)
        gap = 3.0
        bar_w = max(2.0, (inner_w - gap * (self._bar_count - 1)) / self._bar_count)

        grad = QLinearGradient(rect.left(), rect.top(), rect.right(), rect.top())
        if self._flash_alpha > 0.25:
            grad.setColorAt(0.0, QColor("#059669"))
            grad.setColorAt(1.0, QColor("#34D399"))
        else:
            grad.setColorAt(0.0, QColor("#0E7490"))
            grad.setColorAt(0.6, QColor("#38BDF8"))
            grad.setColorAt(1.0, QColor("#10B981"))

        painter.setPen(Qt.PenStyle.NoPen)
        for idx, val in enumerate(self._history):
            x = rect.left() + pad_x + idx * (bar_w + gap)
            amp = max(0.08, min(1.0, val))
            h = inner_h * amp
            y = mid_y - h / 2.0

            if amp > 0.80:
                painter.setBrush(QColor("#F59E0B"))
            elif amp <= 0.10:
                painter.setBrush(QColor("#1E293B"))
            else:
                painter.setBrush(grad)
            painter.drawRoundedRect(QRectF(x, y, bar_w, h), bar_w / 2.0, bar_w / 2.0)

        painter.end()
