"""Visual 8-step snap progress indicator for Phase 1 calibration."""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QWidget


class SnapProgressDots(QWidget):
    """Displays numbered circular dots that fill in as each finger snap is captured."""

    def __init__(self, total: int = 8, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._total = max(1, int(total))
        self._completed = 0
        self.setMinimumHeight(54)

    def set_progress(self, completed: int, total: int | None = None) -> None:
        if total is not None:
            self._total = max(1, int(total))
        self._completed = max(0, min(self._total, int(completed)))
        self.update()

    def paintEvent(self, _event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = float(self.width())
        h = float(self.height())
        diameter = min(38.0, (w - 16.0) / max(1, self._total) - 10.0)
        diameter = max(24.0, diameter)
        spacing = 12.0
        total_w = self._total * diameter + (self._total - 1) * spacing
        start_x = (w - total_w) / 2.0
        y = (h - diameter) / 2.0

        font = QFont("Segoe UI", 10, QFont.Weight.Bold)
        painter.setFont(font)

        for idx in range(self._total):
            x = start_x + idx * (diameter + spacing)
            circle = QRectF(x, y, diameter, diameter)
            is_done = idx < self._completed
            is_next = idx == self._completed

            if is_done:
                painter.setBrush(QColor("#059669"))
                painter.setPen(QPen(QColor("#34D399"), 2.0))
                text_color = QColor("#FFFFFF")
            elif is_next:
                painter.setBrush(QColor("#0C4A6E"))
                painter.setPen(QPen(QColor("#38BDF8"), 2.2))
                text_color = QColor("#E0F2FE")
            else:
                painter.setBrush(QColor("#1E293B"))
                painter.setPen(QPen(QColor("#334155"), 1.5))
                text_color = QColor("#64748B")

            painter.drawEllipse(circle)
            painter.setPen(text_color)
            label = "✓" if is_done else str(idx + 1)
            painter.drawText(circle, Qt.AlignmentFlag.AlignCenter, label)

        painter.end()
