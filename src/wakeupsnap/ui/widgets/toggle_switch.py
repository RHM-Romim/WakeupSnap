"""Modern pill toggle switch widget replacing plain checkboxes in dark UI."""

from __future__ import annotations

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QCheckBox, QWidget


class ToggleSwitch(QCheckBox):
    """Sleek pill-shaped toggle switch compatible with standard QCheckBox signals."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._track_w = 38
        self._track_h = 20

    def sizeHint(self) -> QSize:
        base = super().sizeHint()
        text_w = self.fontMetrics().horizontalAdvance(self.text())
        return QSize(self._track_w + 14 + text_w, max(base.height(), 26))

    def hitButton(self, pos) -> bool:  # type: ignore[override]
        return self.rect().contains(pos)

    def paintEvent(self, _event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        y_off = (self.height() - self._track_h) / 2.0
        track_rect = QRectF(1.0, y_off, self._track_w, self._track_h)

        checked = self.isChecked()
        enabled = self.isEnabled()

        if not enabled:
            track_bg = QColor("#1E293B")
            track_border = QColor("#1E293B")
            knob_color = QColor("#475569")
        elif checked:
            track_bg = QColor("#0284C7")
            track_border = QColor("#38BDF8")
            knob_color = QColor("#FFFFFF")
        else:
            track_bg = QColor("#1E293B")
            track_border = QColor("#334155")
            knob_color = QColor("#94A3B8")

        painter.setBrush(track_bg)
        painter.setPen(QPen(track_border, 1.2))
        painter.drawRoundedRect(track_rect, self._track_h / 2.0, self._track_h / 2.0)

        knob_d = self._track_h - 6.0
        knob_x = (
            track_rect.right() - knob_d - 3.0 if checked else track_rect.left() + 3.0
        )
        knob_y = track_rect.top() + 3.0
        painter.setBrush(knob_color)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QRectF(knob_x, knob_y, knob_d, knob_d))

        if self.text():
            text_rect = QRectF(
                self._track_w + 10.0,
                0.0,
                max(0.0, self.width() - self._track_w - 10.0),
                float(self.height()),
            )
            painter.setPen(QColor("#E2E8F0") if enabled else QColor("#64748B"))
            painter.drawText(
                text_rect,
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                self.text(),
            )

        painter.end()
