"""Modern dark stylesheet and programmatic icon helpers for WakeupSnap."""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap

DARK_STYLESHEET = """
QMainWindow, QDialog {
    background-color: #090E1A;
    color: #E2E8F0;
    font-family: "Segoe UI", sans-serif;
    font-size: 13px;
}

QWidget {
    color: #E2E8F0;
    font-family: "Segoe UI", sans-serif;
}

QFrame#Card {
    background-color: #111827;
    border: 1px solid #1E293B;
    border-radius: 14px;
}

QFrame#InnerCard {
    background-color: #0D1424;
    border: 1px solid #1E293B;
    border-radius: 10px;
}

QFrame#NavBar {
    background-color: #111827;
    border: 1px solid #1E293B;
    border-radius: 11px;
}

QFrame#SegmentGroup {
    background-color: #0B1220;
    border: 1px solid #1E293B;
    border-radius: 9px;
}

QLabel#TitleLabel {
    font-size: 20px;
    font-weight: 700;
    color: #F8FAFC;
}

QLabel#SubtitleLabel {
    font-size: 12px;
    color: #94A3B8;
}

QLabel#VersionPill {
    padding: 2px 8px;
    border-radius: 9px;
    font-size: 11px;
    font-weight: 600;
    background-color: #1E293B;
    color: #94A3B8;
}

QLabel#SectionTitle {
    font-size: 13.5px;
    font-weight: 700;
    color: #F1F5F9;
}

QLabel#MutedText {
    color: #94A3B8;
    font-size: 12px;
}

QLabel#MetricValue {
    font-size: 20px;
    font-weight: 700;
    color: #F8FAFC;
}

QLabel#MetricLabel {
    font-size: 11px;
    color: #94A3B8;
}

QLabel#Chip {
    padding: 3px 9px;
    border-radius: 8px;
    font-size: 11.5px;
    font-weight: 600;
    background-color: #0F172A;
    color: #CBD5E1;
    border: 1px solid #243247;
}

QLabel#StatusPill {
    padding: 5px 14px;
    border-radius: 13px;
    font-size: 12px;
    font-weight: 700;
    background-color: #1E293B;
    color: #94A3B8;
    border: 1px solid #334155;
}

QLabel#StatusPill[state="listening"] {
    background-color: #064E3B;
    color: #6EE7B7;
    border: 1px solid #10B981;
}

QLabel#StatusPill[state="awaiting"] {
    background-color: #451A03;
    color: #FCD34D;
    border: 1px solid #F59E0B;
}

QLabel#StatusPill[state="triggered"] {
    background-color: #0C4A6E;
    color: #7DD3FC;
    border: 1px solid #38BDF8;
}

QLabel#DetectionPill {
    padding: 6px 12px;
    border-radius: 8px;
    background-color: #0B1220;
    border: 1px solid #1E293B;
    color: #94A3B8;
    font-size: 12px;
}

QLabel#DetectionPill[kind="snap"] {
    background-color: #052E24;
    border: 1px solid #10B981;
    color: #6EE7B7;
}

QLabel#DetectionPill[kind="ignored"] {
    background-color: #0F172A;
    border: 1px solid #243247;
    color: #94A3B8;
}

QLabel#StepBadge {
    padding: 4px 10px;
    border-radius: 9px;
    font-size: 11.5px;
    font-weight: 600;
    background-color: #111827;
    color: #64748B;
    border: 1px solid #1E293B;
}

QLabel#StepBadge[stepState="active"] {
    background-color: #0C4A6E;
    color: #E0F2FE;
    border: 1px solid #38BDF8;
}

QLabel#StepBadge[stepState="done"] {
    background-color: #064E3B;
    color: #6EE7B7;
    border: 1px solid #10B981;
}

QPushButton {
    background-color: #1E293B;
    color: #F1F5F9;
    border: 1px solid #334155;
    border-radius: 9px;
    padding: 7px 14px;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #27354D;
    border-color: #475569;
}

QPushButton:pressed {
    background-color: #172033;
}

QPushButton:disabled {
    background-color: #131B2C;
    color: #475569;
    border-color: #1E293B;
}

QPushButton#NavTab {
    background-color: transparent;
    color: #94A3B8;
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 7px 16px;
    font-weight: 600;
}

QPushButton#NavTab:hover {
    color: #E2E8F0;
    background-color: #1A2438;
}

QPushButton#NavTab[active="true"] {
    background-color: #1E293B;
    color: #F8FAFC;
    border: 1px solid #334155;
}

QPushButton#SegmentBtn {
    background-color: transparent;
    color: #94A3B8;
    border: 1px solid transparent;
    border-radius: 7px;
    padding: 7px 12px;
    font-weight: 600;
}

QPushButton#SegmentBtn:hover {
    color: #E2E8F0;
}

QPushButton#SegmentBtn[active="true"] {
    background-color: #0284C7;
    color: #FFFFFF;
    border: 1px solid #38BDF8;
}

QPushButton#PrimaryButton {
    background-color: #0284C7;
    color: #FFFFFF;
    border: 1px solid #38BDF8;
    padding: 9px 20px;
    font-size: 13px;
}

QPushButton#PrimaryButton:hover {
    background-color: #0369A1;
}

QPushButton#StopButton {
    background-color: #991B1B;
    color: #FEE2E2;
    border: 1px solid #EF4444;
    padding: 9px 20px;
    font-size: 13px;
}

QPushButton#StopButton:hover {
    background-color: #B91C1C;
}

QPushButton#AccentButton {
    background-color: #0F766E;
    color: #F0FDFA;
    border: 1px solid #14B8A6;
    padding: 8px 16px;
}

QPushButton#AccentButton:hover {
    background-color: #115E59;
}

QPushButton#GhostButton {
    background-color: transparent;
    color: #94A3B8;
    border: 1px solid #243247;
    padding: 6px 12px;
}

QPushButton#GhostButton:hover {
    background-color: #1A2438;
    color: #F1F5F9;
}

QLineEdit, QComboBox, QDoubleSpinBox, QSpinBox {
    background-color: #0B1220;
    color: #F1F5F9;
    border: 1px solid #263449;
    border-radius: 8px;
    padding: 7px 11px;
    min-height: 18px;
    selection-background-color: #0284C7;
}

QLineEdit:focus, QComboBox:focus, QDoubleSpinBox:focus, QSpinBox:focus {
    border-color: #38BDF8;
}

QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 28px;
    border-left: 1px solid #1E293B;
    border-top-right-radius: 8px;
    border-bottom-right-radius: 8px;
}

QComboBox::down-arrow {
    width: 0px;
    height: 0px;
    border-left: 5px solid transparent;
    border-right: 5px solid transparent;
    border-top: 6px solid #94A3B8;
}

QDoubleSpinBox::up-button, QSpinBox::up-button {
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 22px;
    border-left: 1px solid #1E293B;
    border-top-right-radius: 7px;
    background-color: #111827;
}

QDoubleSpinBox::down-button, QSpinBox::down-button {
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 22px;
    border-left: 1px solid #1E293B;
    border-bottom-right-radius: 7px;
    background-color: #111827;
}

QDoubleSpinBox::up-button:hover, QSpinBox::up-button:hover,
QDoubleSpinBox::down-button:hover, QSpinBox::down-button:hover {
    background-color: #1E293B;
}

QDoubleSpinBox::up-arrow, QSpinBox::up-arrow {
    width: 0px;
    height: 0px;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-bottom: 5px solid #94A3B8;
}

QDoubleSpinBox::down-arrow, QSpinBox::down-arrow {
    width: 0px;
    height: 0px;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid #94A3B8;
}

QComboBox QAbstractItemView {
    background-color: #0F172A;
    color: #F1F5F9;
    border: 1px solid #334155;
    selection-background-color: #0284C7;
    outline: 0;
}

QSlider::groove:horizontal {
    height: 6px;
    background: #1E293B;
    border-radius: 3px;
}

QSlider::sub-page:horizontal {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0284C7, stop:1 #38BDF8);
    border-radius: 3px;
}

QSlider::handle:horizontal {
    background: #F8FAFC;
    border: 2px solid #38BDF8;
    width: 16px;
    height: 16px;
    margin: -6px 0;
    border-radius: 9px;
}

QProgressBar {
    background-color: #0B1220;
    border: 1px solid #243247;
    border-radius: 8px;
    text-align: center;
    color: #F8FAFC;
    font-weight: 700;
    min-height: 24px;
}

QProgressBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0284C7, stop:1 #10B981);
    border-radius: 7px;
}

QPlainTextEdit#LogView {
    background-color: #070B14;
    color: #CBD5E1;
    border: 1px solid #1E293B;
    border-radius: 10px;
    font-family: "Cascadia Code", "Consolas", monospace;
    font-size: 12px;
    padding: 8px;
}

QScrollBar:vertical {
    background: #0B1220;
    width: 9px;
    margin: 2px;
    border-radius: 4px;
}

QScrollBar::handle:vertical {
    background: #334155;
    min-height: 24px;
    border-radius: 4px;
}

QScrollBar::handle:vertical:hover {
    background: #475569;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
"""


def create_app_pixmap(size: int = 64, listening: bool = False) -> QPixmap:
    """Render a crisp WakeupSnap logo pixmap."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(size / 64.0, size / 64.0)

    bg_color = QColor("#064E3B") if listening else QColor("#0F172A")
    border_color = QColor("#34D399") if listening else QColor("#38BDF8")
    arc_color = QColor("#6EE7B7") if listening else QColor("#10B981")

    painter.setBrush(bg_color)
    painter.setPen(QPen(border_color, 3.2))
    painter.drawRoundedRect(QRectF(4, 4, 56, 56), 15, 15)

    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(arc_color, 3.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    painter.drawArc(QRectF(14, 14, 36, 36), 35 * 16, 110 * 16)
    painter.drawArc(QRectF(14, 14, 36, 36), 215 * 16, 110 * 16)

    painter.setBrush(QColor("#F8FAFC"))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawEllipse(QRectF(25, 25, 14, 14))
    painter.end()
    return pixmap


def create_app_icon(listening: bool = False) -> QIcon:
    """Render a crisp vector-like WakeupSnap icon for window & system tray."""
    return QIcon(create_app_pixmap(size=64, listening=listening))
