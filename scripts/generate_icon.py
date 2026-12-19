"""Generate a crisp multi-resolution Windows .ico file for WakeupSnap."""

from __future__ import annotations

import os
import struct
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QApplication


def _render_png_bytes(size: int) -> bytes:
    img = QImage(size, size, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)

    painter = QPainter(img)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)

    scale = size / 64.0
    painter.scale(scale, scale)

    bg_color = QColor("#0F172A")
    ring_color = QColor("#38BDF8")
    glow_color = QColor("#10B981")

    painter.setBrush(bg_color)
    painter.setPen(QPen(ring_color, 3.2))
    painter.drawRoundedRect(QRectF(4, 4, 56, 56), 15, 15)

    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(glow_color, 3.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    painter.drawArc(QRectF(14, 14, 36, 36), 35 * 16, 110 * 16)
    painter.drawArc(QRectF(14, 14, 36, 36), 215 * 16, 110 * 16)

    painter.setBrush(QColor("#F8FAFC"))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawEllipse(QRectF(25, 25, 14, 14))
    painter.end()

    ba = QByteArray()
    buf = QBuffer(ba)
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    img.save(buf, "PNG")
    buf.close()
    return bytes(ba.data())


def build_ico(output_path: Path, sizes: tuple[int, ...] = (16, 32, 48, 64, 128, 256)) -> None:
    """Pack multiple PNG frames into a standard Windows .ico container."""
    app = QApplication.instance() or QApplication([])
    _ = app

    frames = [(s, _render_png_bytes(s)) for s in sizes]
    header = struct.pack("<HHH", 0, 1, len(frames))
    entries = bytearray()
    payload = bytearray()

    offset = 6 + 16 * len(frames)
    for size, png_data in frames:
        w = 0 if size >= 256 else size
        h = 0 if size >= 256 else size
        entries.extend(
            struct.pack("<BBBBHHII", w, h, 0, 0, 1, 32, len(png_data), offset)
        )
        payload.extend(png_data)
        offset += len(png_data)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(header + bytes(entries) + bytes(payload))


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    out = root / "src" / "wakeupsnap" / "assets" / "wakeupsnap.ico"
    build_ico(out)
    print(f"Generated icon: {out} ({out.stat().st_size} bytes)")
