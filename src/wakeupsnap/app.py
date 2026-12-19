"""Application bootstrap, logging setup, and Qt event loop entry point."""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler

from PySide6.QtWidgets import QApplication

from wakeupsnap import APP_NAME
from wakeupsnap.core.config import ConfigManager
from wakeupsnap.core.paths import get_log_path
from wakeupsnap.ui.main_window import MainWindow
from wakeupsnap.ui.theme import DARK_STYLESHEET


def configure_logging() -> None:
    """Configure rotating file + console logging for WakeupSnap."""
    log_path = get_log_path()
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    if not root_logger.handlers:
        file_handler = RotatingFileHandler(
            log_path,
            maxBytes=1_000_000,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        root_logger.addHandler(stream_handler)


def main() -> int:
    """Launch the WakeupSnap desktop application."""
    configure_logging()
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setQuitOnLastWindowClosed(False)
    app.setStyleSheet(DARK_STYLESHEET)

    config_manager = ConfigManager()
    window = MainWindow(config_manager=config_manager)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
