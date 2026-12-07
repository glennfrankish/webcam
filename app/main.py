"""Application entry."""

from __future__ import annotations

import sys

from PyQt5.QtWidgets import QApplication

from .main_window import MainWindow


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    app = QApplication(argv)
    app.setApplicationName("EMEET C960 Feature Test")
    app.setOrganizationName("webcam-lab")
    win = MainWindow()
    win.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
