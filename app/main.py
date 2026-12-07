"""Application entry."""

from __future__ import annotations

import os
import sys

# Import PyQt before app modules that pull in OpenCV, to avoid Qt plugin clashes.
from PyQt5.QtWidgets import QApplication

from .main_window import MainWindow


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    try:
        import PyQt5

        plugin_dir = os.path.join(os.path.dirname(PyQt5.__file__), "Qt5", "plugins")
        if os.path.isdir(plugin_dir):
            os.environ.setdefault("QT_QPA_PLATFORM_PLUGIN_PATH", plugin_dir)
    except Exception:
        pass

    app = QApplication(argv)
    app.setApplicationName("EMEET C960 Feature Test")
    app.setOrganizationName("webcam-lab")
    win = MainWindow()
    win.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
