"""
The window: three tabs over one Session.

    Lab deck   every project, and what each of them is waiting for
    Analysis   the projects on the left, what one makes of their runs on the
               right
    Inputs     writing input files for a code; nothing yet

The tabs are built once and kept by the QTabWidget, so leaving a tab and
coming back finds the projects, the runs read and the plots drawn still there.
Nothing is rebuilt on a tab change.
"""
from __future__ import annotations

import sys

from PyQt5.QtWidgets import QApplication, QMainWindow, QTabWidget

from . import web
from .analysis_tab import AnalysisTab
from .lab_deck_tab import LabDeckTab
from .session import Session
from .widgets import Placeholder

INPUT_TEXT = """
Writing input files for a code will live here: start from a template, set what
changes, and write the deck out into the project folder.
<br><br>
Nothing is implemented yet; the writers and templates it will use are the
empty <code>d2d.writers</code> and <code>d2d.templates</code> packages.
"""


class MainWindow(QMainWindow):
    def __init__(self, session: Session):
        super().__init__()
        self.session = session
        self.setWindowTitle("drag-and-dropper")

        tabs = QTabWidget()
        tabs.addTab(LabDeckTab(session), "Lab deck")
        tabs.addTab(AnalysisTab(session), "Analysis")
        tabs.addTab(Placeholder("Inputs", INPUT_TEXT), "Inputs")
        self.setCentralWidget(tabs)

        self.statusBar().showMessage(f"folder: {session.project_dir}")
        session.message.connect(lambda text: self.statusBar().showMessage(text))
        session.project_changed.connect(
            lambda folder: self.statusBar().showMessage(f"folder: {folder}")
        )


def run(project_dir=None, software: str | None = None) -> int:
    """Open the window and hand control to Qt; returns the exit code."""
    # a 3D view is a page shown by Qt WebEngine, which has to be told to share
    # its OpenGL contexts before the QApplication is made, or not at all
    web.prepare()
    app = QApplication.instance() or QApplication(sys.argv[:1])
    session = Session(project_dir, software)
    window = MainWindow(session)
    window.resize(1440, 900)
    window.show()
    return app.exec_()
