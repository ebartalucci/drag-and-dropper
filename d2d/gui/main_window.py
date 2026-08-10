"""
The window: four tabs over one Session.

The tabs are built once and kept by the QTabWidget, so leaving a tab and
coming back finds the paths typed, the runs loaded and the plots drawn still
there. Nothing is rebuilt on a tab change.
"""
from __future__ import annotations

import sys

from PyQt5.QtWidgets import QApplication, QMainWindow, QTabWidget

from . import web
from .plot_tab import PlotTab
from .project_tab import ProjectTab
from .session import Session
from .widgets import Placeholder
from .workflow_tab import WorkflowTab

ANALYSIS_TEXT = """
Analysis of the loaded runs will live here: averages and drifts over a chosen
window, block averaging, convergence of a quantity, and comparisons between
runs.
<br><br>
Nothing is implemented yet. What is loaded in <b>Project</b> is already
available to it: an analyser works off the core data structures, the same way
a plotter does.
"""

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
        tabs.addTab(ProjectTab(session), "Project")
        tabs.addTab(PlotTab(session), "Plot")
        tabs.addTab(WorkflowTab(session), "Workflow")
        tabs.addTab(Placeholder("Analysis", ANALYSIS_TEXT), "Analysis")
        tabs.addTab(Placeholder("Input", INPUT_TEXT), "Input")
        self.setCentralWidget(tabs)

        self.statusBar().showMessage(f"project folder: {session.project_dir}")
        session.message.connect(lambda text: self.statusBar().showMessage(text))


def run(project_dir=None, software: str | None = None) -> int:
    """Open the window and hand control to Qt; returns the exit code."""
    # a 3D view is a page shown by Qt WebEngine, which has to be told to share
    # its OpenGL contexts before the QApplication is made, or not at all
    web.prepare()
    app = QApplication.instance() or QApplication(sys.argv[:1])
    session = Session(project_dir, software)
    window = MainWindow(session)
    window.resize(1280, 860)
    window.show()
    return app.exec_()
