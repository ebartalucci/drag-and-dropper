"""
The window: three tabs over one Session.

    Lab deck   every project, and what each of them is waiting for
    Analysis   the projects on the left, what one makes of their runs on the
               right
    Inputs     the deck a run is given, and the next run made out of it

The tabs are built once and kept by the QTabWidget, so leaving a tab and
coming back finds the projects, the runs read and the plots drawn still there.
Nothing is rebuilt on a tab change.

Ctrl+1, Ctrl+2 and Ctrl+3 go to the tabs; the title bar names the project
being worked on, so a window among several says which one it is.
"""
from __future__ import annotations

import sys

from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import QApplication, QMainWindow, QShortcut, QTabWidget

from . import web
from .style import SHEET
from .analysis_tab import AnalysisTab
from .inputs_tab import InputsTab
from .lab_deck_tab import LabDeckTab
from .session import Session


class MainWindow(QMainWindow):
    def __init__(self, session: Session):
        super().__init__()
        self.session = session
        self.setStyleSheet(SHEET)

        tabs = QTabWidget()
        tabs.setDocumentMode(True)
        tabs.addTab(LabDeckTab(session), "Lab deck")
        tabs.addTab(AnalysisTab(session), "Analysis")
        tabs.addTab(InputsTab(session), "Inputs")
        for index in range(tabs.count()):
            tabs.setTabToolTip(index, f"Ctrl+{index + 1}")
            QShortcut(QKeySequence(f"Ctrl+{index + 1}"), self,
                      lambda index=index: tabs.setCurrentIndex(index))
        self.setCentralWidget(tabs)

        self.statusBar().showMessage(f"folder: {session.project_dir}")
        session.message.connect(lambda text: self.statusBar().showMessage(text))
        session.project_changed.connect(self._on_folder_changed)
        self._name_window()

    def _on_folder_changed(self, folder) -> None:
        self.statusBar().showMessage(f"folder: {folder}")
        self._name_window()

    def _name_window(self) -> None:
        """'drag-and-dropper - <project>', or the folder when it is none."""
        project = getattr(self.session, "project", None)
        where = (project.name if project is not None and project.name
                 else self.session.project_dir.name)
        self.setWindowTitle(f"drag-and-dropper — {where}" if where
                            else "drag-and-dropper")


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
