"""
Small widgets the tabs share.
"""
from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


class PathEdit(QLineEdit):
    """A line edit for a path that also takes a file dropped onto it."""

    def __init__(self, placeholder: str = "", parent=None):
        super().__init__(parent)
        self.setPlaceholderText(placeholder)
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event):  # noqa: N802 (Qt name)
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event):  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event):  # noqa: N802
        urls = event.mimeData().urls()
        if not urls:
            super().dropEvent(event)
            return
        self.setText(urls[0].toLocalFile())
        event.acceptProposedAction()


class PathRow(QWidget):
    """A labelled path field with a Browse button next to it."""

    picked = pyqtSignal(str)

    def __init__(
        self,
        label: str,
        placeholder: str = "",
        directory: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self.directory = directory
        self._start_dir = Path.cwd()

        self.label = QLabel(label)
        self.label.setMinimumWidth(130)
        self.edit = PathEdit(placeholder)
        self.edit.setAcceptDrops(True)
        button = QPushButton("Browse…")
        button.clicked.connect(self.browse)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.label)
        layout.addWidget(self.edit, 1)
        layout.addWidget(button)

    def browse(self) -> None:
        start = self.text() or str(self._start_dir)
        if self.directory:
            chosen = QFileDialog.getExistingDirectory(self, "Choose a folder", start)
        else:
            chosen, _ = QFileDialog.getOpenFileName(self, "Choose a file", start)
        if chosen:
            self.edit.setText(chosen)
            self.picked.emit(chosen)

    def set_start_dir(self, folder) -> None:
        """Where Browse opens, normally the project folder."""
        self._start_dir = Path(folder)

    def text(self) -> str:
        return self.edit.text().strip()

    def setText(self, text: str) -> None:  # noqa: N802 (mirrors QLineEdit)
        self.edit.setText(text)


class FolderChooser(QComboBox):
    """
    Which folder of a project to work in, when it is in more than one.

    A project is as many folders as its work is scattered over (see
    `d2d.projects`), and a window works in one of them at a time - the tree
    is rooted there, and that is where runs are looked for. This offers them
    and says nothing at all for a project with one folder or none: there is
    nothing to choose then, and an empty menu is worse than no menu.
    """

    chosen = pyqtSignal(object)            # the folder picked, a Path

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setToolTip("which folder of this project to work in")
        self.hide()
        self.currentIndexChanged.connect(self._on_chosen)

    def show_folders(self, project, working=None) -> None:
        """Offer this project's folders, with the one in use showing."""
        paths = list(project.paths) if project is not None else []
        self.setVisible(len(paths) > 1)
        if len(paths) < 2:
            return

        # rebuilt quietly: filling the menu is not somebody choosing from it
        self.blockSignals(True)
        self.clear()
        for index, path in enumerate(paths):
            self.addItem(f"{path}  (main)" if index == 0 else str(path),
                         str(path))
        found = self.findData(str(working)) if working else -1
        self.setCurrentIndex(max(found, 0))
        self.blockSignals(False)

    def _on_chosen(self, _index: int) -> None:
        folder = self.currentData()
        if folder:
            self.chosen.emit(Path(folder))


class Placeholder(QWidget):
    """A tab that is planned but not written yet."""

    def __init__(self, title: str, body: str, parent=None):
        super().__init__(parent)

        heading = QLabel(f"<h2>{title}</h2>")
        text = QLabel(body)
        text.setWordWrap(True)
        text.setTextFormat(Qt.RichText)
        text.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.addWidget(heading)
        layout.addWidget(text)
        layout.addStretch(1)
