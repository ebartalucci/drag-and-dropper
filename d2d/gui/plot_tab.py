"""
Plot tab: up to four panels, each one a run, a kind of plot and its options.

A panel draws with the library's own plotter and saves what was drawn in
whatever format is asked for. What it draws on depends on the kind of plot: a
matplotlib Figure for a curve, a page for the 3D view of a structure, which
3Dmol.js draws (see plots.PlotKind and web.PageView). Both live in the panel
at once and the one the kind asks for is shown, so switching kind and back
finds the plot that was there.

Panels are built once and hidden rather than destroyed, for the same reason.
"""
from __future__ import annotations

from pathlib import Path

from matplotlib.figure import Figure

try:  # matplotlib >= 3.5
    from matplotlib.backends.backend_qtagg import (
        FigureCanvasQTAgg as FigureCanvas,
        NavigationToolbar2QT as NavigationToolbar,
    )
except ImportError:  # older matplotlib
    from matplotlib.backends.backend_qt5agg import (
        FigureCanvasQTAgg as FigureCanvas,
        NavigationToolbar2QT as NavigationToolbar,
    )

from PyQt5.QtCore import QSize
from PyQt5.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from . import web
from .plots import PLOT_KINDS
from .session import Session

MAX_PANELS = 4
FORMATS = {
    "PNG (*.png)": ".png",
    "PDF (*.pdf)": ".pdf",
    "SVG (*.svg)": ".svg",
    "EPS (*.eps)": ".eps",
}
# a page is saved as itself, and as a picture of what is on screen
PAGE_FORMATS = {
    "Web page (*.html)": ".html",
    "PNG (*.png)": ".png",
}


class PlotPanel(QGroupBox):
    """One plot: what to draw it from, what to draw, and where to save it."""

    def __init__(self, session: Session, index: int, parent=None):
        super().__init__(f"Plot {index + 1}", parent)
        self.session = session

        self.dataset = QComboBox()
        self.dataset.currentTextChanged.connect(self._on_dataset_changed)

        self.kind = QComboBox()
        for kind in PLOT_KINDS:
            self.kind.addItem(kind.label, kind.key)
        self.kind.currentIndexChanged.connect(self._on_kind_changed)

        # one options widget per kind, kept alive so switching kind and back
        # finds the same choices
        self.options = QStackedWidget()
        self._options = {}
        for kind in PLOT_KINDS:
            widget = kind.options()
            self._options[kind.key] = widget
            self.options.addWidget(widget)

        self.figure = Figure(figsize=(5, 3.5), tight_layout=True)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setMinimumHeight(120)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.toolbar = NavigationToolbar(self.canvas, self)
        self.toolbar.setIconSize(QSize(18, 18))

        # the two things a plot can be drawn on; the kind picks one
        self.page = web.PageView(f"plot{index + 1}")
        self.page.setMinimumHeight(120)
        self.page.message.connect(session.message)
        self.view = QStackedWidget()
        self.view.addWidget(self.canvas)
        self.view.addWidget(self.page)

        draw = QPushButton("Plot")
        draw.clicked.connect(self.plot)
        save = QPushButton("Save…")
        save.clicked.connect(self.save)
        clear = QPushButton("Clear")
        clear.clicked.connect(self.clear)

        self.browser = QPushButton("Open in browser")
        self.browser.setToolTip(
            "show this page in a browser, where it can be turned and zoomed "
            "in a window of its own"
        )
        self.browser.clicked.connect(self.open_in_browser)

        self.dpi = QSpinBox()
        self.dpi.setRange(50, 1200)
        self.dpi.setValue(300)
        self.dpi.setMaximumWidth(70)
        self.dpi.setToolTip("resolution of the saved file")

        # the options fold away, for when four plots share the window
        self.fold = QToolButton()
        self.fold.setText("Options")
        self.fold.setCheckable(True)
        self.fold.setChecked(True)
        self.fold.setToolTip("show or hide the controls of this plot")
        self.fold.toggled.connect(self.options.setVisible)

        top = QHBoxLayout()
        top.addWidget(QLabel("Run"))
        top.addWidget(self.dataset, 3)
        top.addWidget(self.kind, 3)
        top.addWidget(self.fold)

        self.dpi_label = QLabel("dpi")

        buttons = QHBoxLayout()
        buttons.addWidget(draw)
        buttons.addWidget(clear)
        buttons.addWidget(self.toolbar)
        buttons.addWidget(self.browser)
        buttons.addStretch(1)
        buttons.addWidget(self.dpi_label)
        buttons.addWidget(self.dpi)
        buttons.addWidget(save)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(4)
        layout.addLayout(top)
        layout.addWidget(self.options)
        layout.addLayout(buttons)
        layout.addWidget(self.view, 1)

        session.datasets_changed.connect(self.refresh_datasets)
        # shows the controls and the canvas of the kind on the menu, and the
        # runs it can be drawn from
        self._on_kind_changed(self.kind.currentIndex())

    # ---------------------------------------------------------------- state

    @property
    def current_kind(self):
        key = self.kind.currentData()
        return next(kind for kind in PLOT_KINDS if kind.key == key)

    def current_dataset(self):
        return self.session.datasets.get(self.dataset.currentText())

    def refresh_datasets(self) -> None:
        """Offer the runs this kind of plot can be drawn from."""
        wanted = self.dataset.currentText()
        names = [d.name for d in self.session.of_structure(self.current_kind.structure)]

        self.dataset.blockSignals(True)
        self.dataset.clear()
        self.dataset.addItems(names)
        if wanted in names:
            self.dataset.setCurrentText(wanted)
        self.dataset.blockSignals(False)

        if self.dataset.currentText() != wanted or wanted not in names:
            self._on_dataset_changed(self.dataset.currentText())

    def _on_dataset_changed(self, _name: str) -> None:
        self.options.currentWidget().refresh(self.current_dataset())

    def _on_kind_changed(self, _index: int) -> None:
        """Show the controls of this kind of plot, and what it draws on."""
        kind = self.current_kind
        self.options.setCurrentWidget(self._options[kind.key])

        page = kind.canvas == "page"
        self.view.setCurrentWidget(self.page if page else self.canvas)
        self.toolbar.setVisible(not page)   # panning a figure, not a page
        self.browser.setVisible(page)
        for widget in (self.dpi, self.dpi_label):
            widget.setVisible(not page)

        self.refresh_datasets()
        # the controls of this kind have not seen the run yet: refresh_datasets
        # only says so when the list of runs changed, and switching kind does
        # not change it
        self.options.currentWidget().refresh(self.current_dataset())

    # --------------------------------------------------------------- doing

    def plot(self) -> None:
        dataset = self.current_dataset()
        if dataset is None:
            QMessageBox.information(
                self, "Nothing to plot",
                "Load a run in the Project tab first.",
            )
            return
        kind = self.current_kind
        shown_here = True
        try:
            values = self.options.currentWidget().values()
            if kind.canvas == "page":
                shown_here = self.page.show_html(kind.draw(dataset, values))
            else:
                kind.draw(self.figure, dataset, values)
                self.canvas.draw_idle()
        except (KeyError, LookupError, OSError, TypeError, ValueError) as error:
            QMessageBox.critical(
                self, "Could not plot this",
                error.args[0] if error.args else str(error),
            )
            return

        if not shown_here:
            # the panel says why; the plot itself is there, so show it where
            # it can be seen rather than leave a note and nothing else
            self.page.open_in_browser()
            self.session.message.emit(
                f"{self.title()}: {dataset.name} — opened in your browser"
            )
            return
        self.session.message.emit(f"{self.title()}: {dataset.name}")

    def clear(self) -> None:
        self.figure.clear()
        self.canvas.draw_idle()
        self.page.clear()

    def open_in_browser(self) -> None:
        if not self.page.open_in_browser():
            QMessageBox.information(
                self, "Nothing to show", "Draw the plot first."
            )

    def save(self) -> None:
        if self.current_kind.canvas == "page":
            self._save_page()
        else:
            self._save_figure()

    def _save_figure(self) -> None:
        if not self.figure.get_axes():
            QMessageBox.information(
                self, "Nothing to save", "Draw the plot first."
            )
            return

        path, chosen = self._where("plot.png", FORMATS)
        if path is None:
            return

        try:
            self.figure.savefig(path, dpi=self.dpi.value(), bbox_inches="tight")
        except (OSError, ValueError) as error:
            QMessageBox.critical(self, "Could not save this", str(error))
            return
        self.session.message.emit(f"saved → {path}")

    def _save_page(self) -> None:
        """
        Write the page out, or a picture of what it shows.

        The page itself is the thing to keep: it can still be turned, zoomed
        and hovered wherever it is opened. A '.png' is the view as it stands,
        which the page has to be asked for, and which it answers in its own
        time - `PageView` says so when it lands.
        """
        if self.page.html is None:
            QMessageBox.information(
                self, "Nothing to save", "Draw the plot first."
            )
            return

        path, chosen = self._where("view.html", PAGE_FORMATS)
        if path is None:
            return

        if path.suffix.lower() == ".png":
            if not self.page.save_png(path):
                QMessageBox.information(
                    self, "Nothing to draw a picture of",
                    "This page is not shown in the window; open it in a "
                    "browser and use its own 'png' button, or save it as a "
                    "page.",
                )
            return                          # the page says when it is written

        try:
            path.write_text(self.page.html, encoding="utf-8")
        except OSError as error:
            QMessageBox.critical(self, "Could not save this", str(error))
            return
        self.session.message.emit(f"saved → {path}")

    def _where(self, default: str, formats: dict):
        """Ask where to save, with the suffix filled in when none is typed."""
        dataset = self.current_dataset()
        name = f"{dataset.name}{Path(default).suffix}" if dataset else default
        path, chosen = QFileDialog.getSaveFileName(
            self, "Save the plot", str(self.session.project_dir / name),
            ";;".join(formats),
        )
        if not path:
            return None, None

        path = Path(path)
        if not path.suffix:
            path = path.with_suffix(formats.get(chosen, next(iter(formats.values()))))
        return path, chosen


class PlotTab(QWidget):
    def __init__(self, session: Session, parent=None):
        super().__init__(parent)
        self.session = session

        # all four exist from the start; the grid shows the first `count`
        self.panels = [PlotPanel(session, i) for i in range(MAX_PANELS)]
        self.count = 1

        self.add = QPushButton("Add plot")
        self.add.clicked.connect(lambda: self.set_count(self.count + 1))
        self.remove = QPushButton("Remove plot")
        self.remove.clicked.connect(lambda: self.set_count(self.count - 1))
        self.status = QLabel()

        bar = QHBoxLayout()
        bar.addWidget(self.add)
        bar.addWidget(self.remove)
        bar.addWidget(self.status)
        bar.addStretch(1)

        self.grid = QGridLayout()
        layout = QVBoxLayout(self)
        layout.addLayout(bar)
        layout.addLayout(self.grid, 1)

        self._relayout()

    def set_count(self, count: int) -> None:
        count = max(1, min(MAX_PANELS, count))
        if count != self.count:
            self.count = count
            self._relayout()

    def _relayout(self) -> None:
        """
        Split the window between the panels shown.

        Panels are taken out of the grid, never deleted: a panel put back is
        the one that was there, plot and all.
        """
        while self.grid.count():
            self.grid.takeAt(0)

        for index, panel in enumerate(self.panels):
            panel.setVisible(index < self.count)
            # room is tight once the window is split in four, so the controls
            # fold away; the button on each panel brings them back
            panel.fold.setChecked(self.count <= 2)

        for index in range(self.count):
            row, column = divmod(index, 2)
            span = 2 if (self.count == 1 or (self.count == 3 and index == 2)) else 1
            self.grid.addWidget(self.panels[index], row, column, 1, span)

        self.add.setEnabled(self.count < MAX_PANELS)
        self.remove.setEnabled(self.count > 1)
        self.status.setText(f"{self.count} of {MAX_PANELS} plots")
