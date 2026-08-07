"""
The kinds of plot a panel can draw.

A kind is three things: the core data structure it needs, the controls that
ask for its options, and a call that draws it into a Figure. The panel knows
nothing else about it, so a new plotter is added here and nowhere else::

    class BandsOptions(QWidget):
        def refresh(self, dataset): ...     # a run was chosen
        def values(self) -> dict: ...       # what the user asked for

    def draw_bands(figure, dataset, values):
        plot_bands(dataset.data, figure=figure, **values)

    PLOT_KINDS.append(PlotKind("bands", "Band structure", "electronic",
                               BandsOptions, draw_bands))

The drawing call is the library's own plotter, handed the panel's Figure; the
window never reimplements a plot.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from PyQt5.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QWidget,
)

from ..plotters import plot_thermo


@dataclass(frozen=True)
class PlotKind:
    key: str
    label: str                 # what the panel's menu shows
    structure: str             # core data structure it plots
    options: type              # QWidget with .refresh(dataset) and .values()
    draw: Callable             # (figure, dataset, values) -> None


class ThermoOptions(QWidget):
    """Which quantities of a run to plot, against what."""

    def __init__(self, parent=None):
        super().__init__(parent)

        self.quantities = QListWidget()
        self.quantities.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.quantities.setMaximumHeight(76)
        self.quantities.setToolTip(
            "One panel each; ctrl-click or shift-click for several"
        )
        self.x_axis = QComboBox()
        self.title = QLineEdit()
        self.title.setPlaceholderText("(the run is described by default)")

        # side by side rather than stacked: with four plots on screen every
        # row of controls is a row the plot does not get
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.addRow("x axis", self.x_axis)
        form.addRow("title", self.title)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Quantity"))
        layout.addWidget(self.quantities, 3)
        layout.addLayout(form, 2)

    def refresh(self, dataset) -> None:
        """
        Offer what this run actually printed, keeping the current choice.

        Choosing another run of the same code should not clear the panel, so
        selections that still exist in the new run are put back.
        """
        chosen = {item.text() for item in self.quantities.selectedItems()}
        previous_x = self.x_axis.currentText()

        names = list(dataset.data.available()) if dataset is not None else []

        self.quantities.clear()
        self.quantities.addItems(names)
        for row in range(self.quantities.count()):
            item = self.quantities.item(row)
            if item.text() in chosen:
                item.setSelected(True)
        if not self.quantities.selectedItems() and names:
            default = "potential" if "potential" in names else names[0]
            self.quantities.setCurrentRow(names.index(default))

        self.x_axis.clear()
        self.x_axis.addItems(names)
        wanted = previous_x if previous_x in names else (
            "time" if "time" in names else (names[0] if names else "")
        )
        if wanted:
            self.x_axis.setCurrentText(wanted)

    def values(self) -> dict:
        quantity = [item.text() for item in self.quantities.selectedItems()]
        if not quantity:
            raise ValueError("choose at least one quantity to plot")
        return {
            "quantity": quantity,
            "x": self.x_axis.currentText(),
            "title": self.title.text().strip() or None,
        }


def draw_thermo(figure, dataset, values) -> None:
    plot_thermo(values["quantity"], dataset.data, x=values["x"],
                title=values["title"], figure=figure)


PLOT_KINDS = [
    PlotKind(
        key="thermodynamics",
        label="Thermodynamic quantities",
        structure="thermodynamics",
        options=ThermoOptions,
        draw=draw_thermo,
    ),
]
