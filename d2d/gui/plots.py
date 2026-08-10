"""
The kinds of plot a panel can draw.

A kind is four things: the core data structure it needs, what it draws on, the
controls that ask for its options, and the call that draws it. The panel knows
nothing else about it, so a new plotter is added here and nowhere else::

    class BandsOptions(QWidget):
        def refresh(self, dataset): ...     # a run was chosen
        def values(self) -> dict: ...       # what the user asked for

    def draw_bands(figure, dataset, values):
        plot_bands(dataset.data, figure=figure, **values)

    PLOT_KINDS.append(PlotKind("bands", "Band structure", "electronic",
                               BandsOptions, draw_bands))

The drawing call is the library's own plotter; the window never reimplements a
plot. What it is handed depends on what the plotter draws on:

    canvas="figure"  draw(figure, dataset, values) -> None, a matplotlib plot
    canvas="page"    draw(dataset, values) -> str, the HTML of a page, which
                     is what the 3D viewer of a structure produces
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from PyQt5.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..plotters import (
    plot_charges,
    plot_levels,
    plot_orbital,
    plot_thermo,
    view_molecule,
)
from ..plotters.charges import (
    CHARGES,
    LABELS,
    is_charge,
    is_electron_count,
    protons_from_text,
)
from ..plotters.molecule3d import STYLES


@dataclass(frozen=True)
class PlotKind:
    key: str
    label: str                 # what the panel's menu shows
    structure: str | tuple     # core data structure(s) it plots
    options: type              # QWidget with .refresh(dataset) and .values()
    draw: Callable             # what draws it, see above
    canvas: str = "figure"     # "figure" for matplotlib, "page" for HTML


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


BY_ELEMENT = "element (no scale)"
SAME_SIZE = "(all the same)"


class Molecule3DOptions(QWidget):
    """What paints the atoms of a 3D view, and how they are drawn."""

    def __init__(self, parent=None):
        super().__init__(parent)

        self.color_by = QComboBox()
        self.color_by.setToolTip(
            "the per-atom quantity the colour of an atom stands for; the "
            "charges of the structure by default"
        )
        self.color_by.currentTextChanged.connect(self._on_quantity_changed)

        # a Bader analysis counts electrons; the charge is what is left once
        # the protons are put back, and only the calculation knows how many
        self.protons = QLineEdit()
        self.protons.setPlaceholderText("(Z, or C=4 H=1 …)")
        self.protons.setToolTip(
            "What to take the electron count off, to make it a charge:\n"
            "  Z            every proton of the atom, for an all-electron "
            "calculation\n"
            "  C=4 H=1 S=6  the valence electrons each pseudopotential holds\n"
            "  6            the same number for every atom\n"
            "Empty plots the electron count itself."
        )
        self.size_by = QComboBox()
        self.size_by.setToolTip("draw the atoms larger where this is larger")

        self.colormap = QComboBox()
        self.colormap.addItems(["bwr_r", "bwr", "coolwarm", "seismic",
                                "viridis", "plasma", "gray"])
        self.colormap.setToolTip(
            "bwr_r is red where the value is negative, as charges are usually "
            "drawn; bwr is the other way round"
        )
        self.style = QComboBox()
        self.style.addItems(STYLES)

        self.vmin = QLineEdit()
        self.vmax = QLineEdit()
        for box in (self.vmin, self.vmax):
            box.setPlaceholderText("(auto)")
            box.setMaximumWidth(70)

        self.frame = QSpinBox()
        self.frame.setMaximumWidth(80)
        self.frame.setToolTip("which frame of the run to draw")

        self.cell = QCheckBox("cell")
        self.cell.setChecked(True)
        self.cell.setToolTip("draw the edges of the box, when there is one")

        scale = QHBoxLayout()
        scale.setContentsMargins(0, 0, 0, 0)
        scale.addWidget(self.vmin)
        scale.addWidget(QLabel("to"))
        scale.addWidget(self.vmax)
        scale.addWidget(self.cell)
        limits = QWidget()
        limits.setLayout(scale)

        left = QFormLayout()
        left.setContentsMargins(0, 0, 0, 0)
        left.addRow("colour by", self.color_by)
        left.addRow("size by", self.size_by)
        self.protons_row = QLabel("protons")
        left.addRow(self.protons_row, self.protons)

        right = QFormLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.addRow("colours", self.colormap)
        right.addRow("style", self.style)

        third = QFormLayout()
        third.setContentsMargins(0, 0, 0, 0)
        third.addRow("scale", limits)
        third.addRow("frame", self.frame)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(left, 3)
        layout.addLayout(right, 2)
        layout.addLayout(third, 2)

    def refresh(self, dataset) -> None:
        """
        Offer what this structure holds per atom, keeping the current choice.

        Nothing is expected of a structure: a .mol2 has its partial charges, a
        Bader analysis its electron counts, a plain .pdb neither, and it is
        then drawn by element like any molecular viewer.
        """
        quantities = _per_atom_quantities(dataset)
        charge = next((name for name in CHARGES if name in quantities), None)

        _refill(self.color_by, [BY_ELEMENT] + quantities, charge or BY_ELEMENT)
        _refill(self.size_by, [SAME_SIZE] + quantities, SAME_SIZE)

        frames = len(dataset.data) if _is_run(dataset) else 1
        self.frame.setEnabled(frames > 1)
        self.frame.setRange(0, max(frames - 1, 0))

        self._on_quantity_changed(self.color_by.currentText())

    def _on_quantity_changed(self, name: str) -> None:
        """
        Ask for the protons only where they mean something.

        They turn an electron count into a charge; against a quantity that is
        already one there is nothing to put back.
        """
        counts = is_electron_count(name)
        for widget in (self.protons, self.protons_row):
            widget.setVisible(counts)
        if not counts:
            self.protons.clear()

    def values(self) -> dict:
        color_by = self.color_by.currentText()
        size_by = self.size_by.currentText()
        return {
            "color_by": None if color_by == BY_ELEMENT else color_by,
            "size_by": None if size_by == SAME_SIZE else size_by,
            "protons": protons_from_text(self.protons.text()),
            "colormap": self.colormap.currentText(),
            "style": self.style.currentText(),
            "vmin": _number(self.vmin.text(), "the bottom of the scale"),
            "vmax": _number(self.vmax.text(), "the top of the scale"),
            "show_cell": self.cell.isChecked(),
            "frame": self.frame.value(),
        }


def draw_molecule(dataset, values) -> str:
    """
    The page showing this structure in 3D, drawn by the library's plotters.

    A charge goes through `plot_charges`, so that it is named and given its
    unit in the legend the way it is from a script; anything else is the same
    viewer told which quantity to paint the atoms with.
    """
    values = dict(values)
    quantity = values.pop("color_by")
    protons = values.pop("protons", None)

    if is_charge(quantity):
        return plot_charges(dataset.data, charge=quantity, protons=protons,
                            show=False, **values)
    return view_molecule(dataset.data, quantity, show=False,
                         label=LABELS.get(quantity, quantity), **values)


def _per_atom_quantities(dataset) -> list[str]:
    """The per-atom numbers of a run, which is what a colour can stand for."""
    if dataset is None:
        return []
    structure = dataset.data[0] if _is_run(dataset) else dataset.data
    arrays = getattr(structure, "arrays", {})
    return sorted(name for name, values in arrays.items()
                  if getattr(values, "dtype", None) is not None
                  and values.dtype.kind in "fiub")


def _is_run(dataset) -> bool:
    """Whether this dataset is a trajectory, so one of its frames is drawn."""
    return hasattr(dataset.data, "frames")


def _refill(combo: QComboBox, names: list[str], default: str) -> None:
    """Offer `names`, keeping what is chosen when it is still one of them."""
    wanted = combo.currentText()
    combo.blockSignals(True)
    combo.clear()
    combo.addItems(names)
    combo.setCurrentText(wanted if wanted in names else default)
    combo.blockSignals(False)


def _number(text: str, what: str):
    """A number typed in a box, None when the box is empty."""
    text = text.strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"{what} is a number, not {text!r}") from None


class OrbitalPicker(QWidget):
    """
    Which orbital, and which spin channel: what both orbital plots start from.

    The orbital is stepped through with a spin box rather than typed, because
    that is what looking at orbitals is: HOMO, the one below, the one below
    that. The label beside it says where one is.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.orbitals = None

        self.mo = QSpinBox()
        self.mo.setMaximumWidth(90)
        self.mo.setToolTip("the orbital to show, counting from 0")
        self.mo.valueChanged.connect(self._on_mo_changed)

        self.where = QLabel()
        self.where.setMinimumWidth(120)
        self.where.setStyleSheet("color:#555")

        self.spin = QComboBox()
        self.spin.setMaximumWidth(70)
        self.spin.setToolTip("spin channel; an open-shell run has two")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.mo)
        layout.addWidget(self.where, 1)
        layout.addWidget(self.spin)

    def refresh(self, dataset) -> None:
        """
        Offer this calculation's orbitals, starting on the HOMO.

        Starting there is the whole point: the frontier is what one looks at.
        An orbital already chosen is kept, so that stepping through a run and
        then coming back to it finds the same one - but only if there was a
        run before, since an untouched spin box holds a 0 that means nothing.
        """
        before, self.orbitals = self.orbitals, getattr(dataset, "data", None)
        if self.orbitals is None:
            self.mo.setRange(0, 0)
            self.where.clear()
            return

        last = max(self.orbitals.n_mo - 1, 0)
        chosen = self.mo.value() if before is not None else None
        if chosen is None or chosen > last:
            chosen = self.orbitals.homo(0) or 0

        self.mo.blockSignals(True)
        self.mo.setRange(0, last)
        self.mo.setValue(chosen)
        self.mo.blockSignals(False)

        names = ["α", "β"][:self.orbitals.n_spin] or ["α"]
        wanted = self.spin.currentText()
        self.spin.blockSignals(True)
        self.spin.clear()
        self.spin.addItems(names)
        self.spin.setCurrentText(wanted if wanted in names else names[0])
        self.spin.blockSignals(False)
        self.spin.setEnabled(len(names) > 1)

        self._on_mo_changed(self.mo.value())

    def values(self) -> dict:
        return {"mo": self.mo.value(), "spin": self.spin.currentIndex()}

    def _on_mo_changed(self, index: int) -> None:
        """Say where this orbital is: 'HOMO-1, -11.83 eV, 2.00 e'."""
        if self.orbitals is None:
            return
        spin = max(self.spin.currentIndex(), 0)
        parts = [self.orbitals.label(index, spin).split("(")[-1].rstrip(")")]

        energy = self.orbitals.energy(index, spin)
        if energy is not None:
            parts.append(f"{energy:.2f} eV")
        occupation = self.orbitals.occupation(index, spin)
        if occupation is not None:
            parts.append(f"{occupation:.2f} e")
        self.where.setText(", ".join(part for part in parts if part))


class Orbital3DOptions(QWidget):
    """Which orbital to draw in 3D, and how."""

    def __init__(self, parent=None):
        super().__init__(parent)

        self.picker = OrbitalPicker()

        self.colormap = QComboBox()
        self.colormap.addItems(["weight", "viridis", "plasma", "gray"])
        self.colormap.setToolTip(
            "weight: grey where the orbital is not, red where it is"
        )
        self.style = QComboBox()
        self.style.addItems(STYLES)

        self.size = QCheckBox("size by weight")
        self.size.setChecked(True)
        self.size.setToolTip(
            "draw the atoms carrying the orbital larger, which is what makes "
            "it readable in a big system"
        )
        self.cell = QCheckBox("cell")
        self.cell.setToolTip("draw the edges of the box, when there is one")

        left = QFormLayout()
        left.setContentsMargins(0, 0, 0, 0)
        left.addRow("orbital", self.picker)

        right = QFormLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.addRow("colours", self.colormap)
        right.addRow("style", self.style)

        boxes = QVBoxLayout()
        boxes.setContentsMargins(0, 0, 0, 0)
        boxes.addWidget(self.size)
        boxes.addWidget(self.cell)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(left, 3)
        layout.addLayout(right, 2)
        layout.addLayout(boxes, 1)

    def refresh(self, dataset) -> None:
        self.picker.refresh(dataset)

    def values(self) -> dict:
        return dict(
            self.picker.values(),
            colormap=self.colormap.currentText(),
            style=self.style.currentText(),
            size_by_weight=self.size.isChecked(),
            show_cell=self.cell.isChecked(),
        )


class OrbitalLevelsOptions(QWidget):
    """How much of the level diagram to show, and what to mark on it."""

    def __init__(self, parent=None):
        super().__init__(parent)

        self.picker = OrbitalPicker()
        self.picker.setToolTip("the orbital marked in red on the diagram")

        self.window = QSpinBox()
        self.window.setRange(0, 100000)
        self.window.setValue(20)
        self.window.setMaximumWidth(90)
        self.window.setToolTip(
            "how many orbitals either side of the frontier to draw; 0 draws "
            "every one of them"
        )

        self.both = QCheckBox("both spins")
        self.both.setChecked(True)
        self.both.setToolTip("draw a column per spin channel, when there are two")

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.addRow("mark", self.picker)

        side = QFormLayout()
        side.setContentsMargins(0, 0, 0, 0)
        side.addRow("frontier ±", self.window)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(form, 3)
        layout.addLayout(side, 1)
        layout.addWidget(self.both)

    def refresh(self, dataset) -> None:
        self.picker.refresh(dataset)
        self.both.setEnabled(
            dataset is not None and getattr(dataset.data, "n_spin", 1) > 1
        )

    def values(self) -> dict:
        chosen = self.picker.values()
        return {
            "mo": chosen["mo"],
            "spin": None if self.both.isChecked() else chosen["spin"],
            "window": self.window.value() or None,
        }


def draw_orbital(dataset, values) -> str:
    values = dict(values)
    return plot_orbital(dataset.data, mo=values.pop("mo"), show=False, **values)


def draw_levels(figure, dataset, values) -> None:
    plot_levels(dataset.data, figure=figure, **values)


PLOT_KINDS = [
    PlotKind(
        key="thermodynamics",
        label="Thermodynamic quantities",
        structure="thermodynamics",
        options=ThermoOptions,
        draw=draw_thermo,
    ),
    PlotKind(
        key="molecule3d",
        label="Structure in 3D (charges)",
        structure=("structure", "trajectory"),
        options=Molecule3DOptions,
        draw=draw_molecule,
        canvas="page",
    ),
    PlotKind(
        key="orbital3d",
        label="Orbitals in 3D",
        structure="atomic_orbitals",
        options=Orbital3DOptions,
        draw=draw_orbital,
        canvas="page",
    ),
    PlotKind(
        key="orbital_levels",
        label="Orbital levels",
        structure="atomic_orbitals",
        options=OrbitalLevelsOptions,
        draw=draw_levels,
    ),
]
