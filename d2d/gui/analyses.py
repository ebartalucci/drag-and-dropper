"""
What a panel of the Analysis tab can do: one entry per plot and per workflow.

An analysis is what it needs, what it asks for, and the call that does it. The
panel knows nothing else about it, so a plotter or a workflow added to the
library is added here and nowhere else::

    ANALYSES.append(Analysis(
        key="bands", label="Band structure", structures=("electronic",),
        processing=None, plotting=BandsOptions, run=draw_bands,
    ))

Its controls come in two rows, and which row a control belongs to is the
question it answers:

    processing   what the numbers are worked out from - the frame to draw, the
                 range an average is taken over, how many snapshots to pick
    plotting     what the drawing looks like once they are - the axes, the
                 colours, the title

The panel puts the processing row above the plotting row and the plotting row
directly above the picture, so that the closer a control is to the picture the
less it changes what is in it.

Doing one is `run(figure, runs, values)`, where `runs` is one loaded run per
core data structure the analysis asked for and `values` is both rows of
controls together. It draws into the figure it is handed, or gives back the
HTML of a page, and says what it found:

    canvas="figure"   draws into `figure`, an Outcome with no html
    canvas="page"     draws nothing, an Outcome whose html is the page

The drawing itself is always the library's own plotter or workflow; nothing
here reimplements one.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QSlider,
    QSpinBox,
    QWidget,
)

from ..analysers.rashba import rashba_split
from ..analysers.spin_texture import spin_texture
from ..analysers.alignment import align, plane_minima, reference
from ..plotters import (
    build_alignment_figure,
    build_bandstructure_figure,
    build_dos_figure,
    build_spin_texture_figure,
    overlay_rashba_fit,
    build_potential_figure,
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
from ..plotters.alignment import ORIGINS
from ..plotters.molecule3d import STYLES, render_side_plot
from ..workflows import average_volume_snapshots, check_equilibration


@dataclass
class Outcome:
    """What came of running an analysis."""

    html: str | None = None      # the page, when it draws one
    summary: str = ""            # what it found, in words
    save: Callable | None = None # writes what it made, when it makes anything


@dataclass(frozen=True)
class Analysis:
    """
    One thing a panel can do to a run.

    `structures` is one slot per run it wants, main first: 'thermodynamics'
    for a slot that takes exactly that, ('structure', 'trajectory') for one
    that takes either - a 3D view draws a Structure and just as well one frame
    of a Trajectory. A slot named in `optional` may be left empty.

    A slot is called after the structure it takes, which is enough until two
    of them take the same one - a band alignment wants two potentials, and
    neither the menus nor the drawing call can tell them apart by kind. Then
    `names` gives each slot a name of its own, and that is what it is called
    on screen, in `optional`, and as its key in `runs`.
    """

    key: str
    label: str                   # what the panel's menu shows
    structures: tuple            # a slot per run it needs, main first
    run: Callable                # (figure, runs, values) -> Outcome
    optional: tuple = ()         # of those slots, the ones it can do without
    names: tuple = ()            # what each slot is called, when its kind will not do
    processing: type | None = None   # QWidget: refresh(dataset), values()
    plotting: type | None = None
    canvas: str = "figure"       # "figure" for matplotlib, "page" for HTML

    @property
    def structure(self) -> str:
        """The main data structure, for whatever wants only one."""
        return takes(self.structures[0])[0]

    def needs(self, structure: str) -> bool:
        """Whether a run of this kind is one this analysis could use."""
        return any(structure in takes(slot) for slot in self.structures)

    def name_of(self, index: int) -> str:
        """What one slot is called on screen: its own name, or its kind."""
        if index < len(self.names):
            return self.names[index]
        return slot_name(self.structures[index])

    def slot_key(self, index: int, structure: str) -> str:
        """
        What the run in one slot is called in `runs`.

        The structure it turned out to be, which is what an analysis taking
        either a structure or a trajectory looks at - unless the slots were
        given names, which is the case that structure alone cannot serve.
        """
        return self.names[index] if index < len(self.names) else structure


def takes(slot) -> tuple:
    """The core data structures one slot accepts."""
    return (slot,) if isinstance(slot, str) else tuple(slot)


def slot_name(slot) -> str:
    """What a slot is called on screen: 'trajectory', 'structure/trajectory'."""
    return "/".join(takes(slot))


# --- controls the analyses share -------------------------------------------


class Options(QWidget):
    """
    A row of controls: what is asked of the user, laid out side by side.

    Side by side rather than stacked, because with four panels on screen every
    row of controls is a row the picture does not get.
    """

    def refresh(self, dataset) -> None:
        """A run was chosen: offer what it actually holds."""

    def refresh_slots(self, datasets: list) -> None:
        """
        The run in every slot, for the controls whose choices come from more
        than the main one - the snapshots offer the quantities the
        thermodynamics beside the trajectory carries. Everything else looks at
        the main run alone, which is what `refresh` is handed.
        """
        self.refresh(datasets[0] if datasets else None)

    def values(self) -> dict:
        """What was asked for, as the drawing call takes it."""
        return {}


class NoOptions(Options):
    """An analysis with nothing to ask on this row."""


class FigureOptions(Options):
    """The two things every matplotlib plot here can be told: title and bins."""

    def __init__(self, bins: bool = True, parent=None):
        super().__init__(parent)

        self.title = QLineEdit()
        self.title.setPlaceholderText("(the run is described by default)")

        self.bins = QSpinBox()
        self.bins.setRange(5, 500)
        self.bins.setValue(40)
        self.bins.setMaximumWidth(70)
        self.bins.setToolTip("how many bars the distribution is drawn with")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("title"))
        layout.addWidget(self.title, 1)
        if bins:
            layout.addWidget(QLabel("bins"))
            layout.addWidget(self.bins)

    def values(self) -> dict:
        return {"title": self.title.text().strip() or None,
                "bins": self.bins.value()}


class RangeRow(QWidget):
    """
    The stretch of a run an average is taken over: from where, to where.

    Both are typed rather than picked, because all three ways of saying it are
    useful and none of them is a slider: 'auto' lets the analyser find where
    the run settled, a fraction (0.2) is a fifth of the run, and a whole
    number is a frame. Empty is the whole of it.
    """

    def __init__(self, parent=None):
        super().__init__(parent)

        self.first = QLineEdit("auto")
        self.first.setMaximumWidth(80)
        self.first.setToolTip(
            "where the average starts: 'auto' finds where the run settled, "
            "0.2 drops the first fifth, 500 starts at frame 500"
        )
        self.last = QLineEdit()
        self.last.setMaximumWidth(80)
        self.last.setPlaceholderText("end")
        self.last.setToolTip(
            "where the average stops: empty is the end of the run, 0.8 stops "
            "four fifths of the way in, 500 stops at frame 500, -100 stops "
            "100 frames before the end"
        )

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self.first)
        layout.addWidget(QLabel("to"))
        layout.addWidget(self.last)

    def values(self) -> dict:
        return {"cut": _range_end(self.first.text(), "auto", "the start"),
                "end": _range_end(self.last.text(), None, "the end")}


def _range_end(text: str, empty, what: str):
    """One end of a range, as the analysers read it."""
    text = text.strip()
    if not text:
        return empty
    if text.lower() == "auto":
        return "auto"
    try:
        return float(text) if "." in text else int(text)
    except ValueError:
        raise ValueError(
            f"{what} of the range is 'auto', a fraction like 0.2, or a frame "
            f"number - not {text!r}"
        ) from None


class QuantityChoice(Options):
    """Which of the quantities a run holds to look at, and against what."""

    def __init__(self, x_axis: bool = True, default="potential", parent=None):
        super().__init__(parent)
        self._default = (default,) if isinstance(default, str) else tuple(default)

        self.quantities = QListWidget()
        self.quantities.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.quantities.setMaximumHeight(76)
        self.quantities.setMinimumWidth(130)
        self.quantities.setToolTip(
            "One panel each; ctrl-click or shift-click for several"
        )
        self.x_axis = QComboBox()

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Quantity"))
        layout.addWidget(self.quantities, 3)
        if x_axis:
            layout.addWidget(QLabel("x axis"))
            layout.addWidget(self.x_axis, 2)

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
            wanted = [name for name in self._default if name in names] \
                or names[:1]
            for name in wanted:
                self.quantities.item(names.index(name)).setSelected(True)

        self.x_axis.clear()
        self.x_axis.addItems(names)
        wanted = previous_x if previous_x in names else (
            "time" if "time" in names else (names[0] if names else "")
        )
        if wanted:
            self.x_axis.setCurrentText(wanted)

    def chosen(self) -> list[str]:
        quantity = [item.text() for item in self.quantities.selectedItems()]
        if not quantity:
            raise ValueError("choose at least one quantity to plot")
        return quantity

    def values(self) -> dict:
        return {"quantity": self.chosen(), "x": self.x_axis.currentText()}


# --- thermodynamics --------------------------------------------------------


class ThermoPlotting(QuantityChoice):
    """Which quantities of a run to plot, against what, under what heading."""

    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.title = QLineEdit()
        self.title.setPlaceholderText("(the run is described by default)")
        self.layout().addWidget(QLabel("title"))
        self.layout().addWidget(self.title, 2)

    def values(self) -> dict:
        return dict(super().values(),
                    title=self.title.text().strip() or None)


def draw_thermo(figure, runs, values) -> Outcome:
    plot_thermo(values["quantity"], runs["thermodynamics"].data,
                x=values["x"], title=values["title"], figure=figure)
    return Outcome()


# --- a structure in 3D -----------------------------------------------------

BY_ELEMENT = "element (no scale)"
SAME_SIZE = "(all the same)"


class FrameChoice(Options):
    """Which frame of a run to look at."""

    def __init__(self, parent=None):
        super().__init__(parent)

        self.frame = QSpinBox()
        self.frame.setMaximumWidth(90)
        self.frame.setToolTip("which frame of the run to draw")
        self.count = QLabel()
        self.count.setStyleSheet("color:#555")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("frame"))
        layout.addWidget(self.frame)
        layout.addWidget(self.count, 1)

    def refresh(self, dataset) -> None:
        frames = len(dataset.data) if _is_run(dataset) else 1
        self.frame.setEnabled(frames > 1)
        self.frame.setRange(0, max(frames - 1, 0))
        self.count.setText(f"of {frames}" if frames > 1 else "(one structure)")

    def values(self) -> dict:
        return {"frame": self.frame.value()}


class Molecule3DPlotting(Options):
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

        self.cell = QCheckBox("cell")
        self.cell.setChecked(True)
        self.cell.setToolTip("draw the edges of the box, when there is one")

        # the panel beside a trajectory: a per-frame quantity with a marker
        # riding the frame being shown
        self.side_plot = QComboBox()
        self.side_plot.addItems(["none", "average volume",
                                 "thermodynamic quantity", "equilibration"])
        self.side_plot.setToolTip(
            "a plot beside the trajectory, with a red marker on the frame being "
            "shown; volume comes from the trajectory, the others from a "
            "thermodynamics run loaded in the second slot"
        )
        self.side_plot.currentTextChanged.connect(self._on_side_plot_changed)
        self.side_quantity = QComboBox()
        self.side_quantity.setEditable(True)
        self.side_quantity.addItems(["potential", "kinetic", "temperature",
                                     "pressure", "conserved", "total_energy"])
        self.side_quantity.setToolTip("which thermodynamic quantity the side plot follows")

        scale = QHBoxLayout()
        scale.setContentsMargins(0, 0, 0, 0)
        scale.addWidget(self.vmin)
        scale.addWidget(QLabel("to"))
        scale.addWidget(self.vmax)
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
        right.addRow("scale", limits)
        right.addRow("side plot", self.side_plot)
        self.side_quantity_row = QLabel("quantity")
        right.addRow(self.side_quantity_row, self.side_quantity)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(left, 3)
        layout.addLayout(right, 2)
        layout.addWidget(self.cell)

        self._on_side_plot_changed(self.side_plot.currentText())

    def _on_side_plot_changed(self, choice: str) -> None:
        """The quantity only means something for the thermodynamics-based plots."""
        needs_quantity = choice in ("thermodynamic quantity", "equilibration")
        for widget in (self.side_quantity, self.side_quantity_row):
            widget.setVisible(needs_quantity)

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
            "side_plot": _SIDE_PLOTS[self.side_plot.currentText()],
            "side_quantity": self.side_quantity.currentText().strip() or None,
        }


# the panel's menu label -> what draw_molecule builds its per-frame series from
_SIDE_PLOTS = {
    "none": None,
    "average volume": "volume",
    "thermodynamic quantity": "thermodynamics",
    "equilibration": "equilibration",
}


def draw_molecule(figure, runs, values) -> Outcome:
    """
    The page showing this structure in 3D, drawn by the library's plotters.

    A charge goes through `plot_charges`, so that it is named and given its
    unit in the legend the way it is from a script; anything else is the same
    viewer told which quantity to paint the atoms with.
    """
    dataset = runs.get("structure") or runs.get("trajectory")
    values = dict(values)
    quantity = values.pop("color_by")
    protons = values.pop("protons", None)
    side_kind = values.pop("side_plot", None)         # the choice, not the image
    side_quantity = values.pop("side_quantity", None)

    # a trajectory animates; molecule_html ignores this for a single structure
    values["animate"] = True
    if side_kind is not None and _is_run(dataset):
        import numpy as np

        y, label = _side_series(side_kind, runs, dataset, side_quantity)
        # one marker per frame: hold the last value if the series is shorter than
        # the run (e.g. a thermodynamics file with fewer rows), trim if longer
        n = len(dataset.data)
        y = np.asarray(y, dtype=float).ravel()
        if y.size == 0:
            raise ValueError(f"the {side_kind} side plot has no values to draw")
        y = y[:n] if y.size >= n else np.concatenate(
            [y, np.full(n - y.size, y[-1])]
        )
        image, markers = render_side_plot(y, label)
        values["side_plot"] = image
        values["side_markers"] = markers

    if is_charge(quantity):
        return Outcome(html=plot_charges(dataset.data, charge=quantity,
                                         protons=protons, show=False, **values))
    return Outcome(html=view_molecule(dataset.data, quantity, show=False,
                                      label=LABELS.get(quantity, quantity),
                                      **values))


def _side_series(kind, runs, dataset, quantity):
    """The per-frame quantity the side plot follows, and how it is labelled."""
    import numpy as np

    if kind == "volume":
        from ..analysers.volume import frame_volumes
        return np.asarray(frame_volumes(dataset.data), dtype=float), "volume (Å³)"

    thermo = runs.get("thermodynamics")
    if thermo is None:
        raise ValueError(
            f"load a thermodynamics run in the second slot to plot {kind}"
        )
    values = np.asarray(thermo.data.get(quantity), dtype=float)
    if kind == "equilibration":
        running = np.cumsum(values) / np.arange(1, len(values) + 1)
        return running, f"⟨{quantity}⟩ running mean"
    return values, quantity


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
    return dataset is not None and hasattr(dataset.data, "frames")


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


# --- orbitals --------------------------------------------------------------


class OrbitalPicker(Options):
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
        layout.addWidget(QLabel("orbital"))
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


class Orbital3DPlotting(Options):
    """How an orbital is drawn, once it has been chosen."""

    def __init__(self, parent=None):
        super().__init__(parent)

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

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("colours"))
        layout.addWidget(self.colormap, 1)
        layout.addWidget(QLabel("style"))
        layout.addWidget(self.style, 1)
        layout.addWidget(self.size)
        layout.addWidget(self.cell)

    def values(self) -> dict:
        return {
            "colormap": self.colormap.currentText(),
            "style": self.style.currentText(),
            "size_by_weight": self.size.isChecked(),
            "show_cell": self.cell.isChecked(),
        }


class OrbitalLevelsPlotting(Options):
    """How much of the level diagram to show."""

    def __init__(self, parent=None):
        super().__init__(parent)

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

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("frontier ±"))
        layout.addWidget(self.window)
        layout.addWidget(self.both)
        layout.addStretch(1)

    def refresh(self, dataset) -> None:
        self.both.setEnabled(
            dataset is not None and getattr(dataset.data, "n_spin", 1) > 1
        )

    def values(self) -> dict:
        return {"window": self.window.value() or None,
                "both": self.both.isChecked()}


def draw_orbital(figure, runs, values) -> Outcome:
    values = dict(values)
    dataset = runs["atomic_orbitals"]
    return Outcome(html=plot_orbital(dataset.data, mo=values.pop("mo"),
                                     show=False, **values))


def draw_levels(figure, runs, values) -> Outcome:
    plot_levels(
        runs["atomic_orbitals"].data,
        mo=values["mo"],
        spin=None if values["both"] else values["spin"],
        window=values["window"],
        figure=figure,
    )
    return Outcome()


# --- band structure and density of states ----------------------------------


class EnergyPlotting(Options):
    """
    How a band structure or a DOS is drawn: its title, the energy window shown
    and whether the Fermi level is put at zero. Both plots answer the same three
    questions, so they share this one row of controls.
    """

    def __init__(self, parent=None):
        super().__init__(parent)

        self.title = QLineEdit()
        self.title.setPlaceholderText("(the run is described by default)")

        self.emin = QLineEdit("-6")
        self.emin.setMaximumWidth(56)
        self.emin.setToolTip("lowest energy shown, in eV; empty for the whole range")
        self.emax = QLineEdit("6")
        self.emax.setMaximumWidth(56)
        self.emax.setToolTip("highest energy shown, in eV; empty for the whole range")

        self.shift = QCheckBox("E_F = 0")
        self.shift.setChecked(True)
        self.shift.setToolTip("put the Fermi level at zero on the energy axis")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("title"))
        layout.addWidget(self.title, 1)
        layout.addWidget(QLabel("energy"))
        layout.addWidget(self.emin)
        layout.addWidget(QLabel("to"))
        layout.addWidget(self.emax)
        layout.addWidget(self.shift)

    def values(self) -> dict:
        return {
            "title": self.title.text().strip() or None,
            "elim": _energy_window(self.emin.text(), self.emax.text()),
            "shift_efermi": self.shift.isChecked(),
        }


def _energy_window(lo_text: str, hi_text: str):
    """The (emin, emax) window a plot is limited to, or None for the whole range."""
    lo, hi = lo_text.strip(), hi_text.strip()
    if not lo and not hi:
        return None
    try:
        return (float(lo), float(hi))
    except ValueError:
        raise ValueError(
            "the energy window is two numbers in eV (e.g. -6 and 6), or both "
            "empty for the whole range"
        ) from None


class DosProcessing(Options):
    """
    Whether to Gaussian-broaden the DOS and by how much, and whether any of its
    curves is moved in energy.

    The broadening is the one step that turns a code's discrete eigenvalues
    (e.g. CP2K .pdos) into a curve; the same tick works for every code's DOS, so
    it lives on the top (processing) row rather than in any one parser. A shift
    is on this row for the same reason: it changes the numbers, not the drawing.
    """

    def __init__(self, parent=None):
        super().__init__(parent)

        self.smear = QCheckBox("smear")
        self.smear.setChecked(True)
        self.smear.setToolTip(
            "Gaussian-broaden the DOS - needed for discrete eigenvalues (CP2K), "
            "optional extra broadening for an already-gridded DOS (QE, VASP)"
        )
        self.width = QLineEdit("0.1")
        self.width.setMaximumWidth(56)
        self.width.setToolTip("Gaussian width in eV")

        # typed rather than picked: a shift is one number per band edge per
        # curve, and how many curves there are is up to the run
        self.shifts = QLineEdit()
        self.shifts.setPlaceholderText("(nothing shifted)")
        self.shifts.setToolTip(SHIFT_HELP)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.smear)
        layout.addWidget(QLabel("width"))
        layout.addWidget(self.width)
        layout.addWidget(QLabel("shift"))
        layout.addWidget(self.shifts, 1)

    def refresh(self, dataset) -> None:
        """Say, in the tooltip, what this run's curves are actually called."""
        data = getattr(dataset, "data", None)
        dos = getattr(data, "dos", data)          # an ElectronicStructure, or a DOS
        named = ", ".join(getattr(dos, "projected", None) or {})
        self.shifts.setToolTip(
            SHIFT_HELP + (f"\n\nthis run projects on: {named}" if named else "")
        )

    def values(self) -> dict:
        try:
            width = float(self.width.text())
        except ValueError:
            raise ValueError("the smearing width is a number in eV, e.g. 0.1") from None
        return {"smear": self.smear.isChecked(), "smear_width": width,
                "shifts": _shifts(self.shifts.text())}


SHIFT_HELP = (
    "move a curve in energy, in eV: 'list2 -0.3 0.5' takes the occupied states "
    "of list2 down by 0.3 and its empty ones up by 0.5, opening its gap where a "
    "measurement says it is. One number moves the whole curve; several curves "
    "are separated by a comma, as in 'list1 0.2, list2 -0.3 0.5'. A curve is "
    "named as the legend names it, so which names work depends on what the plot "
    "is drawn by"
)


def _shifts(text: str) -> dict:
    """
    The rigid shifts a line of text asks for: {curve: (valence, conduction)}.

    'list1 0.2, list2 -0.3 0.5' - a name, then one shift for the whole curve or
    two, its valence and its conduction one. Colons and equals signs are allowed
    after the name, since both are natural to type.
    """
    shifts = {}
    for entry in text.replace(";", ",").split(","):
        fields = entry.replace(":", " ").replace("=", " ").split()
        if not fields:
            continue
        label, numbers = fields[0], fields[1:]
        if not 1 <= len(numbers) <= 2:
            raise ValueError(
                "a shift is a curve and one or two numbers in eV, as in "
                f"'list2 -0.3 0.5'; {entry.strip()!r} is neither"
            )
        try:
            values = [float(number) for number in numbers]
        except ValueError:
            raise ValueError(
                f"the shift of {label!r} is a number in eV, not {' '.join(numbers)!r}"
            ) from None
        shifts[label] = tuple(values) if len(values) == 2 else values[0]
    return shifts


class DosPlotting(EnergyPlotting):
    """
    The shared energy controls, plus which projection of the DOS to draw and
    what its curves are called.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.projection = QComboBox()
        self.projection.addItems(["total", "element", "orbital", "fragment"])
        self.projection.setToolTip(
            "break the DOS into per-element, per-orbital or per-fragment curves"
        )
        self.names = QLineEdit()
        self.names.setPlaceholderText("(as the run names them)")
        self.names.setToolTip(NAME_HELP)

        self.layout().addWidget(QLabel("by"))
        self.layout().addWidget(self.projection)
        self.layout().addWidget(QLabel("call"))
        self.layout().addWidget(self.names, 1)

    def values(self) -> dict:
        return {**super().values(), "projection": self.projection.currentText(),
                "names": _names(self.names.text())}


NAME_HELP = (
    "what to call a curve in the legend: 'list1 perovskite, list2 ligand'. A "
    "CP2K 'list N' is a group of atoms the input file numbered, and only the "
    "person who wrote it knows which group it is. A renamed curve can be "
    "shifted under either name"
)


def _names(text: str) -> dict:
    """
    The legend names a line of text asks for: {curve: name}.

    'list1 perovskite, list2 the ligand layer' - the curve as the run names it,
    then what to call it, which may be several words.
    """
    names = {}
    for entry in text.replace(";", ",").split(","):
        fields = entry.replace(":", " ").replace("=", " ").split(maxsplit=1)
        if not fields:
            continue
        if len(fields) == 1:
            raise ValueError(
                "a name is a curve and what to call it, as in 'list1 "
                f"perovskite'; {entry.strip()!r} names no curve to rename"
            )
        names[fields[0]] = fields[1].strip()
    return names


class BandsPlotting(EnergyPlotting):
    """The shared energy controls, plus colouring the bands by a spin projection.

    Only does anything for a noncollinear run that carries spin projections (a
    VASP PROCAR or QE `.dat.1/.2/.3`); a plain run stays black.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.color_by = QComboBox()
        self.color_by.addItem("plain", None)
        self.color_by.addItem("Sx", "sx")
        self.color_by.addItem("Sy", "sy")
        self.color_by.addItem("Sz", "sz")
        self.color_by.setToolTip(
            "colour the bands by a spin component - needs a noncollinear (SOC) "
            "run with projections (VASP PROCAR / QE .dat.1,.2,.3)"
        )
        self.layout().addWidget(QLabel("colour by"))
        self.layout().addWidget(self.color_by)

    def values(self) -> dict:
        return {**super().values(), "color_by": self.color_by.currentData()}


def draw_bands(figure, runs, values) -> Outcome:
    build_bandstructure_figure(
        runs["electronic"].data,
        figure=figure,
        title=values["title"],
        elim=values["elim"],
        shift_efermi=values["shift_efermi"],
        color_by=values.get("color_by"),
    )
    return Outcome()


def draw_dos(figure, runs, values) -> Outcome:
    build_dos_figure(
        runs["electronic"].data,
        figure=figure,
        title=values["title"],
        elim=values["elim"],
        shift_efermi=values["shift_efermi"],
        projection=values["projection"],
        smear=values["smear"],
        smear_width=values["smear_width"],
        shifts=values["shifts"],
        names=values["names"],
    )
    return Outcome()


def _hs_points(bs):
    """The selectable high-symmetry points as (k_distance, label) pairs.

    Mirrors what the band plot puts on the x-axis: the named ticks when the run
    has high-symmetry labels (Γ, X, ...), else the detected segment breaks with
    the same K1, K2, ... numbering the plot falls back to - so a run without
    labels is still selectable by its K-points.
    """
    if bs is None:
        return []
    if bs.tick_positions:
        return list(zip((float(p) for p in bs.tick_positions), bs.tick_labels))
    if bs.k_distances is None:
        return []
    return [(float(bs.k_distances[i]), f"K{j + 1}")
            for j, i in enumerate(bs.segment_breaks)]


class RashbaProcessing(Options):
    """
    Which band pair to fit for a Rashba split, around which high-symmetry point.

    The one calculation the band plot needs a hand with: pick the two split
    branches and the point they are degenerate at, and `analysers.rashba` reads
    off alpha_R. The band indices and the point can be typed here or filled by
    clicking the plot (see d2d.gui.analysis_tab) - either way it is the same fit.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._ready = False

        self.compute = QCheckBox("compute α_R")
        self.compute.setChecked(True)
        self.compute.setToolTip(
            "fit a parabola to the two split branches and report the Rashba "
            "parameter; leave off to just draw the bands"
        )

        self.lower = QSpinBox()
        self.upper = QSpinBox()
        for box in (self.lower, self.upper):
            box.setMaximumWidth(64)
            box.setToolTip("band index of a split branch (click a band to set it)")
        self.upper.setValue(1)

        self.hs = QComboBox()
        self.hs.setToolTip("high-symmetry point the branches are degenerate at")
        self.toward = QComboBox()
        self.toward.setToolTip("point to fit toward - sets the cut direction")

        self.window = QLineEdit("0.08")
        self.window.setMaximumWidth(56)
        self.window.setToolTip("half-width of the fit window along the cut, in 1/Å")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.compute)
        layout.addWidget(QLabel("bands"))
        layout.addWidget(self.lower)
        layout.addWidget(QLabel("–"))
        layout.addWidget(self.upper)
        layout.addWidget(QLabel("at"))
        layout.addWidget(self.hs)
        layout.addWidget(QLabel("toward"))
        layout.addWidget(self.toward)
        layout.addWidget(QLabel("window"))
        layout.addWidget(self.window)
        layout.addStretch(1)

    def refresh(self, dataset) -> None:
        """Offer this run's high-symmetry points and its band range."""
        es = getattr(dataset, "data", None)
        bs = getattr(es, "band_structure", None) if es is not None else None
        points = _hs_points(bs)
        self._ready = bool(points)
        self.compute.setEnabled(self._ready)
        if not self._ready:
            return

        last = max(bs.n_bands - 1, 0)
        for box in (self.lower, self.upper):
            box.setMaximum(last)

        self._fill(self.hs, points)
        self._fill(self.toward, points)
        # start the two on different points, so a fit direction exists by default
        if self.toward.count() > 1 and self.toward.currentData() == self.hs.currentData():
            self.toward.setCurrentIndex((self.hs.currentIndex() + 1) % self.toward.count())

    @staticmethod
    def _fill(combo, points) -> None:
        want = combo.currentData()
        combo.blockSignals(True)
        combo.clear()
        for pos, label in points:
            combo.addItem(label, float(pos))
        if want is not None:
            idx = combo.findData(want)
            if idx >= 0:
                combo.setCurrentIndex(idx)
        combo.blockSignals(False)

    def values(self) -> dict:
        try:
            window = float(self.window.text())
        except ValueError:
            raise ValueError("the Rashba window is a number in 1/Å, e.g. 0.08") from None
        if window <= 0:
            raise ValueError("the Rashba window must be positive, e.g. 0.08")
        return {
            "rashba_compute": self.compute.isChecked(),
            "band_lower": self.lower.value(),
            "band_upper": self.upper.value(),
            "hs_pos": self.hs.currentData(),
            "toward_pos": self.toward.currentData(),
            "window": window,
        }

    # --- filled by clicking the plot (analysis_tab) ------------------------

    def set_band(self, band_index: int) -> None:
        """A click on a band: fit it and the next one up as the split pair."""
        top = self.lower.maximum()
        self.lower.setValue(min(band_index, top))
        self.upper.setValue(min(band_index + 1, top))

    def set_hs_position(self, position: float) -> None:
        """A click near a high-symmetry vertical: fit around that point."""
        if not self.hs.count():
            return
        idx = min(range(self.hs.count()),
                  key=lambda i: abs(self.hs.itemData(i) - position))
        self.hs.setCurrentIndex(idx)


def draw_rashba(figure, runs, values) -> Outcome:
    import numpy as np

    es = runs["electronic"].data
    build_bandstructure_figure(
        es, figure=figure, title=values["title"], elim=values["elim"],
        shift_efermi=values["shift_efermi"], pickable=True,
    )
    if not values.get("rashba_compute"):
        return Outcome()

    bs = es.band_structure
    if bs is None:
        raise ValueError("this run has no band structure to fit.")
    if values["hs_pos"] is None or values["toward_pos"] is None:
        raise ValueError("choose a high-symmetry point and a direction to fit toward.")

    kdist = np.asarray(bs.k_distances)
    hs_kindex = int(np.argmin(np.abs(kdist - values["hs_pos"])))
    toward_kindex = int(np.argmin(np.abs(kdist - values["toward_pos"])))
    if toward_kindex == hs_kindex:
        raise ValueError("the direction point must differ from the high-symmetry point.")

    lower, upper = values["band_lower"], values["band_upper"]
    band_indices = (lower,) if lower == upper else (lower, upper)
    fit = rashba_split(bs, band_indices, hs_kindex, toward_kindex, window=values["window"])

    shift = (es.fermi_level or 0.0) if values["shift_efermi"] else 0.0
    axes = figure.get_axes()
    if axes:
        overlay_rashba_fit(axes[0], bs, fit, energy_shift=shift)

    summary = fit.summary()
    if fit.rashba is None:
        summary += ("\n(no branch dips within this window - check the bands and "
                    "direction, or widen the window; an avoided crossing will "
                    "not fit a Rashba parabola.)")
    return Outcome(summary=summary)


class SpinTextureProcessing(Options):
    """
    A constant-energy spin-texture cut: which band(s), at what energy, how thick.

    The energy is a slider rather than a box on purpose - it is the point of the
    view: scroll it and the loops appear, grow and swap spin as the cut sweeps
    through E_F. Moving it re-draws live (the panel listens on `changed`), so
    there is nothing to press between frames.
    """

    changed = pyqtSignal()               # a control moved; the panel re-runs live

    ENERGY_MEV = 1000                    # slider spans E_F ± 1.0 eV
    ENERGY_STEP_MEV = 5

    def __init__(self, parent=None):
        super().__init__(parent)

        self.all_bands = QCheckBox("all bands")
        self.all_bands.setChecked(True)
        self.all_bands.setToolTip(
            "cut every band at this energy (a full constant-energy surface)")
        self.band = QSpinBox()
        self.band.setMaximumWidth(64)
        self.band.setEnabled(False)
        self.band.setToolTip("band to cut - uncheck 'all bands' to choose one")
        self.all_bands.toggled.connect(lambda on: self.band.setEnabled(not on))
        self.all_bands.toggled.connect(self.changed)
        self.band.valueChanged.connect(self._debounce)

        self.energy = QSlider(Qt.Horizontal)
        self.energy.setRange(-self.ENERGY_MEV, self.ENERGY_MEV)
        self.energy.setValue(0)
        self.energy.setSingleStep(self.ENERGY_STEP_MEV)
        self.energy.setPageStep(50)
        self.energy.setMinimumWidth(160)
        self.energy.setToolTip(
            "energy of the cut relative to E_F - scroll to move the shell")
        self.readout = QLabel("E−E_F = +0.000 eV")
        self.readout.setMinimumWidth(118)

        self.width = QLineEdit("0.02")
        self.width.setMaximumWidth(56)
        self.width.setToolTip("half-thickness of the energy shell, in eV")
        self.width.editingFinished.connect(self.changed)

        self.arrows = QCheckBox("arrows")
        self.arrows.setChecked(True)
        self.arrows.setToolTip("overlay the in-plane spin (Sx, Sy) as arrows")
        self.arrows.toggled.connect(self.changed)

        # a fast slider drag would redraw every step; coalesce to ~150 ms
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self.changed)
        self.energy.valueChanged.connect(self._on_energy)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.all_bands)
        layout.addWidget(QLabel("band"))
        layout.addWidget(self.band)
        layout.addWidget(QLabel("E"))
        layout.addWidget(self.energy, 1)
        layout.addWidget(self.readout)
        layout.addWidget(QLabel("width"))
        layout.addWidget(self.width)
        layout.addWidget(self.arrows)

    def _on_energy(self, value_mev: int) -> None:
        self.readout.setText(f"E−E_F = {value_mev / 1000:+.3f} eV")
        self._timer.start()

    def _debounce(self, *_) -> None:
        self._timer.start()

    def refresh(self, dataset) -> None:
        es = getattr(dataset, "data", None)
        bs = getattr(es, "band_structure", None) if es is not None else None
        ready = bs is not None and getattr(bs, "spin_projections", None) is not None
        self.setEnabled(ready)               # grey the whole row when there is no SOC data
        if not ready:
            return
        self.band.blockSignals(True)         # setMaximum must not trigger a live redraw
        self.band.setMaximum(max(bs.n_bands - 1, 0))
        self.band.setEnabled(not self.all_bands.isChecked())
        self.band.blockSignals(False)

    def values(self) -> dict:
        try:
            width = float(self.width.text())
        except ValueError:
            raise ValueError("the shell width is a number in eV, e.g. 0.02") from None
        if width <= 0:
            raise ValueError("the shell width must be positive, e.g. 0.02")
        return {
            "st_all_bands": self.all_bands.isChecked(),
            "st_band": self.band.value(),
            "st_energy": self.energy.value() / 1000.0,
            "st_width": width,
            "st_arrows": self.arrows.isChecked(),
        }


def draw_spin_texture(figure, runs, values) -> Outcome:
    es = runs["electronic"].data
    bs = es.band_structure
    if bs is None or getattr(bs, "spin_projections", None) is None:
        raise ValueError(
            "this run has no spin projections - a spin texture needs a "
            "noncollinear (SOC) VASP run with a PROCAR (LSORBIT=.TRUE., LORBIT=11)."
        )

    recip = getattr(es.structure, "reciprocal_lattice", None)
    band = None if values["st_all_bands"] else values["st_band"]
    sl = spin_texture(bs, band_index=band, energy=values["st_energy"],
                      width=values["st_width"], recip_lattice=recip)
    build_spin_texture_figure(
        sl, arrows=values["st_arrows"], figure=figure,
        title=f"Spin texture   E−E_F = {values['st_energy']:+.3f} eV",
    )
    where = "all bands" if band is None else f"band {band}"
    return Outcome(
        summary=f"{sl.n_points} k-points on the "
                f"E−E_F={values['st_energy']:+.3f} eV shell ({where})"
    )
# --- band alignment --------------------------------------------------------

# how each side's electrostatic reference can be taken, and what its "where"
# box then means. The wording is the analyser's; see analysers.alignment.
_METHOD_HELP = {
    "whole": ("(the whole cell)",
              "the mean of the entire cell - exact for a true bulk cell, "
              "whose planar average integrates to zero, and meaningless for a "
              "slab, whose mean is whatever fraction of it happens to be vacuum"),
    "plateau": ("1:-2",
                "the mean between two atomic planes, given as their indices: "
                "1:-2 drops the outermost plane on each side, which is the "
                "surface rather than the interior"),
    "window": ("z0:z1 in Å",
               "the mean over a stretch of the cell, in Angstrom - the most "
               "transparent choice: say where the interior is"),
    "macroscopic": ("z0:z1, or empty",
                    "the macroscopic average - the profile convolved with a "
                    "square window one lattice period wide, the period "
                    "measured from the profile itself - read over this "
                    "stretch, or between planes 1:-2 when it is left empty"),
}

_VACUUM_HELP = (
    "where the vacuum level is read: the higher of the two faces (auto), one "
    "face by name, the highest point of the profile wherever it falls (max), "
    "or nothing at all for a cell with no vacuum in it. A slab with a dipole "
    "across it puts the vacuum at a different height on each face, and which "
    "one matters depends on which face the electron leaves from"
)

LEVELS_HELP = (
    "the band edges of each side, in eV on its own calculation's zero: "
    "'bulk vbm=-4.31 cbm=-1.61, slab fermi=-5.21'. Any of vbm, cbm, fermi and "
    "gap, for either side; given fermi and gap and no vbm, the Fermi level is "
    "taken to sit at the valence band maximum. Leave it empty for the "
    "potentials alone - the shift and the vacuum levels need no band edges"
)


class SideOptions(QWidget):
    """
    How one side's electrostatic reference is taken: the method, whatever that
    method needs to know, and where its vacuum level is read.

    The middle box means something different for each method - plane indices,
    a stretch of the cell in Angstrom, nothing at all - so it says what it
    wants rather than being labelled once and for all.
    """

    def __init__(self, name: str, method: str = "plateau", parent=None):
        super().__init__(parent)
        self.name = name

        self.method = QComboBox()
        self.method.addItems(list(_METHOD_HELP))
        self.method.setCurrentText(method)
        self.method.setMaximumWidth(110)
        self.method.currentTextChanged.connect(self._on_method_changed)

        self.where = QLineEdit()
        self.where.setMaximumWidth(84)

        self.vacuum = QComboBox()
        self.vacuum.addItems(["auto", "left", "right", "max", "none"])
        self.vacuum.setMaximumWidth(76)
        self.vacuum.setToolTip(_VACUUM_HELP)

        caption = QLabel(name)
        caption.setStyleSheet("color:#555")

        # what the run in this slot turned out to look like, appended to the
        # tooltip; kept apart from it so that refreshing rebuilds the tooltip
        # rather than growing it
        self.note = ""

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(caption)
        layout.addWidget(self.method)
        layout.addWidget(self.where)
        layout.addWidget(self.vacuum)
        self._on_method_changed(self.method.currentText())

    def _on_method_changed(self, method: str) -> None:
        """Say what the middle box is for, now that it is for something else."""
        placeholder, help_text = _METHOD_HELP[method]
        self.where.setPlaceholderText(placeholder)
        self.where.setEnabled(method != "whole")
        self.method.setToolTip(help_text)
        self.where.setToolTip(help_text + self.note)

    def describe(self, potential) -> None:
        """
        Say, in the tooltip, what this run's profile actually looks like - how
        far it runs and how many atomic planes are in it, which is what the
        two boxes are asking about.
        """
        self.note = ""
        if potential is not None:
            planes = len(plane_minima(potential))
            self.note = (f"\n\nthis run runs 0 to {potential.height:.1f} Å"
                         + (f", with {planes} atomic planes in it"
                            if planes else ", and no atomic plane was found"))
        self._on_method_changed(self.method.currentText())

    def values(self) -> dict:
        method = self.method.currentText()
        where = self.where.text().strip()
        kind = int if method == "plateau" else float
        pair = _pair(where, kind, f"the {self.name} {method} range") if where else None
        return {
            "method": method,
            "window": pair if method in ("window", "macroscopic") else None,
            "planes": pair if method == "plateau" and pair else (1, -2),
            "vacuum": None if self.vacuum.currentText() == "none"
                      else self.vacuum.currentText(),
        }


def _pair(text: str, kind, what: str) -> tuple:
    """A 'lo:hi' box as a pair of numbers."""
    parts = text.replace(",", ":").replace("..", ":").split(":")
    if len(parts) != 2:
        raise ValueError(f"{what} is two values, 'lo:hi'; got {text!r}")
    try:
        return kind(parts[0]), kind(parts[1])
    except ValueError:
        raise ValueError(
            f"{what} is two {kind.__name__}s, 'lo:hi'; got {text!r}"
        ) from None


class AlignmentProcessing(Options):
    """
    What the alignment is worked out from: how each side's electrostatic
    reference is taken, and what each one says about its own band edges.

    All of it changes the numbers rather than the drawing, which is why it is
    on this row: the shift between the two calculations is nothing but the
    difference between the two references, so choosing them *is* the analysis.
    """

    def __init__(self, parent=None):
        super().__init__(parent)

        # a slab averages over its interior, a bulk cell over the whole of
        # itself - which is the usual pairing, and either can be changed
        self.slab = SideOptions("slab", "plateau")
        self.bulk = SideOptions("bulk", "whole")

        # typed rather than picked: four numbers per side, and which of them a
        # run knows is up to the run
        self.levels = QLineEdit()
        self.levels.setPlaceholderText("(the potentials alone)")
        self.levels.setToolTip(LEVELS_HELP)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.slab)
        layout.addSpacing(8)
        layout.addWidget(self.bulk)
        layout.addSpacing(8)
        layout.addWidget(QLabel("levels"))
        layout.addWidget(self.levels, 1)

    def refresh(self, dataset) -> None:
        """
        The main run was chosen: say how long its profile is.

        Only the slab side: the panel refreshes its controls from the run in
        the first slot, which is the one always filled.
        """
        self.slab.describe(getattr(dataset, "data", None))

    def values(self) -> dict:
        return {
            "sides": {"slab": self.slab.values(), "bulk": self.bulk.values()},
            "levels": _levels(self.levels.text()),
        }


def _levels(text: str) -> dict:
    """
    The band edges a line of text gives: {side: {'vbm': ..., 'fermi': ...}}.

    'bulk vbm=-4.31 cbm=-1.61, slab fermi=-5.21 gap=2.85' - a side, then any
    of its levels in eV. Colons are allowed in place of equals signs, since
    both are natural to type.
    """
    wanted = {"vbm", "cbm", "fermi", "gap"}
    levels: dict = {}
    for entry in text.replace(";", ",").split(","):
        fields = entry.replace("=", " ").replace(":", " ").split()
        if not fields:
            continue
        side = fields[0].lower()
        if side not in ("bulk", "slab") or len(fields) < 3:
            raise ValueError(
                f"a level is a side and what it knows, as in "
                f"'bulk vbm=-4.31 cbm=-1.61'; {entry.strip()!r} is neither"
            )
        for name, value in zip(fields[1::2], fields[2::2]):
            name = name.lower()
            if name not in wanted:
                raise ValueError(
                    f"a side knows its {', '.join(sorted(wanted))}, not its "
                    f"{name!r}"
                )
            try:
                levels.setdefault(side, {})[
                    "band_gap" if name == "gap" else name] = float(value)
            except ValueError:
                raise ValueError(
                    f"{side} {name} is a number in eV, not {value!r}"
                ) from None
    return levels


class AlignmentPlotting(Options):
    """What the alignment looks like once it is worked out."""

    def __init__(self, parent=None):
        super().__init__(parent)

        self.title = QLineEdit()
        self.title.setPlaceholderText("(the two runs are named by default)")

        self.panels = QComboBox()
        self.panels.addItems(["both", "profiles", "levels"])
        self.panels.setMaximumWidth(92)
        self.panels.setToolTip(
            "what to draw: the potentials and the level diagram, or one of them"
        )

        self.shift = QComboBox()
        self.shift.addItems(["slab", "bulk", "none"])
        self.shift.setMaximumWidth(76)
        self.shift.setToolTip(
            "which side is moved onto the other's zero for the drawing. "
            "'none' leaves both where their own calculation put them, which "
            "is what shows how far apart they were to begin with"
        )

        self.origin = QComboBox()
        self.origin.addItems(list(ORIGINS))
        self.origin.setMaximumWidth(84)
        self.origin.setToolTip(
            "what the two are lined up on along z, their cells rarely being "
            "the same height - a passivator adds to one of them, and drawing "
            "each from its own zero puts the two slabs side by side rather "
            "than on top of each other. 'centre' is the middle of each cell, "
            "'planes' the middle of the atomic planes found, and 'cell' "
            "leaves each where its own calculation numbered it - which is the "
            "frame the range boxes above are typed in"
        )

        self.planes = QCheckBox("planes")
        self.planes.setChecked(True)
        self.planes.setToolTip("mark the atomic planes found in each profile")

        self.macroscopic = QCheckBox("macroscopic")
        self.macroscopic.setChecked(True)
        self.macroscopic.setToolTip(
            "draw the macroscopic average of a side that was referenced with "
            "one; it has none otherwise"
        )

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("title"))
        layout.addWidget(self.title, 1)
        layout.addWidget(QLabel("draw"))
        layout.addWidget(self.panels)
        layout.addWidget(QLabel("shift"))
        layout.addWidget(self.shift)
        layout.addWidget(QLabel("z from"))
        layout.addWidget(self.origin)
        layout.addWidget(self.planes)
        layout.addWidget(self.macroscopic)

    def values(self) -> dict:
        return {
            "title": self.title.text().strip() or None,
            "panels": self.panels.currentText(),
            "shift": self.shift.currentText(),
            "origin": self.origin.currentText(),
            "show_planes": self.planes.isChecked(),
            "macroscopic": self.macroscopic.isChecked(),
        }


def draw_alignment(figure, runs, values) -> Outcome:
    """
    Line the two potentials up, or - with only one chosen - draw that one and
    say what it was reduced to.

    The numbers go to the panel's summary rather than onto the picture: there
    are a dozen of them, and the picture is the check that they mean anything.
    """
    made = {}
    for which in ("slab", "bulk"):
        dataset = runs.get(which)
        if dataset is not None:
            made[which] = reference(dataset.data, name=dataset.name,
                                    **values["sides"][which],
                                    **values["levels"].get(which, {}))

    if "bulk" not in made:
        build_potential_figure(
            made["slab"], figure=figure, title=values["title"],
            show_planes=values["show_planes"],
            macroscopic=values["macroscopic"],
        )
        return Outcome(summary=made["slab"].describe())

    lineup = align(made["bulk"], made["slab"])
    build_alignment_figure(
        lineup, figure=figure, title=values["title"], panels=values["panels"],
        shift=values["shift"], origin=values["origin"],
        show_planes=values["show_planes"], macroscopic=values["macroscopic"],
    )
    return Outcome(summary=lineup.describe())


# --- the workflows ---------------------------------------------------------


class EquilibrationRange(Options):
    """What to look at, along what, and over which stretch of the run."""

    def __init__(self, parent=None):
        super().__init__(parent)

        # what tells an MD run has equilibrated, and what the workflow looks
        # at when it is run from a script
        self.quantities = QuantityChoice(default=("temperature", "potential"))
        self.range = RangeRow()

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.quantities, 3)
        layout.addWidget(QLabel("average over"))
        layout.addWidget(self.range)

    def refresh(self, dataset) -> None:
        self.quantities.refresh(dataset)

    def values(self) -> dict:
        chosen = self.quantities.values()
        return dict(self.range.values(),
                    quantities=chosen["quantity"], x=chosen["x"])


def run_equilibration(figure, runs, values) -> Outcome:
    result = check_equilibration(
        data=runs["thermodynamics"].data,
        quantities=values["quantities"], x=values["x"],
        cut=values["cut"], end=values["end"],
    )
    result.draw(figure=figure, title=values["title"], bins=values["bins"])
    return Outcome(summary=result.summary)


class SnapshotRange(Options):
    """What to take the snapshots at the average of, from where, how far apart."""

    def __init__(self, parent=None):
        super().__init__(parent)

        # what the snapshots sit at the average of: the box by default, and
        # any series the run carries on request - a structure at the average
        # potential energy is as good an ask as one at the average volume
        self.quantity = QComboBox()
        self.quantity.setMaximumWidth(120)
        self.quantity.setToolTip(
            "what the snapshots are taken at the average of: the volume comes "
            "from the frames' own cells, everything else from the "
            "thermodynamics in the second slot"
        )
        self.x_axis = QComboBox()
        self.x_axis.setMaximumWidth(90)
        self.x_axis.setToolTip(
            "what the run is drawn along; the step and the time are offered "
            "when the frames say theirs. It changes no number, only the picture"
        )

        self.count = QSpinBox()
        self.count.setRange(1, 10000)
        self.count.setValue(10)
        self.count.setMaximumWidth(80)
        self.count.setToolTip("how many snapshots to pick")

        self.range = RangeRow()

        self.spacing = QLineEdit("auto")
        self.spacing.setMaximumWidth(80)
        self.spacing.setToolTip(
            "how far apart two snapshots must be, in frames: 'auto' uses the "
            "correlation time of the volume, so that no two are the same "
            "moment; 1 allows neighbours"
        )

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("quantity"))
        layout.addWidget(self.quantity)
        layout.addWidget(QLabel("x axis"))
        layout.addWidget(self.x_axis)
        layout.addSpacing(12)
        layout.addWidget(QLabel("how many"))
        layout.addWidget(self.count)
        layout.addSpacing(12)
        layout.addWidget(QLabel("average over"))
        layout.addWidget(self.range)
        layout.addSpacing(12)
        layout.addWidget(QLabel("spaced by"))
        layout.addWidget(self.spacing)
        layout.addStretch(1)

    def refresh_slots(self, datasets: list) -> None:
        """
        Offer what the two runs hold: the volume of the frames, the series of
        the thermodynamics, and whichever of the frame, the step and the time
        this run can be drawn along.

        The volume is offered whenever there is nothing to say it is missing,
        so that the control reads the same before a run has been chosen as
        after - a trajectory without a cell says so when it is run.
        """
        trajectory = datasets[0] if datasets else None
        thermo = datasets[1] if len(datasets) > 1 else None

        run = trajectory.data if trajectory is not None else None
        thermodynamics = thermo.data if thermo is not None else None

        names = ["volume"] if _has_volume(run, thermodynamics) else []
        if thermodynamics is not None:
            names += [name for name in thermodynamics.available()
                      if name not in names and name not in ("step", "time")]
        _refill(self.quantity, names or ["volume"], "volume")

        along = ["frame"] + [name for name in ("step", "time")
                             if run is not None and run.has(name)]
        _refill(self.x_axis, along, "frame")

    def values(self) -> dict:
        spacing = self.spacing.text().strip() or "auto"
        if spacing.lower() != "auto":
            try:
                spacing = int(spacing)
            except ValueError:
                raise ValueError(
                    f"the spacing is 'auto' or a number of frames, not "
                    f"{spacing!r}"
                ) from None
        return dict(self.range.values(), n=self.count.value(), spacing=spacing,
                    quantity=self.quantity.currentText() or "volume",
                    x=self.x_axis.currentText() or "frame")


def _has_volume(trajectory, thermo) -> bool:
    """Whether a volume can be had at all: from the cells, or from the thermodynamics."""
    if thermo is not None and thermo.has("volume"):
        return True
    if trajectory is None:
        return True             # nothing chosen yet: offer it rather than nothing
    return trajectory.has("cell")


def run_snapshots(figure, runs, values) -> Outcome:
    thermo = runs.get("thermodynamics")
    result = average_volume_snapshots(
        trajectory=runs["trajectory"].data,
        thermodynamics=thermo.data if thermo is not None else None,
        quantity=values["quantity"], x=values["x"],
        n=values["n"], cut=values["cut"], end=values["end"],
        spacing=values["spacing"],
    )
    result.draw(figure=figure, title=values["title"], bins=values["bins"])
    return Outcome(summary=result.summary, save=result.save)


ANALYSES = [
    Analysis(
        key="thermodynamics",
        label="Thermodynamic quantities",
        structures=("thermodynamics",),
        plotting=ThermoPlotting,
        run=draw_thermo,
    ),
    Analysis(
        key="equilibration",
        label="Check equilibration",
        structures=("thermodynamics",),
        processing=EquilibrationRange,
        plotting=FigureOptions,
        run=run_equilibration,
    ),
    Analysis(
        key="molecule3d",
        label="Structure in 3D (charges)",
        structures=(("structure", "trajectory"), "thermodynamics"),
        optional=("thermodynamics",),
        processing=FrameChoice,
        plotting=Molecule3DPlotting,
        run=draw_molecule,
        canvas="page",
    ),
    Analysis(
        key="snapshots",
        label="Snapshots at the average value",
        structures=("trajectory", "thermodynamics"),
        optional=("thermodynamics",),
        processing=SnapshotRange,
        plotting=FigureOptions,
        run=run_snapshots,
    ),
    Analysis(
        key="orbital3d",
        label="Orbitals in 3D",
        structures=("atomic_orbitals",),
        processing=OrbitalPicker,
        plotting=Orbital3DPlotting,
        run=draw_orbital,
        canvas="page",
    ),
    Analysis(
        key="orbital_levels",
        label="Orbital levels",
        structures=("atomic_orbitals",),
        processing=OrbitalPicker,
        plotting=OrbitalLevelsPlotting,
        run=draw_levels,
    ),
    Analysis(
        key="bands",
        label="Band structure",
        structures=("electronic",),
        plotting=BandsPlotting,
        run=draw_bands,
    ),
    Analysis(
        key="rashba",
        label="Rashba splitting",
        structures=("electronic",),
        processing=RashbaProcessing,
        plotting=EnergyPlotting,
        run=draw_rashba,
    ),
    Analysis(
        key="spin_texture",
        label="Spin texture (2D)",
        structures=("electronic",),
        processing=SpinTextureProcessing,
        run=draw_spin_texture,
    ),
    Analysis(
        key="alignment",
        label="Band alignment",
        structures=("potential", "potential"),
        names=("slab", "bulk"),
        optional=("bulk",),
        processing=AlignmentProcessing,
        plotting=AlignmentPlotting,
        run=draw_alignment,
    ),
    Analysis(
        key="dos",
        label="Density of states",
        structures=("electronic",),
        processing=DosProcessing,
        plotting=DosPlotting,
        run=draw_dos,
    ),
]


def analysis(key: str) -> Analysis:
    """The analysis of this name, for whatever knows only the key."""
    found = next((one for one in ANALYSES if one.key == key), None)
    if found is None:
        raise LookupError(
            f"there is no {key!r} analysis; there is "
            f"{', '.join(one.key for one in ANALYSES)}"
        )
    return found
