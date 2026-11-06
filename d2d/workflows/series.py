"""
Workflow: a series of runs, one number each, against what was varied.

The Inputs tab makes a temperature ladder, a cutoff scan, a set of structures
through one protocol; this is the other half - read every run, reduce each to
one value with its error bar, and draw it against the parameter::

    result = compare_series(runs, parameter="temperature", quantity="volume")
    result.draw(figure)
    print(result.summary)

`runs` is (name, data, parameters) for each run: `data` a parsed run (a
Thermodynamics, a Trajectory, a Structure), `parameters` what was varied for
it ({'temperature': 300}). `parameters_of(folder)` finds them for a folder
the Inputs tab wrote - in its '.d2d_series.json', or failing that in its name
('01.temperature300/02.pw_cutoff600').

What a run reduces to:

    mean   the equilibrated mean, the start of the run dropped where it had
           not settled, and its standard error with the correlation of the
           frames taken into account (see analysers.equilibration)
    last   the last value: the energy an optimisation or an SCF ends on

and what can be asked of any run:

    a thermodynamic quantity           anything the run printed
    a, b, c, alpha, beta, gamma,       from the cell of every frame
    volume
    energy                             of every frame, when the frames say it
    a framework descriptor             angle_variance, tilt_angle, tilt_c...
                                       (analysers.octahedra)

Two modes say something on top of the plot:

    trend         a slope that changes along the series is flagged, which is
                  where a phase transition shows in a lattice parameter or a
                  tilt against temperature
    convergence   the parameter past which every value stays within
                  `tolerance` of the most converged one (the last)
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MANIFEST = ".d2d_series.json"
MODES = ("trend", "convergence")
CELL = ("a", "b", "c", "alpha", "beta", "gamma", "volume")


@dataclass
class SeriesResult:
    """One value per run, against the parameter, and what that says."""

    parameter: str
    quantity: str
    unit: str
    names: list
    x: np.ndarray | None                 # numbers; None when the values are labels
    labels: list                         # the parameter as text, per run
    values: np.ndarray
    errors: np.ndarray
    settled: list
    mode: str = "trend"
    tolerance: float | None = None
    converged_at: float | None = None
    transition: dict = field(default_factory=dict)

    @property
    def summary(self) -> str:
        unit = f" {self.unit}" if self.unit else ""
        lines = [f"{self.quantity} against {self.parameter}, {len(self.names)} runs"]
        for name, label, v, e, ok in zip(self.names, self.labels, self.values,
                                         self.errors, self.settled):
            error = f" ± {e:.2g}" if np.isfinite(e) else ""
            lines.append(f"  {label:>10}  {v:.6g}{error}{unit}"
                         + ("" if ok else "   (not settled)") + f"   [{name}]")
        if self.mode == "convergence" and self.tolerance is not None:
            lines.append(
                f"converged to within {self.tolerance:g}{unit} from "
                f"{self.parameter} = {self.converged_at:g}"
                if self.converged_at is not None else
                f"not converged to within {self.tolerance:g}{unit} yet")
        if self.transition:
            t = self.transition
            lines.append(f"the slope changes near {self.parameter} = {t['at']:.4g} "
                         f"({t['left']:.3g} → {t['right']:.3g}{unit} per unit): "
                         f"a transition, perhaps")
        return "\n".join(lines)

    def draw(self, figure=None, title: str | None = None):
        import matplotlib.pyplot as plt

        from ..plotters.style import PLOT_STYLE

        with plt.style.context(PLOT_STYLE):
            figure = figure or plt.figure(figsize=(6.4, 4.4))
            figure.clear()
            convergence = self.mode == "convergence" and self.x is not None
            if convergence:
                ax, gap = figure.subplots(2, 1, sharex=True,
                                          gridspec_kw={"height_ratios": [2, 1]})
            else:
                ax, gap = figure.subplots(), None
            x = self.x if self.x is not None else np.arange(len(self.values))
            errors = np.where(np.isfinite(self.errors), self.errors, 0.0)
            ax.errorbar(x, self.values, yerr=errors, marker="o", ms=5, lw=1.3,
                        capsize=3)
            for xi, vi, ok in zip(x, self.values, self.settled):
                if not ok:
                    ax.plot(xi, vi, marker="o", ms=11, mfc="none", color="#d97a2b")
            unit = f" ({self.unit})" if self.unit else ""
            ax.set_ylabel(self.quantity.replace("_", " ") + unit)
            if self.x is None:
                ax.set_xticks(x, self.labels, rotation=30, ha="right")
            if self.transition:
                ax.axvline(self.transition["at"], color="#c0392b", ls="--", lw=1)
            if convergence:
                reference = self.values[-1]
                if self.tolerance:
                    ax.axhspan(reference - self.tolerance, reference + self.tolerance,
                               color="#1aa392", alpha=0.15, lw=0)
                differences = np.abs(self.values - reference)
                gap.semilogy(x[:-1], np.maximum(differences[:-1], 1e-300),
                             marker="o", lw=1.2)
                if self.tolerance:
                    gap.axhline(self.tolerance, color="#1aa392", ls="--", lw=1)
                if self.converged_at is not None:
                    for axis in (ax, gap):
                        axis.axvline(self.converged_at, color="#1aa392", lw=1)
                gap.set_ylabel("|Δ| from last" + unit)
                gap.set_xlabel(self.parameter)
            else:
                ax.set_xlabel(self.parameter)
            figure.suptitle(title or f"{self.quantity.replace('_', ' ')} against "
                                     f"{self.parameter}", fontsize=11)
        return figure


def compare_series(runs, parameter: str | None = None, quantity: str = "volume",
                   *, reduce: str = "mean", cut="auto", end=None, every: int = 1,
                   mode: str = "trend", tolerance: float | None = None) -> SeriesResult:
    """
    One value per run against `parameter`; see the module docstring.

    parameter
        Which of the runs' parameters to put on the x axis; the first one the
        runs have in common by default.
    """
    if mode not in MODES:
        raise ValueError(f"mode is one of {', '.join(MODES)}, not {mode!r}")
    if reduce not in ("mean", "last"):
        raise ValueError(f"reduce is 'mean' or 'last', not {reduce!r}")
    runs = list(runs)
    if len(runs) < 2:
        raise ValueError("a series is two runs at least")
    if parameter is None:
        common = set.intersection(*(set(p) for _, _, p in runs)) if runs else set()
        ordered = [k for k in runs[0][2] if k in common]
        if not ordered:
            raise ValueError("these runs share no parameter: say which one, or "
                             "give each its value")
        parameter = ordered[0]

    points = []
    for name, data, params in runs:
        if parameter not in params:
            raise ValueError(f"{name} has no {parameter}: it has "
                             f"{', '.join(params) or 'no parameter at all'}")
        value, error, settled, unit = run_value(data, quantity, reduce=reduce,
                                                cut=cut, end=end, every=every)
        points.append((params[parameter], name, value, error, settled, unit))

    numeric = all(_number(p[0]) is not None for p in points)
    if numeric:
        points.sort(key=lambda p: _number(p[0]))
    x = np.array([_number(p[0]) for p in points]) if numeric else None
    result = SeriesResult(
        parameter=parameter, quantity=quantity, unit=points[0][5],
        names=[p[1] for p in points], x=x, labels=[str(p[0]) for p in points],
        values=np.array([p[2] for p in points], dtype=float),
        errors=np.array([p[3] for p in points], dtype=float),
        settled=[p[4] for p in points], mode=mode, tolerance=tolerance,
    )
    if numeric and mode == "convergence" and tolerance is not None:
        result.converged_at = _converged_at(x, result.values, tolerance)
    if numeric and mode == "trend":
        result.transition = _slope_change(x, result.values)
    return result


def run_value(data, quantity: str, *, reduce="mean", cut="auto", end=None,
              every: int = 1):
    """(value, error, settled, unit) of one run; error NaN where none is known."""
    from ..analysers.equilibration import equilibration

    thermo, unit = _series_of(data, quantity, every)
    values = np.asarray(thermo.get(quantity), dtype=float)
    finite = values[np.isfinite(values)]
    if not len(finite):
        raise ValueError(f"{quantity} is not a number anywhere in this run")
    if reduce == "last" or len(values) < 4:
        return float(finite[-1]), float("nan"), True, unit
    x = "time" if thermo.get("time") is not None else "step"
    found = equilibration(thermo, [quantity], x=x, cut=cut, end=end)[quantity]
    return found.mean, found.error, found.settled and not found.drifting, unit


def _series_of(data, quantity, every):
    """A Thermodynamics holding `quantity` along the run, and its unit."""
    from ..core.thermodynamics import Thermodynamics

    if hasattr(data, "frames"):                       # a trajectory
        frames = list(data.frames)[::max(1, int(every))]
    elif hasattr(data, "positions"):                  # one structure
        frames = [data]
    else:                                             # a thermodynamics
        if data.get(quantity) is None:
            raise ValueError(f"this run holds no {quantity}; it holds "
                             f"{', '.join(data.available())}")
        unit = getattr(data, "unit_of", lambda n: "")(quantity) or ""
        return data, unit

    times = [f.info.get("time") for f in frames]
    time = (np.asarray(times, float) if all(t is not None for t in times) else None)
    step = np.arange(len(frames))
    if quantity in CELL:
        from ..core.structure import cell_parameters
        if any(f.cell is None for f in frames):
            raise ValueError(f"{quantity} comes from the cell, and these frames have none")
        parameters = np.array([cell_parameters(f.cell) for f in frames])
        values = (np.array([abs(np.linalg.det(f.cell)) for f in frames])
                  if quantity == "volume" else parameters[:, CELL.index(quantity)])
        unit = "Å³" if quantity == "volume" else ("°" if quantity in
                                                 ("alpha", "beta", "gamma") else "Å")
    elif quantity == "energy":
        values = np.array([f.energy if f.energy is not None else np.nan
                           for f in frames], dtype=float)
        unit = "eV"
    else:
        from ..analysers.octahedra import FRAME_QUANTITIES, QUANTITIES
        from ..analysers.octahedra import framework_descriptors
        trajectory = type("Run", (), {"frames": frames})()
        series = framework_descriptors(trajectory).series()
        if quantity not in series:
            raise ValueError(
                f"{quantity} is not something a structure gives: there is "
                f"{', '.join(CELL)}, energy, and the framework descriptors "
                f"{', '.join(series)}")
        values = series[quantity]
        unit = {**QUANTITIES, **FRAME_QUANTITIES}.get(quantity, ("", "°"))[1]
    from ..core.quantities import THERMO_FIELDS
    if quantity in THERMO_FIELDS:            # a field of its own ('volume')
        thermo = Thermodynamics(step=step, time=time, **{quantity: values},
                                units={quantity: unit})
    else:
        thermo = Thermodynamics(step=step, time=time, extra={quantity: values},
                                units={quantity: unit})
    return thermo, unit


# --- what a run was ---------------------------------------------------------------


def parameters_of(folder) -> dict:
    """
    What was varied for the run in `folder`: the manifest the Inputs tab
    writes beside it, else what its folder names say, the outermost first.
    """
    folder = Path(folder)
    for place in (folder, *folder.parents[:3]):
        manifest = place / MANIFEST
        if manifest.is_file():
            try:
                found = json.loads(manifest.read_text()).get("parameters", {})
                if found:
                    return dict(found)
            except (OSError, ValueError):
                pass
    found: dict = {}
    for part in reversed([folder.name] + [p.name for p in folder.parents[:3]]):
        found.update(_from_name(part))
    return found


def write_manifest(folder, parameters: dict) -> Path:
    """Say in a run folder what was varied for it (what Inputs calls)."""
    path = Path(folder) / MANIFEST
    path.write_text(json.dumps({"parameters": parameters}, indent=1, default=str))
    return path


_LEVEL = re.compile(r"^\d+\.(.+)$")


def _from_name(part: str) -> dict:
    """'01.temperature300-pw_cutoff600' -> {'temperature': 300, 'pw_cutoff': 600}."""
    level = _LEVEL.match(part)
    if not level:
        return {}
    found = {}
    for piece in level.group(1).split("-"):
        number = re.match(r"^(?P<name>[A-Za-z][A-Za-z_]*?)_?(?P<value>\d[\d.]*(?:[eE][+-]?\d+)?)$",
                          piece)
        if number:
            found[number.group("name")] = _number(number.group("value"))
            continue
        word = piece.split("_", 1)
        if len(word) == 2:
            found[word[0]] = word[1]
    return found


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return int(number) if number.is_integer() and "." not in str(value) else number


def _converged_at(x, values, tolerance):
    reference = values[-1]
    within = np.abs(values - reference) <= tolerance
    for i in range(len(values)):
        if within[i:].all():
            return float(x[i])
    return None


def _slope_change(x, values) -> dict:
    """
    Where one straight line stops describing the series and two do: the
    break between two segments that fits much better than a single line.
    """
    n = len(x)
    if n < 5:
        return {}
    one = np.polyfit(x, values, 1)
    single = np.sum((np.polyval(one, x) - values) ** 2)
    best, where = None, None
    for k in range(2, n - 1):                       # at least 2 points a side
        left = np.polyfit(x[:k + 1], values[:k + 1], 1)
        right = np.polyfit(x[k:], values[k:], 1)
        sse = (np.sum((np.polyval(left, x[:k + 1]) - values[:k + 1]) ** 2)
               + np.sum((np.polyval(right, x[k:]) - values[k:]) ** 2))
        if best is None or sse < best[0]:
            best, where = (sse, left[0], right[0]), k
    sse, left, right = best
    spread = max(abs(left), abs(right), 1e-300)
    if single > 4.0 * max(sse, 1e-300) and abs(left - right) > 0.3 * spread:
        return {"at": float(x[where]), "left": float(left), "right": float(right)}
    return {}
