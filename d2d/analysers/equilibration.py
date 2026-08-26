"""
Analyser: equilibration

Has this run settled? The question everyone asks of an MD run before using
anything from it, answered off a core Thermodynamics and nothing else::

    report = equilibration(thermo)                     # temperature, potential
    report = equilibration(thermo, ["pressure"], cut=0.2)
    print(report.summary())

For each quantity it gives the mean and how much it wanders, the drift (a
straight line through it, in units per picosecond), where the run appears to
have settled, and whether what is left looks like the bell curve an
equilibrated run gives.

Two things make those numbers honest rather than decorative:

* consecutive frames of an MD run are not independent, so the standard error
  of the mean is not sigma/sqrt(N). The correlation is measured (see
  `statistical_inefficiency`) and the effective number of independent samples
  used instead - usually smaller by one or two orders of magnitude.
* the average of a run that has not equilibrated says nothing, so everything
  is computed after the point where the run settled, not over the whole of it.

Nothing here draws: `plotters.equilibration` takes what this returns.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# How far a mean may sit from another before the two are called different:
# in standard errors of their difference.
TOLERANCE = 2.0

# What a distribution may do and still be called bell-shaped.
SKEW = 0.5
KURTOSIS = 1.0


@dataclass
class Quantity:
    """What became of one quantity along the run."""

    name: str
    unit: str = ""
    mean: float = 0.0
    std: float = 0.0
    error: float = 0.0          # standard error of the mean, correlation and all
    drift: float = 0.0          # the slope of a straight line, per picosecond
    cut: int = 0                # frame the run settled at, 0 for 'from the start'
    cut_at: float = 0.0         # the same on the x axis, usually a time in fs
    end: int | None = None      # frame the average stops at, None for the end
    end_at: float | None = None # the same on the x axis
    n: int = 0                  # frames the average was taken over
    frames: int = 0             # frames the run holds altogether
    independent: float = 0.0    # how many of those count as independent
    skew: float = 0.0
    kurtosis: float = 0.0       # excess: 0 is a gaussian
    settled: bool = True        # whether a cut was found at all
    duration: float = 0.0       # how long the settled part lasts, in ps

    @property
    def gaussian(self) -> bool:
        """Whether what is left looks like the bell curve of a settled run."""
        return abs(self.skew) < SKEW and abs(self.kurtosis) < KURTOSIS

    @property
    def drifting(self) -> bool:
        """
        Whether the drift is large enough to matter.

        Measured against the spread of the quantity itself: a line that walks
        further than one standard deviation over what is left of the run is a
        run still going somewhere.
        """
        return abs(self.drift * self.duration) > self.std if self.std else False

    def summary(self) -> str:
        """The three lines this quantity is worth, for a report."""
        unit = f" {self.unit}" if self.unit else ""
        lines = [
            f"{self.name:<14} {self.mean:.4g} +/- {self.std:.3g}{unit}"
            f"   (mean to within {self.error:.2g})",
            f"{'':<14} drift {self.drift:+.3g}{unit}/ps"
            + ("  - still going somewhere" if self.drifting else ""),
        ]
        total = self.frames or self.cut + self.n
        lines.append(
            f"{'':<14} equilibrated after frame {self.cut} of {total} "
            f"({self.cut / max(total, 1):.0%})"
            + (f", averaged to frame {self.end}" if self.end is not None else "")
            + ("" if self.settled else "  - and what is left still wanders")
        )
        lines.append(
            f"{'':<14} distribution {'gaussian-like' if self.gaussian else 'not gaussian'}"
            f" (skew {self.skew:+.2f}, excess kurtosis {self.kurtosis:+.2f}),"
            f" {self.independent:.0f} independent samples"
        )
        return "\n".join(lines)


@dataclass
class Equilibration:
    """What became of a whole run: one Quantity each, and how to say it."""

    quantities: dict[str, Quantity] = field(default_factory=dict)
    x: str = "time"
    x_unit: str = "fs"
    metadata: dict = field(default_factory=dict)

    def __getitem__(self, name: str) -> Quantity:
        return self.quantities[name]

    def __iter__(self):
        return iter(self.quantities.values())

    @property
    def equilibrated(self) -> bool:
        """Whether every quantity settled and none of them still drifts."""
        return all(q.settled and not q.drifting for q in self)

    def summary(self) -> str:
        """The whole thing as text, for a terminal or a panel."""
        source = self.metadata.get("source", "")
        head = [f"{self.metadata.get('code', '')} {source}".strip(),
                f"verdict: {'equilibrated' if self.equilibrated else 'not settled yet'}",
                ""]
        return "\n".join(head + [q.summary() + "\n" for q in self])


def equilibration(
    thermo,
    quantities=("temperature", "potential"),
    *,
    x: str = "time",
    cut="auto",
    end=None,
) -> Equilibration:
    """
    Look at a run and say whether it has settled.

    Parameters
    ----------
    thermo
        A core Thermodynamics, whatever code it was parsed from.
    quantities
        What to look at. The temperature and the potential energy by default,
        which is what tells an MD run has equilibrated; anything the run holds
        works, and a quantity it does not hold is skipped rather than fatal.
    x
        The quantity the run is measured along, 'time' by default and 'step'
        when a run has no time.
    cut
        Where equilibration ends: 'auto' (default) finds it per quantity - the
        later of `equilibration_cut` and `burn_in`, see `_cut_of` - a fraction
        (0.2 = drop the first fifth), or a frame number.
    end
        Where the averaging stops: None (default) is the end of the run, a
        fraction (0.8 = stop four fifths of the way in), or a frame number.
        What to reach for when the tail of a run should not count - a job that
        was killed, a restart written into the same file.

    Returns
    -------
    Equilibration.
    """
    wanted = [quantities] if isinstance(quantities, str) else list(quantities)
    axis = _axis(thermo, x)

    found = {}
    for name in wanted:
        if not thermo.has(name):
            continue
        values = np.asarray(thermo.get(name), dtype=float)
        found[name] = _look_at(name, values, axis,
                               _unit_of(thermo, name), cut, end)

    if not found:
        raise KeyError(
            f"this run holds none of {', '.join(wanted)}; it holds "
            f"{', '.join(thermo.available())}"
        )

    return Equilibration(found, x=x, x_unit=_unit_of(thermo, x),
                       metadata=dict(getattr(thermo, "metadata", {})))


def _look_at(name, values, axis, unit, cut, end=None) -> Quantity:
    """Everything worth saying about one quantity."""
    stop = averaging_end(values, end)
    start = _cut_of(values[:stop], cut)
    tail, along = values[start:stop], axis[start:stop]

    if not len(tail):
        raise ValueError(
            f"nothing of {name} is left between a cut of {cut!r} and an end "
            f"of {end!r}: the run has {len(values)} frames"
        )

    inefficiency = statistical_inefficiency(tail)
    independent = max(len(tail) / inefficiency, 1.0)
    spread = float(np.std(tail))

    return Quantity(
        name=name,
        unit=unit,
        mean=float(np.mean(tail)),
        std=spread,
        error=spread / np.sqrt(independent),
        drift=drift(along, tail),
        cut=int(start),
        cut_at=float(axis[start]) if len(axis) else 0.0,
        end=None if stop >= len(values) else int(stop),
        end_at=(float(axis[stop - 1]) if len(axis) and stop < len(values)
                else None),
        n=len(tail),
        frames=len(values),
        independent=independent,
        skew=_moment(tail, 3),
        kurtosis=_moment(tail, 4) - 3.0,
        settled=settles(tail),
        duration=_picoseconds(along),
    )


# --- the arithmetic --------------------------------------------------------


def equilibration_cut(values) -> int:
    """
    The frame after which a run holds still, 0 when it does so throughout.

    Found by asking of every candidate cut: how many independent samples are
    left after it? Throwing frames away costs samples, but a transient makes
    everything after it look correlated, so cutting one away wins far more
    than it costs. The cut leaving the most independent samples is therefore
    where the run settled - the standard way of putting it, and one that needs
    no threshold to be chosen.

    A drifting run has its best cut near the end and few samples left, which
    `settles` turns into the verdict; this only says where to start looking.
    """
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < 8:
        return 0

    best, most = 0, -1.0
    for start in _candidates(n):
        tail = values[start:]
        if len(tail) < 4:
            continue
        independent = len(tail) / statistical_inefficiency(tail)
        if independent > most:
            best, most = int(start), independent
    return best


def burn_in(values, blocks: int = 20, tolerance: float = TOLERANCE) -> int:
    """
    Where a run stops trending: the end of the ramp it started with.

    A different question from `equilibration_cut`, which asks where the run
    starts sampling efficiently. A short transient in a slowly wandering run
    barely changes that - and yet no average, and no structure, should come
    out of it. So the run is cut into blocks and the first one whose mean sits
    among the later ones is where the trending stopped.

    0 for a run that never trended, which is what a settled one gives.
    """
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < 4 * blocks:
        return 0

    edges = np.linspace(0, n, blocks + 1).astype(int)
    means = np.array([values[start:stop].mean()
                      for start, stop in zip(edges, edges[1:])])

    for block in range(blocks - 1):
        later = means[block:]
        spread = float(np.std(later[1:] if len(later) > 2 else means))
        if spread == 0 or abs(means[block] - np.median(later)) <= tolerance * spread:
            return int(edges[block])
    return int(edges[blocks // 2])


def settles(values, tolerance: float = TOLERANCE) -> bool:
    """
    Whether a stretch of run holds still: do its two halves agree?

    The means of the first and second half, compared against the error of
    that comparison - the one that counts the correlation between frames, so
    that a slow wander is not mistaken for agreement. This is the verdict on
    what `equilibration_cut` left, not how the cut was found.
    """
    values = np.asarray(values, dtype=float)
    if len(values) < 8:
        return True

    middle = len(values) // 2
    first, second = values[:middle], values[middle:]

    difference = abs(np.mean(first) - np.mean(second))
    error = np.hypot(_error_of(first), _error_of(second))
    return bool(error == 0 or difference <= tolerance * error)


def statistical_inefficiency(values) -> float:
    """
    How many frames of this run one independent sample is worth.

    The classic g = 1 + 2 sum_t (1 - t/N) C(t), summed until the correlation
    first goes negative. A run whose frames are independent gives 1; a run
    printed every step gives a large number, and a standard error worked out
    without it would be too small by its square root.
    """
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < 4:
        return 1.0

    centred = values - values.mean()
    variance = float(np.dot(centred, centred) / n)
    if variance <= 0:
        return 1.0

    # the autocorrelation the fast way: a run of 10^6 frames is no slower
    size = 1 << (2 * n - 1).bit_length()
    spectrum = np.fft.rfft(centred, size)
    correlation = np.fft.irfft(spectrum * np.conjugate(spectrum), size)[:n]
    correlation /= correlation[0]

    total = 0.0
    for lag in range(1, n):
        if correlation[lag] <= 0.0:
            break
        total += (1.0 - lag / n) * correlation[lag]
    return max(1.0 + 2.0 * total, 1.0)


def drift(axis, values) -> float:
    """The slope of a straight line through the run, per picosecond."""
    axis = np.asarray(axis, dtype=float)
    values = np.asarray(values, dtype=float)
    if len(values) < 2 or np.ptp(axis) == 0:
        return 0.0

    slope = float(np.polyfit(axis, values, 1)[0])
    return slope * 1000.0        # the axis is in fs, and a drift is per ps


# --- the small print -------------------------------------------------------


def _cut_of(values, cut) -> int:
    """
    Where to start looking: worked out, or said by the caller.

    Worked out, it is the later of the two things that can be meant by it -
    the same rule `analysers.volume` uses, and for the same reason. On its own
    `equilibration_cut` is fooled by a short, sharp transient in a long run
    that wanders slowly: the ramp is a couple of percent of the frames, so
    dropping it does not buy independent samples and the criterion keeps it,
    even though the ramp is exactly what must not go into an average. `burn_in`
    asks the other question - where did the run stop trending - and the later
    of the two answers is the honest one.
    """
    if isinstance(cut, str):
        if cut.strip().lower() != "auto":
            raise ValueError(f"cut is 'auto', a fraction or a frame, not {cut!r}")
        return max(equilibration_cut(values), burn_in(values))

    if isinstance(cut, float) and 0.0 <= cut < 1.0:
        return int(len(values) * cut)
    return int(cut)


def averaging_end(values, end) -> int:
    """
    Where the averaging stops: the end of the run, or where it was told to.

    The mirror of `_cut_of`, and read the same way: a fraction is a fraction
    of the run, an integer a frame, and a negative one counts from the end.
    """
    n = len(values)
    if end is None or (isinstance(end, str) and end.strip().lower() == "auto"):
        return n
    if isinstance(end, str):
        raise ValueError(f"end is None, a fraction or a frame, not {end!r}")

    if isinstance(end, float) and 0.0 < end <= 1.0:
        stop = int(round(n * end))
    else:
        stop = int(end)
        if stop < 0:
            stop += n
    return max(min(stop, n), 1)


def _candidates(n: int):
    """The cuts worth trying: a grid over the first half of the run."""
    return sorted({0} | {int(n * fraction / 40) for fraction in range(21)})


def _error_of(values) -> float:
    """The standard error of a mean, counting the correlation between frames."""
    if len(values) < 2:
        return float("inf")
    independent = max(len(values) / statistical_inefficiency(values), 1.0)
    return float(np.std(values)) / np.sqrt(independent)


def _moment(values, order: int) -> float:
    """The standardised moment of a distribution, 0 when it has no width."""
    centred = values - values.mean()
    spread = float(np.std(values))
    if spread == 0:
        return 0.0
    return float(np.mean(centred ** order) / spread ** order)


def _axis(thermo, x: str) -> np.ndarray:
    """What the run is measured along, or the frame number when it has none."""
    if thermo.has(x):
        return np.asarray(thermo.get(x), dtype=float)
    return np.arange(len(thermo), dtype=float)


def _unit_of(thermo, name: str) -> str:
    unit_of = getattr(thermo, "unit_of", None)
    return (unit_of(name) if unit_of else "") or ""


def _picoseconds(axis) -> float:
    """How long a stretch of the axis lasts, in picoseconds."""
    return float(np.ptp(axis)) / 1000.0 if len(axis) else 0.0
