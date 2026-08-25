"""
Analyser: band alignment

Where the band edges of one calculation sit relative to another's, and to the
vacuum - the thing a planar-averaged electrostatic potential is computed for.

The problem it solves is that a DFT eigenvalue has no absolute meaning. Two
calculations put their zero wherever their own electrostatics happened to fall,
so a VBM from a bulk cell and a vacuum level from a slab cannot be subtracted
as they stand. What *is* transferable is the band edge measured against the
average electrostatic potential of the material around it, and that average is
the same quantity in both calculations. So::

    bulk = reference(bulk_potential, method="whole", vbm=-4.31, cbm=-1.61)
    slab = reference(slab_potential,  method="plateau", fermi=-5.21)
    lineup = align(bulk, slab)
    print(lineup.describe())

    lineup.delta_v                # what moves the slab onto the bulk's zero
    lineup.ionization_potential   # bulk VBM below the slab's vacuum, eV
    lineup.delta_p                # how much the slab's surface moves vacuum

Three steps, and each is its own function so any one of them can be checked:

1. `plane_minima` finds the atomic planes in a profile, which is what says
   where the material is and where the vacuum starts;
2. `average_potential` takes the electrostatic reference of a calculation -
   over the whole cell for a bulk, over an interior plateau for a slab, or as
   a proper `macroscopic_average` when the layers are thick enough to have one;
3. `align` subtracts, and reports every difference that means something.

It works off `core.electronic.ElectrostaticPotential` and plain numbers, so it
does not care which code produced either side. `plotters.alignment` draws what
it finds; nothing here draws.

This is the library form of the plot_hartree_cube.py / calculate_wf scripts,
with their fixed peak indices and hand-tuned cutoffs turned into arguments that
default to something defensible.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.electronic import ElectrostaticPotential

# How a calculation's electrostatic reference can be taken.
METHODS = ("whole", "plateau", "window", "macroscopic")


# ------------------------------------------------------------ the profile itself


def _profile_of(potential) -> tuple[np.ndarray, np.ndarray]:
    """(profile, coordinates) of whatever was passed: a potential or an array."""
    if isinstance(potential, ElectrostaticPotential):
        return potential.profile, potential.coordinates
    profile = np.asarray(potential, dtype=float).ravel()
    return profile, np.arange(len(profile), dtype=float)


def plane_minima(potential, cutoff: float | None = None) -> np.ndarray:
    """
    Where the atomic planes are: the indices of the minima of a planar profile.

    An atom sits at the bottom of a well in the electrostatic potential, so a
    slab's profile is a run of deep minima - one per plane of atoms - with a
    flat stretch of vacuum on either side. Those minima are what says which
    part of the cell is material, and therefore over what the interior average
    of `average_potential` should be taken.

    One minimum is returned per excursion below `cutoff`, so a plane whose well
    is itself a little bumpy still counts once.

    Parameters
    ----------
    potential
        An ElectrostaticPotential, or the profile as a plain array.
    cutoff
        A minimum only counts if the profile goes below this, in eV. Default is
        halfway between the deepest point of the profile and its highest, which
        picks out the atomic wells and ignores the ripple in the vacuum;
        override it when a particular set of planes is wanted.

    Returns
    -------
    (M,) int array of indices into the profile.
    """
    profile, _ = _profile_of(potential)
    if cutoff is None:
        cutoff = float(profile.min() + 0.5 * (profile.max() - profile.min()))

    minima: list[int] = []
    last = profile[0]
    looking = True
    for i, value in enumerate(profile):
        if not looking and value > cutoff:
            looking = True          # out of the last well, ready for the next
        if looking:
            if value > last and value < cutoff:
                minima.append(i - 1)
                looking = False
            last = value
    return np.array(minima, dtype=int)


def macroscopic_average(potential, period: float, second: float | None = None
                        ) -> np.ndarray:
    """
    The macroscopic average of a planar profile: it convolved with a square
    window one lattice period wide.

    The planar average still oscillates with every atomic plane it crosses, so
    reading a number off it means picking a point, and which point changes the
    answer. Averaging over exactly one period of the oscillation removes it and
    leaves a curve that is genuinely flat inside a bulk-like region - the
    standard construction (Baldereschi et al., Junquera et al.), and the honest
    way to take the reference when there is enough material to have a period.

    Parameters
    ----------
    potential
        An ElectrostaticPotential, or the profile as a plain array (in which
        case `period` is in points rather than Angstrom).
    period
        Width of the window, in Angstrom - the interlayer spacing, which
        `layer_spacing` will estimate from the profile itself.
    second
        A second window, applied after the first. This is what a junction
        between two materials of different periods needs: one window per
        period, so both oscillations go.

    Returns
    -------
    (N,) array, the same length as the profile.
    """
    profile, coordinates = _profile_of(potential)
    spacing = _spacing_of(potential, coordinates)

    smoothed = _window(profile, period, spacing)
    if second is not None:
        smoothed = _window(smoothed, second, spacing)
    return smoothed


def _window(profile: np.ndarray, width: float, spacing: float) -> np.ndarray:
    """One square-window convolution, wrapped around: the cell is periodic."""
    n = max(int(round(width / spacing)), 1)
    if n >= len(profile):
        return np.full_like(profile, profile.mean())
    kernel = np.ones(n) / n
    # pad by wrapping so the two ends of the cell see each other, as they do
    padded = np.concatenate([profile[-n:], profile, profile[:n]])
    return np.convolve(padded, kernel, mode="same")[n:n + len(profile)]


def layer_spacing(potential, cutoff: float | None = None) -> float | None:
    """
    The period of a profile's oscillation, as the mean distance between the
    atomic planes `plane_minima` finds - what `macroscopic_average` wants for
    its window. None when there are fewer than two planes to measure between.
    """
    profile, coordinates = _profile_of(potential)
    planes = plane_minima(potential, cutoff)
    if len(planes) < 2:
        return None
    return float(np.mean(np.diff(coordinates[planes])))


def _spacing_of(potential, coordinates: np.ndarray) -> float:
    if isinstance(potential, ElectrostaticPotential):
        return potential.spacing
    return float(coordinates[1] - coordinates[0]) if len(coordinates) > 1 else 1.0


# ------------------------------------------------------- one side of an alignment


@dataclass
class PotentialReference:
    """
    What one calculation contributes to an alignment.

    Two numbers do the work: `average`, the electrostatic reference the band
    edges are measured against, and `vacuum`, where the potential settles far
    from the surface. Everything the calculation knows about its own levels -
    `vbm`, `cbm`, `fermi` - is carried along so `align` can put them somewhere.
    """

    name: str = ""
    average: float = 0.0                  # electrostatic reference, eV
    method: str = "whole"                 # how it was taken
    window: tuple | None = None           # the z-range it was taken over, Angstrom
    planes: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))

    vacuum: float | None = None           # the vacuum level this side reports
    vacuum_left: float | None = None      # and each face separately, which differ
    vacuum_right: float | None = None     # when the slab carries a dipole

    vbm: float | None = None              # the levels, on this calculation's own zero
    cbm: float | None = None
    fermi: float | None = None

    potential: ElectrostaticPotential | None = None
    macroscopic: np.ndarray | None = None  # the macroscopic average, when taken

    @property
    def band_gap(self) -> float | None:
        if self.vbm is None or self.cbm is None:
            return None
        return self.cbm - self.vbm

    @property
    def work_function(self) -> float | None:
        """Vacuum level above the Fermi level, eV; None without both."""
        if self.vacuum is None or self.fermi is None:
            return None
        return self.vacuum - self.fermi

    @property
    def dipole(self) -> float | None:
        """
        How far apart the two faces put the vacuum, eV.

        Zero for a symmetric slab. Anything else is a net dipole across it, and
        means the work function depends on which face is being asked about.
        """
        if self.vacuum_left is None or self.vacuum_right is None:
            return None
        return self.vacuum_right - self.vacuum_left

    def describe(self) -> str:
        lines = [f"{self.name or 'calculation'}:",
                 f"  average potential ({self.method})   {self.average:9.3f} eV"]
        if self.window is not None:
            lines[-1] += f"   over z = {self.window[0]:.2f}-{self.window[1]:.2f} A"
        if self.vacuum is not None:
            lines.append(f"  vacuum level                    {self.vacuum:9.3f} eV")
        if (self.vacuum is not None and self.dipole is not None
                and abs(self.dipole) > 1e-3):
            lines.append(f"  the two faces differ by         {self.dipole:9.3f} eV"
                         f"   (a dipole across the slab)")
        if self.work_function is not None:
            lines.append(f"  work function                   "
                         f"{self.work_function:9.3f} eV")
        if self.band_gap is not None:
            lines.append(f"  band gap                        "
                         f"{self.band_gap:9.3f} eV")
        return "\n".join(lines)


def reference(
    potential,
    *,
    method: str = "plateau",
    window: tuple | None = None,
    planes: tuple = (1, -2),
    cutoff: float | None = None,
    period: float | None = None,
    vacuum: str | float | None = "auto",
    vbm: float | None = None,
    cbm: float | None = None,
    fermi: float | None = None,
    band_gap: float | None = None,
    levels=None,
    name: str | None = None,
) -> PotentialReference:
    """
    Reduce one calculation's planar potential to what an alignment needs.

    Parameters
    ----------
    potential
        An ElectrostaticPotential - what `parse("cube", "potential", ...)`
        gives - or the profile as a plain array.
    method
        How the electrostatic reference is taken:

        'whole'       the mean of the entire cell. The right thing for a true
                      bulk cell, where it is exact: the planar average of a
                      neutral periodic cell integrates to zero, so this is the
                      calculation's own electrostatic zero and nothing is
                      chosen by hand. Meaningless for a slab, whose mean is
                      whatever fraction of the cell happens to be vacuum.
        'plateau'     the mean between two atomic planes, `planes` saying
                      which. The workaday choice for a slab.
        'window'      the mean over `window`, a (z_start, z_end) in Angstrom.
                      The most transparent one: say where the interior is.
        'macroscopic' the macroscopic average (see `macroscopic_average`) read
                      at the middle of the interior. Use it when the slab has
                      enough layers for its middle to be bulk-like; it is
                      insensitive to exactly where the middle is taken, which
                      the other three are not.
    window
        (z_start, z_end) in Angstrom for method='window', and the region
        'macroscopic' reads its value in the middle of. Ignored otherwise.
    planes
        For method='plateau': which two of the atomic planes to average
        between, as indices into what `plane_minima` found. Negative counts
        from the end, so the default (1, -2) drops the outermost plane on each
        side - those are the surface, not the interior.
    cutoff
        Passed to `plane_minima`; see there.
    period
        Window width for method='macroscopic', in Angstrom. Default is the
        mean plane spacing of the profile itself.
    vacuum
        Where the vacuum level is read:

        'auto'   the higher of the two faces - the usual reading, and the one
                 that matters for an electron leaving the surface. With
                 method='whole' it is None instead: taking the reference over
                 the whole cell says the cell is bulk, and a bulk cell has no
                 vacuum in it to read.
        'left'   / 'right'  the plateau outside the first / last atomic plane.
                 Pick a face by hand when the slab carries a dipole and the
                 two are different; 'right' is the outward face of a slab
                 whose passivator is at the top.
        'max'    the highest point of the profile, wherever it falls
        a number the vacuum level, already known
        None     the profile has no vacuum in it - a bulk cell
    vbm, cbm, fermi
        This calculation's own levels, in eV on its own zero, as its band
        structure or DOS reports them.
    band_gap
        Given with `fermi` and no `vbm`, the Fermi level is taken to be the
        valence band maximum and the conduction band put a gap above it -
        which is what a gapped system with no explicit VBM printed amounts to.
    levels
        An ElectronicStructure to read `vbm`, `cbm` and `fermi` off, for the
        common case where the band structure was parsed anyway. Anything
        passed explicitly wins over it.
    name
        What to call this side in a report or a plot.
    """
    if method not in METHODS:
        raise ValueError(
            f"{method!r} is not a way to take the reference; use one of "
            f"{', '.join(METHODS)}"
        )
    profile, coordinates = _profile_of(potential)
    vbm, cbm, fermi = _levels(levels, vbm, cbm, fermi, band_gap)

    found = plane_minima(potential, cutoff)
    spacing = _spacing_of(potential, coordinates)
    macroscopic = None

    if method == "whole":
        average = float(profile.mean())
        taken = (float(coordinates[0]), float(coordinates[-1] + spacing))
    elif method == "window":
        if window is None:
            raise ValueError("method='window' needs window=(z_start, z_end)")
        average, taken = _window_average(profile, coordinates, window)
    elif method == "plateau":
        taken = _plateau(coordinates, found, planes)
        average, taken = _window_average(profile, coordinates, taken)
    else:                                    # macroscopic
        if period is None:
            period = layer_spacing(potential, cutoff)
        if not period:
            raise ValueError(
                "method='macroscopic' needs a period to average over, and the "
                "profile has too few atomic planes to measure one; pass "
                "period= in Angstrom"
            )
        macroscopic = macroscopic_average(potential, period)
        taken = window if window is not None else _plateau(coordinates, found, planes)
        average, taken = _window_average(macroscopic, coordinates, taken)

    left, right = _vacuum_faces(profile, found)
    if vacuum == "auto" and method == "whole":
        vacuum = None                    # a bulk cell has no vacuum to read
    return PotentialReference(
        name=name if name is not None else _name_of(potential),
        average=average,
        method=method,
        window=taken,
        planes=coordinates[found] if len(found) else np.zeros(0),
        vacuum=_vacuum(profile, vacuum, left, right),
        vacuum_left=left,
        vacuum_right=right,
        vbm=vbm, cbm=cbm, fermi=fermi,
        potential=potential if isinstance(potential, ElectrostaticPotential) else None,
        macroscopic=macroscopic,
    )


def _levels(levels, vbm, cbm, fermi, band_gap):
    """This side's band edges, from whatever the caller gave."""
    if levels is not None:
        vbm = levels.vbm if vbm is None else vbm
        cbm = levels.cbm if cbm is None else cbm
        fermi = levels.fermi_level if fermi is None else fermi
    if vbm is None and fermi is not None and band_gap is not None:
        vbm = fermi                       # the Fermi level sits at the VBM
    if cbm is None and vbm is not None and band_gap is not None:
        cbm = vbm + band_gap
    return vbm, cbm, fermi


def _plateau(coordinates, found, planes) -> tuple[float, float]:
    """The z-range between two of the atomic planes, by their indices."""
    start, end = planes
    if len(found) < 2:
        raise ValueError(
            "method='plateau' needs at least two atomic planes and the "
            "profile has "
            f"{len(found)}; give the interior directly with method='window', "
            "or loosen cutoff="
        )
    try:
        first, last = coordinates[found[start]], coordinates[found[end]]
    except IndexError:
        raise IndexError(
            f"planes={planes} but only {len(found)} atomic planes were found; "
            f"they are at z = "
            f"{', '.join(f'{z:.2f}' for z in coordinates[found])} A"
        ) from None
    if first > last:
        first, last = last, first
    return float(first), float(last)


def _window_average(profile, coordinates, window) -> tuple[float, tuple]:
    """The mean of the profile between two z, and the z it really covered."""
    low, high = sorted(float(z) for z in window)
    inside = (coordinates >= low) & (coordinates <= high)
    if not inside.any():
        raise ValueError(
            f"nothing of the profile lies between z = {low:.2f} and "
            f"{high:.2f} A; it runs from {coordinates[0]:.2f} to "
            f"{coordinates[-1]:.2f} A"
        )
    return float(profile[inside].mean()), (low, high)


def _vacuum_faces(profile, found) -> tuple[float | None, float | None]:
    """
    The plateau outside each of the outermost atomic planes.

    A slab with a dipole across it has a different vacuum level on each side,
    and which one is wanted depends on which face the electron leaves from, so
    both are kept and neither is chosen here.
    """
    if len(found) == 0:
        return None, None
    before, after = profile[:found[0]], profile[found[-1] + 1:]
    return (float(before.max()) if before.size else None,
            float(after.max()) if after.size else None)


def _vacuum(profile, how, left, right) -> float | None:
    if how is None:
        return None
    if isinstance(how, (int, float)) and not isinstance(how, bool):
        return float(how)
    how = str(how).strip().lower()
    if how == "max":
        return float(profile.max())
    if how == "left":
        return left
    if how == "right":
        return right
    if how == "auto":
        faces = [v for v in (left, right) if v is not None]
        return max(faces) if faces else float(profile.max())
    raise ValueError(
        f"{how!r} is not a way to read the vacuum level; use 'auto', 'left', "
        f"'right', 'max', a number, or None for a cell that has no vacuum"
    )


def _name_of(potential) -> str:
    return getattr(potential, "name", "") or ""


# --------------------------------------------------------------- the alignment


@dataclass
class Alignment:
    """
    Two calculations put on one energy scale, and every difference that means
    something once they are.

    `delta_v` is the whole of it: the shift that shares out the two
    electrostatic references. Everything else follows from applying it.
    """

    bulk: PotentialReference
    slab: PotentialReference

    delta_v: float = 0.0                  # bulk.average - slab.average
    aligned_vacuum: float | None = None   # the slab's vacuum on the bulk's zero
    delta_p: float | None = None          # and how far that is from the bulk's

    vbm_vs_vacuum: float | None = None    # bulk VBM below the slab's vacuum
    cbm_vs_vacuum: float | None = None
    valence_offset: float | None = None   # slab VBM - bulk VBM, once aligned
    conduction_offset: float | None = None
    fermi_offset: float | None = None     # and the same for the Fermi levels

    def __post_init__(self):
        self.delta_v = float(self.bulk.average - self.slab.average)

        if self.slab.vacuum is not None:
            self.aligned_vacuum = self.slab.vacuum + self.delta_v
            if self.bulk.vacuum is not None:
                self.delta_p = self.aligned_vacuum - self.bulk.vacuum

        # The transferable quantity is the edge measured from the local
        # average potential; adding the slab's average puts it on the slab's
        # zero, where its vacuum level also lives.
        if self.bulk.vbm is not None and self.slab.vacuum is not None:
            on_slab = (self.bulk.vbm - self.bulk.average) + self.slab.average
            self.vbm_vs_vacuum = on_slab - self.slab.vacuum
        if self.bulk.cbm is not None and self.slab.vacuum is not None:
            on_slab = (self.bulk.cbm - self.bulk.average) + self.slab.average
            self.cbm_vs_vacuum = on_slab - self.slab.vacuum

        if self.bulk.vbm is not None and self.slab.vbm is not None:
            self.valence_offset = ((self.slab.vbm - self.slab.average)
                                   - (self.bulk.vbm - self.bulk.average))
        if self.bulk.cbm is not None and self.slab.cbm is not None:
            self.conduction_offset = ((self.slab.cbm - self.slab.average)
                                      - (self.bulk.cbm - self.bulk.average))
        if self.bulk.fermi is not None and self.slab.fermi is not None:
            self.fermi_offset = ((self.slab.fermi - self.slab.average)
                                 - (self.bulk.fermi - self.bulk.average))

    @property
    def ionization_potential(self) -> float | None:
        """Work needed to take an electron from the VBM to the vacuum, eV."""
        return None if self.vbm_vs_vacuum is None else -self.vbm_vs_vacuum

    @property
    def electron_affinity(self) -> float | None:
        """How far the CBM sits below the vacuum level, eV."""
        return None if self.cbm_vs_vacuum is None else -self.cbm_vs_vacuum

    @property
    def delta_work_function(self) -> float | None:
        """
        How much the slab's surface moves the work function, eV.

        With only the potentials it is `delta_p`: two slabs of the same
        material share an interior, so on the common reference their Fermi
        levels coincide and the whole of the change is in where they put the
        vacuum. That is what the plot_hartree_cube.py scripts reported.

        With both Fermi levels given it is their work functions' difference
        instead, each taken inside its own calculation, where the vacuum and
        the Fermi level are already on one zero and no alignment is needed.
        That is the stronger statement, and the two differ by exactly
        `fermi_offset` - so a `fermi_offset` far from zero means the two
        interiors are not as alike as the alignment assumed, or that a
        reference window is in the wrong place.
        """
        if (self.slab.work_function is not None
                and self.bulk.work_function is not None):
            return self.slab.work_function - self.bulk.work_function
        return self.delta_p

    @property
    def from_fermi_levels(self) -> bool:
        """Whether `delta_work_function` came from the two Fermi levels."""
        return (self.slab.work_function is not None
                and self.bulk.work_function is not None)

    def aligned_profile(self) -> ElectrostaticPotential | None:
        """The slab's potential moved onto the bulk's zero, ready to draw."""
        if self.slab.potential is None:
            return None
        return self.slab.potential.shifted(self.delta_v)

    @property
    def values(self) -> dict:
        """Everything that came out, as plain numbers, for a script."""
        return {
            "delta_v": self.delta_v,
            "aligned_vacuum": self.aligned_vacuum,
            "delta_p": self.delta_p,
            "vbm_vs_vacuum": self.vbm_vs_vacuum,
            "cbm_vs_vacuum": self.cbm_vs_vacuum,
            "ionization_potential": self.ionization_potential,
            "electron_affinity": self.electron_affinity,
            "valence_offset": self.valence_offset,
            "conduction_offset": self.conduction_offset,
            "fermi_offset": self.fermi_offset,
            "delta_work_function": self.delta_work_function,
            "work_function_bulk": self.bulk.work_function,
            "work_function_slab": self.slab.work_function,
        }

    def describe(self) -> str:
        """What was found, in words and numbers."""
        lines = [self.bulk.describe(), self.slab.describe(), "alignment:"]

        def row(label, value, note=""):
            if value is not None:
                lines.append(f"  {label:<32}{value:9.3f} eV"
                             + (f"   {note}" if note else ""))

        row("shift onto the bulk reference", self.delta_v, "(delta_V)")
        row("slab vacuum, aligned", self.aligned_vacuum)
        row("vacuum level moves by", self.delta_p, "(delta_P)")
        row("work function changes by", self.delta_work_function,
            "(from both Fermi levels)" if self.from_fermi_levels
            else "(= delta_P)")
        row("Fermi levels differ by", self.fermi_offset,
            "(once aligned; delta_P assumes 0)")
        row("ionization potential", self.ionization_potential)
        row("electron affinity", self.electron_affinity)
        row("valence band offset", self.valence_offset)
        row("conduction band offset", self.conduction_offset)
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.describe()


def align(bulk, slab, **how) -> Alignment:
    """
    Put two calculations on one energy scale.

    Parameters
    ----------
    bulk
        The side that provides the electrostatic reference: a true bulk cell,
        or the pristine slab a modified one is being compared against. A
        PotentialReference, or an ElectrostaticPotential to make one from.
    slab
        The side being aligned onto it - the surface, the interface, the
        passivated slab - and the one whose vacuum level the band edges end up
        measured against. Same two forms.
    **how
        Passed to `reference` for whichever of the two was given as a raw
        potential. Since the two sides usually want different settings - a
        bulk cell averages over the whole cell, a slab over its interior -
        prefix them `bulk_` and `slab_` to send them one way only::

            align(bulk_cube, slab_cube, bulk_method="whole",
                  slab_method="plateau", slab_vacuum="right")

    Returns
    -------
    An Alignment. `describe()` says what it found, `values` gives the numbers,
    and `plotters.alignment.plot_alignment` draws it.
    """
    bulk_how = {k[len("bulk_"):]: v for k, v in how.items() if k.startswith("bulk_")}
    slab_how = {k[len("slab_"):]: v for k, v in how.items() if k.startswith("slab_")}
    shared = {k: v for k, v in how.items()
              if not k.startswith(("bulk_", "slab_"))}

    bulk = _as_reference(bulk, {**shared, **bulk_how}, "bulk")
    slab = _as_reference(slab, {**shared, **slab_how}, "slab")
    return Alignment(bulk=bulk, slab=slab)


def _as_reference(side, how: dict, which: str) -> PotentialReference:
    if isinstance(side, PotentialReference):
        if how:
            raise TypeError(
                f"{which} is already a PotentialReference, so it cannot also "
                f"take {', '.join(sorted(how))}; pass those to reference() "
                f"when you make it"
            )
        return side
    how.setdefault("name", which)
    return reference(side, **how)
