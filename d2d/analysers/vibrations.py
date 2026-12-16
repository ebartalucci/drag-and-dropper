"""
Analyser: how the atoms of an MD run vibrate.

    vdos(run)                        vibrational density of states, total and
                                     per element, from the velocities
    vdos(run[1000:], "Pb I")         the same past equilibration, partial DOS
                                     of Pb and I only
    overlap(aimd, mace, "I")         how alike two spectra are, 1 when they are
                                     the same, 0 when they share nothing

The spectrum is the cosine transform of the velocity autocorrelation,

    g(nu) ~ sum_i m_i  integral <v_i(0) . v_i(t)> cos(2 pi nu t) dt,

windowed so that cutting it at a finite lag does not ring. Mass weighted, every
degree of freedom holds kT whatever its mass (equipartition), so the total is
normalised to 3N and each element's share is close to 3 N_element.

Velocities are those of the frames (`arrays['velocities']`, Angstrom/fs) when
the run has them, a CP2K '-vel-1.xyz' or an ASE trajectory; otherwise they are
the central differences of the unwrapped positions, which damp the fastest
modes (X-H stretches) unless the frames are close together. Which one was used
is in `metadata['method']`: compare runs that were treated the same way.

Equilibration is cut by slicing the run, `vdos(run[skip:])`; time comes from
the frames, else from `timestep`, the fs between two frames.
"""
from __future__ import annotations

import warnings

import numpy as np

from ..core.elements import atomic_mass
from ..core.vibrations import VibrationalSpectrum
from .dynamics import _autocorrelation, _symbols, _time, unwrap

INV_FS_TO_CM = 1.0e15 / 2.99792458e10      # 1 fs^-1 in cm^-1
_CHUNK = 512                               # columns per FFT, to bound the memory
_trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy < 2 has only trapz


def velocities(trajectory, *, timestep: float | None = None):
    """
    (v, dt, method): velocities (F, N, 3) in Angstrom/fs, the fs between two
    frames, and 'velocities' or 'finite-difference' for where v came from.
    """
    if len(trajectory) < 4:
        raise ValueError("a spectrum needs a run of more than a few frames")
    time, unit = _time(trajectory, timestep)
    if unit != "fs":
        raise ValueError("the frames carry no time: give `timestep`, the fs "
                         "between two frames")
    steps = np.diff(time)
    dt = float(np.median(steps))
    if np.any(np.abs(steps - dt) > 0.01 * dt):
        warnings.warn("the frames are not evenly spaced in time; the spectrum "
                      f"assumes {dt:g} fs between them", stacklevel=3)

    if trajectory.has("velocities"):
        v = np.asarray(trajectory.get("velocities"), dtype=float)
        return v, dt, "velocities"
    v = np.gradient(unwrap(trajectory), dt, axis=0)
    return v, dt, "finite-difference"


def vdos(trajectory, select=None, *, timestep: float | None = None,
         mass_weighted: bool = True, max_lag: float = 0.5,
         window: str = "hann", smearing: float | None = None,
         remove_drift: bool = True, label: str | None = None
         ) -> VibrationalSpectrum:
    """
    Vibrational density of states of a run, total and per element.

    select
        Elements to keep a partial spectrum of: 'Pb', 'Pb I', ['Pb', 'I'];
        None or 'all' for every element. The total is always of every atom.
    mass_weighted
        Weight each atom by its mass, as the kinetic energy does; without it
        the light atoms take most of the spectrum.
    max_lag
        Longest lag of the autocorrelation, as a fraction of the run. Longer
        lags give sharper peaks out of fewer time origins, so noisier ones.
    window
        'hann' tapers the autocorrelation to zero at max_lag; 'none' cuts it,
        which leaves sinc ripples around every peak.
    smearing
        Gaussian broadening of the spectrum, standard deviation in cm^-1.
    remove_drift
        Take out the velocity of the centre of mass, which carries no
        vibration and would pile up at zero frequency.
    label
        What the spectrum is called in a plot legend.
    """
    v, dt, method = velocities(trajectory, timestep=timestep)
    symbols = _symbols(trajectory.frames[0])
    masses = np.array([atomic_mass(s) or np.nan for s in symbols])
    if np.isnan(masses).any():
        unknown = sorted({str(s) for s, m in zip(symbols, masses) if np.isnan(m)})
        raise ValueError(f"no mass for {', '.join(unknown)}")

    if remove_drift:
        drift = np.einsum("fad,a->fd", v, masses) / masses.sum()
        v = v - drift[:, None, :]

    n_frames, n_atoms = v.shape[:2]
    n_lag = max(4, min(n_frames, int(round(max_lag * n_frames))))
    weights = masses if mass_weighted else np.ones(n_atoms)

    # sum of w_i <v_i(0) . v_i(t)> over the atoms of each element
    elements = list(dict.fromkeys(symbols))
    correlation = {}
    for element in elements:
        atoms = np.flatnonzero([s == element for s in symbols])
        columns = (v[:, atoms, :] * np.sqrt(weights[atoms])[None, :, None]
                   ).reshape(n_frames, -1)
        correlation[element] = sum(
            _autocorrelation(columns[:, i:i + _CHUNK]).sum(axis=1)[:n_lag]
            for i in range(0, columns.shape[1], _CHUNK))
    correlation["total"] = sum(correlation[e] for e in elements)

    taper = _window(window, n_lag)
    frequency, spectra = None, {}
    for name, c in correlation.items():
        frequency, spectra[name] = _cosine_transform(c * taper, dt)
    if smearing:
        spectra = {k: _smear(g, frequency, smearing) for k, g in spectra.items()}

    # one factor for every curve, so the partials still add up to the total
    scale = 3 * n_atoms / _trapz(spectra["total"], frequency)
    spectra = {k: g * scale for k, g in spectra.items()}

    wanted = _wanted(select, elements)
    return VibrationalSpectrum(
        frequency=frequency,
        total=spectra["total"],
        partial={e: spectra[e] for e in wanted},
        lag=np.arange(n_lag) * dt,
        vacf={k: correlation[k] / correlation[k][0]
              for k in ["total", *wanted]},
        metadata={
            "label": label,
            "method": method,
            "mass_weighted": mass_weighted,
            "window": window,
            "smearing": smearing,
            "timestep": dt,
            "n_frames": n_frames,
            "n_atoms": n_atoms,
            "max_lag": n_lag * dt,
            "resolution": INV_FS_TO_CM / (2 * n_lag * dt),
            "nyquist": INV_FS_TO_CM / (2 * dt),
            "source": trajectory.metadata.get("pos")
                      or trajectory.metadata.get("source"),
        },
    )


def overlap(a: VibrationalSpectrum, b: VibrationalSpectrum,
            name: str = "total", *, fmax: float | None = None) -> float:
    """
    1 - (1/2) integral |g_a - g_b| of the two spectra, each normalised to unit
    area over the frequencies both cover (up to `fmax`, cm^-1): 1 when they
    are the same, 0 when they share no frequency.
    """
    ga, gb = a.get(name), b.get(name)
    if ga is None or gb is None:
        raise KeyError(f"both spectra need a {name!r} curve")
    top = min(a.frequency[-1], b.frequency[-1], fmax or np.inf)
    keep = a.frequency <= top
    nu = a.frequency[keep]
    ga = ga[keep]
    gb = np.interp(nu, b.frequency, gb)
    ga = ga / _trapz(ga, nu)
    gb = gb / _trapz(gb, nu)
    return float(1.0 - 0.5 * _trapz(np.abs(ga - gb), nu))


# --- helpers ---------------------------------------------------------------------


def _window(kind: str, n: int) -> np.ndarray:
    if kind in (None, "none"):
        return np.ones(n)
    if kind == "hann":
        return 0.5 * (1.0 + np.cos(np.pi * np.arange(n) / n))
    raise ValueError(f"no window {kind!r}; there is 'hann' and 'none'")


def _cosine_transform(c: np.ndarray, dt: float):
    """(nu in cm^-1, g): the transform of c taken as an even function of t."""
    even = np.concatenate([c, [0.0], c[:0:-1]])      # c(-t) = c(t)
    g = np.fft.rfft(even).real * dt
    return np.fft.rfftfreq(len(even), dt) * INV_FS_TO_CM, g


def _smear(g: np.ndarray, nu: np.ndarray, sigma: float) -> np.ndarray:
    step = nu[1] - nu[0]
    half = int(np.ceil(4 * sigma / step))
    x = np.arange(-half, half + 1) * step
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    padded = np.concatenate([g[half:0:-1], g, g[-2:-half - 2:-1]])  # mirror the ends
    return np.convolve(padded, kernel / kernel.sum(), mode="valid")


def _wanted(select, elements) -> list[str]:
    if select is None:
        return elements
    names = select.replace(",", " ").split() if isinstance(select, str) else list(select)
    if [n.lower() for n in names] == ["all"]:
        return elements
    by_lower = {e.lower(): e for e in elements}
    missing = [n for n in names if n.lower() not in by_lower]
    if missing:
        raise ValueError(f"there is no {', '.join(missing)} in this run; "
                         f"it has {', '.join(elements)}")
    return [by_lower[n.lower()] for n in names]
