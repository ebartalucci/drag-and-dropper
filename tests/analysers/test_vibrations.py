"""
Tests for the vibrational density of states, against answers known by
construction: atoms oscillating at a known frequency put the peak there, the
partial spectra add up to the total, mass weighting gives every degree of
freedom the same share, and a spectrum overlaps itself fully.
"""
import numpy as np
import pytest

from d2d.analysers.vibrations import INV_FS_TO_CM, overlap, vdos, velocities
from d2d.core.structure import Structure
from d2d.core.trajectory import Trajectory
from d2d.core.units import convert
from d2d.core.vibrations import VibrationalSpectrum

DT = 1.0                 # fs between frames
L = 30.0


def oscillators(freqs={"Pb": 100.0, "I": 400.0}, n=4, frames=2000,
                velocities_on=True, seed=0):
    """n atoms per element, each a harmonic oscillator at its element's
    frequency (cm^-1), with equal kinetic energy per atom: v ~ 1/sqrt(m)."""
    from d2d.core.elements import atomic_mass
    rng = np.random.default_rng(seed)
    species = [e for e in freqs for _ in range(n)]
    nu = np.array([freqs[e] for e in species]) / INV_FS_TO_CM     # fs^-1
    w = 2 * np.pi * nu
    amp = 1.0 / np.sqrt([atomic_mass(e) for e in species]) / w     # v_max ~ 1/sqrt(m)
    phase = rng.uniform(0, 2 * np.pi, (len(species), 3))
    centre = rng.uniform(5, L - 5, (len(species), 3))
    t = np.arange(frames) * DT
    arg = w[None, :, None] * t[:, None, None] + phase[None]
    x = centre[None] + amp[None, :, None] * np.sin(arg)
    v = amp[None, :, None] * w[None, :, None] * np.cos(arg)
    run = []
    for f in range(frames):
        s = Structure(species=species, positions=x[f], cell=np.eye(3) * L,
                      pbc=True, info={"time": float(t[f])})
        if velocities_on:
            s.set_array("velocities", v[f])
        run.append(s)
    return Trajectory(run)


def peak(spectrum, name):
    return spectrum.frequency[np.argmax(spectrum.get(name))]


def test_each_element_peaks_at_its_own_frequency():
    s = vdos(oscillators(), remove_drift=False)
    assert peak(s, "Pb") == pytest.approx(100.0, abs=s.metadata["resolution"] * 2)
    assert peak(s, "I") == pytest.approx(400.0, abs=s.metadata["resolution"] * 2)
    assert s.metadata["method"] == "velocities"


def test_partials_add_up_to_the_total_which_holds_3n_states():
    s = vdos(oscillators())
    assert np.allclose(s.partial["Pb"] + s.partial["I"], s.total)
    assert np.trapezoid(s.total, s.frequency) == pytest.approx(3 * 8)


def test_mass_weighting_gives_every_degree_of_freedom_the_same_share():
    s = vdos(oscillators(), remove_drift=False)
    shares = {e: np.trapezoid(g, s.frequency) for e, g in s.partial.items()}
    assert shares["Pb"] == pytest.approx(12, rel=0.05)
    assert shares["I"] == pytest.approx(12, rel=0.05)


def test_finite_differences_find_the_same_peaks_without_velocities():
    s = vdos(oscillators(velocities_on=False), remove_drift=False)
    assert s.metadata["method"] == "finite-difference"
    assert peak(s, "Pb") == pytest.approx(100.0, abs=s.metadata["resolution"] * 2)
    assert peak(s, "I") == pytest.approx(400.0, abs=s.metadata["resolution"] * 2)


def test_select_keeps_only_the_asked_elements_and_refuses_absent_ones():
    run = oscillators()
    assert vdos(run, "i").elements == ["I"]
    with pytest.raises(ValueError):
        vdos(run, "Cs")


def test_a_run_without_time_needs_a_timestep():
    run = oscillators(frames=50)
    for frame in run:
        frame.info.pop("time")
    with pytest.raises(ValueError):
        velocities(run)
    v, dt, _ = velocities(run, timestep=2.0)
    assert dt == 2.0 and v.shape == (50, 8, 3)


def test_overlap_is_one_for_a_spectrum_and_itself_and_less_for_another():
    a = vdos(oscillators())
    b = vdos(oscillators(freqs={"Pb": 150.0, "I": 400.0}))
    assert overlap(a, a) == pytest.approx(1.0)
    assert overlap(a, b, "I") > 0.9
    assert overlap(a, b, "Pb") < 0.5


def test_the_core_spectrum_checks_its_curves_and_converts_its_axis():
    s = VibrationalSpectrum(frequency=[0, 100, 200], total=[0, 1, 0],
                            partial={"I": [0, 1, 0]})
    assert s.frequency_in("THz")[1] == pytest.approx(2.99792458)
    assert list(s.curves()) == ["total", "I"]
    with pytest.raises(ValueError):
        VibrationalSpectrum(frequency=[0, 1], total=[0, 1, 2])


def test_cp2k_velocities_are_converted_to_angstrom_per_fs():
    assert convert(1.0, "bohr/au_t", "velocity") == pytest.approx(21.8769, rel=1e-5)


def test_the_plotters_take_any_number_of_runs():
    import matplotlib
    matplotlib.use("Agg")
    from d2d.plotters import plot_vacf, plot_vdos
    runs = [vdos(oscillators(seed=i), label=f"run {i}") for i in range(3)]
    fig = plot_vdos(runs, xlim=(0, 600))
    assert len(fig.axes) == 3                     # total, Pb, I
    assert len(fig.axes[1].lines) == 3 + 1        # three runs and the zero line
    fig = plot_vacf(runs[:1], elements="I")
    assert len(fig.axes) == 2
