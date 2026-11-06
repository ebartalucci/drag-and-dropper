"""
Tests for the dynamics, against answers known by construction: a random walk
of known step diffuses with D = sigma^2 / 2 per axis, an ideal gas has
g(r) = 1, a cubic perovskite has six iodides at a/2 from each lead, and a
molecule turning at a fixed rate decorrelates as cos(omega t).
"""
import numpy as np
import pytest

from d2d.analysers.dynamics import (
    FS_A2_TO_CM2_S,
    find_molecules,
    msd,
    orientation,
    rdf,
    unwrap,
)
from d2d.core.structure import Structure
from d2d.core.trajectory import Trajectory

L = 20.0


def walk(n=300, frames=800, sigma=0.05, seed=0):
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.normal(0, sigma, (frames, n, 3)), axis=0) \
        + rng.random((1, n, 3)) * L
    run = Trajectory([Structure(species=["I"] * n, positions=x[t] % L,
                                cell=np.eye(3) * L, pbc=True,
                                info={"time": float(t)}) for t in range(frames)])
    return run, x


def test_unwrapping_gives_back_the_path_through_the_box():
    run, x = walk(frames=200)
    u = unwrap(run)
    assert np.allclose(u - u[0], x - x[0])


def test_a_random_walk_diffuses_as_its_step_says():
    run, x = walk()
    result = msd(run, "I", remove_drift=False, fit=(0.02, 0.2))
    lag = 50
    brute = np.mean(np.sum((x[lag:] - x[:-lag]) ** 2, axis=2))
    assert result.msd["I"][lag] == pytest.approx(brute, rel=1e-9)
    assert result.diffusion["I"] == pytest.approx(0.05 ** 2 / 2 * FS_A2_TO_CM2_S,
                                                  rel=0.1)
    assert "cm²/s" in result.summary


def test_a_box_that_only_breathes_moves_nothing_far():
    rng = np.random.default_rng(1)
    fractional = rng.random((100, 3))
    frames = []
    for t in range(200):
        cell = np.eye(3) * L * (1 + 0.02 * np.sin(t / 20))
        frames.append(Structure(species=["I"] * 100, positions=fractional @ cell,
                                cell=cell, pbc=True, info={"time": float(t)}))
    walking, _ = walk(n=100, frames=200)
    still = msd(Trajectory(frames), "I").diffusion["I"]
    moving = msd(walking, "I").diffusion["I"]
    assert abs(still) < 0.1 * moving


def test_an_ideal_gas_has_no_structure():
    rng = np.random.default_rng(2)
    gas = Trajectory([Structure(species=["I"] * 600, positions=rng.random((600, 3)) * L,
                                cell=np.eye(3) * L, pbc=True) for _ in range(4)])
    result = rdf(gas, "I", "I", bins=40)
    assert result.g[result.r > 3].mean() == pytest.approx(1.0, abs=0.03)


def test_a_perovskite_has_six_iodides_round_each_lead():
    a, species, positions = 6.3, [], []
    for i in range(3):
        for j in range(3):
            for k in range(3):
                c = np.array([i, j, k]) * a
                species += ["Pb", "I", "I", "I"]
                positions += [c, c + [a / 2, 0, 0], c + [0, a / 2, 0], c + [0, 0, a / 2]]
    crystal = Structure(species=species, positions=np.array(positions),
                        cell=np.eye(3) * 3 * a, pbc=True)
    result = rdf(Trajectory([crystal]), "Pb", "I", bins=300)
    peak = np.argmax(result.g)
    assert result.r[peak] == pytest.approx(a / 2, abs=0.05)
    assert "6.00 I around each Pb" in result.summary


def turning_ma(frames=400, period=200.0):
    omega = 2 * np.pi / period
    out = []
    for t in range(frames):
        species, positions = [], []
        for m in range(6):
            c0, angle = np.array([6.0 * m + 1, 3, 3]), omega * t + m
            u = np.array([np.cos(angle), np.sin(angle), 0.0])
            w = np.cross(u, [0, 0, 1])
            species += ["C", "N", "H", "H", "H"]
            positions += [c0, c0 + 1.47 * u, c0 - 0.6 * u + [0, 0, 0.9],
                          c0 - 0.6 * u + 0.8 * w - [0, 0, 0.4],
                          c0 - 0.6 * u - 0.8 * w - [0, 0, 0.4]]
        out.append(Structure(species=species, positions=np.array(positions) % 40,
                             cell=np.eye(3) * 40, pbc=True, info={"time": float(t)}))
    return Trajectory(out), omega


def test_methylammonium_is_found_and_its_turning_measured():
    run, omega = turning_ma()
    groups, kinds = find_molecules(run[0])
    assert kinds == ["MA"] * 6 and all(len(g) == 5 for g in groups)
    result = orientation(run)
    for lag in (10, 25, 40):
        assert result.c1[lag] == pytest.approx(np.cos(omega * lag), abs=1e-6)
        assert result.c2[lag] == pytest.approx(1.5 * np.cos(omega * lag) ** 2 - 0.5,
                                               abs=1e-6)


def test_a_molecule_that_forgets_has_a_relaxation_time():
    rng = np.random.default_rng(3)
    frames, u = [], np.tile([1.0, 0, 0], (20, 1))
    for t in range(600):
        u = u + rng.normal(0, 0.08, u.shape)
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        species, positions = [], []
        for m in range(20):
            c0 = np.array([4.0 * m + 1, 3, 3])
            species += ["C", "N"]
            positions += [c0, c0 + 1.47 * u[m]]
        frames.append(Structure(species=species, positions=np.array(positions),
                                cell=np.eye(3) * 90, pbc=True, info={"time": float(t)}))
    result = orientation(Trajectory(frames), "long")
    assert np.isfinite(result.tau1) and np.isfinite(result.tau2)
    assert result.tau2 < result.tau1            # P2 forgets faster than P1
