from __future__ import annotations

import math

import numpy as np
from ising_opt._native import CoolingSchedule, simulate_2d_ising
from ising_opt.problems import (
    evaluate_cut,
    exact_max_cut,
    max_cut_to_ising,
    solve_max_cut_sa,
    solve_number_partition_sa,
)


def test_2d_ising_phase_transition_bounds() -> None:
    cold = simulate_2d_ising(20, 1.5, burnin_sweeps=300, sample_sweeps=400, seed=1)
    hot = simulate_2d_ising(20, 3.8, burnin_sweeps=300, sample_sweeps=400, seed=1)
    assert cold["abs_mag_per_spin"] > 0.95
    assert hot["abs_mag_per_spin"] < 0.25
    assert cold["energy_per_spin"] < hot["energy_per_spin"]


def test_max_cut_ising_equivalence_and_sa_optimality() -> None:
    rng = np.random.default_rng(13)
    n = 12
    raw = rng.uniform(1.0, 3.0, size=(n, n)) * (rng.random((n, n)) < 0.5)
    adj = np.triu(raw, 1)
    adj = adj + adj.T

    j_mat, _, const = max_cut_to_ising(adj)
    s = np.where(rng.random(n) < 0.5, 1, -1).astype(np.int8)
    h_val = -0.5 * float(s @ j_mat @ s)
    assert math.isclose(const - h_val, evaluate_cut(adj, s), rel_tol=1e-12)

    _, opt = exact_max_cut(adj)
    _, sa_val = solve_max_cut_sa(
        adj, schedule=CoolingSchedule.GEOMETRIC, n_steps=15_000, n_restarts=5, seed=42
    )
    assert sa_val >= 0.98 * opt


def test_number_partition_exact_balanced_instance() -> None:
    nums = np.array([10, 20, 30, 40, 25, 25, 15, 35], dtype=np.float64)  # sum = 200 (even)
    _, disc = solve_number_partition_sa(nums, n_steps=10_000, n_restarts=6, seed=42)
    assert disc == 0.0
