from __future__ import annotations

import numpy as np

from ._native import CoolingSchedule, simulated_annealing


def max_cut_to_ising(adj: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Encode weighted Max-Cut into Ising spin-glass.

    Cut(s) = 0.5 * sum_{i<j} w_ij (1 - s_i s_j) = const - H(s)
    with J_ij = -0.5 * w_ij (symmetric, zero diagonal), h = 0, const = 0.25 * sum_{i,j} w_ij.
    Minimizing H(s) = -sum_{i<j} J_ij s_i s_j maximizes Cut(s) = const - H(s).
    """
    w = 0.5 * (adj + adj.T)
    np.fill_diagonal(w, 0.0)
    j_mat = -0.5 * w
    h_vec = np.zeros(w.shape[0], dtype=np.float64)
    const = 0.25 * float(np.sum(w))
    return j_mat, h_vec, const


def evaluate_cut(adj: np.ndarray, spins: np.ndarray) -> float:
    s = spins.astype(np.float64)
    return float(0.25 * np.sum(adj * (1.0 - np.outer(s, s))))


def exact_max_cut(adj: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact Max-Cut solver fixing s_0 = +1 by Z2 symmetry (for n <= 20)."""
    n = adj.shape[0]
    best_val = -1.0
    best_s = np.ones(n, dtype=np.int8)
    for mask in range(1 << (n - 1)):
        s = np.empty(n, dtype=np.int8)
        s[0] = 1
        for i in range(1, n):
            s[i] = 1 if ((mask >> (i - 1)) & 1) else -1
        val = evaluate_cut(adj, s)
        if val > best_val:
            best_val = val
            best_s = s
    return best_s, best_val


def solve_max_cut_sa(
    adj: np.ndarray,
    schedule: CoolingSchedule = CoolingSchedule.GEOMETRIC,
    n_steps: int = 30_000,
    n_restarts: int = 6,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    j_mat, h_vec, _ = max_cut_to_ising(adj)
    t_start = max(1.0, float(np.max(np.sum(np.abs(adj), axis=1))))
    spins, _ = simulated_annealing(
        j_mat, h_vec, t_start=t_start, t_end=0.01, n_steps=n_steps,
        schedule=schedule, n_restarts=n_restarts, seed=seed,
    )
    return spins, evaluate_cut(adj, spins)


def solve_number_partition_sa(
    numbers: np.ndarray,
    schedule: CoolingSchedule = CoolingSchedule.GEOMETRIC,
    n_steps: int = 30_000,
    n_restarts: int = 8,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Minimize |sum_i a_i s_i| via Ising Hamiltonian H(s) = (sum_i a_i s_i)^2 - sum_i a_i^2."""
    a = np.asarray(numbers, dtype=np.float64)
    # H(s) = -sum_{i<j} J_ij s_i s_j = sum_{i<j} (2 a_i a_j) s_i s_j => J_ij = -2 a_i a_j
    j_mat = -2.0 * np.outer(a, a)
    np.fill_diagonal(j_mat, 0.0)
    h_vec = np.zeros(len(a), dtype=np.float64)
    t_start = max(1.0, float(np.sum(a * a)) * 0.25)
    spins, _ = simulated_annealing(
        j_mat, h_vec, t_start=t_start, t_end=1e-3, n_steps=n_steps,
        schedule=schedule, n_restarts=n_restarts, seed=seed,
    )
    discrepancy = abs(float(np.dot(a, spins)))
    return spins, discrepancy
