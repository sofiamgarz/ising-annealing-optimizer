from __future__ import annotations

import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from ising_opt._native import CoolingSchedule, simulate_2d_ising
from ising_opt.problems import exact_max_cut, solve_max_cut_sa, solve_number_partition_sa

ONSAGER_TC = 2.0 / math.log(1.0 + math.sqrt(2.0))


def main() -> None:
    fig_dir = Path(__file__).resolve().parents[1] / "figures"
    fig_dir.mkdir(exist_ok=True)

    # 1. 2D Ising Phase Transition Sweep (L=32)
    temps = np.linspace(1.5, 3.3, 19)
    stats = [
        simulate_2d_ising(32, float(t), burnin_sweeps=500, sample_sweeps=800, seed=42)
        for t in temps
    ]
    mags = [s["abs_mag_per_spin"] for s in stats]
    cvs = [s["specific_heat"] for s in stats]
    peak_t = float(temps[int(np.argmax(cvs))])
    print(
        f"2D Ising (L=32) | Onsager exact Tc={ONSAGER_TC:.4f} | "
        f"Measured Cv peak at T={peak_t:.3f}"
    )

    tc_label = f"Onsager $T_c={ONSAGER_TC:.3f}$"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    axes[0].plot(temps, mags, "o-", color="#2563eb")
    axes[0].axvline(ONSAGER_TC, color="crimson", linestyle="--", label=tc_label)
    axes[0].set_xlabel("Temperature $T$")
    axes[0].set_ylabel("$\\langle |M| \\rangle / N$")
    axes[0].set_title("2D Ising Spontaneous Magnetization ($L=32$)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(temps, cvs, "s-", color="#059669")
    axes[1].axvline(ONSAGER_TC, color="crimson", linestyle="--", label=tc_label)
    axes[1].set_xlabel("Temperature $T$")
    axes[1].set_ylabel("Specific Heat $C_v$")
    axes[1].set_title("Critical Specific Heat Peak Near $T_c$")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "ising_phase_transition.png", dpi=150)
    plt.close()

    # 2. Max-Cut Cooling Schedule Benchmark (N=16 exact + N=100 large scale)
    rng = np.random.default_rng(7)
    n_small = 16
    raw = rng.uniform(0.5, 2.0, size=(n_small, n_small)) * (rng.random((n_small, n_small)) < 0.45)
    adj_small = np.triu(raw, 1)
    adj_small = adj_small + adj_small.T
    _, opt_cut = exact_max_cut(adj_small)

    n_large = 100
    raw_l = rng.uniform(0.5, 2.0, size=(n_large, n_large)) * (rng.random((n_large, n_large)) < 0.20)
    adj_large = np.triu(raw_l, 1)
    adj_large = adj_large + adj_large.T

    print("\n| Cooling Schedule | N=16 Approx. Ratio | N=100 Max-Cut Value | N=100 Runtime (ms) |")
    print("| :--- | :---: | :---: | :---: |")
    names, large_vals = [], []
    for sched in [CoolingSchedule.LINEAR, CoolingSchedule.GEOMETRIC, CoolingSchedule.LOGARITHMIC]:
        _, c_small = solve_max_cut_sa(
            adj_small, schedule=sched, n_steps=15_000, n_restarts=5, seed=42
        )
        t0 = time.perf_counter()
        _, c_large = solve_max_cut_sa(
            adj_large, schedule=sched, n_steps=80_000, n_restarts=6, seed=42
        )
        dt_ms = (time.perf_counter() - t0) * 1e3
        names.append(sched.name)
        large_vals.append(c_large)
        print(f"| {sched.name} | {c_small / opt_cut * 100:.2f}% | {c_large:.2f} | {dt_ms:.2f} ms |")

    # 3. Number Partitioning test
    nums = rng.integers(10, 500, size=30).astype(np.float64)
    _, disc = solve_number_partition_sa(nums, n_steps=40_000, n_restarts=8, seed=42)
    print(
        f"\nNumber Partitioning (30 integers, sum={int(np.sum(nums))}): "
        f"best discrepancy = {disc:.0f}"
    )

    plt.figure(figsize=(6.2, 4.0))
    plt.bar(names, large_vals, color=["#64748b", "#2563eb", "#7c3aed"])
    plt.ylabel("Best Max-Cut Value (N=100)")
    plt.title("Simulated Annealing Cooling Schedule Comparison")
    plt.ylim(min(large_vals) * 0.96, max(large_vals) * 1.02)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "annealing_schedules.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
