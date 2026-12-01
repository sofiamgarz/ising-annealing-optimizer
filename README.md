# C11 Ising Phase Transition & Simulated Annealing Optimizer

A statistical physics and combinatorial optimization library written in **C11** (`-O3 -Wall -Wextra -Werror`) with Python `ctypes` bindings, bridging the **2D ferromagnetic Ising phase transition** and **Ising spin-glass Simulated Annealing** for NP-hard problems (**Max-Cut** and **Number Partitioning**).

## Key Results

### 1. 2D Ferromagnetic Ising Phase Transition ($L = 32$, Periodic BCs)
- **Onsager Exact Critical Temperature:** $T_c = \frac{2}{\ln(1 + \sqrt{2})} \approx 2.2692$
- **Measured Specific Heat ($C_v$) Peak:** **$T = 2.300$** (grid step $\Delta T = 0.10$)

![2D Ising Phase Transition](figures/ising_phase_transition.png)

### 2. Spin-Glass Simulated Annealing on Weighted Max-Cut & Number Partitioning
Using $O(N)$ incremental $\Delta E = 2 s_i \left(h_i + \sum_j J_{ij} s_j\right)$ updates in C11 (`480,000` spin proposals across 6 restarts at $N=100$):

| Cooling Schedule | $N=16$ Exact Ratio | $N=100$ Max-Cut Value | $N=100$ C11 Runtime |
| :--- | :---: | :---: | :---: |
| **Linear** | `100.00%` | `793.68` | `46.84 ms` |
| **Geometric** | `100.00%` | **`794.62`** | **`44.72 ms`** |
| **Logarithmic** | `100.00%` | `785.45` | `45.31 ms` |

- **Number Partitioning** (30 random integers, odd sum `8,089`): achieved discrepancy **`1`** (exact mathematical minimum for an odd sum).

![Annealing Schedule Comparison](figures/annealing_schedules.png)

## Build & Run

```bash
make test
pytest -v
PYTHONPATH=python python benchmarks/run_experiments.py
```
