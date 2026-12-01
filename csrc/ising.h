#ifndef ISING_OPT_H
#define ISING_OPT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double energy_per_spin;
    double abs_mag_per_spin;
    double specific_heat;
    double susceptibility;
} LatticeStats;

typedef enum {
    COOL_LINEAR = 0,
    COOL_GEOMETRIC = 1,
    COOL_LOGARITHMIC = 2
} CoolingSchedule;

typedef struct {
    double best_energy;
    double final_energy;
    int32_t accepted_flips;
} AnnealResult;

/* Simulate L x L 2D ferromagnetic Ising lattice (J=1, periodic BCs) at temperature T. */
LatticeStats ising_2d_metropolis(
    int32_t lattice_size,
    double temperature,
    int32_t burnin_sweeps,
    int32_t sample_sweeps,
    uint64_t seed
);

/* Compute exact Hamiltonian H(s) = -0.5 * sum_{i,j} J_ij s_i s_j - sum_i h_i s_i
 * where J is an N x N symmetric matrix with zero diagonal and s_i in {-1, +1}.
 */
double ising_spinglass_energy(
    int32_t n,
    const double *j_mat,
    const double *h_vec,
    const int8_t *spins
);

/* Simulated Annealing on general Ising spin-glass with O(N) incremental delta-E updates.
 * Writes best spin configuration into best_spins_out (length n).
 */
AnnealResult ising_simulated_annealing(
    int32_t n,
    const double *j_mat,
    const double *h_vec,
    double t_start,
    double t_end,
    int32_t n_steps,
    CoolingSchedule schedule,
    uint64_t seed,
    int8_t *best_spins_out
);

#ifdef __cplusplus
}
#endif

#endif
