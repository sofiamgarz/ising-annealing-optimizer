#include "ising.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>

int main(void) {
    /* 1. Low-T ordered vs High-T disordered magnetization on 2D lattice */
    LatticeStats cold = ising_2d_metropolis(16, 1.4, 300, 300, 42ULL);
    LatticeStats hot = ising_2d_metropolis(16, 4.0, 300, 300, 42ULL);
    assert(cold.abs_mag_per_spin > 0.95);
    assert(hot.abs_mag_per_spin < 0.25);

    /* 2. Verify incremental delta-E matches exact Hamiltonian recomputation */
    double j_mat[16] = {
        0, -1,  1, -1,
       -1,  0, -1,  1,
        1, -1,  0, -1,
       -1,  1, -1,  0
    };
    double h_vec[4] = {0.2, -0.3, 0.1, 0.0};
    int8_t best[4];
    AnnealResult r = ising_simulated_annealing(4, j_mat, h_vec, 5.0, 0.01, 5000, COOL_GEOMETRIC, 7ULL, best);
    double exact = ising_spinglass_energy(4, j_mat, h_vec, best);
    assert(fabs(r.best_energy - exact) < 1e-11);

    printf("[PASS] C11 Ising core tests (cold |M|=%.3f, hot |M|=%.3f, exact_err=%.1e)\n",
           cold.abs_mag_per_spin, hot.abs_mag_per_spin, fabs(r.best_energy - exact));
    return 0;
}
