#include "ising.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint64_t s[4];
} Rng;

static inline uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void rng_seed(Rng *rng, uint64_t seed) {
    for (int i = 0; i < 4; i++) rng->s[i] = splitmix64(&seed);
}

static inline uint64_t rng_next(Rng *rng) {
    const uint64_t result = rotl64(rng->s[1] * 5ULL, 7) * 9ULL;
    const uint64_t t = rng->s[1] << 17;
    rng->s[2] ^= rng->s[0];
    rng->s[3] ^= rng->s[1];
    rng->s[1] ^= rng->s[2];
    rng->s[0] ^= rng->s[3];
    rng->s[2] ^= t;
    rng->s[3] = rotl64(rng->s[3], 45);
    return result;
}

static inline double rng_u01(Rng *rng) {
    return (double)(rng_next(rng) >> 11) * (1.0 / 9007199254740992.0);
}

LatticeStats ising_2d_metropolis(
    int32_t lattice_size,
    double temperature,
    int32_t burnin_sweeps,
    int32_t sample_sweeps,
    uint64_t seed
) {
    LatticeStats out = {0.0, 0.0, 0.0, 0.0};
    int32_t n = lattice_size * lattice_size;
    int8_t *spins = (int8_t *)malloc((size_t)n * sizeof(int8_t));
    if (!spins) return out;

    Rng rng;
    rng_seed(&rng, seed);

    /* Cold start (+1) avoids metastable domain-wall trapping below Tc */
    for (int32_t i = 0; i < n; i++) spins[i] = 1;

    /* Precompute Boltzmann factors for positive dE in {4, 8} */
    double exp_m4 = exp(-4.0 / temperature);
    double exp_m8 = exp(-8.0 / temperature);

    int32_t total_sweeps = burnin_sweeps + sample_sweeps;
    double sum_e = 0.0, sum_e2 = 0.0;
    double sum_m = 0.0, sum_m2 = 0.0;

    for (int32_t sweep = 0; sweep < total_sweeps; sweep++) {
        for (int32_t step = 0; step < n; step++) {
            int32_t idx = (int32_t)(rng_next(&rng) % (uint64_t)n);
            int32_t r = idx / lattice_size;
            int32_t c = idx % lattice_size;

            int32_t up = ((r == 0) ? (lattice_size - 1) : (r - 1)) * lattice_size + c;
            int32_t dn = ((r == lattice_size - 1) ? 0 : (r + 1)) * lattice_size + c;
            int32_t lf = r * lattice_size + ((c == 0) ? (lattice_size - 1) : (c - 1));
            int32_t rt = r * lattice_size + ((c == lattice_size - 1) ? 0 : (c + 1));

            int32_t nb = spins[up] + spins[dn] + spins[lf] + spins[rt];
            int32_t dE = 2 * spins[idx] * nb;
            if (dE <= 0) {
                spins[idx] = (int8_t)(-spins[idx]);
            } else {
                double prob = (dE == 4) ? exp_m4 : exp_m8;
                if (rng_u01(&rng) < prob) {
                    spins[idx] = (int8_t)(-spins[idx]);
                }
            }
        }

        if (sweep >= burnin_sweeps) {
            double e = 0.0;
            double m = 0.0;
            for (int32_t r = 0; r < lattice_size; r++) {
                int32_t r_next = (r + 1 == lattice_size) ? 0 : (r + 1);
                for (int32_t c = 0; c < lattice_size; c++) {
                    int32_t c_next = (c + 1 == lattice_size) ? 0 : (c + 1);
                    int8_t s = spins[r * lattice_size + c];
                    m += (double)s;
                    e -= (double)(s * (spins[r_next * lattice_size + c] + spins[r * lattice_size + c_next]));
                }
            }
            double abs_m = fabs(m);
            sum_e += e;
            sum_e2 += e * e;
            sum_m += abs_m;
            sum_m2 += abs_m * abs_m;
        }
    }

    double inv_s = 1.0 / (double)sample_sweeps;
    double mean_e = sum_e * inv_s;
    double mean_e2 = sum_e2 * inv_s;
    double mean_m = sum_m * inv_s;
    double mean_m2 = sum_m2 * inv_s;

    out.energy_per_spin = mean_e / (double)n;
    out.abs_mag_per_spin = mean_m / (double)n;
    out.specific_heat = (mean_e2 - mean_e * mean_e) / (temperature * temperature * (double)n);
    out.susceptibility = (mean_m2 - mean_m * mean_m) / (temperature * (double)n);

    free(spins);
    return out;
}

double ising_spinglass_energy(
    int32_t n,
    const double *j_mat,
    const double *h_vec,
    const int8_t *spins
) {
    double e = 0.0;
    for (int32_t i = 0; i < n; i++) {
        e -= h_vec[i] * (double)spins[i];
        const double *row = &j_mat[i * n];
        for (int32_t j = i + 1; j < n; j++) {
            e -= row[j] * (double)(spins[i] * spins[j]);
        }
    }
    return e;
}

static inline double schedule_temp(
    CoolingSchedule sched, double t0, double t1, int32_t step, int32_t n_steps
) {
    double frac = (n_steps > 1) ? ((double)step / (double)(n_steps - 1)) : 1.0;
    if (sched == COOL_LINEAR) {
        return fmax(t1, t0 + (t1 - t0) * frac);
    }
    if (sched == COOL_GEOMETRIC) {
        return t0 * pow(t1 / t0, frac);
    }
    /* Logarithmic cooling: T_k = T0 / (1 + alpha * ln(1 + k)) tuned to reach t1 */
    double alpha = (t0 / t1 - 1.0) / log(1.0 + (double)n_steps);
    return t0 / (1.0 + alpha * log(1.0 + (double)step));
}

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
) {
    AnnealResult res = {0.0, 0.0, 0};
    int8_t *spins = (int8_t *)malloc((size_t)n * sizeof(int8_t));
    if (!spins) return res;

    Rng rng;
    rng_seed(&rng, seed);
    for (int32_t i = 0; i < n; i++) {
        spins[i] = (rng_next(&rng) & 1ULL) ? 1 : -1;
    }

    double cur_e = ising_spinglass_energy(n, j_mat, h_vec, spins);
    double best_e = cur_e;
    memcpy(best_spins_out, spins, (size_t)n * sizeof(int8_t));

    int32_t accepted = 0;
    for (int32_t step = 0; step < n_steps; step++) {
        double temp = schedule_temp(schedule, t_start, t_end, step, n_steps);
        int32_t idx = (int32_t)(rng_next(&rng) % (uint64_t)n);

        /* O(N) incremental delta-E: flipping s_idx -> -s_idx changes H by 2 * s_idx * local_field */
        double local_field = h_vec[idx];
        const double *row = &j_mat[idx * n];
        for (int32_t j = 0; j < n; j++) {
            local_field += row[j] * (double)spins[j];
        }
        double dE = 2.0 * (double)spins[idx] * local_field;

        if (dE <= 0.0 || rng_u01(&rng) < exp(-dE / temp)) {
            spins[idx] = (int8_t)(-spins[idx]);
            cur_e += dE;
            accepted++;
            if (cur_e < best_e) {
                best_e = cur_e;
                memcpy(best_spins_out, spins, (size_t)n * sizeof(int8_t));
            }
        }
    }

    res.best_energy = best_e;
    res.final_energy = cur_e;
    res.accepted_flips = accepted;
    free(spins);
    return res;
}
