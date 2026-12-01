from __future__ import annotations

import ctypes
import platform
from enum import IntEnum
from pathlib import Path

import numpy as np


class CoolingSchedule(IntEnum):
    LINEAR = 0
    GEOMETRIC = 1
    LOGARITHMIC = 2


class CLatticeStats(ctypes.Structure):
    _fields_ = [
        ("energy_per_spin", ctypes.c_double),
        ("abs_mag_per_spin", ctypes.c_double),
        ("specific_heat", ctypes.c_double),
        ("susceptibility", ctypes.c_double),
    ]


class CAnnealResult(ctypes.Structure):
    _fields_ = [
        ("best_energy", ctypes.c_double),
        ("final_energy", ctypes.c_double),
        ("accepted_flips", ctypes.c_int32),
    ]


def _load_lib() -> ctypes.CDLL:
    root = Path(__file__).resolve().parents[2]
    ext = "dylib" if platform.system() == "Darwin" else "so"
    path = root / f"libising.{ext}"
    if not path.exists():
        raise FileNotFoundError(f"Shared library missing at {path}. Run `make` first.")
    lib = ctypes.CDLL(str(path))
    lib.ising_2d_metropolis.argtypes = [
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_uint64,
    ]
    lib.ising_2d_metropolis.restype = CLatticeStats

    lib.ising_simulated_annealing.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int8),
    ]
    lib.ising_simulated_annealing.restype = CAnnealResult
    return lib


LIB = _load_lib()


def simulate_2d_ising(
    lattice_size: int,
    temperature: float,
    burnin_sweeps: int = 400,
    sample_sweeps: int = 600,
    seed: int = 42,
) -> dict[str, float]:
    r = LIB.ising_2d_metropolis(lattice_size, temperature, burnin_sweeps, sample_sweeps, seed)
    return {
        "temperature": temperature,
        "energy_per_spin": float(r.energy_per_spin),
        "abs_mag_per_spin": float(r.abs_mag_per_spin),
        "specific_heat": float(r.specific_heat),
        "susceptibility": float(r.susceptibility),
    }


def simulated_annealing(
    j_mat: np.ndarray,
    h_vec: np.ndarray,
    t_start: float = 5.0,
    t_end: float = 0.01,
    n_steps: int = 20_000,
    schedule: CoolingSchedule = CoolingSchedule.GEOMETRIC,
    n_restarts: int = 4,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    j_c = np.ascontiguousarray(j_mat, dtype=np.float64)
    h_c = np.ascontiguousarray(h_vec, dtype=np.float64)
    n = len(h_c)
    best_spins = np.empty(n, dtype=np.int8)
    best_energy = float("inf")

    for r in range(n_restarts):
        cand = np.empty(n, dtype=np.int8)
        out = LIB.ising_simulated_annealing(
            n,
            j_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            h_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            t_start,
            t_end,
            n_steps,
            int(schedule),
            seed + r * 997,
            cand.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        )
        if out.best_energy < best_energy:
            best_energy = float(out.best_energy)
            best_spins = cand.copy()

    return best_spins, best_energy
