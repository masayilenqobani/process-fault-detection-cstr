"""Closed-loop simulation of the CSTR with realistic disturbances, sensor noise and faults.

All runs in a batch are integrated together (vectorised RK4), so hundreds of
24-hour runs take seconds.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .model import CSTRParams, rk4_step, steady_state

VARIABLES = ["F", "T0", "Tc_in", "T", "Tc", "Fc", "valve", "CA"]
VARIABLE_LABELS = {
    "F": "Feed flow (L/min)",
    "T0": "Feed temperature (K)",
    "Tc_in": "Coolant inlet temperature (K)",
    "T": "Reactor temperature (K)",
    "Tc": "Jacket outlet temperature (K)",
    "Fc": "Coolant flow (L/min)",
    "valve": "Coolant valve opening (%)",
    "CA": "Outlet concentration of A (mol/L)",
}

# id: (name, description, magnitude range, unit of magnitude)
FAULTS = {
    0: ("normal", "Normal operation", (0.0, 0.0), ""),
    1: ("catalyst_deactivation", "Catalyst deactivation (gradual loss of activity)", (1.5e-4, 3.0e-4), "fraction per min"),
    2: ("jacket_fouling", "Cooling-jacket fouling (gradual loss of UA)", (2.0e-4, 4.0e-4), "fraction per min"),
    3: ("feed_concentration_step", "Step in feed concentration (not measured)", (0.08, 0.15), "fraction"),
    4: ("feed_temperature_step", "Step in feed temperature", (3.0, 6.0), "K"),
    5: ("coolant_temperature_step", "Step in coolant inlet temperature", (3.0, 6.0), "K"),
    6: ("temperature_sensor_bias", "Bias on the reactor temperature sensor", (1.0, 2.5), "K"),
    7: ("coolant_valve_degradation", "Coolant valve loses part of its capacity", (0.10, 0.25), "fraction"),
    8: ("analyzer_drift", "Concentration analyzer drifts upward", (4.0e-5, 8.0e-5), "mol/L per min"),
}
FAULT_NAMES = {k: v[0] for k, v in FAULTS.items()}


@dataclass(frozen=True)
class SimConfig:
    duration_min: int = 1440        # 24 h runs
    sample_min: float = 1.0         # historian / DCS sampling interval
    substeps: int = 10              # RK4 steps per sample (dt = 0.1 min)
    fault_onset_min: int = 480      # faults start after 8 h
    Kc: float = 3.0                 # PI gain, % valve per K
    tau_i: float = 10.0             # PI integral time, min
    ar_phi: float = 0.97            # AR(1) coefficient of slow disturbances (per sample)
    dist_std: tuple = (2.0, 1.0, 0.03, 1.0)          # F, T0, CA0, Tc_in stationary std
    noise_std: tuple = (1.0, 0.2, 0.2, 0.1, 0.1, 0.5, 0.0, 0.008)  # per measured variable


def simulate(fault_ids, magnitudes=None, seeds=None, p: CSTRParams = CSTRParams(),
             cfg: SimConfig = SimConfig()):
    """Simulate a batch of runs.

    fault_ids  : sequence of fault ids (0 = normal), one per run
    magnitudes : fault magnitudes (defaults to the middle of each fault's range)
    seeds      : random seed per run (controls disturbances and noise)

    Returns (measurements, truth) where measurements has shape (runs, samples, 8)
    in the order of VARIABLES, and truth holds the true (noise-free) CA and T.
    """
    fault_ids = np.asarray(fault_ids, dtype=int)
    n = len(fault_ids)
    if magnitudes is None:
        magnitudes = [np.mean(FAULTS[f][2]) for f in fault_ids]
    mag = np.asarray(magnitudes, dtype=float)
    seeds = np.arange(n) if seeds is None else np.asarray(seeds)
    rngs = [np.random.default_rng(int(s)) for s in seeds]

    ss = steady_state(p)
    n_samples = int(cfg.duration_min / cfg.sample_min)
    dt = cfg.sample_min / cfg.substeps
    x = np.tile([ss["CA"], ss["T"], ss["Tc"]], (n, 1)).astype(float)
    valve = np.full(n, 100.0 * ss["Fc"] / p.Fc_max)
    prev_error = np.zeros(n)
    dist = np.zeros((n, 4))
    innov = np.sqrt(1 - cfg.ar_phi ** 2) * np.asarray(cfg.dist_std)
    noise_std = np.asarray(cfg.noise_std)

    meas = np.empty((n, n_samples, len(VARIABLES)))
    truth = np.empty((n, n_samples, 2))
    is_f = {k: fault_ids == k for k in FAULTS}

    for s in range(n_samples):
        t = s * cfg.sample_min
        active = t >= cfg.fault_onset_min
        elapsed = max(0.0, t - cfg.fault_onset_min)

        shocks = np.stack([r.standard_normal(4) for r in rngs])
        dist = cfg.ar_phi * dist + innov * shocks
        F = p.F + dist[:, 0]
        T0 = p.T0 + dist[:, 1] + np.where(is_f[4] & active, mag, 0.0)
        CA0 = (p.CA0 + dist[:, 2]) * np.where(is_f[3] & active, 1.0 + mag, 1.0)
        Tc_in = p.Tc_in + dist[:, 3] + np.where(is_f[5] & active, mag, 0.0)
        activity = np.where(is_f[1], np.clip(1.0 - mag * elapsed, 0.3, 1.0), 1.0)
        ua_factor = np.where(is_f[2], np.clip(1.0 - mag * elapsed, 0.3, 1.0), 1.0)
        valve_capacity = np.where(is_f[7] & active, 1.0 - mag, 1.0)
        T_bias = np.where(is_f[6] & active, mag, 0.0)
        CA_drift = np.where(is_f[8], mag * elapsed, 0.0)

        Fc = valve_capacity * p.Fc_max * valve / 100.0
        noise = np.stack([r.standard_normal(len(VARIABLES)) for r in rngs]) * noise_std
        true_vals = np.column_stack([F, T0, Tc_in, x[:, 1], x[:, 2], Fc, valve, x[:, 0]])
        m = true_vals + noise
        m[:, 3] += T_bias
        m[:, 7] += CA_drift
        meas[:, s] = m
        truth[:, s] = x[:, [0, 1]]

        # PI controller in velocity form (no integral wind-up), reverse acting.
        error = p.T_sp - m[:, 3]
        valve = np.clip(valve - cfg.Kc * ((error - prev_error) + cfg.sample_min / cfg.tau_i * error), 0.0, 100.0)
        prev_error = error
        Fc = valve_capacity * p.Fc_max * valve / 100.0

        for _ in range(cfg.substeps):
            x = rk4_step(x, dt, Fc, F, CA0, T0, Tc_in, activity, ua_factor, p)

    return meas, truth


def make_dataset(runs_per_fault: int, faults=None, seed: int = 0, cfg: SimConfig = SimConfig()):
    """Simulate `runs_per_fault` runs for each fault (including normal operation).

    Fault magnitudes are drawn uniformly from each fault's range.
    Returns (measurements, run_table) where run_table lists run, fault id and magnitude.
    """
    faults = list(FAULTS) if faults is None else list(faults)
    rng = np.random.default_rng(seed)
    fault_ids = np.repeat(faults, runs_per_fault)
    mags = np.array([rng.uniform(*FAULTS[f][2]) for f in fault_ids])
    seeds = rng.integers(0, 2**31 - 1, size=len(fault_ids))
    meas, _ = simulate(fault_ids, mags, seeds, cfg=cfg)
    table = pd.DataFrame({"run": np.arange(len(fault_ids)), "fault_id": fault_ids,
                          "fault": [FAULT_NAMES[f] for f in fault_ids], "magnitude": mags, "seed": seeds})
    return meas, table
