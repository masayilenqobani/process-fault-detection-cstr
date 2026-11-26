"""First-principles model of a jacketed CSTR running an exothermic reaction A -> B.

States: outlet concentration CA (mol/L), reactor temperature T (K) and jacket
temperature Tc (K). Reaction rate r = k0 * exp(-E/RT) * CA (first order, Arrhenius).
The cooling-jacket coolant flow Fc is the manipulated variable.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CSTRParams:
    V: float = 1000.0          # reactor volume, L
    F: float = 100.0           # nominal feed flow, L/min (residence time 10 min)
    CA0: float = 2.0           # nominal feed concentration, mol/L
    T0: float = 320.0          # nominal feed temperature, K
    rho_cp: float = 2000.0     # volumetric heat capacity of reacting liquid, J/(L K)
    dH: float = -6.0e4         # heat of reaction, J/mol (exothermic)
    k0: float = 4.5e10         # pre-exponential factor, 1/min
    E_R: float = 8750.0        # activation energy / gas constant, K
    UA: float = 2.5e5          # jacket heat-transfer coefficient x area, J/(min K)
    Vc: float = 100.0          # jacket volume, L
    rho_cp_c: float = 4184.0   # coolant (water) volumetric heat capacity, J/(L K)
    Tc_in: float = 300.0       # nominal coolant inlet temperature, K
    Fc_max: float = 200.0      # coolant flow at 100 % valve opening, L/min
    T_sp: float = 340.0        # reactor temperature set point, K


def rate_constant(T, p: CSTRParams, activity=1.0):
    return activity * p.k0 * np.exp(-p.E_R / T)


def derivatives(x, Fc, F, CA0, T0, Tc_in, activity, ua_factor, p: CSTRParams):
    """Mass and energy balances. Works on arrays of shape (n_runs, 3)."""
    CA, T, Tc = x[..., 0], x[..., 1], x[..., 2]
    r = rate_constant(T, p, activity) * CA
    UA = ua_factor * p.UA
    dCA = F / p.V * (CA0 - CA) - r
    dT = F / p.V * (T0 - T) + (-p.dH) / p.rho_cp * r - UA / (p.V * p.rho_cp) * (T - Tc)
    dTc = Fc / p.Vc * (Tc_in - Tc) + UA / (p.Vc * p.rho_cp_c) * (T - Tc)
    return np.stack([dCA, dT, dTc], axis=-1)


def rk4_step(x, dt, *args):
    k1 = derivatives(x, *args)
    k2 = derivatives(x + 0.5 * dt * k1, *args)
    k3 = derivatives(x + 0.5 * dt * k2, *args)
    k4 = derivatives(x + dt * k3, *args)
    return x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def steady_state(p: CSTRParams = CSTRParams()):
    """Operating point with the reactor held at its set point.

    Returns a dict with CA, T, Tc and the coolant flow Fc that closes the energy balance.
    """
    T = p.T_sp
    k = rate_constant(T, p)
    CA = p.F * p.CA0 / (p.F + p.V * k)
    q_reaction = -p.dH * k * CA * p.V               # J/min released
    q_sensible = p.F * p.rho_cp * (T - p.T0)         # J/min to heat the feed
    q_jacket = q_reaction - q_sensible               # J/min removed by the jacket
    Tc = T - q_jacket / p.UA
    Fc = q_jacket / (p.rho_cp_c * (Tc - p.Tc_in))
    return {"CA": CA, "T": T, "Tc": Tc, "Fc": Fc, "conversion": 1 - CA / p.CA0,
            "q_reaction_kW": q_reaction / 60e3, "q_jacket_kW": q_jacket / 60e3}


def jacobian(p: CSTRParams = CSTRParams(), eps: float = 1e-6):
    """Numerical Jacobian of the open-loop model at the operating point (Fc fixed)."""
    ss = steady_state(p)
    x0 = np.array([ss["CA"], ss["T"], ss["Tc"]])
    args = (ss["Fc"], p.F, p.CA0, p.T0, p.Tc_in, 1.0, 1.0, p)
    J = np.zeros((3, 3))
    for j in range(3):
        dx = np.zeros(3)
        dx[j] = eps * max(1.0, abs(x0[j]))
        J[:, j] = (derivatives(x0 + dx, *args) - derivatives(x0 - dx, *args)) / (2 * dx[j])
    return J
