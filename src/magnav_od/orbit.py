from __future__ import annotations
import numpy as np
from scipy.integrate import solve_ivp

MU_MARS = 42828.375214  # km^3/s^2
R_MARS = 3390.0


def _two_body(_t, state):
    r = state[:3]
    v = state[3:]
    rn = np.linalg.norm(r)
    a = -MU_MARS * r / rn**3
    return np.hstack((v, a))


def propagate_polar_orbit(altitude_km: float = 250.0, duration_s: float = 3 * 3600, dt_s: float = 10.0):
    r0 = R_MARS + altitude_km
    v0 = np.sqrt(MU_MARS / r0)
    x0 = np.array([r0, 0, 0, 0, 0, v0])  # polar in x-z plane
    t_eval = np.arange(0, duration_s + dt_s, dt_s)
    sol = solve_ivp(_two_body, [0, duration_s], x0, t_eval=t_eval, rtol=1e-10, atol=1e-12)
    return sol.t, sol.y.T
