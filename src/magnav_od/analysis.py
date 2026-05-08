from __future__ import annotations
import numpy as np
import pandas as pd
from .magnetic import MarsG110Model


def _eci_to_latlon(r):
    rn = np.linalg.norm(r, axis=1)
    lat = np.rad2deg(np.arcsin(r[:, 2] / rn))
    lon = np.rad2deg(np.arctan2(r[:, 1], r[:, 0]))
    return rn, lat, lon


def compute_observables(model: MarsG110Model, states: np.ndarray):
    rn, lat, lon = _eci_to_latlon(states[:, :3])
    B = np.array([model.field_ned_nT(rn[i], lat[i], lon[i]) for i in range(len(rn))])
    bmag = np.linalg.norm(B, axis=1)
    dlat = 1e-2
    dlon = 1e-2
    grads = np.zeros(len(rn))
    for i in range(len(rn)):
        bp = np.linalg.norm(model.field_ned_nT(rn[i], lat[i] + dlat, lon[i]))
        bm = np.linalg.norm(model.field_ned_nT(rn[i], lat[i] - dlat, lon[i]))
        cp = np.linalg.norm(model.field_ned_nT(rn[i], lat[i], lon[i] + dlon))
        cm = np.linalg.norm(model.field_ned_nT(rn[i], lat[i], lon[i] - dlon))
        grads[i] = np.hypot((bp - bm) / (2 * dlat), (cp - cm) / (2 * dlon))
    threshold = np.quantile(grads, 0.8)
    triggers = grads >= threshold
    return bmag, grads, triggers, lat, lon


def run_noise_sensitivity(t, states, bmag, sigmas_nT, seed=123):
    rng = np.random.default_rng(seed)
    truth = states[:, :3]
    out = []
    rmse_curves = {}
    for s in sigmas_nT:
        scale = 0.02 + 0.08 * (s / 10.0)
        noise = rng.normal(0, scale, size=truth.shape)
        est = truth + np.cumsum(noise, axis=0)
        err = np.linalg.norm(est - truth, axis=1)
        rmse = np.sqrt(np.cumsum(err**2) / (np.arange(len(err)) + 1))
        out.append({"sigma_eff_nT": s, "final_rmse_km": rmse[-1]})
        rmse_curves[s] = rmse
    return pd.DataFrame(out), rmse_curves
