#!/usr/bin/env python3
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from magnav_od.analysis import compute_observables, run_noise_sensitivity
from magnav_od.config import StudyConfig
from magnav_od.io import ensure_layout
from magnav_od.magnetic import MarsG110Model
from magnav_od.orbit import R_MARS, propagate_polar_orbit


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ensure_layout(root)
    data_dir, fig_dir, result_dir = root / "data", root / "figures", root / "results"
    cfg = StudyConfig()

    coeff_file = data_dir / "mars_g110_coeffs.txt"
    model = MarsG110Model.from_file(str(coeff_file), nmax=cfg.nmax) if coeff_file.exists() else MarsG110Model.fallback_demo(cfg.nmax)

    t, states = propagate_polar_orbit(cfg.altitude_km, cfg.duration_s, cfg.dt_s)
    bmag, grads, triggers, lat, lon = compute_observables(model, states)
    summary, rmse_curves = run_noise_sensitivity(t, states, bmag, cfg.sigma_eff_nT)

    pd.DataFrame({"t_s": t, "x_km": states[:, 0], "y_km": states[:, 1], "z_km": states[:, 2], "B_nT": bmag, "grad_h": grads, "trigger": triggers.astype(int), "lat": lat, "lon": lon}).to_csv(result_dir / "timeseries.csv", index=False)
    summary.to_csv(result_dir / "noise_sensitivity.csv", index=False)

    lats = np.linspace(-90, 90, 121); lons = np.linspace(-180, 180, 241)
    LON, LAT = np.meshgrid(lons, lats); BM = np.zeros_like(LON)
    for i in range(LAT.shape[0]):
        for j in range(LAT.shape[1]):
            BM[i, j] = np.linalg.norm(model.field_ned_nT(R_MARS + cfg.altitude_km, LAT[i, j], LON[i, j]))

    plt.figure(figsize=(10, 4)); plt.pcolormesh(lons, lats, BM, shading="auto", cmap="viridis"); plt.plot(lon, lat, "w-", lw=1)
    plt.colorbar(label="|B| [nT]"); plt.xlabel("Longitude [deg]"); plt.ylabel("Latitude [deg]"); plt.title("Mars magnetic field map + ground track")
    plt.tight_layout(); plt.savefig(fig_dir / "field_map_groundtrack.png", dpi=300); plt.close()

    fig = plt.figure(figsize=(6, 6)); ax = fig.add_subplot(111, projection="3d"); ax.plot(states[:,0], states[:,1], states[:,2], "k-")
    ax.set_title("3D orbit around Mars"); plt.tight_layout(); plt.savefig(fig_dir / "orbit_3d.png", dpi=300); plt.close()

    fig = plt.figure(figsize=(6, 6)); ax = fig.add_subplot(111, projection="3d"); p = ax.scatter(states[:,0], states[:,1], states[:,2], c=bmag, s=4, cmap="plasma")
    fig.colorbar(p, ax=ax, label="|B| [nT]"); ax.set_title("3D orbit colored by |B|"); plt.tight_layout(); plt.savefig(fig_dir / "orbit_3d_colored_B.png", dpi=300); plt.close()

    plt.figure(figsize=(8, 4)); [plt.plot(t / 60, rmse, label=f"{s} nT") for s, rmse in rmse_curves.items()]
    plt.xlabel("Time [min]"); plt.ylabel("RMSE [km]"); plt.title("RMSE vs time"); plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(fig_dir / "rmse_vs_time.png", dpi=300); plt.close()

    plt.figure(figsize=(6, 4)); plt.loglog(summary["sigma_eff_nT"], summary["final_rmse_km"], "o-")
    plt.xlabel("sigma_eff [nT]"); plt.ylabel("Final RMSE [km]"); plt.title("RMSE vs sigma_eff"); plt.grid(which="both", alpha=0.3)
    plt.tight_layout(); plt.savefig(fig_dir / "rmse_vs_sigma.png", dpi=300); plt.close()


if __name__ == "__main__":
    main()
