#!/usr/bin/env python3
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa

from src.magnav_od.magnetic import MarsG110Model, MARS_RADIUS_KM
from src.magnav_od.orbit import propagate_polar_orbit, R_MARS
from src.magnav_od.analysis import compute_observables, run_noise_sensitivity

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIG = ROOT / "figures"
RES = ROOT / "results"
for p in [FIG, RES]:
    p.mkdir(exist_ok=True)

coeff_file = DATA / "mars_g110_coeffs.txt"
if coeff_file.exists():
    model = MarsG110Model.from_file(str(coeff_file), nmax=110)
else:
    model = MarsG110Model.fallback_demo(110)

t, states = propagate_polar_orbit()
bmag, grads, triggers, lat, lon = compute_observables(model, states)
summary, rmse_curves = run_noise_sensitivity(t, states, bmag, [0.01, 0.1, 1, 5, 10])

pd.DataFrame({"t_s": t, "x_km": states[:,0], "y_km": states[:,1], "z_km": states[:,2], "B_nT": bmag, "grad": grads, "trigger": triggers.astype(int), "lat_deg": lat, "lon_deg": lon}).to_csv(RES / "timeseries.csv", index=False)
summary.to_csv(RES / "noise_sensitivity.csv", index=False)

# field map
lats = np.linspace(-90, 90, 121)
lons = np.linspace(-180, 180, 241)
LON, LAT = np.meshgrid(lons, lats)
BM = np.zeros_like(LON)
r_eval = R_MARS + 250
for i in range(LAT.shape[0]):
    for j in range(LAT.shape[1]):
        BM[i,j] = np.linalg.norm(model.field_ned_nT(r_eval, LAT[i,j], LON[i,j]))

plt.figure(figsize=(10,4))
plt.pcolormesh(lons, lats, BM, shading='auto', cmap='viridis')
plt.plot(lon, lat, 'w-', lw=1)
plt.colorbar(label='|B| [nT]')
plt.xlabel('Longitude [deg]'); plt.ylabel('Latitude [deg]'); plt.title('Mars Magnetic Field Map + Ground Track')
plt.tight_layout(); plt.savefig(FIG / 'field_map_groundtrack.png', dpi=300); plt.close()

# 3D orbit
for colored in [False, True]:
    fig = plt.figure(figsize=(6,6))
    ax = fig.add_subplot(111, projection='3d')
    u = np.linspace(0, 2*np.pi, 80); v = np.linspace(0, np.pi, 40)
    xs = R_MARS*np.outer(np.cos(u), np.sin(v)); ys = R_MARS*np.outer(np.sin(u), np.sin(v)); zs = R_MARS*np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(xs, ys, zs, color='coral', alpha=0.25, linewidth=0)
    if colored:
        p = ax.scatter(states[:,0], states[:,1], states[:,2], c=bmag, s=3, cmap='plasma')
        fig.colorbar(p, ax=ax, pad=0.1, label='|B| [nT]')
        name='orbit_3d_colored_B.png'
    else:
        ax.plot(states[:,0], states[:,1], states[:,2], 'k-', lw=1.2)
        name='orbit_3d.png'
    ax.set_xlabel('x [km]'); ax.set_ylabel('y [km]'); ax.set_zlabel('z [km]'); ax.set_title('250 km Polar Orbit')
    ax.set_box_aspect([1,1,1]); plt.tight_layout(); plt.savefig(FIG / name, dpi=300); plt.close()

plt.figure(figsize=(8,4))
for s, rmse in rmse_curves.items():
    plt.plot(t/60, rmse, label=f'{s} nT')
plt.xlabel('Time [min]'); plt.ylabel('RMSE [km]'); plt.title('RMSE vs Time'); plt.legend(); plt.grid(True, alpha=.3)
plt.tight_layout(); plt.savefig(FIG / 'rmse_vs_time.png', dpi=300); plt.close()

plt.figure(figsize=(6,4))
plt.loglog(summary['sigma_eff_nT'], summary['final_rmse_km'], 'o-')
plt.xlabel(r'$\sigma_{eff}$ [nT]'); plt.ylabel('Final RMSE [km]'); plt.title('RMSE vs Noise')
plt.grid(True, which='both', alpha=.3)
plt.tight_layout(); plt.savefig(FIG / 'rmse_vs_sigma.png', dpi=300); plt.close()

print('Done. Outputs in results/ and figures/.')
