from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from scipy.special import lpmv

MARS_RADIUS_KM = 3390.0

@dataclass
class MarsG110Model:
    nmax: int
    g: np.ndarray
    h: np.ndarray

    @classmethod
    def from_file(cls, path: str, nmax: int = 110) -> "MarsG110Model":
        g = np.zeros((nmax + 1, nmax + 1))
        h = np.zeros((nmax + 1, nmax + 1))
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                parts = s.replace(",", " ").split()
                if len(parts) < 4:
                    continue
                n, m = int(parts[0]), int(parts[1])
                if n > nmax or m > n:
                    continue
                g[n, m] = float(parts[2])
                h[n, m] = float(parts[3])
        if not np.any(g[1:, :] != 0):
            raise ValueError("No coefficients parsed. Expected columns: n m g h")
        return cls(nmax=nmax, g=g, h=h)

    @classmethod
    def fallback_demo(cls, nmax: int = 110) -> "MarsG110Model":
        g = np.zeros((nmax + 1, nmax + 1))
        h = np.zeros((nmax + 1, nmax + 1))
        g[1, 0] = -1500
        g[1, 1] = 400
        h[1, 1] = -300
        rng = np.random.default_rng(42)
        for n in range(2, nmax + 1):
            scale = 500 / (n**1.8)
            for m in range(n + 1):
                g[n, m] = rng.normal(0, scale)
                h[n, m] = rng.normal(0, scale)
        return cls(nmax=nmax, g=g, h=h)

    def field_ned_nT(self, r_km: float, lat_deg: float, lon_deg: float) -> np.ndarray:
        theta = np.deg2rad(90 - lat_deg)
        phi = np.deg2rad(lon_deg)
        ct = np.cos(theta)
        st = max(np.sin(theta), 1e-9)

        Br = 0.0
        Bt = 0.0
        Bp = 0.0
        a_over_r = MARS_RADIUS_KM / r_km

        for n in range(1, self.nmax + 1):
            ar_n2 = a_over_r ** (n + 2)
            for m in range(0, n + 1):
                P = lpmv(m, n, ct)
                Pm1 = lpmv(m, n - 1, ct) if n > 0 else 0.0
                dP_dtheta = (n * ct * P - (n + m) * Pm1) / st
                cosmp = np.cos(m * phi)
                sinmp = np.sin(m * phi)
                gm = self.g[n, m]
                hm = self.h[n, m]
                S = gm * cosmp + hm * sinmp
                T = -gm * sinmp + hm * cosmp
                Br += (n + 1) * ar_n2 * S * P
                Bt -= ar_n2 * S * dP_dtheta
                Bp -= ar_n2 * m * T * P / st

        # spherical->NED: North=-Btheta, East=Bphi, Down=-Br
        return np.array([-Bt, Bp, -Br])
