from dataclasses import dataclass

@dataclass(frozen=True)
class StudyConfig:
    altitude_km: float = 250.0
    duration_s: float = 3 * 3600
    dt_s: float = 10.0
    sigma_eff_nT: tuple = (0.01, 0.1, 1.0, 5.0, 10.0)
    nmax: int = 110
