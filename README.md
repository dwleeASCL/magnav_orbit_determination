# Mars Magnetic Anomaly-Aided Orbit Determination (Reproducible Package)

## Layout
- `src/magnav_od/`: reusable package modules
- `scripts/`: executable study scripts
- `data/`: magnetic model coefficients (`mars_g110_coeffs.txt` expected format: `n m g h`)
- `results/`: CSV outputs
- `figures/`: generated publication figures

## Reproduce
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy scipy pandas matplotlib
python scripts/run_study.py
```

## Notes on G110 model
- The evaluator in `src/magnav_od/magnetic.py` computes the Mars magnetic field using a degree/order spherical harmonic expansion up to 110.
- Place published G110 coefficients in `data/mars_g110_coeffs.txt` with columns `n m g h` (nT).
- If no file is found, the script uses a deterministic fallback coefficient set for pipeline testing.
