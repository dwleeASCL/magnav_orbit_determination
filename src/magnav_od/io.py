from pathlib import Path

def ensure_layout(root: Path):
    for name in ["data", "figures", "results", "scripts", "src"]:
        (root / name).mkdir(exist_ok=True)
