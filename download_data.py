"""Download the Cookie Cats dataset from Kaggle (no login needed) into data/raw/."""
from pathlib import Path
import shutil

import kagglehub

RAW = Path(__file__).parent / "data" / "raw"

if __name__ == "__main__":
    src = Path(kagglehub.dataset_download("yufengsui/mobile-games-ab-testing"))
    RAW.mkdir(parents=True, exist_ok=True)
    for f in src.glob("*.csv"):
        shutil.copy2(f, RAW / f.name)
    print(f"Saved to {RAW}")
