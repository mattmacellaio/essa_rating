#!/usr/bin/env python3
"""Step 2.5: Build feature matrix and train/test/holdout splits.

Usage:
    python scripts/run_features.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv()

from src.feature_pipeline import make_splits

DATA_DIR = Path(__file__).parent.parent / "data"


def main():
    print("Building feature matrix and splits…")
    splits = make_splits(
        validated_dir=DATA_DIR / "validated",
        splits_dir=DATA_DIR / "splits",
    )
    print(f"\nSplits written to {DATA_DIR / 'splits'}")
    for name, (X, y) in splits.items():
        print(f"  {name}: {len(X)} samples, {X.shape[1]} features")


if __name__ == "__main__":
    main()
