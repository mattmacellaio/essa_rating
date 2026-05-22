#!/usr/bin/env python3
"""Phase 3: Train and evaluate the multiclass ESSA tier classifier.

Usage:
    python scripts/run_classifier.py [--holdout]

The --holdout flag triggers final holdout evaluation. Only use this flag
once, after all model selection and tuning is complete.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv()

from src.classifier import train_and_evaluate

DATA_DIR = Path(__file__).parent.parent / "data"
RESULTS_DIR = Path(__file__).parent.parent / "results"


def main():
    parser = argparse.ArgumentParser(description="Train ESSA tier classifier")
    parser.add_argument(
        "--holdout",
        action="store_true",
        help="Run final holdout evaluation for the best model (use only once)",
    )
    args = parser.parse_args()

    summary = train_and_evaluate(
        splits_dir=DATA_DIR / "splits",
        results_dir=RESULTS_DIR,
        run_holdout=args.holdout,
    )

    print(f"\nBest model:   {summary['best_model']}")
    print(f"Test macro-F1: {summary['best_test_macro_f1']:.4f}")
    if "holdout_metrics" in summary:
        print(f"Holdout macro-F1: {summary['holdout_metrics']['macro_f1']:.4f}")
    print(f"\nResults written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
