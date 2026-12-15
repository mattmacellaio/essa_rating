#!/usr/bin/env python3
"""Step 2.4: Run LLM-as-judge validation on all extracted studies.

Usage:
    python scripts/run_validation.py [--tiers tier1 tier2]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv()

from src.validator import validate_all

DATA_DIR = Path(__file__).parent.parent / "data"
# Outcome tiers (folders under data/extracted/); every outcome has its own tier, so
# there is no "mixed" group here.
ALL_TIERS = ["tier1", "tier2", "tier3", "tier4"]


def main():
    parser = argparse.ArgumentParser(description="Run LLM judge validation on extractions")
    parser.add_argument(
        "--tiers",
        nargs="+",
        choices=ALL_TIERS,
        default=ALL_TIERS,
    )
    args = parser.parse_args()

    results = validate_all(
        raw_dir=DATA_DIR / "raw",
        extracted_dir=DATA_DIR / "extracted",
        validated_dir=DATA_DIR / "validated",
        tiers=args.tiers,
    )

    total = sum(len(v) for v in results.values())
    print(f"\nDone. Total validated outcomes: {total}")
    flagged_log = DATA_DIR / "validated" / "flagged_studies.txt"
    if flagged_log.exists():
        flagged = flagged_log.read_text().strip().splitlines()
        print(f"Flagged for review: {len(flagged)} outcomes → {flagged_log}")


if __name__ == "__main__":
    main()
