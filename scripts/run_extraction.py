#!/usr/bin/env python3
"""Step 2.3: Run LLM extraction on all downloaded studies.

Usage:
    python scripts/run_extraction.py [--tiers tier1 tier2]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv()

from src.extractor import extract_all

DATA_DIR = Path(__file__).parent.parent / "data"
ALL_TIERS = ["tier1", "tier2", "tier3", "tier4"]


def main():
    parser = argparse.ArgumentParser(description="Run LLM extraction on study PDFs")
    parser.add_argument(
        "--tiers",
        nargs="+",
        choices=ALL_TIERS,
        default=ALL_TIERS,
    )
    args = parser.parse_args()

    results = extract_all(
        raw_dir=DATA_DIR / "raw",
        extracted_dir=DATA_DIR / "extracted",
        tiers=args.tiers,
    )

    total = sum(len(v) for v in results.values())
    print(f"\nDone. Total extractions: {total}")


if __name__ == "__main__":
    main()
