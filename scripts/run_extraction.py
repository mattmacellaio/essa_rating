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

from src.extractor import UsageLimitReached, extract_all

DATA_DIR = Path(__file__).parent.parent / "data"
ALL_TIERS = ["tier1", "tier2", "tier3", "tier4"]
# "mixed" = studies whose WWC outcomes carry different tiers (opt-in: --tiers mixed)
GROUPS = ALL_TIERS + ["mixed"]


def main():
    parser = argparse.ArgumentParser(description="Run LLM extraction on study PDFs")
    parser.add_argument(
        "--tiers",
        nargs="+",
        choices=GROUPS,
        default=ALL_TIERS,
    )
    parser.add_argument("--force", action="store_true",
                        help="Re-extract studies that already have an extraction JSON")
    args = parser.parse_args()

    try:
        results = extract_all(
            raw_dir=DATA_DIR / "raw",
            extracted_dir=DATA_DIR / "extracted",
            tiers=args.tiers,
            skip_existing=not args.force,
        )
    except UsageLimitReached as exc:
        print(f"\nStopped: Anthropic API usage limit reached ({exc}).")
        print("Finished studies are saved; re-run later to continue where this stopped.")
        sys.exit(1)

    total = sum(len(v) for v in results.values())
    print(f"\nDone. Total extractions: {total}")


if __name__ == "__main__":
    main()
