#!/usr/bin/env python3
"""Step 2.3: Run per-outcome LLM extraction on all downloaded studies.

For each study: count the outcomes in the abstract, check the count against the
WWC Findings tab (raw/<tier>/<study_id>/findings.json from run_scraper.py),
then extract metrics separately for every outcome. Writes
data/extracted/<tier>/<study_id>_<outcome_id>.json, where <tier> is the
outcome's own ESSA tier.

Usage:
    python scripts/run_extraction.py [--tiers tier1 tier2] [--study-ids 89343]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv()

from src.extractor import STUDY_SUMMARY_DIR, extract_all

DATA_DIR = Path(__file__).parent.parent / "data"
ALL_TIERS = ["tier1", "tier2", "tier3", "tier4"]


def main():
    parser = argparse.ArgumentParser(description="Run per-outcome LLM extraction on study PDFs")
    parser.add_argument(
        "--tiers",
        nargs="+",
        choices=ALL_TIERS,
        default=ALL_TIERS,
        help="Raw (search) tier folders to read studies from",
    )
    parser.add_argument("--study-ids", nargs="+", help="Only extract these study ids")
    args = parser.parse_args()

    extracted_dir = DATA_DIR / "extracted"
    results = extract_all(
        raw_dir=DATA_DIR / "raw",
        extracted_dir=extracted_dir,
        tiers=args.tiers,
        study_ids=args.study_ids,
    )

    total = sum(len(v) for v in results.values())
    mismatches = []
    for summary in sorted((extracted_dir / STUDY_SUMMARY_DIR).glob("*.json")):
        check = json.loads(summary.read_text()).get("outcome_count_check") or {}
        if check.get("match") is False:
            mismatches.append(f"{summary.stem}: abstract={check['abstract_count']} findings={check['findings_count']}")

    print(f"\nDone. Total outcome extractions: {total}")
    if mismatches:
        print(f"Outcome count mismatches (abstract vs. Findings): {len(mismatches)}")
        for m in mismatches:
            print(f"  {m}")


if __name__ == "__main__":
    main()
