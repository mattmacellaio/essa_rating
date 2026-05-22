#!/usr/bin/env python3
"""Step 2.1–2.2: Scrape WWC and download study PDFs.

Usage:
    python scripts/run_scraper.py [--tiers tier1 tier2] [--target 50]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv()

from src.scraper import SEARCH_URLS, scrape_all, scrape_tier

DATA_DIR = Path(__file__).parent.parent / "data"


def main():
    parser = argparse.ArgumentParser(description="Scrape WWC study pages and PDFs")
    parser.add_argument(
        "--tiers",
        nargs="+",
        choices=list(SEARCH_URLS.keys()),
        default=list(SEARCH_URLS.keys()),
        help="Which tiers to scrape (default: all)",
    )
    parser.add_argument(
        "--target",
        type=int,
        default=50,
        help="Studies to collect per tier (default: 50)",
    )
    args = parser.parse_args()

    if set(args.tiers) == set(SEARCH_URLS.keys()):
        scrape_all(DATA_DIR, target_per_tier=args.target)
    else:
        for tier in args.tiers:
            scrape_tier(tier, DATA_DIR, target=args.target)


if __name__ == "__main__":
    main()
