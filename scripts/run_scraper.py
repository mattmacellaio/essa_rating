#!/usr/bin/env python3
"""Step 2.1–2.2: Scrape WWC, download study PDFs, and record per-outcome ESSA tiers.

For each study the Findings tab is parsed into one row per outcome measure,
with its ESSA tier taken from the "Evidence tier" column (or, if the page has
no such column, from the Review Details rating). The result is written to
data/raw/<tier>/<study_id>/findings.json.

Usage:
    python scripts/run_scraper.py [--tiers tier1 tier2] [--target 50]
    python scripts/run_scraper.py --study-url https://ies.ed.gov/ncee/WWC/Study/89343 --tier tier2
    python scripts/run_scraper.py --findings-only            # re-parse saved detail.html files
    python scripts/run_scraper.py --html saved_page.html     # parse one saved page, print JSON
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv()

from src.scraper import SEARCH_URLS, refresh_findings, scrape_all, scrape_study, scrape_tier
from src.wwc_findings import parse_findings, parse_wwc_study_id

DATA_DIR = Path(__file__).parent.parent / "data"


def main():
    parser = argparse.ArgumentParser(description="Scrape WWC study pages, PDFs and per-outcome tiers")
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
    parser.add_argument(
        "--study-url",
        nargs="+",
        help="Scrape only these WWC study pages (use with --tier)",
    )
    parser.add_argument(
        "--tier",
        choices=list(SEARCH_URLS.keys()),
        default="tier2",
        help="Raw folder to file --study-url pages under (default: tier2)",
    )
    parser.add_argument(
        "--findings-only",
        action="store_true",
        help="Skip downloading; re-parse findings.json from saved detail.html files",
    )
    parser.add_argument(
        "--html",
        type=Path,
        help="Parse one saved WWC study page and print its per-outcome tiers",
    )
    parser.add_argument(
        "--include-supplemental",
        action="store_true",
        help="Keep rows hidden under 'Show Supplemental Findings' (default: drop them)",
    )
    parser.add_argument(
        "--review",
        help="With --html: which WWC review to read (pane id or label text, "
        "e.g. 'Practice Guide'); default is the page's default review",
    )
    args = parser.parse_args()

    if args.html:
        url = args.study_url[0] if args.study_url else ""
        findings = parse_findings(
            args.html.read_text(errors="replace"),
            wwc_study_id=parse_wwc_study_id(url) or args.html.stem,
            review=args.review,
        )
        print(json.dumps(findings.to_dict(args.include_supplemental), indent=2))
        return

    if args.findings_only:
        n = refresh_findings(DATA_DIR / "raw", args.tiers, args.include_supplemental)
        print(f"Re-parsed findings for {n} studies")
        return

    if args.study_url:
        for url in args.study_url:
            meta = scrape_study(url, args.tier, DATA_DIR)
            print(json.dumps(meta, indent=2))
        return

    if set(args.tiers) == set(SEARCH_URLS.keys()):
        scrape_all(DATA_DIR, target_per_tier=args.target)
    else:
        for tier in args.tiers:
            scrape_tier(tier, DATA_DIR, target=args.target)


if __name__ == "__main__":
    main()
