#!/usr/bin/env python3
"""Step 2.1–2.2: Scrape WWC study reviews, download the reviewed studies, and record
per-outcome ESSA tiers.

For every WWC study page, the scraper follows ERIC records, "Retrieved from" links,
DOIs and open-access copies to the study's own full text, validates each document
(title/authors match, reads like an empirical study, not a WWC protocol or handbook),
and stores it in data/raw/<group>/scraped/<wwc_id>/ together with findings.json.

findings.json has one entry per outcome on the WWC Findings tab with its ESSA tier,
taken from the "Evidence tier" column, else the Standards 5.x domain rating, else the
Review Details rating (see src/scraper/findings.py). <group> is the tier shared by all
rated outcomes, or "mixed" when the outcomes carry different tiers. Study pages whose
research study could not be obtained (e.g. publisher sites that block scripts) are
moved to data/rejected/<wwc_id>/ and skipped on later runs.

With ANTHROPIC_API_KEY set, Claude double-checks each accepted document and an agent
searches further for studies the deterministic resolver could not resolve.

Usage:
    python scripts/run_scraper.py [--tiers tier1 tier2] [--target 50]
    python scripts/run_scraper.py --study 95266 --study 95251
    python scripts/run_scraper.py --no-llm --max-studies 5      # cheap dry run
    python scripts/run_scraper.py --findings-only               # re-parse saved detail.html files
    python scripts/run_scraper.py --html saved_page.html        # parse one saved page, print JSON
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv()

from src.scraper import SEARCH_URLS, Scraper, classify, reconcile, scrape_studies

DATA_DIR = Path(__file__).parent.parent / "data"


def main():
    parser = argparse.ArgumentParser(
        description="Scrape WWC study pages, study full texts and per-outcome ESSA tiers")
    parser.add_argument("--tiers", nargs="+", choices=list(SEARCH_URLS.keys()),
                        default=list(SEARCH_URLS.keys()),
                        help="WWC search lists to walk (default: all)")
    parser.add_argument("--target", type=int, default=50,
                        help="Studies whose outcomes are all that tier to collect per tier "
                             "(default: 50); mixed studies are kept but not counted")
    parser.add_argument("--max-studies", type=int, default=None,
                        help="Max WWC pages to process per tier in this run")
    parser.add_argument("--study", action="append", default=[], metavar="WWC_ID",
                        help="Scrape specific WWC study IDs (repeatable)")
    parser.add_argument("--no-llm", action="store_true",
                        help="Heuristic validation only; no Claude check and no agent")
    parser.add_argument("--no-agent", action="store_true",
                        help="Keep the Claude document check but skip the search agent")
    parser.add_argument("--exact-only", action="store_true",
                        help="Only accept the exact manuscript WWC cites; by default another "
                             "manuscript of the same study (e.g. its working paper) is accepted "
                             "when the cited one is unavailable")
    parser.add_argument("--retry-failed", action="store_true",
                        help="Re-try studies that have a folder in data/rejected/")
    parser.add_argument("--refresh", action="store_true",
                        help="Re-scrape studies even if they already have a document")
    parser.add_argument("--reconcile-only", action="store_true",
                        help="Re-file existing folders and manual downloads by their WWC "
                             "outcome tiers, write missing findings.json files and manifests, "
                             "then exit (reads WWC pages only; downloads nothing)")
    parser.add_argument("--findings-only", action="store_true",
                        help="Offline: rebuild findings.json from every saved detail.html, "
                             "re-file folders by the result and rewrite the manifests")
    parser.add_argument("--include-supplemental", action="store_true",
                        help="Keep rows hidden under 'Show Supplemental Findings' in "
                             "findings.json (default: drop them)")
    parser.add_argument("--html", type=Path,
                        help="Parse one saved WWC study page and print its per-outcome tiers "
                             "and placement")
    parser.add_argument("--review",
                        help="With --html: which WWC review to read (pane id or label text, "
                             "e.g. 'Practice Guide'); default is the governing review")
    args = parser.parse_args()

    if args.html:
        result = classify(args.html.read_text(errors="replace"), wwc_study_id=args.html.stem,
                          review=args.review, include_supplemental=args.include_supplemental)
        print(json.dumps(result, indent=2))
        return

    opts = dict(
        use_llm=not args.no_llm,
        use_agent=not (args.no_llm or args.no_agent),
        accept_alternates=not args.exact_only,
        retry_failed=args.retry_failed,
        refresh=args.refresh,
        include_supplemental=args.include_supplemental,
    )
    if args.findings_only:
        reconcile(DATA_DIR, reparse=True, accept_alternates=not args.exact_only,
                  include_supplemental=args.include_supplemental)
    elif args.reconcile_only:
        reconcile(DATA_DIR, match_manual=True, accept_alternates=not args.exact_only,
                  include_supplemental=args.include_supplemental)
    elif args.study:
        scrape_studies(args.study, DATA_DIR, **opts)
    else:
        scraper = Scraper(DATA_DIR, **opts)
        for tier in args.tiers:
            scraper.scrape_tier(tier, target=args.target, max_studies=args.max_studies)
    print(f"\nManifest: {DATA_DIR / 'raw' / 'scrape_manifest.csv'}")
    print(f"Outcome-level tier ratings: {DATA_DIR / 'raw' / 'outcome_ratings.json'}")
    print(f"Rejected (download by hand, then --retry-failed): "
          f"{DATA_DIR / 'rejected' / 'rejected_studies.csv'}")


if __name__ == "__main__":
    main()
