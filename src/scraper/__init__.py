"""WWC scraper — Steps 2.1 and 2.2.

Collects WWC study reviews per ESSA tier and downloads the *reviewed study itself*
(not the WWC protocol/handbook/guidance PDFs linked on every page), validating each
document before it is stored. See ``pipeline.py`` for the storage layout.

Modules:
    http      polite fetching, block detection
    wwc       WWC search/study page parsing
    findings  per-outcome ESSA tiers from the WWC Findings tab (findings.json) and
              study placement (tierN / mixed)
    sources   ERIC / OpenAlex lookups, landing-page link discovery
    validate  "is this the WWC-reviewed study?" heuristics + optional Claude check
    resolver  deterministic candidate exploration
    agent     Claude tool-use agent for studies the resolver cannot resolve
    pipeline  orchestration, storage, manifests
"""

from .findings import classify, parse_findings, parse_wwc_study_id
from .pipeline import (
    Scraper,
    reconcile,
    scrape_all,
    scrape_studies,
    scrape_tier,
    write_manifests,
)
from .wwc import SEARCH_URLS

__all__ = ["SEARCH_URLS", "Scraper", "classify", "parse_findings", "parse_wwc_study_id",
           "reconcile", "scrape_all", "scrape_studies", "scrape_tier", "write_manifests"]
