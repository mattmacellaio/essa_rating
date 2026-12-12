"""WWC search-page scraper — Steps 2.1 and 2.2.

Scrapes the What Works Clearinghouse search pages for all four ESSA tiers,
downloads detail pages and source PDFs, and writes structured metadata.

For every study it also parses the Findings tab into per-outcome ESSA tiers
(see src/wwc_findings.py) and writes raw/<tier>/<study_id>/findings.json.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

from .wwc_findings import parse_eric_id, parse_findings, parse_wwc_study_id

BASE_URL = "https://ies.ed.gov"
SEARCH_URLS: dict[str, str] = {
    "tier1": f"{BASE_URL}/ncee/WWC/Search/Products?searchTerm=&&&&EvidenceTier=1&publicationDate=10",
    "tier2": f"{BASE_URL}/ncee/WWC/Search/Products?searchTerm=&&&&EvidenceTier=2&publicationDate=10",
    "tier3": f"{BASE_URL}/ncee/WWC/Search/Products?searchTerm=&&&&EvidenceTier=3&publicationDate=10",
    "tier4": f"{BASE_URL}/ncee/WWC/Search/Products?searchTerm=&&&&EvidenceTier=4&publicationDate=10",
}
TARGET_PER_TIER = 50
SLEEP_BETWEEN_REQUESTS = 1.5  # seconds — be polite to the server

_SESSION: Optional[requests.Session] = None


def _session() -> requests.Session:
    global _SESSION
    if _SESSION is None:
        _SESSION = requests.Session()
        _SESSION.headers.update(
            {"User-Agent": "ESSA-Rating-Research-Pipeline/0.1 (academic use)"}
        )
    return _SESSION


def _get(url: str, **kwargs) -> requests.Response:
    resp = _session().get(url, timeout=30, **kwargs)
    resp.raise_for_status()
    return resp


# ---------------------------------------------------------------------------
# Step 2.1 — parse search results page
# ---------------------------------------------------------------------------

def _parse_search_page(html: str) -> list[str]:
    """Return all study detail hrefs found on a WWC search results page."""
    soup = BeautifulSoup(html, "lxml")
    hrefs: list[str] = []
    for a in soup.find_all("a", href=True):
        href: str = a["href"]
        if "/ncee/WWC/" in href and href not in hrefs:
            hrefs.append(href)
    # Only study pages carry a per-outcome Findings tab; prefer them when present
    # so navigation links are not scraped as studies.
    study_hrefs = [h for h in hrefs if parse_wwc_study_id(h)]
    return study_hrefs or hrefs


def _collect_study_urls(tier: str, target: int = TARGET_PER_TIER) -> list[str]:
    """Paginate through the WWC search and collect up to `target` detail URLs."""
    base_search = SEARCH_URLS[tier]
    collected: list[str] = []
    page = 1

    while len(collected) < target:
        url = f"{base_search}&page={page}"
        try:
            resp = _get(url)
        except requests.HTTPError as exc:
            print(f"[{tier}] HTTP error on page {page}: {exc}")
            break

        hrefs = _parse_search_page(resp.text)
        if not hrefs:
            break

        for href in hrefs:
            detail_url = urljoin(BASE_URL, href)
            if detail_url not in collected:
                collected.append(detail_url)
                if len(collected) >= target:
                    break

        page += 1
        time.sleep(SLEEP_BETWEEN_REQUESTS)

    return collected[:target]


# ---------------------------------------------------------------------------
# Step 2.2 — download detail page and source PDF
# ---------------------------------------------------------------------------

def _find_pdf_link(soup: BeautifulSoup) -> Optional[str]:
    """Best-effort: find a PDF link or external source link on a detail page."""
    for a in soup.find_all("a", href=True):
        href: str = a["href"]
        if href.lower().endswith(".pdf"):
            return urljoin(BASE_URL, href)
    # Fall back: first external link that looks like a journal/report
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if href.startswith("http") and "ies.ed.gov" not in href:
            return href
    return None


def _download_study(
    study_url: str,
    tier: str,
    study_id: str,
    out_dir: Path,
) -> dict:
    """Download detail page + PDF for one study. Returns metadata dict."""
    study_dir = out_dir / tier / study_id
    study_dir.mkdir(parents=True, exist_ok=True)

    metadata: dict = {
        "study_id": study_id,
        "url": study_url,
        "wwc_tier": tier,
        "scraped_at": datetime.now(timezone.utc).isoformat(),
        "pdf_path": None,
        "external_link": None,
    }

    # Save detail HTML
    try:
        resp = _get(study_url)
        (study_dir / "detail.html").write_bytes(resp.content)
    except requests.HTTPError as exc:
        metadata["error"] = str(exc)
        (study_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
        return metadata

    metadata["wwc_study_id"] = parse_wwc_study_id(study_url)
    metadata["eric_id"] = parse_eric_id(resp.text)
    findings = write_findings(study_dir, resp.text, metadata)
    metadata["n_outcomes"] = findings["n_outcomes"]
    metadata["outcome_tier_counts"] = findings["tier_counts"]

    soup = BeautifulSoup(resp.text, "lxml")
    pdf_url = _find_pdf_link(soup)

    if pdf_url and pdf_url.lower().endswith(".pdf"):
        try:
            time.sleep(SLEEP_BETWEEN_REQUESTS)
            pdf_resp = _get(pdf_url, stream=True)
            pdf_path = study_dir / "source.pdf"
            with pdf_path.open("wb") as f:
                for chunk in pdf_resp.iter_content(chunk_size=8192):
                    f.write(chunk)
            metadata["pdf_path"] = str(pdf_path)
        except requests.HTTPError as exc:
            metadata["pdf_error"] = str(exc)
    elif pdf_url:
        (study_dir / "source_link.txt").write_text(pdf_url)
        metadata["external_link"] = pdf_url

    (study_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    return metadata


# ---------------------------------------------------------------------------
# Per-outcome ESSA tiers (Findings tab)
# ---------------------------------------------------------------------------

FINDINGS_FILE = "findings.json"


def write_findings(
    study_dir: Path,
    html: str,
    metadata: dict,
    include_supplemental: bool = False,
) -> dict:
    """Parse per-outcome tiers from a detail page and write findings.json."""
    findings = parse_findings(
        html,
        wwc_study_id=metadata.get("wwc_study_id"),
        fallback_tier=metadata.get("wwc_tier"),
    )
    record = {
        "study_id": metadata.get("study_id"),
        "url": metadata.get("url"),
        "search_tier": metadata.get("wwc_tier"),
        "eric_id": metadata.get("eric_id"),
        **findings.to_dict(include_supplemental=include_supplemental),
    }
    (study_dir / FINDINGS_FILE).write_text(json.dumps(record, indent=2))
    for w in findings.warnings:
        print(f"  [WARN] {metadata.get('study_id')}: {w}")
    return record


def refresh_findings(
    raw_dir: Path,
    tiers: list[str],
    include_supplemental: bool = False,
) -> int:
    """Re-parse findings.json from already-downloaded detail.html files (no network)."""
    count = 0
    for tier in tiers:
        for detail in sorted((raw_dir / tier).glob("*/detail.html")):
            study_dir = detail.parent
            meta_path = study_dir / "metadata.json"
            metadata = json.loads(meta_path.read_text()) if meta_path.exists() else {
                "study_id": study_dir.name, "wwc_tier": tier
            }
            html = detail.read_text(errors="replace")
            metadata.setdefault("wwc_study_id", parse_wwc_study_id(metadata.get("url", "")))
            metadata.setdefault("eric_id", parse_eric_id(html))
            rec = write_findings(study_dir, html, metadata, include_supplemental)
            metadata["n_outcomes"] = rec["n_outcomes"]
            metadata["outcome_tier_counts"] = rec["tier_counts"]
            meta_path.write_text(json.dumps(metadata, indent=2))
            count += 1
    return count


def scrape_study(url: str, tier: str, data_dir: Path, study_id: Optional[str] = None) -> dict:
    """Download and parse a single WWC study page (e.g. .../WWC/Study/89343)."""
    study_id = study_id or parse_wwc_study_id(url) or "study_manual"
    return _download_study(url, tier, study_id, data_dir / "raw")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def scrape_tier(tier: str, data_dir: Path, target: int = TARGET_PER_TIER) -> list[dict]:
    """Scrape one tier end-to-end. Returns list of metadata dicts."""
    print(f"\n=== Scraping {tier} (target: {target} studies) ===")
    study_urls = _collect_study_urls(tier, target)
    print(f"  Found {len(study_urls)} study URLs")

    results = []
    for i, url in enumerate(tqdm(study_urls, desc=tier)):
        # Prefer the WWC study id (e.g. "89343") so outputs can be traced back.
        study_id = parse_wwc_study_id(url) or f"study_{i+1:03d}"
        meta = _download_study(url, tier, study_id, data_dir / "raw")
        results.append(meta)
        time.sleep(SLEEP_BETWEEN_REQUESTS)

    return results


def scrape_all(data_dir: Path, target_per_tier: int = TARGET_PER_TIER) -> dict[str, list[dict]]:
    """Scrape all four tiers. Returns mapping of tier → metadata list."""
    all_results: dict[str, list[dict]] = {}
    for tier in SEARCH_URLS:
        all_results[tier] = scrape_tier(tier, data_dir, target_per_tier)
    return all_results
