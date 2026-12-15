"""Parsing of WWC search-result pages and individual study-review pages."""

from __future__ import annotations

import html as htmllib
import re
from dataclasses import asdict, dataclass, field
from typing import Optional
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from .http import Fetcher
from .textutil import ERIC_ID_RE, find_dois

BASE_URL = "https://ies.ed.gov"
SEARCH_URLS: dict[str, str] = {
    "tier1": f"{BASE_URL}/ncee/WWC/Search/Products?searchTerm=&&&&EvidenceTier=1&publicationDate=10",
    "tier2": f"{BASE_URL}/ncee/WWC/Search/Products?searchTerm=&&&&EvidenceTier=2&publicationDate=10",
    "tier3": f"{BASE_URL}/ncee/WWC/Search/Products?searchTerm=&&&&EvidenceTier=3&publicationDate=10",
    "tier4": f"{BASE_URL}/ncee/WWC/Search/Products?searchTerm=&&&&EvidenceTier=4&publicationDate=10",
}
# All reviews of individual studies, including ineligible ones (used to look up a study's tier)
ALL_STUDIES_URL = f"{BASE_URL}/ncee/WWC/Search/Products?productType=3&includeIneligible=1"
# Hidden EvidenceTierId on search rows -> our tier labels
EVIDENCE_TIER_IDS = {"1": "tier1", "2": "tier2", "3": "tier3", "9": "tier4"}

_STUDY_HREF = re.compile(r"/ncee/WWC/Study/(\d+)\b", re.IGNORECASE)


@dataclass
class SearchRow:
    wwc_id: str
    url: str
    title: str
    evidence_tier_id: Optional[str]


@dataclass
class WWCStudy:
    wwc_id: str
    url: str
    tier: str
    title: str = ""
    citation: str = ""
    author_surnames: list[str] = field(default_factory=list)
    year: Optional[str] = None
    eric_ids: list[str] = field(default_factory=list)
    dois: list[str] = field(default_factory=list)
    retrieved_from: list[str] = field(default_factory=list)  # non-ERIC "Retrieved from" links
    additional_sources: list[str] = field(default_factory=list)  # citation strings
    rating: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        """Human/LLM-readable description of what the target document is."""
        lines = [
            f"WWC study page: {self.url}",
            f"Title: {self.title}",
            f"Citation: {self.citation}",
        ]
        if self.eric_ids:
            lines.append(f"ERIC IDs: {', '.join(self.eric_ids)}")
        if self.dois:
            lines.append(f"DOIs: {', '.join(self.dois)}")
        if self.retrieved_from:
            lines.append(f"Retrieved-from links: {', '.join(self.retrieved_from)}")
        if self.rating:
            lines.append(f"WWC rating: {self.rating}")
        if self.additional_sources:
            lines.append("Additional sources (other manuscripts about the same study):")
            lines.extend(f"  - {s}" for s in self.additional_sources)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Search pages
# ---------------------------------------------------------------------------

def parse_search_page(html: str) -> list[SearchRow]:
    """Return study-review rows from a WWC search page (nav/menu links are ignored)."""
    soup = BeautifulSoup(html, "lxml")
    rows: list[SearchRow] = []
    seen: set[str] = set()
    for tr in soup.select("tbody tr"):
        a = tr.find("a", href=_STUDY_HREF)
        if not a:
            continue
        wwc_id = _STUDY_HREF.search(a["href"]).group(1)
        if wwc_id in seen:
            continue
        seen.add(wwc_id)
        tier_span = tr.find("span", attrs={"name": "EvidenceTierId"})
        title = re.sub(r"\s*\(\d{4}\)\s*$", "", htmllib.unescape(a.get_text(" ", strip=True)))
        rows.append(SearchRow(
            wwc_id=wwc_id,
            url=urljoin(BASE_URL, a["href"]),
            title=title,
            evidence_tier_id=tier_span.get_text(strip=True) if tier_span else None,
        ))
    return rows


def list_tier_studies(fetcher: Fetcher, tier: str) -> list[SearchRow]:
    """All study-review rows for one tier (the WWC returns every result on one page)."""
    res = fetcher.get(SEARCH_URLS[tier])
    if not res.ok:
        raise RuntimeError(f"[{tier}] search page failed: {res.status} {res.error or ''}")
    return parse_search_page(res.text)


def lookup_tier(fetcher: Fetcher, wwc_id: str) -> Optional[str]:
    """Find which tier a WWC study belongs to, using the all-studies search page."""
    res = fetcher.get(ALL_STUDIES_URL)
    if not res.ok:
        return None
    for row in parse_search_page(res.text):
        if row.wwc_id == wwc_id:
            return EVIDENCE_TIER_IDS.get(row.evidence_tier_id or "")
    return None


# ---------------------------------------------------------------------------
# Study detail pages
# ---------------------------------------------------------------------------

def _surnames(author_part: str) -> list[str]:
    """Best-effort surname extraction from the author part of a WWC citation."""
    author_part = author_part.strip()
    names: list[str] = []
    if ";" in author_part:
        for chunk in author_part.split(";"):
            chunk = chunk.strip()
            if not chunk:
                continue
            chunk = chunk.rstrip(".")
            if "," in chunk:  # "Weiss, Michael J."
                names.append(chunk.split(",")[0])
            else:  # "Douglas D. Ready"
                names.append(chunk.split()[-1])
    else:  # APA: "Kopko, E. M., & Daniels Sarica, H."
        names = re.findall(r"([A-Z][A-Za-z'’\-]+(?:\s+[A-Z][A-Za-z'’\-]+)*),\s*(?:[A-Z]\.\s*)+",
                           author_part)
        if not names and author_part:  # organisation as author, e.g. "UCLA Center X"
            names = [author_part]
    out = []
    for n in names:
        n = re.sub(r"[^A-Za-z'’\- ]", "", n).strip()
        if n and n.lower() not in ("et al", "and"):
            out.append(n)
    return out


def _citation_title(citation: str) -> str:
    """Title portion of a citation string: text after '(year).' up to the next sentence end."""
    m = re.search(r"\((?:[^)]*\d{4}[^)]*|n\.?d\.?|in press)\)\.?\s*(.+)", citation, re.IGNORECASE)
    rest = m.group(1) if m else citation
    return re.split(r"(?<=[a-z0-9?\)])\.\s+(?=[A-Z])", rest, maxsplit=1)[0].strip()


def parse_study_page(html: str, url: str, tier: str) -> WWCStudy:
    soup = BeautifulSoup(html, "lxml")
    wwc_id = (_STUDY_HREF.search(url) or re.search(r"(\d+)", url)).group(1)
    study = WWCStudy(wwc_id=wwc_id, url=url, tier=tier)

    title = soup.select_one("span#title")
    study.title = htmllib.unescape(title.get_text(" ", strip=True)) if title else ""
    citation = soup.select_one("span#citation")
    study.citation = citation.get_text(" ", strip=True) if citation else ""

    m = re.match(r"(.*?)\s*\(([^)]*)\)", study.citation)
    if m:
        study.author_surnames = _surnames(m.group(1))
        year = re.search(r"\d{4}", m.group(2))
        study.year = year.group(0) if year else None

    parts = soup.select_one(".study-parts")
    eric_ids: list[str] = []
    retrieved: list[str] = []
    if parts:
        for a in parts.find_all("a", href=True):
            href = urljoin(url, a["href"])
            ids = ERIC_ID_RE.findall(href)
            if "eric.ed.gov" in href and ids:
                eric_ids.extend(ids)
            elif href.startswith("http"):
                retrieved.append(href)
    study.eric_ids = list(dict.fromkeys(eric_ids))
    study.retrieved_from = list(dict.fromkeys(retrieved))

    parts_text = parts.get_text(" ", strip=True) if parts else study.citation
    study.dois = find_dois(parts_text)
    for link in study.retrieved_from:
        for doi in find_dois(link):
            if doi not in study.dois:
                study.dois.append(doi)

    addl = soup.select_one("#additional-sources")
    if addl:
        study.additional_sources = [
            li.get_text(" ", strip=True) for li in addl.select("li") if li.get_text(strip=True)
        ]

    rating_label = soup.find(string=re.compile(r"^\s*Rating:\s*$"))
    if rating_label and rating_label.parent and rating_label.parent.parent:
        txt = rating_label.parent.parent.get_text(" ", strip=True)
        study.rating = re.sub(r"^Rating:\s*", "", txt)[:300]
    return study


def additional_source_titles(study: WWCStudy) -> list[str]:
    titles = (re.sub(r"[\s.]+$", "", _citation_title(c)) for c in study.additional_sources)
    return [t for t in titles if len(t) > 15]


def fetch_study(fetcher: Fetcher, url: str, tier: str) -> tuple[WWCStudy, bytes]:
    res = fetcher.get(url)
    if not res.ok:
        raise RuntimeError(f"study page {url} failed: {res.status} {res.error or ''}")
    return parse_study_page(res.text, url, tier), res.content
