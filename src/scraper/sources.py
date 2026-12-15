"""Lookups against open scholarly sources and generic landing-page link discovery.

* ERIC (api.ies.ed.gov/eric) — many WWC-reviewed studies are ERIC records with
  ERIC-hosted full text at files.eric.ed.gov/fulltext/<ID>.pdf.
* OpenAlex (api.openalex.org) — DOI/title lookup of open-access copies.
* Landing pages — scholarly pages expose ``citation_pdf_url`` meta tags and
  "PDF"/"Download" links that point at the actual manuscript.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup

from .http import Fetcher
from .textutil import normalize, title_similarity

ERIC_API = "https://api.ies.ed.gov/eric/"
ERIC_FULLTEXT = "https://files.eric.ed.gov/fulltext/{id}.pdf"
OPENALEX_API = "https://api.openalex.org"


@dataclass
class EricRecord:
    id: str
    title: str
    year: Optional[int]
    has_fulltext: bool
    publisher_url: Optional[str]  # usually a DOI link for journal articles

    @property
    def fulltext_url(self) -> Optional[str]:
        return ERIC_FULLTEXT.format(id=self.id) if self.has_fulltext else None


def eric_query(fetcher: Fetcher, search: str, rows: int = 10) -> list[EricRecord]:
    data = fetcher.get_json(ERIC_API, params={
        "search": search,
        "format": "json",
        "rows": rows,
        "fields": "id,title,publicationdateyear,e_fulltextauth,url",
    })
    docs = (data or {}).get("response", {}).get("docs", [])
    return [
        EricRecord(
            id=d["id"],
            title=d.get("title", ""),
            year=d.get("publicationdateyear"),
            has_fulltext=bool(d.get("e_fulltextauth")),
            publisher_url=d.get("url"),
        )
        for d in docs
    ]


def eric_lookup(fetcher: Fetcher, eric_ids: list[str]) -> list[EricRecord]:
    if not eric_ids:
        return []
    return eric_query(fetcher, " OR ".join(f"id:{i}" for i in eric_ids), rows=len(eric_ids))


def eric_search_title(fetcher: Fetcher, title: str, rows: int = 8) -> list[EricRecord]:
    words = normalize(title).split()[:16]
    if not words:
        return []
    records = eric_query(fetcher, f'title:"{" ".join(words)}"', rows=rows)
    if not records:  # phrase too strict (e.g. punctuation differences) -> AND of words
        records = eric_query(fetcher, "title:(" + " AND ".join(words[:10]) + ")", rows=rows)
    return records


@dataclass
class OALocation:
    title: str
    doi: Optional[str]
    pdf_url: Optional[str]
    landing_page_url: Optional[str]
    version: Optional[str]


def _openalex_params(extra: dict) -> dict:
    params = dict(extra)
    mailto = os.environ.get("OPENALEX_MAILTO")  # optional "polite pool" contact
    if mailto:
        params["mailto"] = mailto
    return params


def _oa_locations(work: dict) -> list[OALocation]:
    title = work.get("title") or ""
    doi = (work.get("doi") or "").replace("https://doi.org/", "") or None
    locs = []
    for loc in work.get("locations") or []:
        if not loc.get("is_oa"):
            continue
        locs.append(OALocation(title, doi, loc.get("pdf_url"), loc.get("landing_page_url"),
                               loc.get("version")))
    return locs


def openalex_by_doi(fetcher: Fetcher, doi: str) -> list[OALocation]:
    work = fetcher.get_json(f"{OPENALEX_API}/works/https://doi.org/{doi}",
                            params=_openalex_params({"select": "title,doi,locations"}))
    return _oa_locations(work) if work else []


def openalex_search_title(fetcher: Fetcher, title: str, min_similarity: float = 0.8
                          ) -> list[OALocation]:
    data = fetcher.get_json(f"{OPENALEX_API}/works", params=_openalex_params({
        "search": title[:300], "per-page": 5, "select": "title,doi,locations",
    }))
    out: list[OALocation] = []
    for work in (data or {}).get("results", []):
        if title_similarity(title, work.get("title") or "") >= min_similarity:
            out.extend(_oa_locations(work))
    return out


# ---------------------------------------------------------------------------
# Generic HTML handling
# ---------------------------------------------------------------------------

_DOC_LINK_TEXT = re.compile(
    r"\b(pdf|full[\s-]?text|download|read (the )?(full )?(report|paper|study|article)|"
    r"view (the )?(full )?(report|paper|pdf)|final report|working paper)\b",
    re.IGNORECASE,
)
_SKIP_HREF = re.compile(r"^(mailto:|javascript:|tel:|#)", re.IGNORECASE)
_SKIP_HOST = re.compile(r"(facebook|twitter|x\.com|linkedin|youtube|instagram|google\.com|"
                        r"addtoany|sharethis|orcid\.org)", re.IGNORECASE)


@dataclass
class DocLink:
    url: str
    label: str
    score: int


def extract_document_links(html: str, base_url: str, limit: int = 8) -> list[DocLink]:
    """Links on a landing page that likely point to the manuscript itself."""
    soup = BeautifulSoup(html, "lxml")
    found: dict[str, DocLink] = {}

    def add(url: str, label: str, score: int) -> None:
        url = urljoin(base_url, url.strip())
        if not url.startswith("http") or _SKIP_HOST.search(urlparse(url).netloc):
            return
        if url not in found or found[url].score < score:
            found[url] = DocLink(url, label[:120], score)

    for meta in soup.find_all("meta", attrs={"name": True, "content": True}):
        name = meta["name"].lower()
        if name == "citation_pdf_url":
            add(meta["content"], "citation_pdf_url meta tag", 100)
        elif name in ("citation_fulltext_html_url", "eprints.document_url"):
            add(meta["content"], f"{name} meta tag", 70)
    for link in soup.find_all("link", attrs={"type": "application/pdf", "href": True}):
        add(link["href"], "link rel=alternate (pdf)", 90)

    for a in soup.find_all("a", href=True):
        href = a["href"]
        if _SKIP_HREF.match(href):
            continue
        label = a.get_text(" ", strip=True) or a.get("title", "") or a.get("aria-label", "")
        path = urlparse(urljoin(base_url, href)).path.lower()
        score = 0
        if path.endswith(".pdf"):
            score += 50
        elif "/pdf" in path or "download" in path or "fulltext" in path:
            score += 25
        if _DOC_LINK_TEXT.search(label):
            score += 30
        if score:
            add(href, label, score)

    return sorted(found.values(), key=lambda d: -d.score)[:limit]


def html_main_text(html: str) -> tuple[str, str]:
    """(page title, main readable text) of an HTML page, without nav/boilerplate."""
    soup = BeautifulSoup(html, "lxml")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    for tag in soup(["script", "style", "noscript", "nav", "header", "footer", "aside",
                     "form", "button", "svg"]):
        tag.decompose()
    candidates = soup.find_all(["article", "main"]) or []
    candidates += soup.find_all(attrs={"class": re.compile(r"(article|fulltext|full-text|"
                                                            r"content-body|hlFld-Fulltext)", re.I)})
    best = max(candidates, key=lambda t: len(t.get_text(" ", strip=True)), default=None)
    if best is not None and len(best.get_text(strip=True)) > 3000:
        root = best
    else:
        root = soup.body or soup
    text = root.get_text("\n", strip=True)
    return title, re.sub(r"\n{3,}", "\n\n", text)
