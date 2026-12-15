"""Deterministic resolution of a WWC study page to its full-text document.

Candidate sources are explored in priority order and every download is validated:

1. ERIC full text for ERIC IDs linked on the WWC page ("Retrieved from: eric.ed.gov/?id=...")
2. Other "Retrieved from" links on the WWC page
3. DOIs (from the citation text or the ERIC record): OpenAlex open-access copies, then the
   DOI landing page itself (PDF links / citation_pdf_url / full-text HTML)
4. Title searches in ERIC and OpenAlex
5. Additional-source manuscripts of the same study (accepted only as "alternate")

HTML pages are followed one level deep through links that look like manuscript links.
"""

from __future__ import annotations

import heapq
import itertools
import re
from dataclasses import dataclass, field
from typing import Callable, Optional
from urllib.parse import urlparse

from .http import Fetcher, FetchResult
from .sources import (
    eric_lookup,
    eric_search_title,
    extract_document_links,
    openalex_by_doi,
    openalex_search_title,
)
from .textutil import clean_doi, title_similarity
from .validate import Validation, validate_document
from .wwc import WWCStudy, additional_source_titles

MAX_FETCHES_PER_STUDY = 15
MAX_LINK_DEPTH = 1
ERIC_FULLTEXT_RE = re.compile(r"files\.eric\.ed\.gov/fulltext/(E[DJ]\d+)\.pdf", re.IGNORECASE)
# Pages that are never the study itself (WWC's own documents, ED guidance, ...)
_NEVER_THE_STUDY = re.compile(
    r"ies\.ed\.gov/ncee/wwc|www2?\.ed\.gov/policy|govinfo\.gov|sreereg\.icpsr\.umich\.edu",
    re.IGNORECASE,
)


@dataclass(order=True)
class Candidate:
    priority: float
    seq: int
    url: str = field(compare=False)
    via: str = field(compare=False)
    depth: int = field(compare=False, default=0)


@dataclass
class Attempt:
    url: str
    via: str
    outcome: str  # pdf/html/blocked/error/http_XXX/skipped
    verdict: Optional[str] = None
    detail: str = ""

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class Accepted:
    url: str
    final_url: str
    kind: str  # pdf | html
    content: bytes
    validation: Validation
    via: str

    @property
    def eric_id(self) -> Optional[str]:
        m = ERIC_FULLTEXT_RE.search(self.final_url) or ERIC_FULLTEXT_RE.search(self.url)
        return m.group(1).upper() if m else None


@dataclass
class Resolution:
    primary: Optional[Accepted] = None
    alternate: Optional[Accepted] = None
    attempts: list[Attempt] = field(default_factory=list)

    @property
    def blocked_urls(self) -> list[str]:
        return [a.url for a in self.attempts if a.outcome == "blocked"]


def _url_key(url: str) -> str:
    p = urlparse(url)
    return f"{p.netloc.lower()}{p.path.rstrip('/')}?{p.query}"


class Resolver:
    def __init__(self, fetcher: Fetcher, use_llm: bool = False,
                 max_fetches: int = MAX_FETCHES_PER_STUDY,
                 log: Callable[[str], None] = lambda _m: None):
        self.fetcher = fetcher
        self.use_llm = use_llm
        self.max_fetches = max_fetches
        self.log = log

    # -- public ------------------------------------------------------------
    def resolve(self, study: WWCStudy) -> Resolution:
        res = Resolution()
        self._seen: set[str] = set()
        self._queue: list[Candidate] = []
        self._seq = itertools.count()
        self._fetches = 0

        for seed in (self._seed_direct, self._seed_title_search):
            seed(study)
            self._drain(study, res)
            if res.primary or self._fetches >= self.max_fetches:
                return res
        if res.alternate is None:  # one alternate version is enough for the review queue
            self._seed_alternates(study)
            self._drain(study, res, stop_on_alternate=True)
        return res

    def check_url(self, study: WWCStudy, url: str
                  ) -> tuple[FetchResult, Optional[Validation]]:
        """Fetch one URL and validate it (used by the agent tools)."""
        result = self.fetcher.get(url)
        kind = result.kind()
        if kind not in ("pdf", "html"):
            return result, None
        return result, validate_document(study, result.content, kind, result.final_url,
                                         use_llm=self.use_llm)

    # -- seeding -----------------------------------------------------------
    def _push(self, url: Optional[str], via: str, priority: float, depth: int = 0) -> None:
        if not url or not url.startswith("http"):
            return
        key = _url_key(url)
        if key in self._seen:
            return
        self._seen.add(key)
        heapq.heappush(self._queue, Candidate(priority, next(self._seq), url, via, depth))

    def _seed_doi(self, doi: str, via: str) -> None:
        for loc in openalex_by_doi(self.fetcher, doi):
            self._push(loc.pdf_url, f"OpenAlex OA copy of {doi} ({loc.version})", 30)
            if loc.landing_page_url and doi.lower() not in loc.landing_page_url.lower():
                self._push(loc.landing_page_url, f"OpenAlex OA landing page for {doi}", 38)
        self._push(f"https://doi.org/{doi}", via, 35)

    def _seed_direct(self, study: WWCStudy) -> None:
        dois = list(study.dois)
        for rec in eric_lookup(self.fetcher, study.eric_ids):
            if rec.fulltext_url:
                self._push(rec.fulltext_url, f"ERIC full text for {rec.id}", 10)
            if rec.publisher_url and "doi.org" in rec.publisher_url:
                doi = clean_doi(rec.publisher_url)
                if doi.lower() not in (d.lower() for d in dois):
                    dois.append(doi)
            elif rec.publisher_url:
                self._push(rec.publisher_url, f"ERIC publisher link for {rec.id}", 25)
        for url in study.retrieved_from:
            self._push(url, "WWC 'Retrieved from' link", 20)
        for doi in dois:
            self._seed_doi(doi, f"DOI {doi}")

    def _seed_title_search(self, study: WWCStudy) -> None:
        if not study.title:
            return
        for rec in eric_search_title(self.fetcher, study.title):
            if title_similarity(study.title, rec.title) >= 0.8:
                if rec.fulltext_url:
                    self._push(rec.fulltext_url, f"ERIC title match {rec.id}", 50)
                elif rec.publisher_url and "doi.org" in rec.publisher_url:
                    self._seed_doi(clean_doi(rec.publisher_url),
                                   f"DOI via ERIC title match {rec.id}")
        for loc in openalex_search_title(self.fetcher, study.title):
            self._push(loc.pdf_url, "OpenAlex title match (OA pdf)", 55)
            if loc.landing_page_url:
                self._push(loc.landing_page_url, "OpenAlex title match (OA landing page)", 60)

    def _seed_alternates(self, study: WWCStudy) -> None:
        for title in additional_source_titles(study):
            for rec in eric_search_title(self.fetcher, title, rows=3):
                if rec.fulltext_url and title_similarity(title, rec.title) >= 0.8:
                    self._push(rec.fulltext_url,
                               f"ERIC full text of additional source {rec.id}", 80)

    # -- exploring ---------------------------------------------------------
    def _drain(self, study: WWCStudy, res: Resolution, stop_on_alternate: bool = False) -> None:
        while self._queue and not res.primary and self._fetches < self.max_fetches:
            if stop_on_alternate and res.alternate:
                break
            cand = heapq.heappop(self._queue)
            if _NEVER_THE_STUDY.search(cand.url):
                res.attempts.append(Attempt(cand.url, cand.via, "skipped",
                                            detail="WWC/ED/registry page, never the study"))
                continue
            self._fetches += 1
            result = self.fetcher.get(cand.url)
            kind = result.kind()
            attempt = Attempt(cand.url, cand.via, kind)
            res.attempts.append(attempt)
            if kind == "blocked":
                attempt.detail = f"HTTP {result.status}: site refuses automated access"
                self.log(f"    blocked: {cand.url}")
                continue
            if kind not in ("pdf", "html"):
                attempt.detail = result.error or f"HTTP {result.status} {result.content_type}"
                continue
            if result.final_url != cand.url:
                attempt.detail = f"-> {result.final_url} "
                self._seen.add(_url_key(result.final_url))

            if kind == "html" and cand.depth < MAX_LINK_DEPTH:
                for link in extract_document_links(result.text, result.final_url):
                    self._push(link.url, f"link '{link.label}' on {cand.url}",
                               cand.priority + 1 - link.score / 100, cand.depth + 1)

            v = validate_document(study, result.content, kind, result.final_url,
                                  use_llm=self.use_llm)
            attempt.verdict = v.verdict
            attempt.detail += v.brief()
            self.log(f"    {kind} {v.verdict}: {result.final_url}")
            accepted = Accepted(cand.url, result.final_url, kind, result.content, v, cand.via)
            if v.verdict == "primary":
                res.primary = accepted
            elif v.verdict == "alternate" and res.alternate is None:
                res.alternate = accepted
