"""Decide whether a downloaded document is the research study a WWC page reviewed.

Two layers:
1. Heuristics (always): the WWC title/authors appear on the first pages, the text has
   the structure of an empirical study (methods + results), and it is not a WWC
   protocol/handbook, a study pre-registration, or a short abstract/landing page.
2. LLM confirmation (optional, ``use_llm=True``): Claude reads excerpts and classifies
   the document kind and whether it is the same manuscript WWC reviewed.

Verdicts:
* ``primary``   — the manuscript WWC cites as the primary citation
* ``alternate`` — a different manuscript about the same study (an "Additional Source")
* ``reject``    — anything else
"""

from __future__ import annotations

import io
import json
import os
import re
from dataclasses import asdict, dataclass, field
from typing import Optional

from .sources import html_main_text
from .textutil import head_windows, normalize, title_in_windows, token_coverage
from .wwc import WWCStudy, additional_source_titles

MAX_PDF_PAGES = 40

_METHOD = [r"\bmethods?\b|\bmethodology\b", r"\bparticipants?\b", r"\bsample\b",
           r"\brandom(ly|i[sz]ed|i[sz]ation)\b", r"\b(treatment|intervention) (group|condition)",
           r"\b(control|comparison) (group|condition)", r"\bquasi[- ]?experiment",
           r"\bregression\b|\bhierarchical linear\b|\bmultilevel\b"]
_RESULTS = [r"\bresults\b", r"\bfindings\b", r"\beffect sizes?\b",
            r"\bstandard (deviation|error)s?\b", r"\bp\s*[<=>]\s*0?\.\d",
            r"\bstatistically significant", r"\bcoefficients?\b", r"\bimpacts? (estimate|on)\b",
            r"\btable \d"]
_STRUCTURE = [r"\babstract\b", r"\breferences\b|\bbibliography\b|\bworks cited\b",
              r"\bdiscussion\b", r"\bconclusions?\b", r"\bintroduction\b"]
_NEGATIVE = [
    (r"review protocol", "WWC review protocol"),
    (r"procedures (and|&) standards handbook|standards handbook", "WWC standards handbook"),
    (r"non-regulatory guidance", "ESSA non-regulatory guidance"),
    (r"registry of efficacy and effectiveness studies|study registration|pre-analysis plan",
     "study pre-registration / analysis plan"),
    (r"what works clearinghouse.{0,200}(intervention report|practice guide|study review guide)",
     "WWC product, not the study"),
    (r"(intervention report|practice guide|study review guide).{0,200}what works clearinghouse",
     "WWC product, not the study"),
]


@dataclass
class DocText:
    kind: str  # "pdf" | "html"
    n_pages: Optional[int]
    head: str  # raw text of the first pages
    body: str  # raw text (first MAX_PDF_PAGES pages for PDFs)
    page_title: str = ""


@dataclass
class Validation:
    verdict: str
    reasons: list[str] = field(default_factory=list)
    title_score: float = 0.0
    author_score: float = 0.0
    alt_title_score: float = 0.0
    method_signals: int = 0
    result_signals: int = 0
    n_pages: Optional[int] = None
    n_chars: int = 0
    llm: Optional[dict] = None
    fallback_verdict: str = "reject"  # what "uncertain" becomes without an LLM check

    def to_dict(self) -> dict:
        return asdict(self)

    def brief(self) -> str:
        return (f"{self.verdict} (title={self.title_score:.2f}, authors={self.author_score:.2f}, "
                f"alt_title={self.alt_title_score:.2f}, method={self.method_signals}, "
                f"results={self.result_signals}, chars={self.n_chars}, pages={self.n_pages}); "
                + "; ".join(self.reasons))


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------

def extract_text(content: bytes, kind: str) -> DocText:
    if kind == "pdf":
        import pdfplumber

        pages: list[str] = []
        with pdfplumber.open(io.BytesIO(content)) as pdf:
            n_pages = len(pdf.pages)
            for page in pdf.pages[:MAX_PDF_PAGES]:
                try:
                    pages.append(page.extract_text() or "")
                except Exception:  # malformed page; keep going
                    pages.append("")
        return DocText("pdf", n_pages, "\n".join(pages[:3]), "\n".join(pages))
    title, text = html_main_text(content.decode("utf-8", errors="replace"))
    return DocText("html", None, text[:15000], text, page_title=title)


# ---------------------------------------------------------------------------
# Heuristics
# ---------------------------------------------------------------------------

def _count(patterns: list[str], text: str) -> int:
    return sum(1 for p in patterns if re.search(p, text))


def heuristic_check(study: WWCStudy, doc: DocText) -> Validation:
    head_norm = normalize(doc.page_title + " " + doc.head[:15000])
    windows = head_windows(doc.head[:15000], doc.page_title)
    body_lower = doc.body.lower()
    v = Validation(verdict="reject", n_pages=doc.n_pages, n_chars=len(doc.body))
    v.title_score = title_in_windows(study.title, windows)
    if study.author_surnames:
        v.author_score = token_coverage(" ".join(study.author_surnames), head_norm)
    v.alt_title_score = max((title_in_windows(t, windows) for t in additional_source_titles(study)
                             if t.lower() != study.title.lower()), default=0.0)
    v.method_signals = _count(_METHOD, body_lower)
    v.result_signals = _count(_RESULTS, body_lower)
    structure = _count(_STRUCTURE, body_lower)

    negatives = [label for pat, label in _NEGATIVE if re.search(pat, doc.head[:6000].lower())]
    if negatives:
        v.reasons.append("looks like: " + ", ".join(sorted(set(negatives))))
        return v
    if doc.kind == "pdf" and (doc.n_pages or 0) < 4:
        v.reasons.append(f"only {doc.n_pages} page(s): abstract, flyer or summary?")
        return v
    if len(doc.body) < 12000:
        v.reasons.append("too little text for a full study (abstract or landing page?)")
        return v
    if v.method_signals < 2 or v.result_signals < 2 or structure < 2:
        v.reasons.append("does not read like an empirical study with methods and results")
        return v

    if v.title_score >= 0.8 or (v.title_score >= 0.65 and v.author_score >= 0.5):
        v.verdict = "primary"
        v.reasons.append("WWC title found on opening pages")
        years = set(re.findall(r"\b(?:19|20)\d{2}\b", doc.page_title + doc.head[:10000]))
        if study.year and years and study.year not in years:
            # Same title, different year: often a working paper vs. the journal version
            v.verdict, v.fallback_verdict = "uncertain", "alternate"
            v.reasons.append(f"citation year {study.year} not on opening pages "
                             f"(found {', '.join(sorted(years)[-4:])}): another version?")
    elif v.alt_title_score >= 0.85:
        v.verdict = "alternate"
        v.reasons.append("matches an Additional Source listed by WWC, not the primary citation")
    elif v.title_score >= 0.45 or v.author_score >= 0.5:
        v.verdict = "uncertain"
        v.reasons.append("partial title/author match")
    else:
        v.reasons.append("WWC title not found on opening pages")
    return v


# ---------------------------------------------------------------------------
# LLM confirmation
# ---------------------------------------------------------------------------

LLM_MODEL = os.environ.get("ESSA_SCRAPER_MODEL", "claude-opus-5-5")
FALLBACK_BETA = "server-side-fallback-2026-07-01"

_LLM_SYSTEM = """You check documents downloaded by a research-data scraper.

The scraper is collecting the full text of education research studies that the What Works \
Clearinghouse (WWC) reviewed. For each document you get the WWC metadata for the target study \
and excerpts from the downloaded document (its opening pages and a later section).

Decide:
1. document_kind — what the document is:
   - "full_study": the full text of an empirical research report or article (methods, results)
   - "abstract_or_landing_page": an abstract, catalogue record, publisher landing page or summary
   - "preregistration_or_protocol": a study registration, pre-analysis plan or study protocol
   - "wwc_or_guidance_document": a WWC protocol, handbook, intervention report, practice guide, \
or government guidance
   - "other": anything else
2. match — how it relates to the target study:
   - "same_manuscript": the manuscript in the WWC citation (same title and authors; a \
preprint/accepted-manuscript copy of the same article counts)
   - "different_version_same_study": another manuscript on the same study, such as an earlier \
working paper, interim report, or one of the WWC "additional sources"
   - "different_study": unrelated or a different study
Base the answer only on the excerpts. Keep the reason to one or two sentences."""

_LLM_SCHEMA = {
    "type": "object",
    "properties": {
        "document_kind": {"type": "string", "enum": [
            "full_study", "abstract_or_landing_page", "preregistration_or_protocol",
            "wwc_or_guidance_document", "other"]},
        "match": {"type": "string", "enum": [
            "same_manuscript", "different_version_same_study", "different_study"]},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "reason": {"type": "string"},
    },
    "required": ["document_kind", "match", "confidence", "reason"],
    "additionalProperties": False,
}

_client = None


def _anthropic_client():
    global _client
    if _client is None:
        import anthropic

        _client = anthropic.Anthropic()
    return _client


def llm_available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def llm_check(study: WWCStudy, doc: DocText, source_url: str) -> dict:
    later = doc.body[len(doc.head):]
    mid = len(later) // 3
    excerpt = (
        f"Source URL: {source_url}\nDocument type: {doc.kind}"
        f"{f', {doc.n_pages} pages' if doc.n_pages else ''}, {len(doc.body)} characters extracted\n"
        f"{f'HTML page title: {doc.page_title}' if doc.page_title else ''}\n\n"
        f"=== Opening text ===\n{doc.head[:9000]}\n\n"
        f"=== Later excerpt ===\n{later[mid:mid + 4000]}"
    )
    client = _anthropic_client()
    response = client.beta.messages.create(
        model=LLM_MODEL,
        max_tokens=2048,
        system=_LLM_SYSTEM,
        messages=[{"role": "user", "content": (
            f"<target_study>\n{study.summary()}\n</target_study>\n\n"
            f"<downloaded_document>\n{excerpt}\n</downloaded_document>")}],
        output_config={"effort": "low",
                       "format": {"type": "json_schema", "schema": _LLM_SCHEMA}},
        betas=[FALLBACK_BETA],
        extra_body={"fallbacks": "default"},
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("LLM check declined (refusal)")
    text = next(b.text for b in response.content if b.type == "text")
    return json.loads(text)


def validate_document(study: WWCStudy, content: bytes, kind: str, source_url: str,
                      use_llm: bool = False) -> Validation:
    try:
        doc = extract_text(content, kind)
    except Exception as exc:
        return Validation(verdict="reject", reasons=[f"could not read document: {exc}"])
    v = heuristic_check(study, doc)
    if not use_llm or v.verdict == "reject":
        if v.verdict == "uncertain":
            v.verdict = v.fallback_verdict
            v.reasons.append(f"no LLM confirmation available -> {v.verdict}")
        return v
    try:
        result = llm_check(study, doc, source_url)
    except Exception as exc:
        v.reasons.append(f"LLM check failed ({type(exc).__name__}: {exc}); kept heuristic verdict")
        if v.verdict == "uncertain":
            v.verdict = v.fallback_verdict
        return v
    v.llm = result
    if result["document_kind"] != "full_study":
        v.verdict = "reject"
    elif result["match"] == "same_manuscript":
        v.verdict = "primary"
    elif result["match"] == "different_version_same_study":
        v.verdict = "alternate"
    else:
        v.verdict = "reject"
    v.reasons.append(f"LLM: {result['document_kind']}/{result['match']} "
                     f"({result['confidence']}): {result['reason']}")
    return v
