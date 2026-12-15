"""Small text helpers shared by the scraper modules."""

from __future__ import annotations

import html
import re
import unicodedata

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "into", "is",
    "it", "of", "on", "or", "the", "to", "with", "its", "their", "than", "that", "this",
    "via", "vs", "versus", "how", "what", "when", "who", "why", "does", "do", "can",
}

DOI_RE = re.compile(r"\b10\.\d{4,9}/[^\s\"<>]+", re.IGNORECASE)
ERIC_ID_RE = re.compile(r"\b(E[DJ]\d{5,7})\b")


def normalize(text: str) -> str:
    """Lowercase, strip accents/punctuation, collapse whitespace."""
    text = html.unescape(html.unescape(text))  # WWC titles can be double-escaped (&amp;apos;)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower().replace("’", "'")
    # join words hyphenated across PDF line breaks ("random-\nized")
    text = re.sub(r"-\s*\n\s*", "", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def significant_tokens(text: str) -> list[str]:
    """Content words of a title; numbers are always kept ("Year 10 and 11" != "Year 4")."""
    return [t for t in normalize(text).split()
            if t.isdigit() or (len(t) >= 3 and t not in _STOPWORDS)]


def token_coverage(needle: str, haystack_normalized: str) -> float:
    """Fraction of significant tokens of `needle` present in the (normalized) haystack."""
    tokens = significant_tokens(needle)
    if not tokens:
        return 0.0
    hay = set(haystack_normalized.split())
    return sum(1 for t in tokens if t in hay) / len(tokens)


def title_similarity(target: str, other: str) -> float:
    """How well `other` (e.g. a search-result title) matches `target` (0..1).

    Mostly recall of the target's words, so series suffixes on `other`
    ("... A CAPR Working Paper") don't hurt; every number in the target must appear.
    """
    ta, tb = set(significant_tokens(target)), set(significant_tokens(other))
    if not ta or not tb or {t for t in ta if t.isdigit()} - tb:
        return 0.0
    common = len(ta & tb)
    recall, precision = common / len(ta), common / len(tb)
    return recall if precision >= 0.6 else recall * precision / 0.6


def clean_doi(raw: str) -> str:
    doi = raw.strip().rstrip(".,;)]")
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", doi, flags=re.IGNORECASE)


def find_dois(text: str) -> list[str]:
    seen: list[str] = []
    for m in DOI_RE.finditer(text):
        doi = clean_doi(m.group(0))
        if doi.lower() not in (d.lower() for d in seen):
            seen.append(doi)
    return seen


def head_windows(head: str, page_title: str = "", max_lines: int = 250, span: int = 6
                 ) -> list[set[str]]:
    """Token sets of every run of 1..`span` consecutive non-empty lines in `head`.

    Titles sit on a few adjacent lines, so matching against windows (rather than the
    whole first pages) stops a different paper that merely mentions the same words
    from matching.
    """
    lines = [ln for ln in head.splitlines() if ln.strip()][:max_lines]
    windows = [set(normalize(page_title).split())] if page_title else []
    for i in range(len(lines)):
        for k in range(1, span + 1):
            if i + k <= len(lines):
                windows.append(set(normalize("\n".join(lines[i:i + k])).split()))
    return windows


def title_in_windows(title: str, windows: list[set[str]]) -> float:
    """Best fraction of the title's words found together in one window (0..1)."""
    if not title:
        return 0.0
    variants = {title}
    # WWC titles sometimes carry a series suffix ("... Trial. EdWorkingPaper No. 24-942");
    # split only at a real sentence end (not "U.S."), and only keep a substantial prefix.
    main = re.split(r"(?<=[a-z0-9)]{2})\.\s+(?=[A-Z])", title, maxsplit=1)[0]
    if main != title and len(significant_tokens(main)) >= 4:
        variants.add(main)
    best = 0.0
    for variant in variants:
        tokens = significant_tokens(variant)
        if not tokens:
            continue
        numbers = [t for t in tokens if t.isdigit()]
        for w in windows:
            if numbers and not all(n in w for n in numbers):
                continue
            best = max(best, sum(1 for t in tokens if t in w) / len(tokens))
    return best
