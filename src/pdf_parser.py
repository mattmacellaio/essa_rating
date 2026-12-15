"""PDF parsing and semantic chunking — Step 2.3 (parsing half).

Uses pdfplumber for text extraction and splits by section heading into
semantic chunks. Falls back to page-level chunks when no headings are found.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pdfplumber

# ---------------------------------------------------------------------------
# Section heading detection
# ---------------------------------------------------------------------------

# Common section headings in research reports, ordered by typical appearance.
SECTION_PATTERNS: list[re.Pattern] = [
    re.compile(r"^\s*(abstract)\s*$", re.IGNORECASE),
    re.compile(r"^\s*(introduction|background)\s*$", re.IGNORECASE),
    re.compile(r"^\s*(methods?|methodology|study design|research design)\s*$", re.IGNORECASE),
    re.compile(r"^\s*(results?|findings?)\s*$", re.IGNORECASE),
    re.compile(r"^\s*(discussion)\s*$", re.IGNORECASE),
    re.compile(r"^\s*(conclusion[s]?|summary)\s*$", re.IGNORECASE),
    re.compile(r"^\s*(references?|bibliography)\s*$", re.IGNORECASE),
    re.compile(r"^\s*(appendix|appendices)\s*$", re.IGNORECASE),
]

# Heuristic: a heading line is short, has no trailing punctuation, and is not
# a continuation of a sentence.
_MAX_HEADING_LEN = 80
_NOT_HEADING = re.compile(r"[.,:;!?]$")


def _looks_like_heading(line: str) -> Optional[str]:
    """Return the canonical section name if the line looks like a heading, else None."""
    stripped = line.strip()
    if not stripped or len(stripped) > _MAX_HEADING_LEN:
        return None
    if _NOT_HEADING.search(stripped):
        return None
    for pat in SECTION_PATTERNS:
        m = pat.match(stripped)
        if m:
            return m.group(1).lower()
    return None


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class TextChunk:
    section: str          # e.g. "abstract", "methods", "results", "page_3"
    text: str
    page_range: tuple[int, int]   # (first_page, last_page), 1-indexed


@dataclass
class ParsedStudy:
    study_id: str
    pdf_path: str
    full_text: str
    chunks: list[TextChunk] = field(default_factory=list)
    is_empty: bool = False
    parse_error: Optional[str] = None


# ---------------------------------------------------------------------------
# Core parsing
# ---------------------------------------------------------------------------

_MIN_TEXT_LENGTH = 100  # fewer chars → flag as near-empty


def parse_pdf(pdf_path: Path, study_id: str) -> ParsedStudy:
    """Extract text from a PDF and return a ParsedStudy with semantic chunks."""
    try:
        pages_text: list[tuple[int, str]] = []  # (page_number, text)
        with pdfplumber.open(str(pdf_path)) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""
                pages_text.append((i, text))
    except Exception as exc:
        return ParsedStudy(
            study_id=study_id,
            pdf_path=str(pdf_path),
            full_text="",
            is_empty=True,
            parse_error=str(exc),
        )

    full_text = "\n".join(t for _, t in pages_text)
    if len(full_text.strip()) < _MIN_TEXT_LENGTH:
        return ParsedStudy(
            study_id=study_id,
            pdf_path=str(pdf_path),
            full_text=full_text,
            is_empty=True,
            parse_error="Near-empty extraction — may require manual review or OCR",
        )

    chunks = _semantic_chunks(pages_text)
    return ParsedStudy(
        study_id=study_id,
        pdf_path=str(pdf_path),
        full_text=full_text,
        chunks=chunks,
    )


_HTML_PSEUDO_PAGE_CHARS = 3500  # roughly one PDF page of text


def parse_html(html_path: Path, study_id: str) -> ParsedStudy:
    """Parse a full-text HTML study (saved by the scraper) like a PDF.

    The readable article text is split into pseudo-pages so chunking and page ranges
    work the same way as for PDFs.
    """
    from .scraper.sources import html_main_text

    try:
        _title, text = html_main_text(html_path.read_text(errors="replace"))
    except Exception as exc:
        return ParsedStudy(study_id=study_id, pdf_path=str(html_path), full_text="",
                           is_empty=True, parse_error=str(exc))
    if len(text.strip()) < _MIN_TEXT_LENGTH:
        return ParsedStudy(study_id=study_id, pdf_path=str(html_path), full_text=text,
                           is_empty=True, parse_error="Near-empty HTML extraction")

    pages_text: list[tuple[int, str]] = []
    current: list[str] = []
    size = 0
    for line in text.splitlines():
        current.append(line)
        size += len(line) + 1
        if size >= _HTML_PSEUDO_PAGE_CHARS:
            pages_text.append((len(pages_text) + 1, "\n".join(current)))
            current, size = [], 0
    if current:
        pages_text.append((len(pages_text) + 1, "\n".join(current)))
    return ParsedStudy(study_id=study_id, pdf_path=str(html_path), full_text=text,
                       chunks=_semantic_chunks(pages_text))


def parse_document(path: Path, study_id: str) -> ParsedStudy:
    """Parse a study document (.pdf or .html)."""
    if path.suffix.lower() in (".html", ".htm"):
        return parse_html(path, study_id)
    return parse_pdf(path, study_id)


def _semantic_chunks(pages_text: list[tuple[int, str]]) -> list[TextChunk]:
    """Split pages into semantic chunks by section heading."""
    # Build a flat list of (page_num, line)
    all_lines: list[tuple[int, str]] = []
    for page_num, text in pages_text:
        for line in text.splitlines():
            all_lines.append((page_num, line))

    # Detect heading positions
    sections: list[tuple[int, str, int]] = []  # (line_idx, section_name, page_num)
    for idx, (page_num, line) in enumerate(all_lines):
        heading = _looks_like_heading(line)
        if heading:
            sections.append((idx, heading, page_num))

    if not sections:
        return _page_level_chunks(pages_text)

    # Build chunks between consecutive headings
    chunks: list[TextChunk] = []
    for i, (start_idx, section_name, start_page) in enumerate(sections):
        end_idx = sections[i + 1][0] if i + 1 < len(sections) else len(all_lines)
        end_page = sections[i + 1][2] - 1 if i + 1 < len(sections) else pages_text[-1][0]

        lines = [line for _, line in all_lines[start_idx:end_idx]]
        text = "\n".join(lines).strip()
        if text:
            chunks.append(TextChunk(
                section=section_name,
                text=text,
                page_range=(start_page, end_page),
            ))

    # Capture any text before the first heading
    if sections and sections[0][0] > 0:
        preamble = [line for _, line in all_lines[: sections[0][0]]]
        preamble_text = "\n".join(preamble).strip()
        if preamble_text:
            chunks.insert(0, TextChunk(
                section="preamble",
                text=preamble_text,
                page_range=(pages_text[0][0], sections[0][2]),
            ))

    return chunks


def _page_level_chunks(pages_text: list[tuple[int, str]]) -> list[TextChunk]:
    """Fallback: one chunk per page."""
    return [
        TextChunk(
            section=f"page_{page_num}",
            text=text.strip(),
            page_range=(page_num, page_num),
        )
        for page_num, text in pages_text
        if text.strip()
    ]
