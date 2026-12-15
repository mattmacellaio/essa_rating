"""Per-outcome ESSA evidence tiers from a WWC study page, and study placement.

A WWC study page (e.g. https://ies.ed.gov/ncee/WWC/Study/89343) holds one or more
*reviews* of the study (e.g. a single-study review and a practice-guide review), each
in its own ``div.tab-pane.reviews`` pane picked by the ``#review_select`` dropdown.
Each review's Findings tab has one table per outcome domain; each row is one outcome
finding (measure x period x sample).

Where a row's ESSA tier comes from, in order:

1. ``findings_table``: the table has an "Evidence tier" column (Standards 4.x). The
   row's cell holds the tier icon (``div.essa-tX`` / ``tiers_tierX.png``) or text; an
   empty cell means the finding reaches no tier (stored as tier4).
2. ``domain``: no such column, and the caption carries a Standards 5.x domain rating,
   e.g. "Literacy Achievement outcomes—Tier 1 (strong evidence) found for the domain".
   "Uncertain effects" / "Negative effects" mean no tier (tier4). Every row in the
   domain takes the domain's tier.
3. ``review_details``: the study-level rating on the Review Details tab ("At least one
   finding shows moderate evidence ...").
4. ``search_tier``: the WWC search list the study was found in (``fallback_tier``).

Rows hidden behind "Show Supplemental Findings" (``tr.sub-samp``) are kept but marked
``is_supplemental``; ``to_dict`` drops them by default, and they never count for
placement or extraction.

Only one review is read. By default it is the governing review: the most recent
review with rated results (some reviews list no findings, e.g. "Additional source not
reviewed"); ``review=`` picks another by pane id or label.

Placement (``classify``): if every rated result of the governing review has the same
tier, the study goes to that tier's folder; otherwise to ``mixed``.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Iterable, Optional

from bs4 import BeautifulSoup, Tag

# Canonical tier keys used for directory names throughout the pipeline.
TIER_KEYS = ("tier1", "tier2", "tier3", "tier4")
NO_TIER = "tier4"
MIXED = "mixed"
GROUPS = (*TIER_KEYS, MIXED)

_TIER_WORDS = {
    "strong": "tier1",
    "moderate": "tier2",
    "promising": "tier3",
}
_TIER_NUM_RE = re.compile(r"(?<![a-z])tier[\s_\-]*([1-4])(?!\d)", re.IGNORECASE)
_BARE_NUM_RE = re.compile(r"^\s*([1-4])\s*$")
_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")

# "<domain> outcomes—<rating>[ found for the domain]"
_CAPTION_RE = re.compile(r"^(?P<domain>.*?)\s+outcomes?\s*[—–-]\s*(?P<rating>.*?)"
                         r"(?:\s+found for the domain)?\s*$", re.IGNORECASE | re.DOTALL)
_V5_TIER_RE = re.compile(r"\bTier\s*([123])\b", re.IGNORECASE)
_V5_NO_TIER_RE = re.compile(r"^(uncertain effects?|negative effects?)$", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class OutcomeFinding:
    outcome_id: str
    domain: Optional[str]
    outcome_measure: str
    comparison: Optional[str] = None
    period: Optional[str] = None
    sample: Optional[str] = None
    sample_site: Optional[str] = None
    sample_n: Optional[int] = None
    intervention_mean: Optional[float] = None
    comparison_mean: Optional[float] = None
    significant: Optional[bool] = None
    improvement_index: Optional[float] = None
    domain_rating: Optional[str] = None  # caption rating, e.g. "Tier 2 (moderate evidence)"
    evidence_tier_raw: Optional[str] = None
    evidence_tier: str = NO_TIER
    # findings_table | domain | review_details | search_tier
    tier_source: str = "findings_table"
    is_supplemental: bool = False
    review: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ReviewInfo:
    """Summary of one review pane on the page."""
    pane_id: Optional[str]
    label: Optional[str]
    reviewed: str = ""  # e.g. "August 2023"
    review_for: str = ""
    protocol: str = ""
    standards: str = ""
    design: str = ""
    rating: str = ""
    is_active: bool = False
    n_outcomes: int = 0
    rated_tiers: list[str] = field(default_factory=list)
    governing: bool = False

    @property
    def reviewed_date(self) -> datetime:
        for fmt in ("%B %Y", "%b %Y", "%Y"):
            try:
                return datetime.strptime(self.reviewed.strip(), fmt)
            except ValueError:
                continue
        return datetime.min

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class StudyFindings:
    wwc_study_id: Optional[str]
    review_details_tier: Optional[str]
    review_details_tier_raw: Optional[str]
    has_evidence_tier_column: bool
    outcomes: list[OutcomeFinding] = field(default_factory=list)
    review: Optional[str] = None
    review_id: Optional[str] = None
    available_reviews: list[str] = field(default_factory=list)
    reviews: list[ReviewInfo] = field(default_factory=list)
    domains: list[dict] = field(default_factory=list)  # one entry per findings table
    warnings: list[str] = field(default_factory=list)

    def primary_outcomes(self) -> list[OutcomeFinding]:
        return [o for o in self.outcomes if not o.is_supplemental]

    def rated_tiers(self) -> list[str]:
        """Tiers of the rated results: every main finding, plus (5.x layout) each rated
        domain whose findings are all shown as supplemental."""
        tiers = [o.evidence_tier for o in self.primary_outcomes()]
        tiers += [d["domain_tier"] for d in self.domains
                  if d["main_findings"] == 0 and d["domain_tier"]]
        return tiers

    @property
    def governing(self) -> Optional[ReviewInfo]:
        return next((r for r in self.reviews if r.governing), None)

    def to_dict(self, include_supplemental: bool = False) -> dict:
        outs = self.outcomes if include_supplemental else self.primary_outcomes()
        n_supp = 0 if include_supplemental else sum(o.is_supplemental for o in self.outcomes)
        gov = self.governing
        return {
            "wwc_study_id": self.wwc_study_id,
            "review_details_tier": self.review_details_tier,
            "review_details_tier_raw": self.review_details_tier_raw,
            "has_evidence_tier_column": self.has_evidence_tier_column,
            "review": self.review,
            "review_id": self.review_id,
            "reviewed": gov.reviewed if gov else None,
            "standards": gov.standards if gov else None,
            "design": gov.design if gov else None,
            "rating": gov.rating if gov else None,
            "available_reviews": self.available_reviews,
            "n_outcomes": len(outs),
            "n_supplemental_excluded": n_supp,
            "tier_counts": {t: sum(o.evidence_tier == t for o in outs) for t in TIER_KEYS},
            "outcomes": [o.to_dict() for o in outs],
            "domains": self.domains,
            "reviews": [r.to_dict() for r in self.reviews],
            "warnings": self.warnings,
        }


# ---------------------------------------------------------------------------
# Tier normalisation
# ---------------------------------------------------------------------------

def normalize_tier(text: Optional[str]) -> Optional[str]:
    """Map any tier wording ('Tier 2', 'Moderate', '2', 'tier-2' ...) to tierN."""
    if not text:
        return None
    t = text.strip()
    if not t:
        return None
    m = _TIER_NUM_RE.search(t)
    if m:
        return f"tier{m.group(1)}"
    m = _BARE_NUM_RE.match(t)
    if m:
        return f"tier{m.group(1)}"
    low = t.lower()
    for word, key in _TIER_WORDS.items():
        if word in low:
            return key
    return None


# WWC draws the tier icon with a div whose class is essa-t1..essa-t4; the
# stylesheet maps each class to an image named tiers_tier1.png..tiers_tier4.png
# (which may also appear inline as an <img src> or background-image style).
_ESSA_CLASS_RE = re.compile(r"^essa-t([1-4])$", re.IGNORECASE)
_TIER_ICON_RE = re.compile(r"tiers_tier([1-4])\.png", re.IGNORECASE)


def tier_from_icon(el: Tag) -> tuple[Optional[str], Optional[str]]:
    """Tier from WWC's icon markers inside el: div.essa-tX or tiers_tierX.png."""
    for node in [el, *el.find_all(True)]:
        for cls in node.get("class") or []:
            m = _ESSA_CLASS_RE.match(cls)
            if m:
                return f"tier{m.group(1)}", f"{node.name}.{cls}"
        for attr in ("src", "style", "data-src"):
            m = _TIER_ICON_RE.search(str(node.get(attr) or ""))
            if m:
                return f"tier{m.group(1)}", m.group(0)
    return None, None


def _cell_tier_signals(cell: Tag) -> list[str]:
    """Every place a tier can hide in a cell: text, alt/title/aria-label, src, class."""
    signals = [cell.get_text(" ", strip=True)]
    for el in [cell, *cell.find_all(True)]:
        for attr in ("alt", "title", "aria-label", "data-tier", "data-original-title",
                     "data-bs-original-title", "src", "href"):
            val = el.get(attr)
            if val:
                signals.append(str(val))
        classes = el.get("class") or []
        if classes:
            signals.append(" ".join(classes))
    return [s for s in signals if s and s.strip()]


def tier_from_cell(cell: Tag) -> tuple[Optional[str], Optional[str]]:
    """Return (tier_key, raw_signal) for an Evidence tier cell, or (None, None)."""
    key, raw = tier_from_icon(cell)
    if key:
        return key, raw
    for sig in _cell_tier_signals(cell):
        key = normalize_tier(sig)
        if key:
            return key, sig.strip()
    return None, None


def domain_tier_from_rating(rating: str) -> Optional[str]:
    """Standards 5.x domain rating ('Tier 1 (strong evidence)', 'Uncertain effects')."""
    t = _V5_TIER_RE.search(rating or "")
    if t:
        return f"tier{t.group(1)}"
    if _V5_NO_TIER_RE.match((rating or "").strip()):
        return NO_TIER
    return None


# ---------------------------------------------------------------------------
# Review Details
# ---------------------------------------------------------------------------

# Specific wording from the Review Details tab: safe to search the whole page for.
_REVIEW_TIER_SPECIFIC = re.compile(
    r"finding\s+shows\s+(strong|moderate|promising)\s+evidence", re.IGNORECASE
)
# Looser wording: only searched inside the Review Details section, because the
# page's glossary also defines every tier.
_REVIEW_TIER_PATTERNS = [
    re.compile(r"(strong|moderate|promising)\s+evidence\s+of\s+effectiveness", re.IGNORECASE),
    re.compile(r"\bESSA[^.]{0,40}?\btier\s*([1-4])", re.IGNORECASE),
    re.compile(r"evidence\s+tier[^.]{0,20}?\b(?:tier\s*)?([1-4])\b", re.IGNORECASE),
]


def _section_text(soup: BeautifulSoup, label: str) -> str:
    """Best-effort text of a tab/section whose id, aria-label or heading mentions label."""
    key = label.lower().replace(" ", "")
    for el in soup.find_all(True):
        ident = " ".join(
            str(el.get(a) or "") for a in ("id", "aria-labelledby", "aria-label", "data-tab")
        ).lower().replace(" ", "").replace("-", "").replace("_", "")
        if key in ident and el.name not in ("a", "button", "li"):
            txt = el.get_text(" ", strip=True)
            if len(txt) > 40:
                return txt
    return ""


def parse_review_details_tier(soup: Tag) -> tuple[Optional[str], Optional[str]]:
    """Study-level ESSA tier from the Review Details tab (falls back to whole page)."""
    # e.g. <div class="essa-t2 rating">At least one finding shows moderate evidence ...</div>
    for div in [*soup.select("div.rating"), *soup.select("div.evidence-block")]:
        key, raw = tier_from_icon(div)
        if key:
            return key, f"{raw}: {div.get_text(' ', strip=True)}"
    section = _section_text(soup, "Review Details")
    page = soup.get_text(" ", strip=True)
    for text, patterns in (
        (section, [_REVIEW_TIER_SPECIFIC, *_REVIEW_TIER_PATTERNS]),
        (page, [_REVIEW_TIER_SPECIFIC]),
    ):
        if not text:
            continue
        for pat in patterns:
            m = pat.search(text)
            if m:
                key = normalize_tier(m.group(1))
                if key:
                    return key, m.group(0)
    return None, None


def page_summary_tier(soup: BeautifulSoup) -> Optional[str]:
    """Page-level tier badge ("At least one finding shows ... evidence"), if any."""
    for el in soup.select(".evidence-block .rating"):
        key, _ = tier_from_icon(el)
        if key and key != NO_TIER:
            return key
    return None


# ---------------------------------------------------------------------------
# Findings tables
# ---------------------------------------------------------------------------

_HEADER_KEYS = {
    "outcome measure": "outcome_measure",
    "comparison mean": "comparison_mean",
    "intervention mean": "intervention_mean",
    "comparison": "comparison",
    "period": "period",
    "sample": "sample",
    "significant": "significant",
    "improvement index": "improvement_index",
    "evidence tier": "evidence_tier",
}


def _header_key(text: str) -> Optional[str]:
    low = re.sub(r"\s+", " ", text.strip().lower()).rstrip("?:")
    # Longest match first so "comparison mean" wins over "comparison".
    for k in sorted(_HEADER_KEYS, key=len, reverse=True):
        if low.startswith(k) or low == k:
            return _HEADER_KEYS[k]
    return None


def _table_columns(table: Tag) -> list[Optional[str]]:
    head_row = None
    thead = table.find("thead")
    if thead:
        head_row = thead.find("tr")
    if head_row is None:
        for tr in table.find_all("tr"):
            if tr.find("th"):
                head_row = tr
                break
    if head_row is None:
        return []
    return [_header_key(c.get_text(" ", strip=True)) for c in head_row.find_all(["th", "td"])]


def _is_findings_table(cols: list[Optional[str]]) -> bool:
    return "outcome_measure" in cols and ("period" in cols or "sample" in cols)


def _caption(table: Tag) -> tuple[Optional[str], str]:
    """(domain, rating) from a findings table caption; rating is '' if absent."""
    cap = table.find("caption")
    text = re.sub(r"\s+", " ", cap.get_text(" ", strip=True)).strip() if cap else ""
    m = _CAPTION_RE.match(text) if text else None
    if m:
        return m.group("domain").strip(), m.group("rating").strip()
    return _domain_for(table), ""


def _domain_for(table: Tag) -> Optional[str]:
    """Nearest preceding heading / caption, e.g. 'Employment (long-run)'."""
    cap = table.find("caption")
    if cap and cap.get_text(strip=True):
        return _clean_domain(cap.get_text(" ", strip=True))
    for prev in table.find_all_previous(["h2", "h3", "h4", "h5", "h6", "strong", "b"], limit=6):
        txt = prev.get_text(" ", strip=True)
        if txt and len(txt) < 200 and "finding" not in txt.lower()[:8]:
            return _clean_domain(txt)
    return None


def _clean_domain(txt: str) -> str:
    # "Employment (long-run) outcomes—Statistically significant ..." -> "Employment (long-run)"
    txt = re.split(r"[:—]", txt)[0].strip()
    return re.sub(r"\s+outcomes?$", "", txt, flags=re.IGNORECASE)


def _in_supplemental_container(el: Tag) -> bool:
    for parent in [el, *el.parents]:
        if not isinstance(parent, Tag):
            continue
        ident = " ".join(
            [str(parent.get("id") or ""), " ".join(parent.get("class") or [])]
        ).lower()
        if "supplement" in ident:
            return True
    return False


@dataclass
class ReviewPane:
    pane_id: Optional[str]
    label: Optional[str]
    is_active: bool
    node: Tag


def review_panes(soup: BeautifulSoup) -> list[ReviewPane]:
    """WWC renders every review of a study on one page, each in a
    div.tab-pane.reviews (id p-NNNN) picked by the #review_select dropdown."""
    labels = {}
    for opt in soup.select("#review_select option"):
        val = (opt.get("value") or "").lstrip("#")
        if val:
            labels[val] = re.sub(r"\s+", " ", opt.get_text(" ", strip=True))
    panes = []
    for div in soup.select("div.tab-pane.reviews"):
        pid = div.get("id")
        panes.append(ReviewPane(pid, labels.get(pid), "active" in (div.get("class") or []), div))
    return panes


def choose_review(panes: list[ReviewPane], review: Optional[str] = None) -> Optional[ReviewPane]:
    """Pick a review by id or label substring if given, else the page's active
    (default) review, else the first."""
    if not panes:
        return None
    if review:
        low = review.lower()
        for p in panes:
            if (p.pane_id or "").lower() == low.lstrip("#") or low in (p.label or "").lower():
                return p
        raise ValueError(f"no review matching {review!r}; have {[p.label for p in panes]}")
    return next((p for p in panes if p.is_active), panes[0])


def _labelled_list(pane: Tag, label: str) -> str:
    """Text after a '<strong>Label:</strong>' in a review pane (joined list items)."""
    strong = pane.find("strong", string=re.compile(rf"^\s*{label}:?\s*$", re.IGNORECASE))
    if not strong:
        return ""
    container = strong.find_parent(class_="like-p") or strong.parent
    items = [re.sub(r"\s+", " ", li.get_text(" ", strip=True)) for li in container.select("li")]
    text = re.sub(r"\s+", " ", container.get_text(" ", strip=True))
    return "; ".join(i for i in items if i) or text.split(":", 1)[-1].strip()


def _review_info(pane: Optional[ReviewPane]) -> ReviewInfo:
    if pane is None:
        return ReviewInfo(pane_id=None, label=None, is_active=True)
    node = pane.node
    reviewed = node.find("strong", string=re.compile(r"^\s*Reviewed:?\s*$"))
    protocol = _labelled_list(node, "Using")
    std = re.search(r"Review Standards\s*[\d.]+", protocol)
    return ReviewInfo(
        pane_id=pane.pane_id,
        label=pane.label,
        reviewed=(reviewed.parent.get_text(" ", strip=True).split(":", 1)[-1].strip()
                  if reviewed else ""),
        review_for=_labelled_list(node, "For"),
        protocol=protocol,
        standards=std.group(0) if std else "",
        design=_labelled_list(node, "Research Design"),
        rating=_labelled_list(node, "Rating"),
        is_active=pane.is_active,
    )


def _to_float(text: str) -> Optional[float]:
    m = _NUM_RE.search(text or "")
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def _to_bool(text: str) -> Optional[bool]:
    low = (text or "").strip().lower()
    if low.startswith("yes"):
        return True
    if low.startswith("no"):
        return False
    return None


def _split_sample(sample: str) -> tuple[Optional[str], Optional[int]]:
    """'Louisiana;  3,455 students' -> ('Louisiana', 3455)."""
    if not sample:
        return None, None
    m = re.search(r"(\d[\d,]*)\s+students?", sample, re.IGNORECASE)
    n = int(m.group(1).replace(",", "")) if m else None
    site = re.split(r"[;,]?\s*\d[\d,]*\s+students?", sample, flags=re.IGNORECASE)[0]
    site = site.strip(" ;,") or None
    return site, n


def slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return s or "outcome"


def _make_outcome_id(f: OutcomeFinding, used: set[str]) -> str:
    base = slugify(" ".join(p for p in (f.outcome_measure, f.period, f.sample_site) if p))
    oid, i = base, 2
    while oid in used:
        oid = f"{base}-{i}"
        i += 1
    used.add(oid)
    return oid


def _iter_rows(table: Tag) -> Iterable[Tag]:
    bodies = table.find_all("tbody") or [table]
    for body in bodies:
        for tr in body.find_all("tr", recursive=False) or body.find_all("tr"):
            yield tr


@dataclass
class _PaneResult:
    rows: list[OutcomeFinding]
    domains: list[dict]
    any_tier_col: bool
    review_tier: Optional[str]
    review_raw: Optional[str]
    warnings: list[str]


def _parse_pane(scope: Tag, review_label: Optional[str],
                fallback_tier: Optional[str]) -> _PaneResult:
    """Outcome rows of one review pane, each with its tier (see module docstring)."""
    review_tier, review_raw = parse_review_details_tier(scope)
    rows: list[OutcomeFinding] = []
    domains: list[dict] = []
    warnings: list[str] = []
    any_tier_col = False
    untiered: list[OutcomeFinding] = []  # rows left for the Review Details fallback

    for table in scope.find_all("table"):
        cols = _table_columns(table)
        if not _is_findings_table(cols):
            continue
        has_tier_col = "evidence_tier" in cols
        any_tier_col = any_tier_col or has_tier_col
        domain, rating = _caption(table)
        domain_tier = None if has_tier_col else domain_tier_from_rating(rating)
        supplemental = _in_supplemental_container(table)
        table_rows: list[OutcomeFinding] = []

        for tr in _iter_rows(table):
            cells = tr.find_all(["td", "th"])
            if not cells or tr.find("th") and not tr.find("td"):
                continue  # header row
            texts = [c.get_text(" ", strip=True) for c in cells]
            joined = " ".join(texts).lower()
            if "supplemental finding" in joined and len([t for t in texts if t]) <= 2:
                supplemental = True  # everything after the toggle row is supplemental
                continue
            if len(cells) < len([c for c in cols if c]) - 1:
                continue  # spacer / domain summary row
            rec: dict = {}
            tier_cell = None
            for key, cell, txt in zip(cols, cells, texts):
                if key == "evidence_tier":
                    tier_cell = cell
                elif key:
                    rec[key] = txt
            measure = rec.get("outcome_measure", "").strip()
            if not measure:
                continue
            site, n = _split_sample(rec.get("sample", ""))
            # WWC marks subsample rows (shown under "Show Supplemental Findings")
            # with tr.sub-samp and full-sample rows with tr.full-samp.
            row_classes = tr.get("class") or []
            if "full-samp" in row_classes:
                row_supp = False
            else:
                row_supp = ("sub-samp" in row_classes or supplemental
                            or _in_supplemental_container(tr))
            f = OutcomeFinding(
                outcome_id="",
                domain=domain,
                outcome_measure=measure,
                comparison=rec.get("comparison") or None,
                period=rec.get("period") or None,
                sample=rec.get("sample") or None,
                sample_site=site,
                sample_n=n,
                intervention_mean=_to_float(rec.get("intervention_mean", "")),
                comparison_mean=_to_float(rec.get("comparison_mean", "")),
                significant=_to_bool(rec.get("significant", "")),
                improvement_index=_to_float(rec.get("improvement_index", "")),
                domain_rating=rating or None,
                is_supplemental=row_supp,
                review=review_label,
            )
            if has_tier_col:
                key, raw = tier_from_cell(tier_cell) if tier_cell is not None else (None, None)
                if key is None:
                    # Icon cells are sometimes mislabelled/misaligned; the
                    # essa-tX / tiers_tierX.png markers are unique to tiers.
                    key, raw = tier_from_icon(tr)
                f.evidence_tier = key or NO_TIER
                f.evidence_tier_raw = raw
                f.tier_source = "findings_table"
            elif domain_tier:
                f.evidence_tier = domain_tier
                f.evidence_tier_raw = rating
                f.tier_source = "domain"
            else:
                untiered.append(f)
            table_rows.append(f)

        rows.extend(table_rows)
        domains.append({
            "domain": domain,
            "domain_rating": rating or None,
            "domain_tier": domain_tier,
            "layout": ("per_finding_tier" if has_tier_col
                       else "domain_tier" if domain_tier else "review_details"),
            "main_findings": sum(not r.is_supplemental for r in table_rows),
            "supplemental_findings": sum(r.is_supplemental for r in table_rows),
        })

    if untiered:
        tier = review_tier or fallback_tier
        source = "review_details" if review_tier else "search_tier"
        if tier is None:
            warnings.append("no Evidence tier column, domain tier or Review Details tier found")
            tier = NO_TIER
        elif not review_tier:
            warnings.append("Review Details tier not found; used the search tier")
        for f in untiered:
            f.evidence_tier = tier
            f.tier_source = source
            f.evidence_tier_raw = review_raw if review_tier else None

    return _PaneResult(rows, domains, any_tier_col, review_tier, review_raw, warnings)


def parse_findings(
    html: str,
    wwc_study_id: Optional[str] = None,
    fallback_tier: Optional[str] = None,
    review: Optional[str] = None,
) -> StudyFindings:
    """Parse the outcome rows and their ESSA tiers from one review of a WWC study page.

    ``review`` (pane id or label substring) picks the review; by default it is the
    governing one: the most recent review with rated results.
    """
    soup = BeautifulSoup(html, "lxml")
    panes = review_panes(soup)

    infos: list[ReviewInfo] = []
    results: list[_PaneResult] = []
    for pane in panes or [None]:
        info = _review_info(pane)
        res = _parse_pane(pane.node if pane else soup, info.label, fallback_tier)
        info.n_outcomes = sum(not r.is_supplemental for r in res.rows)
        info.rated_tiers = sorted(set(StudyFindings(None, None, None, False, res.rows,
                                                    domains=res.domains).rated_tiers()))
        infos.append(info)
        results.append(res)

    if review and panes:
        chosen = panes.index(choose_review(panes, review))
    else:
        rated = [i for i, info in enumerate(infos) if info.rated_tiers] or range(len(infos))
        # Most recent first; the page's active (default) review wins a tie.
        chosen = max(rated, key=lambda i: (infos[i].reviewed_date, infos[i].is_active))
    infos[chosen].governing = True
    res, info = results[chosen], infos[chosen]

    warnings = list(res.warnings)
    if not res.rows:
        warnings.append("no Findings tables found on page")
    if len(panes) > 1:
        warnings.append(f"page has {len(panes)} WWC reviews; used '{info.label}'")

    used: set[str] = set()
    # Primary rows first so their ids never pick up a "-2" suffix from a
    # supplemental row with the same measure/period/site.
    for f in sorted(res.rows, key=lambda r: r.is_supplemental):
        f.outcome_id = _make_outcome_id(f, used)

    return StudyFindings(
        wwc_study_id=wwc_study_id,
        review_details_tier=res.review_tier,
        review_details_tier_raw=res.review_raw,
        has_evidence_tier_column=res.any_tier_col,
        outcomes=res.rows,
        warnings=warnings,
        review=info.label,
        review_id=info.pane_id,
        available_reviews=[p.label or p.pane_id for p in panes],
        reviews=infos,
        domains=res.domains,
    )


# ---------------------------------------------------------------------------
# Placement
# ---------------------------------------------------------------------------

def classify(
    html: str,
    wwc_study_id: Optional[str] = None,
    fallback_tier: Optional[str] = None,
    review: Optional[str] = None,
    include_supplemental: bool = False,
) -> dict:
    """Per-outcome tiers + folder placement for one WWC study page (JSON-serialisable).

    The result is what the scraper writes to findings.json: ``parse_findings(...)``'s
    ``to_dict()`` plus ``group`` (tier1..tier4 or mixed), ``decision_basis`` and
    ``outcome_tiers`` (distinct tiers of the rated results).
    """
    findings = parse_findings(html, wwc_study_id=wwc_study_id,
                              fallback_tier=fallback_tier, review=review)
    distinct = sorted(set(findings.rated_tiers()))
    if len(distinct) == 1:
        group, basis = distinct[0], "all rated outcomes share one tier"
    elif len(distinct) > 1:
        group, basis = MIXED, "rated outcomes have different tiers"
    else:  # no rated main findings (e.g. did not meet standards / no findings shown)
        group = page_summary_tier(BeautifulSoup(html, "lxml")) or NO_TIER
        basis = "no rated outcomes; used the page's overall evidence badge"
    for w in findings.warnings:
        if w.startswith("Review Details tier not found") or w.startswith("no Evidence tier"):
            basis += f" ({w})"
    return {
        **findings.to_dict(include_supplemental=include_supplemental),
        "group": group,
        "decision_basis": basis,
        "outcome_tiers": distinct,
    }


# ---------------------------------------------------------------------------
# Page identifiers
# ---------------------------------------------------------------------------

def parse_eric_id(html: str) -> Optional[str]:
    """ERIC accession number (e.g. ED611772 / EJ1234567) if the page links one."""
    m = re.search(r"\b(E[DJ]\d{6,7})\b", html)
    return m.group(1) if m else None


def parse_wwc_study_id(url: str) -> Optional[str]:
    m = re.search(r"/Study/(\d+)", url or "", re.IGNORECASE)
    return m.group(1) if m else None
