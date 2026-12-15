"""Outcome-level findings and ESSA tier ratings from a WWC study page.

A WWC study page holds one or more *reviews* (e.g. a single-study review and a
practice-guide review of the same study). Each review's Findings tab has one table
per outcome domain; each table row is one finding (outcome measure x sample).

Where the ESSA tier lives depends on the review standards:

* Standards 5.x: the domain caption carries the tier, e.g.
  "Literacy Achievement outcomes—Tier 1 (strong evidence) found for the domain";
  "Uncertain effects" / "Negative effects" mean no ESSA tier. Main findings in the
  domain inherit the domain's tier.
* Standards 4.x: the caption is a WWC effectiveness rating ("Statistically
  significant positive effect", ...) and each main finding has its own
  "Evidence tier" cell (``essa-t1``/``essa-t2``/``essa-t3``); no icon = no tier.

Supplemental findings (subgroups/subscales, ``tr.sub-samp``) are never rated by WWC;
they are recorded with ``essa_tier = None`` and do not affect the study's placement.
Main findings without an ESSA tier are recorded as ``tier4`` (no ESSA rating).

Placement (``classify``): the most recent review with rated results governs. If all
of its rated results share one tier, the study goes to that tier; otherwise to ``mixed``.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Optional

from bs4 import BeautifulSoup, Tag

NO_TIER = "tier4"
MIXED = "mixed"
GROUPS = ("tier1", "tier2", "tier3", "tier4", MIXED)

_CAPTION_RE = re.compile(r"^(?P<domain>.*?)\s+outcomes?\s*[—–-]\s*(?P<rating>.*?)"
                         r"(?:\s+found for the domain)?\s*$", re.IGNORECASE | re.DOTALL)
_V5_TIER_RE = re.compile(r"\bTier\s*([123])\b", re.IGNORECASE)
_V5_NO_TIER_RE = re.compile(r"^(uncertain effects?|negative effects?)$", re.IGNORECASE)
_ROW_TIER_CLASS = re.compile(r"^essa-t([123])$")
_PAGE_TIER_CLASS = re.compile(r"^essa-t([123])$")


@dataclass
class Outcome:
    review_id: str
    domain: str
    domain_rating: str  # caption rating text, e.g. "Tier 2 (moderate evidence)"
    outcome_measure: str
    comparison: str
    period: str
    sample: str
    sample_size: Optional[int]
    intervention_mean: Optional[str]
    comparison_mean: Optional[str]
    significant: Optional[bool]
    improvement_index: Optional[float]
    supplemental: bool
    essa_tier: Optional[str]  # tier1/tier2/tier3/tier4, None for supplemental findings
    tier_source: Optional[str]  # "domain" (5.x caption) | "finding" (4.x column) | None


@dataclass
class Review:
    review_id: str
    reviewed: str  # e.g. "May 2026"
    review_for: str  # e.g. "Single Study Review (findings for BookNook)"
    protocol: str
    standards: str
    design: str
    rating: str  # e.g. "Meets WWC standards without reservations because ..."
    outcomes: list[Outcome] = field(default_factory=list)
    domains: list[dict] = field(default_factory=list)  # one entry per domain table

    @property
    def reviewed_date(self) -> datetime:
        for fmt in ("%B %Y", "%b %Y", "%Y"):
            try:
                return datetime.strptime(self.reviewed.strip(), fmt)
            except ValueError:
                continue
        return datetime.min

    def rated_tiers(self) -> list[str]:
        """Tiers of the rated results: every main finding, plus (5.x layout) each rated
        domain whose findings are all shown as supplemental."""
        tiers = [o.essa_tier for o in self.outcomes if not o.supplemental and o.essa_tier]
        for d in self.domains:
            if d["main_findings"] == 0 and d["domain_tier"]:
                tiers.append(d["domain_tier"])
        return tiers


def _text(el: Optional[Tag]) -> str:
    return re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip() if el else ""


def _cell(tr: Tag, label: str) -> Optional[Tag]:
    return tr.find("td", attrs={"data-label": label}, recursive=False)


def _labelled_list(pane: Tag, label: str) -> str:
    strong = pane.find("strong", string=re.compile(rf"^\s*{label}:?\s*$", re.IGNORECASE))
    if not strong:
        return ""
    container = strong.find_parent(class_="like-p") or strong.parent
    items = [_text(li) for li in container.select("li")]
    return "; ".join(i for i in items if i) or _text(container).split(":", 1)[-1].strip()


def _number(text: str) -> Optional[float]:
    m = re.search(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return float(m.group(0)) if m else None


def _parse_table(table: Tag, review_id: str) -> tuple[list[Outcome], dict]:
    caption = _text(table.find("caption"))
    m = _CAPTION_RE.match(caption)
    domain, rating = (m.group("domain"), m.group("rating")) if m else (caption, "")
    headers = " ".join(_text(th).lower() for th in table.select("thead th"))
    per_finding = "evidence tier" in headers  # 4.x layout

    domain_tier: Optional[str] = None
    if not per_finding:
        t = _V5_TIER_RE.search(rating)
        if t:
            domain_tier = f"tier{t.group(1)}"
        elif _V5_NO_TIER_RE.match(rating.strip()):
            domain_tier = NO_TIER

    outcomes = []
    for tr in table.select("tbody > tr"):
        classes = tr.get("class", [])
        if "sampheader" in classes or not _cell(tr, "Outcome"):
            continue
        supplemental = "sub-samp" in classes
        if supplemental:
            tier, source = None, None
        elif per_finding:
            found = {m.group(1) for el in tr.find_all(True) for c in el.get("class", [])
                     if (m := _ROW_TIER_CLASS.match(c))}
            tier = f"tier{min(found)}" if found else NO_TIER
            source = "finding"
        else:
            tier, source = (domain_tier or NO_TIER), "domain"

        sample = _text(_cell(tr, "Sample"))
        n = re.search(r"([\d,]+)\s+\w+\s*$", sample)
        sig = _text(_cell(tr, "Significance")).lower()
        ii_cells = tr.find_all("td", attrs={"data-label": "Improvement-Index"}, recursive=False)
        outcomes.append(Outcome(
            review_id=review_id,
            domain=domain,
            domain_rating=rating,
            outcome_measure=_text(_cell(tr, "Outcome")),
            comparison=_text(_cell(tr, "Comparison")),
            period=_text(_cell(tr, "Period")),
            sample=sample,
            sample_size=int(n.group(1).replace(",", "")) if n else None,
            intervention_mean=_text(_cell(tr, "Intervention-Mean")) or None,
            comparison_mean=_text(_cell(tr, "Comparison-Mean")) or None,
            significant=True if sig == "yes" else False if sig == "no" else None,
            improvement_index=_number(_text(ii_cells[0])) if ii_cells else None,
            supplemental=supplemental,
            essa_tier=tier,
            tier_source=source,
        ))
    domain_info = {"domain": domain, "domain_rating": rating, "domain_tier": domain_tier,
                   "layout": "per_finding_tier" if per_finding else "domain_tier",
                   "main_findings": sum(1 for o in outcomes if not o.supplemental),
                   "supplemental_findings": sum(1 for o in outcomes if o.supplemental)}
    return outcomes, domain_info


def parse_reviews(html: str) -> list[Review]:
    soup = BeautifulSoup(html, "lxml")
    reviews = []
    for pane in soup.select("div.tab-pane[id^=Pubs]"):
        review_id = pane["id"][len("Pubs"):]
        reviewed = pane.find("strong", string=re.compile(r"^\s*Reviewed:?\s*$"))
        review = Review(
            review_id=review_id,
            reviewed=reviewed.parent.get_text(" ", strip=True).split(":", 1)[-1].strip()
            if reviewed else "",
            review_for=_labelled_list(pane, "For"),
            protocol=_labelled_list(pane, "Using"),
            standards="",
            design=_labelled_list(pane, "Research Design"),
            rating=_labelled_list(pane, "Rating"),
        )
        std = re.search(r"Review Standards\s*[\d.]+", review.protocol)
        review.standards = std.group(0) if std else ""
        findings = soup.find("div", id=f"Findings{review_id}")
        if findings:
            for table in findings.select("table"):
                outcomes, domain_info = _parse_table(table, review_id)
                review.outcomes.extend(outcomes)
                review.domains.append(domain_info)
        reviews.append(review)
    return reviews


def page_summary_tier(html: str) -> Optional[str]:
    """Study-level tier badge ("At least one finding shows ... evidence"), if any."""
    soup = BeautifulSoup(html, "lxml")
    for el in soup.select(".evidence-block .rating"):
        for c in el.get("class", []):
            m = _PAGE_TIER_CLASS.match(c)
            if m:
                return f"tier{m.group(1)}"
    return None


def classify(html: str) -> dict:
    """Outcome ratings + placement for one WWC study page (JSON-serialisable)."""
    reviews = parse_reviews(html)
    # Most recent review with rated results governs (some reviews list no findings,
    # e.g. "Additional source not reviewed").
    rated = [r for r in reviews if r.rated_tiers()]
    governing = max(rated or reviews, key=lambda r: r.reviewed_date, default=None)
    tiers = governing.rated_tiers() if governing else []
    distinct = sorted(set(tiers))
    if len(distinct) == 1:
        group, basis = distinct[0], "all rated outcomes share one tier"
    elif len(distinct) > 1:
        group, basis = MIXED, "rated outcomes have different tiers"
    else:  # no rated main findings (e.g. study did not meet standards / no findings shown)
        group = page_summary_tier(html) or NO_TIER
        basis = "no rated outcomes; used the page's overall evidence badge"
    return {
        "group": group,
        "decision_basis": basis,
        "governing_review_id": governing.review_id if governing else None,
        "outcome_tiers": distinct,
        "tier_counts": {t: tiers.count(t) for t in distinct},
        "page_summary_tier": page_summary_tier(html),
        "reviews": [
            {**{k: v for k, v in asdict(r).items() if k != "outcomes"},
             "governing": governing is not None and r.review_id == governing.review_id,
             "outcomes": [asdict(o) for o in r.outcomes]}
            for r in reviews
        ],
    }
