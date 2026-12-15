"""Tests for per-outcome ESSA tier parsing from WWC study pages.

wwc_89343.html is a saved copy of https://ies.ed.gov/ncee/WWC/Study/89343.
wwc_89343_approx.html is a small hand-built version of the same rows, used to
exercise the fallbacks (text/alt tiers, no Evidence tier column, Review Details).
"""

from pathlib import Path

from src.scraper.findings import classify, normalize_tier, parse_findings

FIXTURE = Path(__file__).parent / "fixtures" / "wwc_89343_approx.html"


def test_89343_eight_outcomes_two_tier2():
    f = parse_findings(FIXTURE.read_text(), wwc_study_id="89343")
    primary = f.primary_outcomes()
    assert f.has_evidence_tier_column
    assert len(primary) == 8
    assert len(f.outcomes) == 14  # 6 supplemental rows kept but marked
    tiered = {(o.outcome_measure, o.period, o.sample_site): o.evidence_tier
              for o in primary if o.evidence_tier != "tier4"}
    assert tiered == {
        ("Employment", "9 Months", "Louisiana"): "tier2",
        ("Employment", "12 Months", "Illinois"): "tier2",
    }
    ids = [o.outcome_id for o in primary]
    assert len(set(ids)) == 8
    assert "employment-9-months-louisiana" in ids
    la = next(o for o in primary if o.outcome_id == "employment-9-months-louisiana")
    assert la.sample_n == 3455 and la.significant is True and la.improvement_index == 4
    assert la.domain == "Employment (long-run)"


def test_to_dict_drops_supplemental_by_default():
    f = parse_findings(FIXTURE.read_text())
    d = f.to_dict()
    assert d["n_outcomes"] == 8
    assert d["n_supplemental_excluded"] == 6
    assert d["tier_counts"] == {"tier1": 0, "tier2": 2, "tier3": 0, "tier4": 6}


def test_no_tier_column_uses_review_details():
    html = FIXTURE.read_text().replace("<th>Evidence tier</th>", "")
    f = parse_findings(html, fallback_tier="tier3")
    assert not f.has_evidence_tier_column
    assert f.review_details_tier == "tier2"  # "finding shows moderate evidence"
    assert {o.evidence_tier for o in f.outcomes} == {"tier2"}
    assert {o.tier_source for o in f.outcomes} == {"review_details"}


def test_no_tier_anywhere_falls_back_to_search_tier():
    html = (FIXTURE.read_text().replace("<th>Evidence tier</th>", "")
            .replace("finding shows moderate evidence of effectiveness", "x"))
    html = html.split('<div id="glossary">')[0] + "</body></html>"
    f = parse_findings(html, fallback_tier="tier3")
    assert {o.evidence_tier for o in f.outcomes} == {"tier3"}
    assert {o.tier_source for o in f.outcomes} == {"search_tier"}


def test_normalize_tier():
    assert normalize_tier("Tier 2") == "tier2"
    assert normalize_tier("tier-1") == "tier1"
    assert normalize_tier("3") == "tier3"
    assert normalize_tier("Promising") == "tier3"
    assert normalize_tier("/img/essa_tier3.svg") == "tier3"
    assert normalize_tier("") is None
    assert normalize_tier("--") is None


# --- Real page (saved 2026-12-15 from https://ies.ed.gov/ncee/WWC/Study/89343) ---

REAL = Path(__file__).parent / "fixtures" / "wwc_89343.html"


def test_real_89343_default_review_icons():
    f = parse_findings(REAL.read_text(), wwc_study_id="89343")
    assert f.review.startswith("For: Publication")
    assert len(f.available_reviews) == 4
    assert f.review_details_tier == "tier2"
    primary = f.primary_outcomes()
    assert len(primary) == 8
    assert len(f.outcomes) == 14
    tiered = {o.outcome_id: (o.evidence_tier, o.evidence_tier_raw)
              for o in primary if o.evidence_tier != "tier4"}
    assert tiered == {
        "employment-9-months-louisiana": ("tier2", "div.essa-t2"),
        "employment-12-months-illinois": ("tier2", "div.essa-t2"),
    }
    assert {o.domain for o in primary} == {
        "Earnings (long-run)", "Earnings (short-run)",
        "Employment (long-run)", "Employment (short-run)",
    }


def test_real_89343_other_review_selectable():
    f = parse_findings(REAL.read_text(), review="Practice Guide")
    assert {o.outcome_id for o in f.primary_outcomes() if o.evidence_tier == "tier2"} == {
        "percent-employed-9-months-louisiana", "percent-employed-1-year-illinois",
    }


def test_icon_markers():
    from bs4 import BeautifulSoup
    from src.scraper.findings import tier_from_icon

    for html, want in [
        ('<td><div class="essa-t3">&nbsp;</div></td>', "tier3"),
        ('<td><div class="essa-t4"></div></td>', "tier4"),
        ('<td><img src="/ncee/WWC/Content/images/tiers_tier1.png"></td>', "tier1"),
        ('<td><div style="background:url(tiers_tier2.png)"></div></td>', "tier2"),
        ('<td><div class="essa-block">x</div></td>', None),
    ]:
        assert tier_from_icon(BeautifulSoup(html, "lxml").td)[0] == want


# --- Standards 5.x domain ratings, governing review and placement ---

def _v5_page(rating_a: str, rating_b: str) -> str:
    def table(domain, rating, rows):
        body = "".join(
            f'<tr class="full-samp"><td data-label="Outcome">{m}</td><td>Grade 3</td>'
            f'<td>Full sample; {n} students</td><td>Yes</td></tr>' for m, n in rows)
        return (f"<table><caption>{domain} outcomes\u2014{rating} found for the domain"
                f"</caption><thead><tr><th>Outcome measure</th><th>Period</th><th>Sample</th>"
                f"<th>Significant?</th></tr></thead><tbody>{body}</tbody></table>")
    old = ('<div id="p-2" class="tab-pane reviews"><strong>Reviewed:</strong> May 2019'
           + table("Math", "Tier 1 (strong evidence)", [("Old test", 50)]) + "</div>")
    new = ('<div id="p-1" class="tab-pane reviews active"><strong>Reviewed:</strong> May 2026'
           + table("Literacy Achievement", rating_a, [("Reading test", 120), ("Fluency", 120)])
           + table("Math", rating_b, [("Math test", 118)]) + "</div>")
    return f"<html><body>{new}{old}</body></html>"


def test_v5_domain_caption_tiers():
    f = parse_findings(_v5_page("Tier 2 (moderate evidence)", "Uncertain effects"))
    assert f.review_id == "p-1"
    tiers = {o.outcome_measure: (o.evidence_tier, o.tier_source) for o in f.outcomes}
    assert tiers == {"Reading test": ("tier2", "domain"), "Fluency": ("tier2", "domain"),
                     "Math test": ("tier4", "domain")}
    assert f.outcomes[0].domain == "Literacy Achievement"


def test_classify_places_by_rated_outcome_tiers():
    mixed = classify(_v5_page("Tier 2 (moderate evidence)", "Uncertain effects"))
    assert mixed["group"] == "mixed" and mixed["outcome_tiers"] == ["tier2", "tier4"]
    single = classify(_v5_page("Tier 3 (promising evidence)", "Tier 3 (promising evidence)"))
    assert single["group"] == "tier3"
    assert [r["governing"] for r in single["reviews"]] == [True, False]


def test_real_89343_placement():
    c = classify(REAL.read_text(), wwc_study_id="89343")
    assert c["group"] == "mixed" and c["outcome_tiers"] == ["tier2", "tier4"]
    assert c["reviewed"] == "August 2023" and c["n_outcomes"] == 8
