"""Tests for per-outcome ESSA tier parsing from WWC study pages.

The fixture is a hand-built approximation of https://ies.ed.gov/ncee/WWC/Study/89343
(same rows and values; markup is assumed). Replace it with a saved copy of the
real page to check the parser against WWC's actual markup.
"""

from pathlib import Path

from src.wwc_findings import normalize_tier, parse_findings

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
