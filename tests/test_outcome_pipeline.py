"""Per-outcome extraction -> features, with the LLM replaced by a stub.

Checks file layout and data flow only; it says nothing about LLM quality.
"""

import json
from pathlib import Path

import pandas as pd

from src import extractor
from src.feature_pipeline import make_splits
from src.pdf_parser import ParsedStudy, TextChunk
from src.scraper.findings import parse_findings

FIXTURE = Path(__file__).parent / "fixtures" / "wwc_89343_approx.html"


class _Msg:
    def __init__(self, text):
        self.content = [type("C", (), {"type": "text", "text": text})()]
        self.stop_reason = "end_turn"
        self.usage = type("U", (), {"input_tokens": 1, "output_tokens": 1})()


class StubClient:
    """Answers the three prompt kinds the extractor sends."""

    def __init__(self, abstract_n):
        self.abstract_n = abstract_n
        self.messages = self
        self.calls = []

    def create(self, model, max_tokens, messages, system=None, **kwargs):
        content = messages[0]["content"]
        self.calls.append(content)
        if "## Abstract" in content:
            return _Msg(json.dumps({
                "n_outcomes": self.abstract_n,
                "outcomes": [{"measure": "employment"}] * self.abstract_n,
                "domains": ["earnings", "employment"],
            }))
        if "## TARGET OUTCOMES" in content:
            ids = [l.split(": ", 1)[1] for l in content.splitlines() if l.startswith("- outcome_id: ")]
            return _Msg(json.dumps({"outcomes": {
                i: {"study_design": "QED", "student_n": 3455 if "louisiana" in i else 4996}
                for i in ids
            }}))
        # merge
        return _Msg(json.dumps({"study_design": "QED", "student_n": 1, "extraction_confidence": "high"}))


def _findings():
    f = parse_findings(FIXTURE.read_text(), wwc_study_id="89343")
    return {"url": "https://ies.ed.gov/ncee/WWC/Study/89343", **f.to_dict()}


def _parsed():
    return ParsedStudy(
        study_id="89343", pdf_path="x.pdf", full_text="t" * 200,
        chunks=[TextChunk("abstract", "abstract text", (1, 1)), TextChunk("results", "results", (2, 3))],
    )


def test_extract_study_writes_one_file_per_outcome(tmp_path, monkeypatch):
    stub = StubClient(abstract_n=8)
    monkeypatch.setattr(extractor, "_client", lambda: stub)
    recs = extractor.extract_study(_parsed(), tmp_path, "tier2", _findings())

    assert len(recs) == 8
    files = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.glob("tier*/*.json"))
    assert len(files) == 8
    assert "tier2/89343_employment-9-months-louisiana.json" in files
    assert "tier2/89343_employment-12-months-illinois.json" in files
    assert sum(f.startswith("tier4/") for f in files) == 6

    rec = json.loads((tmp_path / "tier2/89343_employment-9-months-louisiana.json").read_text())
    assert rec["outcome_id"] == "employment-9-months-louisiana"
    assert rec["wwc_evidence_tier"] == "tier2"
    assert rec["wwc_finding"]["sample_n"] == 3455
    assert rec["outcome_count_check"]["match"] is True

    summary = json.loads((tmp_path / "_studies/89343.json").read_text())
    assert len(summary["outcomes"]) == 8
    # 1 abstract + 2 chunks + 8 merges
    assert len(stub.calls) == 11


def test_count_mismatch_is_flagged_not_dropped(tmp_path, monkeypatch):
    monkeypatch.setattr(extractor, "_client", lambda: StubClient(abstract_n=2))
    recs = extractor.extract_study(_parsed(), tmp_path, "tier2", _findings())
    assert len(recs) == 8
    check = recs[0].outcome_count_check
    assert check.match is False and check.abstract_count == 2 and check.findings_count == 8
    assert "extracted every Findings row" in check.note


def _scraped(raw, group, wwc_id, doc_name, content, findings):
    folder = raw / group / "scraped" / wwc_id
    folder.mkdir(parents=True)
    (folder / doc_name).write_bytes(content)
    (folder / "metadata.json").write_text(json.dumps({"document": doc_name}))
    if findings is not None:
        (folder / "findings.json").write_text(json.dumps(findings))
    return folder


def test_find_study_inputs_pairs_documents_with_findings(tmp_path):
    raw = tmp_path
    _scraped(raw, "mixed", "89343", "ED999999.pdf", b"%PDF a", {"wwc_id": "89343", "outcomes": []})
    (raw / "tier2" / "studies").mkdir(parents=True)
    (raw / "tier2" / "studies" / "ED999999.pdf").write_bytes(b"%PDF a")  # copied into 89343
    (raw / "tier2" / "studies" / "ED111111.pdf").write_bytes(b"%PDF b")  # unmatched manual
    inputs = extractor.find_study_inputs(raw, extractor.GROUPS)
    by_id = {i.study_id: i for i in inputs}
    assert set(by_id) == {"ED999999", "ED111111"}
    assert by_id["ED999999"].group == "mixed"
    assert by_id["ED999999"].findings["wwc_id"] == "89343"
    assert by_id["ED111111"].group == "tier2" and by_id["ED111111"].findings is None


def test_find_study_inputs_parses_detail_html_when_findings_missing(tmp_path):
    folder = _scraped(tmp_path, "tier2", "89343", "wwc89343.pdf", b"%PDF", None)
    (folder / "detail.html").write_text(FIXTURE.read_text())
    (inp,) = extractor.find_study_inputs(tmp_path, ["tier2"])
    assert inp.findings["n_outcomes"] == 8 and inp.findings["group"] == "mixed"


def test_extract_all_skips_done_studies(tmp_path, monkeypatch):
    _scraped(tmp_path / "raw", "tier2", "89343", "wwc89343.pdf", b"%PDF", _findings())
    done = tmp_path / "extracted" / "_studies" / "wwc89343.json"
    done.parent.mkdir(parents=True)
    done.write_text("{}")
    monkeypatch.setattr(extractor, "_client", lambda: (_ for _ in ()).throw(AssertionError))
    res = extractor.extract_all(tmp_path / "raw", tmp_path / "extracted")
    assert sum(len(v) for v in res.values()) == 0


def test_features_group_outcomes_by_study(tmp_path):
    validated = tmp_path / "validated"
    rows = 0
    for s in range(30):
        tier = f"tier{s % 4 + 1}"
        for o in range(3):
            d = validated / tier
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{1000 + s}_o{o}.json").write_text(json.dumps({
                "study_id": str(1000 + s), "outcome_id": f"o{o}", "study_design": "QED",
                "student_n": 100 * s + o, "p_value": 0.01, "outcome_measures": ["other"],
            }))
            rows += 1
    splits = make_splits(validated, tmp_path / "splits", tmp_path / "v.csv")
    assert sum(len(X) for X, _ in splits.values()) == rows
    csv = pd.read_csv(tmp_path / "v.csv", dtype={"study_id": str})
    assert {"study_id", "outcome_id"} <= set(csv.columns)
    assert set(csv["wwc_tier"]) == {"tier1", "tier2", "tier3", "tier4"}
    # no study's outcomes are split across train/test/holdout
    study_of = csv["study_id"]
    seen = {}
    for name, (X, _) in splits.items():
        for sid in study_of.loc[X.index]:
            assert seen.setdefault(sid, name) == name
