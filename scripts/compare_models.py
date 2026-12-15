#!/usr/bin/env python3
"""Side-by-side comparison of per-outcome extraction: Sonnet 4.6 (existing) vs Sonnet 5.5.

1. Selects N studies per raw group that already have a Sonnet 4.6 per-outcome
   extraction (data/extracted/_studies/<study_id>.json, written by run_extraction.py),
   WWC findings (findings.json) and a verified study document.
2. Runs the same per-outcome extraction (same prompts, chunking and merge) with
   Sonnet 5.5 and saves the results under --out in the same layout:
   <tier>/<study_id>_<outcome_id>.json and _studies/<study_id>.json.
3. Compares the two outcome by outcome (matched on outcome_id), field by field, and
   checks both against values WWC reports for that outcome (research design and
   meets-standards rating of the governing review; the finding's significance and
   sample size).

Outputs in --out (default data/extracted55_outcomes/; the earlier per-study comparison
in data/extracted55/ is left as it is):
    selection.json     the studies compared
    run_log.json       Sonnet 5.5 settings, token usage and time per study
    comparison.csv     one row per study x outcome x field
    summary.md         agreement and WWC-match rates per field

Usage:
    python scripts/compare_models.py                    # 3 studies each from tier1-3
    python scripts/compare_models.py --compare-only     # re-score without API calls
"""

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv()

from src.extractor import (
    GROUPS,
    SONNET_55_CONFIG,
    ExtractorConfig,
    UsageLimitReached,
    extract_study,
    load_findings,
    summary_path,
)
from src.pdf_parser import parse_document
from src.study_docs import study_documents

DATA_DIR = Path(__file__).parent.parent / "data"
BASELINE_DIR = DATA_DIR / "extracted"
FIELDS = [
    "study_design", "is_well_conducted", "outcome_measures", "primary_outcome_is_standardized",
    "stat_significant_positive_effect", "p_value", "effect_size", "confidence_interval",
    "clustering_level", "clustering_matches_analysis", "is_multi_site", "student_n",
    "positive_effect_direction", "extraction_confidence",
]
# Sonnet 5.5 list prices in USD per million tokens (Anthropic pricing as of 2026-11-03)
PRICE_55 = {"input": 2.00, "output": 10.00, "cache_read": 0.10}


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------

def _document_verified(doc_path: Path) -> bool:
    """False for documents saved on heuristics alone (the Claude check was unavailable)."""
    meta_path = doc_path.parent / "metadata.json"
    if not meta_path.exists():
        return True  # manual download in studies/
    reasons = " ".join((json.loads(meta_path.read_text()).get("validation") or {})
                       .get("reasons", []))
    return "LLM check failed" not in reasons


def select_studies(groups: list[str], per_group: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    chosen = []
    for group in groups:
        candidates = []
        for sid, p in study_documents(DATA_DIR / "raw", group):
            if not summary_path(BASELINE_DIR, sid).exists() or not _document_verified(p):
                continue
            findings = load_findings(p)
            if findings and findings.get("n_outcomes"):
                candidates.append((sid, p, findings.get("wwc_id")))
        if len(candidates) < per_group:
            print(f"  [WARN] {group}: only {len(candidates)} studies have a Sonnet 4.6 "
                  f"per-outcome extraction, WWC findings and a verified document")
        for sid, p, wwc_id in sorted(rng.sample(candidates, min(per_group, len(candidates)))):
            chosen.append({"tier": group, "study_id": sid, "document": str(p), "wwc_id": wwc_id})
    return chosen


# ---------------------------------------------------------------------------
# WWC reference values
# ---------------------------------------------------------------------------

def wwc_reference(findings: dict, finding: dict | None) -> dict:
    """Values WWC reports for one outcome: governing review design/rating + the finding."""
    ref: dict = {}
    design = (findings.get("design") or "").lower()
    if "randomized" in design:
        ref["study_design"] = "RCT"
    elif "quasi" in design:
        ref["study_design"] = "QED"
    rating = (findings.get("rating") or "").lower()
    if rating.startswith("meets wwc standards"):
        ref["is_well_conducted"] = True
    elif rating.startswith("does not meet"):
        ref["is_well_conducted"] = False
    if finding:
        if finding.get("significant") and (finding.get("improvement_index") or 0) > 0:
            ref["stat_significant_positive_effect"] = True
        elif finding.get("significant") is False:
            ref["stat_significant_positive_effect"] = False
        if finding.get("sample_n"):
            ref["student_n"] = finding["sample_n"]
    return ref


def _same(a, b, field: str) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if field == "student_n":  # WWC analytic samples vs reported N: within 10%
        return abs(float(a) - float(b)) <= 0.10 * max(abs(float(b)), 1)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(float(a) - float(b)) <= max(0.01, 0.05 * abs(float(b)))
    if isinstance(a, list) and isinstance(b, list):
        return sorted(map(str, a)) == sorted(map(str, b))
    return str(a).lower() == str(b).lower()


# ---------------------------------------------------------------------------
# Run + compare
# ---------------------------------------------------------------------------

def run_55(selection: list[dict], out_dir: Path, config: ExtractorConfig, force: bool) -> dict:
    log_path = out_dir / "run_log.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {"studies": {}}
    log["config"] = config.describe()
    for i, s in enumerate(selection, 1):
        done = summary_path(out_dir, s["study_id"])
        if done.exists() and not force:
            print(f"  [{i}/{len(selection)}] {s['tier']} {s['study_id']}: already extracted")
            continue
        print(f"  [{i}/{len(selection)}] {s['tier']} {s['study_id']} ...", flush=True)
        before = dict(config.usage)
        start = time.time()
        doc = Path(s["document"])
        parsed = parse_document(doc, study_id=s["study_id"])
        records = extract_study(parsed, out_dir, s["tier"], load_findings(doc), config=config)
        used = {k: config.usage[k] - before.get(k, 0) for k in config.usage}
        cost = (used.get("input_tokens", 0) * PRICE_55["input"]
                + used.get("output_tokens", 0) * PRICE_55["output"]
                + used.get("cache_read_input_tokens", 0) * PRICE_55["cache_read"]) / 1e6
        log["studies"][s["study_id"]] = {
            "tier": s["tier"], "seconds": round(time.time() - start, 1),
            "chunks": len(parsed.chunks), "outcomes": len(records), "usage": used,
            "est_cost_usd": round(cost, 4), "ok": done.exists() and bool(records),
        }
        log_path.write_text(json.dumps(log, indent=2))
    return log


def _outcome_records(extracted_dir: Path, study_id: str) -> dict[str, dict]:
    """outcome_id -> extraction record, via the study's _studies/ summary."""
    path = summary_path(extracted_dir, study_id)
    if not path.exists():
        return {}
    out = {}
    for o in json.loads(path.read_text()).get("outcomes", []):
        rec = extracted_dir / o["path"]
        if rec.exists():
            out[o["outcome_id"]] = json.loads(rec.read_text())
    return out


def compare(selection: list[dict], out_dir: Path) -> list[dict]:
    rows = []
    for s in selection:
        e46, e55 = _outcome_records(BASELINE_DIR, s["study_id"]), _outcome_records(
            out_dir, s["study_id"])
        if not e55:
            print(f"  [WARN] no Sonnet 5.5 extraction for {s['study_id']}; skipped")
            continue
        only = set(e46) ^ set(e55)
        if only:
            print(f"  [WARN] {s['study_id']}: {len(only)} outcome(s) extracted by only one "
                  f"model: {', '.join(sorted(only))}")
        findings = load_findings(Path(s["document"])) or {}
        for oid in sorted(set(e46) & set(e55)):
            a_rec, b_rec = e46[oid], e55[oid]
            ref = wwc_reference(findings, b_rec.get("wwc_finding") or a_rec.get("wwc_finding"))
            for f in FIELDS:
                a, b, r = a_rec.get(f), b_rec.get(f), ref.get(f)
                rows.append({
                    "tier": s["tier"], "study_id": s["study_id"], "wwc_id": s["wwc_id"],
                    "outcome_id": oid, "outcome_tier": b_rec.get("wwc_evidence_tier"),
                    "field": f, "sonnet46": json.dumps(a), "sonnet55": json.dumps(b),
                    "wwc_reference": json.dumps(r) if f in ref else "",
                    "models_agree": _same(a, b, f),
                    "sonnet46_matches_wwc": _same(a, r, f) if f in ref else "",
                    "sonnet55_matches_wwc": _same(b, r, f) if f in ref else "",
                })
    return rows


def summarize(rows: list[dict], log: dict, out_dir: Path) -> str:
    lines = ["# Sonnet 4.6 vs Sonnet 5.5 per-outcome extraction comparison", ""]
    studies = sorted({(r["tier"], r["study_id"], r["wwc_id"]) for r in rows})
    n_outcomes = len({(r["study_id"], r["outcome_id"]) for r in rows})
    lines.append(f"Studies compared: {len(studies)}, outcomes: {n_outcomes} "
                 f"({', '.join(f'{t}:{sid} (WWC {w})' for t, sid, w in studies)})")
    lines.append(f"Sonnet 5.5 settings: {json.dumps(log.get('config', {}))}")
    lines += ["", "| field | models agree | Sonnet 4.6 matches WWC | Sonnet 5.5 matches WWC |",
              "|---|---|---|---|"]
    for f in FIELDS:
        fr = [r for r in rows if r["field"] == f]
        if not fr:
            continue
        agree = sum(r["models_agree"] for r in fr)
        refd = [r for r in fr if r["wwc_reference"] != ""]
        m46 = f"{sum(r['sonnet46_matches_wwc'] for r in refd)}/{len(refd)}" if refd else "—"
        m55 = f"{sum(r['sonnet55_matches_wwc'] for r in refd)}/{len(refd)}" if refd else "—"
        lines.append(f"| {f} | {agree}/{len(fr)} | {m46} | {m55} |")
    st = [v for v in log.get("studies", {}).values() if v.get("ok")]
    if st:
        tot = {k: sum(v["usage"].get(k, 0) for v in st)
               for k in ("requests", "input_tokens", "output_tokens", "cache_read_input_tokens")}
        lines += ["", f"Sonnet 5.5 run: {len(st)} studies, "
                      f"{sum(v.get('outcomes', 0) for v in st)} outcomes, "
                      f"{tot['requests']} requests, "
                      f"{tot['input_tokens']:,} input / {tot['output_tokens']:,} output tokens "
                      f"(cache reads {tot['cache_read_input_tokens']:,}), "
                      f"est. ${sum(v['est_cost_usd'] for v in st):.2f} at list price, "
                      f"{sum(v['seconds'] for v in st) / len(st):.0f}s per study on average."]
    text = "\n".join(lines) + "\n"
    (out_dir / "summary.md").write_text(text)
    return text


def main():
    ap = argparse.ArgumentParser(description="Compare Sonnet 4.6 and Sonnet 5.5 extraction")
    ap.add_argument("--tiers", nargs="+", choices=GROUPS, default=["tier1", "tier2", "tier3"],
                    help="Raw groups to sample studies from")
    ap.add_argument("--per-tier", type=int, default=3)
    ap.add_argument("--seed", type=int, default=55)
    ap.add_argument("--out", type=Path, default=DATA_DIR / "extracted55_outcomes")
    ap.add_argument("--effort", default=SONNET_55_CONFIG.effort,
                    choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--force", action="store_true", help="re-run studies already in --out")
    ap.add_argument("--compare-only", action="store_true", help="no API calls; re-score only")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    sel_path = args.out / "selection.json"
    if sel_path.exists() and not args.force:
        selection = json.loads(sel_path.read_text())
        print(f"Using existing selection ({len(selection)} studies) from {sel_path}")
    else:
        selection = select_studies(args.tiers, args.per_tier, args.seed)
        sel_path.write_text(json.dumps(selection, indent=2))
    for s in selection:
        print(f"  {s['tier']}: {s['study_id']} (WWC {s['wwc_id']})")

    log_path = args.out / "run_log.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    if not args.compare_only:
        config = ExtractorConfig(**{**SONNET_55_CONFIG.describe(), "effort": args.effort})
        try:
            log = run_55(selection, args.out, config, args.force)
        except UsageLimitReached as exc:
            print(f"\nStopped: Anthropic API usage limit reached ({exc}).")
            sys.exit(1)

    rows = compare(selection, args.out)
    if rows:
        with (args.out / "comparison.csv").open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print("\n" + summarize(rows, log, args.out))


if __name__ == "__main__":
    main()
