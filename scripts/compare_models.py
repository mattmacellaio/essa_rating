#!/usr/bin/env python3
"""Side-by-side comparison of feature extraction: Sonnet 4.6 (existing) vs Sonnet 5.5.

1. Selects N studies per tier that already have a Sonnet 4.6 extraction in
   data/extracted/<tier>/ and a WWC outcomes.json (WWC's own review of the study).
2. Runs the same extraction pipeline (same prompts, chunking and merge) with
   Sonnet 5.5 and saves the results to data/extracted55/<tier>/<study_id>.json.
3. Compares the two field by field, and checks both against values WWC reports
   (research design, meets-standards rating, significant positive finding, sample size).

Outputs in data/extracted55/:
    selection.json     the studies compared
    run_log.json       Sonnet 5.5 settings, token usage and time per study
    comparison.csv     one row per study x field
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

from src.extractor import SONNET_55_CONFIG, ExtractorConfig, UsageLimitReached, extract_study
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

def _outcomes_for(doc_path: Path) -> dict | None:
    path = doc_path.parent / "outcomes.json"
    return json.loads(path.read_text()) if path.exists() else None


def _document_verified(doc_path: Path) -> bool:
    """False for documents saved on heuristics alone (the Claude check was unavailable)."""
    meta_path = doc_path.parent / "metadata.json"
    if not meta_path.exists():
        return True  # manual download in studies/
    reasons = " ".join((json.loads(meta_path.read_text()).get("validation") or {})
                       .get("reasons", []))
    return "LLM check failed" not in reasons


def select_studies(tiers: list[str], per_tier: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    chosen = []
    for tier in tiers:
        candidates = [
            (sid, p) for sid, p in study_documents(DATA_DIR / "raw", tier)
            if (BASELINE_DIR / tier / f"{sid}.json").exists() and _outcomes_for(p)
            and _document_verified(p)
        ]
        if len(candidates) < per_tier:
            print(f"  [WARN] {tier}: only {len(candidates)} studies have a Sonnet 4.6 "
                  f"extraction, WWC outcomes and a verified document")
        for sid, p in sorted(rng.sample(candidates, min(per_tier, len(candidates)))):
            chosen.append({"tier": tier, "study_id": sid, "document": str(p),
                           "wwc_id": _outcomes_for(p).get("wwc_id")})
    return chosen


# ---------------------------------------------------------------------------
# WWC reference values
# ---------------------------------------------------------------------------

def wwc_reference(outcomes: dict) -> dict:
    """Values WWC reports for the study (governing review, main findings only)."""
    review = next((r for r in outcomes.get("reviews", []) if r.get("governing")), None)
    if not review:
        return {}
    ref: dict = {}
    design = review.get("design", "").lower()
    if "randomized" in design:
        ref["study_design"] = "RCT"
    elif "quasi" in design:
        ref["study_design"] = "QED"
    rating = review.get("rating", "").lower()
    if rating.startswith("meets wwc standards"):
        ref["is_well_conducted"] = True
    elif rating.startswith("does not meet"):
        ref["is_well_conducted"] = False
    main = [o for o in review.get("outcomes", []) if not o.get("supplemental")]
    if main:
        sig = [o.get("significant") for o in main]
        if any(o.get("significant") and (o.get("improvement_index") or 0) > 0 for o in main):
            ref["stat_significant_positive_effect"] = True
        elif all(s is False for s in sig):
            ref["stat_significant_positive_effect"] = False
        sizes = [o["sample_size"] for o in main if o.get("sample_size")]
        full = [o["sample_size"] for o in main
                if o.get("sample_size") and o.get("sample", "").lower().startswith("full")]
        if sizes:
            ref["student_n"] = max(full or sizes)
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
        out = out_dir / s["tier"] / f"{s['study_id']}.json"
        if out.exists() and not force:
            print(f"  [{i}/{len(selection)}] {s['tier']} {s['study_id']}: already extracted")
            continue
        print(f"  [{i}/{len(selection)}] {s['tier']} {s['study_id']} ...", flush=True)
        before = dict(config.usage)
        start = time.time()
        parsed = parse_document(Path(s["document"]), study_id=s["study_id"])
        extract_study(parsed, out_dir, s["tier"], config)
        used = {k: config.usage[k] - before.get(k, 0) for k in config.usage}
        cost = (used.get("input_tokens", 0) * PRICE_55["input"]
                + used.get("output_tokens", 0) * PRICE_55["output"]
                + used.get("cache_read_input_tokens", 0) * PRICE_55["cache_read"]) / 1e6
        log["studies"][s["study_id"]] = {
            "tier": s["tier"], "seconds": round(time.time() - start, 1),
            "chunks": len(parsed.chunks), "usage": used, "est_cost_usd": round(cost, 4),
            "ok": out.exists(),
        }
        log_path.write_text(json.dumps(log, indent=2))
    return log


def compare(selection: list[dict], out_dir: Path) -> list[dict]:
    rows = []
    for s in selection:
        p46 = BASELINE_DIR / s["tier"] / f"{s['study_id']}.json"
        p55 = out_dir / s["tier"] / f"{s['study_id']}.json"
        if not p55.exists():
            print(f"  [WARN] no Sonnet 5.5 extraction for {s['study_id']}; skipped")
            continue
        e46, e55 = json.loads(p46.read_text()), json.loads(p55.read_text())
        ref = wwc_reference(_outcomes_for(Path(s["document"])) or {})
        for f in FIELDS:
            a, b, r = e46.get(f), e55.get(f), ref.get(f)
            rows.append({
                "tier": s["tier"], "study_id": s["study_id"], "wwc_id": s["wwc_id"],
                "field": f, "sonnet46": json.dumps(a), "sonnet55": json.dumps(b),
                "wwc_reference": json.dumps(r) if f in ref else "",
                "models_agree": _same(a, b, f),
                "sonnet46_matches_wwc": _same(a, r, f) if f in ref else "",
                "sonnet55_matches_wwc": _same(b, r, f) if f in ref else "",
            })
    return rows


def summarize(rows: list[dict], log: dict, out_dir: Path) -> str:
    lines = ["# Sonnet 4.6 vs Sonnet 5.5 extraction comparison", ""]
    studies = sorted({(r["tier"], r["study_id"], r["wwc_id"]) for r in rows})
    lines.append(f"Studies compared: {len(studies)} "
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
        lines += ["", f"Sonnet 5.5 run: {len(st)} studies, {tot['requests']} requests, "
                      f"{tot['input_tokens']:,} input / {tot['output_tokens']:,} output tokens "
                      f"(cache reads {tot['cache_read_input_tokens']:,}), "
                      f"est. ${sum(v['est_cost_usd'] for v in st):.2f} at list price, "
                      f"{sum(v['seconds'] for v in st) / len(st):.0f}s per study on average."]
    text = "\n".join(lines) + "\n"
    (out_dir / "summary.md").write_text(text)
    return text


def main():
    ap = argparse.ArgumentParser(description="Compare Sonnet 4.6 and Sonnet 5.5 extraction")
    ap.add_argument("--tiers", nargs="+", default=["tier1", "tier2", "tier3"])
    ap.add_argument("--per-tier", type=int, default=3)
    ap.add_argument("--seed", type=int, default=55)
    ap.add_argument("--out", type=Path, default=DATA_DIR / "extracted55")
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
