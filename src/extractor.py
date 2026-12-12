"""LLM extraction pipeline — Steps 1.3 and 2.3, one record per outcome.

For each study:
  1. Read the abstract and count the distinct outcome findings it reports.
  2. Check that count against the outcomes scraped from the WWC Findings tab
     (raw/<tier>/<study_id>/findings.json). A mismatch is logged and saved on
     every output record; the Findings rows stay the list of outcomes to extract
     because they carry the ESSA tiers.
  3. Run the extraction prompt on each semantic chunk, asking for every target
     outcome at once, then merge the chunk results separately per outcome.
  4. Write extracted/<tier>/<study_id>_<outcome_id>.json, where <tier> is that
     outcome's own ESSA tier (tier4 = no tier), plus a per-study summary at
     extracted/_studies/<study_id>.json.

Uses prompt caching on the system message for cost efficiency.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import anthropic
from tenacity import retry, stop_after_attempt, wait_exponential

from .pdf_parser import ParsedStudy, TextChunk
from .schema import OutcomeExtraction

_PROMPTS_DIR = Path(__file__).parent.parent / "prompts"
_SYSTEM_PROMPT = (_PROMPTS_DIR / "extractor_system.txt").read_text()
_MERGE_PROMPT_TEMPLATE = (_PROMPTS_DIR / "extractor_merge.txt").read_text()
_OUTCOMES_PROMPT_TEMPLATE = (_PROMPTS_DIR / "extractor_outcomes.txt").read_text()

_MODEL = "claude-sonnet-4-6"
_MAX_TOKENS_ABSTRACT = 2048
_MAX_TOKENS_CHUNK_PER_OUTCOME = 600
_MAX_TOKENS_CHUNK_CAP = 16000
_MAX_TOKENS_MERGE = 4096
_ABSTRACT_MAX_CHARS = 8000

STUDY_SUMMARY_DIR = "_studies"
ALL_TIERS = ["tier1", "tier2", "tier3", "tier4"]


@dataclass
class TargetOutcome:
    """One outcome to extract metrics for, usually a WWC Findings row."""
    outcome_id: str
    label: str
    tier: str
    tier_source: str
    finding: Optional[dict] = None

    def describe(self) -> str:
        if not self.finding:
            return f"- outcome_id: {self.outcome_id}\n  description: {self.label}"
        f = self.finding
        parts = [
            f"- outcome_id: {self.outcome_id}",
            f"  measure: {f.get('outcome_measure')}",
            f"  domain: {f.get('domain')}",
            f"  timepoint: {f.get('period')}",
            f"  sample: {f.get('sample')}",
            f"  comparison: {f.get('comparison')}",
        ]
        return "\n".join(p for p in parts if not p.endswith(": None"))


@dataclass
class StudyInputs:
    study_id: str
    pdf_path: Path
    search_tier: str
    findings: Optional[dict] = None   # contents of findings.json
    extra: dict = field(default_factory=dict)


def _parse_json_response(raw: str) -> dict:
    """Extract a JSON object from an LLM response, tolerating prose and fences."""
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if fence_match:
        return json.loads(fence_match.group(1))
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(raw[start : end + 1])
    raise json.JSONDecodeError("No JSON object found in response", raw, 0)


def _client() -> anthropic.Anthropic:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError("ANTHROPIC_API_KEY is not set")
    return anthropic.Anthropic(api_key=api_key)


def _system() -> list[dict]:
    # Cache the (large, static) system prompt across all calls.
    return [{"type": "text", "text": _SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}]


# ---------------------------------------------------------------------------
# Step 1 — count outcomes in the abstract
# ---------------------------------------------------------------------------

def abstract_text(parsed: ParsedStudy) -> str:
    """Abstract chunk if the parser found one, else the text before the first heading."""
    for wanted in ("abstract", "preamble"):
        for chunk in parsed.chunks:
            if chunk.section == wanted:
                return chunk.text[:_ABSTRACT_MAX_CHARS]
    return (parsed.chunks[0].text if parsed.chunks else parsed.full_text)[:_ABSTRACT_MAX_CHARS]


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=30))
def _abstract_outcomes(client: anthropic.Anthropic, abstract: str) -> dict:
    response = client.messages.create(
        model=_MODEL,
        max_tokens=_MAX_TOKENS_ABSTRACT,
        messages=[{
            "role": "user",
            "content": _OUTCOMES_PROMPT_TEMPLATE.replace("{{ABSTRACT}}", abstract),
        }],
    )
    return _parse_json_response(response.content[0].text)


def outcome_count_check(abstract_result: Optional[dict], findings_count: Optional[int]) -> dict:
    abstract_outcomes = (abstract_result or {}).get("outcomes") or []
    abstract_count = (abstract_result or {}).get("n_outcomes")
    if abstract_count is None and abstract_result is not None:
        abstract_count = len(abstract_outcomes)
    match = None
    if abstract_count is not None and findings_count is not None:
        match = int(abstract_count) == int(findings_count)
    note = (abstract_result or {}).get("note")
    if match is False:
        note = (
            f"abstract reports {abstract_count} outcome(s) but the WWC Findings tab "
            f"has {findings_count}; extracted every Findings row"
            + (f" | {note}" if note else "")
        )
    return {
        "abstract_count": abstract_count,
        "findings_count": findings_count,
        "match": match,
        "abstract_outcomes": abstract_outcomes,
        "note": note,
    }


# ---------------------------------------------------------------------------
# Step 2 — target outcomes
# ---------------------------------------------------------------------------

def targets_from_findings(findings: dict) -> list[TargetOutcome]:
    targets = []
    for f in findings.get("outcomes", []):
        if f.get("is_supplemental"):
            continue
        label = " | ".join(
            str(x) for x in (f.get("outcome_measure"), f.get("period"), f.get("sample")) if x
        )
        targets.append(TargetOutcome(
            outcome_id=f["outcome_id"],
            label=label,
            tier=f.get("evidence_tier") or "tier4",
            tier_source=f.get("tier_source") or "findings_table",
            finding=f,
        ))
    return targets


def targets_from_abstract(abstract_result: dict, search_tier: str) -> list[TargetOutcome]:
    """Fallback when no findings.json exists: use the abstract's outcomes and the search tier."""
    from .wwc_findings import slugify

    targets, used = [], set()
    for o in abstract_result.get("outcomes") or []:
        label = " | ".join(str(o.get(k)) for k in ("measure", "timepoint", "sample") if o.get(k))
        base = slugify(label)
        oid, i = base, 2
        while oid in used:
            oid, i = f"{base}-{i}", i + 1
        used.add(oid)
        targets.append(TargetOutcome(oid, label, search_tier, "search_tier"))
    return targets or [TargetOutcome("primary", "primary outcome", search_tier, "search_tier")]


# ---------------------------------------------------------------------------
# Step 3 — per-chunk extraction (all targets at once) and per-outcome merge
# ---------------------------------------------------------------------------

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=30))
def _extract_chunk(
    client: anthropic.Anthropic,
    chunk: TextChunk,
    study_id: str,
    targets: list[TargetOutcome],
) -> dict[str, dict]:
    """Return {outcome_id: partial extraction} for one chunk."""
    target_block = "\n".join(t.describe() for t in targets)
    user_content = (
        f"study_id: {study_id}\n"
        f"section: {chunk.section}\n\n"
        f"## TARGET OUTCOMES\n\n{target_block}\n\n"
        f"## Study Text\n\n{chunk.text}"
    )
    max_tokens = min(_MAX_TOKENS_CHUNK_CAP, 512 + _MAX_TOKENS_CHUNK_PER_OUTCOME * len(targets))
    response = client.messages.create(
        model=_MODEL,
        max_tokens=max_tokens,
        system=_system(),
        messages=[{"role": "user", "content": user_content}],
    )
    parsed = _parse_json_response(response.content[0].text)
    per_outcome = parsed.get("outcomes", parsed)
    known = {t.outcome_id for t in targets}
    return {k: v for k, v in per_outcome.items() if k in known and isinstance(v, dict)}


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=30))
def _merge_chunks(
    client: anthropic.Anthropic,
    chunk_jsons: list[dict],
    target: TargetOutcome,
) -> dict:
    """Merge per-chunk extractions for one outcome into a single reconciled JSON."""
    user_content = (
        _MERGE_PROMPT_TEMPLATE
        .replace("{{OUTCOME}}", target.describe())
        .replace("{{CHUNK_JSONS}}", json.dumps(chunk_jsons, indent=2))
    )
    response = client.messages.create(
        model=_MODEL,
        max_tokens=_MAX_TOKENS_MERGE,
        system=_system(),
        messages=[{"role": "user", "content": user_content}],
    )
    merged = _parse_json_response(response.content[0].text)
    return merged.get("outcomes", {}).get(target.outcome_id, merged) if "outcomes" in merged else merged


def output_path(extracted_dir: Path, tier: str, study_id: str, outcome_id: str) -> Path:
    return extracted_dir / tier / f"{study_id}_{outcome_id}.json"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_study(
    parsed: ParsedStudy,
    out_dir: Path,
    search_tier: str,
    findings: Optional[dict] = None,
) -> list[OutcomeExtraction]:
    """Run the per-outcome extraction for one study. Returns one record per outcome."""
    if parsed.is_empty:
        print(f"  [SKIP] {parsed.study_id} — empty/near-empty PDF: {parsed.parse_error}")
        return []

    client = _client()
    study_id = parsed.study_id

    # Step 1–2: abstract outcome count vs. Findings
    try:
        abstract_result = _abstract_outcomes(client, abstract_text(parsed))
    except Exception as exc:
        print(f"  [WARN] {study_id} — abstract outcome count failed: {exc}")
        abstract_result = None

    if findings:
        targets = targets_from_findings(findings)
    else:
        print(f"  [WARN] {study_id} — no findings.json; using abstract outcomes and search tier")
        targets = targets_from_abstract(abstract_result or {}, search_tier)
    if not targets:
        print(f"  [SKIP] {study_id} — no outcomes to extract")
        return []

    check = outcome_count_check(abstract_result, len(targets) if findings else None)
    if check["match"] is False:
        print(f"  [MISMATCH] {study_id} — {check['note']}")

    # Step 3: per-chunk, all outcomes at once
    by_outcome: dict[str, list[dict]] = {t.outcome_id: [] for t in targets}
    for chunk in parsed.chunks:
        try:
            result = _extract_chunk(client, chunk, study_id, targets)
        except Exception as exc:
            print(f"  [WARN] chunk extraction failed ({chunk.section}): {exc}")
            continue
        for oid, data in result.items():
            by_outcome[oid].append({"section": chunk.section, **data})

    # Step 4: per-outcome merge + write
    records: list[OutcomeExtraction] = []
    summary_outcomes = []
    for target in targets:
        chunk_jsons = by_outcome[target.outcome_id]
        if not chunk_jsons:
            print(f"  [FAIL] {study_id}/{target.outcome_id} — no chunk extractions")
            continue
        try:
            merged = _merge_chunks(client, chunk_jsons, target)
        except Exception as exc:
            print(f"  [FAIL] {study_id}/{target.outcome_id} — merge failed: {exc}")
            continue

        record = {
            **merged,
            "study_id": study_id,
            "outcome_id": target.outcome_id,
            "outcome_label": target.label,
            "wwc_evidence_tier": target.tier,
            "tier_source": target.tier_source,
            "wwc_finding": target.finding,
            "outcome_count_check": check,
            "pdf_path": parsed.pdf_path,
            "source_url": (findings or {}).get("url") or merged.get("source_url"),
        }
        path = output_path(out_dir, target.tier, study_id, target.outcome_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=2))
        summary_outcomes.append({
            "outcome_id": target.outcome_id,
            "tier": target.tier,
            "path": str(path.relative_to(out_dir)),
        })

        try:
            records.append(OutcomeExtraction.model_validate(record))
        except Exception as exc:
            print(f"  [WARN] schema validation failed for {path.name}: {exc}")

    summary_dir = out_dir / STUDY_SUMMARY_DIR
    summary_dir.mkdir(parents=True, exist_ok=True)
    (summary_dir / f"{study_id}.json").write_text(json.dumps({
        "study_id": study_id,
        "search_tier": search_tier,
        "pdf_path": parsed.pdf_path,
        "outcome_count_check": check,
        "abstract_domains": (abstract_result or {}).get("domains"),
        "outcomes": summary_outcomes,
    }, indent=2))

    return records


def find_study_inputs(raw_dir: Path, tiers: list[str]) -> list[StudyInputs]:
    """Pair each study's PDF with its findings.json.

    Looks in two layouts:
      raw/<tier>/<study_id>/{findings.json, source.pdf or *.pdf}   (scraper output)
      raw/<tier>/studies/<name>.pdf                                (manually downloaded)
    A manual PDF is matched to a scraped study when <name> equals the study's
    WWC id or ERIC id (from metadata.json / findings.json).
    """
    inputs: list[StudyInputs] = []
    for tier in tiers:
        tier_raw = raw_dir / tier
        if not tier_raw.exists():
            continue

        manual = {p.stem: p for p in sorted((tier_raw / "studies").glob("*.pdf"))}
        used_manual: set[str] = set()

        for findings_path in sorted(tier_raw.glob("*/findings.json")):
            study_dir = findings_path.parent
            if study_dir.name == "studies":
                continue
            findings = json.loads(findings_path.read_text())
            ids = {study_dir.name, str(findings.get("wwc_study_id") or ""), str(findings.get("eric_id") or "")}
            pdf = study_dir / "source.pdf"
            if not pdf.exists():
                pdf = next(iter(sorted(study_dir.glob("*.pdf"))), None)
            if pdf is None:
                name = next((i for i in ids if i and i in manual), None)
                if name:
                    pdf = manual[name]
                    used_manual.add(name)
            if pdf is None:
                print(f"  [SKIP] {tier}/{study_dir.name} — findings.json but no PDF")
                continue
            inputs.append(StudyInputs(study_dir.name, pdf, tier, findings))

        for name, pdf in manual.items():
            if name not in used_manual:
                inputs.append(StudyInputs(name, pdf, tier, None))
    return inputs


def extract_all(
    raw_dir: Path,
    extracted_dir: Path,
    tiers: list[str] | None = None,
    study_ids: list[str] | None = None,
) -> dict[str, list[OutcomeExtraction]]:
    """Run extraction for all studies under raw_dir. Returns outcome tier → extractions.

    ``tiers`` selects raw (search) tier folders; outputs are filed by each
    outcome's own tier.
    """
    from .pdf_parser import parse_pdf

    tiers = tiers or ALL_TIERS
    results: dict[str, list[OutcomeExtraction]] = {t: [] for t in ALL_TIERS}

    for inp in find_study_inputs(raw_dir, tiers):
        if study_ids and inp.study_id not in study_ids:
            continue
        print(f"[{inp.search_tier}] {inp.study_id}")
        parsed = parse_pdf(inp.pdf_path, study_id=inp.study_id)
        for rec in extract_study(parsed, extracted_dir, inp.search_tier, inp.findings):
            results.setdefault(rec.wwc_evidence_tier or "tier4", []).append(rec)

    for tier, recs in results.items():
        print(f"{tier}: {len(recs)} outcome extractions")
    return results
