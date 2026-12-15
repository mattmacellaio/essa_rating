"""LLM extraction pipeline — Steps 1.3 and 2.3, one record per outcome.

For each study document (see ``study_docs.py``):
  1. Read the abstract and count the distinct outcome findings it reports.
  2. Check that count against the outcomes scraped from the WWC Findings tab
     (findings.json next to the document in raw/<group>/scraped/<wwc_id>/). A mismatch
     is logged and saved on every output record; the Findings rows stay the list of
     outcomes to extract because they carry the ESSA tiers.
  3. Run the extraction prompt on each semantic chunk, asking for every target
     outcome at once, then merge the chunk results separately per outcome.
  4. Write extracted/<tier>/<study_id>_<outcome_id>.json, where <tier> is that
     outcome's own ESSA tier (tier4 = no tier), plus a per-study summary at
     extracted/_studies/<study_id>.json (also the marker that the study is done).

Studies in the raw ``mixed`` group need no special handling: each outcome is filed
under its own tier. Manual downloads that no WWC page has been matched to have no
findings.json; their outcomes come from the abstract and take their folder's tier.

Model settings come from ``ExtractorConfig``. Uses prompt caching on the system
message for cost efficiency.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import anthropic
from tenacity import RetryError, retry, stop_after_attempt, wait_exponential

from .pdf_parser import ParsedStudy, TextChunk
from .schema import OutcomeExtraction

_PROMPTS_DIR = Path(__file__).parent.parent / "prompts"
_SYSTEM_PROMPT = (_PROMPTS_DIR / "extractor_system.txt").read_text()
_MERGE_PROMPT_TEMPLATE = (_PROMPTS_DIR / "extractor_merge.txt").read_text()
_OUTCOMES_PROMPT_TEMPLATE = (_PROMPTS_DIR / "extractor_outcomes.txt").read_text()

_MODEL = "claude-sonnet-4-6"
_ABSTRACT_MAX_CHARS = 8000
FALLBACK_BETA = "server-side-fallback-2026-07-01"

STUDY_SUMMARY_DIR = "_studies"
FINDINGS_FILE = "findings.json"
ALL_TIERS = ["tier1", "tier2", "tier3", "tier4"]
# Raw groups: tiers plus "mixed" (scraped studies whose outcomes carry different tiers)
GROUPS = ALL_TIERS + ["mixed"]


# ---------------------------------------------------------------------------
# Model settings
# ---------------------------------------------------------------------------

@dataclass
class ExtractorConfig:
    """Model settings for extraction. The default reproduces the original Sonnet 4.6 run.

    A chunk call asks for every target outcome at once, so its output ceiling is
    ``min(max_tokens_chunk_cap, max_tokens_chunk_base + max_tokens_chunk_per_outcome * n)``.
    """

    model: str = _MODEL
    max_tokens_abstract: int = 2048
    max_tokens_chunk_base: int = 512
    max_tokens_chunk_per_outcome: int = 600
    max_tokens_chunk_cap: int = 16000
    max_tokens_merge: int = 4096
    effort: Optional[str] = None  # output_config.effort; None = not sent (model default)
    refusal_fallbacks: bool = False  # server-side fallback on refusals (beta)
    usage: Counter = field(default_factory=Counter)  # accumulated token usage

    def chunk_max_tokens(self, n_outcomes: int) -> int:
        return min(self.max_tokens_chunk_cap,
                   self.max_tokens_chunk_base + self.max_tokens_chunk_per_outcome * n_outcomes)

    def describe(self) -> dict:
        return {k: getattr(self, k) for k in (
            "model", "max_tokens_abstract", "max_tokens_chunk_base",
            "max_tokens_chunk_per_outcome", "max_tokens_chunk_cap", "max_tokens_merge",
            "effort", "refusal_fallbacks")}


DEFAULT_CONFIG = ExtractorConfig()
# Sonnet 5.5 always reasons before answering; thinking tokens count against max_tokens,
# so the output ceilings are raised to keep the JSON from being cut off. 16k stays
# under the SDK's limit for non-streaming requests.
SONNET_55_CONFIG = ExtractorConfig(model="claude-sonnet-5-5", max_tokens_abstract=16000,
                                   max_tokens_chunk_base=8000, max_tokens_chunk_cap=16000,
                                   max_tokens_merge=16000, effort="low",
                                   refusal_fallbacks=True)


class UsageLimitReached(RuntimeError):
    """The Anthropic account's spend limit was hit; further calls will fail."""


def _is_usage_limit(exc: BaseException) -> bool:
    if isinstance(exc, RetryError):  # tenacity wraps the last attempt's exception
        exc = exc.last_attempt.exception() or exc
    return isinstance(exc, anthropic.BadRequestError) and "usage limit" in str(exc).lower()


def _client() -> anthropic.Anthropic:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError("ANTHROPIC_API_KEY is not set")
    return anthropic.Anthropic(api_key=api_key)


def _call(client: anthropic.Anthropic, config: ExtractorConfig, user_content: str,
          max_tokens: int, system: bool = True) -> str:
    """One request; returns the response text and records token usage."""
    kwargs: dict = {
        "model": config.model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": user_content}],
    }
    if system:
        # Cache the (large, static) system prompt across calls.
        kwargs["system"] = [{"type": "text", "text": _SYSTEM_PROMPT,
                             "cache_control": {"type": "ephemeral"}}]
    if config.effort:
        kwargs["output_config"] = {"effort": config.effort}
    if config.refusal_fallbacks:
        response = client.beta.messages.create(**kwargs, betas=[FALLBACK_BETA],
                                               extra_body={"fallbacks": "default"})
    else:
        response = client.messages.create(**kwargs)

    u = response.usage
    config.usage["requests"] += 1
    config.usage["input_tokens"] += u.input_tokens or 0
    config.usage["output_tokens"] += u.output_tokens or 0
    config.usage["cache_read_input_tokens"] += getattr(u, "cache_read_input_tokens", 0) or 0
    config.usage["cache_creation_input_tokens"] += (
        getattr(u, "cache_creation_input_tokens", 0) or 0)
    if response.stop_reason == "refusal":
        raise RuntimeError("model declined the request (stop_reason=refusal)")
    if response.stop_reason == "max_tokens":
        raise RuntimeError(f"response truncated at max_tokens={max_tokens}")
    # Thinking models put (empty) thinking blocks first; take the text block.
    return next(b.text for b in response.content if b.type == "text")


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


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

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
    doc_path: Path
    group: str                        # raw group folder (tier1..tier4 or mixed)
    findings: Optional[dict] = None   # contents of findings.json


def load_findings(doc_path: Path) -> Optional[dict]:
    """findings.json of a scraped study folder; built from detail.html if missing."""
    folder = doc_path.parent
    if folder.parent.name != "scraped":
        return None  # manual download in <tier>/studies/
    path = folder / FINDINGS_FILE
    if path.exists():
        return json.loads(path.read_text())
    detail = folder / "detail.html"
    if not detail.exists():
        return None
    from .scraper.findings import classify

    meta_path = folder / "metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    print(f"  [NOTE] {folder.name}: no {FINDINGS_FILE}; parsed detail.html in memory "
          f"(run scripts/run_scraper.py --findings-only to save it)")
    return {"wwc_id": folder.name, "wwc_url": meta.get("wwc_url"),
            **classify(detail.read_text(errors="replace"), wwc_study_id=folder.name,
                       fallback_tier=meta.get("search_tier"))}


def find_study_inputs(raw_dir: Path, groups: list[str]) -> list[StudyInputs]:
    """Every study document of the given raw groups, paired with its findings.json.

    Documents come from ``study_docs.study_documents``: scraped folders
    (raw/<group>/scraped/<wwc_id>/, which hold findings.json) and manual downloads in
    raw/<tier>/studies/ that no scraped folder holds a copy of (no findings).
    """
    from .study_docs import study_documents

    inputs = []
    for group in groups:
        for study_id, path in study_documents(raw_dir, group):
            inputs.append(StudyInputs(study_id, path, group, load_findings(path)))
    return inputs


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
def _abstract_outcomes(client: anthropic.Anthropic, abstract: str,
                       config: ExtractorConfig = DEFAULT_CONFIG) -> dict:
    content = _OUTCOMES_PROMPT_TEMPLATE.replace("{{ABSTRACT}}", abstract)
    return _parse_json_response(
        _call(client, config, content, config.max_tokens_abstract, system=False))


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
    """Fallback when there is no findings.json: the abstract's outcomes and the folder tier."""
    from .scraper.findings import slugify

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
    config: ExtractorConfig = DEFAULT_CONFIG,
) -> dict[str, dict]:
    """Return {outcome_id: partial extraction} for one chunk."""
    target_block = "\n".join(t.describe() for t in targets)
    user_content = (
        f"study_id: {study_id}\n"
        f"section: {chunk.section}\n\n"
        f"## TARGET OUTCOMES\n\n{target_block}\n\n"
        f"## Study Text\n\n{chunk.text}"
    )
    parsed = _parse_json_response(
        _call(client, config, user_content, config.chunk_max_tokens(len(targets))))
    per_outcome = parsed.get("outcomes", parsed)
    known = {t.outcome_id for t in targets}
    return {k: v for k, v in per_outcome.items() if k in known and isinstance(v, dict)}


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=30))
def _merge_chunks(
    client: anthropic.Anthropic,
    chunk_jsons: list[dict],
    target: TargetOutcome,
    config: ExtractorConfig = DEFAULT_CONFIG,
) -> dict:
    """Merge per-chunk extractions for one outcome into a single reconciled JSON."""
    user_content = (
        _MERGE_PROMPT_TEMPLATE
        .replace("{{OUTCOME}}", target.describe())
        .replace("{{CHUNK_JSONS}}", json.dumps(chunk_jsons, indent=2))
    )
    merged = _parse_json_response(_call(client, config, user_content, config.max_tokens_merge))
    if "outcomes" in merged:
        return merged.get("outcomes", {}).get(target.outcome_id, merged)
    return merged


def output_path(extracted_dir: Path, tier: str, study_id: str, outcome_id: str) -> Path:
    return extracted_dir / tier / f"{study_id}_{outcome_id}.json"


def summary_path(extracted_dir: Path, study_id: str) -> Path:
    return extracted_dir / STUDY_SUMMARY_DIR / f"{study_id}.json"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_study(
    parsed: ParsedStudy,
    out_dir: Path,
    search_tier: str,
    findings: Optional[dict] = None,
    config: ExtractorConfig = DEFAULT_CONFIG,
) -> list[OutcomeExtraction]:
    """Run the per-outcome extraction for one study. Returns one record per outcome.

    Raises UsageLimitReached if the account's API usage limit is hit.
    """
    if parsed.is_empty:
        print(f"  [SKIP] {parsed.study_id} — empty/near-empty document: {parsed.parse_error}")
        return []

    client = _client()
    study_id = parsed.study_id

    # Step 1–2: abstract outcome count vs. Findings
    try:
        abstract_result = _abstract_outcomes(client, abstract_text(parsed), config)
    except Exception as exc:
        if _is_usage_limit(exc):
            raise UsageLimitReached(str(exc)) from exc
        print(f"  [WARN] {study_id} — abstract outcome count failed: {exc}")
        abstract_result = None

    if findings:
        targets = targets_from_findings(findings)
    else:
        print(f"  [WARN] {study_id} — no findings.json; using abstract outcomes and folder tier")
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
            result = _extract_chunk(client, chunk, study_id, targets, config)
        except Exception as exc:
            if _is_usage_limit(exc):
                raise UsageLimitReached(str(exc)) from exc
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
            merged = _merge_chunks(client, chunk_jsons, target, config)
        except Exception as exc:
            if _is_usage_limit(exc):
                raise UsageLimitReached(str(exc)) from exc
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
            "wwc_id": (findings or {}).get("wwc_id"),
            "source_url": (findings or {}).get("wwc_url") or merged.get("source_url"),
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

    summary = summary_path(out_dir, study_id)
    summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_text(json.dumps({
        "study_id": study_id,
        "wwc_id": (findings or {}).get("wwc_id"),
        "raw_group": search_tier,
        "pdf_path": parsed.pdf_path,
        "model": config.describe(),
        "outcome_count_check": check,
        "abstract_domains": (abstract_result or {}).get("domains"),
        "outcomes": summary_outcomes,
    }, indent=2))

    return records


def extract_all(
    raw_dir: Path,
    extracted_dir: Path,
    tiers: list[str] | None = None,
    study_ids: list[str] | None = None,
    skip_existing: bool = True,
    config: ExtractorConfig = DEFAULT_CONFIG,
) -> dict[str, list[OutcomeExtraction]]:
    """Run extraction for all studies under raw_dir. Returns outcome tier → extractions.

    ``tiers`` selects raw groups (tier1..tier4, mixed; default: all); outputs are filed
    by each outcome's own tier. With ``skip_existing`` (default), studies that already
    have extracted/_studies/<study_id>.json are not re-extracted. Stops early with
    UsageLimitReached if the account's API usage limit is hit.
    """
    from .pdf_parser import parse_document

    groups = tiers or GROUPS
    results: dict[str, list[OutcomeExtraction]] = {t: [] for t in ALL_TIERS}

    inputs = [i for i in find_study_inputs(raw_dir, groups)
              if not study_ids or i.study_id in study_ids]
    todo = [i for i in inputs
            if not (skip_existing and summary_path(extracted_dir, i.study_id).exists())]
    print(f"{len(inputs)} study documents, {len(inputs) - len(todo)} already extracted, "
          f"{len(todo)} to extract")

    for n, inp in enumerate(todo, 1):
        print(f"[{inp.group} {n}/{len(todo)}] {inp.study_id}", flush=True)
        if inp.findings is None and inp.group == "mixed":
            print(f"  [SKIP] {inp.study_id} — mixed study without findings.json")
            continue
        parsed = parse_document(inp.doc_path, study_id=inp.study_id)
        for rec in extract_study(parsed, extracted_dir, inp.group, inp.findings, config):
            results.setdefault(rec.wwc_evidence_tier or "tier4", []).append(rec)

    for tier, recs in results.items():
        print(f"{tier}: {len(recs)} outcome extractions")
    return results
