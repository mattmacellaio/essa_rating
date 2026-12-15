"""LLM-as-judge validation — Step 2.4.

Sends each per-outcome extraction (extracted/<tier>/<study_id>_<outcome_id>.json)
plus the original study text to a second LLM call that audits every field for
that outcome and emits a structured validation verdict. Validated records keep
the same <tier>/<file name> layout under validated/.

Studies with overall_verdict == "fail" are excluded from training;
"flag" studies are included but logged.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import anthropic
from tenacity import retry, stop_after_attempt, wait_exponential

from .schema import OverallVerdict, ValidatedStudy, ValidationResult

_PROMPTS_DIR = Path(__file__).parent.parent / "prompts"
_JUDGE_SYSTEM = (_PROMPTS_DIR / "judge_system.txt").read_text()

# Use a more capable model for the judge to catch extractor errors.
# Override via ESSA_JUDGE_MODEL env var if needed.
_JUDGE_MODEL = os.environ.get("ESSA_JUDGE_MODEL", "claude-opus-4-7")
_MAX_TOKENS = 2048

FLAG_LOG_NAME = "flagged_studies.txt"


def _client() -> anthropic.Anthropic:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError("ANTHROPIC_API_KEY is not set")
    return anthropic.Anthropic(api_key=api_key)


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=30))
def _run_judge(
    client: anthropic.Anthropic,
    study_text: str,
    extraction_json: dict,
) -> dict:
    """Send study text + extraction to the judge; return raw parsed JSON."""
    finding = extraction_json.get("wwc_finding") or {}
    target = "\n".join(
        f"- {k}: {finding.get(k)}"
        for k in ("outcome_measure", "domain", "period", "sample", "comparison")
        if finding.get(k)
    ) or f"- {extraction_json.get('outcome_label') or extraction_json.get('outcome_id')}"
    user_content = (
        "## Target Outcome\n\n"
        f"outcome_id: {extraction_json.get('outcome_id')}\n{target}\n\n"
        "## Original Study Text\n\n"
        f"{study_text}\n\n"
        "## Extractor Output (to validate)\n\n"
        f"```json\n{json.dumps(extraction_json, indent=2)}\n```\n\n"
        "Validate every field and return only the validation JSON object."
    )

    response = client.messages.create(
        model=_JUDGE_MODEL,
        max_tokens=_MAX_TOKENS,
        system=[
            {
                "type": "text",
                "text": _JUDGE_SYSTEM,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": user_content}],
    )

    from .extractor import _parse_json_response

    return _parse_json_response(response.content[0].text)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def validate_study(
    study_text: str,
    extraction_path: Path,
    validated_dir: Path,
    tier: str,
    flag_log: Path,
) -> ValidatedStudy | None:
    """Validate one extracted study. Returns ValidatedStudy or None on hard failure."""
    extraction = json.loads(extraction_path.read_text())

    client = _client()
    try:
        verdict_json = _run_judge(client, study_text, extraction)
    except Exception as exc:
        print(f"  [FAIL] judge call failed for {extraction_path.stem}: {exc}")
        return None

    # Merge validation into the extraction
    full_record = {**extraction, **verdict_json}

    try:
        validated = ValidatedStudy.model_validate(full_record)
    except Exception as exc:
        print(f"  [WARN] schema parse error for {extraction_path.stem}: {exc}")
        validated = None

    # Determine verdict
    overall = (
        validated.validation.overall_verdict
        if validated and validated.validation
        else OverallVerdict.FAIL
    )

    if overall == OverallVerdict.FAIL:
        print(f"  [EXCLUDED] {extraction_path.stem} — judge verdict: fail")
        return None

    if overall == OverallVerdict.FLAG:
        print(f"  [FLAGGED]  {extraction_path.stem} — included but logged")
        with flag_log.open("a") as f:
            f.write(f"{tier}/{extraction_path.stem}\n")

    # Write to validated dir
    tier_dir = validated_dir / tier
    tier_dir.mkdir(parents=True, exist_ok=True)
    out_path = tier_dir / extraction_path.name
    out_path.write_text(json.dumps(full_record, indent=2))

    return validated


def _study_text(record: dict, raw_dir: Path, cache: dict[str, str]) -> str:
    """Full text of the document an extraction came from (cached per document).

    Uses the record's pdf_path (PDF or HTML); falls back to looking the study id up
    among every raw group's documents, since extracted/<tier>/ is the outcome's tier,
    not the folder the document sits in.
    """
    from .pdf_parser import parse_document
    from .study_docs import GROUPS, find_study_document

    study_id = record.get("study_id", "")
    candidates = [Path(record["pdf_path"])] if record.get("pdf_path") else []
    for pdf_path in candidates:
        key = str(pdf_path)
        if key in cache:
            return cache[key]
        if pdf_path.exists():
            cache[key] = parse_document(pdf_path, study_id).full_text
            return cache[key]
    if study_id in cache:
        return cache[study_id]
    for group in GROUPS:
        doc_path = find_study_document(raw_dir, group, study_id)
        if doc_path is not None:
            cache[study_id] = parse_document(doc_path, study_id).full_text
            return cache[study_id]
    cache[study_id] = ""
    return ""


def validate_all(
    raw_dir: Path,
    extracted_dir: Path,
    validated_dir: Path,
    tiers: list[str] | None = None,
) -> dict[str, list[ValidatedStudy]]:
    """Validate all per-outcome extractions. Returns outcome tier → validated records.

    ``tiers`` here are outcome tiers (the folders under extracted/).
    """
    if tiers is None:
        tiers = ["tier1", "tier2", "tier3", "tier4"]

    validated_dir.mkdir(parents=True, exist_ok=True)
    flag_log = validated_dir / FLAG_LOG_NAME
    text_cache: dict[str, str] = {}

    results: dict[str, list[ValidatedStudy]] = {}
    for tier in tiers:
        tier_extracted = extracted_dir / tier
        if not tier_extracted.exists():
            continue

        validated_studies: list[ValidatedStudy] = []
        for json_path in sorted(tier_extracted.glob("*.json")):
            record = json.loads(json_path.read_text())
            study_text = _study_text(record, raw_dir, text_cache)

            result = validate_study(
                study_text=study_text,
                extraction_path=json_path,
                validated_dir=validated_dir,
                tier=tier,
                flag_log=flag_log,
            )
            if result:
                validated_studies.append(result)

        results[tier] = validated_studies
        print(f"{tier}: {len(validated_studies)} outcomes passed validation")

    return results
