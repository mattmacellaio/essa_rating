"""LLM extraction pipeline — Steps 1.3 and 2.3.

For each study:
  1. Run the extraction prompt on each semantic chunk independently.
  2. Run a merge call that produces a single reconciled JSON.
  3. Write the merged extraction to data/extracted/<tier>/<study_id>.json.

Uses prompt caching on the system message for cost efficiency.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import anthropic
from tenacity import retry, stop_after_attempt, wait_exponential

from .pdf_parser import ParsedStudy, TextChunk
from .schema import StudyExtraction

_PROMPTS_DIR = Path(__file__).parent.parent / "prompts"
_SYSTEM_PROMPT = (_PROMPTS_DIR / "extractor_system.txt").read_text()
_MERGE_PROMPT_TEMPLATE = (_PROMPTS_DIR / "extractor_merge.txt").read_text()

_MODEL = "claude-sonnet-4-6"
_MAX_TOKENS = 1024


def _client() -> anthropic.Anthropic:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError("ANTHROPIC_API_KEY is not set")
    return anthropic.Anthropic(api_key=api_key)


# ---------------------------------------------------------------------------
# Per-chunk extraction
# ---------------------------------------------------------------------------

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=30))
def _extract_chunk(client: anthropic.Anthropic, chunk: TextChunk, study_id: str) -> dict:
    """Call the LLM to extract metrics from one text chunk."""
    user_content = (
        f"study_id: {study_id}\n"
        f"section: {chunk.section}\n\n"
        f"{chunk.text}"
    )

    response = client.messages.create(
        model=_MODEL,
        max_tokens=_MAX_TOKENS,
        system=[
            {
                "type": "text",
                "text": _SYSTEM_PROMPT,
                # Cache the (large, static) system prompt across all chunk calls.
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": user_content}],
    )

    raw = response.content[0].text.strip()
    # Strip accidental markdown fences
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    return json.loads(raw)


# ---------------------------------------------------------------------------
# Merge call
# ---------------------------------------------------------------------------

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=30))
def _merge_chunks(client: anthropic.Anthropic, chunk_jsons: list[dict], study_id: str) -> dict:
    """Merge per-chunk extractions into a single reconciled JSON."""
    formatted = json.dumps(chunk_jsons, indent=2)
    user_content = _MERGE_PROMPT_TEMPLATE.replace("{{CHUNK_JSONS}}", formatted)

    response = client.messages.create(
        model=_MODEL,
        max_tokens=_MAX_TOKENS,
        system=[
            {
                "type": "text",
                "text": _SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": user_content}],
    )

    raw = response.content[0].text.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    merged = json.loads(raw)
    # Ensure study_id is preserved
    merged["study_id"] = study_id
    return merged


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_study(
    parsed: ParsedStudy,
    out_dir: Path,
    tier: str,
) -> StudyExtraction | None:
    """Run full extraction (chunks + merge) for one study. Returns parsed schema or None on error."""
    if parsed.is_empty:
        print(f"  [SKIP] {parsed.study_id} — empty/near-empty PDF: {parsed.parse_error}")
        return None

    client = _client()
    chunk_jsons: list[dict] = []

    for chunk in parsed.chunks:
        try:
            result = _extract_chunk(client, chunk, parsed.study_id)
            chunk_jsons.append(result)
        except Exception as exc:
            print(f"  [WARN] chunk extraction failed ({chunk.section}): {exc}")

    if not chunk_jsons:
        print(f"  [FAIL] {parsed.study_id} — all chunk extractions failed")
        return None

    try:
        merged = _merge_chunks(client, chunk_jsons, parsed.study_id)
    except Exception as exc:
        print(f"  [FAIL] {parsed.study_id} — merge failed: {exc}")
        return None

    # Write to disk
    tier_dir = out_dir / tier
    tier_dir.mkdir(parents=True, exist_ok=True)
    out_path = tier_dir / f"{parsed.study_id}.json"
    out_path.write_text(json.dumps(merged, indent=2))

    try:
        return StudyExtraction.model_validate(merged)
    except Exception as exc:
        print(f"  [WARN] schema validation failed for {parsed.study_id}: {exc}")
        return None


def extract_all(
    raw_dir: Path,
    extracted_dir: Path,
    tiers: list[str] | None = None,
) -> dict[str, list[StudyExtraction]]:
    """Run extraction for all studies in raw_dir. Returns tier → extractions."""
    from .pdf_parser import parse_pdf

    if tiers is None:
        tiers = ["tier1", "tier2", "tier3", "tier4"]

    results: dict[str, list[StudyExtraction]] = {}
    for tier in tiers:
        tier_raw = raw_dir / tier
        if not tier_raw.exists():
            continue

        extractions: list[StudyExtraction] = []
        for study_dir in sorted(tier_raw.iterdir()):
            if not study_dir.is_dir():
                continue
            pdf_path = study_dir / "source.pdf"
            if not pdf_path.exists():
                print(f"  [SKIP] {tier}/{study_dir.name} — no PDF")
                continue

            parsed = parse_pdf(pdf_path, study_id=study_dir.name)
            extraction = extract_study(parsed, extracted_dir, tier)
            if extraction:
                extractions.append(extraction)

        results[tier] = extractions
        print(f"{tier}: extracted {len(extractions)} studies")

    return results
