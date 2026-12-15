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
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import anthropic
from tenacity import RetryError, retry, stop_after_attempt, wait_exponential

from .pdf_parser import ParsedStudy, TextChunk
from .schema import StudyExtraction

_PROMPTS_DIR = Path(__file__).parent.parent / "prompts"
_SYSTEM_PROMPT = (_PROMPTS_DIR / "extractor_system.txt").read_text()
_MERGE_PROMPT_TEMPLATE = (_PROMPTS_DIR / "extractor_merge.txt").read_text()

_MODEL = "claude-sonnet-4-6"
_MAX_TOKENS_CHUNK = 1024
_MAX_TOKENS_MERGE = 4096
FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass
class ExtractorConfig:
    """Model settings for extraction. The default reproduces the original Sonnet 4.6 run."""

    model: str = _MODEL
    max_tokens_chunk: int = _MAX_TOKENS_CHUNK
    max_tokens_merge: int = _MAX_TOKENS_MERGE
    effort: Optional[str] = None  # output_config.effort; None = not sent (model default)
    refusal_fallbacks: bool = False  # server-side fallback on refusals (beta)
    usage: Counter = field(default_factory=Counter)  # accumulated token usage

    def describe(self) -> dict:
        return {"model": self.model, "max_tokens_chunk": self.max_tokens_chunk,
                "max_tokens_merge": self.max_tokens_merge, "effort": self.effort,
                "refusal_fallbacks": self.refusal_fallbacks}


DEFAULT_CONFIG = ExtractorConfig()
# Sonnet 5.5 always reasons before answering; thinking tokens count against max_tokens,
# so the output ceilings are raised to keep the JSON from being cut off.
SONNET_55_CONFIG = ExtractorConfig(model="claude-sonnet-5-5", max_tokens_chunk=16000,
                                   max_tokens_merge=16000, effort="low",
                                   refusal_fallbacks=True)


def _call(client: anthropic.Anthropic, config: ExtractorConfig, user_content: str,
          max_tokens: int) -> str:
    """One extraction request; returns the response text and records token usage."""
    kwargs: dict = {
        "model": config.model,
        "max_tokens": max_tokens,
        "system": [{"type": "text", "text": _SYSTEM_PROMPT,
                    # Cache the static system prompt across calls (if long enough to cache).
                    "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": user_content}],
    }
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
    # Fast path: already valid JSON
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    # Strip markdown fences anywhere in the text
    import re
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if fence_match:
        return json.loads(fence_match.group(1))
    # Find the outermost {...} block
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


# ---------------------------------------------------------------------------
# Per-chunk extraction
# ---------------------------------------------------------------------------

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=30))
def _extract_chunk(client: anthropic.Anthropic, chunk: TextChunk, study_id: str,
                   config: ExtractorConfig = DEFAULT_CONFIG) -> dict:
    """Call the LLM to extract metrics from one text chunk."""
    user_content = (
        f"study_id: {study_id}\n"
        f"section: {chunk.section}\n\n"
        f"{chunk.text}"
    )
    return _parse_json_response(_call(client, config, user_content, config.max_tokens_chunk))


# ---------------------------------------------------------------------------
# Merge call
# ---------------------------------------------------------------------------

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=30))
def _merge_chunks(client: anthropic.Anthropic, chunk_jsons: list[dict], study_id: str,
                  config: ExtractorConfig = DEFAULT_CONFIG) -> dict:
    """Merge per-chunk extractions into a single reconciled JSON."""
    formatted = json.dumps(chunk_jsons, indent=2)
    user_content = _MERGE_PROMPT_TEMPLATE.replace("{{CHUNK_JSONS}}", formatted)
    merged = _parse_json_response(_call(client, config, user_content, config.max_tokens_merge))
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
    config: ExtractorConfig = DEFAULT_CONFIG,
) -> StudyExtraction | None:
    """Run full extraction (chunks + merge) for one study. Returns parsed schema or None on error."""
    if parsed.is_empty:
        print(f"  [SKIP] {parsed.study_id} — empty/near-empty PDF: {parsed.parse_error}")
        return None

    client = _client()
    chunk_jsons: list[dict] = []

    for chunk in parsed.chunks:
        try:
            result = _extract_chunk(client, chunk, parsed.study_id, config)
            chunk_jsons.append(result)
        except Exception as exc:
            if _is_usage_limit(exc):
                raise UsageLimitReached(str(exc)) from exc
            print(f"  [WARN] chunk extraction failed ({chunk.section}): {exc}")

    if not chunk_jsons:
        print(f"  [FAIL] {parsed.study_id} — all chunk extractions failed")
        return None

    try:
        merged = _merge_chunks(client, chunk_jsons, parsed.study_id, config)
    except Exception as exc:
        if _is_usage_limit(exc):
            raise UsageLimitReached(str(exc)) from exc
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


class UsageLimitReached(RuntimeError):
    """The Anthropic account's spend limit was hit; further calls will fail."""


def _is_usage_limit(exc: BaseException) -> bool:
    if isinstance(exc, RetryError):  # tenacity wraps the last attempt's exception
        exc = exc.last_attempt.exception() or exc
    return isinstance(exc, anthropic.BadRequestError) and "usage limit" in str(exc).lower()


def extract_all(
    raw_dir: Path,
    extracted_dir: Path,
    tiers: list[str] | None = None,
    skip_existing: bool = True,
) -> dict[str, list[StudyExtraction]]:
    """Run extraction for all studies in raw_dir. Returns tier → extractions.

    With ``skip_existing`` (default), studies that already have
    extracted/<tier>/<study_id>.json are not re-extracted. Stops early with
    UsageLimitReached if the account's API usage limit is hit.
    """
    from .pdf_parser import parse_document
    from .study_docs import study_documents

    if tiers is None:
        tiers = ["tier1", "tier2", "tier3", "tier4"]

    results: dict[str, list[StudyExtraction]] = {}
    for tier in tiers:
        tier_raw = raw_dir / tier
        if not tier_raw.exists():
            continue

        extractions: list[StudyExtraction] = []
        # Manual downloads in studies/ plus documents in the scraper's scraped/<wwc_id>/
        # folders (de-duplicated); data/rejected/ is never used.
        docs = study_documents(raw_dir, tier)
        if not docs:
            print(f"  [SKIP] {tier} — no study documents")
            continue

        todo = [(sid, p) for sid, p in docs
                if not (skip_existing and (extracted_dir / tier / f"{sid}.json").exists())]
        print(f"{tier}: {len(docs)} study documents, {len(docs) - len(todo)} already "
              f"extracted, {len(todo)} to extract")
        for i, (study_id, doc_path) in enumerate(todo, 1):
            print(f"  [{tier} {i}/{len(todo)}] {study_id}", flush=True)
            parsed = parse_document(doc_path, study_id=study_id)
            extraction = extract_study(parsed, extracted_dir, tier)
            if extraction:
                extractions.append(extraction)

        results[tier] = extractions
        print(f"{tier}: extracted {len(extractions)} studies")

    return results
