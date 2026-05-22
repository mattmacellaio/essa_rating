# ESSA Evidence Tier Rating Pipeline

## Project Context

**Source document:** `guides/FINAL-Standards-and-Proc-02-12-24.pdf`
**Goal:** Build a multi-stage LLM + ML pipeline that reads research studies and classifies them into ESSA evidence tiers.

The pipeline has two major phases:
1. **Extraction** — use an LLM to pull structured metrics from raw study text
2. **Classification** — train a multiclass ML model (Tier 1 / 2 / 3 / Does Not Meet) using extracted features as input

---

## Phase 1 — Metric Extraction

### Step 1.1 — Define tier-specific decision metrics

Before writing any extraction code, derive a complete metric schema from the source PDF. Each tier maps to a set of yes/no or numeric judgments. The table below is a starting point; expand it by reading the full PDF.

| Metric | Tier 1 | Tier 2 | Tier 3 |
|---|---|---|---|
| Study design is randomized | Required | Not required | Not required |
| Study design is quasi-experimental (QED) | Optional | Required | Optional |
| Statistical significance on primary outcome | Required | Required | Required |
| Outcome measure is standardized (state/national test) | Required | Required | Encouraged |
| Effect analyzed at correct clustering level | Required | Required | Noted |
| Multi-site sample | Required | Required | Not required |
| Sample size ≥ 350 students | Required | Required | Not required |
| Positive effect direction | Required | Required | Required |

**Design task:** Read the PDF and fill in every cell. Identify which metrics appear in more than one tier — those become shared features the extractor always populates regardless of tier.

### Step 1.2 — Design the extraction schema

Each study should produce a single JSON object. Define field names, types, and allowed values here before implementing. Example:

```json
{
  "study_id": "string",
  "source_url": "string",
  "study_design": "RCT | QED | Correlational | Unknown",
  "is_well_conducted": true,
  "outcome_measures": ["state_test", "national_standardized_test", "other"],
  "primary_outcome_is_standardized": true,
  "stat_significant_positive_effect": true,
  "clustering_level": "student | class | school | district | Unknown",
  "clustering_matches_analysis": true,
  "is_multi_site": true,
  "student_n": 412,
  "effect_size": 0.21,
  "confidence_interval": [0.05, 0.37],
  "extraction_confidence": "high | medium | low",
  "extractor_notes": "string"
}
```

`extraction_confidence` and `extractor_notes` are LLM self-assessments — prompt the model to flag when the source text is ambiguous.

### Step 1.3 — LLM extraction prompt design

The extractor runs once per study. Structure the prompt as:

1. **System message** — role: "You are a research methodologist..." + full metric definitions from the PDF
2. **User message** — full text of the study (or chunked pages if long)
3. **Output instruction** — return only valid JSON matching the schema above; if a field cannot be determined, use `null` and explain in `extractor_notes`

**Chunking strategy:** Use semantic chunking — split on section boundaries (Abstract, Methods, Results, Discussion) rather than fixed token counts. Each chunk is extracted independently; a final merge call receives all per-chunk JSONs and resolves conflicts by taking the most specific non-null value. Assume multi-call extraction for every study.

---

## Phase 2 — Training Data Collection

### Step 2.1 — Scrape the WWC search pages

**Source URLs** (filtered to studies published 2016 or later via `&publicationDate=10`):
- Tier 1: `https://ies.ed.gov/ncee/WWC/Search/Products?searchTerm=&&&&EvidenceTier=1&publicationDate=10`
- Tier 2: `https://ies.ed.gov/ncee/WWC/Search/Products?searchTerm=&&&&EvidenceTier=2&publicationDate=10`
- Tier 3: `https://ies.ed.gov/ncee/WWC/Search/Products?searchTerm=&&&&EvidenceTier=3&publicationDate=10`
- Tier 4 / Does Not Meet: `https://ies.ed.gov/ncee/WWC/Search/Products?searchTerm=&&&&EvidenceTier=4&publicationDate=10`

**Target:** 50 studies per tier = 200 studies total (4 classes).

**HTML parsing pattern:** Each result row contains an `<a href="/ncee/WWC/...">` link. Prepend `https://ies.ed.gov` to build the study detail URL.

```
Row href:   /ncee/WWC/PracticeGuide/15
Detail URL: https://ies.ed.gov/ncee/WWC/PracticeGuide/15
```

### Step 2.2 — Download study detail pages and source PDFs

At each detail URL:
- Scrape the text summary and ratings visible on the page
- Find the link to the source material PDF or external article link
- Download and store everything in a structured directory

**Directory layout:**

```
data/
  raw/
    tier1/
      study_001/
        detail.html
        source.pdf        # or source_link.txt if external
        metadata.json     # { study_id, url, wwc_tier, scraped_at }
    tier2/
    tier3/
    tier4/                # Tier 4 / Does Not Meet ESSA Standards
  extracted/
    tier1/
      study_001.json      # output of Step 1.3 extractor
    tier2/
    tier3/
    tier4/
  validated/
    tier1/
      study_001.json      # output of Step 2.3 LLM judge (final merged + validated)
    tier2/
    tier3/
    tier4/
  splits/
    train/
    test/
    holdout/
```

### Step 2.3 — Run LLM extraction on all studies

**PDF parsing:** Use `pdfplumber` for all studies. Studies are expected to be text-based PDFs; if `pdfplumber` returns empty or near-empty text, flag for manual review rather than attempting OCR.

For each downloaded study:
1. Parse the PDF with `pdfplumber`, extracting text per page
2. Segment text into semantic chunks by section heading (Abstract, Introduction, Methods, Results, Discussion, References). If no headings are detected, fall back to page-level chunks
3. Run the extraction prompt (Step 1.3) on each chunk independently
4. Run a merge call that receives all per-chunk JSONs and produces a single reconciled JSON — conflicts resolved by preferring the most specific non-null value, with ties explained in `extractor_notes`
5. Save the merged JSON to `data/extracted/<tier>/`

### Step 2.4 — LLM-as-judge validation

For each merged extraction in `data/extracted/<tier>/`, run a second LLM call to validate the first extractor's output. The judge prompt structure:

1. **System message** — role: "You are a methodological auditor..." + full metric definitions
2. **User message** — original study text (full, not chunked) + the extractor's JSON output
3. **Task** — for each field, output `"agree"`, `"disagree"`, or `"uncertain"` with a brief rationale; if disagreeing, provide the corrected value
4. **Output** — a `validation` object alongside the original fields:

```json
{
  "validation": {
    "overall_verdict": "pass | flag | fail",
    "field_verdicts": {
      "study_design": { "verdict": "agree", "note": null },
      "stat_significant_positive_effect": { "verdict": "disagree", "corrected_value": false, "note": "Results section reports p=0.12" }
    }
  }
}
```

Save the final validated JSON to `data/validated/<tier>/`. Extractions with `overall_verdict: "fail"` are excluded from training; `"flag"` entries are included but logged for spot-check review.

### Step 2.5 — Build the feature matrix and split

- Load all validated JSONs from `data/validated/`, attach the WWC tier label as the ground truth
- One-hot encode categorical fields; keep numeric fields as-is; handle `null` with imputation
- Split: 70% train / 15% test / 15% holdout (stratified by tier)
- Save splits to `data/splits/`

---

## Phase 3 — Classification Model

### Step 3.1 — Train a multiclass classifier

**Target classes:** `Tier1`, `Tier2`, `Tier3`, `Tier4_DoesNotMeet`

Recommended starting models (in order of interpretability):
1. Logistic Regression — baseline, high interpretability
2. Gradient Boosted Trees (XGBoost / LightGBM) — likely best performance
3. Random Forest — useful for feature importance analysis

Evaluation metrics: macro-F1, per-class precision/recall, confusion matrix.

### Step 3.2 — Interpret feature importance

After training, analyze which extracted metrics are most predictive. Feed this back into Step 1.2 to refine the extraction schema if important features are missing or noisy.

### Step 3.3 — Holdout evaluation

Run the final model on the holdout split only once, after all tuning is complete. Report final metrics here.

---

## Implementation Order

1. Read full PDF → finalize metric table in Step 1.1
2. Finalize extraction JSON schema (Step 1.2)
3. Build scraper for Steps 2.1–2.2 (all four tiers, `&publicationDate=10` filter applied)
4. Build semantic chunker and LLM extractor (Step 1.3 + Step 2.3)
5. Build LLM-as-judge validator (Step 2.4) and run on all extractions
6. Build feature pipeline and splits (Step 2.5)
7. Train and evaluate classifier (Phase 3)

---

## Resolved Design Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Chunking strategy | Semantic (section-boundary) chunking, always multi-call | Preserves methodological context per section; more reliable than fixed-token splits |
| DoesNotMeet class source | WWC Tier 4 (`EvidenceTier=4`) | Provides labeled negative examples from the same source distribution |
| Extraction validation | LLM-as-judge second pass | More scalable than human spot-check; judge outputs structured verdicts that can gate training data inclusion |
| PDF parsing library | `pdfplumber` | Studies are expected to be text-based; flag near-empty extractions for manual review instead of OCR |
| Publication date filter | `&publicationDate=10` (2016+) | Limits to studies under current ESSA standards; removes pre-reform studies that may reflect older evidence criteria |

## Remaining Open Questions

- **Judge model selection:** Should the LLM judge be the same model as the extractor, or a more capable model to catch extractor errors? What is the cost/accuracy tradeoff?
- **Semantic section detection:** What fallback heuristics should the chunker use when a PDF has no standard section headings (e.g., older formatted reports)?
- **Class imbalance:** If Tier 4 studies are more numerous on WWC than upper tiers, will oversampling or class weights be needed during training?
