# ESSA Evidence Tier Rating Pipeline

Automated pipeline that reads education research studies and classifies them into ESSA evidence tiers (Tier 1 / 2 / 3 / Does Not Meet) using LLM extraction and a trained ML classifier.

## Overview

```
Phase 1 — Extraction
  LLM reads each study → structured JSON of methodological metrics

Phase 2 — Training Data
  Scrape WWC (200 studies) → extract → LLM-judge validate → feature matrix → splits

Phase 3 — Classification
  Train Logistic Regression / Random Forest / XGBoost → evaluate → holdout
```

## Setup

1. Install Python 3.11+

```bash
brew install pyenv
pyenv install 3.11
pyenv global 3.11
```
2. Create a virtual environment
From the project root (/Users/mmacellaio/Code/essa_rating):

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```
3. Install dependencies

```bash
pip install -e .
# or
pip install -r requirements.txt

cp .env.example .env
# Set ANTHROPIC_API_KEY in .env
# had to add pip pyarrow, fastparquet
# also brew install libomp due to lacking xgboost, 32-bit Py on 64-bit system
```

Optional: override the judge model (defaults to claude-opus-4-7):
```bash
ESSA_JUDGE_MODEL=claude-sonnet-4-6
```

The scraper's document check and search agent default to claude-opus-5-5:
```bash
ESSA_SCRAPER_MODEL=claude-opus-5-5        # document check (and agent, unless overridden)
ESSA_SCRAPER_AGENT_MODEL=claude-opus-5-5  # search agent only
OPENALEX_MAILTO=you@example.org           # optional: OpenAlex "polite pool" contact
```

## Running the Pipeline

Run each step in order:

```bash
# 1. Scrape WWC (50 studies × 4 tiers = 200 total), including per-outcome tiers
python scripts/run_scraper.py
#   --study 95266 --study 95251   specific WWC study IDs
#   --no-llm                      heuristic validation only (no Claude calls)
#   --exact-only                  only the exact cited manuscript (no working-paper versions)
#   --retry-failed                re-try studies in data/rejected/
#   --reconcile-only              re-file existing folders + manual PDFs by WWC outcome
#                                 tiers (reads WWC pages only; downloads nothing)
#   --findings-only               offline: rebuild every findings.json from the saved
#                                 detail.html and re-file folders by the result
#   --include-supplemental        keep supplemental (subgroup) rows in findings.json
#   --html page.html [--review "Practice Guide"]   print one saved page's outcome tiers
# Placement comes from the outcome-level ESSA tiers on each WWC page: all rated outcomes
# share a tier -> data/raw/<tier>/; different tiers -> data/raw/mixed/. Main findings
# without an ESSA tier count as tier4; supplemental (subgroup) findings are dropped by
# default. A study page whose research study can't be obtained (e.g. the publisher
# blocks scripts) is moved to data/rejected/<wwc_id>/ and skipped on later runs. To
# recover one: put its PDF in data/raw/<tier>/studies/ and run with --retry-failed.

# 2. Extract metrics per outcome via LLM (abstract outcome count is checked
#    against the Findings tab; mismatches are logged and kept)
python scripts/run_extraction.py [--study-ids ED612630] [--force]

# 3. Validate extractions with LLM-as-judge
python scripts/run_validation.py

# 4. Build feature matrix and splits
python scripts/run_features.py

# 5. Train and evaluate classifiers (test split only)
python scripts/run_classifier.py

# 5b. Final holdout evaluation (run once, after all tuning)
python scripts/run_classifier.py --holdout
```

All scripts accept `--tiers tier1 tier2 ...` to run on a subset of tiers. For extraction
these are raw groups and include `mixed` (read by default); every later step works on
outcome tiers tier1–tier4, since each outcome is filed under its own tier.

## Per-outcome tiers

A study usually reports several outcome findings (measure × timepoint × sample),
and WWC rates each one separately. The pipeline works at that level:

1. **Scraper** parses the study page's Findings tab. A row's ESSA tier comes
   from, in order: the icon in its "Evidence tier" cell (`div.essa-tX`, drawn as
   `tiers_tierX.png`; an empty cell = no tier = `tier4`); the Standards 5.x domain
   rating in the table caption ("Tier 2 (moderate evidence)"; "Uncertain/Negative
   effects" = `tier4`); the Review Details rating. A page can hold several WWC reviews
   of the study; the most recent review with rated results is used. Rows under "Show
   Supplemental Findings" are dropped unless `--include-supplemental` is passed.
   Output: `raw/<group>/scraped/<wwc_id>/findings.json`.
2. **Extraction** counts the outcomes the abstract reports and compares that
   with the Findings count (stored as `outcome_count_check` on every record),
   then extracts metrics separately for each Findings row.
3. **Outputs** go to `extracted/<tier>/<study_id>_<outcome_id>.json`, where
   `<tier>` is the outcome's own tier. Validation and features read that
   layout, so the classifier trains on one row per outcome. Splits are grouped
   by `study_id` so a study's outcomes never straddle train and test.

## Directory Layout

```
data/
  raw/<tier>/studies/*.pdf            # manually downloaded studies (never modified)
  raw/<group>/scraped/<wwc_id>/       # group = tier1..tier4 (all rated outcomes share
                                      #   that tier) or mixed (outcomes differ)
    <ERIC-ID|wwc<id>>.pdf|.html       #   the study (copy of the manual file if matched)
    findings.json                     #   one entry per WWC outcome with its ESSA tier
    detail.html                       #   WWC review page
    metadata.json                     #   provenance, validation result, every URL tried
  raw/scrape_manifest.csv             # one row per WWC study (scraped + rejected)
  raw/outcome_ratings.json            # all studies' findings.json in one file
  rejected/<wwc_id>/                  # WWC pages whose study could not be obtained
  rejected/rejected_studies.csv       #   with reasons and URLs to download by hand
  extracted/<tier>/<study_id>_<outcome_id>.json   # <tier> = the outcome's own tier
  extracted/_studies/<study_id>.json             # outcome count check per study
  validated/<tier>/<study_id>_<outcome_id>.json   # judge-validated output
  validated/flagged_studies.txt       # "flag" verdict studies (included but logged)
  splits/{train,test,holdout}/
    X.parquet
    y.parquet

src/
  schema.py             # Pydantic models
  scraper/              # WWC scraper (Steps 2.1–2.2)
    wwc.py              #   WWC search + study page parsing
    findings.py         #   Findings tab -> per-outcome ESSA tiers; tier / mixed placement
    sources.py          #   ERIC / OpenAlex lookups, landing-page link discovery
    validate.py         #   "is this the WWC-reviewed study?" heuristics + Claude check
    resolver.py         #   deterministic source exploration
    agent.py            #   Claude tool-use agent for studies the resolver can't resolve
    pipeline.py         #   orchestration, storage, manifests
  study_docs.py         # study documents per raw group (scraped + manual)
  pdf_parser.py         # pdfplumber + semantic chunker
  extractor.py          # per-outcome LLM extraction + merge (Step 2.3)
  validator.py          # LLM-as-judge (Step 2.4)
  feature_pipeline.py   # Feature matrix + splits (Step 2.5)
  classifier.py         # Phase 3 — multiclass classifier

prompts/
  extractor_outcomes.txt   # abstract outcome count
  extractor_system.txt
  extractor_merge.txt
  judge_system.txt

results/
  logistic_regression.json
  random_forest.json
  xgboost.json
  summary.json
  holdout_results.json  # written only after --holdout flag
```

## Status of the `data/` folders (as of 2026-12-15)

The layout above is what the current code reads and writes. The `data/` folder on disk
also holds outputs from earlier, **per-study** versions of the pipeline (one extraction
per study, before outcomes were rated separately). None of `data/` except the two CSVs
at its top level is in git.

| Path | Status | What it is |
|---|---|---|
| `raw/<group>/scraped/<wwc_id>/` | **Active** | Scraper output and the input to extraction. `findings.json` is current. |
| `raw/<group>/scraped/<wwc_id>/outcomes.json` | Legacy, unused | Written by the earlier outcome parser and replaced by `findings.json`. No code reads it; safe to delete. |
| `raw/<tier>/studies/` | **Active** (input) | Hand-downloaded studies, labelled by their folder. Never moved or modified. When the scraper matches one to a WWC page, it copies the file into that page's `scraped/` folder, and extraction uses the copy. |
| `raw/scrape_manifest.csv`, `raw/outcome_ratings.json` | **Active** | Rewritten on every scraper run. |
| `rejected/` | **Active** (scraper state) | WWC pages whose study couldn't be downloaded. The scraper skips them unless you pass `--retry-failed`. `rejected_studies.csv` lists URLs to download by hand. |
| `extracted/<tier>/<study_id>.json` (incl. `extracted/mixed/`) | Legacy | Per-study Sonnet 4.6 extractions (Nov 2026), filed by the study's raw group. The per-outcome extractor ignores them. Its skip-existing check looks only at `extracted/_studies/`, so they don't block a new run. **Move them out before running `run_validation.py`**: validation reads every `*.json` in `extracted/<tier>/` and would judge them as outcome records. |
| `extracted/<tier>/<study_id>_<outcome_id>.json`, `extracted/_studies/` | **Active** (not created yet) | Per-outcome extraction output. Created on the first run of `run_extraction.py`. |
| `validated/` | Legacy | Per-study judge output from the first evaluation (Jun 2026, about 38 studies), including `validated/mixed/`. Replaced when validation runs on per-outcome extractions. |
| `splits/` | Legacy | Train/test/holdout parquet files built from the per-study `validated/` set, so one row per study. Overwritten by `run_features.py`. |
| `features_validation.csv` | Legacy (tracked) | Per-study feature matrix (`file_name` column, one row per study). Labels come from outcome-based placement. `run_features.py` overwrites it with per-outcome rows (`study_id`, `outcome_id`). |
| `features_validationtier1-3.csv` | Legacy snapshot (tracked) | Features from the June run on tier1–3 only, kept to compare against the run that included tier4. No script writes it. |
| `extracted55/` | Legacy, finished | Per-study Sonnet 4.6 vs 5.5 comparison (9 studies; see `summary.md`). Kept as a record. The current `compare_models.py` doesn't write here. |
| `extracted55_outcomes/` | **Active** (not created yet) | Output of the per-outcome `compare_models.py`. It needs a per-outcome Sonnet 4.6 baseline in `extracted/_studies/` first. |

To start from a clean per-outcome evaluation:

1. Move `extracted/`, `validated/` and `splits/` aside, e.g. to `data/legacy_per_study/`.
2. Run extraction, validation and features again.

## Models

| Model | Use |
|---|---|
| Logistic Regression | Interpretable baseline |
| Random Forest | Feature importance analysis |
| XGBoost | Expected best performance |

Evaluation: macro-F1, per-class precision/recall, confusion matrix.

## Open Questions (from guide)

- **Judge model**: Same as extractor vs. more capable? See `ESSA_JUDGE_MODEL` env var.
- **Semantic section detection**: Fallback to page-level chunks when no headings found (implemented).
- **Class imbalance**: If Tier 4 is over-represented, enable `class_weight="balanced"` (already set) or add SMOTE.
