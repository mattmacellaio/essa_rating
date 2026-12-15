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

## Running the Pipeline

Run each step in order:

```bash
# 1. Scrape WWC (50 studies × 4 tiers = 200 total), including per-outcome tiers
python scripts/run_scraper.py
# single study:      python scripts/run_scraper.py --study-url https://ies.ed.gov/ncee/WWC/Study/89343 --tier tier2
# re-parse saved:    python scripts/run_scraper.py --findings-only
# check a saved page: python scripts/run_scraper.py --html page.html [--review "Practice Guide"]
# known issue: not always downloading the right PDFs; put manual PDFs in
# data/raw/<tier>/studies/<wwc_id or ERIC id>.pdf so they match findings.json

# 2. Extract metrics per outcome via LLM (abstract outcome count is checked
#    against the Findings tab; mismatches are logged and kept)
python scripts/run_extraction.py [--study-ids 89343]

# 3. Validate extractions with LLM-as-judge
python scripts/run_validation.py

# 4. Build feature matrix and splits
python scripts/run_features.py

# 5. Train and evaluate classifiers (test split only)
python scripts/run_classifier.py

# 5b. Final holdout evaluation (run once, after all tuning)
python scripts/run_classifier.py --holdout
```

All scripts accept `--tiers tier1 tier2 ...` to run on a subset of tiers.

## Per-outcome tiers

A study usually reports several outcome findings (measure × timepoint × sample),
and WWC rates each one separately. The pipeline works at that level:

1. **Scraper** parses the study page's Findings tab. Each row's ESSA tier comes
   from the icon in its "Evidence tier" cell: a `div.essa-tX` (the stylesheet
   draws it as `tiers_tierX.png`); an empty cell = no tier = `tier4`. A page
   can hold several WWC reviews of the study; the default (first) one is used. If the page
   has no Evidence tier column, every row gets the Review Details rating.
   Rows under "Show Supplemental Findings" are dropped unless
   `--include-supplemental` is passed. Output: `raw/<tier>/<study_id>/findings.json`.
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
  raw/<tier>/<study_id>/              # <tier> = WWC search tier, <study_id> = WWC id
    detail.html         # WWC detail page
    source.pdf          # or source_link.txt
    metadata.json
    findings.json       # one entry per outcome with its ESSA tier
  raw/<tier>/studies/<id>.pdf         # manually downloaded PDFs (WWC or ERIC id)
  extracted/<tier>/<study_id>_<outcome_id>.json   # <tier> = the outcome's tier
  extracted/_studies/<study_id>.json             # outcome count check per study
  validated/<tier>/<study_id>_<outcome_id>.json   # judge-validated output
  validated/flagged_studies.txt       # "flag" verdict studies (included but logged)
  splits/{train,test,holdout}/
    X.parquet
    y.parquet

src/
  schema.py             # Pydantic models
  scraper.py            # WWC scraper (Steps 2.1–2.2)
  wwc_findings.py       # Findings tab → per-outcome ESSA tiers
  pdf_parser.py         # pdfplumber + semantic chunker
  extractor.py          # LLM extraction + merge (Step 2.3)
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
