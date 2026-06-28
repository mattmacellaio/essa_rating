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
# 1. Scrape WWC (50 studies × 4 tiers = 200 total)
python scripts/run_scraper.py
# issues here: 
# 1. not downloading the right PDfs. get these manually
# 2. some studies have multiple measures included

# 2. Extract metrics from PDFs via LLM
python scripts/run_extraction.py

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

## Directory Layout

```
data/
  raw/<tier>/<study_id>/
    detail.html         # WWC detail page
    source.pdf          # or source_link.txt
    metadata.json
  extracted/<tier>/<study_id>.json    # LLM extraction output
  validated/<tier>/<study_id>.json    # judge-validated output
  validated/flagged_studies.txt       # "flag" verdict studies (included but logged)
  splits/{train,test,holdout}/
    X.parquet
    y.parquet

src/
  schema.py             # Pydantic models
  scraper.py            # WWC scraper (Steps 2.1–2.2)
  pdf_parser.py         # pdfplumber + semantic chunker
  extractor.py          # LLM extraction + merge (Step 2.3)
  validator.py          # LLM-as-judge (Step 2.4)
  feature_pipeline.py   # Feature matrix + splits (Step 2.5)
  classifier.py         # Phase 3 — multiclass classifier

prompts/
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
