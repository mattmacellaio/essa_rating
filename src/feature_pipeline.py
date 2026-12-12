"""Feature matrix construction and train/test/holdout splits — Step 2.5.

Loads validated per-outcome JSONs (validated/<tier>/<study_id>_<outcome_id>.json),
builds a feature DataFrame with one row per outcome, and writes stratified
splits to data/splits/{train,test,holdout}/.

Splits are grouped by study_id so that the outcomes of one study never land in
both train and test (they share design, sample and text, which would leak).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit


# ---------------------------------------------------------------------------
# Feature definitions
# ---------------------------------------------------------------------------

LABEL_COL = "wwc_tier"
GROUP_COL = "study_id"

# Categorical fields to one-hot encode
CATEGORICAL_COLS = [
    "study_design",
    "clustering_level",
    "extraction_confidence",
]

# Boolean fields — kept as 0/1
BOOLEAN_COLS = [
    "is_well_conducted",
    "primary_outcome_is_standardized",
    "stat_significant_positive_effect",
    "clustering_matches_analysis",
    "is_multi_site",
    "positive_effect_direction",
]

# Numeric fields — kept as float, missing imputed with median
NUMERIC_COLS = [
    "student_n",
    "effect_size",
    "p_value",
]

# Outcome measures produce binary columns per value
OUTCOME_MEASURE_VALS = ["state_test", "national_standardized_test", "other"]

SPLIT_RATIOS = {"train": 0.70, "test": 0.15, "holdout": 0.15}
RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _load_validated_jsons(validated_dir: Path) -> pd.DataFrame:
    """Load all validated JSONs and return a flat DataFrame with a tier label."""
    records: list[dict] = []
    for tier in ["tier1", "tier2", "tier3", "tier4"]:
        tier_dir = validated_dir / tier
        if not tier_dir.exists():
            continue
        tier_label = _tier_label(tier)
        for json_path in sorted(tier_dir.glob("*.json")):
            record = json.loads(json_path.read_text())
            record["file_name"] = json_path.name
            # Label = the folder, i.e. this outcome's own ESSA tier.
            record[LABEL_COL] = tier_label
            record.setdefault("outcome_id", None)
            if not record.get(GROUP_COL):
                record[GROUP_COL] = json_path.stem.split("_", 1)[0]
            records.append(record)

    if not records:
        raise ValueError(f"No validated JSONs found under {validated_dir}")

    return pd.DataFrame(records)


def _tier_label(tier: str) -> str:
    # Labels are the folder names (tier1..tier4); generate_demo_outputs.py keys
    # its display names and colours on these.
    if tier not in {"tier1", "tier2", "tier3", "tier4"}:
        raise ValueError(f"unknown tier folder: {tier}")
    return tier


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def build_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) where X is the feature matrix and y is the tier label."""
    X = pd.DataFrame(index=df.index)

    # One-hot encode categorical
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            dummies = pd.get_dummies(df[col], prefix=col, dummy_na=True)
            X = pd.concat([X, dummies], axis=1)

    # Boolean → 0/1, nulls → -1 (sentinel for "unknown")
    for col in BOOLEAN_COLS:
        if col in df.columns:
            X[col] = df[col].map({True: 1, False: 0}).fillna(-1).astype(int)

    # Numeric — median imputation
    for col in NUMERIC_COLS:
        if col in df.columns:
            series = pd.to_numeric(df[col], errors="coerce")
            median = series.median()
            X[col] = series.fillna(median if not np.isnan(median) else 0)

    # Outcome measures: multi-hot
    for val in OUTCOME_MEASURE_VALS:
        col_name = f"outcome_{val}"
        if "outcome_measures" in df.columns:
            X[col_name] = df["outcome_measures"].apply(
                lambda lst: int(val in lst) if isinstance(lst, list) else 0
            )

    y = df[LABEL_COL]
    return X, y


# ---------------------------------------------------------------------------
# Validation export
# ---------------------------------------------------------------------------

RAW_FEATURE_COLS = (
    ["file_name", GROUP_COL, "outcome_id", "outcome_label", "tier_source", LABEL_COL]
    + BOOLEAN_COLS
    + NUMERIC_COLS
    + CATEGORICAL_COLS
    + ["outcome_measures", "confidence_interval"]
)


def export_validation_csv(df: pd.DataFrame, out_path: Path) -> None:
    """Write study file name and all extracted features to a CSV for manual review."""
    cols = [c for c in RAW_FEATURE_COLS if c in df.columns]
    df[cols].to_csv(out_path, index=False)
    print(f"  Validation CSV written: {out_path} ({len(df)} rows, {len(cols)} columns)")


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------

def _stratified_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float,
    random_state: int,
    groups: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Single stratified split into (A, B), keeping each group on one side.

    With groups, uses one fold of StratifiedGroupKFold (n_splits ≈ 1/test_size).
    Falls back to an ungrouped stratified split when there are too few groups.
    """
    if groups is not None and groups.nunique() < len(groups):
        n_splits = max(2, round(1 / test_size))
        if groups.nunique() >= n_splits:
            sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            train_idx, test_idx = next(sgkf.split(X, y, groups))
            return X.iloc[train_idx], y.iloc[train_idx], X.iloc[test_idx], y.iloc[test_idx]
        print(f"  [WARN] only {groups.nunique()} studies; falling back to ungrouped split")
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(sss.split(X, y))
    return (
        X.iloc[train_idx],
        y.iloc[train_idx],
        X.iloc[test_idx],
        y.iloc[test_idx],
    )


def make_splits(
    validated_dir: Path,
    splits_dir: Path,
    validation_csv: Path | None = None,
) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """Build feature matrix and write stratified splits to disk.

    Returns {split_name: (X, y)}.
    """
    df = _load_validated_jsons(validated_dir)

    csv_path = validation_csv or splits_dir.parent / "features_validation.csv"
    export_validation_csv(df, csv_path)

    X, y = build_feature_matrix(df)
    groups = df[GROUP_COL].astype(str)

    # First split off holdout (15%)
    holdout_frac = SPLIT_RATIOS["holdout"]
    X_main, y_main, X_holdout, y_holdout = _stratified_split(
        X, y, holdout_frac, RANDOM_STATE, groups
    )

    # Then split remaining into train (82.35% of main ≈ 70% overall) and test
    test_of_main = SPLIT_RATIOS["test"] / (SPLIT_RATIOS["train"] + SPLIT_RATIOS["test"])
    X_train, y_train, X_test, y_test = _stratified_split(
        X_main, y_main, test_of_main, RANDOM_STATE, groups.loc[X_main.index]
    )

    splits = {
        "train": (X_train, y_train),
        "test": (X_test, y_test),
        "holdout": (X_holdout, y_holdout),
    }

    for split_name, (X_split, y_split) in splits.items():
        out_dir = splits_dir / split_name
        out_dir.mkdir(parents=True, exist_ok=True)
        X_split.to_parquet(out_dir / "X.parquet", index=True)
        y_split.to_frame(name=LABEL_COL).to_parquet(out_dir / "y.parquet", index=True)
        print(f"  {split_name}: {len(X_split)} samples | class dist: {y_split.value_counts().to_dict()}")

    return splits
