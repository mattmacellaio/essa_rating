"""Multiclass ESSA tier classifier — Phase 3.

Trains Logistic Regression, Random Forest, and XGBoost on the train split,
evaluates on the test split, reports macro-F1 and per-class metrics, and
runs the winning model on the holdout split exactly once.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from .feature_pipeline import LABEL_COL

MODELS: dict[str, Any] = {
    "logistic_regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    ),
    "random_forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ),
    "xgboost": XGBClassifier(
        n_estimators=200,
        use_label_encoder=False,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    ),
}


# ---------------------------------------------------------------------------
# Load splits
# ---------------------------------------------------------------------------

def _load_split(splits_dir: Path, name: str) -> tuple[pd.DataFrame, pd.Series]:
    split_dir = splits_dir / name
    X = pd.read_parquet(split_dir / "X.parquet")
    y = pd.read_parquet(split_dir / "y.parquet")[LABEL_COL]
    return X, y


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def _evaluate(model, X: pd.DataFrame, y: pd.Series, le: LabelEncoder, split_name: str) -> dict:
    y_pred = le.inverse_transform(model.predict(X))
    y_true = y.values

    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=le.classes_).tolist()

    print(f"\n  [{split_name}] macro-F1: {macro_f1:.4f}")
    print(classification_report(y_true, y_pred, zero_division=0))

    return {
        "split": split_name,
        "macro_f1": macro_f1,
        "classification_report": report,
        "confusion_matrix": cm,
        "class_labels": list(le.classes_),
    }


# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------

def _feature_importance(model, feature_names: list[str], top_n: int = 20) -> list[dict]:
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_).mean(axis=0)
    else:
        return []

    pairs = sorted(zip(importances, feature_names), reverse=True)[:top_n]
    return [{"feature": name, "importance": float(imp)} for imp, name in pairs]


# ---------------------------------------------------------------------------
# Training pipeline
# ---------------------------------------------------------------------------

def train_and_evaluate(
    splits_dir: Path,
    results_dir: Path,
    run_holdout: bool = False,
) -> dict:
    """Train all models on train split, evaluate on test split.

    If run_holdout=True, also evaluates the best model on the holdout split.
    Writes per-model result JSON to results_dir.
    Returns a summary dict with the best model name and its test macro-F1.
    """
    results_dir.mkdir(parents=True, exist_ok=True)

    X_train, y_train = _load_split(splits_dir, "train")
    X_test, y_test = _load_split(splits_dir, "test")

    # Encode labels to integers for XGBoost
    le = LabelEncoder()
    le.fit(y_train)
    y_train_enc = le.transform(y_train)

    best_model_name: str = ""
    best_f1: float = -1.0
    best_model = None

    for model_name, model in MODELS.items():
        print(f"\n=== Training {model_name} ===")

        if model_name == "xgboost":
            model.fit(X_train, y_train_enc)
        else:
            model.fit(X_train, y_train)

        if model_name == "xgboost":
            # Decode predictions back to string labels for consistent evaluation
            class EvalWrapper:
                def __init__(self, m, enc):
                    self._m = m
                    self._enc = enc

                def predict(self, X):
                    return self._enc.transform(self._m.predict(X))

                def __getattr__(self, item):
                    return getattr(self._m, item)

            wrapped = EvalWrapper(model, le)
        else:
            # Wrap so _evaluate always gets string-label predictions
            class PassthroughWrapper:
                def __init__(self, m):
                    self._m = m

                def predict(self, X):
                    return le.transform(self._m.predict(X))

                def __getattr__(self, item):
                    return getattr(self._m, item)

            wrapped = PassthroughWrapper(model)

        test_metrics = _evaluate(wrapped, X_test, y_test, le, "test")
        importance = _feature_importance(model, list(X_train.columns))

        result = {
            "model": model_name,
            "test_metrics": test_metrics,
            "top_features": importance,
        }
        (results_dir / f"{model_name}.json").write_text(json.dumps(result, indent=2))

        if test_metrics["macro_f1"] > best_f1:
            best_f1 = test_metrics["macro_f1"]
            best_model_name = model_name
            best_model = wrapped

    print(f"\n=== Best model on test: {best_model_name} (macro-F1={best_f1:.4f}) ===")

    summary: dict = {"best_model": best_model_name, "best_test_macro_f1": best_f1}

    if run_holdout and best_model is not None:
        print("\n=== Holdout evaluation (final) ===")
        X_holdout, y_holdout = _load_split(splits_dir, "holdout")
        holdout_metrics = _evaluate(best_model, X_holdout, y_holdout, le, "holdout")
        summary["holdout_metrics"] = holdout_metrics
        (results_dir / "holdout_results.json").write_text(
            json.dumps({"model": best_model_name, **holdout_metrics}, indent=2)
        )

    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
