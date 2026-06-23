#!/usr/bin/env python3
"""Generate simulated ESSA tier classification outputs for demonstration.

Synthesizes realistic study data across all 4 tiers, trains all three
classifiers, and writes:
  - outputs/demo_results.json   (full metrics)
  - outputs/demo_report.html    (interactive HTML with Chart.js visuals)

No matplotlib/seaborn required.

Usage:
    python scripts/generate_demo_outputs.py [--seed 42]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelBinarizer, LabelEncoder
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

TIERS = ["Tier1", "Tier2", "Tier3", "Tier4_DoesNotMeet"]
TIER_LABELS = {
    "Tier1": "Tier 1 (Strong)",
    "Tier2": "Tier 2 (Moderate)",
    "Tier3": "Tier 3 (Promising)",
    "Tier4_DoesNotMeet": "Tier 4 (Does Not Meet)",
}
N_PER_TIER = 60
OUTPUT_DIR = ROOT / "outputs"


# ---------------------------------------------------------------------------
# Synthetic data generation
# ---------------------------------------------------------------------------

def _bernoulli(p: float, n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.binomial(1, p, n).astype(float)


def _choice(options: list, probs: list, n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.choice(options, size=n, p=probs)


def synthesize_studies(n_per_tier: int, seed: int) -> pd.DataFrame:
    """Return a DataFrame with one row per synthetic study, label in 'wwc_tier'."""
    rng = np.random.default_rng(seed)
    frames = []

    tier_params = {
        "Tier1": {
            "study_design": (["RCT", "QED", "Correlational", "Unknown"], [0.80, 0.15, 0.03, 0.02]),
            "is_well_conducted": 0.95,
            "stat_significant": 0.92,
            "p_value_mean": 0.02,
            "effect_size_mean": 0.45,
            "is_multi_site": 0.80,
            "n_mean": 1200,
            "clustering_level": (["student", "class", "school", "district", "Unknown"], [0.30, 0.35, 0.25, 0.05, 0.05]),
            "clustering_matches": 0.90,
            "outcome_standardized": 0.85,
            "positive_direction": 0.95,
            "extraction_confidence": (["high", "medium", "low"], [0.75, 0.22, 0.03]),
        },
        "Tier2": {
            "study_design": (["RCT", "QED", "Correlational", "Unknown"], [0.30, 0.60, 0.07, 0.03]),
            "is_well_conducted": 0.85,
            "stat_significant": 0.80,
            "p_value_mean": 0.04,
            "effect_size_mean": 0.28,
            "is_multi_site": 0.45,
            "n_mean": 500,
            "clustering_level": (["student", "class", "school", "district", "Unknown"], [0.25, 0.35, 0.28, 0.07, 0.05]),
            "clustering_matches": 0.78,
            "outcome_standardized": 0.70,
            "positive_direction": 0.85,
            "extraction_confidence": (["high", "medium", "low"], [0.55, 0.38, 0.07]),
        },
        "Tier3": {
            "study_design": (["RCT", "QED", "Correlational", "Unknown"], [0.10, 0.35, 0.50, 0.05]),
            "is_well_conducted": 0.60,
            "stat_significant": 0.55,
            "p_value_mean": 0.07,
            "effect_size_mean": 0.15,
            "is_multi_site": 0.25,
            "n_mean": 250,
            "clustering_level": (["student", "class", "school", "district", "Unknown"], [0.20, 0.28, 0.30, 0.12, 0.10]),
            "clustering_matches": 0.55,
            "outcome_standardized": 0.50,
            "positive_direction": 0.72,
            "extraction_confidence": (["high", "medium", "low"], [0.30, 0.50, 0.20]),
        },
        "Tier4_DoesNotMeet": {
            "study_design": (["RCT", "QED", "Correlational", "Unknown"], [0.15, 0.25, 0.40, 0.20]),
            "is_well_conducted": 0.25,
            "stat_significant": 0.20,
            "p_value_mean": 0.20,
            "effect_size_mean": 0.05,
            "is_multi_site": 0.15,
            "n_mean": 120,
            "clustering_level": (["student", "class", "school", "district", "Unknown"], [0.15, 0.20, 0.25, 0.15, 0.25]),
            "clustering_matches": 0.35,
            "outcome_standardized": 0.35,
            "positive_direction": 0.40,
            "extraction_confidence": (["high", "medium", "low"], [0.15, 0.40, 0.45]),
        },
    }

    for tier, p in tier_params.items():
        n = n_per_tier
        rows: dict = {}
        rows["wwc_tier"] = [tier] * n
        rows["study_design"] = _choice(p["study_design"][0], p["study_design"][1], n, rng)
        rows["is_well_conducted"] = _bernoulli(p["is_well_conducted"], n, rng)
        rows["stat_significant_positive_effect"] = _bernoulli(p["stat_significant"], n, rng)

        p_vals = rng.exponential(p["p_value_mean"], n).clip(0.001, 0.999)
        rows["p_value"] = np.where(rng.binomial(1, 0.85, n), p_vals, np.nan)

        es_vals = rng.normal(p["effect_size_mean"], 0.15, n)
        rows["effect_size"] = np.where(rng.binomial(1, 0.80, n), es_vals, np.nan)

        rows["is_multi_site"] = _bernoulli(p["is_multi_site"], n, rng)
        rows["student_n"] = rng.integers(
            max(20, int(p["n_mean"] * 0.3)), int(p["n_mean"] * 2.5), size=n
        ).astype(float)
        rows["clustering_level"] = _choice(p["clustering_level"][0], p["clustering_level"][1], n, rng)
        rows["clustering_matches_analysis"] = _bernoulli(p["clustering_matches"], n, rng)
        rows["primary_outcome_is_standardized"] = _bernoulli(p["outcome_standardized"], n, rng)
        rows["positive_effect_direction"] = _bernoulli(p["positive_direction"], n, rng)
        rows["extraction_confidence"] = _choice(p["extraction_confidence"][0], p["extraction_confidence"][1], n, rng)

        # Multi-hot outcome measures
        rows["outcome_state_test"] = _bernoulli(0.45, n, rng)
        rows["outcome_national_standardized_test"] = _bernoulli(0.50, n, rng)
        rows["outcome_other"] = _bernoulli(0.20, n, rng)

        frames.append(pd.DataFrame(rows))

    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Feature matrix
# ---------------------------------------------------------------------------

CATEGORICAL_COLS = ["study_design", "clustering_level", "extraction_confidence"]
BOOLEAN_COLS = [
    "is_well_conducted",
    "primary_outcome_is_standardized",
    "stat_significant_positive_effect",
    "clustering_matches_analysis",
    "is_multi_site",
    "positive_effect_direction",
]
NUMERIC_COLS = ["student_n", "effect_size", "p_value"]
OUTCOME_COLS = ["outcome_state_test", "outcome_national_standardized_test", "outcome_other"]


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = pd.DataFrame(index=df.index)

    for col in CATEGORICAL_COLS:
        dummies = pd.get_dummies(df[col], prefix=col, dummy_na=True)
        X = pd.concat([X, dummies], axis=1)

    for col in BOOLEAN_COLS:
        X[col] = df[col].fillna(-1).astype(int)

    for col in NUMERIC_COLS:
        series = pd.to_numeric(df[col], errors="coerce")
        X[col] = series.fillna(series.median() if not series.isna().all() else 0)

    for col in OUTCOME_COLS:
        X[col] = df[col].fillna(0).astype(int)

    y = df["wwc_tier"]
    return X, y


# ---------------------------------------------------------------------------
# Model training & evaluation
# ---------------------------------------------------------------------------

try:
    from xgboost import XGBClassifier
    _XGB = XGBClassifier(n_estimators=200, eval_metric="mlogloss", random_state=42, n_jobs=-1)
    _XGB_AVAILABLE = True
except Exception:
    _XGB_AVAILABLE = False

MODELS: dict = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1),
}
if _XGB_AVAILABLE:
    MODELS["XGBoost"] = _XGB


def _feature_importance(model, feature_names: list[str], top_n: int = 15) -> list[dict]:
    if hasattr(model, "feature_importances_"):
        imps = model.feature_importances_
    elif hasattr(model, "coef_"):
        imps = np.abs(model.coef_).mean(axis=0)
    else:
        return []
    pairs = sorted(zip(imps, feature_names), reverse=True)[:top_n]
    return [{"feature": name, "importance": float(imp)} for imp, name in pairs]


def run_models(X_train, y_train, X_test, y_test) -> dict:
    le = LabelEncoder()
    le.fit(y_train)
    classes = list(le.classes_)

    lb = LabelBinarizer()
    lb.fit(y_test)
    y_test_bin = lb.transform(y_test)

    results = {}
    for name, model in MODELS.items():
        print(f"  Training {name}...")
        if name == "XGBoost" and _XGB_AVAILABLE:
            model.fit(X_train, le.transform(y_train))
            y_pred = le.inverse_transform(model.predict(X_test))
            y_prob = model.predict_proba(X_test)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)

        macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        per_class_f1 = f1_score(y_test, y_pred, average=None, labels=classes, zero_division=0)
        report = classification_report(y_test, y_pred, labels=classes, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_test, y_pred, labels=classes).tolist()

        try:
            roc_auc = float(roc_auc_score(y_test_bin, y_prob, average="macro", multi_class="ovr"))
        except Exception:
            roc_auc = None

        results[name] = {
            "macro_f1": macro_f1,
            "roc_auc_macro": roc_auc,
            "per_class_f1": {cls: float(f1) for cls, f1 in zip(classes, per_class_f1)},
            "classification_report": report,
            "confusion_matrix": cm,
            "top_features": _feature_importance(model, list(X_train.columns)),
        }
        print(f"    macro-F1={macro_f1:.3f}  ROC-AUC={roc_auc:.3f}" if roc_auc else f"    macro-F1={macro_f1:.3f}")

    return results, classes


# ---------------------------------------------------------------------------
# HTML report generation
# ---------------------------------------------------------------------------

_TIER_COLORS = {
    "Tier1": "#2ecc71",
    "Tier2": "#3498db",
    "Tier3": "#e67e22",
    "Tier4_DoesNotMeet": "#e74c3c",
}
_MODEL_COLORS = ["#6c5ce7", "#00b894", "#fd79a8"]


def _js_array(values) -> str:
    return json.dumps(values)


def _report_table_html(report: dict, classes: list[str]) -> str:
    rows = ""
    for c in classes:
        r = report.get(c, {})
        rows += (
            f'<tr><td style="text-align:left"><strong>{TIER_LABELS.get(c, c)}</strong></td>'
            f'<td>{r.get("precision", 0):.3f}</td>'
            f'<td>{r.get("recall", 0):.3f}</td>'
            f'<td>{r.get("f1-score", 0):.3f}</td>'
            f'<td>{int(r.get("support", 0))}</td></tr>'
        )
    for avg_key, label in [("macro avg", "Macro avg"), ("weighted avg", "Weighted avg")]:
        r = report.get(avg_key, {})
        style = ' style="border-top:2px solid #4a5568"' if avg_key == "macro avg" else ""
        rows += (
            f'<tr{style}><td style="text-align:left"><strong>{label}</strong></td>'
            f'<td>{r.get("precision", 0):.3f}</td>'
            f'<td>{r.get("recall", 0):.3f}</td>'
            f'<td>{r.get("f1-score", 0):.3f}</td>'
            f'<td>{int(r.get("support", 0))}</td></tr>'
        )
    return f"""
<table class="cm-table">
  <thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>Support</th></tr></thead>
  <tbody>{rows}</tbody>
</table>"""


def _cm_html(cm: list[list[int]], classes: list[str]) -> str:
    max_val = max(v for row in cm for v in row) or 1
    header = "".join(f"<th>{TIER_LABELS.get(c, c)}</th>" for c in classes)
    rows = ""
    for i, row in enumerate(cm):
        cells = ""
        for j, v in enumerate(row):
            intensity = int(220 - 180 * (v / max_val))
            bg = f"rgb({intensity},{intensity},255)" if i == j else f"rgb(255,{intensity},{intensity})"
            cells += f'<td style="background:{bg};color:#111;font-weight:{"700" if i==j else "400"}">{v}</td>'
        rows += f"<tr><th>{TIER_LABELS.get(classes[i], classes[i])}</th>{cells}</tr>"
    return f"""
<table class="cm-table">
  <thead><tr><th>True \\ Pred</th>{header}</tr></thead>
  <tbody>{rows}</tbody>
</table>"""


def build_html_report(
    all_results: dict,
    classes: list[str],
    class_dist: dict,
    seed: int,
    n_per_tier: int = N_PER_TIER,
) -> str:
    model_names = list(all_results.keys())
    model_colors = _MODEL_COLORS[: len(model_names)]

    # Best model
    best_name = max(all_results, key=lambda k: all_results[k]["macro_f1"])
    best = all_results[best_name]
    report_table = _report_table_html(best["classification_report"], classes)

    # Model comparison data
    macro_f1s = [all_results[m]["macro_f1"] for m in model_names]
    roc_aucs = [all_results[m]["roc_auc_macro"] or 0 for m in model_names]

    # Per-class F1 for best model
    per_class_f1_vals = [best["per_class_f1"].get(c, 0) for c in classes]
    class_display = [TIER_LABELS.get(c, c) for c in classes]

    # Feature importance for best model (top 12)
    fi = best["top_features"][:12]
    fi_names = [x["feature"] for x in fi]
    fi_vals = [round(x["importance"], 4) for x in fi]

    # Confusion matrix HTML
    cm_html = _cm_html(best["confusion_matrix"], classes)

    # Class distribution chart data
    dist_labels = [TIER_LABELS.get(k, k) for k in classes]
    dist_vals = [class_dist.get(c, 0) for c in classes]
    dist_colors = [_TIER_COLORS[c] for c in classes]

    # Per-class precision and recall for best model
    prec_vals = [best["classification_report"].get(c, {}).get("precision", 0) for c in classes]
    rec_vals = [best["classification_report"].get(c, {}).get("recall", 0) for c in classes]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>ESSA Tier Classifier — Demo Report</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{font-family:'Segoe UI',system-ui,sans-serif;background:#0f1117;color:#e0e0e0;line-height:1.6}}
  .hero{{background:linear-gradient(135deg,#1a1a2e 0%,#16213e 50%,#0f3460 100%);padding:3rem 2rem;text-align:center}}
  .hero h1{{font-size:2rem;color:#fff;margin-bottom:.5rem}}
  .hero p{{color:#a0aec0;font-size:1rem}}
  .badge{{display:inline-block;padding:.25rem .75rem;border-radius:999px;font-size:.75rem;font-weight:700;margin:.25rem}}
  .badge-simulated{{background:#744210;color:#fbd38d}}
  .container{{max-width:1200px;margin:0 auto;padding:2rem}}
  .section{{margin-bottom:3rem}}
  .section h2{{font-size:1.25rem;font-weight:700;color:#90cdf4;border-bottom:1px solid #2d3748;padding-bottom:.5rem;margin-bottom:1.5rem}}
  .grid-2{{display:grid;grid-template-columns:1fr 1fr;gap:1.5rem}}
  .grid-3{{display:grid;grid-template-columns:1fr 1fr 1fr;gap:1.5rem}}
  @media(max-width:768px){{.grid-2,.grid-3{{grid-template-columns:1fr}}}}
  .card{{background:#1a202c;border:1px solid #2d3748;border-radius:12px;padding:1.5rem}}
  .card h3{{font-size:.85rem;color:#718096;font-weight:600;letter-spacing:.05em;text-transform:uppercase;margin-bottom:.5rem}}
  .stat-big{{font-size:2.5rem;font-weight:800;color:#63b3ed}}
  .stat-label{{font-size:.8rem;color:#718096;margin-top:.25rem}}
  canvas{{max-height:320px}}
  .cm-table{{width:100%;border-collapse:collapse;font-size:.78rem}}
  .cm-table th,.cm-table td{{padding:.5rem .75rem;text-align:center;border:1px solid #2d3748}}
  .cm-table th{{background:#2d3748;color:#a0aec0;font-weight:600}}
  .tag{{display:inline-block;padding:.1rem .5rem;border-radius:4px;font-size:.72rem;font-weight:600;background:#2d3748;color:#90cdf4;margin-right:.25rem}}
  .highlight-card{{border-color:#3182ce;background:#1a2744}}
  .footer{{text-align:center;padding:2rem;color:#4a5568;font-size:.8rem;border-top:1px solid #2d3748}}
</style>
</head>
<body>

<div class="hero">
  <h1>ESSA Tier Classifier &mdash; Performance Report</h1>
  <p>Multiclass prediction of ESSA evidence tiers from extracted study features</p>
  <br>
  <span class="badge badge-simulated">SIMULATED DATA</span>
  <span class="badge" style="background:#1a365d;color:#90cdf4">seed={seed}</span>
  <span class="badge" style="background:#1c4532;color:#9ae6b4">{sum(dist_vals)} studies &bull; {n_per_tier} per tier</span>
</div>

<div class="container">

  <!-- KPI row -->
  <div class="section">
    <h2>Summary Metrics &mdash; Best Model: {best_name}</h2>
    <div class="grid-3">
      <div class="card highlight-card">
        <h3>Macro F1 Score</h3>
        <div class="stat-big">{best["macro_f1"]:.3f}</div>
        <div class="stat-label">Average across all 4 tiers</div>
      </div>
      <div class="card highlight-card">
        <h3>ROC-AUC (macro OvR)</h3>
        <div class="stat-big">{best["roc_auc_macro"]:.3f}</div>
        <div class="stat-label">One-vs-rest multiclass</div>
      </div>
      <div class="card highlight-card">
        <h3>Test Set Accuracy</h3>
        <div class="stat-big">{best["classification_report"].get("accuracy", 0):.3f}</div>
        <div class="stat-label">Fraction correctly classified</div>
      </div>
    </div>
  </div>

  <!-- Model comparison -->
  <div class="section">
    <h2>Model Comparison</h2>
    <div class="grid-2">
      <div class="card">
        <h3>Macro F1 by Model</h3>
        <canvas id="modelF1Chart"></canvas>
      </div>
      <div class="card">
        <h3>ROC-AUC by Model</h3>
        <canvas id="modelAUCChart"></canvas>
      </div>
    </div>
  </div>

  <!-- Per-class performance -->
  <div class="section">
    <h2>Per-Class Performance &mdash; {best_name}</h2>
    <div class="grid-2">
      <div class="card">
        <h3>F1 Score by Tier</h3>
        <canvas id="classF1Chart"></canvas>
      </div>
      <div class="card">
        <h3>Precision vs Recall by Tier</h3>
        <canvas id="precRecChart"></canvas>
      </div>
    </div>
  </div>

  <!-- Confusion matrix -->
  <div class="section">
    <h2>Confusion Matrix &mdash; {best_name} (Test Set)</h2>
    <div class="card">
      <p style="font-size:.8rem;color:#718096;margin-bottom:1rem">Rows = true tier &nbsp;|&nbsp; Columns = predicted tier &nbsp;|&nbsp; Diagonal = correct predictions</p>
      {cm_html}
    </div>
  </div>

  <!-- Feature importance -->
  <div class="section">
    <h2>Top Feature Importances &mdash; {best_name}</h2>
    <div class="card">
      <canvas id="fiChart" style="max-height:400px"></canvas>
    </div>
  </div>

  <!-- Class distribution -->
  <div class="section">
    <h2>Dataset Class Distribution</h2>
    <div class="grid-2">
      <div class="card">
        <h3>Samples per Tier (Simulated)</h3>
        <canvas id="distChart"></canvas>
      </div>
      <div class="card" style="display:flex;flex-direction:column;gap:1rem;justify-content:center">
        {"".join(
            f'<div><div class="tag">{TIER_LABELS.get(c,c)}</div>'
            f'<div style="font-size:1.5rem;font-weight:700;color:{_TIER_COLORS[c]}">'
            f'{class_dist.get(c, 0)}</div>'
            f'<div style="color:#718096;font-size:.8rem">studies in test split</div></div>'
            for c in classes
        )}
      </div>
    </div>
  </div>

  <!-- Classification report table -->
  <div class="section">
    <h2>Full Classification Report &mdash; {best_name}</h2>
    <div class="card" style="overflow-x:auto">
      {report_table}
    </div>
  </div>

</div>

<div class="footer">
  ESSA Tier Classifier &mdash; Demo outputs generated from simulated data &mdash; seed={seed}
</div>

<script>
const darkGrid = {{ color: 'rgba(255,255,255,0.07)' }};
const darkTick = {{ color: '#718096' }};

// Model F1 comparison
new Chart(document.getElementById('modelF1Chart'), {{
  type: 'bar',
  data: {{
    labels: {_js_array(model_names)},
    datasets: [{{ label: 'Macro F1', data: {_js_array([round(v,3) for v in macro_f1s])},
      backgroundColor: {_js_array(model_colors)}, borderRadius: 6 }}]
  }},
  options: {{
    plugins: {{ legend: {{ display: false }} }},
    scales: {{
      y: {{ min: 0, max: 1, grid: darkGrid, ticks: darkTick }},
      x: {{ grid: {{ display: false }}, ticks: darkTick }}
    }}
  }}
}});

// Model ROC-AUC comparison
new Chart(document.getElementById('modelAUCChart'), {{
  type: 'bar',
  data: {{
    labels: {_js_array(model_names)},
    datasets: [{{ label: 'ROC-AUC', data: {_js_array([round(v,3) for v in roc_aucs])},
      backgroundColor: {_js_array(model_colors)}, borderRadius: 6 }}]
  }},
  options: {{
    plugins: {{ legend: {{ display: false }} }},
    scales: {{
      y: {{ min: 0, max: 1, grid: darkGrid, ticks: darkTick }},
      x: {{ grid: {{ display: false }}, ticks: darkTick }}
    }}
  }}
}});

// Per-class F1
new Chart(document.getElementById('classF1Chart'), {{
  type: 'bar',
  data: {{
    labels: {_js_array(class_display)},
    datasets: [{{ label: 'F1', data: {_js_array([round(v,3) for v in per_class_f1_vals])},
      backgroundColor: {_js_array([_TIER_COLORS[c] for c in classes])}, borderRadius: 6 }}]
  }},
  options: {{
    plugins: {{ legend: {{ display: false }} }},
    scales: {{
      y: {{ min: 0, max: 1, grid: darkGrid, ticks: darkTick }},
      x: {{ grid: {{ display: false }}, ticks: {{ color: '#718096', maxRotation: 15 }} }}
    }}
  }}
}});

// Precision vs Recall grouped bar
new Chart(document.getElementById('precRecChart'), {{
  type: 'bar',
  data: {{
    labels: {_js_array(class_display)},
    datasets: [
      {{ label: 'Precision', data: {_js_array([round(v,3) for v in prec_vals])},
        backgroundColor: 'rgba(99,179,237,0.8)', borderRadius: 4 }},
      {{ label: 'Recall', data: {_js_array([round(v,3) for v in rec_vals])},
        backgroundColor: 'rgba(154,230,180,0.8)', borderRadius: 4 }}
    ]
  }},
  options: {{
    plugins: {{ legend: {{ labels: {{ color: '#a0aec0' }} }} }},
    scales: {{
      y: {{ min: 0, max: 1, grid: darkGrid, ticks: darkTick }},
      x: {{ grid: {{ display: false }}, ticks: {{ color: '#718096', maxRotation: 15 }} }}
    }}
  }}
}});

// Feature importance (horizontal bar)
new Chart(document.getElementById('fiChart'), {{
  type: 'bar',
  data: {{
    labels: {_js_array(list(reversed(fi_names)))},
    datasets: [{{ label: 'Importance', data: {_js_array(list(reversed(fi_vals)))},
      backgroundColor: 'rgba(108,92,231,0.85)', borderRadius: 4 }}]
  }},
  options: {{
    indexAxis: 'y',
    plugins: {{ legend: {{ display: false }} }},
    scales: {{
      x: {{ grid: darkGrid, ticks: darkTick }},
      y: {{ grid: {{ display: false }}, ticks: {{ color: '#a0aec0', font: {{ size: 11 }} }} }}
    }}
  }}
}});

// Class distribution donut
new Chart(document.getElementById('distChart'), {{
  type: 'doughnut',
  data: {{
    labels: {_js_array(dist_labels)},
    datasets: [{{ data: {_js_array(dist_vals)},
      backgroundColor: {_js_array(dist_colors)}, borderWidth: 2, borderColor: '#1a202c' }}]
  }},
  options: {{
    plugins: {{ legend: {{ labels: {{ color: '#a0aec0', padding: 16 }} }} }}
  }}
}});
</script>
</body>
</html>"""
    return html


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-per-tier", type=int, default=N_PER_TIER)
    args = parser.parse_args()

    n_per_tier = args.n_per_tier

    print(f"\n=== Synthesizing data (seed={args.seed}, {n_per_tier} studies/tier) ===")
    df = synthesize_studies(n_per_tier, args.seed)
    X, y = build_features(df)

    print(f"Feature matrix: {X.shape[0]} rows × {X.shape[1]} features")
    print(f"Class distribution: {y.value_counts().to_dict()}")

    # Stratified 80/20 split
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=args.seed)
    train_idx, test_idx = next(sss.split(X, y))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    print("\n=== Training models ===")
    all_results, classes = run_models(X_train, y_train, X_test, y_test)

    best_name = max(all_results, key=lambda k: all_results[k]["macro_f1"])
    best_f1 = all_results[best_name]["macro_f1"]
    print(f"\n=== Best: {best_name}  macro-F1={best_f1:.3f} ===")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # JSON results
    json_path = OUTPUT_DIR / "demo_results.json"
    json_path.write_text(json.dumps({
        "seed": args.seed,
        "n_per_tier": n_per_tier,
        "n_features": X.shape[1],
        "class_labels": classes,
        "best_model": best_name,
        "models": all_results,
    }, indent=2))
    print(f"Results → {json_path}")

    # HTML report
    test_class_dist = y_test.value_counts().to_dict()
    html = build_html_report(all_results, classes, test_class_dist, args.seed, n_per_tier)
    html_path = OUTPUT_DIR / "demo_report.html"
    html_path.write_text(html)
    print(f"Report  → {html_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
