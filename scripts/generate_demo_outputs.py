#!/usr/bin/env python3
"""Generate ESSA tier classification outputs from run_classifier results.

Reads the JSON files written by run_classifier.py (results/ directory),
features the XGBoost model, and writes:
  - outputs/demo_results.json   (normalised metrics for all models)
  - outputs/demo_report.html    (interactive HTML with Chart.js visuals)

Run run_classifier.py first to populate results/.

Usage:
    python scripts/generate_demo_outputs.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

RESULTS_DIR = ROOT / "results"
OUTPUT_DIR = ROOT / "outputs"

TIER_LABELS = {
    "tier1": "Tier 1 (Strong)",
    "tier2": "Tier 2 (Moderate)",
    "tier3": "Tier 3 (Promising)",
    "tier4": "No Rating",
}

_TIER_COLORS = {
    "tier1": "#2ecc71",
    "tier2": "#3498db",
    "tier3": "#e67e22",
    "tier4": "#e74c3c",
}
_MODEL_COLORS = ["#6c5ce7", "#00b894", "#fd79a8"]

MODEL_FILES = {
    "XGBoost": "xgboost.json",
    "Logistic Regression": "logistic_regression.json",
    "Random Forest": "random_forest.json",
}
FEATURED_MODEL = "Random Forest"


# ---------------------------------------------------------------------------
# Load + normalise classifier results
# ---------------------------------------------------------------------------

def _per_class_f1(report: dict, classes: list[str]) -> dict[str, float]:
    return {c: float(report.get(c, {}).get("f1-score", 0)) for c in classes}


def load_results() -> tuple[dict, list[str]]:
    """Load all model JSONs from results/. Returns (all_results, classes)."""
    all_results: dict = {}
    classes: list[str] = []

    for display_name, filename in MODEL_FILES.items():
        path = RESULTS_DIR / filename
        if not path.exists():
            print(f"  [SKIP] {filename} not found — run run_classifier.py first")
            continue

        raw = json.loads(path.read_text())
        metrics = raw["test_metrics"]

        if not classes:
            classes = metrics["class_labels"]

        all_results[display_name] = {
            "macro_f1": metrics["macro_f1"],
            "classification_report": metrics["classification_report"],
            "confusion_matrix": metrics["confusion_matrix"],
            "top_features": raw.get("top_features", []),
            "per_class_f1": _per_class_f1(metrics["classification_report"], classes),
        }
        print(f"  Loaded {display_name}: macro-F1={metrics['macro_f1']:.3f}")

    if not all_results:
        raise FileNotFoundError(
            f"No model result files found in {RESULTS_DIR}. "
            "Run `python scripts/run_classifier.py` first."
        )

    return all_results, classes


def _class_dist_from_report(report: dict, classes: list[str]) -> dict[str, int]:
    return {c: int(report.get(c, {}).get("support", 0)) for c in classes}


# ---------------------------------------------------------------------------
# HTML generation helpers
# ---------------------------------------------------------------------------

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
        style = ' style="border-top:2px solid #cbd5e0"' if avg_key == "macro avg" else ""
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


# ---------------------------------------------------------------------------
# HTML report
# ---------------------------------------------------------------------------

def build_html_report(
    all_results: dict,
    classes: list[str],
    featured: str,
) -> str:
    model_names = list(all_results.keys())
    model_colors = _MODEL_COLORS[: len(model_names)]

    feat = all_results[featured]
    report_table = _report_table_html(feat["classification_report"], classes)
    cm_html = _cm_html(feat["confusion_matrix"], classes)

    class_dist = _class_dist_from_report(feat["classification_report"], classes)
    total_test = sum(class_dist.values())

    macro_f1s = [all_results[m]["macro_f1"] for m in model_names]

    per_class_f1_vals = [feat["per_class_f1"].get(c, 0) for c in classes]
    class_display = [TIER_LABELS.get(c, c) for c in classes]

    fi = feat["top_features"][:12]
    fi_names = [x["feature"] for x in fi]
    fi_vals = [round(x["importance"], 4) for x in fi]

    prec_vals = [feat["classification_report"].get(c, {}).get("precision", 0) for c in classes]
    rec_vals = [feat["classification_report"].get(c, {}).get("recall", 0) for c in classes]

    dist_labels = [TIER_LABELS.get(k, k) for k in classes]
    dist_vals = [class_dist.get(c, 0) for c in classes]
    dist_colors = [_TIER_COLORS[c] for c in classes]

    macro_avg_prec = feat["classification_report"].get("macro avg", {}).get("precision", 0)
    accuracy = feat["classification_report"].get("accuracy", 0)

    tier_stat_cards = "".join(
        f'<div><div class="tag">{TIER_LABELS.get(c, c)}</div>'
        f'<div style="font-size:1.5rem;font-weight:700;color:{_TIER_COLORS[c]}">'
        f'{class_dist.get(c, 0)}</div>'
        f'<div style="color:#4a5568;font-size:.8rem">outcomes in test split</div></div>'
        for c in classes
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>ESSA Tier Classifier — Performance Report</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{font-family:'Segoe UI',system-ui,sans-serif;background:#ffffff;color:#1a202c;line-height:1.6}}
  .hero{{background:linear-gradient(135deg,#ebf8ff 0%,#e9d8fd 100%);padding:3rem 2rem;text-align:center;border-bottom:1px solid #e2e8f0}}
  .hero h1{{font-size:2rem;color:#1a202c;margin-bottom:.5rem}}
  .hero p{{color:#4a5568;font-size:1rem}}
  .badge{{display:inline-block;padding:.25rem .75rem;border-radius:999px;font-size:.75rem;font-weight:700;margin:.25rem}}
  .container{{max-width:1200px;margin:0 auto;padding:2rem}}
  .section{{margin-bottom:3rem}}
  .section h2{{font-size:1.25rem;font-weight:700;color:#2b6cb0;border-bottom:1px solid #e2e8f0;padding-bottom:.5rem;margin-bottom:1.5rem}}
  .grid-2{{display:grid;grid-template-columns:1fr 1fr;gap:1.5rem}}
  .grid-3{{display:grid;grid-template-columns:1fr 1fr 1fr;gap:1.5rem}}
  @media(max-width:768px){{.grid-2,.grid-3{{grid-template-columns:1fr}}}}
  .card{{background:#ffffff;border:1px solid #e2e8f0;border-radius:12px;padding:1.5rem;box-shadow:0 1px 3px rgba(0,0,0,.06)}}
  .card h3{{font-size:.85rem;color:#718096;font-weight:600;letter-spacing:.05em;text-transform:uppercase;margin-bottom:.5rem}}
  .stat-big{{font-size:2.5rem;font-weight:800;color:#2b6cb0}}
  .stat-label{{font-size:.8rem;color:#718096;margin-top:.25rem}}
  canvas{{max-height:320px}}
  .cm-table{{width:100%;border-collapse:collapse;font-size:.78rem}}
  .cm-table th,.cm-table td{{padding:.5rem .75rem;text-align:center;border:1px solid #e2e8f0}}
  .cm-table th{{background:#f7fafc;color:#4a5568;font-weight:600}}
  .tag{{display:inline-block;padding:.1rem .5rem;border-radius:4px;font-size:.72rem;font-weight:600;background:#ebf8ff;color:#2b6cb0;margin-right:.25rem}}
  .highlight-card{{border-color:#3182ce;background:#ebf8ff}}
  .footer{{text-align:center;padding:2rem;color:#718096;font-size:.8rem;border-top:1px solid #e2e8f0}}
</style>
</head>
<body>

<div class="hero">
  <h1>ESSA Tier Classifier &mdash; Performance Report</h1>
  <p>Multiclass prediction of ESSA evidence tiers from per-outcome study features (one row per WWC outcome finding)</p>
  <br>
  <span class="badge" style="background:#e9d8fd;color:#553c9a;border:1px solid #d6bcfa">Featured: {featured}</span>
  <span class="badge" style="background:#f0fff4;color:#276749;border:1px solid #9ae6b4">{total_test} outcomes &bull; test split</span>
  <span class="badge" style="background:#ebf8ff;color:#2b6cb0;border:1px solid #bee3f8">{len(model_names)} models compared</span>
</div>

<div class="container">

  <!-- KPI row -->
  <div class="section">
    <h2>Summary Metrics &mdash; {featured}</h2>
    <div class="grid-3">
      <div class="card highlight-card">
        <h3>Macro F1 Score</h3>
        <div class="stat-big">{feat["macro_f1"]:.3f}</div>
        <div class="stat-label">Average across all tiers</div>
      </div>
      <div class="card highlight-card">
        <h3>Macro Precision</h3>
        <div class="stat-big">{macro_avg_prec:.3f}</div>
        <div class="stat-label">Average across all tiers</div>
      </div>
      <div class="card highlight-card">
        <h3>Test Set Accuracy</h3>
        <div class="stat-big">{accuracy:.3f}</div>
        <div class="stat-label">Fraction correctly classified</div>
      </div>
    </div>
  </div>

  <!-- Model comparison -->
  <div class="section">
    <h2>Model Comparison &mdash; Macro F1 (Test Set)</h2>
    <div class="card">
      <canvas id="modelF1Chart" style="max-height:240px"></canvas>
    </div>
  </div>

  <!-- Per-class performance -->
  <div class="section">
    <h2>Per-Class Performance &mdash; {featured}</h2>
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
    <h2>Confusion Matrix &mdash; {featured} (Test Set)</h2>
    <div class="card">
      <p style="font-size:.8rem;color:#4a5568;margin-bottom:1rem">Rows = true tier &nbsp;|&nbsp; Columns = predicted tier &nbsp;|&nbsp; Diagonal = correct predictions</p>
      {cm_html}
    </div>
  </div>

  <!-- Feature importance -->
  <div class="section">
    <h2>Top Feature Importances &mdash; {featured}</h2>
    <div class="card">
      <canvas id="fiChart" style="max-height:400px"></canvas>
    </div>
  </div>

  <!-- Class distribution -->
  <div class="section">
    <h2>Test Set Class Distribution</h2>
    <div class="grid-2">
      <div class="card">
        <h3>Samples per Tier</h3>
        <canvas id="distChart"></canvas>
      </div>
      <div class="card" style="display:flex;flex-direction:column;gap:1rem;justify-content:center">
        {tier_stat_cards}
      </div>
    </div>
  </div>

  <!-- Classification report table -->
  <div class="section">
    <h2>Full Classification Report &mdash; {featured}</h2>
    <div class="card" style="overflow-x:auto">
      {report_table}
    </div>
  </div>

</div>

<div class="footer">
  ESSA Tier Classifier &mdash; Results from run_classifier.py &mdash; Featured model: {featured}
</div>

<script>
const darkGrid = {{ color: 'rgba(0,0,0,0.07)' }};
const darkTick = {{ color: '#4a5568' }};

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
    plugins: {{ legend: {{ labels: {{ color: '#4a5568' }} }} }},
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
      y: {{ grid: {{ display: false }}, ticks: {{ color: '#4a5568', font: {{ size: 11 }} }} }}
    }}
  }}
}});

// Class distribution donut
new Chart(document.getElementById('distChart'), {{
  type: 'doughnut',
  data: {{
    labels: {_js_array(dist_labels)},
    datasets: [{{ data: {_js_array(dist_vals)},
      backgroundColor: {_js_array(dist_colors)}, borderWidth: 2, borderColor: '#ffffff' }}]
  }},
  options: {{
    plugins: {{ legend: {{ labels: {{ color: '#4a5568', padding: 16 }} }} }}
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
    print(f"\n=== Loading results from {RESULTS_DIR} ===")
    all_results, classes = load_results()

    if FEATURED_MODEL not in all_results:
        available = list(all_results.keys())
        raise KeyError(
            f"Featured model '{FEATURED_MODEL}' not found in results. "
            f"Available: {available}"
        )

    print(f"\n=== Building report (featured: {FEATURED_MODEL}) ===")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    json_path = OUTPUT_DIR / "demo_results.json"
    json_path.write_text(json.dumps({
        "featured_model": FEATURED_MODEL,
        "class_labels": classes,
        "models": all_results,
    }, indent=2))
    print(f"Results → {json_path}")

    html = build_html_report(all_results, classes, FEATURED_MODEL)
    html_path = OUTPUT_DIR / "demo_report.html"
    html_path.write_text(html)
    print(f"Report  → {html_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
