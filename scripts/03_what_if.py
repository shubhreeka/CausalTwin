"""Day 3 experiment: are CausalTwin's what-if predictions right, and what does it recommend?

1. Learn the causal graph (PCMCI+) and fit the causal model on the 30-day data.
2. For several interventions, compare four answers to "how much does failure risk change?":
     ground truth (the simulator itself, run with and without the change),
     CausalTwin (counterfactual replay through the learned causal model),
     a standard ML model (regression of risk on all sensors), and
     a correlation estimate (regression of risk on the changed variable alone).
3. Ask the recommender for the smallest change that halves failure risk and check it against truth.

Run from the project root:  python scripts/03_what_if.py
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from causaltwin.discovery import discover_pcmci  # noqa: E402
from causaltwin.model import CausalModel, correlation_what_if, ml_what_if  # noqa: E402
from causaltwin.recommend import explain, recommend  # noqa: E402
from causaltwin.simulator import UNITS, failure_rate  # noqa: E402

df = pd.read_csv(os.path.join(ROOT, "data", "machine_30days.csv"))
model = CausalModel(df, discover_pcmci(df))

tests = {"humidity −10 %": {"humidity": ("scale", 0.9)},
         "load −5 %": {"load": ("scale", 0.95)},
         "load −10 %": {"load": ("scale", 0.9)},
         "pump +10 %": {"pump_speed": ("scale", 1.1)},
         "pump +20 %": {"pump_speed": ("scale", 1.2)}}
base = failure_rate()
rows = []
for name, do in tests.items():
    rows.append({"intervention": name,
                 "ground_truth": 100 * (failure_rate(do=do) - base) / base,
                 "causaltwin": model.what_if(do)["risk_change_pct"],
                 "standard_ml": ml_what_if(df, do),
                 "correlation": correlation_what_if(df, do)})
table = pd.DataFrame(rows).set_index("intervention")
print("Predicted change in failure risk (%)\n")
print(table.round(1).to_string())
mae = {m: float((table[m] - table["ground_truth"]).abs().mean()) for m in ["causaltwin", "standard_ml", "correlation"]}
print("\nMean absolute error vs ground truth (percentage points):", {k: round(v, 1) for k, v in mae.items()})

rec = recommend(model, reduce_risk_by=0.5)
print(f"\nRecommender (goal: halve failure risk). Rejected levers: {rec['rejected']}")
checked = []
for o in rec["options"]:
    do = {v: ("scale", 1 + p / 100) for v, p in o["changes_pct"].items()}
    truth = 100 * (failure_rate(do=do) - base) / base
    checked.append({**{k: o[k] for k in ["changes_pct", "cost", "risk_change_pct"]}, "ground_truth_pct": truth,
                    "explanation": explain(o, UNITS)})
    print(f"  {o['changes_pct']}  predicted {o['risk_change_pct']:+.1f} %  true {truth:+.1f} %")
    print("    " + explain(o, UNITS))

json.dump({"what_if": table.reset_index().to_dict(orient="records"), "mae_pct_points": mae,
           "recommendation": {"rejected": rec["rejected"], "options": checked}},
          open(os.path.join(ROOT, "docs", "day3_what_if.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)

# ---------- figure ----------
fig, ax = plt.subplots(figsize=(10, 4.2))
methods = [("ground_truth", "Ground truth", "#2b2f36"), ("causaltwin", "CausalTwin", "#2d8a5f"),
           ("standard_ml", "Standard ML model", "#8a8f99"), ("correlation", "Correlation", "#d0453f")]
x = np.arange(len(table))
w = 0.2
for i, (col, label, color) in enumerate(methods):
    vals = -table[col].values
    ax.bar(x + (i - 1.5) * w, vals, w, label=label, color=color)
    for xi, v in zip(x, vals):
        ax.text(xi + (i - 1.5) * w, v + 1.2, f"{round(v) + 0:.0f}", ha="center", fontsize=7, color=color)
ax.set_xticks(x, table.index)
ax.set_ylabel("predicted risk reduction (%)")
ax.set_title("What happens if we change one thing? Predictions vs the truth")
ax.legend(frameon=False, ncol=4, loc="upper left", fontsize=8)
ax.set_ylim(0, 85)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "docs", "day3_what_if.png"), dpi=160)
print("\nSaved docs/day3_what_if.png and docs/day3_what_if.json")
