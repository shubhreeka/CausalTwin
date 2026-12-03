"""VR comfort twin: the same CausalTwin engine on a completely different system.

1. Simulate ~66 hours of VR headset telemetry (one row per minute) and save it to data/.
2. Learn the causal map (PCMCI+) and score it against the hidden true graph.
3. Compare correlation with the real effect of each setting, and CausalTwin's what-if predictions.
4. Ask for the smallest settings change that cuts sickness risk by 40 %.

Run from the project root:  python scripts/04_vr_twin.py
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from causaltwin import vr_simulator as vr  # noqa: E402
from causaltwin.discovery import discover_correlation, discover_pcmci, false_neighbours, score  # noqa: E402
from causaltwin.model import CausalModel, correlation_what_if, ml_what_if  # noqa: E402
from causaltwin.recommend import explain, recommend  # noqa: E402

O = vr.OUTCOME
df, events = vr.simulate(4000, seed=0)
df.to_csv(os.path.join(ROOT, "data", "vr_sessions.csv"), index=False)
events.to_csv(os.path.join(ROOT, "data", "vr_events.csv"), index=False)
print(f"Saved data/vr_sessions.csv: {len(df)} minutes, {len(events)} sickness reports")

truth = vr.true_graph()
links = discover_pcmci(df, outcome=O)
s_p, s_c = score(links, truth), score(discover_correlation(df, outcome=O), truth)
for name, s in [("Correlation", s_c), ("PCMCI+", s_p)]:
    print(f"{name:12s} links {s['n_found']:2d}  false {s['n_found'] - s['correct']:2d}  "
          f"recall {s['correct']}/{s['n_true']}  F1 {s['f1']:.2f}")
print("Wrongly linked to headset_temp by PCMCI+:", false_neighbours(links, truth, "headset_temp") or "none")

model = CausalModel(df, links, outcome=O)
base = vr.outcome_rate()
rows = []
for v in vr.CONTROLLABLE:
    do = {v: ("scale", 0.9)}
    rows.append({"setting": f"{v} −10 %", "correlation_with_risk": float(df[v].corr(df[O])),
                 "ground_truth": 100 * (vr.outcome_rate(do) - base) / base,
                 "causaltwin": model.what_if(do)["risk_change_pct"],
                 "standard_ml": ml_what_if(df, do, O), "correlation_estimate": correlation_what_if(df, do, O)})
print("\nChange in sickness risk (%) after lowering each setting by 10 %")
for r in rows:
    print(f"  {r['setting']:22s} corr {r['correlation_with_risk']:+.2f}  truth {r['ground_truth']:+6.1f}  "
          f"CausalTwin {r['causaltwin']:+6.1f}  ML {r['standard_ml']:+5.1f}  correlation {r['correlation_estimate']:+6.1f}")

rec = recommend(model, reduce_risk_by=0.4, levers={v: 1.0 for v in vr.CONTROLLABLE})
best = rec["options"][0]
do = {v: ("scale", 1 + p / 100) for v, p in best["changes_pct"].items()}
best_truth = 100 * (vr.outcome_rate(do) - base) / base
print(f"\nBest fix: {best['changes_pct']}  predicted {best['risk_change_pct']:+.1f} %  true {best_truth:+.1f} %")
print("  " + explain(best, vr.UNITS, "Sickness risk", "minute"))
print("  Rejected:", rec["rejected"])

json.dump({"discovery": {"pcmci": {k: s_p[k] for k in ["n_found", "correct", "n_true", "precision", "recall", "f1",
                                                       "false_links"]},
                         "correlation": {k: s_c[k] for k in ["n_found", "correct", "n_true", "precision", "recall",
                                                             "f1"]}},
           "what_if": rows, "best_fix": {**best["changes_pct"], "predicted_pct": best["risk_change_pct"],
                                         "ground_truth_pct": best_truth, "explanation": explain(best, vr.UNITS,
                                         "Sickness risk", "minute")},
           "rejected": rec["rejected"]},
          open(os.path.join(ROOT, "docs", "vr_twin.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)

# figure: correlation vs real effect
names = [vr.LABEL[v] for v in vr.CONTROLLABLE]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
corr = [abs(r["correlation_with_risk"]) for r in rows]
real = [-r["ground_truth"] for r in rows]
pred = [-r["causaltwin"] for r in rows]
axs[0].barh(names, corr, color=["#d0453f" if n == "Headset temp" else "#7a808c" for n in names])
axs[0].set_title("What correlation says\n|correlation| with sickness risk")
axs[0].set_xlim(0, 0.6)
for i, c in enumerate(corr):
    axs[0].text(c + 0.01, i, f"{c:.2f}", va="center", fontsize=8)
y = range(len(names))
axs[1].barh([i + 0.2 for i in y], real, 0.4, color="#2b2f36", label="ground truth")
axs[1].barh([i - 0.2 for i in y], pred, 0.4, color="#2d8a5f", label="CausalTwin")
axs[1].set_yticks(list(y), names)
axs[1].set_title("What actually happens\nsickness reduction after lowering it by 10 %")
axs[1].set_xlim(0, 35)
axs[1].legend(frameon=False, fontsize=8, loc="upper right")
for i, v in enumerate(real):
    axs[1].text(max(v, 0) + 0.5, i + 0.2, f"{round(v) + 0:.0f} %", va="center", fontsize=8)
for a in axs:
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "docs", "vr_twin.png"), dpi=160)
print("\nSaved docs/vr_twin.png and docs/vr_twin.json")
