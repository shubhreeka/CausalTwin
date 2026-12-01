"""Day 1 experiment: why correlation is not enough.

1. Run the simulated machine for 30 days.
2. Rank sensors by how strongly they CORRELATE with failure risk (what a typical dashboard shows).
3. Ask the simulator what really happens if we INTERVENE on each controllable variable
   (do-operation), using identical random seeds with and without the intervention.
4. Save a figure and a JSON summary for the README.

Run from the project root:  python scripts/01_correlation_trap.py
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from causaltwin.simulator import SENSORS, failure_rate, simulate  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)

df, events = simulate(4320, seed=0)
df.to_csv(os.path.join(ROOT, "data", "machine_30days.csv"), index=False)
events.to_csv(os.path.join(ROOT, "data", "events_30days.csv"), index=False)

corr = {s: float(np.corrcoef(df[s], df["failure_risk"])[0, 1]) for s in SENSORS}
print("Correlation with failure risk (what a normal dashboard shows):")
for s, c in sorted(corr.items(), key=lambda kv: -abs(kv[1])):
    print(f"  {s:14s} {c:+.2f}")

# the same "size" of change for each controllable variable: 10 % in the helpful direction
tests = {"humidity -10 %": {"humidity": ("scale", 0.9)},
         "load -10 %": {"load": ("scale", 0.9)},
         "pump_speed +10 %": {"pump_speed": ("scale", 1.1)}}
base = failure_rate()
print(f"\nGround truth (simulated interventions). Baseline risk per step: {base:.4f}")
effects = {}
for name, do in tests.items():
    r = failure_rate(do=do)
    effects[name] = 100 * (r - base) / base
    print(f"  {name:18s} risk {r:.4f}  ({effects[name]:+.1f} %)")

json.dump({"correlation_with_risk": corr, "baseline_risk": base, "intervention_effect_pct": effects},
          open(os.path.join(ROOT, "docs", "day1_correlation_trap.json"), "w"), indent=2)

plt.rcParams.update({"font.size": 10})
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
items = sorted(corr.items(), key=lambda kv: abs(kv[1]))
axs[0].barh([k for k, _ in items], [abs(v) for _, v in items],
            color=["#d0453f" if k == "humidity" else "#7a808c" for k, _ in items])
axs[0].set_title("What correlation says\n|correlation| with failure risk")
names = list(effects)
axs[1].barh(names, [-effects[n] for n in names],
            color=["#d0453f" if n.startswith("humidity") else "#1a9e77" for n in names])
axs[1].set_title("What actually happens\nrisk reduction after a 10 % change")
for i, n in enumerate(names):
    axs[1].text(max(-effects[n], 0) + 1, i, f"{round(-effects[n]) + 0:.0f} %", va="center")
axs[1].set_xlim(0, 110)
for i, (k, v) in enumerate(items):
    axs[0].text(abs(v) + 0.01, i, f"{abs(v):.2f}", va="center", fontsize=8)
axs[0].set_xlim(0, 0.8)
for a in axs:
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "docs", "day1_correlation_trap.png"), dpi=160)
print("\nSaved docs/day1_correlation_trap.png")
