"""Day 4 experiment: how much can we trust each link, and does the causal map notice when the machine changes?

Part A, confidence:
  1. Learn the graph on the 30-day factory data with and without time-of-day context, and score both.
  2. Re-learn it 30 times, each time hiding a random 20 % of the days, and count how often each link
     comes back (its confidence). Same for the VR comfort twin.
Part B, a coolant leak:
  3. Simulate 45 days; on day 30 a leak makes the pump far less effective at pushing coolant.
  4. Learn the map on the healthy first 29 days, then re-measure every link's effect size on a sliding
     3-day window and flag links whose strength shifted.
  5. Track what "pump +20 %" and "load −10 %" would do to failure risk in each window, and compare the
     recommendation before and after the leak with the simulator's ground truth.

Run from the project root:  python scripts/05_confidence_and_change.py   (about 2 minutes)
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
from causaltwin import vr_simulator as vr  # noqa: E402
from causaltwin.discovery import discover_pcmci, link_stability, score  # noqa: E402
from causaltwin.dynamic import detect_changes, rolling_effects  # noqa: E402
from causaltwin.model import CausalModel  # noqa: E402
from causaltwin.recommend import explain, recommend  # noqa: E402
from causaltwin.simulator import STEPS_PER_DAY as D, UNITS, Scenario, failure_rate, simulate, true_graph  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
out = {}

# ================= Part A: confidence =================
df = pd.read_csv(os.path.join(ROOT, "data", "machine_30days.csv"))
truth = true_graph()
true_pairs = {frozenset((c, e)) for c, e, _ in truth if c != e}

ablation = {}
for label, ctx in [("without time-of-day context", False), ("with time-of-day context", True)]:
    s = score(discover_pcmci(df, use_time_context=ctx), truth)
    ablation[label] = {k: s[k] for k in ("f1", "precision", "recall", "n_found", "false_links", "missed_links")}
    print(f"Factory graph {label}: F1 {s['f1']:.2f}, {s['n_found']} links, false: {s['false_links'] or 'none'}")
out["context_ablation"] = ablation


def confidence_rows(result, true_pairs):
    rows, seen = [], set()
    for e in result["links"]:
        k = frozenset((e["cause"], e["effect"]))
        if e["cause"] == e["effect"] or k in seen:
            continue
        seen.add(k)
        rows.append({"link": f"{e['cause']} → {e['effect']}", "confidence": e["confidence"],
                     "true": k in true_pairs, "in_final_graph": True})
    for pair, f in result["unstable_candidates"]:
        rows.append({"link": " – ".join(pair), "confidence": f, "true": frozenset(pair) in true_pairs,
                     "in_final_graph": False})
    return sorted(rows, key=lambda r: -r["confidence"])


stab = link_stability(df, n_runs=30, hide_fraction=0.2)
vr_df = pd.read_csv(os.path.join(ROOT, "data", "vr_sessions.csv"))
vr_stab = link_stability(vr_df, n_runs=30, hide_fraction=0.2, outcome=vr.OUTCOME)
vr_true = {frozenset((c, e)) for c, e, _ in vr.true_graph() if c != e}
conf = {"Factory motor": confidence_rows(stab, true_pairs), "VR comfort": confidence_rows(vr_stab, vr_true)}
out["confidence"] = conf
for name, rows in conf.items():
    print(f"\n{name}: link confidence over 30 re-runs, each hiding 20 % of the days")
    for r in rows:
        print(f"  {r['confidence']:4.0%}  {'real ' if r['true'] else 'FALSE'}  "
              f"{'' if r['in_final_graph'] else '(not in final graph) '}{r['link']}")

# ================= Part B: coolant leak =================
LEAK_DAY, DAYS, WINDOW = 30, 45, 3
leak_df, leak_events = simulate(DAYS * D, seed=0, scenario=Scenario(leak_at=LEAK_DAY * D))
leak_df.to_csv(os.path.join(ROOT, "data", "machine_leak_45days.csv"), index=False)
leak_events.to_csv(os.path.join(ROOT, "data", "events_leak_45days.csv"), index=False)

reference = discover_pcmci(leak_df.iloc[:(LEAK_DAY - 1) * D])
s = score(reference, truth)
print(f"\nReference map (healthy days 0–{LEAK_DAY - 1}): F1 {s['f1']:.2f}")
mixed = score(discover_pcmci(leak_df), truth)
print(f"One map for all {DAYS} days (healthy + leak mixed): F1 {mixed['f1']:.2f}, missed {mixed['missed_links']}")

what_ifs = {"pump +20 %": {"pump_speed": ("scale", 1.2)}, "load −10 %": {"load": ("scale", 0.9)}}
R = rolling_effects(leak_df, reference, window=WINDOW * D, step=D // 2, what_if=what_ifs)
R.to_csv(os.path.join(ROOT, "docs", "day4_rolling_effects.csv"))
changes = detect_changes(R.drop(columns=list(what_ifs)), min_change=0.3, relative=True, min_snr=4)
print("\nLinks whose strength shifted by 30 % or more:")
for c in changes:
    end_day = (c["change_window"] + WINDOW * D) / D
    print(f"  {c['link']}: {c['before']:+.3f} → {c['after']:+.3f} ({c['relative_change']:+.0%}), "
          f"first seen in the window ending on day {end_day:.1f}")

healthy, leaking = Scenario(), Scenario(leak_at=1)
truth_wi = {name: {"healthy": 100 * (failure_rate(do) / failure_rate() - 1),
                   "leak": 100 * (failure_rate(do, scenario=leaking) / failure_rate(scenario=leaking) - 1)}
            for name, do in what_ifs.items()}
before_mask = R["window_end"] <= LEAK_DAY * D
after_mask = R.index >= LEAK_DAY * D
twin_wi = {name: {"healthy": float(R.loc[before_mask, name].mean()), "leak": float(R.loc[after_mask, name].mean())}
           for name in what_ifs}
print("\nPredicted change in failure risk (%), CausalTwin vs ground truth")
for name in what_ifs:
    print(f"  {name}: before leak {twin_wi[name]['healthy']:+.1f} (truth {truth_wi[name]['healthy']:+.1f}), "
          f"after leak {twin_wi[name]['leak']:+.1f} (truth {truth_wi[name]['leak']:+.1f})")

recs = {}
for label, part, scen in [("before leak", leak_df.iloc[:LEAK_DAY * D], healthy),
                          ("after leak", leak_df.iloc[(LEAK_DAY + 1) * D:], leaking)]:
    model = CausalModel(part.reset_index(drop=True), reference)
    rec = recommend(model, reduce_risk_by=0.5)
    base = failure_rate(scenario=scen)
    opts = []
    for o in rec["options"]:
        do = {v: ("scale", 1 + p / 100) for v, p in o["changes_pct"].items()}
        opts.append({"changes_pct": o["changes_pct"], "predicted_pct": o["risk_change_pct"],
                     "true_pct": 100 * (failure_rate(do, scenario=scen) / base - 1), "text": explain(o, UNITS)})
    recs[label] = {"options": opts, "rejected": rec["rejected"]}
    print(f"\nSmallest fix to halve failure risk, {label}:")
    for o in opts:
        print(f"  {o['changes_pct']}  predicted {o['predicted_pct']:+.1f} %  true {o['true_pct']:+.1f} %")
    pump_only = [o for o in opts if list(o["changes_pct"]) == ["pump_speed"]]
    if not pump_only:
        print("  (no pump-only fix within ±30 %)")

out["leak"] = {"leak_day": LEAK_DAY, "days": DAYS, "window_days": WINDOW,
               "reference_f1": s["f1"], "single_map_f1": mixed["f1"], "single_map_missed": mixed["missed_links"],
               "changes": changes, "what_if_truth": truth_wi, "what_if_causaltwin": twin_wi,
               "recommendations": recs}
json.dump(out, open(os.path.join(ROOT, "docs", "day4.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)

# ================= figures =================
fig, axs = plt.subplots(1, 2, figsize=(13, 5.2))
for ax, (name, rows) in zip(axs, conf.items()):
    rows = rows[:14]
    y = np.arange(len(rows))[::-1]
    colors = [matplotlib.colors.to_rgba("#2d8a5f" if r["true"] else "#d0453f", 1 if r["in_final_graph"] else .4)
              for r in rows]
    ax.barh(y, [r["confidence"] for r in rows], color=colors)
    for yi, r in zip(y, rows):
        ax.text(r["confidence"] + 0.01, yi, f"{r['confidence']:.0%}", va="center", fontsize=7)
    ax.set_yticks(y, [r["link"] + ("" if r["in_final_graph"] else "  (dropped)") for r in rows], fontsize=7.5)
    ax.set_xlim(0, 1.12)
    ax.axvline(0.8, color="#8a8f99", ls=":", lw=1)
    ax.set_title(f"{name}: how often each link comes back\n(30 re-runs, each hiding 20 % of the days)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
fig.text(0.5, 0.01, "green = real causal link    red = false link    dotted line = 80 % confidence",
         ha="center", fontsize=9, color="#55595f")
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(os.path.join(ROOT, "docs", "day4_confidence.png"), dpi=160)

fig, axs = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
day = (R.index + R["window_end"]) / 2 / D
ax = axs[0]
for col, color in [("pump_speed → coolant_flow", "#d0453f"), ("coolant_flow → motor_temp", "#3b6fb6"),
                   ("load → motor_temp", "#2d8a5f"), ("ambient_temp → motor_temp", "#c98a1b")]:
    ax.plot(day, R[col], label=col, color=color, lw=2 if "pump" in col else 1.3)
ax.axvline(LEAK_DAY, color="#2b2f36", ls="--", lw=1)
for a in axs:
    a.axvspan(LEAK_DAY - WINDOW / 2, LEAK_DAY + WINDOW / 2, color="#8a8f99", alpha=0.12, lw=0)
ax.text(LEAK_DAY + 0.2, ax.get_ylim()[1] * 0.9, "coolant leak\n(grey: windows that mix before and after)", fontsize=8)
ax.set_ylabel("effect size\n(re-fitted per 3-day window)")
ax.set_title("The causal map updates itself: only the pump → coolant link weakens after the leak")
ax.legend(frameon=False, fontsize=8, ncol=2)
ax.spines[["top", "right"]].set_visible(False)
ax = axs[1]
for name, color in [("pump +20 %", "#d0453f"), ("load −10 %", "#2d8a5f")]:
    ax.plot(day, -R[name], color=color, lw=2, label=f"CausalTwin: {name}")
    ax.hlines([-truth_wi[name]["healthy"]], day.min(), LEAK_DAY, color=color, ls=":", lw=1.2)
    ax.hlines([-truth_wi[name]["leak"]], LEAK_DAY, day.max(), color=color, ls=":", lw=1.2)
ax.axvline(LEAK_DAY, color="#2b2f36", ls="--", lw=1)
ax.set_ylabel("predicted cut in\nfailure risk (%)")
ax.set_xlabel("day (centre of the 3-day window)")
ax.set_ylim(0, 75)
ax.set_title("What each lever would achieve (dotted = ground truth): after the leak, raising pump speed barely helps")
ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "docs", "day4_regime_change.png"), dpi=160)
print("\nSaved docs/day4_confidence.png, docs/day4_regime_change.png, docs/day4.json")
