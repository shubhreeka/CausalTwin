"""Day 2 experiment: can the AI rediscover the machine's cause-and-effect map from data alone?

1. Load the 30 days of sensor data from Day 1 (run scripts/01_correlation_trap.py first).
2. Learn a graph two ways: correlation baseline vs PCMCI+ causal discovery.
3. Score both against the true graph, which the methods never see.
4. Save a side-by-side figure and a JSON summary for the README.

Run from the project root:  python scripts/02_discovery.py
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from causaltwin.discovery import discover_correlation, discover_pcmci, false_neighbours, score  # noqa: E402
from causaltwin.simulator import true_graph  # noqa: E402

df = pd.read_csv(os.path.join(ROOT, "data", "machine_30days.csv"))
truth = true_graph()

methods = {"Correlation baseline (|r| > 0.3)": discover_correlation(df),
           "PCMCI+ causal discovery": discover_pcmci(df)}
summary = {}
for name, links in methods.items():
    s = score(links, truth)
    s["wrongly_linked_to_humidity"] = false_neighbours(links, truth, "humidity")
    summary[name] = s
    print(f"\n{name}")
    print(f"  links found {s['n_found']}, correct {s['correct']} of {s['n_true']} true links")
    print(f"  precision {s['precision']:.2f}  recall {s['recall']:.2f}  F1 {s['f1']:.2f}  "
          f"direction correct {s['orientation_accuracy']:.0%}")
    print(f"  wrongly linked to humidity: {s['wrongly_linked_to_humidity'] or 'none'}")
    print(f"  false links: {s['false_links']}")
    print(f"  missed links: {s['missed_links']}")

pcmci_links = [e for e in methods["PCMCI+ causal discovery"] if e["cause"] != e["effect"]]
summary["pcmci_links"] = pcmci_links
json.dump(summary, open(os.path.join(ROOT, "docs", "day2_discovery.json"), "w"), indent=2)

# ---------- figure: three graphs side by side ----------
POS = {"ambient_temp": (0, 2), "humidity": (-1.2, 0.9), "load": (2.2, 2), "pump_speed": (4.4, 2),
       "coolant_flow": (4.4, 0.6), "pressure": (5.6, 1.3), "motor_temp": (1.5, 0.3),
       "vibration": (3.0, -0.6), "bearing_wear": (4.4, -1.1), "failure_risk": (1.5, -1.3)}
LABEL = {k: k.replace("_", "\n") for k in POS}
true_pairs = {frozenset((c, e)) for c, e, _ in truth if c != e}


def draw(ax, links, title, compare=True):
    g = nx.DiGraph()
    g.add_nodes_from(POS)
    nx.draw_networkx_nodes(g, POS, ax=ax, node_size=1500, node_color=["#f6d5d3" if n == "humidity" else
                           "#ffe2b8" if n == "failure_risk" else "#e8ebf0" for n in POS], edgecolors="#55595f")
    nx.draw_networkx_labels(g, POS, LABEL, ax=ax, font_size=6.5)
    seen = set()
    for e in links:
        a, b = e["cause"], e["effect"]
        if a == b or frozenset((a, b)) in seen:
            continue
        seen.add(frozenset((a, b)))
        ok = frozenset((a, b)) in true_pairs
        color = "#2d8a5f" if (ok or not compare) else "#d0453f"
        nx.draw_networkx_edges(g, POS, [(a, b)], ax=ax, edge_color=color, width=2 if ok else 1.4,
                               arrows=True, arrowstyle="-|>" if e.get("directed", True) else "-",
                               arrowsize=13, node_size=1500,
                               style="solid" if ok or not compare else "dashed",
                               connectionstyle="arc3,rad=0.08")
    ax.set_title(title, fontsize=10)
    ax.axis("off")


truth_links = [{"cause": c, "effect": e, "directed": True} for c, e, _ in truth]
fig, axs = plt.subplots(1, 3, figsize=(15, 5))
draw(axs[0], truth_links, "Ground truth\n(hidden from the methods)", compare=False)
c, p = summary["Correlation baseline (|r| > 0.3)"], summary["PCMCI+ causal discovery"]
draw(axs[1], methods["Correlation baseline (|r| > 0.3)"],
     f"Correlation baseline\n{c['n_found']} links, {c['n_found'] - c['correct']} false  |  F1 = {c['f1']:.2f}")
draw(axs[2], methods["PCMCI+ causal discovery"],
     f"PCMCI+ causal discovery\n{p['n_found']} links, {p['n_found'] - p['correct']} false  |  F1 = {p['f1']:.2f}")
fig.text(0.5, 0.02, "green = real causal link    red dashed = false link    humidity (pink) truly affects nothing",
         ha="center", fontsize=9, color="#55595f")
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(os.path.join(ROOT, "docs", "day2_discovery.png"), dpi=160)
print("\nSaved docs/day2_discovery.png and docs/day2_discovery.json")
