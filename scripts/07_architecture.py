"""Draw the system architecture diagram: docs/architecture.png

Run from the project root:  python scripts/07_architecture.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INK, MUTED, LINE = "#22262c", "#5b616b", "#9aa0a8"
FILL = {"data": "#e8f0fb", "prep": "#eef0f3", "disc": "#e6f4ec", "reason": "#fdf1e2", "out": "#f3e9fa",
        "truth": "#ffffff"}
EDGE = {"data": "#3b6fb6", "prep": "#7a808a", "disc": "#2d8a5f", "reason": "#c98a1b", "out": "#7b4bb0",
        "truth": "#d0453f"}

fig, ax = plt.subplots(figsize=(16, 9.4))
ax.set_xlim(0, 100)
ax.set_ylim(0, 59)
ax.axis("off")


def box(x, y, w, h, kind, title, body="", dashed=False, title_size=10.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.9",
                                fc=FILL[kind], ec=EDGE[kind], lw=1.6, ls="--" if dashed else "-"))
    ax.text(x + 0.8, y + h - 0.9, title, ha="left", va="top", fontsize=title_size, weight="bold", color=INK)
    if body:
        ax.text(x + 0.8, y + h - 3.0, body, ha="left", va="top", fontsize=8.3, color=MUTED, linespacing=1.35)
    return (x, y, w, h)


def arrow(p, q, color=LINE, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, lw=1.5, color=color, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))


def right(b, f=0.5):
    return (b[0] + b[2] + 0.25, b[1] + b[3] * f)


def left(b, f=0.5):
    return (b[0] - 0.25, b[1] + b[3] * f)


# column headings
for x, label in [(1, "1 · DATA"), (21.5, "2 · PREPARE"), (39.5, "3 · DISCOVER CAUSES"),
                 (61, "4 · REASON"), (83, "5 · EXPLAIN")]:
    ax.text(x, 56.8, label, fontsize=11, weight="bold", color=MUTED)
ax.text(50, 58.6, "CausalTwin: system architecture", ha="center", va="center", fontsize=15, weight="bold",
        color=INK)

# 1. data
vr = box(1, 43, 17, 10.5, "data", "VR comfort twin",
         "headset telemetry, 1 row / minute\nscene motion, FOV, graphics,\nlatency, vection → sickness risk\n"
         "decoy: headset temperature")
fac = box(1, 30, 17, 10.5, "data", "Factory motor twin",
          "10 sensors, 1 row / 10 min\npump, coolant, load, vibration\n→ failure risk; decoy: humidity\n"
          "optional coolant-leak scenario")
csv = box(1, 20, 17, 7.5, "data", "Your own data (CSV)",
          "any numeric sensors + outcome;\nyou pick the levers you control")
truth = box(1, 4.5, 17, 11.5, "truth", "Hidden ground truth",
            "each simulator is a structural\ncausal model with a known graph,\nused ONLY to score the AI,\n"
            "never shown to it", dashed=True)

# 2. prepare
prep = box(21.5, 27, 15, 20, "prep", "Prepare the data",
           "keep numeric columns\n\nadd time-of-day context\n(sin / cos of the hour) so the\n"
           "daily rhythm that drives many\nsensors is not mistaken\nfor cause and effect\n\n"
           "mark missing / hidden rows")

# 3. discover
disc = box(39.5, 27, 18.5, 20, "disc", "PCMCI+ causal discovery",
           "conditional-independence tests\n(partial correlation, α = 0.01,\ndelays up to 2 steps)\n\n"
           "stage 1: sensor-to-sensor graph\nstage 2: parents of the outcome\n(outcome treated as a sink)\n\n"
           "guard: drops links that only\nfit floating-point rounding")
cmap = box(39.5, 13, 18.5, 10, "disc", "Learned causal map",
           "directed, time-lagged links with\nstrength and delay, e.g.\npump → coolant → motor temp")

# 4. reason
conf = box(61, 46, 19, 7.5, "reason", "Link confidence",
           "re-learn the map 30 times, each\nhiding 20 % of the days")
model = box(61, 33.5, 19, 10, "reason", "Causal model + what-if",
            "one equation per variable, fitted\non its discovered causes only;\n"
            "counterfactual replay (abduction,\naction, prediction)")
fix = box(61, 22.5, 19, 8.5, "reason", "Smallest-fix search",
          "single levers and pairs, cost-\nweighted; rejects levers with no\ncausal path to the outcome")
mon = box(61, 9.5, 19, 10.5, "reason", "Change monitor",
          "reference map on a healthy period;\neffect sizes re-fitted per sliding\nwindow; alarm if a link moves\n"
          "≥ 30 % and ≥ 4× its normal noise")

# 5. explain
diag = box(83, 37, 16, 16.5, "out", "One-screen diagnosis",
           "1. what really drives it\n\n2. the red herring: strongly\n    correlated, but no causal\n"
           "    path to the outcome\n\n3. smallest fix for a 40 % cut,\n    and the path it works\n    through")
dash = box(83, 9.5, 16, 24.5, "out", "Streamlit dashboard",
           "twin switch: VR · factory · CSV\n\n1 · data and events\n2 · causal map + confidence\n"
           "3 · what-if simulator\n4 · smallest fix\n5 · change monitor\n\n"
           "live: causal-twin-ai.\n          streamlit.app")

# validation strip
ax.add_patch(FancyBboxPatch((21.5, 1.0), 77.5, 6.2, boxstyle="round,pad=0.25,rounding_size=0.9",
                            fc="#fff5f4", ec=EDGE["truth"], lw=1.3, ls="--"))
ax.text(22.3, 5.6, "Validation against the hidden truth", fontsize=10.5, weight="bold", color=INK, va="top")
ax.text(22.3, 3.6, "causal map F1: factory 1.00, VR 0.96 (a correlation map: 0.62, 0.45)   ·   what-if predictions "
        "within 2 points of the true effect\n"
        "coolant leak caught on day 30.5, on the pump → coolant link only, with no "
        "false alarms on healthy data   ·   23 automated tests", fontsize=8.6, color=MUTED, va="top",
        linespacing=1.4)

# arrows: data → prepare
for b in (vr, fac, csv):
    arrow(right(b), left(prep, 0.5), color=EDGE["data"])
arrow(right(prep), left(disc), color=EDGE["prep"])
arrow((48.75, 26.6), (48.75, 23.4), color=EDGE["disc"])
# causal map → reasoning
for b, f in [(conf, 0.5), (model, 0.5), (mon, 0.6)]:
    arrow(right(cmap, 0.8 if b is not mon else 0.3), left(b, f), color=EDGE["disc"])
arrow((70.5, 33.1), (70.5, 31.4), color=EDGE["reason"])          # model → smallest fix
# reasoning → explain
arrow(right(model, 0.6), left(diag, 0.4), color=EDGE["reason"])
arrow(right(fix, 0.6), left(diag, 0.1), color=EDGE["reason"])
arrow(right(conf), left(diag, 0.8), color=EDGE["reason"])
arrow(right(mon), left(dash, 0.25), color=EDGE["reason"])
arrow((91, 36.6), (91, 34.4), color=EDGE["out"])                  # diagnosis sits on top of the dashboard
# truth → validation (scoring only)
arrow(right(truth, 0.35), (21.3, 4.1), color=EDGE["truth"], ls="--")
arrow((48.75, 12.6), (48.75, 7.6), color=EDGE["truth"], ls="--")

fig.savefig(os.path.join(ROOT, "docs", "architecture.png"), dpi=160, bbox_inches="tight", facecolor="white")
print("Saved docs/architecture.png")
