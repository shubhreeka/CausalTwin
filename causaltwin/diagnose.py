"""One-screen diagnosis: the answer a judge, engineer or operator wants before any chart.

    1. What really drives the outcome?   the outcome's direct causes in the learned causal map, and which of
                                         the controllable levers have a causal path to it.
    2. What is the red herring?          the variable most correlated with the outcome that has NO causal
                                         path to it. A normal dashboard would blame it; changing it does nothing.
    3. What is the smallest fix?         the cheapest intervention that cuts the outcome by `goal`
                                         (from recommend.py, all levers costing the same).

Everything here is read off the causal model, so it is only as good as the map: check tab 2 for its accuracy.
"""
from __future__ import annotations

import pandas as pd

from causaltwin.model import CausalModel
from causaltwin.recommend import recommend


def diagnose(model: CausalModel, df: pd.DataFrame, variables: list[str], levers: list[str],
             goal: float = 0.4) -> dict:
    outcome = model.outcome

    # 1. direct causes, strongest first (a cause found at several delays keeps its strongest link)
    direct = {}
    for e in model.links:
        if e["effect"] == outcome and e["cause"] != outcome:
            if e["cause"] not in direct or abs(e["strength"]) > abs(direct[e["cause"]]["strength"]):
                direct[e["cause"]] = {"variable": e["cause"], "strength": float(e["strength"]), "lag": int(e["lag"])}
    direct = sorted(direct.values(), key=lambda d: -abs(d["strength"]))
    controllable = [v for v in levers if model.reaches(v)]

    # 2. the red herring: strongly correlated, but no causal path
    others = [v for v in variables if v != outcome]
    corr = df[others].corrwith(df[outcome]).dropna()
    ranked = list(corr.abs().sort_values(ascending=False).index)
    no_path = [v for v in ranked if not model.reaches(v)]
    decoy = None
    if no_path and abs(corr[no_path[0]]) >= 0.1:
        v = no_path[0]
        decoy = {"variable": v, "r": float(corr[v]), "rank": ranked.index(v) + 1, "n": len(ranked),
                 "is_lever": v in levers}

    # 3. smallest fix
    fix, rejected = None, {}
    if levers:
        rec = recommend(model, reduce_risk_by=goal, levers={v: 1.0 for v in levers})
        rejected = rec["rejected"]
        if rec["options"]:
            o = rec["options"][0]
            fix = {"changes_pct": {k: float(p) for k, p in o["changes_pct"].items()},
                   "risk_before": float(o["risk_before"]), "risk_after": float(o["risk_after"]),
                   "risk_change_pct": float(o["risk_change_pct"]), "paths": o["paths"]}
    return {"goal": goal, "direct_causes": direct, "controllable": controllable, "decoy": decoy,
            "fix": fix, "rejected": rejected}
