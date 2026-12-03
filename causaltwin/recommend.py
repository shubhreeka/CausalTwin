"""Smallest-intervention recommender.

Question it answers: "What is the smallest change to the controllable variables that brings
failure risk down to the target?"

How:
1. For each controllable variable, find which direction helps (up or down) with two small probes.
   Variables whose change does not move the risk (no causal path to failure) are reported as
   "no effect" instead of being recommended. This is how the decoy (humidity) is rejected.
2. For each helpful lever, binary-search the smallest % change that reaches the target.
3. Try every pair of levers too: a little of each can be cheaper than a lot of one.
4. Rank all options by cost = sum of (% change x cost per % of that lever).

Every option comes with its predicted downstream effects and the causal path it works through,
which is the explanation shown to the engineer.
"""
from __future__ import annotations

from itertools import combinations

from causaltwin.model import CausalModel

DEFAULT_LEVERS = {"pump_speed": 1.0, "load": 1.0, "humidity": 1.0}  # cost per 1 % change


def _risk(model: CausalModel, changes: dict, window: int) -> float:
    do = {v: ("scale", 1 + pct / 100) for v, pct in changes.items() if pct}
    return float(model.replay(do, window=window)[model.outcome].mean())


def _smallest(model, fixed: dict, lever: str, sign: int, target: float, window: int, max_pct: float):
    """Smallest |% change| of `lever` (in direction sign) that, together with `fixed`, reaches target."""
    if _risk(model, {**fixed, lever: sign * max_pct}, window) > target:
        return None
    lo, hi = 0.0, max_pct
    while hi - lo > 0.25:
        mid = (lo + hi) / 2
        if _risk(model, {**fixed, lever: sign * mid}, window) <= target:
            hi = mid
        else:
            lo = mid
    return hi


def recommend(model: CausalModel, reduce_risk_by: float = 0.5, levers: dict | None = None,
              max_pct: float = 30.0, window: int | None = None) -> dict:
    """Return ranked options that cut the outcome (e.g. failure risk) by `reduce_risk_by` (0.5 = halve it).
    levers: {variable: cost per 1 % change}."""
    levers = levers or DEFAULT_LEVERS
    window = window or model.default_window()
    base = _risk(model, {}, window)
    target = base * (1 - reduce_risk_by)

    # 1. which way does each lever help?
    direction, rejected = {}, {}
    for v in levers:
        up, down = _risk(model, {v: 5}, window), _risk(model, {v: -5}, window)
        best_sign, best = (1, up) if up < down else (-1, down)
        if (base - best) / base < 0.01:
            rejected[v] = (f"no causal path to {model.outcome.replace('_', ' ')}" if not model.reaches(v)
                           else "changing it barely moves the risk")
        else:
            direction[v] = best_sign

    options = []

    def add(changes):
        risk_after = _risk(model, changes, window)
        cost = sum(abs(p) * levers[v] for v, p in changes.items())
        do = {v: ("scale", 1 + p / 100) for v, p in changes.items()}
        wi = model.what_if(do, window=window)
        options.append({"changes_pct": changes, "cost": cost, "risk_before": base, "risk_after": risk_after,
                        "risk_change_pct": 100 * (risk_after - base) / base,
                        # side effects worth mentioning: at least 5 % of that variable's normal variation
                        "downstream": {k: e["change"] for k, e in wi["effects"].items()
                                       if k not in changes and k != model.outcome
                                       and abs(e["change"]) > 0.05 * model.data[k].std()},
                        "paths": {v: [" → ".join(p) for p in model.causal_path(v)[:2]] for v in changes}})

    # 2. single levers
    for v, s in direction.items():
        pct = _smallest(model, {}, v, s, target, window, max_pct)
        if pct is not None:
            add({v: round(s * pct, 1)})

    # 3. pairs of levers
    for a, b in combinations(direction, 2):
        best = None
        for step in range(1, int(max_pct // 2) + 1):
            pa = 2.0 * step
            pb = _smallest(model, {a: direction[a] * pa}, b, direction[b], target, window, max_pct)
            if pb is None or pb < 1.0:  # a "pair" where one change is under 1 % is really a single lever
                continue
            cost = pa * levers[a] + pb * levers[b]
            if best is None or cost < best[0]:
                best = (cost, pa, pb)
        if best:
            add({a: round(direction[a] * best[1], 1), b: round(direction[b] * best[2], 1)})

    options.sort(key=lambda o: o["cost"])
    return {"baseline_risk": base, "target_risk": target, "options": options, "rejected": rejected}


def explain(option: dict, units: dict | None = None, outcome_label: str = "Failure risk",
            step_label: str = "10-minute step", as_percent: bool = True) -> str:
    """One-paragraph plain-English explanation of a recommended option."""
    units = units or {}
    parts = [f"{'raise' if p > 0 else 'lower'} {v.replace('_', ' ')} by {abs(p):.1f} %"
             for v, p in option["changes_pct"].items()]
    text = "Recommendation: " + " and ".join(parts) + ". "
    for v, paths in option["paths"].items():
        if paths:
            text += f"It works through {' and '.join(paths)}. "
    effects = [f"{k.replace('_', ' ')} {d:+.2f} {units.get(k, '')}".rstrip()
               for k, d in sorted(option["downstream"].items(), key=lambda kv: -abs(kv[1]))[:4]]
    if effects:
        text += "Expected side effects: " + ", ".join(effects) + ". "
    if as_percent:
        b, a = f"{100 * option['risk_before']:.2f} %", f"{100 * option['risk_after']:.2f} %"
        text += f"{outcome_label} falls from {b} to {a} per {step_label} ({option['risk_change_pct']:+.0f} %)."
    else:
        text += (f"{outcome_label} falls from {option['risk_before']:.3g} to {option['risk_after']:.3g} "
                 f"({option['risk_change_pct']:+.0f} %).")
    return text
