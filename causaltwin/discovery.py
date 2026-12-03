"""Causal discovery: learn "what causes what" from sensor data alone.

Two methods are compared:

1. Correlation baseline (what a normal dashboard does)
   Link A -> B if A (now or 10/20 minutes earlier) is strongly correlated with B.
   Problem: correlation cannot tell a real cause from a shared cause (confounder) or a coincidence.

2. PCMCI+ (Runge, 2020), from the Tigramite library
   A causal-discovery algorithm built for time series. For every candidate link A -> B it asks:
   "Is A still related to B after I account for everything else that could explain B?"
   (a conditional-independence test, here partial correlation). If the relation disappears once
   the other variables are taken into account, the link was only a correlation and is removed.
   Example: humidity and motor temperature are correlated, but after accounting for ambient
   temperature the relation vanishes, so PCMCI+ does not link them.

Both return links in the same format, so they can be scored against the true graph.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OUTCOME = "failure_risk"


def is_probability(series: pd.Series) -> bool:
    return bool(series.min() >= 0 and series.max() <= 1)


def prepare(df: pd.DataFrame, variables: list[str] | None = None, outcome: str = OUTCOME) -> pd.DataFrame:
    """Keep the numeric variables; if the outcome is a probability, put it on the log-odds scale.

    A risk is usually a logistic (S-shaped) function of its causes; on the log-odds scale it becomes a
    straight-line relation, which is what the partial-correlation test expects.
    Works for any table of numeric time series (one row per time step).
    """
    variables = variables or [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    X = df[variables].astype(float).copy()
    if outcome in X and is_probability(X[outcome]):
        r = X[outcome].clip(1e-9, 1 - 1e-9)
        X[outcome] = np.log(r / (1 - r))
    return X.iloc[1:].reset_index(drop=True)  # first row is often a hand-set initial state


def discover_pcmci(df: pd.DataFrame, tau_max: int = 2, alpha: float = 0.01,
                   variables: list[str] | None = None, outcome: str = OUTCOME) -> list[dict]:
    """Run PCMCI+ and return the discovered links.

    Each link: {cause, effect, lag, directed, strength, p_value}
      lag      : 0 = same 10-minute step, 1 = 10 minutes later, ...
      directed : False when the data cannot decide the direction of a same-step link
      strength : partial correlation (sign = direction of the effect, size = how strong)
    """
    from tigramite import data_processing as pp
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.pcmci import PCMCI

    X = prepare(df, variables, outcome)
    names = list(X.columns)
    pcmci = PCMCI(dataframe=pp.DataFrame(X.values, var_names=names), cond_ind_test=ParCorr(), verbosity=0)
    res = pcmci.run_pcmciplus(tau_min=0, tau_max=tau_max, pc_alpha=alpha)
    G, val, pv = res["graph"], res["val_matrix"], res["p_matrix"]

    links = []
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            for tau in range(tau_max + 1):
                g = G[i, j, tau]
                if g == "":
                    continue
                if tau == 0:
                    if g == "<--":          # reported once, from the other side, as -->
                        continue
                    if g != "-->" and i > j:  # undirected same-step link: report once
                        continue
                links.append({"cause": a, "effect": b, "lag": int(tau), "directed": g == "-->",
                              "strength": float(val[i, j, tau]), "p_value": float(pv[i, j, tau])})
    return links


def discover_correlation(df: pd.DataFrame, tau_max: int = 2, threshold: float = 0.3,
                         variables: list[str] | None = None, outcome: str = OUTCOME) -> list[dict]:
    """Correlation baseline: link A -> B if corr(A[t - lag], B[t]) exceeds the threshold.

    Earlier-in-time variables are taken as the cause (lag >= 1). Same-step correlations have no
    direction (directed = False). For each pair only the strongest lag is kept.
    """
    X = prepare(df, variables, outcome)
    names = list(X.columns)
    n = len(X)
    best: dict[tuple, dict] = {}
    for a in names:
        for b in names:
            if a == b:
                continue
            for tau in range(tau_max + 1):
                if tau == 0 and a > b:
                    continue
                x, y = X[a].values[: n - tau], X[b].values[tau:]
                r = float(np.corrcoef(x, y)[0, 1])
                if abs(r) < threshold:
                    continue
                key = (a, b) if tau > 0 else tuple(sorted((a, b)))
                if key not in best or abs(r) > abs(best[key]["strength"]):
                    best[key] = {"cause": a, "effect": b, "lag": tau, "directed": tau > 0,
                                 "strength": r, "p_value": float("nan")}
    # a same-step pair that also has a lagged link in one direction is just that lagged link
    return list(best.values())


def _pairs(links, directed_only=False):
    out = set()
    for e in links:
        if e["cause"] == e["effect"]:
            continue  # self-loops (a variable remembering its own past) are trivial; not scored
        if directed_only:
            if e.get("directed", True):
                out.add((e["cause"], e["effect"]))
        else:
            out.add(frozenset((e["cause"], e["effect"])))
    return out


def score(found: list[dict], truth: list[tuple]) -> dict:
    """Compare discovered links with the true graph (self-loops ignored).

    skeleton    : is there a link between A and B at all? (direction ignored)
    orientation : of the true links that were found, how many got the right direction?
    """
    true_links = [{"cause": c, "effect": e, "lag": l, "directed": True} for c, e, l in truth]
    T, F = _pairs(true_links), _pairs(found)
    tp = len(T & F)
    precision = tp / len(F) if F else 0.0
    recall = tp / len(T) if T else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    T_dir = _pairs(true_links, directed_only=True)
    found_dir = _pairs(found, directed_only=True)
    found_true = [p for p in T_dir if frozenset(p) in F]
    oriented = sum(p in found_dir for p in found_true)

    def names(s):
        return sorted(" - ".join(sorted(p)) for p in s)

    return {"precision": precision, "recall": recall, "f1": f1,
            "n_found": len(F), "n_true": len(T), "correct": tp,
            "orientation_accuracy": oriented / len(found_true) if found_true else 0.0,
            "false_links": names(F - T), "missed_links": names(T - F)}


def false_neighbours(found: list[dict], truth: list[tuple], variable: str) -> list[str]:
    """Variables a method wrongly links to `variable` (e.g. which sensors it wrongly ties to humidity)."""
    def nbrs(links):
        return {e["effect"] if e["cause"] == variable else e["cause"]
                for e in links if variable in (e["cause"], e["effect"]) and e["cause"] != e["effect"]}
    true_links = [{"cause": c, "effect": e} for c, e, _ in truth]
    return sorted(nbrs(found) - nbrs(true_links))
