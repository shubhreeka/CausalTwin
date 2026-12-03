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


CONTEXT = ["hour_sin", "hour_cos"]
_MISSING = -9.87654321e300   # marks hidden rows for Tigramite (any value that never occurs in real data)


def time_context(df: pd.DataFrame) -> pd.DataFrame | None:
    """Time-of-day context variables from the `timestamp` column (None if there is no timestamp).

    Why: load follows the shift schedule and ambient temperature follows the sun, so both rise and fall with
    the hour of the day. "Time of day" is a common cause of both. It is not a sensor, but it IS observed:
    it is in the timestamp. Giving it to the algorithm as context lets it explain that shared rhythm away
    instead of inventing a link between load and ambient temperature. The hour goes round a circle
    (23:50 is next to 00:00), so it is encoded as a point on a circle: sin and cos of the angle.
    Rows are aligned with `prepare` (which drops the first row).
    """
    if "timestamp" not in df:
        return None
    ts = pd.to_datetime(df["timestamp"]).iloc[1:].reset_index(drop=True)
    angle = 2 * np.pi * (ts.dt.hour + ts.dt.minute / 60) / 24
    return pd.DataFrame({"hour_sin": np.sin(angle), "hour_cos": np.cos(angle)})


def _run_pcmciplus(X: pd.DataFrame, hidden: np.ndarray | None, tau_max: int, alpha: float, assumptions: dict):
    from tigramite import data_processing as pp
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.pcmci import PCMCI

    values = X.values.copy()
    if hidden is not None:
        values[hidden] = _MISSING   # Tigramite skips every test sample whose time window touches a hidden row
    frame = pp.DataFrame(values, var_names=list(X.columns),
                         missing_flag=_MISSING if hidden is not None else None)
    pcmci = PCMCI(dataframe=frame, cond_ind_test=ParCorr(), verbosity=0)
    return pcmci.run_pcmciplus(tau_min=0, tau_max=tau_max, pc_alpha=alpha, link_assumptions=assumptions)


def _assumptions(names: list[str], tau_max: int, targets: list[str], context: list[str],
                 sources: list[str] | None = None, sink: bool = False) -> dict:
    """Background knowledge for Tigramite, as allowed links into each variable.

    '-?>' : the link may exist and, if it does, points forward in time / into the target
    'o?o' : a same-step link may exist, direction to be learned from the data
    Context variables (time of day) can cause sensors but nothing causes them.
    sink=True: the target is an outcome; every link into it may exist, but it causes nothing.
    """
    idx = {v: k for k, v in enumerate(names)}
    sources = sources if sources is not None else names
    out = {idx[v]: {} for v in names}
    for t in targets:
        j = idx[t]
        for s in sources:
            i = idx[s]
            if s in context:
                out[j][(i, 0)] = "-?>"
                continue
            for tau in range(tau_max + 1):
                if i == j and tau == 0:
                    continue
                if tau == 0:
                    out[j][(i, 0)] = "-?>" if sink else "o?o"
                else:
                    out[j][(i, -tau)] = "-?>"
    return out


def _links_from(res: dict, names: list[str], tau_max: int, skip: set) -> list[dict]:
    G, val, pv = res["graph"], res["val_matrix"], res["p_matrix"]
    links = []
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if a in skip or b in skip:
                continue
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


def _discover(X: pd.DataFrame, ctx: pd.DataFrame | None, outcome: str | None, tau_max: int, alpha: float,
              hidden: np.ndarray | None = None) -> list[dict]:
    """Two-stage PCMCI+ on prepared data (see `discover_pcmci`)."""
    context = list(ctx.columns) if ctx is not None else []
    full = pd.concat([X, ctx], axis=1) if ctx is not None else X
    names = list(full.columns)
    has_outcome = outcome is not None and outcome in X.columns
    sensors = [c for c in X.columns if c != outcome] if has_outcome else list(X.columns)

    # Stage 1: how the sensors drive each other (outcome left out)
    stage1 = full[sensors + context]
    res = _run_pcmciplus(stage1, hidden, tau_max, alpha,
                         _assumptions(list(stage1.columns), tau_max, sensors, context))
    links = _links_from(res, list(stage1.columns), tau_max, set(context))

    # Stage 2: which sensors directly drive the outcome (the outcome is a sink: it causes nothing)
    if has_outcome:
        res = _run_pcmciplus(full, hidden, tau_max, alpha,
                             _assumptions(names, tau_max, [outcome], context, sink=True))
        into = [e for e in _links_from(res, names, tau_max, set(context)) if e["effect"] == outcome]
        links += _drop_rounding_links(X, outcome, into, hidden)
    return links


def _drop_rounding_links(X: pd.DataFrame, outcome: str, into: list[dict], hidden: np.ndarray | None) -> list[dict]:
    """If the outcome's same-step causes explain it completely (R^2 > 0.999999), keep only those.

    In the simulator, failure risk is an exact formula of motor temperature and vibration. Then there is
    no variation left for any other variable to explain: what remains is floating-point rounding noise
    (size ~1e-13), and with 4,000+ rows even that noise can pass a significance test. A link "found" in
    rounding noise is not a cause, so it is removed. With a real, noisy outcome this check does nothing.
    """
    now = [e["cause"] for e in into if e["lag"] == 0 and e["cause"] != outcome]
    if not now:
        return into
    rows = ~hidden if hidden is not None else np.ones(len(X), bool)
    A = np.c_[np.ones(rows.sum()), X.loc[rows, now].values]
    y = X.loc[rows, outcome].values
    resid = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    if resid.var() > 1e-6 * y.var():
        return into
    return [e for e in into if e["lag"] == 0 and e["cause"] in now]


def discover_pcmci(df: pd.DataFrame, tau_max: int = 2, alpha: float = 0.01,
                   variables: list[str] | None = None, outcome: str = OUTCOME,
                   use_time_context: bool = True) -> list[dict]:
    """Run PCMCI+ and return the discovered links.

    Two stages, because of one trap found on Day 4:
      The outcome (failure risk) is an exact formula of its direct causes (motor temperature and
      vibration). If the algorithm ever conditions on the outcome together with one of them, the other is
      fully "explained" and all of its real causes seem to vanish. So:
      1. learn the sensor-to-sensor graph without the outcome;
      2. then ask which sensors directly drive the outcome, treating it as a sink (an outcome
         does not cause sensor readings). This is background knowledge, not a fit to the answer.
    use_time_context: add time-of-day from the timestamp as context (see `time_context`).

    Each link: {cause, effect, lag, directed, strength, p_value}
      lag      : 0 = same 10-minute step, 1 = 10 minutes later, ...
      directed : False when the data cannot decide the direction of a same-step link
      strength : partial correlation (sign = direction of the effect, size = how strong)
    """
    X = prepare(df, variables, outcome)
    ctx = time_context(df) if use_time_context else None
    return _discover(X, ctx, outcome, tau_max, alpha)


def _blocks(df: pd.DataFrame, n_rows: int) -> np.ndarray:
    """Block id of each prepared row: one block per day if there is a timestamp, else 30 equal blocks."""
    if "timestamp" in df:
        ts = pd.to_datetime(df["timestamp"]).iloc[1:].reset_index(drop=True)
        return ((ts - ts.iloc[0]).dt.total_seconds() // 86400).astype(int).values
    return np.arange(n_rows) * 30 // max(n_rows, 1)


def link_stability(df: pd.DataFrame, n_runs: int = 30, hide_fraction: float = 0.2, tau_max: int = 2,
                   alpha: float = 0.01, variables: list[str] | None = None, outcome: str = OUTCOME,
                   use_time_context: bool = True, seed: int = 0, n_jobs: int = -1) -> dict:
    """How much should we trust each link? Re-learn the graph many times, each time hiding a random
    `hide_fraction` of the days, and count how often each link comes back.

    Whole days are hidden (not single rows) so that the time order inside every remaining day is intact;
    Tigramite simply skips the hidden stretches. A link that is real and strong comes back almost every
    time; a link that depended on a few unusual days does not.

    Note: this measures *stability*, not truth. A link created by an unmeasured common cause can be very
    stable. That is why the time-of-day context matters: it removes such a cause before we count.

    Returns {"links": full-data links, each with a 'confidence' in [0, 1],
             "unstable_candidates": [(pair, frequency)] links that appeared only in some runs,
             "n_runs", "hide_fraction"}.
    """
    from joblib import Parallel, delayed

    X = prepare(df, variables, outcome)
    ctx = time_context(df) if use_time_context else None
    blocks = _blocks(df, len(X))
    ids = np.unique(blocks)
    n_hide = max(1, int(round(hide_fraction * len(ids))))
    rngs = np.random.default_rng(seed).spawn(n_runs)

    def one(rng):
        hidden = np.isin(blocks, rng.choice(ids, n_hide, replace=False))
        return {_pair_key(e) for e in _discover(X, ctx, outcome, tau_max, alpha, hidden)}

    runs = Parallel(n_jobs=n_jobs)(delayed(one)(r) for r in rngs)
    freq: dict[frozenset, float] = {}
    for found in runs:
        for k in found:
            freq[k] = freq.get(k, 0) + 1 / n_runs

    links = _discover(X, ctx, outcome, tau_max, alpha)
    for e in links:
        e["confidence"] = 1.0 if e["cause"] == e["effect"] else round(freq.get(_pair_key(e), 0.0), 3)
    in_full = {_pair_key(e) for e in links}
    extra = sorted(((sorted(k), round(v, 3)) for k, v in freq.items() if k not in in_full and len(k) == 2),
                   key=lambda kv: -kv[1])
    return {"links": links, "unstable_candidates": extra, "n_runs": n_runs, "hide_fraction": hide_fraction}


def _pair_key(e: dict) -> frozenset:
    return frozenset((e["cause"], e["effect"]))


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
