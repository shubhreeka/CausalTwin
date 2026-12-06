"""Dynamic causal graph: does the map update itself when the machine changes?

A causal map learned last month may be wrong today: a coolant leak, a new operator policy or a worn part
changes the physics. CausalTwin therefore re-learns the graph on a *sliding window*: for example, the last
5 days of data, moved forward half a day at a time. For every window we keep the strength of every link,
so we can watch a link weaken, disappear or appear, and flag the moment the system changed.

strength = the partial correlation PCMCI+ reports: how strongly the cause still moves the effect once
           everything else that could explain the effect is accounted for (0 = no link in that window).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from causaltwin.discovery import OUTCOME, discover_pcmci


def rolling_graph(df: pd.DataFrame, window: int, step: int, tau_max: int = 2, alpha: float = 0.01,
                  outcome: str = OUTCOME, use_time_context: bool = True, n_jobs: int = -1) -> pd.DataFrame:
    """Learn the graph on every window of `window` rows, moving `step` rows at a time.

    Returns one row per (window, link): window_start, window_end (row numbers), cause, effect, lag, strength.
    Self-loops are left out. A window's timestamps are added when the data has a `timestamp` column.
    """
    from joblib import Parallel, delayed

    starts = list(range(0, len(df) - window + 1, step))

    def one(s):
        part = df.iloc[s:s + window].reset_index(drop=True)
        links = discover_pcmci(part, tau_max=tau_max, alpha=alpha, outcome=outcome,
                               use_time_context=use_time_context)
        return [{"window_start": s, "window_end": s + window, **{k: e[k] for k in
                 ("cause", "effect", "lag", "strength")}} for e in links if e["cause"] != e["effect"]]

    rows = [r for part in Parallel(n_jobs=n_jobs)(delayed(one)(s) for s in starts) for r in part]
    out = pd.DataFrame(rows, columns=["window_start", "window_end", "cause", "effect", "lag", "strength"])
    out.attrs["starts"] = starts
    if "timestamp" in df:
        ts = pd.to_datetime(df["timestamp"])
        out["window_mid_time"] = ts.iloc[[min((a + b) // 2, len(ts) - 1)
                                          for a, b in zip(out.window_start, out.window_end)]].values
    return out


def strength_table(rolling: pd.DataFrame) -> pd.DataFrame:
    """Pivot to one column per link ("cause → effect"), one row per window; 0 where the link was not found.
    If a pair was found at several lags in one window, the strongest one is kept."""
    starts = rolling.attrs.get("starts") or sorted(rolling.window_start.unique())
    r = rolling.assign(link=rolling.cause + " → " + rolling.effect,
                       absval=rolling.strength.abs())
    r = r.sort_values("absval").groupby(["window_start", "link"]).last().reset_index()
    t = r.pivot(index="window_start", columns="link", values="strength")
    return t.reindex(starts).fillna(0.0)


def rolling_effects(df: pd.DataFrame, links: list[dict], window: int, step: int, tau_max: int = 2,
                    outcome: str = OUTCOME, what_if: dict | None = None) -> pd.DataFrame:
    """Keep the causal map fixed, but re-measure how strong each link is in every window.

    Re-learning the whole map on a few days of data is noisy (weak links blink in and out). The steadier
    monitor: take the learned graph, re-fit the causal model on each window, and track every link's
    effect size in real units (e.g. "L/min of coolant per % of pump speed"). A leak shows up as that
    number dropping. Optionally also track the predicted effect of interventions (`what_if`:
    {name: do-dict}), e.g. how much "pump +20 %" would cut failure risk in each window.

    Returns one row per window, one column per link ("cause → effect", the summed coefficient over lags)
    plus one column per what-if (percent change in the outcome).
    """
    from causaltwin.model import CausalModel

    rows = []
    for s in range(0, len(df) - window + 1, step):
        part = df.iloc[s:s + window].reset_index(drop=True)
        model = CausalModel(part, links, tau_max=tau_max, outcome=outcome)
        row = {"window_start": s, "window_end": s + window}
        for eq in model.describe():
            for c in eq["causes"]:
                key = f"{c['cause']} → {eq['variable']}"
                row[key] = row.get(key, 0.0) + c["coef"]
        for name, do in (what_if or {}).items():
            row[name] = model.what_if(do)["risk_change_pct"]
        rows.append(row)
    out = pd.DataFrame(rows).set_index("window_start")
    if "timestamp" in df:
        ts = pd.to_datetime(df["timestamp"])
        out.insert(1, "window_mid_time", ts.iloc[[min((a + b) // 2, len(ts) - 1)
                                                  for a, b in zip(out.index, out.window_end)]].values)
    return out


def detect_changes(table: pd.DataFrame, min_change: float = 0.15, settle: int = 3,
                   relative: bool = False, min_snr: float = 0.0) -> list[dict]:
    """Links whose strength shifted and stayed shifted.

    For every possible change point we compare the average strength in the windows before and after it
    (`settle` windows on each side at least) and keep the split with the largest jump. A link is reported
    if that jump is at least `min_change`: in the table's own units, or, with relative=True, as a fraction
    of the strength before (0.4 = the link lost or gained 40 % of its strength).

    min_snr guards against false alarms from weak, noisy links: the jump must also be at least `min_snr` times
    the link's normal window-to-window wobble (the standard deviation within the before and after periods).
    On the healthy factory twin, noise-only "changes" score about 1 to 3.2 (healthy factory and VR twins); the coolant leak about 6.
    """
    out = []
    n = len(table)
    for link in table.select_dtypes("number").columns:
        if link == "window_end":
            continue
        x = table[link].values.astype(float)
        best = None
        for k in range(settle, n - settle + 1):
            jump = x[k:].mean() - x[:k].mean()
            if best is None or abs(jump) > abs(best[1]):
                best = (k, jump)
        if not best:
            continue
        k, jump = best
        before = x[:k].mean()
        size = abs(jump) / abs(before) if relative and before else abs(jump)
        noise = float(np.sqrt((x[:k].var() + x[k:].var()) / 2))
        snr = abs(jump) / noise if noise > 0 else float("inf")
        if size >= min_change and snr >= min_snr:
            out.append({"link": link, "change_window": int(table.index[k]),
                        "before": float(before), "after": float(x[k:].mean()), "jump": float(jump),
                        "relative_change": float(jump / before) if before else float("nan"),
                        "signal_to_noise": snr})
    return sorted(out, key=lambda d: -abs(d["relative_change"] if relative else d["jump"]))


def first_window_after(table: pd.DataFrame, step_index: int) -> int:
    """Position of the first window that starts at or after a given row (e.g. the step a leak began)."""
    idx = np.searchsorted(np.asarray(table.index), step_index)
    return int(min(idx, len(table) - 1))
