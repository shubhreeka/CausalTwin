"""The causal model: turns the discovered graph into a "what-if" engine.

Step 1 - fit.  For every variable, learn how it is computed from its discovered causes
               (one linear equation per variable, using only the links PCMCI+ found).
Step 2 - what-if (counterfactual replay, Pearl's three steps):
    a. Abduction : run the history through the equations and keep each step's leftover "noise"
                   (everything the causes did not explain: weather gusts, operator actions, ...).
    b. Action    : change one variable, e.g. pump_speed x 1.10 from now on (the do-operation).
    c. Prediction: recompute history with the same noise, so the ONLY difference is our change.
                   Effects travel only along causal arrows: changing humidity cannot reach
                   failure risk, because no arrow leads from humidity to it.

The result answers: "Had we run the pump 10 % faster over the last days, what would have happened
to coolant flow, motor temperature and failure risk?"
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from causaltwin.discovery import OUTCOME, is_probability, prepare

PERCENT_LIMITS = {"load": (0, 100), "pump_speed": (0, 100), "humidity": (0, 100)}


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _apply(value, rule):
    kind, amount = rule
    if kind == "set":
        return amount
    if kind == "scale":
        return value * amount
    if kind == "add":
        return value + amount
    raise ValueError(kind)


@dataclass
class Equation:
    target: str
    parents: list[tuple[str, int]]   # (cause, lag)
    coef: np.ndarray
    intercept: float
    r2: float


class CausalModel:
    """A structural causal model fitted to data along a discovered graph."""

    def __init__(self, df: pd.DataFrame, links: list[dict], tau_max: int = 2, outcome: str = OUTCOME):
        self.outcome = outcome
        self.data = prepare(df, outcome=outcome)   # a probability outcome is put on the log-odds scale
        self.outcome_is_probability = is_probability(df[outcome])
        self.names = list(self.data.columns)
        self.tau = tau_max
        self.links = [e for e in links if e["directed"]]
        self.equations: dict[str, Equation] = {}
        self.order = self._topological_order()
        self._fit()

    # ---------- fitting ----------
    def _topological_order(self):
        """Same-step links (lag 0) decide the order variables are computed within one step."""
        same_step = {(e["cause"], e["effect"]) for e in self.links if e["lag"] == 0 and e["cause"] != e["effect"]}
        order, remaining = [], list(self.names)
        while remaining:
            ready = [v for v in remaining if not any(c in remaining and e == v for c, e in same_step)]
            if not ready:  # a same-step cycle: break it by taking the next variable as is
                ready = remaining[:1]
            for v in ready:
                order.append(v)
                remaining.remove(v)
        return order

    def _fit(self):
        X, n, t0 = self.data, len(self.data), self.tau
        self.noise = {}
        for v in self.names:
            parents = sorted({(e["cause"], e["lag"]) for e in self.links if e["effect"] == v})
            y = X[v].values[t0:]
            if parents:
                A = np.column_stack([X[c].values[t0 - lag: n - lag] for c, lag in parents])
                A1 = np.column_stack([np.ones(len(y)), A])
                beta, *_ = np.linalg.lstsq(A1, y, rcond=None)
                fitted = A1 @ beta
                intercept, coef = float(beta[0]), beta[1:]
            else:  # no discovered causes: the variable is driven from outside (e.g. weather)
                fitted, intercept, coef = np.full(len(y), y.mean()), float(y.mean()), np.zeros(0)
            resid = y - fitted
            ss = ((y - y.mean()) ** 2).sum()
            self.equations[v] = Equation(v, parents, coef, intercept, float(1 - (resid ** 2).sum() / ss) if ss else 1.0)
            self.noise[v] = np.concatenate([np.full(t0, np.nan), resid])

    def describe(self) -> list[dict]:
        """The learned equations in readable form (used for explanations)."""
        out = []
        for v, eq in self.equations.items():
            terms = [{"cause": c, "lag": lag, "coef": float(b)} for (c, lag), b in zip(eq.parents, eq.coef) if c != v]
            out.append({"variable": v, "fit_r2": eq.r2, "causes": terms})
        return out

    # ---------- what-if ----------
    def replay(self, do: dict | None = None, start: int | None = None, window: int | None = None) -> pd.DataFrame:
        """Counterfactual history. do = {variable: ('set'|'scale'|'add', amount)}, applied from `start`.

        window: only replay the last `window` steps (faster); earlier steps stay as observed.
        Returns the replayed data with failure_risk back on the probability scale.
        """
        do = do or {}
        n = len(self.data)
        first = max(self.tau, n - window if window else self.tau)
        start = first if start is None else max(start, first)
        arr = {v: self.data[v].values.astype(float).copy() for v in self.names}
        # an intervened variable's own past is read from its natural path, so "x 1.1" means 10 % above
        # what it would have been, not 10 % compounding every step
        natural = {v: arr[v].copy() for v in do}
        eqs = [(v, self.equations[v],
                [natural[c] if (c == v and v in do) else arr[c] for c, _ in self.equations[v].parents],
                [lag for _, lag in self.equations[v].parents], self.noise[v]) for v in self.order]
        for t in range(start, n):
            for v, eq, srcs, lags, noise in eqs:
                val = eq.intercept + noise[t]
                for b, src, lag in zip(eq.coef, srcs, lags):
                    val += b * src[t - lag]
                if v in do:
                    natural[v][t] = val
                    val = _apply(val, do[v])
                    lo, hi = PERCENT_LIMITS.get(v, (-np.inf, np.inf))
                    val = min(max(val, lo), hi)
                arr[v][t] = val
        out = pd.DataFrame(arr).iloc[start:]
        if self.outcome_is_probability:
            out[self.outcome] = _sigmoid(out[self.outcome])
        return out

    def default_window(self) -> int:
        """Replay the most recent quarter of the history by default."""
        return max(len(self.data) // 4, 50)

    def what_if(self, do: dict, window: int | None = None) -> dict:
        """Effect of an intervention over the last `window` steps (default: last quarter of the data).

        Returns baseline vs intervened averages for every variable (the downstream effects)
        and the relative change in failure risk.
        """
        window = window or self.default_window()
        base = self.replay(None, window=window)
        new = self.replay(do, window=window)
        effects = {v: {"before": float(base[v].mean()), "after": float(new[v].mean()),
                       "change": float(new[v].mean() - base[v].mean())} for v in self.names}
        b, a = effects[self.outcome]["before"], effects[self.outcome]["after"]
        return {"do": do, "risk_before": b, "risk_after": a,
                "risk_change_pct": 100 * (a - b) / b if b else 0.0, "effects": effects,
                "series_before": base, "series_after": new}

    def reaches(self, cause: str, target: str | None = None) -> bool:
        """Is there a directed causal path cause -> ... -> target in the learned graph?"""
        target = target or self.outcome
        children = {}
        for e in self.links:
            if e["cause"] != e["effect"]:
                children.setdefault(e["cause"], set()).add(e["effect"])
        seen, stack = set(), [cause]
        while stack:
            v = stack.pop()
            for c in children.get(v, ()):
                if c == target:
                    return True
                if c not in seen:
                    seen.add(c)
                    stack.append(c)
        return False

    def causal_path(self, cause: str, target: str | None = None) -> list[list[str]]:
        """All directed paths from cause to target (for explanations), shortest first."""
        target = target or self.outcome
        children = {}
        for e in self.links:
            if e["cause"] != e["effect"]:
                children.setdefault(e["cause"], set()).add(e["effect"])
        paths, stack = [], [[cause]]
        while stack:
            p = stack.pop()
            for c in sorted(children.get(p[-1], ())):
                if c == target:
                    paths.append(p + [c])
                elif c not in p and len(p) < 6:
                    stack.append(p + [c])
        return sorted(paths, key=len)


def _regression_what_if(df: pd.DataFrame, do: dict, features: list[str], outcome: str = OUTCOME) -> float:
    X = prepare(df, outcome=outcome)
    link = _sigmoid if is_probability(df[outcome]) else (lambda z: z)
    A = np.column_stack([np.ones(len(X)), X[features].values])
    beta, *_ = np.linalg.lstsq(A, X[outcome].values, rcond=None)
    X2 = X[features].copy()
    for v, rule in do.items():
        if v in X2:
            X2[v] = _apply(X2[v].values, rule)
    before = link(A @ beta).mean()
    after = link(np.column_stack([np.ones(len(X2)), X2.values]) @ beta).mean()
    return float(100 * (after - before) / before)


def correlation_what_if(df: pd.DataFrame, do: dict, outcome: str = OUTCOME) -> float:
    """Dashboard-style estimate: fit risk against the changed variable alone, then move it.
    Treats any correlated sensor as a lever (so it 'believes' in humidity)."""
    return _regression_what_if(df, do, list(do), outcome)


def ml_what_if(df: pd.DataFrame, do: dict, outcome: str = OUTCOME) -> float:
    """Standard predictive-ML estimate: fit risk on ALL sensors at once, then change one input.
    Excellent at predicting risk, but blind to effects that travel through other sensors
    (pump -> coolant -> motor temperature), so it calls the real levers useless."""
    feats = [c for c in prepare(df, outcome=outcome).columns if c != outcome]
    return _regression_what_if(df, do, feats, outcome)
