"""Saved results for the dashboard's default settings, so the first screen appears at once.

The hosted app starts cold: learning the map and searching for the smallest fix takes several seconds on a
small cloud CPU. For the default history, seed and discovery settings the result is always the same (the
simulators are seeded and PCMCI+ is deterministic), so scripts/06_precompute.py computes it once and saves it
here. Any other setting is computed live, exactly as before.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np

DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "precomputed")


def _path(system: str, amount: int, seed: int, alpha: float, tau_max: int) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", system.lower()).strip("_")
    return os.path.join(DIR, f"{slug}_{amount}_{seed}_{alpha}_{tau_max}.json")


def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def save(result: dict, system: str, amount: int, seed: int, alpha: float, tau_max: int) -> str:
    os.makedirs(DIR, exist_ok=True)
    p = _path(system, amount, seed, alpha, tau_max)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(_plain(result), f, indent=1, ensure_ascii=False)
    return p


def load(system: str, amount: int, seed: int, alpha: float, tau_max: int) -> dict | None:
    p = _path(system, amount, seed, alpha, tau_max)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)
