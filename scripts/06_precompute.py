"""Save the default dashboard results (causal map + diagnosis) for every built-in system.

Run from the project root after changing a simulator or the discovery code:
    python scripts/06_precompute.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from causaltwin import precomputed  # noqa: E402
from causaltwin.diagnose import diagnose  # noqa: E402
from causaltwin.discovery import discover_pcmci  # noqa: E402
from causaltwin.model import CausalModel  # noqa: E402
from causaltwin.systems import SYSTEMS  # noqa: E402

ALPHA, TAU_MAX, SEED = 0.01, 2, 0

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
for key, s in SYSTEMS.items():
    df, _ = s.simulate(s.default_units * s.steps_per_unit, SEED)
    links = discover_pcmci(df, tau_max=TAU_MAX, alpha=ALPHA, outcome=s.outcome)
    model = CausalModel(df, links, tau_max=TAU_MAX, outcome=s.outcome)
    d = diagnose(model, df, list(s.labels), list(s.levers))
    p = precomputed.save({"links": links, "diagnosis": d}, key, s.default_units, SEED, ALPHA, TAU_MAX)
    print(f"{key}: {len(links)} links, decoy {d['decoy']['variable'] if d['decoy'] else None}, "
          f"fix {d['fix']['changes_pct'] if d['fix'] else None} -> {os.path.relpath(p, ROOT)}")
