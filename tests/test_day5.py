"""Day 5: the one-screen diagnosis and the saved default results."""
from causaltwin import precomputed
from causaltwin.diagnose import diagnose
from causaltwin.discovery import discover_pcmci
from causaltwin.model import CausalModel
from causaltwin.systems import SYSTEMS


def _setup(key, units):
    s = SYSTEMS[key]
    df, _ = s.simulate(units * s.steps_per_unit, 0)
    model = CausalModel(df, discover_pcmci(df, outcome=s.outcome), outcome=s.outcome)
    return s, df, model


def test_diagnosis_names_the_decoy_and_a_working_fix():
    for key, decoy in [("Factory motor (simulated)", "humidity"), ("VR comfort (simulated)", "headset_temp")]:
        s, df, model = _setup(key, s_units := SYSTEMS[key].default_units)
        d = diagnose(model, df, list(s.labels), list(s.levers))
        assert d["decoy"]["variable"] == decoy
        assert decoy not in d["controllable"]
        assert d["fix"] and d["fix"]["risk_change_pct"] <= -39
        assert decoy not in d["fix"]["changes_pct"]


def test_saved_defaults_match_a_fresh_run():
    for key, s in SYSTEMS.items():
        saved = precomputed.load(key, s.default_units, 0, 0.01, 2)
        assert saved is not None, "run scripts/06_precompute.py"
        df, _ = s.simulate(s.default_units * s.steps_per_unit, 0)
        fresh = discover_pcmci(df, outcome=s.outcome)
        key_of = lambda L: sorted((e["cause"], e["effect"], e["lag"]) for e in L)  # noqa: E731
        assert key_of(saved["links"]) == key_of(fresh)
