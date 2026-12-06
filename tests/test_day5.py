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


def test_change_monitor_stays_quiet_on_healthy_systems_and_catches_the_leak():
    """The dashboard's default change-monitor settings: reference = first half, 3-unit window, half-unit step."""
    from causaltwin.dynamic import detect_changes, rolling_effects
    for key, s in SYSTEMS.items():
        n = s.default_units * s.steps_per_unit
        cases = [(s.simulate(n, 0)[0], s.default_units // 2, False)]
        if s.simulate_with_change:
            at = int(s.default_units * 2 / 3)
            cases.append((s.simulate_with_change(n, 0, at * s.steps_per_unit)[0], at - 1, True))
        for df, ref_units, has_change in cases:
            ref = discover_pcmci(df.iloc[:ref_units * s.steps_per_unit], outcome=s.outcome)
            table = rolling_effects(df, ref, window=3 * s.steps_per_unit, step=s.steps_per_unit // 2,
                                    outcome=s.outcome)
            found = [c["link"] for c in detect_changes(table, min_change=0.3, relative=True, min_snr=4)]
            assert found == (["pump_speed → coolant_flow"] if has_change else []), (key, found)
