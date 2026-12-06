"""Day 4 checks: time-of-day context, link confidence, and the dynamic graph under a coolant leak."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from causaltwin.discovery import discover_pcmci, link_stability, score  # noqa: E402
from causaltwin.dynamic import detect_changes, rolling_effects  # noqa: E402
from causaltwin.simulator import STEPS_PER_DAY as D, Scenario, simulate, true_graph  # noqa: E402


@pytest.fixture(scope="module")
def data():
    df, _ = simulate(30 * D, seed=0)
    return df


def test_time_context_removes_the_daily_rhythm_links(data):
    with_ctx = score(discover_pcmci(data), true_graph())
    without = score(discover_pcmci(data, use_time_context=False), true_graph())
    assert "ambient_temp - load" in without["false_links"]
    assert "ambient_temp - load" not in with_ctx["false_links"]
    assert with_ctx["f1"] >= without["f1"]


def test_outcome_is_a_sink(data):
    """Failure risk is an outcome: discovery never reports it as a cause of a sensor."""
    assert all(e["cause"] != "failure_risk" for e in discover_pcmci(data) if e["effect"] != "failure_risk")


def test_real_links_are_confident(data):
    res = link_stability(data, n_runs=8, hide_fraction=0.2, seed=1)
    truth = {frozenset((c, e)) for c, e, _ in true_graph() if c != e}
    real = [e["confidence"] for e in res["links"] if frozenset((e["cause"], e["effect"])) in truth]
    assert real and min(real) >= 0.75
    assert all(f < 0.5 for _, f in res["unstable_candidates"])


def test_leak_is_detected_on_the_pump_link_only():
    df, _ = simulate(36 * D, seed=0, scenario=Scenario(leak_at=30 * D))
    reference = discover_pcmci(df.iloc[:29 * D])
    table = rolling_effects(df, reference, window=3 * D, step=D)
    changes = detect_changes(table, min_change=0.3, relative=True, min_snr=4)
    assert [c["link"] for c in changes] == ["pump_speed → coolant_flow"]
    assert changes[0]["relative_change"] < -0.5
