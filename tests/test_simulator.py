"""Sanity checks for the simulated machine (run with: python -m pytest)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from causaltwin.simulator import SENSORS, failure_rate, simulate, true_graph  # noqa: E402


def test_shapes_and_reproducibility():
    a, ea = simulate(500, seed=3)
    b, eb = simulate(500, seed=3)
    assert list(a.columns[1:-1]) == SENSORS
    assert a.equals(b) and ea.equals(eb)


def test_humidity_is_a_decoy():
    """Humidity correlates with failure risk but intervening on it changes nothing."""
    df, _ = simulate(2000, seed=1)
    assert df["humidity"].corr(df["failure_risk"]) > 0.3
    base = failure_rate(n_runs=5, n_steps=600)
    assert abs(failure_rate(do={"humidity": ("scale", 0.8)}, n_runs=5, n_steps=600) - base) < 1e-12


def test_real_causes_reduce_risk():
    base = failure_rate(n_runs=5, n_steps=600)
    assert failure_rate(do={"pump_speed": ("add", 8)}, n_runs=5, n_steps=600) < base
    assert failure_rate(do={"load": ("add", -8)}, n_runs=5, n_steps=600) < base


def test_true_graph_has_no_humidity_to_failure_path():
    children = {c for p, c, _ in true_graph() if p == "humidity" and c != "humidity"}
    assert children == set()
