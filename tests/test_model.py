"""Checks that what-if predictions match the simulator and that the recommender is sensible."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from causaltwin.discovery import discover_pcmci  # noqa: E402
from causaltwin.model import CausalModel  # noqa: E402
from causaltwin.recommend import recommend  # noqa: E402
from causaltwin.simulator import failure_rate, simulate  # noqa: E402


@pytest.fixture(scope="module")
def model():
    df, _ = simulate(4320, seed=0)
    return CausalModel(df, discover_pcmci(df))


def test_replay_without_change_reproduces_history(model):
    import numpy as np
    out = model.replay(None, window=500)
    assert np.allclose(out["motor_temp"].values, model.data["motor_temp"].values[-500:])


def test_humidity_change_has_no_effect(model):
    assert abs(model.what_if({"humidity": ("scale", 0.8)})["risk_change_pct"]) < 1e-9
    assert not model.reaches("humidity")


@pytest.mark.parametrize("do", [{"pump_speed": ("scale", 1.1)}, {"load": ("scale", 0.9)}])
def test_what_if_matches_ground_truth(model, do):
    base = failure_rate(n_runs=10)
    truth = 100 * (failure_rate(do=do, n_runs=10) - base) / base
    assert abs(model.what_if(do)["risk_change_pct"] - truth) < 5  # within 5 percentage points


def test_recommender_rejects_humidity_and_reaches_goal(model):
    rec = recommend(model, reduce_risk_by=0.5)
    assert "humidity" in rec["rejected"]
    assert rec["options"] and all("humidity" not in o["changes_pct"] for o in rec["options"])
    assert all(o["risk_after"] <= rec["target_risk"] * 1.01 for o in rec["options"])
