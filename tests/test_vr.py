"""The same engine must work on the VR comfort twin, a completely different system."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from causaltwin import vr_simulator as vr  # noqa: E402
from causaltwin.discovery import discover_correlation, discover_pcmci, false_neighbours, score  # noqa: E402
from causaltwin.model import CausalModel  # noqa: E402
from causaltwin.recommend import recommend  # noqa: E402


@pytest.fixture(scope="module")
def setup():
    df, _ = vr.simulate(4000, seed=0)
    links = discover_pcmci(df, outcome=vr.OUTCOME)
    return df, links, CausalModel(df, links, outcome=vr.OUTCOME)


def test_headset_temp_is_a_decoy_in_the_simulator():
    base = vr.outcome_rate(n_runs=5)
    assert abs(vr.outcome_rate({"headset_temp": ("scale", 0.8)}, n_runs=5) - base) < 1e-12
    assert vr.outcome_rate({"field_of_view": ("scale", 0.9)}, n_runs=5) < base


def test_discovery_ignores_headset_temp_and_beats_correlation(setup):
    df, links, _ = setup
    truth = vr.true_graph()
    assert false_neighbours(links, truth, "headset_temp") == []
    assert score(links, truth)["f1"] > score(discover_correlation(df, outcome=vr.OUTCOME), truth)["f1"]


def test_recommender_picks_a_real_lever(setup):
    _, _, model = setup
    rec = recommend(model, reduce_risk_by=0.4, levers={v: 1.0 for v in vr.CONTROLLABLE})
    assert "headset_temp" in rec["rejected"]
    assert "field_of_view" in rec["options"][0]["changes_pct"]
