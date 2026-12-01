"""Checks that causal discovery beats correlation on the simulated machine."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from causaltwin.discovery import discover_correlation, discover_pcmci, false_neighbours, score  # noqa: E402
from causaltwin.simulator import simulate, true_graph  # noqa: E402


@pytest.fixture(scope="module")
def data():
    df, _ = simulate(4320, seed=0)
    return df


@pytest.fixture(scope="module")
def pcmci_links(data):
    return discover_pcmci(data)


def test_pcmci_finds_the_cooling_chain(pcmci_links):
    found = {(e["cause"], e["effect"]) for e in pcmci_links if e["directed"]}
    assert ("pump_speed", "coolant_flow") in found
    assert ("coolant_flow", "motor_temp") in found
    assert ("motor_temp", "failure_risk") in found


def test_pcmci_is_not_fooled_by_humidity(pcmci_links):
    assert false_neighbours(pcmci_links, true_graph(), "humidity") == []


def test_correlation_is_fooled_by_humidity(data):
    assert "failure_risk" in false_neighbours(discover_correlation(data), true_graph(), "humidity")


def test_pcmci_beats_correlation(data, pcmci_links):
    truth = true_graph()
    assert score(pcmci_links, truth)["f1"] > score(discover_correlation(data), truth)["f1"]
