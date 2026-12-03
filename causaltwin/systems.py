"""The systems CausalTwin can be demonstrated on. The AI engine is the same for all of them; only the
data source changes. Adding a new system = adding one entry here (or uploading a CSV in the dashboard)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from causaltwin import simulator as machine
from causaltwin import vr_simulator as vr


@dataclass
class System:
    name: str
    description: str
    outcome: str
    outcome_label: str
    step_label: str              # what one row means, e.g. "10-minute step"
    steps_per_unit: int          # rows per unit of the history slider
    unit_label: str              # e.g. "days"
    default_units: int
    simulate: Callable           # (n_steps, seed) -> (data, events)
    true_graph: Callable
    levers: dict                 # controllable variable -> description
    units: dict
    labels: dict
    default_plot: list
    # optional: a change in the physics part-way through, to demo the change monitor
    simulate_with_change: Optional[Callable] = None   # (n_steps, seed, at_step) -> (data, events)
    change_label: str = ""


SYSTEMS = {
    "Factory motor (simulated)": System(
        name="Factory motor", outcome="failure_risk", outcome_label="Failure risk",
        description="A coolant-pumped motor on a production line, one reading every 10 minutes. "
                    "Decoy: cabinet humidity.",
        step_label="10-minute step", steps_per_unit=144, unit_label="days", default_units=30,
        simulate=lambda n, seed: machine.simulate(n, seed=seed), true_graph=machine.true_graph,
        levers={"pump_speed": "energy", "load": "lost production", "humidity": "dehumidifier"},
        units=machine.UNITS,
        labels={"ambient_temp": "Ambient temp", "humidity": "Humidity", "load": "Load", "pump_speed": "Pump speed",
                "coolant_flow": "Coolant flow", "motor_temp": "Motor temp", "vibration": "Vibration",
                "bearing_wear": "Bearing wear", "pressure": "Pressure", "failure_risk": "Failure risk"},
        default_plot=["motor_temp", "humidity", "pump_speed", "failure_risk"],
        simulate_with_change=lambda n, seed, at: machine.simulate(n, seed=seed,
                                                                  scenario=machine.Scenario(leak_at=at)),
        change_label="Coolant leak (the pump moves far less coolant)"),
    "VR comfort (simulated)": System(
        name="VR comfort", outcome=vr.OUTCOME, outcome_label="Sickness risk",
        description="Headset telemetry from VR sessions, one row per minute. Goal: reduce cybersickness. "
                    "Decoy: headset temperature.",
        step_label="minute", steps_per_unit=60, unit_label="hours of VR use", default_units=66,
        simulate=lambda n, seed: vr.simulate(n, seed=seed), true_graph=vr.true_graph,
        levers={"field_of_view": "less immersion", "locomotion_speed": "slower travel",
                "graphics_quality": "visual quality", "headset_temp": "fan noise"},
        units=vr.UNITS, labels=vr.LABEL,
        default_plot=["headset_temp", "field_of_view", "latency", vr.OUTCOME]),
}
