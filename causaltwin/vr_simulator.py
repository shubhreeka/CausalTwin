"""A simulated VR headset session log whose true cause-and-effect structure is known.

Why VR?  Cybersickness (nausea, dizziness in a headset) is one of the biggest barriers to VR, and it
hits hardest the users assistive and training VR is built for. Many settings could be blamed; only
some really matter. This is the same causal question as the factory motor, in a different world,
and is used to show that CausalTwin is general.

One row = one minute of headset telemetry.

    scene_motion      --> render_load, vection        (fast scenes are heavy to draw AND feel like motion)
    graphics_quality  --> render_load                 (setting)
    render_load       --> frame_rate --> latency      (heavy frames drop fps, which adds lag)
    render_load       --> headset_temp                (the decoy: a warm headset does not cause nausea here)
    locomotion_speed  --> vection                     (setting: how fast you glide through the world)
    field_of_view     --> vection                     (setting: comfort vignette narrows the view)
    vection, latency  --> discomfort --> sickness_risk

The trap: headset temperature rises with render load, which (through frame rate and latency) does
cause discomfort, and render load rises in fast scenes, which also cause vection. So a warm headset
is strongly correlated with sickness, yet cooling the headset changes nothing.

Assumptions are illustrative (based on commonly reported cybersickness factors: latency, low frame
rate, wide field of view, artificial locomotion), not fitted to a real study.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STEP_MINUTES = 1
OUTCOME = "sickness_risk"
SENSORS = ["scene_motion", "graphics_quality", "render_load", "frame_rate", "latency", "headset_temp",
           "locomotion_speed", "field_of_view", "vection", "discomfort"]
CONTROLLABLE = {"field_of_view": "field of view (comfort vignette)", "locomotion_speed": "locomotion speed",
                "graphics_quality": "graphics quality", "headset_temp": "headset temperature (fan)"}
UNITS = {"scene_motion": "index", "graphics_quality": "%", "render_load": "%", "frame_rate": "fps",
         "latency": "ms", "headset_temp": "°C", "locomotion_speed": "m/s", "field_of_view": "°",
         "vection": "index", "discomfort": "score"}
LABEL = {"scene_motion": "Scene motion", "graphics_quality": "Graphics quality", "render_load": "Render load",
         "frame_rate": "Frame rate", "latency": "Latency", "headset_temp": "Headset temp",
         "locomotion_speed": "Locomotion speed", "field_of_view": "Field of view", "vection": "Vection",
         "discomfort": "Discomfort", OUTCOME: "Sickness risk"}


def true_graph():
    edges = [("scene_motion", "render_load", 0), ("graphics_quality", "render_load", 0),
             ("render_load", "frame_rate", 1), ("frame_rate", "latency", 0), ("render_load", "headset_temp", 1),
             ("scene_motion", "vection", 0), ("locomotion_speed", "vection", 1), ("field_of_view", "vection", 1),
             ("vection", "discomfort", 1), ("latency", "discomfort", 1), ("discomfort", OUTCOME, 0)]
    return edges + [(v, v, 1) for v in SENSORS]


def _apply(value, rule):
    kind, amount = rule
    return amount if kind == "set" else value * amount if kind == "scale" else value + amount


def simulate(n_steps: int = 4000, seed: int = 0, do: dict | None = None, do_from: int = 0):
    """Run n_steps minutes of VR telemetry. Returns (data, events) like the machine simulator."""
    do = do or {}
    rng = np.random.default_rng(seed)
    n = n_steps
    X = {k: np.zeros(n) for k in SENSORS}
    risk = np.zeros(n)
    events = []
    init = {"scene_motion": 4, "graphics_quality": 75, "render_load": 60, "frame_rate": 78, "latency": 18,
            "headset_temp": 35, "locomotion_speed": 2.5, "field_of_view": 90, "vection": 3.6, "discomfort": 5.4}
    for k, v in init.items():
        X[k][0] = v
    natural = {k: X[k].copy() for k in do}
    targets = {"graphics_quality": 75.0, "locomotion_speed": 2.5, "field_of_view": 90.0}

    def own(k, t):
        return natural[k][t - 1] if k in natural else X[k][t - 1]

    def set_(k, t, value, lo=-np.inf, hi=np.inf):
        if k in natural:
            natural[k][t] = value
            if t >= do_from:
                value = _apply(value, do[k])
        X[k][t] = min(max(value, lo), hi)

    for t in range(1, n):
        # settings occasionally changed by users or the app (the natural "experiments" in the log)
        if rng.random() < 0.012:
            targets["graphics_quality"] = float(rng.uniform(50, 100))
        if rng.random() < 0.012:
            targets["locomotion_speed"] = float(rng.uniform(1.0, 4.0))
        if rng.random() < 0.012:
            targets["field_of_view"] = float(rng.uniform(70, 110))

        s_nat = 4 + 3 * np.sin(2 * np.pi * t / 90)
        set_("scene_motion", t, 0.9 * own("scene_motion", t) + 0.1 * s_nat + rng.normal(0, 0.5), 0, 10)
        set_("graphics_quality", t, 0.8 * own("graphics_quality", t) + 0.2 * targets["graphics_quality"]
             + rng.normal(0, 1.5), 0, 100)
        set_("locomotion_speed", t, 0.8 * own("locomotion_speed", t) + 0.2 * targets["locomotion_speed"]
             + rng.normal(0, 0.1), 0.3, 6)
        set_("field_of_view", t, 0.8 * own("field_of_view", t) + 0.2 * targets["field_of_view"]
             + rng.normal(0, 1.0), 50, 120)
        r_eq = 0.6 * X["graphics_quality"][t] + 4 * X["scene_motion"][t]
        set_("render_load", t, 0.5 * own("render_load", t) + 0.5 * r_eq + rng.normal(0, 2.0), 0, 100)
        set_("frame_rate", t, 0.5 * own("frame_rate", t) + 0.5 * (120 - 0.7 * X["render_load"][t - 1])
             + rng.normal(0, 1.5), 20, 144)
        set_("latency", t, 0.4 * own("latency", t) + 0.6 * (45 - 0.35 * X["frame_rate"][t]) + rng.normal(0, 0.8), 2)
        set_("headset_temp", t, 0.8 * own("headset_temp", t) + 0.2 * (28 + 0.12 * X["render_load"][t - 1])
             + rng.normal(0, 0.2))
        v_eq = (1.0 * X["locomotion_speed"][t - 1] + 0.3 * X["scene_motion"][t]
                + 0.04 * (X["field_of_view"][t - 1] - 90))
        set_("vection", t, 0.5 * own("vection", t) + 0.5 * v_eq + rng.normal(0, 0.2))
        d_eq = 0.9 * X["vection"][t - 1] + 0.12 * X["latency"][t - 1]
        set_("discomfort", t, 0.8 * own("discomfort", t) + 0.2 * d_eq + rng.normal(0, 0.15))
        # sickness risk is estimated per minute (e.g. from in-headset comfort ratings), so it carries some
        # measurement noise and is not an exact copy of discomfort
        risk[t] = 1 / (1 + np.exp(-(-4.2 + 0.9 * (X["discomfort"][t] - 5.5) + rng.normal(0, 0.4))))
        if rng.random() < risk[t]:
            events.append((t, "sickness_report", "user paused the session feeling unwell"))

    df = pd.DataFrame(X)
    df.insert(0, "timestamp", pd.Timestamp("2026-11-01") + pd.to_timedelta(np.arange(n), "min"))
    df[OUTCOME] = risk
    ev = pd.DataFrame(events, columns=["step", "event", "detail"])
    ev.insert(0, "timestamp", df["timestamp"].iloc[ev["step"]].values if len(ev) else [])
    return df, ev


def outcome_rate(do: dict | None = None, n_runs: int = 20, n_steps: int = 1000, seed0: int = 1000):
    """Ground truth: average sickness risk per minute over many simulated sessions, with the same seeds
    with and without the intervention."""
    return float(np.mean([simulate(n_steps, seed=seed0 + k, do=do)[0][OUTCOME].iloc[100:].mean()
                          for k in range(n_runs)]))
