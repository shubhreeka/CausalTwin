"""A simulated industrial machine whose true cause-and-effect structure is known.

Why a simulator?
    To prove that a causal AI finds *real* causes, we need data where the real causes are known.
    This module is a small structural causal model (SCM): every variable is computed from its
    direct causes (its "parents") plus random noise, one time step (10 minutes) at a time.

The machine (one coolant-pumped motor on a production line):

    ambient_temp  --> humidity                 (hot air holds more moisture)
    ambient_temp  --> motor_temp               (hot room = hotter motor)
    load          --> motor_temp, vibration    (more production = more heat and shaking)
    pump_speed    --> coolant_flow --> motor_temp   (cooling)
    pump_speed    --> pressure                 (harmless side effect)
    vibration     --> bearing_wear --> vibration    (wear makes shaking worse, and vice versa)
    motor_temp, vibration --> failure risk     (the only direct causes of failure)

The trap: humidity has NO effect on the motor, but it rises and falls with ambient temperature,
which does. So humidity is strongly *correlated* with failure without *causing* it.

Interventions ("what-if") are done with `do(...)`: the structural equation of a variable is
replaced by the chosen value, exactly as in Pearl's do-calculus.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

STEP_MINUTES = 10
STEPS_PER_DAY = 24 * 60 // STEP_MINUTES  # 144

SENSORS = ["ambient_temp", "humidity", "load", "pump_speed", "coolant_flow", "motor_temp",
           "vibration", "bearing_wear", "pressure"]
CONTROLLABLE = {"load": "production load (%)", "pump_speed": "coolant pump speed (%)",
                "humidity": "cabinet humidity (%, via dehumidifier)"}
UNITS = {"ambient_temp": "°C", "humidity": "%", "load": "%", "pump_speed": "%", "coolant_flow": "L/min",
         "motor_temp": "°C", "vibration": "mm/s", "bearing_wear": "index", "pressure": "bar"}


@dataclass
class MachineParams:
    """Strengths of every causal link. Changing these changes the 'physics' of the machine."""
    ambient_to_humidity: float = 1.8      # % humidity per degree above 25 C
    ambient_to_motor: float = 0.9         # degrees of motor temperature per degree of ambient
    load_to_motor: float = 0.45           # degrees per % load
    flow_to_motor: float = -0.55          # degrees per L/min of coolant (cooling)
    pump_to_flow: float = 0.50            # L/min per % pump speed
    pump_to_pressure: float = 0.04        # bar per % pump speed
    load_to_vibration: float = 0.035      # mm/s per % load
    wear_to_vibration: float = 1.5        # mm/s per unit of wear
    vibration_to_wear: float = 0.00012    # wear added per step per mm/s
    risk_intercept: float = -6.2          # failure risk model (logistic, per 10-minute step)
    risk_motor_temp: float = 0.20         # per degree above 80 C
    risk_vibration: float = 0.75          # per mm/s above 4.5


@dataclass
class Scenario:
    """Optional events that change the machine over time (used to test the *dynamic* graph)."""
    leak_at: int | None = None            # step at which a coolant leak starts
    leak_pump_gain: float = 0.18          # pump_to_flow after the leak (cooling becomes weaker)
    maintenance_every_days: float = 7.0   # scheduled bearing maintenance
    extra: dict = field(default_factory=dict)


def true_graph(params: MachineParams | None = None, scenario: Scenario | None = None):
    """The real causal links as (cause, effect, lag) tuples. lag 0 = same step, lag 1 = 10 min later.
    Self-loops (a variable depending on its own past) are listed too."""
    edges = [
        ("ambient_temp", "humidity", 0), ("ambient_temp", "motor_temp", 0),
        ("load", "motor_temp", 1), ("load", "vibration", 1),
        ("pump_speed", "coolant_flow", 1), ("pump_speed", "pressure", 0),
        ("coolant_flow", "motor_temp", 1),
        ("vibration", "bearing_wear", 1), ("bearing_wear", "vibration", 1),
    ]
    self_loops = [(v, v, 1) for v in ["ambient_temp", "humidity", "load", "pump_speed", "coolant_flow",
                                      "motor_temp", "vibration", "bearing_wear"]]
    failure_parents = [("motor_temp", "failure_risk", 0), ("vibration", "failure_risk", 0)]
    return edges + self_loops + failure_parents


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _apply(value, rule):
    """rule: ('set', v) fixes the variable; ('scale', f) multiplies its natural value; ('add', d) shifts it."""
    kind, amount = rule
    if kind == "set":
        return amount
    if kind == "scale":
        return value * amount
    if kind == "add":
        return value + amount
    raise ValueError(kind)


def simulate(n_steps: int = 4320, seed: int = 0, params: MachineParams | None = None,
             scenario: Scenario | None = None, do: dict | None = None, do_from: int = 0,
             sample_failures: bool = True):
    """Run the machine for n_steps (default 30 days) and return (sensors, events).

    do       : {variable: ('set'|'scale'|'add', amount)} interventions, active from step `do_from`.
    sensors  : DataFrame, one row per 10-minute step, all sensor readings + true failure_risk.
    events   : DataFrame of discrete events (failure, maintenance, high-temperature alarm).
    """
    p = params or MachineParams()
    sc = scenario or Scenario()
    do = do or {}
    rng = np.random.default_rng(seed)
    n = n_steps
    X = {k: np.zeros(n) for k in SENSORS}
    risk = np.zeros(n)
    events = []

    # initial state
    X["ambient_temp"][0], X["humidity"][0], X["load"][0], X["pump_speed"][0] = 25.0, 40.0, 70.0, 70.0
    X["coolant_flow"][0], X["motor_temp"][0], X["vibration"][0], X["bearing_wear"][0] = 35.0, 75.0, 3.5, 0.2
    X["pressure"][0] = 2.8
    maint_every = int(sc.maintenance_every_days * STEPS_PER_DAY)
    pump_gain = p.pump_to_flow
    pump_target = 70.0

    # For an intervened variable we also track its NATURAL path (what it would have been without the
    # intervention), so that "pump x 1.1" means 10 % above its natural value at every step, instead of
    # compounding (10 % on top of 10 % on top of ...).
    natural = {k: X[k].copy() for k in do}

    def own(name, t):
        """A variable's own previous value, on its natural path if it is being intervened on."""
        return natural[name][t - 1] if name in natural else X[name][t - 1]

    def intervene(name, t, value):
        if name in natural:
            natural[name][t] = value
            if t >= do_from:
                return _apply(value, do[name])
        return value

    for t in range(1, n):
        hour = (t % STEPS_PER_DAY) / 6.0
        day = t // STEPS_PER_DAY
        if sc.leak_at is not None and t == sc.leak_at:
            pump_gain = sc.leak_pump_gain
            events.append((t, "coolant_leak", "coolant loss reduces pump effectiveness"))

        # 1. ambient temperature: daily cycle (warmest ~15:00) + slow weather drift (not controllable)
        weather = 2.5 * np.sin(2 * np.pi * day / 9.0)
        a_nat = 25 + 6 * np.sin(2 * np.pi * (hour - 9) / 24) + weather
        X["ambient_temp"][t] = intervene("ambient_temp", t,
                                         0.8 * own("ambient_temp", t) + 0.2 * a_nat + rng.normal(0, 0.4))
        # 2. humidity: caused ONLY by ambient temperature (the decoy)
        h_nat = 40 + p.ambient_to_humidity * (X["ambient_temp"][t] - 25)
        X["humidity"][t] = intervene("humidity", t, 0.6 * own("humidity", t) + 0.4 * h_nat + rng.normal(0, 1.0))
        # 3. load: shift schedule (night 55 %, day 85 %, evening 70 %) set by production planning
        shift = 55.0 if hour < 6 else (85.0 if hour < 16 else 70.0)
        l_nat = 0.7 * own("load", t) + 0.3 * shift + rng.normal(0, 2.0)
        X["load"][t] = np.clip(intervene("load", t, l_nat), 0, 100)
        # 4. pump speed: operators occasionally change the set-point
        if rng.random() < 0.02:
            pump_target = float(rng.uniform(55, 90))
        p_nat = 0.8 * own("pump_speed", t) + 0.2 * pump_target + rng.normal(0, 1.5)
        X["pump_speed"][t] = np.clip(intervene("pump_speed", t, p_nat), 0, 100)
        # 5. coolant flow follows pump speed with a 10-minute delay
        f_nat = 0.5 * own("coolant_flow", t) + 0.5 * (pump_gain * X["pump_speed"][t - 1]) + rng.normal(0, 0.8)
        X["coolant_flow"][t] = intervene("coolant_flow", t, f_nat)
        # 6. pressure: harmless side effect of the pump
        X["pressure"][t] = intervene("pressure", t, 0.5 + p.pump_to_pressure * X["pump_speed"][t] + rng.normal(0, 0.08))
        # 7. motor temperature: heated by load and ambient, cooled by coolant flow
        m_eq = (48 + p.load_to_motor * X["load"][t - 1] + p.ambient_to_motor * (X["ambient_temp"][t] - 25)
                + p.flow_to_motor * (X["coolant_flow"][t - 1] - 35))
        X["motor_temp"][t] = intervene("motor_temp", t, 0.6 * own("motor_temp", t) + 0.4 * m_eq + rng.normal(0, 0.7))
        # 8. vibration: from load and bearing wear
        v_eq = 1.0 + p.load_to_vibration * X["load"][t - 1] + p.wear_to_vibration * X["bearing_wear"][t - 1]
        X["vibration"][t] = intervene("vibration", t, 0.5 * own("vibration", t) + 0.5 * v_eq + rng.normal(0, 0.2))
        # 9. bearing wear accumulates with vibration; maintenance resets it
        w = own("bearing_wear", t) + p.vibration_to_wear * X["vibration"][t - 1] + abs(rng.normal(0, 0.0005))
        if maint_every and t % maint_every == 0:
            w = 0.15
            events.append((t, "maintenance", "scheduled bearing replacement"))
        X["bearing_wear"][t] = intervene("bearing_wear", t, w)

        # 10. failure risk: ONLY motor temperature and vibration matter
        risk[t] = _sigmoid(p.risk_intercept + p.risk_motor_temp * (X["motor_temp"][t] - 80)
                           + p.risk_vibration * (X["vibration"][t] - 4.5))
        if X["motor_temp"][t] > 92:
            events.append((t, "alarm_high_temp", f"motor {X['motor_temp'][t]:.1f} C"))
        if sample_failures and rng.random() < risk[t]:
            events.append((t, "failure", "unplanned stop"))

    df = pd.DataFrame(X)
    df.insert(0, "timestamp", pd.Timestamp("2026-11-01") + pd.to_timedelta(np.arange(n) * STEP_MINUTES, "min"))
    df["failure_risk"] = risk
    ev = pd.DataFrame(events, columns=["step", "event", "detail"])
    ev.insert(0, "timestamp", df["timestamp"].iloc[ev["step"]].values if len(ev) else [])
    return df, ev


def failure_rate(do: dict | None = None, n_runs: int = 20, n_steps: int = 1440, scenario: Scenario | None = None,
                 params: MachineParams | None = None, seed0: int = 1000):
    """Ground-truth effect of an intervention: average failure risk per step over many simulated days.
    Same random seeds with and without the intervention, so only the intervention differs."""
    vals = []
    for k in range(n_runs):
        df, _ = simulate(n_steps, seed=seed0 + k, params=params, scenario=scenario, do=do,
                         sample_failures=False)
        vals.append(df["failure_risk"].iloc[STEPS_PER_DAY // 2:].mean())
    return float(np.mean(vals))
