# CausalTwin: AI That Discovers *Why* a Machine Is Failing

> SpectoV National Hackathon (SNH'26), AI track, challenge **SNH-AI-01**. Work in progress (build phase 1–6 Dec 2026).

Most predictive-maintenance AI answers *"will this machine fail?"*. CausalTwin answers the harder and more useful
question: ***"what should we change to stop it from failing?"*** It separates sensors that merely move together with
failures from the variables that actually cause them, simulates "what-if" interventions, and recommends the
**smallest change** that brings failure risk below a safe level.

## The problem

| Who | Pain |
|---|---|
| Plant and maintenance engineers | Dashboards show dozens of sensors that rise before failures; acting on the wrong one wastes money and downtime |
| Reliability / operations teams | ML models give a failure probability but no safe, actionable fix |
| Cloud, energy and logistics operators | Same issue: many correlated signals, few real levers |

A correlation is not a lever. In the digital twin used here, **cabinet humidity is the 3rd most correlated signal
with failure (r = 0.55), yet reducing it has exactly zero effect**, because humidity and motor heat share a common
cause, the ambient temperature (a *confounder*).

![Correlation vs real effect](docs/day1_correlation_trap.png)

| 10 % change | Correlation with risk | **Real effect on failure risk** |
|---|---|---|
| Humidity −10 % | 0.55 | **0 %** |
| Load −10 % | 0.50 | **−62 %** |
| Pump speed +10 % | 0.26 | **−30 %** |

## The digital twin (ground truth)

A simulated coolant-pumped motor, one row every 10 minutes, built as a **structural causal model**: every variable
is computed from its direct causes plus noise, so the true causal graph is known and every claim CausalTwin makes
can be checked.

```
ambient_temp ──► humidity            (decoy: no effect on the motor)
ambient_temp ──► motor_temp ──┐
load ──────────► motor_temp   ├──► failure risk
load ──────────► vibration ◄──┤
pump_speed ──► coolant_flow ──► motor_temp (cooling, 10-min delay)
pump_speed ──► pressure       (decoy: side effect)
vibration ⇄ bearing_wear      (wear feedback, reset by maintenance)
```

Data produced: 9 sensor time series, the true failure risk, and an **event log** (failures, high-temperature alarms,
scheduled maintenance, coolant leaks). A coolant-leak scenario changes the physics mid-stream to test whether the
causal graph updates itself.

## Causal discovery: learning the map from data alone

CausalTwin is given only the sensor table, never the true graph. It learns the cause-and-effect map with
**PCMCI+** (Runge, 2020), a time-series causal-discovery algorithm: a link A → B is kept only if A still explains
B *after* accounting for every other variable that could (conditional-independence testing with partial
correlation, lags up to 20 minutes, α = 0.01). A correlation map is the baseline.

![Causal discovery vs correlation](docs/day2_discovery.png)

| Scored against the hidden true graph | Correlation baseline | **PCMCI+** |
|---|---|---|
| Links found | 19 | 13 |
| False links | 10 | **3** |
| Real links recovered (recall) | 9 / 10 | **10 / 10** |
| Precision | 0.47 | **0.77** |
| F1 | 0.62 | **0.87** |
| Wrongly ties humidity to failure | yes | **no** |
| Finds the cooling lever (coolant → motor) | **missed** (r = −0.26) | found |

Correlation both invents false causes (humidity) and *misses a real lever*: the effect of coolant flow is
masked by the other heat sources. The three weak false links PCMCI+ keeps (strength ≈ 0.04) come from the
shared daily rhythm of load and ambient temperature, a hidden "time of day" variable; Day 4's confidence
layer is designed to flag such low-stability links.

## What-if simulator and smallest fix

The learned graph becomes a **causal model**: one equation per variable, fitted using only the causes PCMCI+
found. What-if questions are answered by **counterfactual replay** (Pearl's abduction, action, prediction):

1. **Abduction:** run the real history through the equations and keep each step's unexplained part
   (weather gusts, operator actions, sensor noise).
2. **Action:** apply the change, e.g. pump speed 10 % above its natural value (the *do*-operation).
3. **Prediction:** recompute the history with the same unexplained parts, so the only difference is the change.
   Effects travel only along causal arrows, so changing humidity cannot reach failure risk.

![What-if predictions vs truth](docs/day3_what_if.png)

| Predicted change in failure risk | Ground truth | **CausalTwin** | Standard ML model | Correlation |
|---|---|---|---|---|
| Humidity −10 % | 0 % | **0 %** | 0 % | −62 % ❌ |
| Load −10 % | −62 % | **−61 %** | 0 % ❌ | −71 % |
| Pump +10 % | −30 % | **−30 %** | 0 % ❌ | −28 % |
| Pump +20 % | −51 % | **−50 %** | 0 % ❌ | −48 % |
| Mean error | – | **0.5 pts** | 36 pts | 17 pts |

A standard ML model (risk regressed on all sensors) predicts failures well, yet calls the real levers useless:
their effect travels *through* motor temperature, which the model already uses. Correlation believes in the decoy.

**Recommender.** For a safety goal (e.g. halve failure risk) CausalTwin searches single levers and pairs of levers
for the cheapest change, rejects levers with no causal path to failure, and explains each option:

> *Lower load by 7.5 %. It works through load → vibration → failure_risk and load → motor_temp → failure_risk.
> Expected side effects: motor temp −2.43 °C, vibration −0.18 mm/s. Failure risk falls from 0.78 % to 0.39 % per
> 10-minute step (−50 %).*  (Ground truth: −51 %.)

Humidity is rejected: *no causal path to failure*. Costs per lever (energy, lost production) can be set in the dashboard.

## Same engine, a different world: the VR comfort twin

To show that CausalTwin is general, the identical engine (no code changes) is run on a second simulated system:
**cybersickness in VR**, one of the biggest barriers to VR adoption and especially relevant for assistive and
training VR. One row = one minute of headset telemetry: scene motion, graphics quality, render load, frame rate,
latency, headset temperature, locomotion speed, field of view, vection (felt self-motion), discomfort and
sickness risk.

The traps: a **warm headset** is correlated with sickness (r = 0.37) because heavy scenes heat the headset *and*
drop the frame rate, yet cooling it changes nothing. **Field of view** looks only moderately related (r = 0.34),
yet it is the strongest lever.

![VR comfort twin](docs/vr_twin.png)

| VR comfort twin | Correlation | **CausalTwin** |
|---|---|---|
| Causal map F1 (false links) | 0.45 (27 false) | **0.96 (1 false)** |
| "Cool the headset by 10 %" | −74 % sickness ❌ | **0 %** (truth: 0 %) |
| "Narrow field of view by 10 %" | −33 % | **−25 %** (truth: −25 %) |
| Smallest fix for −40 % sickness | – | **Narrow field of view by 17.8 %** (truth: −40 %); headset temperature rejected |

## Data: where it comes from, and using your own

| Dataset | File | Rows | Source |
|---|---|---|---|
| Factory motor | `data/machine_30days.csv` (+ `events_30days.csv`) | 4,320 (30 days, 10-min steps) | `causaltwin/simulator.py` |
| VR sessions | `data/vr_sessions.csv` (+ `vr_events.csv`) | 4,000 (66 h, 1-min steps) | `causaltwin/vr_simulator.py` |

Both are generated by the included simulators (structural causal models with a known true graph), as the
challenge requires simulated data; no external dataset is used. Simulated data is what makes the claims checkable:
every discovered link and every predicted effect is compared with the truth.

**New data.** The engine only needs a table with one row per time step and one numeric column per variable. In
the dashboard choose *Upload your own data (CSV)*, pick the outcome to reduce and the variables you can control;
CausalTwin learns the causal map, fits the model and recommends the smallest fix. (Without a known true graph the
scores are not available, which is why the demos use simulators.)

## Roadmap (build phase)

- [x] **Day 1:** digital twin with known causal structure, event log, intervention (`do`) engine, correlation-trap experiment, tests
- [x] **Day 2:** causal discovery (PCMCI+) vs correlation baseline, scored against the true graph
- [x] **Day 3:** causal model, what-if simulator, minimal-intervention recommender, first dashboard
- [ ] **Day 4:** confidence (bootstrap stability), dynamic graph under a regime change, explanations
- [ ] **Day 5:** interactive dashboard and live deployment
- [ ] **Day 6:** documentation and demo video

## Project structure

```
causaltwin/simulator.py      digital twin (SCM), interventions, ground-truth graph
causaltwin/discovery.py      PCMCI+ causal discovery, correlation baseline, scoring
causaltwin/model.py          causal model fitted on the learned graph, counterfactual what-if engine
causaltwin/recommend.py      smallest-intervention search and plain-English explanations
causaltwin/vr_simulator.py   second system: VR comfort twin (cybersickness)
causaltwin/systems.py        registry of demo systems used by the dashboard
app.py                       Streamlit dashboard
scripts/01_correlation_trap.py   Day-1 experiment (figure + JSON in docs/)
scripts/02_discovery.py      Day-2 experiment (figure + JSON in docs/)
scripts/03_what_if.py        Day-3 experiment (figure + JSON in docs/)
scripts/04_vr_twin.py        VR comfort twin experiment (data, figure + JSON)
tests/                       automated checks (python -m pytest)
data/                        generated sensor and event data
```

## Run

```bash
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
python scripts/01_correlation_trap.py
python scripts/02_discovery.py
python scripts/03_what_if.py
python scripts/04_vr_twin.py
python -m pytest
streamlit run app.py              # opens the dashboard in the browser
```

## Disclosure of tools

Open-source libraries: NumPy, pandas, SciPy, scikit-learn, Tigramite (PCMCI causal discovery), NetworkX, Plotly,
Matplotlib, Streamlit. Data: fully simulated by the included digital twin (no external dataset). AI coding assistance
(Claude) was used during development; the design, experiments and results were reviewed and are explained by the author.

## Author

**Shubhreeka Saxena**, B.Tech AI & ML, VIPS-TC (GGSIPU)
[LinkedIn](https://www.linkedin.com/in/shubhreeka-saxena/) · [GitHub](https://github.com/shubhreeka)
