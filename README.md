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
| Load −10 % | 0.50 | **−93 %** |
| Pump speed +10 % | 0.26 | **−81 %** |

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

## Roadmap (build phase)

- [x] **Day 1:** digital twin with known causal structure, event log, intervention (`do`) engine, correlation-trap experiment, tests
- [x] **Day 2:** causal discovery (PCMCI+) vs correlation baseline, scored against the true graph
- [ ] **Day 3:** causal model, what-if simulator, minimal-intervention recommender
- [ ] **Day 4:** confidence (bootstrap stability), dynamic graph under a regime change, explanations
- [ ] **Day 5:** interactive dashboard and live deployment
- [ ] **Day 6:** documentation and demo video

## Project structure

```
causaltwin/simulator.py      digital twin (SCM), interventions, ground-truth graph
causaltwin/discovery.py      PCMCI+ causal discovery, correlation baseline, scoring
scripts/01_correlation_trap.py   Day-1 experiment (figure + JSON in docs/)
scripts/02_discovery.py      Day-2 experiment (figure + JSON in docs/)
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
python -m pytest
```

## Disclosure of tools

Open-source libraries: NumPy, pandas, SciPy, scikit-learn, Tigramite (PCMCI causal discovery), NetworkX, Plotly,
Matplotlib, Streamlit. Data: fully simulated by the included digital twin (no external dataset). AI coding assistance
(Claude) was used during development; the design, experiments and results were reviewed and are explained by the author.

## Author

**Shubhreeka Saxena**, B.Tech AI & ML, VIPS-TC (GGSIPU)
[LinkedIn](https://www.linkedin.com/in/shubhreeka-saxena/) · [GitHub](https://github.com/shubhreeka)
