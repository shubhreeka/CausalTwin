# CausalTwin: AI That Discovers *Why* a Machine Is Failing

> SpectoV National Hackathon (SNH'26), AI track, challenge **SNH-AI-01**.
>
> **▶ Live demo: [causal-twin-ai.streamlit.app](https://causal-twin-ai.streamlit.app)** (if it shows "this app is
> asleep", click the button to wake it; that takes about a minute)

Most predictive-maintenance AI answers *"will this machine fail?"*. CausalTwin answers the harder and more useful
question: ***"what should we change to stop it from failing?"*** It separates sensors that merely move together with
failures from the variables that actually cause them, simulates "what-if" interventions, and recommends the
**smallest change** that brings failure risk below a safe level.

## Architecture

![CausalTwin architecture](docs/architecture.png)

Five stages, one engine for every system: **data** (two simulated digital twins with a hidden true causal graph, or
your own CSV) → **prepare** (time-of-day context) → **discover causes** (PCMCI+ in two stages) → **reason**
(link confidence, a counterfactual what-if model, smallest-fix search, change monitor) → **explain** (one-screen
diagnosis and a five-tab dashboard). The hidden truth is used only to score the AI, never as an input.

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

Two pieces of background knowledge are added (Day 4):
- **Time of day as context.** Load follows the shift schedule and ambient temperature follows the sun, so both
  move with the hour. "Time of day" is a common cause, and it is observed, in the timestamp. It is given to
  PCMCI+ as context (sin/cos of the hour), so the shared rhythm is explained away instead of becoming false links.
- **The outcome is a sink.** Failure risk does not cause sensor readings. The sensor graph is learned first, and
  the direct causes of the outcome are found in a second stage. This matters because the outcome is an exact
  formula of its causes: conditioning on it together with one cause "explains" the other completely and hides
  all of that cause's own causes. That was found as an instability in the confidence check, below.

![Causal discovery vs correlation](docs/day2_discovery.png)

| Scored against the hidden true graph | Correlation baseline | PCMCI+ (Day 2) | **PCMCI+ with context (Day 4)** |
|---|---|---|---|
| Links found | 19 | 13 | **10** |
| False links | 10 | 3 | **0** |
| Real links recovered (recall) | 9 / 10 | 10 / 10 | **10 / 10** |
| Precision | 0.47 | 0.77 | **1.00** |
| F1 | 0.62 | 0.87 | **1.00** |
| Wrongly ties humidity to failure | yes | no | **no** |
| Finds the cooling lever (coolant → motor) | **missed** (r = −0.26) | found | **found** |

Correlation both invents false causes (humidity) and *misses a real lever*: the effect of coolant flow is
masked by the other heat sources. The three false links of the Day-2 version (load – ambient temperature and two
via bearing wear) all came from the shared daily rhythm; with time of day as context they disappear.

## How much to trust each link

A causal map is only useful if you know which arrows to rely on. CausalTwin re-learns the map 30 times, each
time **hiding a random 20 % of the days**, and counts how often each link comes back. Whole days are hidden so
the time order inside every remaining day stays intact.

![Link confidence](docs/day4_confidence.png)

- Factory motor: all 10 real links come back in **100 %** of re-runs; the most frequent false link appears in 20 %.
- VR comfort: all 11 real links at **100 %**; the twin's one false link (field of view → render load) at **30 %**,
  so the confidence check flags exactly the link that is wrong.

Confidence measures *stability*, not truth: a link created by an unmeasured common cause can be perfectly
stable. That is why the time-of-day context comes first: in an earlier test without it (Tigramite's block
bootstrap), the false load – ambient link came back in 73–93 % of resamples.

## When the machine changes: the dynamic causal map

A map learned last month can be wrong today. In a 45-day simulation a **coolant leak on day 30** makes the pump
move far less coolant (the true pump → flow gain drops from 0.25 to 0.09 L/min per %). CausalTwin learns the map
on the healthy first 29 days, then re-measures every link's effect size on a sliding 3-day window.

![Regime change](docs/day4_regime_change.png)

| | Before the leak | After the leak |
|---|---|---|
| Pump → coolant flow effect (CausalTwin) | 0.251 | **0.076** (−70 %) |
| Other links | stable | stable (no other link moved ≥ 30 %) |
| "Pump +20 %": CausalTwin / truth | −50.7 % / −50.6 % | **−19.7 % / −19.8 %** |
| "Load −10 %": CausalTwin / truth | −59.8 % / −61.8 % | −57.4 % / −56.8 % |
| Smallest fix to halve risk | load −7.5 % (or pump +19.7 %) | load −8.2 %; **no pump-only fix within ±30 %** |

The change is flagged in the first window that ends after the leak (day 30.5), and only the pump → coolant
link is flagged. A single map learned on all 45 days mixes the two machines and misses the pump → coolant link
completely (F1 0.86), which is why the monitor keeps a healthy reference map and tracks effect sizes over time.

**No false alarms.** A link is flagged only if its strength moves by at least 30 % *and* the jump is at least
4 times the link's normal window-to-window wobble. Weak links wobble a lot: on the healthy twins, without this
check, noise alone produced "changes" of +93 % (factory) and −51 % (VR) with a signal-to-noise of only 1 to 3.2.
The leak scores about 6. With the check, both healthy twins raise no alarm and the leak is still caught on day
30.5 (tested in `tests/test_day5.py`).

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

## The answer first: one-screen diagnosis

The dashboard opens on a diagnosis, before any chart. Pick a twin at the top of the page (VR headset comfort or
factory motor, or upload your own CSV), and CausalTwin answers three questions straight from the learned causal map:

| | VR headset comfort | Factory motor |
|---|---|---|
| **What really drives it** | sickness risk ← discomfort; the settings that reach it: field of view, locomotion speed, graphics quality | failure risk ← vibration, motor temp; the settings that reach it: pump speed, load |
| **Red herring** | headset temperature: correlation +0.37 with sickness risk, but no causal path | cabinet humidity: correlation +0.55 with failure risk (3rd strongest of 9), but no causal path |
| **Smallest fix for a 40 % cut** | field of view −17.6 % (1.67 % → 1.00 %) | load −5.6 % (0.77 % → 0.46 %) |

The red herring is the variable most correlated with the outcome that has *no* directed path to it in the learned
map: exactly what a correlation dashboard would blame, and exactly what would not help. The default results are
computed once (`scripts/06_precompute.py`) so the hosted app opens instantly; any other setting is computed live.

## Data: where it comes from, and using your own

| Dataset | File | Rows | Source |
|---|---|---|---|
| Factory motor | `data/machine_30days.csv` (+ `events_30days.csv`) | 4,320 (30 days, 10-min steps) | `causaltwin/simulator.py` |
| Factory motor with coolant leak on day 30 | `data/machine_leak_45days.csv` (+ `events_leak_45days.csv`) | 6,480 (45 days) | `causaltwin/simulator.py` |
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
- [x] **Day 4:** time-of-day context and two-stage discovery (F1 1.00), link confidence, dynamic graph under a coolant leak, change monitor in the dashboard
- [x] **Day 5:** one-screen diagnosis (real causes, red herring, smallest fix), twin switch with VR first, saved default results for an instant first screen, pinned requirements for deployment
- [x] **Day 6:** live deployment, false-alarm guard for the change monitor, architecture diagram
- [ ] Demo video

## Project structure

```
causaltwin/simulator.py      digital twin (SCM), interventions, ground-truth graph
causaltwin/discovery.py      PCMCI+ causal discovery (time-of-day context, two stages), link confidence, correlation baseline, scoring
causaltwin/dynamic.py        sliding-window effect sizes and change detection (dynamic causal map)
causaltwin/model.py          causal model fitted on the learned graph, counterfactual what-if engine
causaltwin/recommend.py      smallest-intervention search and plain-English explanations
causaltwin/vr_simulator.py   second system: VR comfort twin (cybersickness)
causaltwin/systems.py        registry of demo systems used by the dashboard
causaltwin/diagnose.py       one-screen diagnosis: direct causes, red herring, smallest fix
causaltwin/precomputed.py    saved default results so the hosted dashboard opens instantly
precomputed/                 those saved results (regenerate with scripts/06_precompute.py)
app.py                       Streamlit dashboard
scripts/01_correlation_trap.py   Day-1 experiment (figure + JSON in docs/)
scripts/02_discovery.py      Day-2 experiment (figure + JSON in docs/)
scripts/03_what_if.py        Day-3 experiment (figure + JSON in docs/)
scripts/04_vr_twin.py        VR comfort twin experiment (data, figure + JSON)
scripts/05_confidence_and_change.py   Day-4 experiment: link confidence and the coolant-leak monitor
scripts/06_precompute.py     saves the dashboard's default causal maps and diagnoses
scripts/07_architecture.py   draws docs/architecture.png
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
python scripts/05_confidence_and_change.py   # about 2 minutes
python scripts/06_precompute.py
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
