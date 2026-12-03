"""CausalTwin dashboard.  Run:  streamlit run app.py"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from causaltwin.discovery import discover_correlation, discover_pcmci, is_probability, score
from causaltwin.model import CausalModel, correlation_what_if, ml_what_if
from causaltwin.recommend import explain, recommend
from causaltwin.systems import SYSTEMS

GREEN, RED, GREY = "#2d8a5f", "#d0453f", "#8a8f99"
UPLOAD = "Upload your own data (CSV)"

st.set_page_config(page_title="CausalTwin", page_icon="🔗", layout="wide")


# ---------------- data and models (cached) ----------------
@st.cache_data(show_spinner=False)
def simulate_system(system_key: str, n_steps: int, seed: int):
    return SYSTEMS[system_key].simulate(n_steps, seed)


@st.cache_data(show_spinner=False)
def learn_graph(df: pd.DataFrame, alpha: float, tau_max: int, outcome: str):
    return discover_pcmci(df, tau_max=tau_max, alpha=alpha, outcome=outcome)


@st.cache_resource(show_spinner=False)
def fit_model(_df, key, _links, tau_max, outcome):
    return CausalModel(_df, _links, tau_max=tau_max, outcome=outcome)


def pretty(v: str) -> str:
    return v.replace("_", " ").capitalize()


def graph_dot(links, labels, outcome, truth=None):
    """Graphviz picture of the causal map. Green = matches the true graph, red dashed = false link."""
    true_pairs = {frozenset((c, e)) for c, e, _ in truth} if truth else None
    lines = ['digraph G { rankdir=TB; bgcolor="transparent"; node [shape=box, style="rounded,filled", '
             'fontname="Helvetica", fontsize=11, color="#55595f", fillcolor="#eef0f3"]; '
             'edge [fontname="Helvetica", fontsize=9];']
    for v, name in labels.items():
        fill = "#ffe2b8" if v == outcome else "#eef0f3"
        lines.append(f'"{v}" [label="{name}", fillcolor="{fill}"];')
    seen = set()
    for e in links:
        a, b = e["cause"], e["effect"]
        if a == b or frozenset((a, b)) in seen:
            continue
        seen.add(frozenset((a, b)))
        ok = true_pairs is None or frozenset((a, b)) in true_pairs
        color, style = (GREEN, "solid") if ok else (RED, "dashed")
        lag = f"{e['lag']} step{'s' if e['lag'] > 1 else ''} later" if e["lag"] else "same step"
        arrow = "normal" if e.get("directed", True) else "none"
        lines.append(f'"{a}" -> "{b}" [color="{color}", style={style}, label="{e["strength"]:+.2f}, {lag}", '
                     f'arrowhead={arrow}, penwidth={1 + 4 * min(abs(e["strength"]), 0.6):.1f}];')
    lines.append("}")
    return "\n".join(lines)


# ---------------- sidebar: choose the system ----------------
st.sidebar.title("🔗 CausalTwin")
st.sidebar.caption("AI that finds *why* something goes wrong, and the smallest fix.")
choice = st.sidebar.selectbox("System", list(SYSTEMS) + [UPLOAD])

events = pd.DataFrame(columns=["timestamp", "step", "event", "detail"])
if choice != UPLOAD:
    sys_ = SYSTEMS[choice]
    st.sidebar.caption(sys_.description)
    amount = st.sidebar.slider(f"History length ({sys_.unit_label})", max(sys_.default_units // 3, 5),
                               sys_.default_units * 2, sys_.default_units)
    seed = int(st.sidebar.number_input("Simulation seed", 0, 999, 0))
    df, events = simulate_system(choice, amount * sys_.steps_per_unit, seed)
    outcome, labels, units = sys_.outcome, sys_.labels, sys_.units
    outcome_label, step_label = sys_.outcome_label, sys_.step_label
    lever_desc, truth, default_plot = sys_.levers, sys_.true_graph(), sys_.default_plot
    data_key = (choice, amount, seed)
else:
    st.sidebar.caption("One row per time step, one numeric column per sensor or setting. "
                       "Tip: download a demo dataset from the Data tab of a simulated system to try this.")
    file = st.sidebar.file_uploader("CSV file", type="csv")
    if file is None:
        st.title("CausalTwin")
        st.info("Upload a CSV in the sidebar to analyse your own system.")
        st.stop()
    df = pd.read_csv(file)
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if len(numeric) < 3:
        st.error("The file needs at least 3 numeric columns.")
        st.stop()
    outcome = st.sidebar.selectbox("What should go down? (outcome)", numeric, index=len(numeric) - 1)
    lever_cols = st.sidebar.multiselect("What can you control? (levers)", [c for c in numeric if c != outcome])
    df = df[[c for c in df.columns if c in numeric or "time" in c.lower() or "date" in c.lower()]]
    labels = {c: pretty(c) for c in numeric}
    units, lever_desc, truth = {}, {c: "" for c in lever_cols}, None
    outcome_label, step_label = pretty(outcome), "step"
    default_plot = [outcome] + lever_cols[:3]
    data_key = (file.name, file.size)

with st.sidebar.expander("Discovery settings"):
    alpha = st.select_slider("Significance level α", [0.001, 0.005, 0.01, 0.05], 0.01)
    tau_max = st.slider("Longest delay considered (steps)", 1, 4, 2)

with st.spinner("Learning the cause-and-effect map from the data (PCMCI+)…"):
    links = learn_graph(df, alpha, tau_max, outcome)
model = fit_model(df, (data_key, alpha, tau_max), links, tau_max, outcome)
prob = is_probability(df[outcome])
fmt = (lambda x: f"{100 * x:.2f} %") if prob else (lambda x: f"{x:.3g}")
xaxis = df["timestamp"] if "timestamp" in df else pd.Series(np.arange(len(df)))

st.title(f"CausalTwin: why does {outcome_label.lower()} rise, and what is the smallest fix?")
tab_data, tab_graph, tab_whatif, tab_rec = st.tabs(
    ["1 · Data", "2 · Causal map", "3 · What-if simulator", "4 · Smallest fix"])

# ---------------- 1. data ----------------
with tab_data:
    counts = events["event"].value_counts()
    c = st.columns(4)
    c[0].metric("Rows", f"{len(df):,}", f"one per {step_label}", delta_color="off")
    c[1].metric("Variables", len(labels))
    c[2].metric(f"Average {outcome_label.lower()}", fmt(df[outcome].mean()))
    c[3].metric("Logged events", int(counts.sum()) if len(counts) else 0)
    chosen = st.multiselect("Variables to plot", list(labels), [v for v in default_plot if v in labels],
                            format_func=labels.get)
    fig = go.Figure()
    for v in chosen:
        y = df[v] * 100 if (v == outcome and prob) else df[v]
        fig.add_trace(go.Scatter(x=xaxis, y=y, name=labels[v], mode="lines", line=dict(width=1)))
    bad = events[events["event"].isin(["failure", "sickness_report"])]
    if len(bad):
        fig.add_trace(go.Scatter(x=bad["timestamp"], y=[0] * len(bad), mode="markers", name=bad["event"].iloc[0],
                                 marker=dict(symbol="x", color=RED, size=8)))
    fig.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h"))
    st.plotly_chart(fig, use_container_width=True)
    with st.expander(f"Correlation with {outcome_label.lower()} (what a normal dashboard shows)"):
        corr = df[[v for v in labels if v != outcome]].corrwith(df[outcome]).sort_values(key=abs, ascending=False)
        st.bar_chart(corr.rename(index=labels))
        st.caption("Strong correlation does not mean cause. The next tabs show which of these really matter.")
    if len(events):
        with st.expander("Event log"):
            st.dataframe(events, use_container_width=True, height=250)
    st.download_button("⬇ Download this dataset (CSV)", df.to_csv(index=False).encode(),
                       f"causaltwin_{outcome}.csv", "text/csv")

# ---------------- 2. causal map ----------------
with tab_graph:
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Cause-and-effect map learned from the data")
        st.graphviz_chart(graph_dot(links, labels, outcome, truth), use_container_width=True)
        st.caption("Arrow = 'causes'. Label = strength and delay. Thicker = stronger."
                   + (" Green = confirmed by the simulator's hidden true graph, red dashed = false link."
                      if truth else ""))
    with right:
        if truth:
            st.subheader("How good is it?")
            s_p, s_c = score(links, truth), score(discover_correlation(df, tau_max=tau_max, outcome=outcome), truth)
            st.dataframe(pd.DataFrame({
                "Correlation map": [s_c["n_found"], s_c["n_found"] - s_c["correct"],
                                    f"{s_c['correct']}/{s_c['n_true']}", f"{s_c['f1']:.2f}"],
                "CausalTwin (PCMCI+)": [s_p["n_found"], s_p["n_found"] - s_p["correct"],
                                        f"{s_p['correct']}/{s_p['n_true']}", f"{s_p['f1']:.2f}"]},
                index=["Links found", "False links", "Real links found", "F1 score"]), use_container_width=True)
        st.info("**How it works.** For every pair of variables, PCMCI+ asks: *are they still related after "
                "accounting for everything else?* If two variables move together only because a third one "
                "drives both, the link vanishes once the third is known, and it is removed.")
        with st.expander("Learned equations"):
            for d in model.describe():
                terms = ", ".join(f"{labels.get(t['cause'], t['cause'])} ({t['coef']:+.3f}, lag {t['lag']})"
                                  for t in d["causes"])
                st.markdown(f"**{labels.get(d['variable'], d['variable'])}** ← "
                            f"{terms or 'external (no causes in the data)'} · fit R² {d['fit_r2']:.2f}")

# ---------------- 3. what-if ----------------
with tab_whatif:
    st.subheader("What would happen if we changed something?")
    st.caption("Counterfactual replay of the most recent quarter of the data: everything else happens exactly as "
               "it did, only your change is different. Effects can travel only along the arrows of the causal map.")
    if not lever_desc:
        st.info("Choose the variables you can control in the sidebar.")
    else:
        cols = st.columns(len(lever_desc))
        changes = {v: cols[i].slider(f"{labels[v]} change (%)", -30, 30, 0, key=f"wi_{v}")
                   for i, v in enumerate(lever_desc)}
        do = {v: ("scale", 1 + p / 100) for v, p in changes.items() if p}
        if not do:
            st.info("Move a slider to run a what-if.")
        else:
            r = model.what_if(do)
            m = st.columns(4)
            m[0].metric(f"{outcome_label} before", fmt(r["risk_before"]))
            m[1].metric(f"{outcome_label} after", fmt(r["risk_after"]), f"{r['risk_change_pct']:+.1f} %",
                        delta_color="inverse")
            m[2].metric("Standard ML model says", f"{round(ml_what_if(df, do, outcome), 1) + 0:+.1f} %",
                        help="regression on all variables")
            m[3].metric("Correlation says", f"{round(correlation_what_if(df, do, outcome), 1) + 0:+.1f} %",
                        help="regression on the changed variables only")
            b, a = r["series_before"], r["series_after"]
            k = 100 if prob else 1
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=xaxis.iloc[-len(b):], y=k * b[outcome], name="as it happened",
                                     line=dict(color=GREY, width=1)))
            fig.add_trace(go.Scatter(x=xaxis.iloc[-len(b):], y=k * a[outcome], name="with your change",
                                     line=dict(color=GREEN, width=1)))
            fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h"),
                              yaxis_title=outcome_label + (" (%)" if prob else ""))
            st.plotly_chart(fig, use_container_width=True)
            eff = pd.DataFrame([{"variable": labels.get(v, v), "before": e["before"], "after": e["after"],
                                 "change": e["change"], "unit": units.get(v, "")}
                                for v, e in r["effects"].items()
                                if v != outcome and abs(e["change"]) > 0.02 * model.data[v].std()])
            st.markdown("**Downstream effects** (averages over the replayed period)")
            if eff.empty:
                st.write("Nothing else changes: nothing in the causal map depends on what you changed.")
            else:
                st.dataframe(eff.round(3), use_container_width=True, hide_index=True)
            dead = [labels[v] for v in do if not model.reaches(v)]
            if dead:
                st.warning(f"{', '.join(dead)}: no causal path to {outcome_label.lower()} in the learned map, so "
                           "changing it cannot change the outcome, however strongly it is correlated.")

# ---------------- 4. recommendation ----------------
with tab_rec:
    st.subheader("Smallest change that reaches your goal")
    if not lever_desc:
        st.info("Choose the variables you can control in the sidebar.")
    else:
        goal = st.slider(f"Cut {outcome_label.lower()} by (%)", 10, 80, 40, 5)
        st.caption("Cost of each 1 % change (raise a cost to make that lever less attractive):")
        cols = st.columns(len(lever_desc))
        costs = {v: cols[i].number_input(labels[v], 0.1, 10.0, 1.0, 0.1, key=f"cost_{v}", help=desc or None)
                 for i, (v, desc) in enumerate(lever_desc.items())}
        if st.button("Find the smallest fix", type="primary"):
            with st.spinner("Searching interventions through the causal model…"):
                rec = recommend(model, reduce_risk_by=goal / 100, levers=costs)
            if not rec["options"]:
                st.error("No combination within ±30 % reaches this goal. Try a smaller goal.")
            for i, o in enumerate(rec["options"]):
                with st.container(border=True):
                    head = " + ".join(f"{labels[v]} {p:+.1f} %" for v, p in o["changes_pct"].items())
                    st.markdown(f"{'🥇 **Best:** ' if i == 0 else f'**Option {i + 1}:** '}{head} · "
                                f"cost {o['cost']:.1f}")
                    st.write(explain(o, units, outcome_label, step_label, as_percent=prob))
            for v, why in rec["rejected"].items():
                st.warning(f"**{labels[v]}** rejected as a lever: {why}.")
