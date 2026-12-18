"""Streamlit dashboard: live replay, motor rig (ESP32 loop), fan -> fleet bridge, fleet, machine, analytics.

Run from the repo root (inside WSL):
    streamlit run dashboard/app.py
Settings come from params.yaml, or from the file named in the PDM_PARAMS environment variable.

Only the test period is shown: hours the model never saw during training, so what you see is honest.
The live replay streams the real hourly readings of one machine (1 simulated hour per tick).
All the logic lives in src/pdm (fleet, monitor, health, expert, analytics, rig_monitor); this file only draws.
"""

import json
import os
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from pdm.alerts import AlertSender, post_json, webhook_url
from pdm.analysis import class_separation, fit_pca, projection_sample
from pdm.analytics import confusion_table, feature_importance, per_class_scores
from pdm.anomaly import choose_k, compare, fit_detector
from pdm.bridge import (
    COMMISSIONING_H,
    FAN_PART,
    FanHourLog,
    fan_scenarios,
    load_fan_hours,
    predict_fan,
    simulate_fan_life,
)
from pdm.config import load_params
from pdm.data import COMPONENTS, SENSORS, csv_path
from pdm.features import LABEL, NO_FAILURE, feature_columns
from pdm.fleet import (
    assess_machine,
    detect_alerts,
    failures_between,
    fleet_snapshot,
    level_counts,
    machine_history,
    replay_start,
)
from pdm.health import HEALTHY_MIN, WARNING_MIN, FuzzyHealth
from pdm.monitor import failure_probability
from pdm.predict import load_bundle, predict
from pdm.rig import BANDS, FS, RIG_FEATURES, STATES
from pdm.rig_monitor import RigController, load_rig_tree, spectrum
from pdm.rig_stream import ACK_COMMAND, RESET_COMMAND, ReplayLink, SerialLink, find_boards
from pdm.split import time_split

# ---------- look ----------

# Status colors are reserved for health levels and always shown with an icon and a label.
LEVELS = {
    "critical": {"color": "#dc3c3d", "icon": "⛔"},
    "warning": {"color": "#fbb315", "icon": "⚠️"},
    "healthy": {"color": "#0aac23", "icon": "✅"},
}
LINE = "#338ced"
BAND = "rgba(51,140,237,0.10)"
GRID = "#2a2f36"
AXIS = "#474747"
MUTED = "#9c9c9c"
SENSOR_NAMES = {"volt": "Voltage (V)", "rotate": "Rotation (rpm)",
                "pressure": "Pressure (kPa)", "vibration": "Vibration (mm/s)"}
SPEEDS = {"slow (1 h every 2 s)": 2.0, "normal (1 h per second)": 1.0, "fast (2 h per second)": 0.5}
LIVE_WINDOW_H = 48

st.set_page_config(page_title="Motor predictive maintenance", page_icon="⚙️", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
h1, h2, h3 {letter-spacing: -0.01em;}
div[data-testid="stMetric"] {background: #181c22; border: 1px solid #262b33; border-radius: 10px;
                             padding: 12px 16px;}
div[data-testid="stMetricLabel"] p {color: #9c9c9c; font-size: 0.8rem; text-transform: uppercase;
                                    letter-spacing: 0.04em;}
.pill {display: inline-block; padding: 2px 10px; border-radius: 999px; font-weight: 600; font-size: 0.85rem;}
.topbar {display: flex; justify-content: space-between; align-items: baseline;
         border-bottom: 1px solid #262b33; padding-bottom: 8px; margin-bottom: 12px;}
.topbar .title {font-size: 1.6rem; font-weight: 700;}
.topbar .meta {color: #9c9c9c; font-size: 0.85rem;}
.live-dot {display: inline-block; width: 10px; height: 10px; border-radius: 50%; background: #dc3c3d;
           margin-right: 6px; animation: pulse 1.2s infinite;}
@keyframes pulse {0% {opacity: 1;} 50% {opacity: 0.25;} 100% {opacity: 1;}}
.log {font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 0.82rem; line-height: 1.6;}
.log .t {color: #9c9c9c; margin-right: 8px;}
</style>
""", unsafe_allow_html=True)


# ---------- data (cached: loaded once, reused on every rerun) ----------

@st.cache_resource
def get_bundle(path: str) -> dict:
    return load_bundle(path)


@st.cache_resource
def get_rig_tree(path: str):
    return load_rig_tree(path)


@st.cache_resource
def get_bridge(path: str):
    return load_bundle(path)["model"] if Path(path).exists() else None


@st.cache_data(show_spinner="Simulating 30 days of a fan (6 windows per hour through the ESP32 tree)...")
def get_fan_demo(bridge_path: str, rig_path: str, _model) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    _, failures, nuisances = fan_scenarios(1, 30, seed=3)[0]
    hours, fails = simulate_fan_life(get_rig_tree(rig_path), 30, failures, seed=200, nuisances=nuisances)
    t0 = hours["datetime"].iloc[0]
    mild = [(t0 + pd.Timedelta(hours=a), t0 + pd.Timedelta(hours=b), f) for a, b, f, _ in nuisances]
    return predict_fan(_model, hours), fails, mild


@st.cache_resource
def get_fuzzy() -> FuzzyHealth:
    return FuzzyHealth()


@st.cache_data
def get_test(features_path: str, test_start: str) -> pd.DataFrame:
    df = pd.read_parquet(features_path)
    return df[df["datetime"] >= pd.Timestamp(test_start)].reset_index(drop=True)


@st.cache_data
def get_failures(raw_dir: str) -> pd.DataFrame | None:
    path = csv_path(raw_dir, "failures")
    return pd.read_csv(path, parse_dates=["datetime"]) if path.exists() else None


@st.cache_data
def get_metrics(path: str) -> dict | None:
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else None


@st.cache_data
def riskiest_hour(model_path: str, _bundle: dict, _test: pd.DataFrame) -> pd.Timestamp:
    """Default time: the riskiest hour of the test period, at least 7 days in so the charts have history."""
    later = _test[_test["datetime"] >= _test["datetime"].min() + timedelta(days=7)]
    later = later if not later.empty else _test
    return later.loc[failure_probability(_bundle, later).idxmax(), "datetime"]


@st.cache_data(show_spinner="Scoring every machine (classifier, fuzzy health, expert system)...")
def get_snapshot(model_path: str, at: pd.Timestamp, _bundle: dict, _test: pd.DataFrame) -> pd.DataFrame:
    return fleet_snapshot(_bundle, _test, at, get_fuzzy())


@st.cache_data(show_spinner="Predicting the whole test period...")
def get_confusion(model_path: str, _bundle: dict, _test: pd.DataFrame) -> pd.DataFrame:
    return confusion_table(_bundle, _test)


@st.cache_resource(show_spinner="Fitting the PCA on the training period...")
def get_pca(features_path: str, split: tuple):
    """PCA fitted on the training hours only, plus PCA coordinates of a test-period sample."""
    df = pd.read_parquet(features_path)
    train, _, test_df = time_split(df, *split)
    result = fit_pca(train, feature_columns(df))
    return result, projection_sample(result, test_df, n_components=6)


@st.cache_resource(show_spinner="Fitting K-Means on the training period (no labels)...")
def get_detector(features_path: str, split: tuple):
    df = pd.read_parquet(features_path)
    train, _, _ = time_split(df, *split)
    return fit_detector(train)


@st.cache_data(show_spinner="Trying k = 2 to 8 (elbow + silhouette)...")
def get_k_scores(features_path: str, split: tuple) -> pd.DataFrame:
    df = pd.read_parquet(features_path)
    train, _, _ = time_split(df, *split)
    return choose_k(train)


@st.cache_data(show_spinner="Comparing K-Means with the Random Forest on the test period...")
def get_anomaly_report(model_path: str, features_path: str, split: tuple, _bundle: dict, _test: pd.DataFrame):
    det = get_detector(features_path, split)
    modes = det.mode(_test)
    crosstab = pd.crosstab(modes, _test[LABEL], normalize="columns")
    rf = predict(_bundle, _test) != NO_FAILURE
    table = compare(_test, {"K-Means (no labels)": det.is_anomaly(_test), "Random Forest (labels)": rf})
    return crosstab, table


@st.cache_data
def get_replay_start(model_path: str, machine: int, _bundle: dict, _test: pd.DataFrame) -> pd.Timestamp:
    return replay_start(_bundle, _test, machine)


# ---------- drawing helpers ----------

def pill(level: str) -> str:
    c = LEVELS[level]["color"]
    ink = "#0b0b0b" if level == "warning" else "#ffffff"
    return f'<span class="pill" style="background:{c};color:{ink}">{LEVELS[level]["icon"]} {level}</span>'


def badge(level: str) -> str:
    return f"{LEVELS[level]['icon']} {level}"


def style(fig: go.Figure, title: str, height: int = 250) -> go.Figure:
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      title=dict(text=title, font=dict(size=13, color="#e8eaed"), x=0, xanchor="left"),
                      height=height, margin=dict(l=8, r=8, t=36, b=8), hovermode="x unified",
                      legend=dict(orientation="h", x=1, xanchor="right", y=1.0, yanchor="bottom",
                                  font=dict(size=11), bgcolor="rgba(0,0,0,0)"),
                      font=dict(color=MUTED, size=11), uirevision="keep")
    fig.update_xaxes(showgrid=False, linecolor=AXIS)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def health_gauge(health: float, level: str, height: int = 230) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=health, number=dict(suffix=" %", font=dict(size=40, color="#e8eaed")),
        gauge=dict(
            axis=dict(range=[0, 100], tickcolor=AXIS, tickfont=dict(color=MUTED)),
            bar=dict(color=LEVELS[level]["color"], thickness=0.32),
            bgcolor="rgba(0,0,0,0)", borderwidth=0,
            steps=[
                dict(range=[0, WARNING_MIN], color="rgba(220,60,61,0.18)"),
                dict(range=[WARNING_MIN, HEALTHY_MIN], color="rgba(251,179,21,0.18)"),
                dict(range=[HEALTHY_MIN, 100], color="rgba(10,172,35,0.18)"),
            ],
        ),
    ))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=height, margin=dict(l=30, r=30, t=20, b=0))
    return fig


def add_real_failures(fig: go.Figure, real: pd.DataFrame) -> None:
    for _, f in real.iterrows():
        fig.add_vline(x=f["datetime"], line=dict(color="#e8eaed", width=1, dash="dot"),
                      annotation_text=f"real failure: {f['failure']}", annotation_position="top left",
                      annotation_font=dict(size=10, color="#e8eaed"))


def sensor_chart(history: pd.DataFrame, sensor: str, baseline: dict, real: pd.DataFrame,
                 x_range=None, height: int = 230) -> go.Figure:
    col, b = f"{sensor}_mean_24h", baseline[sensor]
    low, high = b["mean"] - 2 * b["std"], b["mean"] + 2 * b["std"]
    fig = go.Figure()
    fig.add_hrect(y0=low, y1=high, fillcolor=BAND, line_width=0)
    for y in (low, high):
        fig.add_hline(y=y, line=dict(color=LINE, width=1, dash="dash"), opacity=0.45)
    fig.add_trace(go.Scatter(x=history["datetime"], y=history[col], mode="lines", name="24 h mean",
                             line=dict(color=LINE, width=2, shape="spline", smoothing=0.6), showlegend=False,
                             hovertemplate="%{y:.1f}<extra></extra>"))
    if len(history):
        last_point = history.iloc[[-1]]
        fig.add_trace(go.Scatter(x=last_point["datetime"], y=last_point[col], mode="markers",
                                 showlegend=False,
                                 marker=dict(color=LINE, size=9, line=dict(color="#0f1216", width=2)),
                                 hoverinfo="skip"))
    flagged = history[history["prediction"] != "none"]
    fig.add_trace(go.Scatter(x=flagged["datetime"], y=flagged[col], mode="markers",
                             name="model predicts a failure",
                             marker=dict(color=LEVELS["critical"]["color"], size=8, symbol="x",
                                         line=dict(color="#0f1216", width=1)),
                             customdata=flagged["prediction"],
                             hovertemplate="predicted %{customdata}<extra></extra>"))
    add_real_failures(fig, real)
    style(fig, f"{SENSOR_NAMES[sensor]} · 24 h mean · band = normal ± 2 std", height)
    if x_range is not None:
        fig.update_xaxes(range=x_range)
    return fig


def probability_chart(history: pd.DataFrame, real: pd.DataFrame, x_range=None,
                      height: int = 230) -> go.Figure:
    fig = go.Figure(go.Scatter(x=history["datetime"], y=history["failure_prob"], mode="lines",
                               line=dict(color=LINE, width=2), fill="tozeroy",
                               fillcolor="rgba(51,140,237,0.12)", showlegend=False,
                               hovertemplate="%{y:.0%}<extra></extra>"))
    add_real_failures(fig, real)
    style(fig, "Failure probability in the next 24 h", height)
    fig.update_yaxes(range=[0, 1.05], tickformat=".0%")
    if x_range is not None:
        fig.update_xaxes(range=x_range)
    return fig


def z_chart(row: dict, height: int = 230) -> go.Figure:
    names = [SENSOR_NAMES[s].split(" (")[0] for s in SENSORS]
    values = [row[f"{s}_z"] for s in SENSORS]
    colors = [LEVELS["critical"]["color"] if abs(v) > 2.5 else LINE for v in values]
    fig = go.Figure(go.Bar(x=values, y=names, orientation="h", marker=dict(color=colors),
                           text=[f"{v:+.1f}" for v in values], textposition="outside",
                           hovertemplate="%{y}: z = %{x:.2f}<extra></extra>"))
    for x in (-2.5, 2.5):
        fig.add_vline(x=x, line=dict(color=MUTED, width=1, dash="dash"))
    style(fig, "Sensor drift now (z-score, dashed = strong drift)", height)
    fig.update_layout(hovermode="closest")
    lim = max(3.5, max(abs(v) for v in values) + 1)
    fig.update_xaxes(range=[-lim, lim], zeroline=True, zerolinecolor=AXIS)
    return fig


def color_level(value: str) -> str:
    level = value.split(" ", 1)[-1]
    return f"color: {LEVELS[level]['color']}; font-weight: 600" if level in LEVELS else ""


def rules_and_actions(row: dict) -> None:
    a, b = st.columns(2)
    with a:
        st.markdown("##### Actions")
        if row["actions"]:
            st.markdown("\n".join(f"- `{x}`" for x in row["actions"]))
        else:
            st.markdown("No action needed.")
    with b:
        st.markdown("##### Why (rules that fired)")
        if row["explanation"]:
            st.markdown("\n".join(f"- {x}" for x in row["explanation"]))
        else:
            st.markdown("No rule fired: nothing unusual.")


# ---------- load ----------

params = load_params(os.environ.get("PDM_PARAMS", "params.yaml"))
model_path = params["output"]["model_path"]
bundle = get_bundle(model_path)
test = get_test(params["data"]["features_path"], params["split"]["test_start"])
failures = get_failures(params["data"]["raw_dir"])
metrics = get_metrics(params["output"]["metrics_path"])
FEATURES_PATH = params["data"]["features_path"]
SPLIT = (params["split"]["val_start"], params["split"]["test_start"], params["split"]["gap_hours"])
detector = get_detector(FEATURES_PATH, SPLIT)

first, last = test["datetime"].min().to_pydatetime(), test["datetime"].max().to_pydatetime()
test_f1 = f"test macro F1 {metrics['test']['macro_f1']:.3f}" if metrics else "no metrics.json"
st.markdown(
    f'<div class="topbar"><span class="title">⚙️ Motor predictive maintenance</span>'
    f'<span class="meta">{params["model"]["name"].replace("_", " ")} · {test_f1} · '
    f'{test["machineID"].nunique()} machines · test period {first:%Y-%m-%d} → {last:%Y-%m-%d}</span></div>',
    unsafe_allow_html=True)

TABS = ["🔴 Live monitor", "⚡ Motor rig (ESP32)", "🔗 Fan → fleet", "Fleet", "Machine", "Analytics"]
live_tab, rig_tab, bridge_tab, fleet_tab, machine_tab, analytics_tab = st.tabs(TABS)


# ---------- live monitor ----------

def reset_live(machine: int) -> None:
    start = get_replay_start(model_path, machine, bundle, test)
    st.session_state.update(live_machine=machine, live_now=start, live_prev=None, live_log=[],
                            live_delta=None)


with live_tab:
    machines_all = sorted(test["machineID"].unique().tolist())
    default_machine = int(get_snapshot(model_path, riskiest_hour(model_path, bundle, test), bundle, test)
                          .iloc[0]["machineID"])
    c1, c2, c3, c4 = st.columns([1.2, 1.4, 0.7, 0.7], vertical_alignment="bottom")
    machine_live = c1.selectbox("Machine", machines_all, index=machines_all.index(default_machine),
                                format_func=lambda m: f"machine {m}", key="live_select")
    speed = c2.selectbox("Replay speed", list(SPEEDS), index=1)
    if st.session_state.get("live_machine") != machine_live:
        reset_live(machine_live)
        st.session_state.live_playing = False
    if c3.button("⏸ Pause" if st.session_state.get("live_playing") else "▶ Play", width="stretch"):
        st.session_state.live_playing = not st.session_state.get("live_playing", False)
        st.rerun()
    if c4.button("↺ Restart", width="stretch"):
        reset_live(machine_live)
        st.rerun()
    st.caption("Replays the machine's real hourly readings from the test period, starting 72 h before its "
               "riskiest hour. Every tick = 1 hour: the classifier, the fuzzy health score and the expert "
               "system run on the new reading, exactly as they would on a live machine.")

    playing = st.session_state.get("live_playing", False)

    @st.fragment(run_every=timedelta(seconds=SPEEDS[speed]) if playing else None)
    def live_view() -> None:
        s = st.session_state
        if s.get("live_playing") and s.live_now < pd.Timestamp(last):
            s.live_now = s.live_now + pd.Timedelta(hours=1)
        now, m = s.live_now, s.live_machine
        row = assess_machine(bundle, test, m, now, get_fuzzy())
        if row is None:
            st.info("No reading for this machine yet.")
            return
        cur = test[(test["machineID"] == m) & (test["datetime"] == row["datetime"])]
        row["anomaly_mode"] = detector.mode(cur).iloc[0]
        row["anomaly_score"] = float(detector.score(cur).iloc[0])
        if s.live_prev is None or s.live_prev["datetime"] != row["datetime"]:
            for e in detect_alerts(s.live_prev, row):
                s.live_log.insert(0, {"time": row["datetime"], **e})
            prev_health = s.live_prev["health"] if s.live_prev else None
            s.live_prev = row
            s.live_delta = None if prev_health is None else row["health"] - prev_health
        history = machine_history(bundle, test, m, now, hours=LIVE_WINDOW_H)
        real = failures_between(failures, m, now - pd.Timedelta(hours=LIVE_WINDOW_H), now)
        x_range = [now - pd.Timedelta(hours=LIVE_WINDOW_H), now + pd.Timedelta(hours=2)]

        dot = '<span class="live-dot"></span>LIVE' if s.get("live_playing") else "⏸ PAUSED"
        st.markdown(f"{dot} &nbsp; **machine {m}** &nbsp; · &nbsp; {now:%Y-%m-%d %H:%M} &nbsp; "
                    f"{pill(row['level'])}", unsafe_allow_html=True)
        k1, k2, k3, k4, k5 = st.columns(5)
        delta = s.get("live_delta")
        shown_delta = f"{delta:+.0f} pts" if delta and abs(delta) >= 0.5 else None
        k1.metric("Health", f"{row['health']:.0f} %", shown_delta)
        k2.metric(f"Motor speed · {row['command']}", f"{row['speed']:.0f} %")
        k3.metric("Failure probability (24 h)", f"{row['failure_prob']:.0%}")
        k4.metric(f"Prediction · expert: {row['status']}", row["prediction"])
        short = row["anomaly_mode"].replace(" high", " ↑").replace(" low", " ↓")
        k5.metric(f"K-Means · score {row['anomaly_score']:.1f}", short,
                  help="Cluster of the current hour, found without labels; score = distance from normal")

        g, p = st.columns([1, 2])
        g.plotly_chart(health_gauge(row["health"], row["level"]), width="stretch", key="live_gauge")
        p.plotly_chart(probability_chart(history, real, x_range), width="stretch", key="live_prob")
        grid = st.columns(2)
        for i, sensor in enumerate(SENSORS):
            grid[i % 2].plotly_chart(sensor_chart(history, sensor, bundle["baseline"], real, x_range),
                                     width="stretch", key=f"live_{sensor}")

        left, right = st.columns([1.2, 1])
        with left:
            st.markdown("##### Alert log")
            if s.live_log:
                lines = [f'<div><span class="t">{e["time"]:%m-%d %H:%M}</span>{LEVELS[e["level"]]["icon"]} '
                         f'{e["text"]}</div>' for e in s.live_log[:40]]
                st.markdown(f'<div class="log">{"".join(lines)}</div>', unsafe_allow_html=True)
            else:
                st.caption("No alert yet: the machine is healthy.")
        with right:
            rules_and_actions(row)

    live_view()


# ---------- fleet and machine (choose an hour) ----------

default = riskiest_hour(model_path, bundle, test).to_pydatetime()
with st.sidebar:
    st.header("Fleet and machine views")
    at = st.slider("Hour", min_value=first, max_value=last, value=default,
                   step=timedelta(hours=1), format="YYYY-MM-DD HH:mm")
    snapshot = get_snapshot(model_path, pd.Timestamp(at), bundle, test)
    machine = st.selectbox("Machine (riskiest first)", snapshot["machineID"].tolist(), index=0,
                           format_func=lambda m: f"machine {m}")
    st.caption("Default hour: the riskiest moment of the test period. The live monitor has its own controls.")

with fleet_tab:
    counts = level_counts(snapshot)
    cols = st.columns(4)
    cols[0].metric("Machines", len(snapshot))
    for col, level in zip(cols[1:], ("critical", "warning", "healthy"), strict=True):
        col.metric(badge(level), counts[level])
    shown = ["machineID", "level", "health", "speed", "command",
             "failure_prob", "prediction", "status", "actual"]
    table = snapshot.assign(level=snapshot["level"].map(badge))[shown]
    st.dataframe(
        table.style.map(color_level, subset=["level"]),
        hide_index=True, width="stretch", height=460,
        column_config={
            "machineID": "Machine",
            "level": "Health level",
            "health": st.column_config.ProgressColumn("Health", format="%.0f %%", min_value=0, max_value=100),
            "speed": st.column_config.NumberColumn("Speed %", format="%.0f"),
            "command": "Motor command",
            "failure_prob": st.column_config.NumberColumn("Failure prob.", format="%.2f"),
            "prediction": "Predicted",
            "status": "Expert check",
            "actual": st.column_config.TextColumn("Truth (next 24 h)",
                                                  help="What really failed within 24 h: ground truth"),
        },
    )

with machine_tab:
    row = snapshot[snapshot["machineID"] == machine].iloc[0].to_dict()
    history = machine_history(bundle, test, machine, at)
    real = failures_between(failures, machine, history["datetime"].min(), at)
    upcoming = failures_between(failures, machine, at, pd.Timestamp(at) + timedelta(hours=24))

    st.markdown(f"**machine {machine}** &nbsp; · &nbsp; {pd.Timestamp(at):%Y-%m-%d %H:%M} &nbsp; "
                f"{pill(row['level'])}", unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Health", f"{row['health']:.0f} %")
    k2.metric(f"Motor speed · {row['command']}", f"{row['speed']:.0f} %")
    k3.metric("Failure probability (24 h)", f"{row['failure_prob']:.0%}")
    k4.metric(f"Prediction · expert: {row['status']}", row["prediction"])
    g, z = st.columns([1, 1.3])
    g.plotly_chart(health_gauge(row["health"], row["level"]), width="stretch")
    z.plotly_chart(z_chart(history.iloc[-1].to_dict()), width="stretch")
    rules_and_actions(row)

    st.markdown("##### Last 7 days")
    st.caption("✕ marks hours where the model predicted a failure. Dotted vertical lines are real "
               "past failures from PdM_failures.csv (ground truth).")
    for _, f in upcoming.iterrows():
        hours_left = (f["datetime"] - pd.Timestamp(at)) / timedelta(hours=1)
        st.info(f"Ground truth: {f['failure']} really failed on {f['datetime']:%Y-%m-%d %H:%M}, "
                f"{hours_left:.0f} h after the chosen hour.")
    st.plotly_chart(probability_chart(history, real), width="stretch")
    grid = st.columns(2)
    for i, sensor in enumerate(SENSORS):
        grid[i % 2].plotly_chart(sensor_chart(history, sensor, bundle["baseline"], real), width="stretch")


# ---------- analytics ----------

with analytics_tab:
    if metrics is None:
        st.warning("No metrics.json: run `python -m pdm.train` first.")
    else:
        st.markdown("##### Model scores (macro average over none + 4 components)")
        cols = st.columns(6)
        for i, (split, short) in enumerate((("validation", "val"), ("test", "test"))):
            for j, name in enumerate(("f1", "precision", "recall")):
                cols[i * 3 + j].metric(f"{short} {name}", f"{metrics[split][f'macro_{name}']:.3f}")

        left, right = st.columns(2)
        with left:
            scores = per_class_scores(metrics["test"])
            fig = go.Figure()
            for name, color in (("precision", "#338ced"), ("recall", "#e76624"), ("f1", "#00a888")):
                fig.add_trace(go.Bar(y=scores["class"], x=scores[name], name=name, orientation="h",
                                     marker=dict(color=color),
                                     hovertemplate=f"%{{y}} {name}: %{{x:.3f}}<extra></extra>"))
            style(fig, "Test scores per class", 320)
            fig.update_layout(barmode="group", hovermode="closest", bargap=0.25, bargroupgap=0.08)
            fig.update_xaxes(range=[0, 1.05])
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(fig, width="stretch")
        with right:
            cm = get_confusion(model_path, bundle, test)
            share = cm.div(cm.sum(axis=1), axis=0)
            fig = go.Figure(go.Heatmap(
                z=share.values, x=list(cm.columns), y=list(cm.index), zmin=0, zmax=1,
                colorscale=[[0, "#181c22"], [1, "#338ced"]], showscale=False,
                text=cm.values, texttemplate="%{text:,}", textfont=dict(color="#e8eaed"),
                hovertemplate="true %{y} → predicted %{x}<br>%{text:,} hours (%{z:.1%} of row)"
                              "<extra></extra>"))
            style(fig, "Confusion matrix on the test period (colour = share of the true class)", 320)
            fig.update_layout(hovermode="closest")
            fig.update_xaxes(title="predicted", side="bottom")
            fig.update_yaxes(title="true", autorange="reversed")
            st.plotly_chart(fig, width="stretch")

        imp = feature_importance(bundle, top=15)
        if not imp.empty:
            fig = go.Figure(go.Bar(x=imp["importance"], y=imp["feature"], orientation="h",
                                   marker=dict(color=LINE),
                                   hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
            style(fig, "Feature importance (top 15, impurity decrease in the Random Forest)", 420)
            fig.update_layout(hovermode="closest")
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(fig, width="stretch")
            st.caption("How much each feature reduces impurity across the forest's splits. The 24 h sensor "
                       "means and the error counts dominate, matching the EDA: each component moves one "
                       "sensor and has its own error code.")

        st.divider()
        st.markdown("##### PCA: how many directions does the data really have?")
        pca, points = get_pca(FEATURES_PATH, SPLIT)
        ev = pca.explained
        m1, m2, m3 = st.columns(3)
        m1.metric("Features", len(pca.features))
        m2.metric("Components for 80 % of variance", pca.n_for(0.8))
        m3.metric("Variance kept by PC1 + PC2", f"{ev['cumulative'].iloc[1]:.0%}")

        left, right = st.columns([1.3, 1])
        with left:
            head = ev.head(15)
            fig = go.Figure()
            fig.add_trace(go.Bar(x=head["component"], y=head["variance"], name="per component",
                                 marker=dict(color=LINE), hovertemplate="%{x}: %{y:.1%}<extra></extra>"))
            fig.add_trace(go.Scatter(x=head["component"], y=head["cumulative"], name="cumulative",
                                     mode="lines+markers", line=dict(color="#e76624", width=2),
                                     marker=dict(size=8), hovertemplate="%{x}: %{y:.1%}<extra></extra>"))
            style(fig, "Scree plot: share of the variance kept (fitted on the training period)", 320)
            fig.update_layout(hovermode="x unified")
            fig.update_yaxes(tickformat=".0%", range=[0, 1])
            st.plotly_chart(fig, width="stretch")
        with right:
            rows = []
            for c in range(1, 6):
                top = pca.top_features(c, 3)
                rows.append({"component": f"PC{c}", "variance": f"{ev['variance'].iloc[c - 1]:.1%}",
                             "main features": ", ".join(top["feature"])})
            st.markdown("**What the first components are made of**")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption("Each of the first 4 components is one sensor (its raw value and rolling means): "
                       "the sensors are independent, so PCA cannot squeeze the 39 features into a few axes.")

        axes = [f"PC{i}" for i in range(1, 7)]
        a1, a2, _ = st.columns([1, 1, 2])
        x_axis = a1.selectbox("Horizontal axis", axes, index=0)
        y_axis = a2.selectbox("Vertical axis", axes, index=1)
        sep = class_separation(points, (x_axis, y_axis)).set_index("class")["distance"]
        normal = points[points[LABEL] == NO_FAILURE]
        panels = st.columns(len(COMPONENTS))
        for panel, comp in zip(panels, COMPONENTS, strict=True):
            group = points[points[LABEL] == comp]
            fig = go.Figure()
            fig.add_trace(go.Scattergl(x=normal[x_axis], y=normal[y_axis], mode="markers",
                                       name="normal hours", hoverinfo="skip",
                                       marker=dict(color="#5c6470", size=4, opacity=0.35)))
            fig.add_trace(go.Scattergl(x=group[x_axis], y=group[y_axis], mode="markers",
                                       name=f"24 h before {comp}", hovertemplate=f"{comp}<extra></extra>",
                                       marker=dict(color=LINE, size=5, opacity=0.6)))
            style(fig, f"{comp} · distance {sep.get(comp, float('nan')):.1f}", 300)
            fig.update_layout(hovermode="closest", showlegend=False)
            fig.update_xaxes(title=x_axis)
            fig.update_yaxes(title=y_axis)
            panel.plotly_chart(fig, width="stretch")
        st.caption("Grey: a sample of 3,000 normal test hours. Blue: every test hour within 24 h of a "
                   "failure of that component. Distance = gap between the two centres, in normal-hour "
                   "spreads (above ~1 the failure hours stand apart). Try PC1-PC2 (pressure, vibration: "
                   "comp3, comp4) then PC3-PC4 (rotation, voltage: comp2, comp1).")

        st.divider()
        st.markdown("##### K-Means: finding unusual hours without the labels")
        ks = get_k_scores(FEATURES_PATH, SPLIT)
        crosstab, table = get_anomaly_report(model_path, FEATURES_PATH, SPLIT, bundle, test)
        km_row, rf_row = table.iloc[0], table.iloc[1]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Clusters (k)", detector.kmeans.n_clusters)
        c2.metric("Failures caught · K-Means", km_row["failures caught"])
        c3.metric("Median warning · K-Means vs RF",
                  f"{km_row['median warning (h)']:.0f} h vs {rf_row['median warning (h)']:.0f} h")
        c4.metric("False alarms · K-Means vs RF",
                  f"{km_row['false alarm rate']:.0%} vs {rf_row['false alarm rate']:.0%}",
                  help="Share of normal hours (no failure in the next 24 h) that were flagged")

        e1, e2 = st.columns(2)
        chosen = detector.kmeans.n_clusters
        colors = ["#e76624" if k == chosen else LINE for k in ks["k"]]
        fig = go.Figure(go.Scatter(x=ks["k"], y=ks["inertia"], mode="lines+markers",
                                   line=dict(color=LINE, width=2), marker=dict(size=9, color=colors),
                                   hovertemplate="k = %{x}: inertia %{y:,.0f}<extra></extra>"))
        style(fig, "Elbow: inertia (spread inside the clusters)", 280)
        fig.update_xaxes(title="k", dtick=1)
        e1.plotly_chart(fig, width="stretch")
        fig = go.Figure(go.Bar(x=ks["k"], y=ks["silhouette"], marker=dict(color=colors),
                               hovertemplate="k = %{x}: silhouette %{y:.3f}<extra></extra>"))
        style(fig, "Silhouette: how well separated the clusters are (higher = better)", 280)
        fig.update_xaxes(title="k", dtick=1)
        fig.update_yaxes(range=[0, 1])
        e2.plotly_chart(fig, width="stretch")
        st.caption(f"Orange = the k used. Silhouette stays near 0.57 up to k = {chosen} and collapses after: "
                   "a 6th cluster only splits the normal hours. The elbow flattens at the same point.")

        left, right = st.columns([1, 1.2])
        with left:
            prof = detector.profile()
            st.markdown("**The clusters K-Means found** (centres = 24 h sensor means)")
            one_decimal = st.column_config.NumberColumn(format="%.1f")
            config = {s: one_decimal for s in SENSORS}
            config["share"] = st.column_config.NumberColumn("share of hours", format="percent")
            st.dataframe(prof, hide_index=True, width="stretch", column_config=config)
            st.caption("No label was used: the names come from the sensor that moved most from the "
                       "normal centre. Yet the 4 unusual clusters are exactly the 4 component signatures "
                       "of the EDA.")
        with right:
            order = [m for m in prof["mode"] if m in crosstab.index]
            ct = crosstab.reindex(order)
            fig = go.Figure(go.Heatmap(z=ct.values, x=list(ct.columns), y=order,
                                       colorscale=[[0, "#181c22"], [1, LINE]], zmin=0, zmax=1,
                                       showscale=False,
                                       text=[[f"{v:.0%}" for v in r] for r in ct.values],
                                       texttemplate="%{text}", textfont=dict(size=12, color="#e8eaed"),
                                       hovertemplate="true %{x} → cluster %{y}: %{text}<extra></extra>"))
            style(fig, "Checked afterwards with the labels: where each true class lands (test period)", 300)
            fig.update_layout(hovermode="closest")
            fig.update_xaxes(title="true class (next 24 h)")
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(fig, width="stretch")

        shown = table.drop(columns=["caught %"])
        st.dataframe(shown, hide_index=True, width="stretch",
                     column_config={
                         "median warning (h)": st.column_config.NumberColumn(format="%.0f h"),
                         "false alarm rate": st.column_config.NumberColumn("normal hours flagged",
                                                                           format="%.3f"),
                         "precision (hours)": st.column_config.NumberColumn(format="%.3f"),
                         "alarms before a failure (<= 7 d)": st.column_config.NumberColumn(format="%.3f"),
                     })
        st.caption("Test period. K-Means catches every failure and warns earlier (the sensor drift "
                   "starts 1-2 days before), but about 3 in 4 of its alarms are not followed by a failure "
                   "within a week: a sensor can drift without breaking. The Random Forest, trained on the "
                   "labels and the error codes, is almost never wrong. Use K-Means as an early 'watch' "
                   "signal, the classifier for the decision.")


# ---------- motor rig: the ESP32 loop, simulated live ----------

CURRENT = "#e76624"
BAND_LABELS = {"sub": "0.5x", "1x": "1x", "2x": "2x", "3x": "3x", "mid": "4-6x", "high": "200-500 Hz"}


def waveform_chart(y: np.ndarray, color: str, title: str, unit: str, ms: int = 250) -> go.Figure:
    n = int(FS * ms / 1000)
    fig = go.Figure(go.Scatter(x=np.arange(n) * 1000 / FS, y=y[:n], mode="lines",
                               line=dict(color=color, width=1.5),
                               hovertemplate=f"%{{y:.3f}} {unit}<extra></extra>"))
    style(fig, title, 220)
    fig.update_xaxes(title="ms")
    fig.update_yaxes(title=unit)
    return fig


def spectrum_chart(vib: np.ndarray, rpm: float) -> go.Figure:
    freqs, amp = spectrum(vib, FS)
    keep = freqs <= 300
    fig = go.Figure()
    speed_hz = rpm / 60
    for name, (kind, lo, hi) in BANDS.items():
        if kind == "order" and speed_hz <= 0:
            continue
        if kind == "order":
            lo, hi = lo * speed_hz, hi * speed_hz
        if lo > 300:
            continue
        fig.add_vrect(x0=lo, x1=min(hi, 300), fillcolor=BAND, line_width=0, layer="below",
                      annotation_text=BAND_LABELS[name], annotation_position="top left",
                      annotation_font=dict(size=10, color=MUTED))
    fig.add_trace(go.Scatter(x=freqs[keep], y=amp[keep], mode="lines", line=dict(color=LINE, width=1.5),
                             hovertemplate="%{x:.0f} Hz: %{y:.3f} g<extra></extra>"))
    style(fig, f"Vibration spectrum · bands follow the speed ({rpm:.0f} rpm = {speed_hz:.1f} Hz)" if rpm > 0
          else "Vibration spectrum · motor stopped", 260)
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title="Hz", range=[0, 300])
    fig.update_yaxes(title="g", rangemode="tozero")
    return fig


def rig_history_chart(h: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for col, name, color in (("health", "health", LEVELS["healthy"]["color"]),
                             ("speed_cmd", "speed command", LINE)):
        fig.add_trace(go.Scatter(x=h["t"], y=h[col], name=name, mode="lines",
                                 line=dict(color=color, width=2), hovertemplate="%{y:.0f} %"))
    changes = h[h["state"] != h["state"].shift()]
    last_label = -1e9
    for t, state in zip(changes["t"], changes["state"], strict=True):
        labelled = t - last_label >= 6  # no overlapping labels when the diagnosis flickers
        last_label = t if labelled else last_label
        fig.add_vline(x=t - 0.5, line=dict(color=AXIS, dash="dot", width=1),
                      annotation_text=state if labelled else None,
                      annotation_font=dict(size=10, color=MUTED))
    style(fig, "Health and motor command (%)", 260)
    t_end = int(h["t"].max())
    fig.update_xaxes(title="s", range=[max(0.5, t_end - 120), max(t_end + 0.5, 30)])
    fig.update_yaxes(range=[0, 105])
    return fig


ESP32, REPLAY, SIMULATOR = "ESP32 (real motor)", "Replay a recording", "Simulator (demo, no hardware)"
RIG_SOURCES = [ESP32, REPLAY, SIMULATOR]


def rig_ingest(w: dict, state_label: str) -> None:
    """Add one window (simulated or from the board) to the history, the log and the screen."""
    s = st.session_state
    prev = s.rig_last
    if w["stopped"]:
        if prev is None or not prev["stopped"]:
            fault = (prev or {}).get("prediction") or "fault"
            s.rig_log.insert(0, {"t": w["t"], "level": "critical",
                                 "text": f"{fault}: STOP, fix it and press RESET"})
    elif prev is None or prev["stopped"] or prev["prediction"] != w["prediction"]:
        s.rig_log.insert(0, {"t": w["t"], "level": w["level"],
                             "text": f"{w['prediction']} ({w['confidence']:.0%}) · {w['action']}"})
    s.rig_hist = (s.rig_hist + [{"t": w["t"], "health": w["health"], "speed_cmd": w["speed_cmd"],
                                 "state": "stopped" if w["stopped"] else state_label}])[-120:]
    s.rig_last = w
    if alert := s.rig_alerts.update(w):  # the owner's Telegram (through n8n), on each status change
        what = {"ack": "📱 owner told: acknowledged on site",
                "escalation": "📱 owner reminded: nobody pressed ACK"}.get(alert["event"], "📱 owner alerted")
        s.rig_log.insert(0, {"t": w["t"], "level": alert["level"],
                             "text": what + (" on Telegram" if s.rig_alerts.enabled
                                             else " (not sent: no n8n webhook in .env)")})


def rig_clear() -> None:
    s = st.session_state
    link = s.get("rig_link")
    if link is not None:
        link.close()
    if "fan_log" in s:
        s.fan_log.flush()  # keep the hour measured so far
    s.update(rig=RigController(get_rig_tree(RIG_MODEL), seed=0), rig_playing=False, rig_last=None,
             rig_log=[], rig_hist=[], rig_link=None, rig_error=None, fan_log=FanHourLog(FAN_HOURS),
             rig_acked=False,
             rig_alerts=AlertSender(webhook_url(), cooldown_s=ALERT_COOLDOWN_S, escalate_s=ALERT_ESCALATE_S))


def duration(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 60 else f"{seconds / 60:g} min"


def rig_ack() -> None:
    """The ACK button: a worker on site silences the alarm (the LEDs stay on, the owner is told)."""
    s = st.session_state
    t = s.rig_last["t"] if s.rig_last else 0
    if s.rig_link is not None:
        s.rig_link.send(ACK_COMMAND)
        s.rig_log.insert(0, {"t": t, "level": "warning", "text": "🔕 ACK sent to the board"})
    elif s.rig_last and (s.rig_last["stopped"] or s.rig_last["level"] != "healthy") and not s.rig_acked:
        s.rig_acked = True
        s.rig_log.insert(0, {"t": t, "level": "warning", "text": "🔕 ACK: a worker silenced the alarm"})


def rig_reset() -> None:
    """The RESET button: maintenance done, restart at full speed (sent to the board when connected)."""
    s = st.session_state
    if s.rig_link is not None:
        s.rig_link.send(RESET_COMMAND)
        s.rig_log.insert(0, {"t": s.rig_last["t"] if s.rig_last else 0, "level": "healthy",
                             "text": "RESET sent to the board"})
        return
    s.rig.reset()
    s.rig_fault = "normal"  # in the simulator, RESET also fixes the simulated fault
    if s.rig_last:
        s.rig_last = {**s.rig_last, "stopped": False}
    s.rig_log.insert(0, {"t": s.rig.t, "level": "healthy", "text": "RESET: fault fixed, motor restarted"})


RIG_MODEL = params.get("rig", {}).get("model_path", "models/rig_model.joblib")
ALERT_COOLDOWN_S = params.get("alerts", {}).get("cooldown_s", 300)
ALERT_ESCALATE_S = params.get("alerts", {}).get("escalate_s", 120)


def send_test_alert() -> None:
    s = st.session_state
    try:
        post_json(s.rig_alerts.url, {**s.rig_alerts.payload(
            {"stopped": False, "prediction": "test", "confidence": 1.0, "health": 100.0, "speed_cmd": 100.0,
             "action": "nothing to do: this is a test"}, "healthy", "healthy"), "test": True})
        s.rig_alert_msg = "Test alert sent: check the owner's Telegram."
    except Exception as e:  # noqa: BLE001 - shown to the user
        s.rig_alert_msg = f"Could not reach n8n: {e}"
BRIDGE_MODEL = params.get("bridge", {}).get("model_path", "models/bridge_model.joblib")
FAN_HOURS = params.get("bridge", {}).get("hours_path", "data/rig/fan_hours.csv")

with rig_tab:
    if "rig" not in st.session_state:
        rig_clear()
    s0 = st.session_state
    if "rig_boards" not in s0:  # first visit: a plugged-in board is the default source, connected at once
        s0.rig_boards = find_boards()
        if s0.rig_boards:
            try:
                s0.rig_link, s0.rig_playing = SerialLink(s0.rig_boards[0]), True
            except Exception as e:  # noqa: BLE001 - busy port, no permission...
                s0.rig_error = f"found {s0.rig_boards[0]} but cannot open it: {e}"
    source = st.segmented_control("Signal source", RIG_SOURCES,
                                  default=ESP32 if s0.rig_boards else SIMULATOR, key="rig_source",
                                  on_change=rig_clear)
    source = source or SIMULATOR
    if source == SIMULATOR and not s0.rig_boards:
        st.info("No ESP32 plugged in: this is the **simulator**, for a demo without hardware. Plug the board "
                "in (firmware with STREAM 1) and reload the page: it connects by itself and every chart then "
                "shows the real motor.")
    if source == SIMULATOR:
        c1, c2, c3, c4 = st.columns([1.3, 1.3, 0.7, 0.9], vertical_alignment="bottom")
        c1.selectbox("Simulated fault (the FAULT button)", STATES, key="rig_fault")
        c2.slider("Severity (the knob)", 0.1, 1.0, 0.3, 0.05, key="rig_sev")
        st.caption("The same loop as the ESP32 firmware, once per second: simulate 1 s of vibration and "
                   "current at the current speed command, compute the 13 features, run the Decision Tree, "
                   "run the fuzzy controller, then slow down, hold or stop the motor. Slowing down changes "
                   "the signal, and the frequency bands follow the speed measured from the current.")
    elif source == ESP32:
        c1, c2, c3, c4 = st.columns([1.6, 1.0, 0.7, 0.9], vertical_alignment="bottom")
        found = s0.rig_boards[0] if s0.rig_boards else "/dev/ttyUSB0"
        port = c1.text_input("Serial port", found, key="rig_port",
                             help="COM5 on Windows, /dev/ttyUSB0 in WSL (after usbipd attach), "
                                  "rfc2217://localhost:4000 for Wokwi in VS Code")
        c2.selectbox("Baud", [921600, 115200], key="rig_baud")
        st.caption("Live data from the real motor: the board streams every 1 s window it measured with its "
                   "decision (firmware with STREAM 1). The PC recomputes the 13 features from the raw "
                   "samples and re-runs the same tree: a live check that the board computes what Python "
                   "computes.")
    else:
        c1, c2, c3, c4 = st.columns([1.6, 1.0, 0.7, 0.9], vertical_alignment="bottom")
        upload = c1.file_uploader("Recording (.jsonl from `pdm.rig_stream record`, or a serial log)",
                                  type=["jsonl", "log", "txt"], key="rig_file")
        st.caption("Plays back a session recorded on the real motor, one window per second.")

    if source == SIMULATOR or source == REPLAY:
        if c3.button("⏸ Pause" if s0.rig_playing else "▶ Play", width="stretch", key="rig_play"):
            if source == REPLAY and s0.rig_link is None and upload is None:
                s0.rig_error = "Choose a recording first."
            elif source == REPLAY and s0.rig_link is None:
                try:
                    s0.rig_link = ReplayLink(upload.getvalue().decode("utf-8", errors="replace"))
                except ValueError as e:
                    s0.rig_error = str(e)
            s0.rig_playing = not s0.rig_playing
            st.rerun()
    elif c3.button("Disconnect" if s0.rig_link else "Connect", width="stretch", key="rig_connect"):
        if s0.rig_link is None:
            try:
                s0.rig_link = SerialLink(port, s0.rig_baud)
                s0.rig_playing, s0.rig_error = True, None
            except Exception as e:  # noqa: BLE001 - any port error is shown to the user
                s0.rig_error = f"cannot open {port}: {e}"
        else:
            rig_clear()
        st.rerun()
    c4.button("↺ RESET", width="stretch", key="rig_reset", on_click=rig_reset,
              help="Maintenance done: the motor restarts at full speed (sent to the board when connected)")
    b1, b2, _ = st.columns([0.9, 1.3, 2.2])
    b1.button("🔕 ACK (silence the alarm)", width="stretch", key="rig_ack", on_click=rig_ack,
              help="A worker on site presses ACK: the buzzer stops, the LEDs stay on, the owner is told "
                   "(sent to the board when connected)")
    if s0.rig_alerts.enabled:
        b2.button("📱 Send a test alert to the owner", key="rig_test_alert", on_click=send_test_alert)
        if s0.get("rig_alert_msg"):
            st.caption(s0.rig_alert_msg)
    if s0.rig_error:
        st.error(s0.rig_error)

    @st.fragment(run_every=timedelta(seconds=1) if st.session_state.rig_playing else None)
    def rig_view() -> None:
        s = st.session_state
        rig: RigController = s.rig
        real = s.rig_link is not None
        s.rig_alerts.source = {ESP32: "real motor", REPLAY: "recording"}.get(source, "simulator")
        if real and s.rig_playing:
            try:
                windows = s.rig_link.poll()
            except Exception as e:  # noqa: BLE001 - unplugged cable, closed port...
                s.rig_error, s.rig_playing = f"connection lost: {e}", False
                windows = []
            for w in windows:
                x = pd.DataFrame([w["features"]])[RIG_FEATURES]
                w["pc_prediction"] = str(rig.tree.predict(x)[0])
                rig_ingest(w, w["prediction"] or "stopped")
                if source == ESP32:  # the real fan's hours feed the fleet prediction (Fan -> fleet tab)
                    s.fan_log.add(w)
        elif not real and source == SIMULATOR and (s.rig_playing or s.rig_last is None):
            w = rig.step(s.rig_fault, s.rig_sev)
            prev = s.rig_last
            if prev is None or prev["stopped"] != w["stopped"] or prev["level"] != w["level"]:
                s.rig_acked = False  # like the board: a new level needs a new ACK
            rig_ingest({**w, "ack": s.rig_acked}, s.rig_fault)
        out = s.rig_last
        if out is None:
            st.info("Waiting for the first window..." if real else "Press Play to start.")
            return

        dot = '<span class="live-dot"></span>LIVE' if s.rig_playing else "⏸ PAUSED"
        what = (f"simulated: {s.rig_fault}, severity {s.rig_sev:.2f}" if source == SIMULATOR
                else "real motor" if source == ESP32 else "recording")
        data = ('<span class="pill" style="background:#0aac23;color:#fff">REAL SENSOR DATA</span>' if real
                and source == ESP32 else '<span class="pill" style="background:#474747;color:#fff">'
                + ("RECORDED DATA" if real else "SIMULATED DATA") + "</span>")
        st.markdown(f"{dot} {data} &nbsp; **t = {out['t']} s** &nbsp; · &nbsp; {what} &nbsp; "
                    f"{pill(out['level'])} &nbsp; action: **{out['action']}**", unsafe_allow_html=True)
        if out["stopped"]:
            st.error("⛔ The fuzzy controller asked to STOP: the motor stays off until RESET.")
        k1, k2, k3, k4, k5 = st.columns([1.7, 0.8, 0.9, 1, 1])
        if out["stopped"]:
            k1.metric("Tree", "motor stopped")
            k2.metric("Health", "—")
        else:
            label = f"Tree · {out['confidence']:.0%} sure"
            if "pc_prediction" in out:
                label += " · PC " + ("agrees ✓" if out["pc_prediction"] == out["prediction"] else "differs ✗")
            k1.metric(label, out["prediction"])
            k2.metric("Health", f"{out['health']:.0f} %")
        k3.metric("Motor command", f"{out['speed_cmd']:.0f} %")
        rpm = 0.0 if out["stopped"] else out["features"]["speed_rpm"]
        k4.metric("Speed" + (f" · true {out['true_rpm']:.0f}" if out["true_rpm"] is not None else ""),
                  f"{rpm:.0f} rpm",
                  help="Measured from the current: commutator ripple frequency / 7, no speed sensor")
        k5.metric("Vibration RMS", f"{out['features']['vib_rms']:.3f} g")

        a, b = st.columns(2)
        a.plotly_chart(waveform_chart(out["vib"], LINE, "Vibration (accelerometer), first 250 ms", "g"),
                       width="stretch", key="rig_vib")
        b.plotly_chart(waveform_chart(out["cur"], CURRENT, "Motor current, first 250 ms: the ripple gives "
                                      "the speed", "A"), width="stretch", key="rig_cur")
        a, b = st.columns([1.3, 1])
        a.plotly_chart(spectrum_chart(out["vib"], rpm), width="stretch", key="rig_fft")
        b.plotly_chart(rig_history_chart(pd.DataFrame(s.rig_hist)), width="stretch", key="rig_hist")
        left, right = st.columns([1.2, 1])
        with left:
            st.markdown("##### Decision log")
            lines = [f'<div><span class="t">{e["t"]:>4} s</span>{LEVELS[e["level"]]["icon"]} '
                     f'{e["text"]}</div>' for e in s.rig_log[:30]]
            st.markdown(f'<div class="log">{"".join(lines)}</div>', unsafe_allow_html=True)
        with right:
            al: AlertSender = s.rig_alerts
            st.markdown("##### Alerts")
            st.caption("On site: the ESP32's buzzer and LEDs warn the workers, who press ACK. Off site: each "
                       "status change, each ACK and a reminder after "
                       f"{duration(al.escalate_s)} without ACK go to the owner's Telegram through n8n ("
                       + ("**on**" if al.enabled else
                       "**off**: set PDM_ALERT_WEBHOOK in .env, see automation/README.md") + ").")
            if out is not None:
                busy = out["stopped"] or out["level"] != "healthy"
                st.markdown("Buzzer on site: " + ("🔇 off" if not busy else "🔕 silenced by ACK"
                                                  if out.get("ack") else "🔊 **alarm sounding**"))
            for a in al.sent[:5]:
                if a["event"] == "ack":
                    st.markdown(f"👷 {a['time'][11:]} · acknowledged on site · {a['fault']}")
                elif a["event"] == "escalation":
                    wait = duration(al.escalate_s)
                    st.markdown(f"🚨 {a['time'][11:]} · no ACK after {wait} · {a['fault']}")
                else:
                    st.markdown(f"{LEVELS[a['level']]['icon']} {a['time'][11:]} · {a['previous']} → "
                                f"**{a['level']}** · {a['fault']}")
            for err in al.errors[-2:]:
                st.warning(f"Telegram alert failed: {err}")
            if real and s.rig_link.messages:
                st.markdown("##### Board messages")
                st.code("\n".join(s.rig_link.messages[-12:]), language=None)

    rig_view()


# ---------- fan -> fleet: the edge feeds the failure prediction ----------

def fan_prob_chart(pred: pd.DataFrame, fails: pd.DataFrame, title: str, mild=()) -> go.Figure:
    fig = go.Figure()
    for a, b, fault in mild:  # honest: a fault that came and went without a failure
        fig.add_vrect(x0=a, x1=b, fillcolor="rgba(156,156,156,0.12)", line_width=0)
        fig.add_annotation(x=a, y=1.02, yref="paper", showarrow=False, xanchor="left",
                           text=f"mild {fault}, never failed", font=dict(size=11, color=MUTED))
    for _, f in fails.iterrows():
        fig.add_vrect(x0=f["datetime"] - pd.Timedelta(hours=24), x1=f["datetime"], fillcolor=BAND,
                      line_width=0)
        fig.add_vline(x=f["datetime"], line=dict(color=LEVELS["critical"]["color"], dash="dot", width=1.5))
        fig.add_annotation(x=f["datetime"], y=1.02, yref="paper", showarrow=False, xanchor="right",
                           text=f"⛔ {f['fault']} failure", font=dict(size=11, color="#e8eaed"))
    fig.add_hline(y=0.5, line=dict(color=AXIS, dash="dash", width=1))
    fig.add_trace(go.Scatter(x=pred["datetime"], y=pred["failure_prob"], mode="lines",
                             name="P(failure < 24 h)", line=dict(color=LINE, width=2),
                             customdata=pred["component"],
                             hovertemplate="%{y:.0%} · most likely %{customdata}<extra></extra>"))
    fig = style(fig, title, 260)
    fig.update_yaxes(range=[0, 1.05], tickformat=".0%")
    return fig


def fan_drift_chart(pred: pd.DataFrame, fails: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for _, f in fails.iterrows():
        fig.add_vline(x=f["datetime"], line=dict(color=LEVELS["critical"]["color"], dash="dot", width=1.5))
    for col, name, color in (("vibration_z_24h", "vibration", LINE), ("rotate_z_24h", "rotation", CURRENT)):
        fig.add_trace(go.Scatter(x=pred["datetime"], y=pred[col], mode="lines", name=name,
                                 line=dict(color=color, width=2),
                                 hovertemplate=f"{name}: z = %{{y:.1f}}<extra></extra>"))
    return style(fig, "What the fleet model reads: 24 h mean vs the fan's own normal (z-score)", 230)


with bridge_tab:
    st.markdown("##### One system, two levels")
    st.caption("The ESP32 (level 1) decides every second what is wrong mechanically and protects the motor. "
               "Every hour its measurements are summed up like an Azure telemetry row: rotation = the rpm "
               "measured from the current, vibration = the mean RMS, and its alarms become error codes. "
               "The fleet model (level 2), trained on the 100 Azure machines, then predicts every hour "
               "whether a failure comes within 24 h and on which part. Its inputs are what carries over "
               "between machines: each sensor's drift from the machine's OWN normal (learnt during the "
               "first 48 h) and the recent errors, not raw values in Azure units.")
    bridge_model = get_bridge(BRIDGE_MODEL)
    if bridge_model is None:
        st.info("No bridge model yet: run `python -m pdm.bridge` once (about 30 s), then reload.")
    else:
        bm = get_metrics(params.get("bridge", {}).get("metrics_path", "models/bridge_metrics.json")) or {}
        pred, fails, mild = get_fan_demo(BRIDGE_MODEL, RIG_MODEL, bridge_model)
        k1, k2, k3, k4 = st.columns(4)
        if "test" in bm:
            k1.metric("Fleet model · Azure test", f"F1 {bm['test']['macro_f1']:.3f}",
                      help="Macro F1 on the Azure test period, with drift features only")
        if "fans" in bm:
            f6 = bm["fans"]
            k2.metric("Fan failures caught", f"{f6['caught']} / {f6['failures']}",
                      help="Simulated fan lives (python -m pdm.bridge): an alarm in the 24 h before")
            k3.metric("Median warning", f"{f6['median_lead_h']:.0f} h before")
            k4.metric("False alarms", f"{f6['false_alarm_rate']:.1%} of hours",
                      help="Hours flagged far from any failure, mild faults that never failed included")
        st.markdown('<span class="pill" style="background:#474747;color:#fff">SIMULATED FAN</span> &nbsp; '
                    "30 days of one fan, failure times known in advance: the model only sees the past hours "
                    "at each point, so this is a test on the future.", unsafe_allow_html=True)
        st.plotly_chart(fan_prob_chart(pred, fails, "Fleet model on the fan: probability of a failure "
                                       "within 24 h (blue: the 24 h it should warn in)", mild),
                        width="stretch", key="fan_prob")
        st.plotly_chart(fan_drift_chart(pred, fails), width="stretch", key="fan_drift")
        rows = [{"failure": f"{f['datetime']:%b %d %H:00}", "fault": f["fault"],
                 "part": FAN_PART[f["component"]],
                 "caught": "✅" if pred.loc[(pred["datetime"] < f["datetime"]) &
                                            (pred["datetime"] >= f["datetime"] - pd.Timedelta(hours=24)),
                                            "failure_prob"].ge(0.5).any() else "❌"}
                for _, f in fails.iterrows()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        st.markdown("##### Your fan")
        hours = load_fan_hours(FAN_HOURS)
        if hours is None:
            st.caption(f"Nothing logged yet. While the Motor rig tab is connected to the ESP32, every clock "
                       f"hour is saved to `{FAN_HOURS}` (or run `python -m pdm.bridge log --port COM5`). The "
                       f"first {COMMISSIONING_H} h teach the model this fan's normal; the prediction starts "
                       f"after that.")
        elif len(hours) <= COMMISSIONING_H:
            st.markdown('<span class="pill" style="background:#0aac23;color:#fff">REAL SENSOR DATA</span>',
                        unsafe_allow_html=True)
            st.progress(len(hours) / COMMISSIONING_H,
                        f"Learning this fan's normal: {len(hours)} / {COMMISSIONING_H} h logged")
        else:
            live = predict_fan(bridge_model, hours)
            now = live.iloc[-1]
            st.markdown('<span class="pill" style="background:#0aac23;color:#fff">REAL SENSOR DATA</span> '
                        f"&nbsp; {len(hours)} h logged · last hour {now['datetime']:%Y-%m-%d %H:00}",
                        unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            c1.metric("P(failure within 24 h)", f"{now['failure_prob']:.0%}")
            c2.metric("Most likely part", FAN_PART[now["component"]])
            st.plotly_chart(fan_prob_chart(live, fails.iloc[0:0], "Your fan: probability of a failure "
                                           "within 24 h"), width="stretch", key="fan_live")
