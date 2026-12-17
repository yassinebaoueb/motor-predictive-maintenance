"""Streamlit dashboard: the fleet at a chosen hour, and one machine in detail.

Run from the repo root (inside WSL):
    streamlit run dashboard/app.py
Settings come from params.yaml, or from the file named in the PDM_PARAMS environment variable.

Only the test period is shown: hours the model never saw during training, so what you see is honest.
All the logic lives in src/pdm (fleet, monitor, health, expert); this file only draws.
"""

import os
from datetime import timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from pdm.config import load_params
from pdm.data import SENSORS, csv_path
from pdm.fleet import failures_between, fleet_snapshot, level_counts, machine_history
from pdm.health import HEALTHY_MIN, WARNING_MIN, FuzzyHealth
from pdm.monitor import failure_probability
from pdm.predict import load_bundle

# Status colors are reserved for health levels and always shown with an icon and a label.
LEVELS = {
    "critical": {"color": "#dc3c3d", "icon": "⛔"},
    "warning": {"color": "#fbb315", "icon": "⚠️"},
    "healthy": {"color": "#0aac23", "icon": "✅"},
}
LINE = "#257de0"
BAND = "rgba(37,125,224,0.12)"
GRID = "#e7e7e7"
SENSOR_NAMES = {"volt": "Voltage (V)", "rotate": "Rotation (rpm)",
                "pressure": "Pressure", "vibration": "Vibration"}

st.set_page_config(page_title="Motor predictive maintenance", page_icon="⚙️", layout="wide")


# ---------- data (cached: loaded once, reused on every click) ----------

@st.cache_resource
def get_bundle(path: str) -> dict:
    return load_bundle(path)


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
def riskiest_hour(model_path: str, _bundle: dict, _test: pd.DataFrame) -> pd.Timestamp:
    """Default time: the riskiest hour of the test period, at least 7 days in so the charts have history."""
    later = _test[_test["datetime"] >= _test["datetime"].min() + timedelta(days=7)]
    later = later if not later.empty else _test
    return later.loc[failure_probability(_bundle, later).idxmax(), "datetime"]


@st.cache_data(show_spinner="Scoring every machine (classifier, fuzzy health, expert system)...")
def get_snapshot(model_path: str, at: pd.Timestamp, _bundle: dict, _test: pd.DataFrame) -> pd.DataFrame:
    return fleet_snapshot(_bundle, _test, at, get_fuzzy())


# ---------- small drawing helpers ----------

def badge(level: str) -> str:
    return f"{LEVELS[level]['icon']} {level}"


def base_layout(fig: go.Figure, title: str, height: int = 260) -> go.Figure:
    fig.update_layout(title=dict(text=title, font=dict(size=14)), height=height,
                      margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=-0.2))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor=GRID, gridwidth=1)
    return fig


def health_gauge(health: float, level: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=health, number=dict(suffix=" %"),
        title=dict(text=f"Health: {badge(level)}", font=dict(size=14)),
        gauge=dict(
            axis=dict(range=[0, 100]),
            bar=dict(color=LEVELS[level]["color"], thickness=0.3),
            steps=[
                dict(range=[0, WARNING_MIN], color="rgba(220,60,61,0.15)"),
                dict(range=[WARNING_MIN, HEALTHY_MIN], color="rgba(251,179,21,0.18)"),
                dict(range=[HEALTHY_MIN, 100], color="rgba(10,172,35,0.15)"),
            ],
        ),
    ))
    fig.update_layout(height=230, margin=dict(l=35, r=35, t=50, b=10))
    return fig


def add_real_failures(fig: go.Figure, real: pd.DataFrame) -> None:
    for _, f in real.iterrows():
        fig.add_vline(x=f["datetime"], line=dict(color="#191919", width=1, dash="dot"),
                      annotation_text=f"real failure: {f['failure']}", annotation_position="top left",
                      annotation_font_size=10)


def sensor_chart(history: pd.DataFrame, sensor: str, baseline: dict, real: pd.DataFrame) -> go.Figure:
    col, b = f"{sensor}_mean_24h", baseline[sensor]
    low, high = b["mean"] - 2 * b["std"], b["mean"] + 2 * b["std"]
    fig = go.Figure()
    fig.add_hrect(y0=low, y1=high, fillcolor=BAND, line_width=0)
    for y in (low, high):
        fig.add_hline(y=y, line=dict(color=LINE, width=1, dash="dash"), opacity=0.5)
    fig.add_trace(go.Scatter(x=history["datetime"], y=history[col], mode="lines", name="24 h mean",
                             line=dict(color=LINE, width=2), showlegend=False,
                             hovertemplate="%{y:.1f}<extra></extra>"))
    flagged = history[history["prediction"] != "none"]
    fig.add_trace(go.Scatter(x=flagged["datetime"], y=flagged[col], mode="markers",
                             name="model predicts a failure",
                             marker=dict(color=LEVELS["critical"]["color"], size=8, symbol="x",
                                         line=dict(color="white", width=1)),
                             customdata=flagged["prediction"],
                             hovertemplate="predicted %{customdata}<extra></extra>"))
    add_real_failures(fig, real)
    base_layout(fig, f"{SENSOR_NAMES[sensor]}: 24 h mean, normal band = mean ± 2 std")
    return fig


def probability_chart(history: pd.DataFrame, real: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Scatter(x=history["datetime"], y=history["failure_prob"], mode="lines",
                               line=dict(color=LINE, width=2), showlegend=False,
                               hovertemplate="%{y:.0%}<extra></extra>"))
    add_real_failures(fig, real)
    base_layout(fig, "Failure probability in the next 24 h (1 - P(none))")
    fig.update_yaxes(range=[0, 1.05], tickformat=".0%")
    return fig


def z_chart(row: pd.Series) -> go.Figure:
    names = [SENSOR_NAMES[s] for s in SENSORS]
    values = [row[f"{s}_z"] for s in SENSORS]
    fig = go.Figure(go.Bar(x=values, y=names, orientation="h", marker=dict(color=LINE),
                           text=[f"{v:+.1f}" for v in values], textposition="outside",
                           hovertemplate="%{y}: z = %{x:.2f}<extra></extra>"))
    for x in (-2.5, 2.5):
        fig.add_vline(x=x, line=dict(color="#666666", width=1, dash="dash"))
    fig.add_annotation(x=2.5, y=0, yref="paper", yanchor="top", text="strong drift",
                       showarrow=False, font_size=10)
    base_layout(fig, "Sensor drift now (z-score vs normal hours)", height=230)
    fig.update_layout(hovermode="closest")
    lim = max(3.5, max(abs(v) for v in values) + 1)
    fig.update_xaxes(range=[-lim, lim], zeroline=True, zerolinecolor="#c2c2c2")
    return fig


def color_level(value: str) -> str:
    level = value.split(" ", 1)[-1]
    return f"color: {LEVELS[level]['color']}; font-weight: 600" if level in LEVELS else ""


# ---------- page ----------

params = load_params(os.environ.get("PDM_PARAMS", "params.yaml"))
model_path = params["output"]["model_path"]
bundle = get_bundle(model_path)
test = get_test(params["data"]["features_path"], params["split"]["test_start"])
failures = get_failures(params["data"]["raw_dir"])

st.title("⚙️ Motor predictive maintenance")
st.caption("Test period only: hours the model never saw during training. "
           "Classifier → fuzzy health score and speed → expert system with explained rules.")

first, last = test["datetime"].min().to_pydatetime(), test["datetime"].max().to_pydatetime()
default = riskiest_hour(model_path, bundle, test).to_pydatetime()
with st.sidebar:
    st.header("Time and machine")
    at = st.slider("Hour", min_value=first, max_value=last, value=default,
                   step=timedelta(hours=1), format="YYYY-MM-DD HH:mm")
    snapshot = get_snapshot(model_path, pd.Timestamp(at), bundle, test)
    machines = snapshot["machineID"].tolist()
    machine = st.selectbox("Machine (riskiest first)", machines, index=0,
                           format_func=lambda m: f"machine {m}")
    st.caption("Default hour: the riskiest moment of the test period.")

fleet_tab, machine_tab = st.tabs(["Fleet", f"Machine {machine}"])

with fleet_tab:
    counts = level_counts(snapshot)
    cols = st.columns(3)
    for col, level in zip(cols, ("critical", "warning", "healthy"), strict=True):
        col.metric(badge(level), counts[level])
    shown = ["machineID", "level", "health", "speed", "command",
             "failure_prob", "prediction", "status", "actual"]
    table = snapshot.assign(level=snapshot["level"].map(badge))[shown]
    st.dataframe(
        table.style.map(color_level, subset=["level"]),
        hide_index=True, width="stretch",
        column_config={
            "machineID": "Machine",
            "level": "Health level",
            "health": st.column_config.NumberColumn("Health %", format="%.1f"),
            "speed": st.column_config.NumberColumn("Speed %", format="%.1f"),
            "command": "Motor command",
            "failure_prob": st.column_config.NumberColumn("Failure prob.", format="%.2f"),
            "prediction": "Predicted",
            "status": "Expert check",
            "actual": st.column_config.TextColumn("Truth (next 24 h)",
                                                  help="What really failed within 24 h: ground truth"),
        },
    )

with machine_tab:
    row = snapshot[snapshot["machineID"] == machine].iloc[0]
    history = machine_history(bundle, test, machine, at)
    real = failures_between(failures, machine, history["datetime"].min(), at)
    upcoming = failures_between(failures, machine, at, pd.Timestamp(at) + timedelta(hours=24))
    now = history.iloc[-1]

    left, mid, right = st.columns([1.2, 1, 1.2])
    left.plotly_chart(health_gauge(row["health"], row["level"]), width="stretch")
    with mid:
        st.metric(f"Motor speed command: {row['command']}", f"{row['speed']:.0f} %")
        st.metric("Failure probability (24 h)", f"{row['failure_prob']:.0%}")
        predicted = row["prediction"]
        st.markdown(f"**Predicted:** {predicted}  \n**Expert check:** {row['status']}  \n"
                    f"**Truth (next 24 h):** {row['actual']}")
    right.plotly_chart(z_chart(now), width="stretch")

    a, b = st.columns(2)
    with a:
        st.subheader("Actions")
        if row["actions"]:
            for action in row["actions"]:
                st.markdown(f"- `{action}`")
        else:
            st.markdown("No action needed.")
    with b:
        st.subheader("Why (rules that fired)")
        if row["explanation"]:
            for line in row["explanation"]:
                st.markdown(f"- {line}")
        else:
            st.markdown("No rule fired: nothing unusual.")

    st.subheader("Last 7 days")
    st.caption("✕ marks hours where the model predicted a failure. Dotted vertical lines are real "
               "past failures from PdM_failures.csv (ground truth).")
    for _, f in upcoming.iterrows():
        hours_left = (f["datetime"] - pd.Timestamp(at)) / timedelta(hours=1)
        st.info(f"Ground truth: {f['failure']} really failed on {f['datetime']:%Y-%m-%d %H:%M}, "
                f"{hours_left:.0f} h after the chosen hour.")
    st.plotly_chart(probability_chart(history, real), width="stretch")
    grid = st.columns(2)
    for i, sensor in enumerate(SENSORS):
        grid[i % 2].plotly_chart(sensor_chart(history, sensor, bundle["baseline"], real),
                                 width="stretch")
