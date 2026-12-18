"""The fleet views and the Streamlit dashboard, on the tiny fake dataset."""

from pathlib import Path

import pandas as pd
import pytest

from pdm.data import csv_path
from pdm.fleet import (
    assess_machine,
    detect_alerts,
    failures_between,
    fleet_snapshot,
    level_counts,
    machine_history,
    replay_start,
)
from pdm.predict import load_bundle

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


@pytest.fixture(scope="module")
def project(trained_project):
    params_path, params = trained_project
    bundle = load_bundle(params["output"]["model_path"])
    df = pd.read_parquet(params["data"]["features_path"])
    return params_path, params, bundle, df


def test_snapshot_has_one_assessed_row_per_machine(project):
    _, _, bundle, df = project
    at = pd.Timestamp("2015-10-01 12:00")
    snap = fleet_snapshot(bundle, df, at)
    assert sorted(snap["machineID"]) == sorted(df["machineID"].unique())
    assert (snap["datetime"] <= at).all()
    assert snap["failure_prob"].is_monotonic_decreasing
    assert {"health", "level", "speed", "actions", "explanation", "actual"} <= set(snap.columns)


def test_snapshot_never_uses_future_readings(project):
    _, _, bundle, df = project
    at = pd.Timestamp("2015-10-01 12:00")
    snap = fleet_snapshot(bundle, df, at)
    assert (snap["datetime"] == at).all()


def test_snapshot_before_any_data_is_empty(project):
    _, _, bundle, df = project
    assert fleet_snapshot(bundle, df, "2000-01-01").empty


def test_history_covers_the_window_of_one_machine(project):
    _, _, bundle, df = project
    end = pd.Timestamp("2015-10-01 12:00")
    h = machine_history(bundle, df, 1, end, hours=48)
    assert len(h) == 48
    assert h["datetime"].max() == end
    assert h["datetime"].is_monotonic_increasing
    assert h["failure_prob"].between(0, 1).all()
    assert {"volt_z", "prediction", "actual"} <= set(h.columns)


def test_level_counts_has_all_levels():
    counts = level_counts(pd.DataFrame({"level": ["critical", "critical", "healthy"]}))
    assert counts == {"critical": 2, "warning": 0, "healthy": 1}


def test_failures_between_keeps_one_machine_and_window(project):
    _, params, _, _ = project
    failures = pd.read_csv(csv_path(params["data"]["raw_dir"], "failures"), parse_dates=["datetime"])
    f = failures_between(failures, 1, "2015-09-01", "2015-10-01")
    assert len(f) == 3
    assert failures_between(failures, 2, "2015-09-01", "2015-10-01").empty
    assert failures_between(None, 1, "2015-09-01", "2015-10-01").empty


def test_dashboard_runs_without_error(project, monkeypatch):
    from streamlit.testing.v1 import AppTest

    params_path, _, _, df = project
    monkeypatch.setenv("PDM_PARAMS", str(params_path))
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception
    assert len(at.tabs) == 6
    assert at.selectbox[0].value in set(df["machineID"])

    # press Play: the live fragment advances one hour per run
    at.button[0].click().run()
    assert not at.exception

    # move the time slider to another hour of the test period: the page must redraw without error
    at.sidebar.slider[0].set_value(pd.Timestamp("2015-10-01 12:00").to_pydatetime()).run()
    assert not at.exception

    # motor rig tab: pick a fault, play (one ESP32 step per run), then RESET
    at.selectbox(key="rig_fault").set_value("misalignment").run()
    at.slider(key="rig_sev").set_value(1.0).run()
    at.button(key="rig_play").click().run()
    assert not at.exception
    at.button(key="rig_reset").click().run()
    assert not at.exception
    assert at.selectbox(key="rig_fault").value == "normal"  # RESET = the fault was fixed


def test_fan_to_fleet_tab_with_a_bridge_model_and_logged_hours(project, tmp_path, monkeypatch):
    import yaml
    from streamlit.testing.v1 import AppTest

    from pdm.bridge import FAN_ID, run

    _, params, _, _ = project
    bridge = {"depths": [4], "model_path": str(tmp_path / "bridge.joblib"),
              "metrics_path": str(tmp_path / "bridge.json"), "hours_path": str(tmp_path / "hours.csv")}
    params = {**params, "bridge": bridge, "rig": {"model_path": str(tmp_path / "rig.joblib")}}
    run(params, n_fans=1, days=30)
    t = pd.date_range("2026-12-01", periods=60, freq="h")
    pd.DataFrame({"machineID": FAN_ID, "datetime": t, "windows": 3600, "rotate": 1500.0,
                  "vibration": [0.05] * 50 + [0.3] * 10, "volt": None, "pressure": None,
                  "alarm_rotate": 0.0, "alarm_vibration": [0.0] * 50 + [0.9] * 10}).to_csv(
        bridge["hours_path"], index=False)
    path = tmp_path / "params.yaml"
    path.write_text(yaml.safe_dump(params), encoding="utf-8")
    monkeypatch.setenv("PDM_PARAMS", str(path))
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "Fan failures caught" in labels and "P(failure within 24 h)" in labels


def test_replay_starts_before_the_riskiest_hour(project):
    _, _, bundle, df = project
    start = replay_start(bundle, df, 1, hours_before=72)
    assert df.loc[df["machineID"] == 1, "datetime"].min() <= start
    row = assess_machine(bundle, df, 1, start)
    assert row["datetime"] == start
    assert assess_machine(bundle, df, 1, "2000-01-01") is None


def _reading(level, prediction="none", actions=(), health=90.0):
    return {"level": level, "prediction": prediction, "actions": list(actions), "health": health,
            "failure_prob": 0.9, "status": "confirmed"}


def test_alerts_when_health_drops_and_failure_is_predicted():
    events = detect_alerts(_reading("healthy"),
                           _reading("critical", "comp2", ["replace_comp2", "stop_motor"], 12))
    texts = [e["text"] for e in events]
    assert any("dropped to critical" in t for t in texts)
    assert any("predicts comp2" in t for t in texts)
    assert "action: replace_comp2" in texts and "action: stop_motor" in texts
    assert {e["level"] for e in events} == {"critical"}


def test_no_alert_when_nothing_changes():
    r = _reading("warning", actions=["reduce_speed"], health=45)
    assert detect_alerts(r, dict(r)) == []
    assert detect_alerts(None, _reading("healthy")) == []
    assert "recovered" in detect_alerts(_reading("critical"), _reading("healthy"))[0]["text"]


def test_alerts_when_k_means_leaves_and_reenters_the_normal_cluster():
    normal = {**_reading("healthy"), "anomaly_mode": "normal", "anomaly_score": 0.8}
    drift = {**normal, "anomaly_mode": "pressure high", "anomaly_score": 4.2}
    out = detect_alerts(normal, drift)
    assert out == [{"level": "warning", "text": "K-Means: unusual pattern, pressure high (score 4.2)"}]
    assert "back in the normal cluster" in detect_alerts(drift, normal)[0]["text"]
    assert detect_alerts(drift, dict(drift)) == []
    assert "pressure high" in detect_alerts(None, drift)[0]["text"]
