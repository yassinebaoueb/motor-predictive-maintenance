import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from pdm.bridge import (
    BRIDGE_FEATURES,
    alarms_to_errors,
    baseline,
    bridge_features,
    evaluate_fans,
    predict_fan,
    simulate_fan_life,
)
from pdm.data import SENSORS
from pdm.features import LABEL
from pdm.rig_monitor import load_rig_tree

ERRS = ["error1", "error2", "error3", "error4", "error5"]


def _hourly(n=300, machine=1, **cols):
    df = pd.DataFrame({"machineID": machine, "datetime": pd.date_range("2015-01-01", periods=n, freq="h"),
                       **{s: 100.0 + np.random.default_rng(machine).normal(0, 2, n) for s in SENSORS},
                       **{e: 0 for e in ERRS}})
    for k, v in cols.items():
        df[k] = v
    return df


def test_z_scores_are_relative_to_each_machine_and_missing_sensors_are_neutral():
    a, b = _hourly(machine=1), _hourly(machine=2)
    b[SENSORS] += 500  # another machine type: other units, same behaviour
    b.loc[b.index[-24:], "vibration"] += 20  # but a drift at the end
    b["pressure"] = np.nan  # not fitted
    df = pd.concat([a, b])
    f = bridge_features(df, baseline(df))
    last = f.groupby("machineID").tail(1).set_index("machineID")
    assert abs(last.loc[1, "vibration_z_24h"]) < 1.5
    assert last.loc[2, "vibration_z_24h"] > 5
    assert (f.loc[f["machineID"] == 2, "pressure_z_24h"] == 0).all()


def test_errors_are_grouped_by_sensor_and_counted_over_24_h():
    df = _hourly(48)
    df.loc[10, "error2"], df.loc[11, "error3"], df.loc[12, "error5"] = 1, 1, 1
    f = bridge_features(df, baseline(df))
    assert f.loc[20, "rotate_errors_24h"] == 2 and f.loc[20, "vibration_errors_24h"] == 1
    assert f.loc[40, "rotate_errors_24h"] == 0  # older than 24 h


def test_segment_restarts_the_history_after_a_repair():
    df = _hourly(100)
    df.loc[40:59, "vibration"] += 30
    df["segment"] = (df.index >= 60).astype(int)
    f = bridge_features(df, baseline(df.iloc[:30]))
    assert f.loc[59, "vibration_z_24h"] > 3 and f.loc[65, "vibration_z_24h"] == 0


def test_edge_alarms_become_rare_error_codes():
    hours = pd.DataFrame({"alarm_rotate": [0.8] * 30, "alarm_vibration": [0.0] * 29 + [1.0]})
    e = alarms_to_errors(hours, quiet_h=12)
    assert e["error2"].sum() == 3 and e["error5"].sum() == 1 and e["error1"].sum() == 0


@pytest.fixture(scope="module")
def bridge_model():
    """A bridge model trained on a small Azure-like fleet where vibration drifts before comp4 failures
    and rotation drops before comp2 failures (the EDA's pattern)."""
    rng = np.random.default_rng(0)
    rows = []
    for m in range(1, 7):
        df = _hourly(2000, machine=m)
        df[LABEL] = "none"
        for k, t in enumerate(range(300, 1900, 200)):
            comp, s, sign, err = (("comp4", "vibration", 1, "error5") if (k + m) % 2 else
                                  ("comp2", "rotate", -1, "error2"))
            df.loc[t - 36:t - 1, s] += sign * np.linspace(0, 15, 36)
            df.loc[t - int(rng.integers(5, 20)), err] = 1
            df.loc[t - 24:t - 1, LABEL] = comp
        rows.append(df)
    df = pd.concat(rows, ignore_index=True)
    f = bridge_features(df, baseline(df.groupby("machineID").head(200)))
    y = df.sort_values(["machineID", "datetime"])[LABEL].to_numpy()
    return RandomForestClassifier(n_estimators=50, max_depth=8, random_state=0).fit(f[BRIDGE_FEATURES], y)


def test_fan_failure_is_predicted_before_it_happens(bridge_model, tmp_path):
    tree = load_rig_tree(str(tmp_path / "none.joblib"))
    hours, fails = simulate_fan_life(tree, 8, [(120, "imbalance"), (170, "friction")], seed=1,
                                     windows_per_hour=3, ramp_h=36)
    assert hours.loc[130, "segment"] == 1 and hours["volt"].isna().all()
    pred = predict_fan(bridge_model, hours)
    assert pred["failure_prob"].iloc[:48].eq(0).all()  # still learning the fan's normal
    m = evaluate_fans(pred, fails)
    # friction also shakes the fan, so this toy fleet (one drift per part) may blame the rotor side;
    # the real Azure-trained model gets the part right (models/bridge_metrics.json)
    assert m["caught"] == 2 and m["right_part"] >= 1 and m["median_lead_h"] >= 12
    assert m["false_alarm_rate"] < 0.1


def test_bridge_pipeline_runs_end_to_end(trained_project, tmp_path):
    from pdm.bridge import run

    _, params = trained_project
    params = {**params, "bridge": {"depths": [4], "model_path": str(tmp_path / "b.joblib"),
                                   "metrics_path": str(tmp_path / "b.json")},
              "rig": {"model_path": str(tmp_path / "missing.joblib")}}
    out = run(params, n_fans=1, days=30)
    assert {"test", "fans", "max_depth"} <= set(out["metrics"])
    assert out["metrics"]["fans"]["failures"] == 2 and (tmp_path / "b.json").exists()


def test_live_windows_are_logged_one_row_per_hour(tmp_path):
    from pdm.bridge import FanHourLog, load_fan_hours

    path = tmp_path / "hours.csv"
    log = FanHourLog(path)
    feats = {"speed_rpm": 1500.0, "vib_rms": 0.05}
    t0 = pd.Timestamp("2026-12-18 10:00")
    for i in range(10):
        assert log.add({"stopped": False, "features": feats, "prediction": "normal"},
                       t0 + pd.Timedelta(minutes=5 * i)) is None
    row = log.add({"stopped": False, "features": {**feats, "vib_rms": 0.3}, "prediction": "imbalance"},
                  t0 + pd.Timedelta(minutes=61))
    assert row["rotate"] == 1500 and row["windows"] == 10 and row["alarm_vibration"] == 0
    log.add({"stopped": True}, t0 + pd.Timedelta(minutes=70))  # stopped: counted as the last fault
    log.flush()
    hours = load_fan_hours(path)
    assert len(hours) == 2 and hours.loc[1, "alarm_vibration"] == 1.0 and hours.loc[1, "error5"] == 1
    assert load_fan_hours(tmp_path / "none.csv") is None
