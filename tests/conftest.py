"""Shared test fixtures: a tiny fake copy of the Azure dataset and a model trained on it."""

import numpy as np
import pandas as pd
import pytest
import yaml

from pdm.data import SENSORS, csv_path
from pdm.train import run


def _write_fake_raw(raw_dir):
    rng = np.random.default_rng(0)
    hours = pd.date_range("2015-01-01", "2015-12-31", freq="h")
    tel = pd.concat(
        pd.DataFrame({"datetime": hours, "machineID": m,
                      **{s: rng.normal(100, 10, len(hours)) for s in SENSORS}})
        for m in [1, 2]
    )
    fail_times = pd.date_range("2015-01-15", "2015-12-15", freq="10D")
    comps = [f"comp{i % 4 + 1}" for i in range(len(fail_times))]
    failures = pd.DataFrame({"datetime": fail_times, "machineID": 1, "failure": comps})
    errors = pd.DataFrame({"datetime": fail_times - pd.Timedelta(hours=5), "machineID": 1,
                           "errorID": [f"error{i % 5 + 1}" for i in range(len(fail_times))]})
    maint = failures.rename(columns={"failure": "comp"})
    machines = pd.DataFrame({"machineID": [1, 2], "model": ["model1", "model3"], "age": [10, 5]})
    for name, df in [("telemetry", tel), ("errors", errors), ("maint", maint),
                     ("failures", failures), ("machines", machines)]:
        df.to_csv(csv_path(raw_dir, name), index=False)


@pytest.fixture(autouse=True)
def no_real_alerts(monkeypatch):
    """Tests never reach the owner's Telegram: the dashboard test would otherwise read the real .env and
    post its simulated alerts to n8n. Port 9 refuses at once; tests that need a URL set their own."""
    monkeypatch.setenv("PDM_ALERT_WEBHOOK", "http://127.0.0.1:9/tests-never-alert")


@pytest.fixture
def write_fake_raw():
    """Function that writes the 5 fake CSVs into a folder."""
    return _write_fake_raw


def fake_params(root) -> dict:
    return {
        "data": {"raw_dir": str(root), "features_path": str(root / "features.parquet")},
        "features": {"windows": [3, 24], "horizon_hours": 24},
        "split": {"val_start": "2015-07-01", "test_start": "2015-09-01", "gap_hours": 24},
        "undersample": {"n_none": 500, "seed": 42},
        "model": {"name": "decision_tree", "params": {"max_depth": 5, "random_state": 42}},
        "output": {"model_path": str(root / "model.joblib"), "metrics_path": str(root / "metrics.json")},
        # not trained in the shared fixture: the dashboard shows how to train it
        "bridge": {"model_path": str(root / "bridge.joblib"), "metrics_path": str(root / "bridge.json"),
                   "hours_path": str(root / "fan_hours.csv")},
    }


@pytest.fixture(scope="session")
def trained_project(tmp_path_factory):
    """Fake data + a trained model + a params.yaml pointing to them (built once for all tests)."""
    root = tmp_path_factory.mktemp("project")
    _write_fake_raw(root)
    params = fake_params(root)
    run(params)
    params_path = root / "params.yaml"
    params_path.write_text(yaml.safe_dump(params), encoding="utf-8")
    return params_path, params
