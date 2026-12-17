"""End-to-end run of the training pipeline on a tiny fake dataset."""

import json

import numpy as np
import pandas as pd

from pdm.data import SENSORS, csv_path
from pdm.monitor import assess
from pdm.predict import load_bundle, predict
from pdm.train import run


def write_fake_raw(raw_dir):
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


def test_pipeline_trains_saves_and_predicts(tmp_path):
    write_fake_raw(tmp_path)
    params = {
        "data": {"raw_dir": str(tmp_path), "features_path": str(tmp_path / "features.parquet")},
        "features": {"windows": [3, 24], "horizon_hours": 24},
        "split": {"val_start": "2015-07-01", "test_start": "2015-09-01", "gap_hours": 24},
        "undersample": {"n_none": 500, "seed": 42},
        "model": {"name": "decision_tree", "params": {"max_depth": 5, "random_state": 42}},
        "output": {
            "model_path": str(tmp_path / "model.joblib"),
            "metrics_path": str(tmp_path / "metrics.json"),
        },
    }
    metrics = run(params)

    assert 0 <= metrics["test"]["macro_f1"] <= 1
    assert json.loads((tmp_path / "metrics.json").read_text())["model"]["name"] == "decision_tree"

    bundle = load_bundle(tmp_path / "model.joblib")
    df = pd.read_parquet(tmp_path / "features.parquet")
    assert len(predict(bundle, df.head(10))) == 10

    report = assess(bundle, df.head(5))
    assert report["health"].between(0, 100).all()
    assert set(report["level"]) <= {"healthy", "warning", "critical"}
