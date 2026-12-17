"""End-to-end run of the training pipeline on a tiny fake dataset."""

import json

import pandas as pd

from pdm.monitor import assess
from pdm.predict import load_bundle, predict
from pdm.train import run


def test_pipeline_trains_saves_and_predicts(tmp_path, write_fake_raw):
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
