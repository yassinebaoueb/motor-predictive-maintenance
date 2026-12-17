"""Full training pipeline: raw CSVs -> features -> split -> train -> evaluate -> saved model.

Run from the repo root:
    python -m pdm.train                     (uses params.yaml)
    python -m pdm.train --rebuild-features  (recompute the feature table)
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import pandas as pd

from pdm.config import DEFAULT_PARAMS, load_params
from pdm.data import ensure_raw, load_raw
from pdm.evaluate import evaluate
from pdm.features import LABEL, build_features, feature_columns
from pdm.models import build_model
from pdm.monitor import sensor_baseline
from pdm.split import time_split, undersample


def get_features(params: dict, rebuild: bool = False) -> pd.DataFrame:
    path = Path(params["data"]["features_path"])
    if path.exists() and not rebuild:
        print(f"Loading cached features from {path}")
        return pd.read_parquet(path)
    print("Building features from the raw CSVs (a few minutes)...")
    tables = load_raw(ensure_raw(params["data"]["raw_dir"]))
    df = build_features(tables, params["features"]["windows"], params["features"]["horizon_hours"])
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def run(params: dict, rebuild_features: bool = False) -> dict:
    df = get_features(params, rebuild_features)
    features = feature_columns(df)
    train, val, test = time_split(df, **params["split"])
    train = undersample(train, **params["undersample"])
    print(f"rows: train {len(train):,} | val {len(val):,} | test {len(test):,} | features {len(features)}")

    model = build_model(params["model"]["name"], params["model"]["params"])
    start = time.perf_counter()
    model.fit(train[features], train[LABEL])
    train_seconds = round(time.perf_counter() - start, 2)

    metrics = {
        "model": params["model"],
        "validation": evaluate(model, val[features], val[LABEL]),
        "test": evaluate(model, test[features], test[LABEL]),
    }

    out = params["output"]
    Path(out["model_path"]).parent.mkdir(parents=True, exist_ok=True)
    bundle = {"model": model, "features": features, "baseline": sensor_baseline(train), "params": params}
    joblib.dump(bundle, out["model_path"])
    with open(out["metrics_path"], "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Training time changes on every run, so it is printed, not saved: retraining keeps metrics.json stable.
    print(f"trained in {train_seconds} s")
    print(f"validation macro F1: {metrics['validation']['macro_f1']}")
    print(f"test macro F1:       {metrics['test']['macro_f1']}")
    print(f"saved {out['model_path']} and {out['metrics_path']}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the predictive maintenance model.")
    parser.add_argument("--params", default=DEFAULT_PARAMS, help="path to params.yaml")
    parser.add_argument("--rebuild-features", action="store_true", help="recompute the feature table")
    args = parser.parse_args()
    run(load_params(args.params), args.rebuild_features)


if __name__ == "__main__":
    main()
