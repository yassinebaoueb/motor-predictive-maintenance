"""Confusion matrix, per-class scores and feature importance used by the Analytics page."""

import json

import pandas as pd

from pdm.analytics import class_order, confusion_table, feature_importance, per_class_scores
from pdm.predict import load_bundle


def test_class_order_puts_none_first():
    assert class_order(["comp2", "none", "comp1"]) == ["none", "comp1", "comp2"]


def test_confusion_table_counts_every_row(trained_project):
    _, params = trained_project
    bundle = load_bundle(params["output"]["model_path"])
    df = pd.read_parquet(params["data"]["features_path"])
    cm = confusion_table(bundle, df)
    assert cm.values.sum() == len(df)
    assert cm.index[0] == "none" and list(cm.index) == list(cm.columns)


def test_per_class_scores_and_importance(trained_project):
    _, params = trained_project
    metrics = json.loads(open(params["output"]["metrics_path"], encoding="utf-8").read())
    scores = per_class_scores(metrics["test"])
    assert scores["class"].iloc[0] == "none"
    assert scores[["precision", "recall", "f1"]].stack().between(0, 1).all()

    imp = feature_importance(load_bundle(params["output"]["model_path"]), top=5)
    assert len(imp) == 5
    assert imp["importance"].is_monotonic_decreasing
