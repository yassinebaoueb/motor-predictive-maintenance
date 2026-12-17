"""Load the saved model and predict; used by the dashboard and any other consumer."""

from pathlib import Path

import joblib
import pandas as pd


def load_bundle(path: str | Path = "models/model.joblib") -> dict:
    return joblib.load(path)


def predict(bundle: dict, df: pd.DataFrame) -> pd.Series:
    """df must already contain the feature columns (built with pdm.features)."""
    return pd.Series(bundle["model"].predict(df[bundle["features"]]), index=df.index, name="prediction")
