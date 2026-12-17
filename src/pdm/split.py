"""Time-based train / validation / test split and undersampling."""

import pandas as pd

from pdm.features import LABEL, NO_FAILURE


def time_split(df: pd.DataFrame, val_start: str, test_start: str, gap_hours: int = 24):
    """Cut by date, leaving `gap_hours` empty before each cut so labels never cross periods."""
    gap = pd.Timedelta(hours=gap_hours)
    val_start, test_start = pd.Timestamp(val_start), pd.Timestamp(test_start)
    t = df["datetime"]
    train = df[t < val_start - gap]
    val = df[(t >= val_start) & (t < test_start - gap)]
    test = df[t >= test_start]
    return train, val, test


def undersample(df: pd.DataFrame, n_none: int, seed: int = 42) -> pd.DataFrame:
    """Keep every failure row and a random sample of `n_none` normal rows."""
    fail = df[df[LABEL] != NO_FAILURE]
    none = df[df[LABEL] == NO_FAILURE]
    none = none.sample(n=min(n_none, len(none)), random_state=seed)
    return pd.concat([fail, none]).sample(frac=1, random_state=seed).reset_index(drop=True)
