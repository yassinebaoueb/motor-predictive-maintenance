import pandas as pd

from pdm.split import time_split, undersample


def fake_hours():
    hours = pd.date_range("2015-06-28", "2015-09-03", freq="h")
    return pd.DataFrame({"datetime": hours, "label": "none"})


def test_split_leaves_a_gap_before_each_cut():
    train, val, test = time_split(fake_hours(), "2015-07-01", "2015-09-01", gap_hours=24)
    assert train["datetime"].max() < pd.Timestamp("2015-06-30")
    assert val["datetime"].min() == pd.Timestamp("2015-07-01")
    assert val["datetime"].max() < pd.Timestamp("2015-08-31")
    assert test["datetime"].min() == pd.Timestamp("2015-09-01")


def test_split_periods_do_not_overlap():
    train, val, test = time_split(fake_hours(), "2015-07-01", "2015-09-01")
    assert train["datetime"].max() < val["datetime"].min()
    assert val["datetime"].max() < test["datetime"].min()


def test_undersample_keeps_every_failure():
    df = pd.DataFrame({"label": ["comp1"] * 5 + ["none"] * 100})
    out = undersample(df, n_none=10)
    assert (out["label"] == "comp1").sum() == 5
    assert (out["label"] == "none").sum() == 10
