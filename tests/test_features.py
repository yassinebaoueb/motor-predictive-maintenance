import pandas as pd

from pdm.features import add_days_since, add_label, add_rolling

HOURS = pd.date_range("2015-01-01", periods=48, freq="h")


def fake_telemetry():
    return pd.DataFrame({"machineID": 1, "datetime": HOURS})


def test_label_marks_the_24_hours_before_a_failure():
    failures = pd.DataFrame({"machineID": [1], "datetime": [HOURS[30]], "failure": ["comp2"]})
    tel = add_label(fake_telemetry(), failures)
    flagged = tel[tel["label"] == "comp2"]["datetime"]
    assert len(flagged) == 24
    assert flagged.min() == HOURS[7]
    assert flagged.max() == HOURS[30]


def test_days_since_does_not_see_the_current_hour():
    maint = pd.DataFrame({"machineID": [1], "datetime": [HOURS[5]], "comp": ["comp1"]})
    tel = add_days_since(fake_telemetry(), maint)
    assert pd.isna(tel.loc[5, "days_since_comp1"])
    assert tel.loc[6, "days_since_comp1"] == 1 / 24


def test_rolling_mean_needs_a_full_window():
    tel = fake_telemetry()
    for s in ["volt", "rotate", "pressure", "vibration"]:
        tel[s] = range(48)
    tel = add_rolling(tel)
    assert tel["volt_mean_3h"].isna().sum() == 2
    assert tel.loc[2, "volt_mean_3h"] == 1.0
