"""K-Means anomaly detection."""

import numpy as np
import pandas as pd
import pytest

from pdm.anomaly import (
    ANOMALY_FEATURES,
    NORMAL,
    choose_k,
    compare,
    failure_events,
    fit_detector,
    hours_to_next_failure,
    warning_lead,
)
from pdm.features import LABEL

NORMAL_LEVEL = {"volt": 170.0, "rotate": 450.0, "pressure": 100.0, "vibration": 40.0}
SHIFTS = {"volt": 17.0, "rotate": -70.0, "pressure": 22.0, "vibration": 9.0}


@pytest.fixture(scope="module")
def blobs():
    """1,000 normal hours and 60 hours for each sensor drifting on its own, like the real data."""
    rng = np.random.default_rng(0)
    parts = []
    for drifting in [None, *SHIFTS]:
        n = 1000 if drifting is None else 60
        cols = {}
        for s, level in NORMAL_LEVEL.items():
            shift = SHIFTS[s] if s == drifting else 0.0
            cols[f"{s}_mean_24h"] = level + shift + rng.normal(0, 1.5, n)
        parts.append(pd.DataFrame(cols).assign(truth=drifting or NORMAL))
    return pd.concat(parts, ignore_index=True)


def test_detector_finds_normal_and_one_cluster_per_drifting_sensor(blobs):
    det = fit_detector(blobs, k=5)
    assert det.names[det.normal_cluster] == NORMAL
    assert sorted(det.names) == sorted([NORMAL, "volt high", "rotate low", "pressure high", "vibration high"])
    modes = det.mode(blobs)
    for truth, mode in {NORMAL: NORMAL, "volt": "volt high", "rotate": "rotate low"}.items():
        assert (modes[blobs["truth"] == truth] == mode).mean() > 0.95


def test_anomaly_flags_and_score(blobs):
    det = fit_detector(blobs, k=5)
    flags, score = det.is_anomaly(blobs), det.score(blobs)
    assert flags[blobs["truth"] == NORMAL].mean() < 0.05
    assert flags[blobs["truth"] != NORMAL].mean() > 0.95
    assert score[flags].min() > score[~flags].median()


def test_profile_lists_every_cluster_in_sensor_units(blobs):
    prof = fit_detector(blobs, k=5).profile()
    assert prof.loc[0, "mode"] == NORMAL
    assert prof["share"].sum() == pytest.approx(1.0)
    assert prof.loc[0, "pressure"] == pytest.approx(100, abs=1)


def test_choose_k_reports_inertia_and_silhouette(blobs):
    ks = choose_k(blobs, ks=[2, 5, 8], sample=500)
    assert list(ks["k"]) == [2, 5, 8]
    assert ks["inertia"].is_monotonic_decreasing
    assert ks.set_index("k")["silhouette"].idxmax() == 5


@pytest.fixture
def two_failures():
    """Machine 1: comp2 fails at hour 10 (labelled hours 6-9). Machine 2: comp4 fails at hour 5."""
    t0 = pd.Timestamp("2015-01-01")
    rows = []
    for m, fail_at, comp in [(1, 10, "comp2"), (2, 5, "comp4")]:
        for h in range(14):
            label = comp if fail_at - 4 <= h < fail_at else "none"
            rows.append({"machineID": m, "datetime": t0 + pd.Timedelta(hours=h), LABEL: label})
    return pd.DataFrame(rows)


def test_failure_events_one_per_labelled_block(two_failures):
    ev = failure_events(two_failures)
    assert list(ev["component"]) == ["comp2", "comp4"]
    assert list(ev["failure_time"].dt.hour) == [10, 5]


def test_warning_lead_counts_back_to_the_start_of_the_flag_run(two_failures):
    flags = pd.Series(False, index=two_failures.index)
    m1 = two_failures["machineID"] == 1
    flags[m1 & two_failures["datetime"].dt.hour.between(3, 9)] = True  # machine 1 flagged from hour 3
    lead = warning_lead(two_failures, flags, failure_events(two_failures))
    assert list(lead["caught"]) == [True, False]
    assert lead.loc[0, "lead_hours"] == 7  # hour 3 -> failure at hour 10


def test_hours_to_next_failure(two_failures):
    h = hours_to_next_failure(two_failures, failure_events(two_failures))
    first = two_failures["datetime"].dt.hour == 0
    assert list(h[first]) == [10, 5]
    assert h[(two_failures["machineID"] == 2) & (two_failures["datetime"].dt.hour == 8)].isna().all()


def test_compare_perfect_detector_vs_silent_one(two_failures):
    truth = two_failures[LABEL] != "none"
    table = compare(two_failures, {"perfect": truth, "silent": pd.Series(False, index=two_failures.index)})
    perfect, silent = table.iloc[0], table.iloc[1]
    assert perfect["failures caught"] == "2 / 2" and perfect["precision (hours)"] == 1
    assert perfect["false alarm rate"] == 0
    assert silent["failures caught"] == "0 / 2"


def test_default_features_are_the_sensor_means():
    assert ANOMALY_FEATURES == ["volt_mean_24h", "rotate_mean_24h", "pressure_mean_24h", "vibration_mean_24h"]
