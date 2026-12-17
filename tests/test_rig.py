"""Simulated rig signals, window features and the rig models."""

import json

import numpy as np
import pytest

from pdm.rig import FS, RIG_FEATURES, RIG_LABEL, STATES, N, simulate_dataset, simulate_window, window_features
from pdm.rig_models import run


def test_every_state_gives_one_second_of_both_signals():
    rng = np.random.default_rng(0)
    for state in STATES:
        w = simulate_window(state, rng)
        assert w["vib"].shape == w["cur"].shape == (N,)
        assert abs(w["vib"].mean()) < 1e-9  # accelerometer is AC-coupled
        assert 1000 < w["rpm"] < 1800
    with pytest.raises(ValueError):
        simulate_window("broken", rng)


def test_features_of_a_pure_sine_match_the_theory():
    t = np.arange(N) / FS
    amp, hz = 0.5, 25.0  # 25 Hz = 1,500 rpm
    f = window_features(amp * np.sin(2 * np.pi * hz * t), np.full(N, 1.2))
    assert f["vib_rms"] == pytest.approx(amp / np.sqrt(2), rel=1e-3)
    assert f["vib_crest"] == pytest.approx(np.sqrt(2), rel=1e-2)
    assert f["vib_kurtosis"] == pytest.approx(1.5, rel=1e-2)
    assert f["band_1x"] == pytest.approx(amp / np.sqrt(2), rel=0.05)
    assert f["band_2x"] < 0.01 and f["band_high"] < 0.01
    assert f["speed_rpm"] == pytest.approx(1500, abs=60)
    assert f["cur_mean"] == pytest.approx(1.2) and f["cur_ripple"] == pytest.approx(0)
    assert set(f) == set(RIG_FEATURES)


def _features(state, severity=1.0):
    w = simulate_window(state, np.random.default_rng(7), severity=severity)
    return window_features(w["vib"], w["cur"])


def test_each_fault_shows_its_textbook_signature():
    normal = _features("normal")
    assert _features("imbalance")["band_1x"] > 4 * normal["band_1x"]
    assert _features("misalignment")["band_2x"] > 10 * normal["band_2x"]
    loose = _features("looseness")
    assert loose["band_sub"] > 3 * normal["band_sub"] and loose["band_3x"] > 3 * normal["band_3x"]
    assert _features("friction")["band_high"] > 3 * normal["band_high"]
    assert _features("overload")["cur_mean"] > 1.5 * normal["cur_mean"]


def test_dataset_is_balanced_and_reproducible():
    a, b = simulate_dataset(5, seed=3), simulate_dataset(5, seed=3)
    assert a[RIG_LABEL].value_counts().to_dict() == {s: 5 for s in STATES}
    assert a.equals(b)
    assert not a.equals(simulate_dataset(5, seed=4))


def test_rig_models_train_and_save(tmp_path):
    params = {"rig": {"n_per_state": {"train": 60, "val": 30, "test": 30},
                      "seeds": {"train": 0, "val": 1, "test": 2},
                      "tree_depths": [2, 4, 6], "model_path": str(tmp_path / "rig.joblib"),
                      "metrics_path": str(tmp_path / "rig.json")}}
    out = run(params)
    m = json.loads((tmp_path / "rig.json").read_text())
    assert (tmp_path / "rig.joblib").exists()
    assert m["windows"] == {"train": 360, "val": 180, "test": 180}
    assert m["tree"]["max_depth"] <= 6
    assert m["tree"]["test"]["macro_f1"] > 0.8
    assert 2 <= m["kmeans"]["k"] <= 8
    assert out["crosstab"].to_numpy().sum() == 180
