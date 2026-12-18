"""The ESP32 C code gives the same answers as Python.

The portable core (firmware/esp32_pdm/pdm_core.c) and a freshly exported model.h are compiled for
the PC with a C compiler and driven through tests/c/harness.c. Skipped when no compiler exists
(CI on Ubuntu has gcc; locally `pip install ziglang` provides one).
"""

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from pdm.export_c import tree_to_c
from pdm.rig import RIG_FEATURES, RIG_LABEL, STATES, simulate_dataset, simulate_window, window_features
from pdm.rig_health import level, rig_health

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "firmware" / "esp32_pdm"
HARNESS = ROOT / "tests" / "c" / "harness.c"


def _compiler() -> list[str] | None:
    for cc in ("gcc", "cc", "clang"):
        if shutil.which(cc):
            return [cc]
    try:
        subprocess.run([sys.executable, "-m", "ziglang", "version"], check=True, capture_output=True)
        return [sys.executable, "-m", "ziglang", "cc"]
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


@pytest.fixture(scope="module")
def rig_tree():
    train = simulate_dataset(80, seed=0)
    tree = DecisionTreeClassifier(max_depth=5, random_state=0).fit(train[RIG_FEATURES], train[RIG_LABEL])
    return tree


@pytest.fixture(scope="module")
def harness(rig_tree, tmp_path_factory):
    cc = _compiler()
    if cc is None:
        pytest.skip("no C compiler available")
    build = tmp_path_factory.mktemp("c")
    (build / "model.h").write_text(tree_to_c(rig_tree, RIG_FEATURES, STATES), encoding="utf-8")
    exe = build / "harness"
    subprocess.run([*cc, "-O2", "-std=c99", "-Wall", "-Werror", f"-I{build}", f"-I{CORE}",
                    str(HARNESS), str(CORE / "pdm_core.c"), "-o", str(exe), "-lm"], check=True)

    def run(*args: str, stdin: str = "") -> str:
        return subprocess.run([str(exe), *args], input=stdin, capture_output=True, text=True,
                              check=True).stdout
    return run


def test_c_features_match_python(harness):
    rng = np.random.default_rng(1)
    for state in STATES:
        w = simulate_window(state, rng)
        stdin = " ".join(f"{v:.9g}" for v in np.concatenate([w["vib"], w["cur"]]))
        c = np.array(harness("features", stdin=stdin).split(), dtype=float)
        py = np.array([window_features(w["vib"], w["cur"])[f] for f in RIG_FEATURES])
        np.testing.assert_allclose(c, py, rtol=2e-3, atol=1e-5, err_msg=state)


def test_c_tree_matches_sklearn(harness, rig_tree):
    test = simulate_dataset(40, seed=5)
    x = test[RIG_FEATURES].astype(np.float32)
    out = harness("predict", stdin="\n".join(" ".join(f"{v:.9g}" for v in row) for row in x.to_numpy()))
    c_states = [STATES[int(line.split()[0])] for line in out.splitlines()]
    assert c_states == list(rig_tree.predict(x))


def test_c_fuzzy_health_matches_python(harness):
    cases = [(0.03, 1.0, 0.0), (0.04, 1.0, 1.0), (0.13, 1.1, 1.0), (0.30, 1.0, 1.0),
             (0.04, 1.35, 0.0), (0.05, 1.9, 1.0), (0.09, 1.25, 0.6), (0.18, 1.55, 0.9)]
    out = harness("health", stdin="\n".join(" ".join(map(str, c)) for c in cases)).splitlines()
    for case, line in zip(cases, out, strict=True):
        h, s, lvl = line.split()
        py_h, py_s = rig_health(*case)
        assert float(h) == pytest.approx(py_h, abs=0.05), case
        assert float(s) == pytest.approx(py_s, abs=0.05), case
        assert lvl == level(py_h)


def test_fuzzy_rules_behave_like_an_operator():
    healthy, _ = rig_health(0.03, 1.0, 0.0)
    assert level(healthy) == "healthy"
    h, s = rig_health(0.35, 1.0, 1.0)  # strong vibration: stop
    assert level(h) == "critical" and s < 20
    h, s = rig_health(0.04, 1.9, 1.0)  # heavy overload: critical, slow down
    assert level(h) == "critical" and 20 < s < 80


def test_c_simulator_is_recognised_by_the_tree(harness):
    """The C port of the simulator produces windows the tree classifies like the Python ones."""
    correct = {}
    for idx, state in enumerate(STATES):
        rows = harness("simulate", str(idx), "1.0", "1.0", str(100 + idx), "30").splitlines()
        preds = [int(r.split()[-1]) for r in rows]
        correct[state] = np.mean(np.array(preds) == idx)
    assert pd.Series(correct).mean() > 0.85, correct


def test_committed_model_header_compiles_and_recognises_the_states(tmp_path):
    """firmware/esp32_pdm/model.h (the tree really flashed on the board) is valid C and works."""
    cc = _compiler()
    if cc is None:
        pytest.skip("no C compiler available")
    exe = tmp_path / "harness"
    subprocess.run([*cc, "-O2", "-std=c99", "-Wall", "-Werror", f"-I{CORE}", str(HARNESS),
                    str(CORE / "pdm_core.c"), "-o", str(exe), "-lm"], check=True)
    rates = []
    for idx in range(len(STATES)):
        out = subprocess.run([str(exe), "simulate", str(idx), "0.8", "1.0", str(7 + idx), "20"],
                             capture_output=True, text=True, check=True).stdout
        rates.append(np.mean([int(r.split()[-1]) == idx for r in out.splitlines()]))
    assert np.mean(rates) > 0.85, rates


@pytest.mark.parametrize("state", ["misalignment", "imbalance", "normal"])
def test_stream_line_carries_the_window_and_the_decision(harness, rig_tree, state):
    """The firmware's PDM line, decoded on the PC, gives back the board's window (int16, so tiny
    rounding) and the board's decision: what the dashboard and the recordings rely on."""
    from pdm.rig_stream import decode, parse_line

    feats, line = harness("stream", str(STATES.index(state)), "0.9", "0.6", "5").splitlines()
    board = np.array(feats.split(), dtype=float)
    w = decode(parse_line(line))
    assert len(w["vib"]) == len(w["cur"]) == 1024 and not w["stopped"] and not w["ack"]
    pc = np.array([w["features"][k] for k in RIG_FEATURES])
    assert pc == pytest.approx(board, rel=2e-2, abs=2e-3)
    assert w["prediction"] == rig_tree.predict(pd.DataFrame([w["features"]])[RIG_FEATURES])[0]
    assert w["t"] == 7 and 0 <= w["health"] <= 100


def test_stream_line_of_a_stopped_motor(harness):
    from pdm.rig_stream import decode, parse_line

    _, line = harness("stream", "-1", "0", "0", "5").splitlines()
    w = decode(parse_line(line))
    assert w["stopped"] and w["prediction"] is None and w["level"] == "critical"
    assert w["ack"]  # the harness sends the ACK flag with a stopped motor: a worker silenced the alarm
    assert abs(w["features"]["cur_mean"]) < 0.01  # no current through a stopped motor



def test_buzzer_patterns_for_the_workers_on_site(harness):
    ticks = {lvl: harness("alarm", str(lvl), "80000").strip() for lvl in (0, 1, 2)}
    assert set(ticks[0]) == {"0"}  # healthy: silent
    warn = ticks[1]
    assert warn[:3] == "111" and warn[3:40] == "0" * 37 and warn[40] == "1"  # 150 ms beep every 2 s
    assert set(warn[600:]) == {"0"}  # silent after 30 s (the yellow LED stays on)
    crit = ticks[2]
    assert crit[:10] == "1111110000" and crit[1180:1190] == "1111110000"  # fast alarm for 60 s
    late = crit[1200:]
    assert late[:4] == "1111" and late[4:200] == "0" * 196  # then a reminder every 10 s
