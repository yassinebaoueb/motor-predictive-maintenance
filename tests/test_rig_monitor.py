import numpy as np
import pytest

from pdm.rig import FS, N
from pdm.rig_monitor import HOLD_WINDOWS, RigController, load_rig_tree, spectrum


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    return load_rig_tree(str(tmp_path_factory.mktemp("rig") / "missing.joblib"))  # quick fallback tree


def test_healthy_motor_keeps_running_fast(tree):
    rig = RigController(tree, seed=0)
    for _ in range(10):
        out = rig.step("normal", 0.3)
    assert not rig.stopped and rig.speed_cmd > 80
    assert out["prediction"] == "normal" and out["level"] == "healthy"


def test_severe_fault_stops_and_latches_until_reset(tree):
    rig = RigController(tree, seed=0)
    for _ in range(5):
        rig.step("misalignment", 1.0)
    assert rig.stopped and rig.speed_cmd == 0
    assert rig.step("normal", 0.3)["stopped"]  # stays stopped even if the fault is gone
    rig.reset()
    assert rig.step("normal", 0.3)["prediction"] == "normal" and not rig.stopped


def test_mild_fault_slows_down_and_keeps_its_diagnosis(tree):
    rig = RigController(tree, seed=1)
    outs = [rig.step("misalignment", 0.3) for _ in range(15)]
    assert rig.speed_cmd < 70 and not rig.stopped
    assert sum(o["prediction"] == "misalignment" for o in outs[-10:]) >= 9  # bands follow the speed


def test_hold_time_before_speeding_up_again(tree):
    rig = RigController(tree, seed=2)
    for _ in range(10):
        rig.step("misalignment", 0.3)
    slow = rig.speed_cmd
    for _ in range(HOLD_WINDOWS - 1):
        rig.step("normal", 0.3)
    assert rig.speed_cmd <= slow + 1e-9
    for _ in range(10):
        rig.step("normal", 0.3)
    assert rig.speed_cmd > slow + 10


def test_spectrum_peak_is_the_sine_amplitude():
    t = np.arange(N) / FS
    freqs, amp = spectrum(0.2 * np.sin(2 * np.pi * 50 * t), FS)
    assert freqs[np.argmax(amp)] == pytest.approx(50)
    assert amp.max() == pytest.approx(0.2, rel=0.02)
