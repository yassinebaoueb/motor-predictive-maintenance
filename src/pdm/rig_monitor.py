"""Python twin of the ESP32 loop (firmware/esp32_pdm/esp32_pdm.ino), for the dashboard's Rig page.

Each step does what the board does in one second: simulate (or read) a window at the current speed
command, compute the features, run the Decision Tree, run the fuzzy controller, then update the
speed command with the same rules as the firmware: stop latch below 20 %, 10 s hold after a
warning, and smoothing.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from pdm.rig import RIG_FEATURES, simulate_stopped, simulate_window, window_features
from pdm.rig_health import ACTIONS, level, rig_health

NOMINAL_CURRENT = 1.2   # A, same as the firmware
HOLD_WINDOWS = 10       # s without warning before the motor may speed up again
STOP_BELOW = 20.0       # % speed asked by the fuzzy controller that means "stop"


@dataclass
class RigController:
    tree: object                      # fitted DecisionTreeClassifier on RIG_FEATURES
    seed: int = 0
    speed_cmd: float = 100.0
    stopped: bool = False
    hold: int = 0
    t: int = 0
    history: list = field(default_factory=list)
    rng: np.random.Generator = field(init=False)

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)

    def reset(self) -> None:
        """Maintenance done: restart at full speed."""
        self.stopped, self.speed_cmd, self.hold = False, 100.0, 0

    def step(self, state: str, severity: float) -> dict:
        """One second of the board. Returns the signals, the features and every decision."""
        self.t += 1
        if self.stopped:  # the board keeps measuring a motor that does not turn
            w = simulate_stopped(self.rng)
            f = window_features(w["vib"], w["cur"])
            out = {"t": self.t, "state": state, "severity": severity, "stopped": True, "speed_cmd": 0.0,
                   "health": None, "level": "critical", "prediction": None, "confidence": None,
                   "action": "press RESET", "features": f, "vib": w["vib"], "cur": w["cur"], "true_rpm": 0.0}
            self.history.append({k: v for k, v in out.items() if k not in ("vib", "cur", "features")}
                                | {"rpm": 0.0, "vib_rms": f["vib_rms"]})
            return out
        w = simulate_window(state, self.rng, severity=severity, speed_factor=self.speed_cmd / 100)
        f = window_features(w["vib"], w["cur"])
        x = pd.DataFrame([f])[RIG_FEATURES]
        proba = self.tree.predict_proba(x)[0]
        k = int(np.argmax(proba))
        prediction, confidence = str(self.tree.classes_[k]), float(proba[k])
        fault = 0.0 if prediction == "normal" else confidence
        health, speed = rig_health(f["vib_rms"], f["cur_mean"] / NOMINAL_CURRENT, fault)
        lvl = level(health)
        if speed < STOP_BELOW:
            self.stopped, self.speed_cmd = True, 0.0
        else:
            if lvl != "healthy" or prediction != "normal":
                self.hold = HOLD_WINDOWS
            elif self.hold > 0:
                self.hold -= 1
            if self.hold > 0:
                speed = min(speed, self.speed_cmd)
            self.speed_cmd = 0.5 * self.speed_cmd + 0.5 * speed
        out = {"t": self.t, "state": state, "severity": severity, "stopped": self.stopped,
               "speed_cmd": self.speed_cmd, "health": health, "level": lvl, "prediction": prediction,
               "confidence": confidence, "action": ACTIONS[prediction], "features": f,
               "vib": w["vib"], "cur": w["cur"], "true_rpm": w["rpm"]}
        self.history.append({k: v for k, v in out.items() if k not in ("vib", "cur", "features")}
                            | {"rpm": f["speed_rpm"], "vib_rms": f["vib_rms"]})
        return out

    def history_frame(self, last: int = 120) -> pd.DataFrame:
        return pd.DataFrame(self.history[-last:])


def load_rig_tree(path: str):
    """The tree trained by `python -m pdm.rig_models`; without that file (fresh clone, CI), a quick
    depth-5 tree on a small simulated set, so the dashboard always runs."""
    from pathlib import Path

    if Path(path).exists():
        import joblib

        return joblib.load(path)["model"]
    from sklearn.tree import DecisionTreeClassifier

    from pdm.rig import RIG_LABEL, simulate_dataset

    df = simulate_dataset(80, 0)
    return DecisionTreeClassifier(max_depth=5, random_state=0).fit(df[RIG_FEATURES], df[RIG_LABEL])


def spectrum(x: np.ndarray, fs: int) -> tuple[np.ndarray, np.ndarray]:
    """Single-sided amplitude spectrum with a Hann window (amplitude of a sine = its peak)."""
    w = np.hanning(len(x))
    amp = 2 * np.abs(np.fft.rfft((x - x.mean()) * w)) / w.sum()
    return np.fft.rfftfreq(len(x), 1 / fs), amp
