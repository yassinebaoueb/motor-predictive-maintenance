"""Simulated motor test rig: vibration and current signals, and the features computed on them.

There is no physical rig (parts are optional, see the plan), so this module generates the signals
that the ESP32 would read from an MPU6050 accelerometer and an ACS712 current sensor on a small DC
motor. Every fault is built from its textbook vibration signature:

    normal        small 1x (running speed) component + sensor noise
    imbalance     strong 1x component (a heavy spot turns once per revolution)
    misalignment  strong 2x component, plus some 1x and 3x
    looseness     many harmonics (1x..8x), a 0.5x sub-harmonic and a clipped waveform
    friction      rubbing: broadband high-frequency noise, current up, speed slightly down
    overload      current well up, speed down, vibration almost unchanged

Speed, severity, noise and phase are drawn at random for every window, and mild faults overlap
the normal state, so the classes are not trivially separable. The signals are SIMULATED:
everything learned here must be checked again on real recordings before any real use.

A window is 1,024 samples at 1,024 Hz (1 s, 1 Hz FFT resolution), small enough for the ESP32.
The features use fixed frequency bands, so the board needs no speed sensor: at 1,200-1,800 rpm the
running speed (20-30 Hz) always falls in the "1x" band.
"""

import numpy as np
import pandas as pd

FS = 1024          # sampling rate (Hz)
N = 1024           # samples per window (1 s)
STATES = ["normal", "imbalance", "misalignment", "looseness", "friction", "overload"]

# (low, high) in Hz. 1x = 20-30 Hz, 2x = 40-60 Hz, 3x = 60-90 Hz at 1,200-1,800 rpm.
BANDS = {"sub": (5, 15), "1x": (15, 35), "2x": (35, 65), "3x": (65, 100), "mid": (100, 200),
         "high": (200, 500)}
VIB_FEATURES = ["vib_rms", "vib_peak", "vib_crest", "vib_kurtosis"] + [f"band_{b}" for b in BANDS]
CUR_FEATURES = ["cur_mean", "cur_ripple"]
RIG_FEATURES = VIB_FEATURES + CUR_FEATURES + ["speed_rpm"]
RIG_LABEL = "state"


def simulate_window(state: str, rng: np.random.Generator, severity: float | None = None) -> dict:
    """One second of vibration (g, AC-coupled) and current (A) for a motor in `state`."""
    if state not in STATES:
        raise ValueError(f"unknown state {state!r}, expected one of {STATES}")
    sev = rng.uniform(0.3, 1.0) if severity is None else severity
    rpm = rng.uniform(1200, 1800)
    current = rng.uniform(1.0, 1.4)  # healthy load current
    if state == "friction":
        rpm *= 1 - 0.04 * sev
        current *= 1 + 0.25 * sev
    if state == "overload":
        rpm *= 1 - 0.10 * sev
        current *= 1 + 0.70 * sev
    f = rpm / 60
    t = np.arange(N) / FS

    def tone(order: float, amp: float) -> np.ndarray:
        return amp * np.sin(2 * np.pi * order * f * t + rng.uniform(0, 2 * np.pi))

    vib = tone(1, rng.uniform(0.02, 0.08)) + rng.normal(0, rng.uniform(0.015, 0.03), N)
    if state == "imbalance":
        vib += tone(1, 0.4 * sev)
    elif state == "misalignment":
        vib += tone(2, 0.35 * sev) + tone(1, 0.1 * sev) + tone(3, 0.08 * sev)
    elif state == "looseness":
        for k in range(1, 9):
            vib += tone(k, 0.12 * sev / k ** 0.5)
        vib += tone(0.5, 0.06 * sev)
        vib = np.clip(vib, -np.inf, 0.6 * vib.max())  # the loose part hits its stop: clipped peaks
    elif state == "friction":
        high = np.convolve(rng.normal(0, 1, N), np.array([1, -1]), mode="same")  # high-pass noise
        vib += 0.12 * sev * high * (1 + 0.5 * np.sin(2 * np.pi * f * t))
    elif state == "overload":
        vib += tone(1, 0.05 * sev)
    vib -= vib.mean()

    ripple = 0.05 * current * np.sin(2 * np.pi * 7 * f * t)  # 7 commutator segments
    cur = current + ripple + rng.normal(0, 0.03, N)
    if state in ("imbalance", "misalignment"):
        cur += 0.03 * sev * np.sin(2 * np.pi * f * t)  # load torque varies once per turn
    return {"state": state, "severity": sev, "rpm": rpm, "vib": vib, "cur": cur}


def band_rms(x: np.ndarray, fs: int = FS) -> dict[str, float]:
    """RMS of the signal inside each frequency band (Hann window, Parseval)."""
    w = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x * w)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / fs)
    scale = 2 / (np.sum(w ** 2) * len(x))
    return {f"band_{name}": float(np.sqrt(spec[(freqs >= lo) & (freqs < hi)].sum() * scale))
            for name, (lo, hi) in BANDS.items()}


def window_features(vib: np.ndarray, cur: np.ndarray, fs: int = FS) -> dict[str, float]:
    """The features the ESP32 computes on every 1 s window."""
    rms = float(np.sqrt(np.mean(vib ** 2)))
    peak = float(np.max(np.abs(vib)))
    centred = vib - vib.mean()
    kurt = float(np.mean(centred ** 4) / max(np.mean(centred ** 2) ** 2, 1e-12))
    spec = np.abs(np.fft.rfft(vib * np.hanning(len(vib))))
    freqs = np.fft.rfftfreq(len(vib), 1 / fs)
    in_1x = (freqs >= BANDS["1x"][0]) & (freqs < BANDS["1x"][1])
    speed = float(freqs[in_1x][np.argmax(spec[in_1x])] * 60)  # running speed from the 1x peak
    return {"vib_rms": rms, "vib_peak": peak, "vib_crest": peak / max(rms, 1e-12), "vib_kurtosis": kurt,
            **band_rms(vib, fs), "cur_mean": float(cur.mean()), "cur_ripple": float(cur.std()),
            "speed_rpm": speed}


def simulate_dataset(n_per_state: int = 300, seed: int = 0) -> pd.DataFrame:
    """Feature table: one row per simulated 1 s window, with its true state and severity."""
    rng = np.random.default_rng(seed)
    rows = []
    for state in STATES:
        for _ in range(n_per_state):
            w = simulate_window(state, rng)
            rows.append({**window_features(w["vib"], w["cur"]), "true_rpm": w["rpm"],
                         "severity": w["severity"], RIG_LABEL: state})
    return pd.DataFrame(rows)
