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

The board slows the motor down by itself (35-100 % of full speed), so the frequency bands follow the
speed (order tracking): 1x is "once per revolution" whatever the rpm. The speed comes from the
current, with no speed sensor: a DC motor's current ripples once per commutator segment (7 per
turn), so ripple frequency / 7 = revolutions per second. With fixed bands in Hz, a misalignment
(2x) at half speed would land where an imbalance (1x) sits at full speed, and be misread.
"""

import numpy as np
import pandas as pd

FS = 1024          # sampling rate (Hz)
N = 1024           # samples per window (1 s)
STATES = ["normal", "imbalance", "misalignment", "looseness", "friction", "overload"]

COMMUTATOR_SEGMENTS = 7     # current ripples 7 times per revolution
RIPPLE_SEARCH_HZ = (40, 260)  # where to look for the ripple: 7 x (6-37 Hz) covers 360-2,200 rpm
SPEED_RANGE = (0.35, 1.0)     # simulated speed command, share of full speed

# (unit, low, high): "order" = multiple of the running speed, "hz" = fixed frequency
BANDS = {"sub": ("order", 0.3, 0.7), "1x": ("order", 0.8, 1.2), "2x": ("order", 1.8, 2.2),
         "3x": ("order", 2.8, 3.2), "mid": ("order", 3.5, 6.5), "high": ("hz", 200, 500)}
VIB_FEATURES = ["vib_rms", "vib_peak", "vib_crest", "vib_kurtosis"] + [f"band_{b}" for b in BANDS]
CUR_FEATURES = ["cur_mean", "cur_ripple"]
RIG_FEATURES = VIB_FEATURES + CUR_FEATURES + ["speed_rpm"]
RIG_LABEL = "state"


def simulate_window(state: str, rng: np.random.Generator, severity: float | None = None,
                    speed_factor: float | None = None, rpm: float | None = None,
                    current: float | None = None) -> dict:
    """One second of vibration (g, AC-coupled) and current (A) for a motor in `state`, running at
    `speed_factor` x full speed (random in SPEED_RANGE if None). Same model as pdm_simulate in C.
    `rpm` and `current` fix the healthy full-speed values of one given motor (random if None)."""
    if state not in STATES:
        raise ValueError(f"unknown state {state!r}, expected one of {STATES}")
    sev = rng.uniform(0.3, 1.0) if severity is None else severity
    sf = rng.uniform(*SPEED_RANGE) if speed_factor is None else speed_factor
    rpm = (rng.uniform(1200, 1800) if rpm is None else rpm) * sf
    current = rng.uniform(1.0, 1.4) if current is None else current  # healthy load current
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
        vib += tone(1, 0.4 * sev * sf ** 2)  # centrifugal force grows with speed squared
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
    return {"state": state, "severity": sev, "speed_factor": sf, "rpm": rpm, "vib": vib, "cur": cur}


def simulate_stopped(rng: np.random.Generator) -> dict:
    """A stopped motor: sensor noise only, no current (same as pdm_simulate_stopped in C)."""
    return {"state": "stopped", "severity": 0.0, "speed_factor": 0.0, "rpm": 0.0,
            "vib": rng.normal(0, 0.01, N), "cur": rng.normal(0, 0.03, N)}


def running_speed_hz(cur: np.ndarray, fs: int = FS) -> float:
    """Revolutions per second from the commutator ripple of the current (biggest peak / 7)."""
    spec = np.abs(np.fft.rfft((cur - cur.mean()) * np.hanning(len(cur))))
    freqs = np.arange(len(spec)) * fs / len(cur)
    lo, hi = RIPPLE_SEARCH_HZ
    search = (freqs >= lo) & (freqs < hi)
    return float(freqs[search][np.argmax(spec[search])] / COMMUTATOR_SEGMENTS)


def band_rms(x: np.ndarray, speed_hz: float, fs: int = FS) -> dict[str, float]:
    """RMS of the signal inside each band (Hann window, Parseval). Order bands follow speed_hz."""
    w = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x * w)) ** 2
    freqs = np.arange(len(spec)) * fs / len(x)
    scale = 2 / (np.sum(w ** 2) * len(x))
    out = {}
    for name, (unit, lo, hi) in BANDS.items():
        if unit == "order":
            lo, hi = lo * speed_hz, hi * speed_hz
        out[f"band_{name}"] = float(np.sqrt(spec[(freqs >= lo) & (freqs < hi)].sum() * scale))
    return out


def window_features(vib: np.ndarray, cur: np.ndarray, fs: int = FS) -> dict[str, float]:
    """The features the ESP32 computes on every 1 s window."""
    rms = float(np.sqrt(np.mean(vib ** 2)))
    peak = float(np.max(np.abs(vib)))
    centred = vib - vib.mean()
    kurt = float(np.mean(centred ** 4) / max(np.mean(centred ** 2) ** 2, 1e-12))
    speed_hz = running_speed_hz(cur, fs)
    return {"vib_rms": rms, "vib_peak": peak, "vib_crest": peak / max(rms, 1e-12), "vib_kurtosis": kurt,
            **band_rms(vib, speed_hz, fs), "cur_mean": float(cur.mean()), "cur_ripple": float(cur.std()),
            "speed_rpm": speed_hz * 60}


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
