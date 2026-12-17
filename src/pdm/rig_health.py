"""Fuzzy health score for the rig, small enough for the ESP32 (course chapter 3, Mamdani).

The Azure health score (health.py) uses skfuzzy, which cannot run on a microcontroller. This one is
written with plain numpy in exactly the steps the C version follows (firmware/esp32_pdm/pdm_core.c),
so the tests can check that the board and Python give the same numbers.

Inputs (crisp):
    vib_rms  vibration RMS in g                         good / rough / bad
    load     mean current / nominal current             normal / high / very_high
    fault    Decision Tree confidence of a fault state  no / yes  (0 when the tree says normal)
Outputs: health % (critical / warning / healthy) and speed % (stop / reduce / normal).
Steps: fuzzify, AND = min, implication = clip, aggregation = max, centroid on 0..100 (101 points).
"""

import numpy as np

from pdm.health import HEALTHY_MIN, WARNING_MIN

UNIVERSE = np.arange(101, dtype=float)
ACTIONS = {"normal": "none", "imbalance": "balance the rotor", "misalignment": "realign the coupling",
           "looseness": "tighten the mounting", "friction": "lubricate / inspect the bearings",
           "overload": "reduce the load"}


def trap(x, a, b, c, d):
    """Trapezoid: 0 below a, rises to 1 at b, 1 until c, falls to 0 at d. a == b or c == d = shoulder."""
    x = np.asarray(x, dtype=float)
    up = np.ones_like(x) if b == a else np.clip((x - a) / (b - a), 0, 1)
    down = np.ones_like(x) if d == c else np.clip((d - x) / (d - c), 0, 1)
    return np.minimum(up, down)


def tri(x, a, b, c):
    return trap(x, a, b, b, c)


VIB = {"good": (0.0, 0.0, 0.06, 0.10), "rough": (0.06, 0.12, 0.12, 0.20), "bad": (0.15, 0.25, 99, 99)}
LOAD = {"normal": (0.0, 0.0, 1.2, 1.3), "high": (1.2, 1.4, 1.4, 1.6), "very_high": (1.5, 1.7, 99, 99)}
FAULT = {"no": (0.0, 0.0, 0.2, 0.5), "yes": (0.5, 0.8, 99, 99)}
HEALTH = {"critical": (0, 0, 20, 40), "warning": (25, 50, 50, 75), "healthy": (60, 80, 100, 100)}
SPEED = {"stop": (0, 0, 5, 15), "reduce": (20, 50, 50, 80), "normal": (70, 90, 100, 100)}

# (condition terms, health term, speed term); all terms of a rule are ANDed
RULES = [
    ({"vib": "good", "load": "normal", "fault": "no"}, "healthy", "normal"),
    ({"vib": "good", "load": "normal", "fault": "yes"}, "warning", "reduce"),
    ({"vib": "rough"}, "warning", "reduce"),
    ({"vib": "bad"}, "critical", "stop"),
    ({"load": "high"}, "warning", "reduce"),
    ({"load": "very_high"}, "critical", "reduce"),
]


def _centroid(sets: dict, strengths: dict) -> float:
    agg = np.zeros_like(UNIVERSE)
    for term, w in strengths.items():
        agg = np.maximum(agg, np.minimum(w, trap(UNIVERSE, *sets[term])))
    return float((agg * UNIVERSE).sum() / agg.sum()) if agg.sum() > 0 else 50.0


def rig_health(vib_rms: float, load: float, fault: float) -> tuple[float, float]:
    mu = {"vib": {t: float(trap(vib_rms, *p)) for t, p in VIB.items()},
          "load": {t: float(trap(load, *p)) for t, p in LOAD.items()},
          "fault": {t: float(trap(fault, *p)) for t, p in FAULT.items()}}
    health_w = dict.fromkeys(HEALTH, 0.0)
    speed_w = dict.fromkeys(SPEED, 0.0)
    for cond, h, s in RULES:
        w = min(mu[var][term] for var, term in cond.items())
        health_w[h] = max(health_w[h], w)
        speed_w[s] = max(speed_w[s], w)
    return _centroid(HEALTH, health_w), _centroid(SPEED, speed_w)


def level(health: float) -> str:
    return "healthy" if health >= HEALTHY_MIN else "warning" if health >= WARNING_MIN else "critical"
