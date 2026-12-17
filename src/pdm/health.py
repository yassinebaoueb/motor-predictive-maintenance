"""Fuzzy health score (Mamdani inference, course chapter 3).

Inputs
- failure_prob: probability that a component fails in the next 24 h (1 - P(none) from the classifier)
- deviation:    how far the sensors are from normal, as the largest |z-score| of the 24 h means
                (below 1.5 is ordinary noise: 4 sensors often have one value near |z| = 2 in normal hours)
- errors_24h:   number of error events in the last 24 h

Outputs
- health: 0-100 %, 100 = perfectly healthy
- speed:  0-100 % of nominal motor speed, used as the PWM command
"""

from dataclasses import dataclass

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

HEALTHY_MIN = 70.0
WARNING_MIN = 40.0
STOP_BELOW = 20.0


@dataclass(frozen=True)
class HealthResult:
    health: float
    speed: float
    level: str
    command: str


def health_level(health: float) -> str:
    if health >= HEALTHY_MIN:
        return "healthy"
    if health >= WARNING_MIN:
        return "warning"
    return "critical"


def speed_command(speed: float) -> str:
    if speed < STOP_BELOW:
        return "stop"
    if speed < 85:
        return "reduce"
    return "normal"


def _build_system() -> ctrl.ControlSystem:
    prob = ctrl.Antecedent(np.linspace(0, 1, 101), "failure_prob")
    dev = ctrl.Antecedent(np.linspace(0, 6, 121), "deviation")
    err = ctrl.Antecedent(np.linspace(0, 6, 61), "errors_24h")
    health = ctrl.Consequent(np.linspace(0, 100, 101), "health")
    speed = ctrl.Consequent(np.linspace(0, 100, 101), "speed")

    prob["low"] = fuzz.trapmf(prob.universe, [0, 0, 0.2, 0.4])
    prob["medium"] = fuzz.trimf(prob.universe, [0.2, 0.5, 0.8])
    prob["high"] = fuzz.trapmf(prob.universe, [0.6, 0.8, 1, 1])

    dev["normal"] = fuzz.trapmf(dev.universe, [0, 0, 1.5, 2.5])
    dev["elevated"] = fuzz.trimf(dev.universe, [1.5, 2.5, 3.5])
    dev["severe"] = fuzz.trapmf(dev.universe, [3, 4, 6, 6])

    err["none"] = fuzz.trimf(err.universe, [0, 0, 1])
    err["some"] = fuzz.trimf(err.universe, [0, 1.5, 3])
    err["many"] = fuzz.trapmf(err.universe, [2, 3, 6, 6])

    health["critical"] = fuzz.trapmf(health.universe, [0, 0, 15, 30])
    health["poor"] = fuzz.trimf(health.universe, [25, 45, 65])
    health["fair"] = fuzz.trimf(health.universe, [45, 62, 80])
    health["good"] = fuzz.trapmf(health.universe, [70, 85, 100, 100])

    speed["stop"] = fuzz.trapmf(speed.universe, [0, 0, 5, 15])
    speed["slow"] = fuzz.trimf(speed.universe, [10, 30, 50])
    speed["reduced"] = fuzz.trimf(speed.universe, [40, 60, 80])
    speed["full"] = fuzz.trapmf(speed.universe, [70, 90, 100, 100])

    # "critical" is reserved for a high failure probability from the classifier: sensor drift
    # and error codes alone can lower health to "poor" (warning) but never to critical.
    rules = [
        ctrl.Rule(prob["high"], (health["critical"], speed["stop"])),
        ctrl.Rule(prob["medium"], (health["poor"], speed["slow"])),
        ctrl.Rule(prob["low"] & dev["normal"] & err["none"], (health["good"], speed["full"])),
        ctrl.Rule(prob["low"] & err["some"], (health["fair"], speed["full"])),
        ctrl.Rule(prob["low"] & dev["elevated"], (health["fair"], speed["reduced"])),
        ctrl.Rule(prob["low"] & dev["severe"], (health["poor"], speed["slow"])),
        ctrl.Rule(prob["low"] & err["many"], (health["poor"], speed["reduced"])),
    ]
    return ctrl.ControlSystem(rules)


class FuzzyHealth:
    """Build the fuzzy system once, then score as many readings as needed."""

    def __init__(self) -> None:
        self.system = _build_system()
        self._sim = ctrl.ControlSystemSimulation(self.system, cache=False)

    def score(self, failure_prob: float, deviation: float, errors_24h: float) -> HealthResult:
        self._sim.input["failure_prob"] = float(np.clip(failure_prob, 0, 1))
        self._sim.input["deviation"] = float(np.clip(deviation, 0, 6))
        self._sim.input["errors_24h"] = float(np.clip(errors_24h, 0, 6))
        self._sim.compute()
        health = round(float(self._sim.output["health"]), 1)
        speed = round(float(self._sim.output["speed"]), 1)
        return HealthResult(health, speed, health_level(health), speed_command(speed))
