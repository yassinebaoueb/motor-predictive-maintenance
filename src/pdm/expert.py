"""Expert system with forward chaining (course chapter 2).

Facts are short strings such as "predicted:comp3" or "pressure_high".
A rule fires when all its conditions are known facts and none of its `unless` facts is known
(negation as failure); it adds its conclusion as a new fact. Rules are tried in the order of the
knowledge base, so a stronger conclusion (confirmed) is reached before a weaker one (likely).
Forward chaining repeats this until no rule can add anything new, and keeps the list of
fired rules: that list is the explanation of the diagnosis.

The knowledge base comes from the EDA (notebooks 04 and 05): each component moves one sensor
and has its own error code in the 24 h before it fails.
"""

from dataclasses import dataclass, field

COMPONENT_SIGNATURES = {
    "comp1": {"sensor": "volt_high", "errors": ["error1"], "label": "voltage"},
    "comp2": {"sensor": "rotate_low", "errors": ["error2", "error3"], "label": "rotation"},
    "comp3": {"sensor": "pressure_high", "errors": ["error4"], "label": "pressure"},
    "comp4": {"sensor": "vibration_high", "errors": ["error5"], "label": "vibration"},
}
SENSOR_DIRECTION = {"volt": "high", "rotate": "low", "pressure": "high", "vibration": "high"}


@dataclass(frozen=True)
class Rule:
    name: str
    conditions: frozenset[str]
    conclusion: str
    because: str
    unless: frozenset[str] = frozenset()


@dataclass
class Inference:
    facts: set[str]
    fired: list[Rule] = field(default_factory=list)

    def explanation(self) -> list[str]:
        return [f"{r.name}: {r.because}" for r in self.fired]

    def status(self, component: str) -> str:
        """confirmed (sensor + error), likely (one sign), unconfirmed (model only) or none."""
        for level in ("confirmed", "likely"):
            if f"{level}:{component}" in self.facts:
                return level
        return "unconfirmed" if f"predicted:{component}" in self.facts else "none"

    def actions(self) -> list[str]:
        return sorted(f.split(":", 1)[1] for f in self.facts if f.startswith("action:"))


def forward_chain(facts: set[str], rules: list[Rule]) -> Inference:
    known = set(facts)
    fired: list[Rule] = []
    changed = True
    while changed:
        changed = False
        for rule in rules:
            if (rule not in fired and rule.conditions <= known and not rule.unless & known
                    and rule.conclusion not in known):
                known.add(rule.conclusion)
                fired.append(rule)
                changed = True
    return Inference(known, fired)


def _rule(name: str, conditions: list[str], conclusion: str, because: str, unless: tuple = ()) -> Rule:
    return Rule(name, frozenset(conditions), conclusion, because, frozenset(unless))


def build_knowledge_base() -> list[Rule]:
    rules: list[Rule] = []
    for comp, sig in COMPONENT_SIGNATURES.items():
        pred, label = f"predicted:{comp}", sig["label"]
        rules.append(_rule(f"{comp}-sensor", [pred, sig["sensor"]], f"sensor_evidence:{comp}",
                           f"the model predicts {comp} and the {label} sensor is abnormal"))
        for err in sig["errors"]:
            rules.append(_rule(f"{comp}-{err}", [pred, f"{err}_recent"], f"error_evidence:{comp}",
                               f"the model predicts {comp} and {err} occurred in the last 24 h"))
        rules += [
            _rule(f"{comp}-confirmed", [f"sensor_evidence:{comp}", f"error_evidence:{comp}"],
                  f"confirmed:{comp}", f"sensor and error code both point to {comp}"),
            _rule(f"{comp}-likely-sensor", [f"sensor_evidence:{comp}"], f"likely:{comp}",
                  f"only the {label} sensor supports {comp}", unless=[f"confirmed:{comp}"]),
            _rule(f"{comp}-likely-error", [f"error_evidence:{comp}"], f"likely:{comp}",
                  f"only the error code supports {comp}", unless=[f"confirmed:{comp}"]),
            _rule(f"{comp}-replace", [f"confirmed:{comp}", "health_critical"], f"action:replace_{comp}",
                  f"{comp} is confirmed and health is critical: stop and replace {comp}"),
            _rule(f"{comp}-inspect-confirmed", [f"confirmed:{comp}"], f"action:inspect_{comp}",
                  f"{comp} is confirmed but health is not critical yet: inspect {comp} soon",
                  unless=[f"action:replace_{comp}"]),
            _rule(f"{comp}-inspect", [f"likely:{comp}"], f"action:inspect_{comp}",
                  f"{comp} is likely failing: schedule an inspection of {comp}"),
            _rule(f"{comp}-watch", ["predicted:none", f"{sig['sensor']}_strong"], f"action:watch_{comp}",
                  f"no failure predicted, but the {label} sensor drifts strongly like a {comp} failure"),
        ]
    rules.append(_rule("wear-risk", ["old_machine", "fragile_model"], "risk:high_wear",
                       "old machine of a model that fails about twice as often (EDA level 5)"))
    rules.append(_rule("stop-motor", ["command_stop"], "action:stop_motor",
                       "the fuzzy controller sets the speed near 0 %: stop the motor"))
    rules.append(_rule("slow-motor", ["command_reduce"], "action:reduce_speed",
                       "the fuzzy controller lowers the speed to protect the motor"))
    return rules


KNOWLEDGE_BASE = build_knowledge_base()


def build_facts(row: dict, prediction: str, health_level: str, command: str = "normal",
                z_threshold: float = 1.0, strong_z: float = 2.5) -> set[str]:
    """Turn one hourly reading (features + model output + fuzzy result) into facts.

    `row` must hold the 24 h sensor z-scores as `<sensor>_z`, the 24 h error counts,
    `age`, and the model one-hot columns.
    """
    facts = {f"predicted:{prediction}", f"health_{health_level}", f"command_{command}"}
    for sensor, direction in SENSOR_DIRECTION.items():
        z = row.get(f"{sensor}_z", 0.0)
        signed = z if direction == "high" else -z
        if signed > z_threshold:
            facts.add(f"{sensor}_{direction}")
        if signed > strong_z:
            facts.add(f"{sensor}_{direction}_strong")
    for i in range(1, 6):
        if row.get(f"error{i}_count_24h", 0) > 0:
            facts.add(f"error{i}_recent")
    if row.get("age", 0) >= 15:
        facts.add("old_machine")
    if row.get("model_model1", 0) or row.get("model_model2", 0):
        facts.add("fragile_model")
    return facts


def diagnose(row: dict, prediction: str, health_level: str, command: str = "normal") -> Inference:
    return forward_chain(build_facts(row, prediction, health_level, command), KNOWLEDGE_BASE)
