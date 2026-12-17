from pdm.expert import Rule, build_facts, diagnose, forward_chain


def test_forward_chaining_follows_a_chain_of_rules():
    rules = [
        Rule("r2", frozenset({"b"}), "c", "b gives c"),
        Rule("r1", frozenset({"a"}), "b", "a gives b"),
    ]
    result = forward_chain({"a"}, rules)
    assert {"a", "b", "c"} <= result.facts
    assert [r.name for r in result.fired] == ["r1", "r2"]


def test_forward_chaining_stops_when_nothing_new():
    rules = [Rule("loop", frozenset({"a"}), "a", "a gives a")]
    assert forward_chain({"a"}, rules).fired == []


def test_sensor_and_error_confirm_the_prediction():
    row = {"pressure_z": 2.0, "error4_count_24h": 1}
    result = diagnose(row, "comp3", "critical", "stop")
    assert result.status("comp3") == "confirmed"
    assert result.actions() == ["replace_comp3", "stop_motor"]
    assert not any("likely" in r.name for r in result.fired)
    assert any("pressure" in line for line in result.explanation())


def test_one_sign_gives_likely():
    result = diagnose({"rotate_z": -1.5}, "comp2", "warning")
    assert result.status("comp2") == "likely"
    assert result.actions() == ["inspect_comp2"]


def test_prediction_without_evidence_stays_unconfirmed():
    result = diagnose({}, "comp1", "warning")
    assert result.status("comp1") == "unconfirmed"
    assert result.actions() == []


def test_drift_without_prediction_asks_to_watch():
    assert "watch_comp4" in diagnose({"vibration_z": 3.0}, "none", "healthy").actions()
    assert diagnose({"vibration_z": 1.8}, "none", "healthy").actions() == []


def test_speed_action_follows_the_fuzzy_command():
    assert diagnose({}, "none", "warning", "reduce").actions() == ["reduce_speed"]
    assert diagnose({}, "none", "healthy", "normal").actions() == []


def test_facts_from_a_reading():
    row = {"volt_z": 1.2, "rotate_z": -0.2, "error1_count_24h": 2, "age": 18, "model_model2": 1}
    facts = build_facts(row, "comp1", "warning")
    assert {"predicted:comp1", "health_warning", "volt_high", "error1_recent",
            "old_machine", "fragile_model"} <= facts
    assert "rotate_low" not in facts


def test_confirmed_but_not_critical_asks_for_inspection():
    row = {"volt_z": 1.5, "error1_count_24h": 1}
    assert diagnose(row, "comp1", "warning").actions() == ["inspect_comp1"]


def test_unless_blocks_a_rule():
    rules = [Rule("r", frozenset({"a"}), "b", "a gives b", unless=frozenset({"c"}))]
    assert forward_chain({"a", "c"}, rules).fired == []
    assert forward_chain({"a"}, rules).facts == {"a", "b"}
