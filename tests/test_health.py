import pytest

from pdm.health import FuzzyHealth, health_level, speed_command


@pytest.fixture(scope="module")
def fuzzy():
    return FuzzyHealth()


def test_healthy_motor_runs_at_full_speed(fuzzy):
    r = fuzzy.score(0.0, 0.0, 0)
    assert r.level == "healthy"
    assert r.command == "normal"


def test_high_failure_probability_stops_the_motor(fuzzy):
    r = fuzzy.score(0.95, 1.0, 0)
    assert r.level == "critical"
    assert r.command == "stop"


def test_health_never_increases_when_risk_increases(fuzzy):
    scores = [fuzzy.score(p, 1.0, 0).health for p in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]]
    assert scores == sorted(scores, reverse=True)


def test_sensor_drift_alone_reduces_speed(fuzzy):
    assert fuzzy.score(0.05, 3.0, 0).command == "reduce"
    assert fuzzy.score(0.05, 1.2, 0).command == "normal"


def test_out_of_range_inputs_are_clipped(fuzzy):
    r = fuzzy.score(1.7, 40, 100)
    assert 0 <= r.health <= 100 and 0 <= r.speed <= 100


def test_thresholds():
    assert health_level(85) == "healthy"
    assert health_level(50) == "warning"
    assert health_level(10) == "critical"
    assert speed_command(5) == "stop"


def test_borderline_risk_is_a_warning_even_with_strong_drift(fuzzy):
    assert fuzzy.score(0.5, 4.5, 2).level == "warning"
