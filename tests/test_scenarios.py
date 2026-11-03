"""Step 6 targets and Step 7 dynamic behaviour.

The plan treats the scenario actions as targets to verify, not guarantees.
These tests pin the behaviour of the tuned default parameters so that any
later parameter change that breaks a target is noticed.
"""
from datetime import date, timedelta

import pytest

from planner.calendar_api import MockCalendar
from planner.decide import Planner
from planner.main import main
from planner.simulate import DIFFICULTY_CONTRAST, PROFILES, SCENARIOS, run_scenarios, simulate_student


@pytest.fixture(scope="module")
def planner():
    return Planner()


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_scenario_targets(planner, name):
    sit, expected = SCENARIOS[name]
    assert planner.decide(sit).action == expected


def test_only_difficulty_changed_gives_different_actions(planner):
    easy, hard = (planner.decide(s).action for s in DIFFICULTY_CONTRAST.values())
    assert easy != hard


def test_scenario_table(planner):
    df = run_scenarios(planner)
    assert df["match"].dropna().all()


def test_simulation_writes_one_tagged_event_per_day(planner):
    start = date(2026, 11, 2)
    cal = MockCalendar()
    df = simulate_student(PROFILES["Struggling"], start + timedelta(days=10), start, planner, cal)
    assert len(df) == 10
    assert list(df["days_left"]) == list(range(10, 0, -1))
    assert len(cal.planner_events()) == 10


def test_struggling_ramps_up_and_advanced_stays_light(planner):
    start = date(2026, 11, 2)
    exam = start + timedelta(days=14)
    weight = {"Rest": 0, "Light1h": 1, "Targeted2h": 2, "Intense5h": 3}
    s = simulate_student(PROFILES["Struggling"], exam, start, planner).action.map(weight)
    a = simulate_student(PROFILES["Advanced"], exam, start, planner).action
    assert s.iloc[-3:].mean() > s.iloc[:3].mean()
    assert a.isin(["Rest", "Light1h"]).mean() >= 0.8


def test_cli_runs(capsys):
    assert main(["--scenario", "Struggling, crunch", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "Intense5h" in out and "events.insert" in out
    assert main(["--list-scenarios"]) == 0

