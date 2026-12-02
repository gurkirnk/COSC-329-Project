import itertools

import numpy as np
import pytest

from planner.cpt_formulas import ACTIONS, CONCEPTS, DAYS_STATES, DIFFICULTY_STATES, STRESS_STATES, Params
from planner.decide import COST_STRESS, UTILITY_SUCCESS, Planner, Situation, days_bin, stress_bin
from planner.enumerate_exact import expected_utilities, mastery_posterior, outcome_distributions


@pytest.fixture(scope="module")
def planner():
    return Planner()


def sit(diff, quiz, days="3-7", stress="Med", **kw):
    return Situation({c: diff for c in CONCEPTS}, {c: quiz for c in CONCEPTS}, days, stress, **kw)


def test_bins():
    assert [days_bin(d) for d in (0, 1, 2, 3, 7, 8, 30)] == ["1-2"] * 3 + ["3-7"] * 2 + ["8+"] * 2
    assert [stress_bin(s) for s in (1, 3, 4, 7, 8, 10)] == ["Low", "Low", "Med", "Med", "High", "High"]
    with pytest.raises(ValueError):
        stress_bin(11)


def test_pgmpy_matches_brute_force_enumeration(planner):
    p = Params()
    cases = [
        Situation(dict(A="Easy", B="Medium", C="Hard"), dict(A=90, B=60, C=30), "3-7", "Low"),
        Situation(dict(A="Hard", B="Hard", C="Easy"), dict(A=None, B=85, C=45), "1-2", "High"),
        sit("Medium", 70, "8+", "Med"),
    ]
    for s in cases:
        for a in ACTIONS:
            np.testing.assert_allclose(
                planner.outcome_distributions(s, a), outcome_distributions(s, a, p), atol=1e-9
            )
        post = mastery_posterior(s.difficulties, s.quiz_scores, p)
        np.testing.assert_allclose(planner.mastery_posterior(s).to_numpy(), [post[c] for c in CONCEPTS])
        eu = expected_utilities(s, p, UTILITY_SUCCESS, COST_STRESS)
        np.testing.assert_allclose(planner.decide(s).eu.to_numpy(), [eu[a] for a in ACTIONS])


def test_actions_change_outcomes(planner):
    """Gap 1: if Action were not a parent, every EU would be identical."""
    d = planner.decide(sit("Medium", 65))
    assert d.eu.nunique() == len(ACTIONS)
    assert d.success["Excel"].nunique() == len(ACTIONS)


def test_difficulty_still_matters_with_quiz_evidence(planner):
    """Gap 3: soft quiz evidence must not d-separate difficulty."""
    easy = planner.mastery_posterior(sit("Easy", 90))
    hard = planner.mastery_posterior(sit("Hard", 90))
    assert (easy > hard).all()


def test_harder_difficulty_never_increases_p_excel(planner):
    order = list(DIFFICULTY_STATES)
    p = Params()
    for quiz, days, stress, action in itertools.product([None, 30, 65, 90], DAYS_STATES, STRESS_STATES, ACTIONS):
        for i, c in enumerate(CONCEPTS):
            prev = 2.0
            for d in order:
                diffs = {k: "Medium" for k in CONCEPTS}
                diffs[c] = d
                s = Situation(diffs, {k: quiz for k in CONCEPTS}, days, stress)
                excel = outcome_distributions(s, action, p).sum(axis=1)[2]
                assert excel <= prev + 1e-12
                prev = excel


def test_days_left_scales_action_effect(planner):
    """Gap 5: today's session matters more near the exam."""
    gains = {}
    for days in DAYS_STATES:
        d = planner.decide(sit("Medium", 65, days))
        gains[days] = d.success.loc["Intense5h", "Excel"] - d.success.loc["Rest", "Excel"]
    assert gains["1-2"] > gains["3-7"] > gains["8+"]


def test_infeasible_actions_are_dropped(planner):
    s = sit("Hard", 40, "1-2", "Med", free_hours=3, max_block_hours=3)
    d = planner.decide(s)
    assert "Intense5h" not in d.feasible
    assert d.action != "Intense5h"
    assert d.eu["Intense5h"] == d.eu.max()  # still logged, just not allowed


def test_split_allows_intense_in_two_blocks():
    s = sit("Hard", 40, free_hours=6, max_block_hours=3, allow_split=True)
    assert "Intense5h" in s.feasible_actions()
    s.allow_split = False
    assert "Intense5h" not in s.feasible_actions()


def test_lambda_zero_never_prefers_rest_over_study(planner):
    d = planner.decide(sit("Medium", 65, stress_aversion=0.0))
    assert d.action == "Intense5h"


def test_weakest_concept_named(planner):
    s = Situation(dict(A="Easy", B="Hard", C="Easy"), dict(A=90, B=40, C=90), "3-7", "Low")
    assert planner.decide(s).weakest == "B"
