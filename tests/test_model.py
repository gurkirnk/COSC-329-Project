import itertools

import numpy as np
import pytest

from planner import cpt_formulas as f
from planner.cpt_formulas import Params
from planner.model import CHANCE_NODES, DECISION_NODE, build_model, default_model


def test_structure_has_10_chance_nodes_and_1_decision():
    m = default_model()
    assert len(CHANCE_NODES) == 10
    assert set(m.nodes()) == set(CHANCE_NODES) | {DECISION_NODE}
    assert m.get_parents(DECISION_NODE) == []  # conditioning == intervening
    assert set(m.get_parents("ExamSuccess")) == {"M_A", "M_B", "M_C", "Action", "DaysLeft"}
    assert set(m.get_parents("EndStress")) == {"CurrentStress", "Action", "DaysLeft"}


def test_check_model_passes():
    assert default_model().check_model()


@pytest.mark.parametrize("params", [Params(), Params.plan_defaults()])
def test_every_cpt_column_sums_to_one(params):
    m = build_model(params)
    for cpd in m.get_cpds():
        vals = cpd.get_values()
        np.testing.assert_allclose(vals.sum(axis=0), 1.0, atol=1e-9, err_msg=cpd.variable)
        assert (vals >= 0).all(), cpd.variable


def test_table_sizes():
    p = Params()
    assert f.exam_success_table(p).shape == (3, 96)
    assert f.end_stress_table(p).shape == (3, 36)


def test_exam_success_column_matches_formula():
    """Spot-check that pgmpy's column ordering matches our generator."""
    m = default_model()
    cpd = m.get_cpds("ExamSuccess")
    p = Params()
    ev = {"M_A": "High", "M_B": "Low", "M_C": "High", "Action": "Targeted2h", "DaysLeft": "3-7"}
    reduced = cpd.copy()
    reduced.reduce(list(ev.items()))
    prep = f.preparedness(("High", "Low", "High"), "Targeted2h", "3-7", p)
    np.testing.assert_allclose(reduced.get_values().ravel(), f.success_dist(prep, p))


def test_weights_must_sum_to_one():
    with pytest.raises(ValueError):
        Params(weights=(0.5, 0.5, 0.5))


def test_more_mastery_never_hurts():
    p = Params()
    for action, days in itertools.product(f.ACTIONS, f.DAYS_STATES):
        prev = -1
        for n_high in range(4):
            ms = tuple("High" if i < n_high else "Low" for i in range(3))
            excel = f.success_dist(f.preparedness(ms, action, days, p), p)[2]
            assert excel >= prev
            prev = excel


def test_quiz_likelihoods():
    assert f.quiz_likelihood(90) == (0.2, 0.9)
    assert f.quiz_likelihood(80) == (0.2, 0.9)
    assert f.quiz_likelihood(65) == (0.5, 0.5)
    assert f.quiz_likelihood(49) == (0.8, 0.2)
    assert f.quiz_likelihood(None) == (1.0, 1.0)


def test_rest_right_before_exam_calms_less():
    p = Params()
    crunch = f.stress_score("Med", "Rest", "1-2", p) - p.pressure["1-2"]
    normal = f.stress_score("Med", "Rest", "3-7", p) - p.pressure["3-7"]
    assert crunch > normal  # same day pressure removed: Rest relieves less
