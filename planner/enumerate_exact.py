"""Brute-force exact inference by enumeration (no pgmpy).

Used as an independent oracle in the tests, and for fast parameter sweeps.
Because every non-mastery node is observed, the posterior factorises:

    P(E, S | e, a) = [sum_m prod_i P(m_i | D_i) L_i(m_i) P(E | m, a, days)] / Z
                     * P(S | CurrentStress, a, days)
"""
from __future__ import annotations

import itertools

import numpy as np

from .cpt_formulas import (
    ACTIONS,
    CONCEPTS,
    MASTERY_STATES,
    Params,
    preparedness,
    quiz_likelihood,
    stress_dist,
    stress_score,
    success_dist,
)


def mastery_posterior(difficulties: dict, quiz_scores: dict, p: Params) -> dict:
    out = {}
    for c in CONCEPTS:
        prior_high = p.p_master[difficulties[c]]
        l_low, l_high = quiz_likelihood(quiz_scores.get(c))
        num = prior_high * l_high
        out[c] = num / (num + (1 - prior_high) * l_low)
    return out


def outcome_distributions(sit, action: str, p: Params):
    post = mastery_posterior(sit.difficulties, sit.quiz_scores, p)
    succ = np.zeros(3)
    for ms in itertools.product(MASTERY_STATES, repeat=len(CONCEPTS)):
        w = np.prod([post[c] if m == "High" else 1 - post[c] for c, m in zip(CONCEPTS, ms)])
        succ += w * success_dist(preparedness(ms, action, sit.days_left, p), p)
    stress = stress_dist(stress_score(sit.current_stress, action, sit.days_left, p), p)
    return np.outer(succ, stress)


def expected_utilities(sit, p: Params, u_success, c_stress) -> dict:
    from .cpt_formulas import STRESS_STATES, SUCCESS_STATES

    util = np.array(
        [[u_success[e] - sit.stress_aversion * c_stress[s] for s in STRESS_STATES] for e in SUCCESS_STATES]
    )
    return {a: float((outcome_distributions(sit, a, p) * util).sum()) for a in ACTIONS}


def best_action(sit, p: Params, u_success, c_stress) -> str:
    eu = expected_utilities(sit, p, u_success, c_stress)
    return max(sit.feasible_actions(), key=lambda a: eu[a])
