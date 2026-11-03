"""Network structure and CPTs for the Bayesian study planner.

Structure (10 chance variables + 1 decision node)::

    D_A -> M_A --\\
    D_B -> M_B ---+--> ExamSuccess <--+
    D_C -> M_C --/          ^         |
                            |         |
                Action -----+----> EndStress <-- CurrentStress
                            |         ^
                DaysLeft ---+---------+

``Action`` is a root node with a uniform prior. Because it has no parents,
conditioning on ``Action = a`` is the same as intervening on it, so the
expected utility of each action is well defined. It is always set as evidence
and never inferred.
"""
from __future__ import annotations

from functools import lru_cache

from pgmpy.factors.discrete import TabularCPD

try:  # pgmpy >= 0.1.26
    from pgmpy.models import DiscreteBayesianNetwork as _BN
except ImportError:  # older pgmpy
    from pgmpy.models import BayesianNetwork as _BN

from . import cpt_formulas as f
from .cpt_formulas import (
    ACTIONS,
    CONCEPTS,
    DAYS_STATES,
    DIFFICULTY_STATES,
    MASTERY_STATES,
    STRESS_STATES,
    SUCCESS_STATES,
    Params,
)

DIFFICULTY_NODES = [f"D_{c}" for c in CONCEPTS]
MASTERY_NODES = [f"M_{c}" for c in CONCEPTS]
CHANCE_NODES = DIFFICULTY_NODES + MASTERY_NODES + [
    "DaysLeft",
    "CurrentStress",
    "ExamSuccess",
    "EndStress",
]
DECISION_NODE = "Action"

EDGES = (
    [(f"D_{c}", f"M_{c}") for c in CONCEPTS]
    + [(f"M_{c}", "ExamSuccess") for c in CONCEPTS]
    + [
        ("Action", "ExamSuccess"),
        ("DaysLeft", "ExamSuccess"),
        ("Action", "EndStress"),
        ("DaysLeft", "EndStress"),
        ("CurrentStress", "EndStress"),
    ]
)


def build_cpds(params: Params) -> list:
    cpds = []
    for c in CONCEPTS:
        d, m = f"D_{c}", f"M_{c}"
        cpds.append(
            TabularCPD(
                d,
                len(DIFFICULTY_STATES),
                f.uniform(len(DIFFICULTY_STATES)),
                state_names={d: list(DIFFICULTY_STATES)},
            )
        )
        cpds.append(
            TabularCPD(
                m,
                len(MASTERY_STATES),
                f.mastery_table(params),
                evidence=[d],
                evidence_card=[len(DIFFICULTY_STATES)],
                state_names={m: list(MASTERY_STATES), d: list(DIFFICULTY_STATES)},
            )
        )

    cpds.append(
        TabularCPD(
            "DaysLeft",
            len(DAYS_STATES),
            f.uniform(len(DAYS_STATES)),
            state_names={"DaysLeft": list(DAYS_STATES)},
        )
    )
    cpds.append(
        TabularCPD(
            "CurrentStress",
            len(STRESS_STATES),
            f.uniform(len(STRESS_STATES)),
            state_names={"CurrentStress": list(STRESS_STATES)},
        )
    )
    cpds.append(
        TabularCPD(
            "Action",
            len(ACTIONS),
            f.uniform(len(ACTIONS)),
            state_names={"Action": list(ACTIONS)},
        )
    )

    es_parents = f.exam_success_parent_order()
    cpds.append(
        TabularCPD(
            "ExamSuccess",
            len(SUCCESS_STATES),
            f.exam_success_table(params),
            evidence=es_parents,
            evidence_card=[2, 2, 2, len(ACTIONS), len(DAYS_STATES)],
            state_names={
                "ExamSuccess": list(SUCCESS_STATES),
                "M_A": list(MASTERY_STATES),
                "M_B": list(MASTERY_STATES),
                "M_C": list(MASTERY_STATES),
                "Action": list(ACTIONS),
                "DaysLeft": list(DAYS_STATES),
            },
        )
    )

    st_parents = f.end_stress_parent_order()
    cpds.append(
        TabularCPD(
            "EndStress",
            len(STRESS_STATES),
            f.end_stress_table(params),
            evidence=st_parents,
            evidence_card=[len(STRESS_STATES), len(ACTIONS), len(DAYS_STATES)],
            state_names={
                "EndStress": list(STRESS_STATES),
                "CurrentStress": list(STRESS_STATES),
                "Action": list(ACTIONS),
                "DaysLeft": list(DAYS_STATES),
            },
        )
    )
    return cpds


def build_model(params: Params | None = None):
    """Build and validate the network. Raises if any CPT is malformed."""
    params = params or Params()
    model = _BN(EDGES)
    model.add_cpds(*build_cpds(params))
    if not model.check_model():
        raise ValueError("model failed check_model()")
    return model


@lru_cache(maxsize=1)
def default_model():
    """Cached model with the default parameters."""
    return build_model(Params())
