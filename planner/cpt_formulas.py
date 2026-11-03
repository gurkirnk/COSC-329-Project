"""Generated CPTs for the Bayesian study planner.

The two large tables (ExamSuccess and EndStress) are produced from short,
documented formulas instead of being written by hand. Every parameter lives in
:class:`Params` so the sensitivity analysis can vary them without editing code.

ExamSuccess
-----------
    prep = sum_i w_i * [M_i = High] + beta(a) * r(days) + gamma(days)

    P(E >= Pass) = sigmoid(k * (prep - 0.50))
    P(E = Excel) = sigmoid(k * (prep - 0.85))

EndStress
---------
    score = base(CurrentStress) + delta(a, days) + pressure(days)

    P(S >= Med)  = sigmoid(k_s * (score - t_med))
    P(S = High)  = sigmoid(k_s * (score - t_high))

The plan used t_med = 0.5, t_high = 1.5 (halfway between the base scores
Low 0, Med 1, High 2) with k_s = 3. The tuned defaults are t_med = 1.0,
t_high = 2.0, k_s = 1.0: a softer, shifted mapping in which a student needs
a full extra unit of load before they become clearly more stressed.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

# --------------------------------------------------------------------------
# State spaces (order matters: it defines CPT row/column order)
# --------------------------------------------------------------------------
CONCEPTS = ("A", "B", "C")
DIFFICULTY_STATES = ("Easy", "Medium", "Hard")
MASTERY_STATES = ("Low", "High")
DAYS_STATES = ("1-2", "3-7", "8+")
STRESS_STATES = ("Low", "Med", "High")
ACTIONS = ("Intense5h", "Targeted2h", "Light1h", "Rest")
SUCCESS_STATES = ("Fail", "Pass", "Excel")

# Hours of free time each action needs today.
ACTION_HOURS = {"Intense5h": 5.0, "Targeted2h": 2.0, "Light1h": 1.0, "Rest": 0.0}


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


@dataclass
class Params:
    """All tunable numbers in one place.

    The ExamSuccess side uses the plan's values unchanged. The EndStress side
    was tuned (see README, "Parameter tuning"); the plan's original values are
    available from :meth:`Params.plan_defaults` for comparison.
    """

    # P(M_i = High | D_i)
    p_master: dict = field(
        default_factory=lambda: {"Easy": 0.85, "Medium": 0.60, "Hard": 0.30}
    )

    # Exam weights w_i (must sum to 1)
    weights: tuple = (1 / 3, 1 / 3, 1 / 3)

    # Action effect on preparedness
    beta: dict = field(
        default_factory=lambda: {
            "Intense5h": 0.35,
            "Targeted2h": 0.25,  # only when some concept is Low
            "Light1h": 0.10,
            "Rest": 0.0,
        }
    )
    beta_targeted_no_gap: float = 0.05  # Targeted when every concept is High
    # How much today's session matters, by days left
    r: dict = field(default_factory=lambda: {"1-2": 1.0, "3-7": 0.5, "8+": 0.2})
    # Future study opportunity still available, by days left
    gamma: dict = field(default_factory=lambda: {"1-2": 0.0, "3-7": 0.15, "8+": 0.30})
    k: float = 8.0
    pass_threshold: float = 0.50
    excel_threshold: float = 0.85

    # EndStress
    stress_base: dict = field(default_factory=lambda: {"Low": 0.0, "Med": 1.0, "High": 2.0})
    # Tuned (plan: Intense +1.5, Targeted +0.7, Light +0.2, Rest -1.0)
    delta: dict = field(
        default_factory=lambda: {
            "Intense5h": 1.25,
            "Targeted2h": 0.3,
            "Light1h": -0.3,
            "Rest": -0.5,
        }
    )
    delta_rest_crunch: float = -0.3  # Rest with 1-2 days left calms few people
    pressure: dict = field(default_factory=lambda: {"1-2": 1.0, "3-7": 0.5, "8+": 0.0})
    # Tuned (plan: k_s = 3, thresholds 0.5 / 1.5)
    k_s: float = 1.0
    med_threshold: float = 1.0
    high_threshold: float = 2.0

    @classmethod
    def plan_defaults(cls) -> "Params":
        """The untuned EndStress values written in the project plan."""
        return cls(
            delta={"Intense5h": 1.5, "Targeted2h": 0.7, "Light1h": 0.2, "Rest": -1.0},
            k_s=3.0,
            med_threshold=0.5,
            high_threshold=1.5,
        )

    def __post_init__(self) -> None:
        if not math.isclose(sum(self.weights), 1.0, abs_tol=1e-9):
            raise ValueError(f"exam weights must sum to 1, got {sum(self.weights)}")
        if len(self.weights) != len(CONCEPTS):
            raise ValueError("need one exam weight per concept")


# --------------------------------------------------------------------------
# ExamSuccess
# --------------------------------------------------------------------------
def preparedness(masteries: tuple, action: str, days: str, p: Params) -> float:
    """prep = sum_i w_i [M_i=High] + beta(a) r(days) + gamma(days)."""
    mastered = sum(w for w, m in zip(p.weights, masteries) if m == "High")
    if action == "Targeted2h" and all(m == "High" for m in masteries):
        beta = p.beta_targeted_no_gap
    else:
        beta = p.beta[action]
    return mastered + beta * p.r[days] + p.gamma[days]


def success_dist(prep: float, p: Params) -> np.ndarray:
    """Ordered logistic over Fail / Pass / Excel."""
    p_ge_pass = sigmoid(p.k * (prep - p.pass_threshold))
    p_excel = sigmoid(p.k * (prep - p.excel_threshold))
    return np.array([1.0 - p_ge_pass, p_ge_pass - p_excel, p_excel])


def exam_success_parent_order() -> list:
    return ["M_A", "M_B", "M_C", "Action", "DaysLeft"]


def exam_success_table(p: Params) -> np.ndarray:
    """Return a (3, 96) array; columns follow pgmpy's evidence ordering
    (last parent varies fastest)."""
    cols = []
    for m_a, m_b, m_c, action, days in itertools.product(
        MASTERY_STATES, MASTERY_STATES, MASTERY_STATES, ACTIONS, DAYS_STATES
    ):
        prep = preparedness((m_a, m_b, m_c), action, days, p)
        cols.append(success_dist(prep, p))
    return np.array(cols).T


# --------------------------------------------------------------------------
# EndStress
# --------------------------------------------------------------------------
def stress_score(current: str, action: str, days: str, p: Params) -> float:
    if action == "Rest" and days == "1-2":
        delta = p.delta_rest_crunch
    else:
        delta = p.delta[action]
    return p.stress_base[current] + delta + p.pressure[days]


def stress_dist(score: float, p: Params) -> np.ndarray:
    p_ge_med = sigmoid(p.k_s * (score - p.med_threshold))
    p_high = sigmoid(p.k_s * (score - p.high_threshold))
    return np.array([1.0 - p_ge_med, p_ge_med - p_high, p_high])


def end_stress_parent_order() -> list:
    return ["CurrentStress", "Action", "DaysLeft"]


def end_stress_table(p: Params) -> np.ndarray:
    """Return a (3, 36) array in pgmpy evidence ordering."""
    cols = []
    for current, action, days in itertools.product(STRESS_STATES, ACTIONS, DAYS_STATES):
        cols.append(stress_dist(stress_score(current, action, days, p), p))
    return np.array(cols).T


# --------------------------------------------------------------------------
# Small hand-written tables
# --------------------------------------------------------------------------
def mastery_table(p: Params) -> np.ndarray:
    """P(M_i | D_i): rows Low/High, columns Easy/Medium/Hard."""
    high = np.array([p.p_master[d] for d in DIFFICULTY_STATES])
    return np.vstack([1.0 - high, high])


def uniform(n_states: int) -> np.ndarray:
    return np.full((n_states, 1), 1.0 / n_states)


# --------------------------------------------------------------------------
# Quiz scores -> soft (virtual) evidence on mastery
# --------------------------------------------------------------------------
def quiz_likelihood(score_pct: float | None) -> tuple:
    """Likelihood (L(Low), L(High)) of a quiz score given mastery.

    >= 80%: (0.2, 0.9)   50-80%: (0.5, 0.5)   < 50%: (0.8, 0.2)
    ``None`` means no quiz was taken (flat likelihood).
    """
    if score_pct is None:
        return (1.0, 1.0)
    if score_pct >= 80:
        return (0.2, 0.9)
    if score_pct >= 50:
        return (0.5, 0.5)
    return (0.8, 0.2)
