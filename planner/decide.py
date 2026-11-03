"""Inference and expected-utility decision.

For each action ``a`` we compute::

    P(ExamSuccess, EndStress | D_A, D_B, D_C, DaysLeft, CurrentStress,
                               quiz virtual evidence, Action = a)

with exact Variable Elimination, then::

    U(E, S) = u(E) - lambda * c(S)
    EU(a)   = sum_{E,S} P(E, S | e, a) * U(E, S)

and pick the feasible action with the highest EU.
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

from .cpt_formulas import (
    ACTION_HOURS,
    ACTIONS,
    CONCEPTS,
    MASTERY_STATES,
    STRESS_STATES,
    SUCCESS_STATES,
    Params,
    quiz_likelihood,
)
from .model import build_model, default_model

UTILITY_SUCCESS = {"Fail": 0.0, "Pass": 70.0, "Excel": 100.0}
COST_STRESS = {"Low": 0.0, "Med": 20.0, "High": 50.0}


# --------------------------------------------------------------------------
# Converting raw user inputs into network evidence
# --------------------------------------------------------------------------
def days_bin(days_left: int) -> str:
    """Map a day count to the DaysLeft state. An exam today counts as 1-2."""
    if days_left <= 2:
        return "1-2"
    if days_left <= 7:
        return "3-7"
    return "8+"


def stress_bin(self_report: int) -> str:
    """Map a 1-10 self-report to Low (1-3) / Med (4-7) / High (8-10)."""
    if not 1 <= self_report <= 10:
        raise ValueError("stress self-report must be between 1 and 10")
    if self_report <= 3:
        return "Low"
    if self_report <= 7:
        return "Med"
    return "High"


@dataclass
class Situation:
    """Everything the planner knows about one student on one day."""

    difficulties: dict  # {"A": "Easy" | "Medium" | "Hard", ...}
    quiz_scores: dict  # {"A": 0-100 or None, ...}
    days_left: str  # a DaysLeft state, e.g. "3-7"
    current_stress: str  # a CurrentStress state, e.g. "Med"
    stress_aversion: float = 1.0  # lambda
    free_hours: float | None = None  # None = unconstrained
    allow_split: bool = False  # allow Intense5h as two 2.5h blocks
    max_block_hours: float | None = None  # longest single free gap today

    def evidence(self) -> dict:
        ev = {f"D_{c}": self.difficulties[c] for c in CONCEPTS}
        ev["DaysLeft"] = self.days_left
        ev["CurrentStress"] = self.current_stress
        return ev

    def feasible_actions(self) -> list:
        """Actions that fit in today's free time."""
        if self.free_hours is None and self.max_block_hours is None:
            return list(ACTIONS)
        out = []
        block = self.max_block_hours if self.max_block_hours is not None else self.free_hours
        total = self.free_hours if self.free_hours is not None else block
        for a in ACTIONS:
            need = ACTION_HOURS[a]
            if need == 0:
                out.append(a)
            elif block >= need:
                out.append(a)
            elif a == "Intense5h" and self.allow_split and block >= need / 2 and total >= need:
                out.append(a)
        return out


@dataclass
class Decision:
    action: str
    eu: pd.Series  # EU of every action (feasible or not)
    feasible: list
    success: pd.DataFrame  # rows = actions, cols = Fail/Pass/Excel
    stress: pd.DataFrame  # rows = actions, cols = Low/Med/High
    mastery: pd.Series  # P(M_i = High | evidence) per concept
    weakest: str
    extra: dict = field(default_factory=dict)

    def table(self) -> pd.DataFrame:
        df = pd.concat(
            [
                self.success.add_prefix("P(E=").rename(columns=lambda c: c + ")"),
                self.stress.add_prefix("P(S=").rename(columns=lambda c: c + ")"),
            ],
            axis=1,
        )
        df["EU"] = self.eu
        df["feasible"] = [a in self.feasible for a in df.index]
        df["chosen"] = [a == self.action for a in df.index]
        return df


# --------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------
def _virtual_evidence_cpds(quiz_scores: dict) -> list:
    """Quiz scores as virtual evidence CPDs on each M_i.

    pgmpy requires each virtual-evidence CPD to be normalised. Normalising a
    likelihood does not change the posterior (only the ratio L(High)/L(Low)
    matters), so (0.2, 0.9) becomes (0.18, 0.82).
    """
    cpds = []
    for c in CONCEPTS:
        lik = np.array(quiz_likelihood(quiz_scores.get(c)), dtype=float)
        lik = lik / lik.sum()
        cpds.append(
            TabularCPD(
                f"M_{c}",
                2,
                lik.reshape(2, 1),
                state_names={f"M_{c}": list(MASTERY_STATES)},
            )
        )
    return cpds


def _supports_virtual_evidence(infer) -> bool:
    return "virtual_evidence" in inspect.signature(infer.query).parameters


class Planner:
    """Wraps a model and runs the per-action queries."""

    def __init__(self, params: Params | None = None):
        self.params = params or Params()
        self.model = default_model() if params is None else build_model(self.params)
        self.infer = VariableElimination(self.model)
        self._has_virtual = _supports_virtual_evidence(self.infer)

    # -- low-level query helper --------------------------------------------
    def _query(self, variables: list, evidence: dict, quiz_scores: dict):
        if self._has_virtual:
            return self.infer.query(
                variables,
                evidence=evidence,
                virtual_evidence=_virtual_evidence_cpds(quiz_scores),
                joint=True,
                show_progress=False,
            )
        # Fallback for old pgmpy: fold the likelihood into M_i's CPT.
        return self._query_manual(variables, evidence, quiz_scores)

    def _query_manual(self, variables, evidence, quiz_scores):
        model = self.model.copy()
        for c in CONCEPTS:
            node = f"M_{c}"
            cpd = model.get_cpds(node).copy()
            lik = np.array(quiz_likelihood(quiz_scores.get(c))).reshape(2, 1)
            vals = cpd.get_values() * lik
            # Not a proper CPD after this, but VE only needs the factor.
            cpd.values = vals.reshape(cpd.values.shape)
            model.remove_cpds(node)
            model.add_cpds(cpd)
        res = VariableElimination(model).query(
            variables, evidence=evidence, joint=True, show_progress=False
        )
        res.normalize()
        return res

    # -- public API --------------------------------------------------------
    def outcome_distributions(self, sit: Situation, action: str):
        """Return the joint P(ExamSuccess, EndStress) as a 3x3 array."""
        ev = sit.evidence()
        ev["Action"] = action
        fac = self._query(["ExamSuccess", "EndStress"], ev, sit.quiz_scores)
        fac = fac.copy()
        # Ensure axis order is (ExamSuccess, EndStress) with our state order.
        order = [fac.variables.index("ExamSuccess"), fac.variables.index("EndStress")]
        vals = np.transpose(fac.values, order)
        es_names = fac.state_names["ExamSuccess"]
        st_names = fac.state_names["EndStress"]
        vals = vals[[es_names.index(s) for s in SUCCESS_STATES]][
            :, [st_names.index(s) for s in STRESS_STATES]
        ]
        return vals

    def mastery_posterior(self, sit: Situation) -> pd.Series:
        """P(M_i = High | evidence) for each concept (explanation only)."""
        ev = sit.evidence()
        out = {}
        for c in CONCEPTS:
            fac = self._query([f"M_{c}"], ev, sit.quiz_scores)
            names = fac.state_names[f"M_{c}"]
            out[c] = float(fac.values[names.index("High")])
        return pd.Series(out, name="P(M=High)")

    def decide(self, sit: Situation) -> Decision:
        utility = np.array(
            [
                [UTILITY_SUCCESS[e] - sit.stress_aversion * COST_STRESS[s] for s in STRESS_STATES]
                for e in SUCCESS_STATES
            ]
        )
        eu, succ, strs = {}, {}, {}
        for a in ACTIONS:
            joint = self.outcome_distributions(sit, a)
            eu[a] = float((joint * utility).sum())
            succ[a] = joint.sum(axis=1)
            strs[a] = joint.sum(axis=0)

        feasible = sit.feasible_actions()
        best = max(feasible, key=lambda a: eu[a])
        mastery = self.mastery_posterior(sit)
        return Decision(
            action=best,
            eu=pd.Series(eu, name="EU"),
            feasible=feasible,
            success=pd.DataFrame(succ, index=list(SUCCESS_STATES)).T,
            stress=pd.DataFrame(strs, index=list(STRESS_STATES)).T,
            mastery=mastery,
            weakest=str(mastery.idxmin()),
        )


def decide(sit: Situation, params: Params | None = None) -> Decision:
    """Convenience wrapper: build (or reuse) a planner and decide."""
    return Planner(params).decide(sit)
