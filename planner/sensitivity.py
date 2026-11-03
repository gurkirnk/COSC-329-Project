"""Sensitivity analysis (Step 8).

1. Heatmap of the chosen action over DaysLeft x fraction of concepts Hard.
2. Sweep of the stress-aversion lambda from 0 to 3.
3. Robustness of each scenario target to +/-20% changes in each parameter.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from .cpt_formulas import ACTIONS, CONCEPTS, DAYS_STATES, STRESS_STATES, Params
from .decide import COST_STRESS, UTILITY_SUCCESS, Planner, Situation

ACTION_INDEX = {a: i for i, a in enumerate(ACTIONS)}


def difficulty_mix(n_hard: int, other: str = "Medium") -> dict:
    """Concepts A.. get "Hard" first, the rest get ``other``."""
    return {c: ("Hard" if i < n_hard else other) for i, c in enumerate(CONCEPTS)}


def action_heatmap(
    planner: Planner | None = None,
    quiz: float | None = 65,
    stress: str = "Med",
    other: str = "Medium",
) -> pd.DataFrame:
    """Rows = fraction Hard (0, 1/3, 2/3, 1), columns = DaysLeft."""
    planner = planner or Planner()
    rows = {}
    for n_hard in range(len(CONCEPTS) + 1):
        label = f"{n_hard}/{len(CONCEPTS)} Hard"
        rows[label] = {}
        for days in DAYS_STATES:
            sit = Situation(difficulty_mix(n_hard, other), {c: quiz for c in CONCEPTS}, days, stress)
            rows[label][days] = planner.decide(sit).action
    return pd.DataFrame(rows).T[list(DAYS_STATES)]


def lambda_sweep(sit: Situation, lambdas=None, planner: Planner | None = None) -> pd.DataFrame:
    """EU of every action, and the winner, as stress aversion grows."""
    planner = planner or Planner()
    lambdas = np.round(np.linspace(0, 3, 13), 2) if lambdas is None else lambdas
    rows = []
    for lam in lambdas:
        s = copy.copy(sit)
        s.stress_aversion = float(lam)
        d = planner.decide(s)
        row = {"lambda": float(lam), "chosen": d.action}
        row.update({a: d.eu[a] for a in ACTIONS})
        row["P(E=Excel)"] = d.success.loc[d.action, "Excel"]
        row["P(S=High)"] = d.stress.loc[d.action, "High"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("lambda")


# Scalar knobs perturbed in the robustness check: (attribute, key-or-None)
KNOBS = [
    ("k", None),
    ("k_s", None),
    ("med_threshold", None),
    ("high_threshold", None),
    ("beta", "Intense5h"),
    ("beta", "Targeted2h"),
    ("beta", "Light1h"),
    ("delta", "Intense5h"),
    ("delta", "Targeted2h"),
    ("delta", "Light1h"),
    ("delta", "Rest"),
]


def perturbed(params: Params, attr: str, key, factor: float) -> Params:
    p = copy.deepcopy(params)
    if key is None:
        setattr(p, attr, getattr(p, attr) * factor)
    else:
        getattr(p, attr)[key] *= factor
    return p


def robustness(scenarios: dict, params: Params | None = None, factors=(0.8, 1.2)) -> pd.DataFrame:
    """For each knob and factor, does each scenario still pick its target?

    Uses the exact enumerator for speed (it is checked against pgmpy in the
    tests).
    """
    from .enumerate_exact import best_action

    params = params or Params()
    rows = []
    for attr, key in KNOBS:
        for f in factors:
            p = perturbed(params, attr, key, f)
            row = {"parameter": attr + (f"[{key}]" if key else ""), "factor": f}
            for name, (sit, target) in scenarios.items():
                row[name] = best_action(sit, p, UTILITY_SUCCESS, COST_STRESS) == target
            rows.append(row)
    return pd.DataFrame(rows)


def plot_heatmap(table: pd.DataFrame, path: str | None = None, title: str | None = None):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    from .simulate import ACTION_COLOURS

    codes = table.apply(lambda col: col.map(ACTION_INDEX)).to_numpy(dtype=float)
    cmap = ListedColormap([ACTION_COLOURS[a] for a in ACTIONS])
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.imshow(codes, cmap=cmap, vmin=-0.5, vmax=len(ACTIONS) - 0.5, aspect="auto")
    ax.set_xticks(range(table.shape[1]), [f"{c} days" for c in table.columns])
    ax.set_yticks(range(table.shape[0]), table.index)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            ax.text(j, i, table.iat[i, j], ha="center", va="center", fontsize=9)
    ax.set_title(title or "Chosen action by days left and share of Hard concepts")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def plot_lambda(sweep: pd.DataFrame, path: str | None = None):
    import matplotlib.pyplot as plt

    from .simulate import ACTION_COLOURS

    fig, ax = plt.subplots(figsize=(7, 4))
    for a in ACTIONS:
        ax.plot(sweep.index, sweep[a], label=a, color=ACTION_COLOURS[a], lw=2)
    ax.set_xlabel("stress aversion λ")
    ax.set_ylabel("expected utility")
    ax.set_title("EU of each action as stress aversion grows")
    ax.legend(frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig
