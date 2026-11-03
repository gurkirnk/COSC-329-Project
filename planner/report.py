"""Render the model's tables as Markdown and keep the README in sync.

    python -m planner.report          # rewrite the generated README sections
    python -m planner.report --check  # exit 1 if the README is out of date
"""
from __future__ import annotations

import argparse
import itertools
import re
import sys
from pathlib import Path

import pandas as pd

from . import cpt_formulas as f
from .cpt_formulas import (
    ACTIONS,
    DAYS_STATES,
    DIFFICULTY_STATES,
    MASTERY_STATES,
    STRESS_STATES,
    SUCCESS_STATES,
    Params,
)

README = Path(__file__).resolve().parents[1] / "README.md"


def _md(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: format(v, floatfmt))
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *body])


def mastery_md(p: Params) -> str:
    t = f.mastery_table(p)
    df = pd.DataFrame(
        {"D_i": DIFFICULTY_STATES, "P(M_i=Low)": t[0], "P(M_i=High)": t[1]}
    )
    return _md(df, ".2f")


def quiz_md() -> str:
    rows = [("≥ 80%", 90), ("50–80%", 65), ("< 50%", 30), ("no quiz", None)]
    df = pd.DataFrame(
        [(lbl, *f.quiz_likelihood(s)) for lbl, s in rows], columns=["quiz score", "L(Low)", "L(High)"]
    )
    return _md(df, ".1f")


def exam_success_md(p: Params) -> str:
    rows = []
    for (m_a, m_b, m_c), action, days in itertools.product(
        itertools.product(MASTERY_STATES, repeat=3), ACTIONS, DAYS_STATES
    ):
        prep = f.preparedness((m_a, m_b, m_c), action, days, p)
        dist = f.success_dist(prep, p)
        rows.append((m_a, m_b, m_c, action, days, prep, *dist))
    df = pd.DataFrame(
        rows, columns=["M_A", "M_B", "M_C", "Action", "DaysLeft", "prep", *[f"P({s})" for s in SUCCESS_STATES]]
    )
    return _md(df)


def end_stress_md(p: Params) -> str:
    rows = []
    for current, action, days in itertools.product(STRESS_STATES, ACTIONS, DAYS_STATES):
        score = f.stress_score(current, action, days, p)
        rows.append((current, action, days, score, *f.stress_dist(score, p)))
    df = pd.DataFrame(
        rows, columns=["CurrentStress", "Action", "DaysLeft", "score", *[f"P({s})" for s in STRESS_STATES]]
    )
    return _md(df)


def scenarios_md() -> str:
    from .simulate import run_scenarios

    df = run_scenarios().reset_index()
    df["match"] = df["match"].map({True: "✓", False: "✗", None: "—"})
    return _md(df, ".2f")


def heatmap_md() -> str:
    from .sensitivity import action_heatmap

    return _md(action_heatmap().reset_index().rename(columns={"index": "difficulty mix"}))


def lambda_md() -> str:
    from .sensitivity import lambda_sweep
    from .simulate import SCENARIOS

    df = lambda_sweep(SCENARIOS["Average, stressed"][0]).reset_index()
    df = df[["lambda", "chosen", *ACTIONS]]
    return _md(df, ".2f")


def robustness_md() -> str:
    from .sensitivity import robustness
    from .simulate import SCENARIOS

    df = robustness(SCENARIOS)
    summary = df.drop(columns=["parameter", "factor"]).mean().rename("share of ±20% perturbations that keep the target")
    out = pd.DataFrame({"scenario": summary.index, summary.name: [f"{v:.0%}" for v in summary]})
    detail = df.copy()
    for c in detail.columns[2:]:
        detail[c] = detail[c].map({True: "✓", False: "✗"})
    return _md(out) + "\n\n<details><summary>Per-parameter detail</summary>\n\n" + _md(detail, ".1f") + "\n\n</details>"


SECTIONS = {
    "MASTERY": lambda: mastery_md(Params()),
    "QUIZ": quiz_md,
    "EXAM_SUCCESS": lambda: exam_success_md(Params()),
    "END_STRESS": lambda: end_stress_md(Params()),
    "SCENARIOS": scenarios_md,
    "HEATMAP": heatmap_md,
    "LAMBDA": lambda_md,
    "ROBUSTNESS": robustness_md,
}


def render(text: str) -> str:
    for key, fn in SECTIONS.items():
        pattern = re.compile(rf"(<!-- GEN:{key}:START -->\n).*?(<!-- GEN:{key}:END -->)", re.S)
        if not pattern.search(text):
            raise KeyError(f"README is missing the GEN:{key} markers")
        text = pattern.sub(lambda m: m.group(1) + fn() + "\n" + m.group(2), text)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    old = README.read_text()
    new = render(old)
    if args.check:
        if new != old:
            print("README generated sections are out of date; run python -m planner.report")
            return 1
        return 0
    README.write_text(new)
    print(f"updated {README}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
