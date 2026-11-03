"""Scenarios (Step 6) and the multi-day dynamic loop (Step 7)."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta

import pandas as pd

from .calendar_api import TZ, MockCalendar, event_title, free_gaps, hours, plan_blocks, write_plan
from .cpt_formulas import ACTIONS, CONCEPTS, STRESS_STATES
from .decide import Planner, Situation, days_bin


def _sit(diffs, quizzes, days, stress, **kw) -> Situation:
    return Situation(dict(zip(CONCEPTS, diffs)), dict(zip(CONCEPTS, quizzes)), days, stress, **kw)


# --------------------------------------------------------------------------
# Step 6: scenario table
# --------------------------------------------------------------------------
SCENARIOS = {
    "Struggling, crunch": (_sit(["Hard"] * 3, [40] * 3, "1-2", "Med"), "Intense5h"),
    "Advanced, relaxed": (_sit(["Easy"] * 3, [90] * 3, "8+", "High"), "Rest"),
    "One weak spot": (_sit(["Easy", "Easy", "Hard"], [90, 90, 40], "3-7", "Low"), "Targeted2h"),
    "Average, stressed": (_sit(["Medium"] * 3, [65] * 3, "3-7", "High"), "Light1h"),
}

# The key required demo: identical student, only the difficulties differ.
DIFFICULTY_CONTRAST = {
    "Same student, Easy x3": _sit(["Easy"] * 3, [65] * 3, "3-7", "Med"),
    "Same student, Hard x3": _sit(["Hard"] * 3, [65] * 3, "3-7", "Med"),
}


def run_scenarios(planner: Planner | None = None) -> pd.DataFrame:
    planner = planner or Planner()
    rows = []
    for name, (sit, expected) in SCENARIOS.items():
        d = planner.decide(sit)
        rows.append(_row(name, sit, d, expected))
    for name, sit in DIFFICULTY_CONTRAST.items():
        d = planner.decide(sit)
        rows.append(_row(name, sit, d, None))
    return pd.DataFrame(rows).set_index("scenario")


def _row(name, sit, d, expected):
    row = {
        "scenario": name,
        "difficulties": "/".join(sit.difficulties[c] for c in CONCEPTS),
        "quiz": "/".join(str(sit.quiz_scores[c]) for c in CONCEPTS),
        "days": sit.days_left,
        "stress": sit.current_stress,
        "expected": expected or "(differs)",
        "chosen": d.action,
    }
    row.update({f"EU[{a}]": round(d.eu[a], 2) for a in ACTIONS})
    row["match"] = (d.action == expected) if expected else None
    return row


# --------------------------------------------------------------------------
# Step 7: multi-day loop
# --------------------------------------------------------------------------
# How much a session raises the (simulated) quiz score of each concept.
QUIZ_GAIN = {"Intense5h": 15, "Targeted2h": 25, "Light1h": 5, "Rest": 0}


@dataclass
class StudentProfile:
    name: str
    difficulties: dict
    quiz_scores: dict
    stress: str = "Med"
    stress_aversion: float = 1.0
    busy: dict = field(default_factory=dict)  # day offset -> [(start_h, end_h), ...]


PROFILES = {
    "Struggling": StudentProfile("Struggling", dict(A="Hard", B="Hard", C="Hard"), dict(A=35, B=40, C=30)),
    "Average": StudentProfile("Average", dict(A="Medium", B="Medium", C="Medium"), dict(A=60, B=65, C=60)),
    "One weak spot": StudentProfile(
        "One weak spot", dict(A="Easy", B="Easy", C="Hard"), dict(A=85, B=90, C=40), stress="Low"
    ),
    "Advanced": StudentProfile("Advanced", dict(A="Easy", B="Easy", C="Easy"), dict(A=90, B=85, C=95)),
}


def update_quiz(quiz: dict, action: str, weakest: str) -> dict:
    """Studying shifts quiz evidence toward High mastery (capped at 100)."""
    new = dict(quiz)
    gain = QUIZ_GAIN[action]
    targets = [weakest] if action == "Targeted2h" else list(CONCEPTS)
    for c in targets:
        new[c] = min(100, (new[c] or 0) + gain)
    return new


def simulate_student(
    profile: StudentProfile,
    exam_day: date,
    start_day: date,
    planner: Planner | None = None,
    calendar: MockCalendar | None = None,
    allow_split: bool = True,
    stress_mode: str = "sample",
    seed: int = 0,
) -> pd.DataFrame:
    """Run the decide -> write -> update loop once per day until the exam.

    ``stress_mode="sample"`` draws tomorrow's CurrentStress from today's
    predicted P(EndStress | chosen action) with a seeded RNG (reproducible);
    ``"argmax"`` takes the most likely state instead.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    planner = planner or Planner()
    calendar = calendar or MockCalendar()
    quiz = dict(profile.quiz_scores)
    stress = profile.stress
    rows = []
    day = start_day
    while day < exam_day:
        days_left = (exam_day - day).days
        offset = (day - start_day).days
        for s_h, e_h in profile.busy.get(offset, []):
            calendar.calendars["primary"]["events"].append(
                {
                    "summary": "Busy",
                    "start": {"dateTime": datetime.combine(day, time(s_h), tzinfo=TZ).isoformat()},
                    "end": {"dateTime": datetime.combine(day, time(e_h), tzinfo=TZ).isoformat()},
                }
            )
        gaps = free_gaps(calendar.busy_intervals(day), day)
        sit = Situation(
            profile.difficulties,
            quiz,
            days_bin(days_left),
            stress,
            stress_aversion=profile.stress_aversion,
            free_hours=sum(hours(g) for g in gaps),
            max_block_hours=max((hours(g) for g in gaps), default=0.0),
            allow_split=allow_split,
        )
        d = planner.decide(sit)
        blocks = plan_blocks(d.action, gaps, allow_split=allow_split) or []
        title = event_title(d.action, d.weakest, d.mastery[d.weakest])
        write_plan(calendar, day, d.action, blocks, title, run_id=f"sim-{profile.name}-{offset}")

        end_stress = d.stress.loc[d.action]
        rows.append(
            {
                "student": profile.name,
                "date": day,
                "days_left": days_left,
                "days_bin": sit.days_left,
                "stress_in": stress,
                "action": d.action,
                "title": title,
                **{f"quiz_{c}": quiz[c] for c in CONCEPTS},
                **{f"P(M_{c}=High)": round(d.mastery[c], 3) for c in CONCEPTS},
                "P(E=Excel)": round(d.success.loc[d.action, "Excel"], 3),
                "EU": round(d.eu[d.action], 2),
            }
        )
        quiz = update_quiz(quiz, d.action, d.weakest)
        if stress_mode == "argmax":
            stress = str(end_stress.idxmax())
        else:
            probs = end_stress.to_numpy(dtype=float)
            stress = str(rng.choice(list(STRESS_STATES), p=probs / probs.sum()))
        day += timedelta(days=1)
    return pd.DataFrame(rows)


def simulate_all(
    days: int = 14,
    start_day: date | None = None,
    planner: Planner | None = None,
    seed: int = 0,
    stress_mode: str = "sample",
):
    planner = planner or Planner()
    start_day = start_day or date(2026, 11, 2)
    exam_day = start_day + timedelta(days=days)
    frames = [
        simulate_student(p, exam_day, start_day, planner, seed=seed + i, stress_mode=stress_mode)
        for i, p in enumerate(PROFILES.values())
    ]
    return pd.concat(frames, ignore_index=True)


ACTION_COLOURS = {
    "Intense5h": "#c0392b",
    "Targeted2h": "#e67e22",
    "Light1h": "#5dade2",
    "Rest": "#a9dfbf",
}


def plot_timelines(df: pd.DataFrame, path: str | None = None):
    """One row per student, one cell per day, coloured by action."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    students = list(dict.fromkeys(df["student"]))
    fig, ax = plt.subplots(figsize=(10, 0.7 * len(students) + 1.5))
    for i, s in enumerate(students):
        sub = df[df["student"] == s]
        for _, r in sub.iterrows():
            ax.barh(i, 1, left=-r["days_left"] - 0.5, color=ACTION_COLOURS[r["action"]], edgecolor="white")
    ax.set_yticks(range(len(students)), students)
    ax.invert_yaxis()
    ax.set_xlabel("days before the exam")
    ticks = sorted(set(-df["days_left"]))
    ax.set_xticks(ticks, [str(-t) for t in ticks])
    ax.legend(
        handles=[Patch(color=c, label=a) for a, c in ACTION_COLOURS.items()],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.25),
        ncol=4,
        frameon=False,
    )
    ax.set_title("Chosen action per day, by student type")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig
