"""Command-line entry point.

Examples::

    python -m planner.main --list-scenarios
    python -m planner.main --scenario "One weak spot" --dry-run
    python -m planner.main --simulate 14 --plot figures/timelines.png
    python -m planner.main --live --dry-run      # read Google, print writes
    python -m planner.main --live                # write to "Study Planner"

``--live`` reads the exam date from an event containing "Exam" on the main
Google calendar (falling back to ``exams.yaml``) and the concept difficulties,
quiz scores and stress self-report from ``exams.yaml``.
"""
from __future__ import annotations

import argparse
import sys
import uuid
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from .calendar_api import (
    TZ,
    CalendarBackend,
    DryRunCalendar,
    MockCalendar,
    event_title,
    free_gaps,
    hours,
    plan_blocks,
    write_plan,
)
from .cpt_formulas import CONCEPTS, Params
from .decide import Planner, Situation, days_bin, stress_bin


# --------------------------------------------------------------------------
# One planning run
# --------------------------------------------------------------------------
def plan_today(
    backend: CalendarBackend,
    sit: Situation,
    today: date,
    planner: Planner | None = None,
    allow_split: bool = True,
    now: datetime | None = None,
    concept_names: dict | None = None,
):
    """Check free/busy, decide among feasible actions, write the plan."""
    planner = planner or Planner()
    gaps = free_gaps(backend.busy_intervals(today), today, not_before=now)
    sit.free_hours = sum(hours(g) for g in gaps)
    sit.max_block_hours = max((hours(g) for g in gaps), default=0.0)
    sit.allow_split = allow_split
    decision = planner.decide(sit)

    blocks = plan_blocks(decision.action, gaps, allow_split=allow_split) or []
    weakest = decision.weakest
    label = weakest if not concept_names else f"{weakest} ({concept_names.get(weakest, weakest)})"
    title = event_title(decision.action, label, decision.mastery[weakest])
    description = "Expected utility per action:\n" + "\n".join(
        f"  {a}: {v:.2f}{'  <- chosen' if a == decision.action else ''}"
        f"{'' if a in decision.feasible else '  (does not fit today)'}"
        for a, v in decision.eu.items()
    )
    run_id = uuid.uuid4().hex[:12]
    events = write_plan(backend, today, decision.action, blocks, title, run_id, description)
    return decision, events


def print_decision(decision, out=print) -> None:
    with pd.option_context("display.width", 160, "display.precision", 3):
        out(decision.table().to_string())
    out("\nP(M_i = High | evidence): " + ", ".join(f"{c}={v:.2f}" for c, v in decision.mastery.items()))
    out(f"Chosen action: {decision.action}  (weakest concept: {decision.weakest})")


# --------------------------------------------------------------------------
# exams.yaml
# --------------------------------------------------------------------------
def load_config(path: str | Path) -> dict:
    import yaml

    with open(path) as fh:
        return yaml.safe_load(fh)


def situation_from_config(cfg: dict, exam: dict, days_left: int) -> tuple[Situation, Params, dict]:
    concepts = exam["concepts"]
    if sorted(concepts) != sorted(CONCEPTS):
        raise ValueError(f"exams.yaml must define concepts {CONCEPTS}")
    weights = exam.get("weights")
    params = Params(weights=tuple(weights[c] for c in CONCEPTS)) if weights else Params()
    sit = Situation(
        difficulties={c: concepts[c]["difficulty"] for c in CONCEPTS},
        quiz_scores={c: concepts[c].get("quiz") for c in CONCEPTS},
        days_left=days_bin(days_left),
        current_stress=stress_bin(int(cfg["stress"])),
        stress_aversion=float(cfg.get("stress_aversion", 1.0)),
    )
    names = {c: concepts[c].get("name", c) for c in CONCEPTS}
    return sit, params, names


def pick_exam(cfg: dict, calendar_exams: list, now: datetime) -> tuple[dict, datetime]:
    """Nearest upcoming exam. Calendar dates win; exams.yaml is the fallback."""
    yaml_exams = cfg.get("exams", [])
    if calendar_exams:
        cal = calendar_exams[0]
        match = next((e for e in yaml_exams if e["name"].lower() in cal.name.lower()), None)
        match = match or (yaml_exams[0] if yaml_exams else None)
        if match is None:
            raise ValueError("found an exam in the calendar but no concept data in exams.yaml")
        return match, cal.when
    upcoming = []
    for e in yaml_exams:
        when = datetime.fromisoformat(str(e["date"]))
        when = when if when.tzinfo else when.replace(tzinfo=TZ)
        if when >= now:
            upcoming.append((when, e))
    if not upcoming:
        raise ValueError("no upcoming exam found in the calendar or exams.yaml")
    when, exam = min(upcoming, key=lambda t: t[0])
    return exam, when


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="planner", description="Bayesian study planner")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--scenario", help="run one named scenario against the mock calendar")
    mode.add_argument("--list-scenarios", action="store_true")
    mode.add_argument("--simulate", type=int, metavar="DAYS", help="multi-day simulation")
    mode.add_argument("--live", action="store_true", help="use Google Calendar")
    ap.add_argument("--dry-run", action="store_true", help="print API payloads instead of writing")
    ap.add_argument("--config", default="exams.yaml", help="exam/concept config (default exams.yaml)")
    ap.add_argument("--credentials", default="credentials.json")
    ap.add_argument("--token", default="token.json")
    ap.add_argument("--lambda", dest="lam", type=float, help="override stress aversion")
    ap.add_argument("--no-split", action="store_true", help="never split Intense5h into 2 x 2.5h")
    ap.add_argument("--plot", help="save the simulation timeline plot to this path")
    ap.add_argument("--seed", type=int, default=0, help="simulation RNG seed")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    from .simulate import DIFFICULTY_CONTRAST, SCENARIOS, plot_timelines, simulate_all

    if args.list_scenarios:
        for name, (sit, expected) in SCENARIOS.items():
            print(f"{name:22} expected {expected}")
        for name in DIFFICULTY_CONTRAST:
            print(f"{name:22} (difficulty contrast demo)")
        return 0

    if args.simulate:
        df = simulate_all(args.simulate, seed=args.seed)
        cols = ["student", "days_left", "stress_in", "action", "title", "P(E=Excel)"]
        print(df[cols].to_string(index=False))
        if args.plot:
            Path(args.plot).parent.mkdir(parents=True, exist_ok=True)
            plot_timelines(df, args.plot)
            print(f"\nsaved {args.plot}")
        return 0

    now = datetime.now(TZ)
    today = now.date()

    if args.live:
        from .calendar_api import GoogleCalendar

        backend: CalendarBackend = GoogleCalendar(args.credentials, args.token)
        cfg = load_config(args.config)
        exam, when = pick_exam(cfg, backend.list_exams(now), now)
        days_left = (when.date() - today).days
        sit, params, names = situation_from_config(cfg, exam, days_left)
        print(f"Exam: {exam['name']} on {when:%Y-%m-%d %H:%M} ({days_left} days left -> {sit.days_left})")
    else:
        name = args.scenario or "One weak spot"
        table = {**{k: v[0] for k, v in SCENARIOS.items()}, **DIFFICULTY_CONTRAST}
        if name not in table:
            print(f"unknown scenario {name!r}; use --list-scenarios", file=sys.stderr)
            return 2
        import copy

        sit = copy.copy(table[name])
        params, names = None, None
        backend = MockCalendar()
        print(f"Scenario: {name}")

    if args.lam is not None:
        sit.stress_aversion = args.lam
    if args.dry_run:
        backend = DryRunCalendar(backend)

    decision, events = plan_today(
        backend,
        sit,
        today,
        planner=Planner(params),
        allow_split=not args.no_split,
        now=now if args.live else None,
        concept_names=names,
    )
    print()
    print_decision(decision)
    if not args.dry_run:
        for ev in events:
            start = ev["start"].get("dateTime", ev["start"].get("date"))
            print(f"wrote: {ev['summary']}  @ {start}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
