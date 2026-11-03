from datetime import date, datetime, time

import pytest

from planner.calendar_api import (
    PLANNER_CALENDAR,
    TZ,
    DryRunCalendar,
    MockCalendar,
    free_gaps,
    hours,
    is_planner_event,
    plan_blocks,
    write_plan,
)

DAY = date(2026, 11, 3)


def at(h, m=0):
    return datetime.combine(DAY, time(h, m), tzinfo=TZ)


def real_event(summary, s, e):
    return {"summary": summary, "start": {"dateTime": at(s).isoformat()}, "end": {"dateTime": at(e).isoformat()}}


def test_free_gaps_merge_busy():
    busy = [(at(9), at(10)), (at(9, 30), at(12)), (at(15), at(16))]
    gaps = free_gaps(busy, DAY)
    assert [(g[0].hour, g[1].hour) for g in gaps] == [(8, 9), (12, 15), (16, 22)]


def test_plan_blocks_and_split():
    gaps = [(at(8), at(10, 30)), (at(12), at(14, 45))]
    assert plan_blocks("Intense5h", gaps) is None
    split = plan_blocks("Intense5h", gaps, allow_split=True)
    assert [hours(b) for b in split] == [2.5, 2.5]
    assert plan_blocks("Targeted2h", gaps)[0] == (at(8), at(10))
    assert plan_blocks("Rest", gaps) == []


def test_writes_go_to_secondary_calendar_and_are_tagged():
    cal = MockCalendar([real_event("Lecture", 9, 10)])
    write_plan(cal, DAY, "Light1h", [(at(11), at(12))], "Light review", run_id="r1")
    cid = cal.ensure_planner_calendar()
    assert cal.calendars[cid]["summary"] == PLANNER_CALENDAR
    (ev,) = cal.calendars[cid]["events"]
    assert ev["extendedProperties"]["private"] == {"planner": "bayes", "run_id": "r1", "action": "Light1h"}
    assert len(cal.calendars["primary"]["events"]) == 1  # real calendar untouched


def test_rerun_is_idempotent_and_never_deletes_real_events():
    cal = MockCalendar([real_event("Lecture", 9, 10)])
    for _ in range(3):
        write_plan(cal, DAY, "Targeted2h", [(at(11), at(13))], "Focus", run_id="x")
    assert len(cal.planner_events()) == 1
    write_plan(cal, DAY, "Rest", [], "Rest day")
    evs = cal.planner_events()
    assert len(evs) == 1 and evs[0]["summary"] == "Rest day" and "date" in evs[0]["start"]
    assert cal.calendars["primary"]["events"][0]["summary"] == "Lecture"


def test_untagged_event_on_planner_calendar_survives():
    cal = MockCalendar()
    cid = cal.ensure_planner_calendar()
    cal.calendars[cid]["events"].append({"id": "manual", **real_event("My own note", 11, 12)})
    write_plan(cal, DAY, "Light1h", [(at(14), at(15))], "Light review")
    ids = [e["id"] for e in cal.calendars[cid]["events"]]
    assert "manual" in ids
    with pytest.raises(PermissionError):
        cal.delete_event(cid, "manual")


def test_busy_ignores_planner_calendar():
    cal = MockCalendar([real_event("Lecture", 9, 10)])
    write_plan(cal, DAY, "Light1h", [(at(11), at(12))], "Light review")
    assert len(cal.busy_intervals(DAY)) == 1


def test_list_exams():
    cal = MockCalendar(
        [
            {"summary": "COSC 329 Final Exam", "start": {"dateTime": "2026-12-10T09:00:00-08:00"}},
            {"summary": "Old Exam", "start": {"dateTime": "2026-10-01T09:00:00-07:00"}},
            {"summary": "Lecture", "start": {"dateTime": "2026-11-20T09:00:00-08:00"}},
        ]
    )
    exams = cal.list_exams(at(8))
    assert [e.name for e in exams] == ["COSC 329 Final Exam"]


def test_dry_run_sends_nothing():
    inner = MockCalendar()
    out = []
    dry = DryRunCalendar(inner, out=out.append)
    write_plan(dry, DAY, "Light1h", [(at(11), at(12))], "Light review")
    assert inner.planner_events() == []
    assert any("events.insert" in line for line in out)
    assert all(is_planner_event(c[1]["body"]) for c in dry.calls if c[0] == "events.insert")
