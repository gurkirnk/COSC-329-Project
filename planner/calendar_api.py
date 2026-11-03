"""Calendar backends.

All backends share the :class:`CalendarBackend` interface so the planner never
knows whether it is talking to Google, an in-memory mock, or a dry run.

Safety rules (gap 7 in the plan):
* Every write goes to a dedicated secondary calendar called "Study Planner".
* Every event the planner creates carries
  ``extendedProperties.private = {"planner": "bayes", "run_id": ...}``.
* The planner only ever deletes events that carry that tag, so re-runs are
  idempotent and real events are never touched.
"""
from __future__ import annotations

import json
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

TZ = ZoneInfo("America/Vancouver")
PLANNER_CALENDAR = "Study Planner"
PLANNER_TAG = {"planner": "bayes"}
SCOPES = [
    "https://www.googleapis.com/auth/calendar.events",
    "https://www.googleapis.com/auth/calendar.readonly",
]

# Window of the day the planner is allowed to schedule study in.
DAY_START = time(8, 0)
DAY_END = time(22, 0)


@dataclass
class Exam:
    name: str
    when: datetime
    concepts: dict | None = None  # optional per-exam settings from exams.yaml


def is_planner_event(event: dict) -> bool:
    priv = event.get("extendedProperties", {}).get("private", {})
    return priv.get("planner") == PLANNER_TAG["planner"]


def day_bounds(day: date) -> tuple[datetime, datetime]:
    start = datetime.combine(day, time.min, tzinfo=TZ)
    return start, start + timedelta(days=1)


def _parse_dt(value: dict) -> datetime:
    """Parse a Google event start/end ({"dateTime": ...} or {"date": ...})."""
    if "dateTime" in value:
        dt = datetime.fromisoformat(value["dateTime"].replace("Z", "+00:00"))
        return dt.astimezone(TZ)
    return datetime.combine(date.fromisoformat(value["date"]), time.min, tzinfo=TZ)


class CalendarBackend(ABC):
    """Minimal interface the planner needs."""

    @abstractmethod
    def ensure_planner_calendar(self) -> str:
        """Create or reuse the "Study Planner" calendar; return its id."""

    @abstractmethod
    def list_exams(self, now: datetime) -> list[Exam]:
        """Upcoming events whose title contains "Exam" on the main calendar."""

    @abstractmethod
    def busy_intervals(self, day: date) -> list[tuple[datetime, datetime]]:
        """Busy periods today across the user's calendars (free/busy)."""

    @abstractmethod
    def list_planner_events(self, calendar_id: str, day: date) -> list[dict]:
        """Planner-tagged events on the planner calendar for ``day``."""

    @abstractmethod
    def insert_event(self, calendar_id: str, body: dict) -> dict: ...

    @abstractmethod
    def delete_event(self, calendar_id: str, event_id: str) -> None: ...


# --------------------------------------------------------------------------
# Mock backend
# --------------------------------------------------------------------------
class MockCalendar(CalendarBackend):
    """In-memory calendar for tests, grading and the multi-day simulation.

    ``primary`` holds the user's "real" events (exams, lectures...). The
    planner calendar is created on demand. Optionally persisted to JSON.
    """

    def __init__(self, primary_events: list[dict] | None = None, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.calendars: dict[str, dict] = {
            "primary": {"summary": "primary", "events": list(primary_events or [])}
        }
        if self.path and self.path.exists():
            self.calendars = json.loads(self.path.read_text())

    def _save(self) -> None:
        if self.path:
            self.path.write_text(json.dumps(self.calendars, indent=2, default=str))

    def ensure_planner_calendar(self) -> str:
        for cid, cal in self.calendars.items():
            if cal["summary"] == PLANNER_CALENDAR:
                return cid
        cid = f"mock-{uuid.uuid4().hex[:8]}@group.calendar.local"
        self.calendars[cid] = {"summary": PLANNER_CALENDAR, "events": []}
        self._save()
        return cid

    def list_exams(self, now: datetime) -> list[Exam]:
        out = []
        for ev in self.calendars["primary"]["events"]:
            if "exam" in ev.get("summary", "").lower():
                when = _parse_dt(ev["start"])
                if when >= now:
                    out.append(Exam(ev["summary"], when))
        return sorted(out, key=lambda e: e.when)

    def busy_intervals(self, day: date):
        lo, hi = day_bounds(day)
        busy = []
        # The planner's own calendar is ignored: its events get replaced.
        for cal in self.calendars.values():
            if cal["summary"] == PLANNER_CALENDAR:
                continue
            for ev in cal["events"]:
                if "date" in ev.get("start", {}):  # all-day events don't block time
                    continue
                s, e = _parse_dt(ev["start"]), _parse_dt(ev["end"])
                if s < hi and e > lo:
                    busy.append((max(s, lo), min(e, hi)))
        return sorted(busy)

    def list_planner_events(self, calendar_id: str, day: date):
        lo, hi = day_bounds(day)
        return [
            ev
            for ev in self.calendars[calendar_id]["events"]
            if is_planner_event(ev) and lo <= _parse_dt(ev["start"]) < hi
        ]

    def insert_event(self, calendar_id: str, body: dict) -> dict:
        ev = dict(body, id=uuid.uuid4().hex)
        self.calendars[calendar_id]["events"].append(ev)
        self._save()
        return ev

    def delete_event(self, calendar_id: str, event_id: str) -> None:
        events = self.calendars[calendar_id]["events"]
        target = next((e for e in events if e.get("id") == event_id), None)
        if target is None:
            return
        if not is_planner_event(target):  # belt and braces
            raise PermissionError("refusing to delete an event the planner did not create")
        events.remove(target)
        self._save()

    # convenience for the simulation / notebook
    def planner_events(self) -> list[dict]:
        cid = self.ensure_planner_calendar()
        return list(self.calendars[cid]["events"])


# --------------------------------------------------------------------------
# Dry-run wrapper
# --------------------------------------------------------------------------
class DryRunCalendar(CalendarBackend):
    """Reads from ``inner`` but only prints the payloads of writes."""

    def __init__(self, inner: CalendarBackend, out=print):
        self.inner = inner
        self.out = out
        self.calls: list[tuple[str, dict]] = []

    def _log(self, method: str, payload: dict) -> None:
        self.calls.append((method, payload))
        self.out(f"[dry-run] {method}\n{json.dumps(payload, indent=2, default=str)}")

    def ensure_planner_calendar(self) -> str:
        finder = getattr(self.inner, "find_planner_calendar", None)
        if finder is not None:
            cid = finder()
            if cid:
                return cid
        elif isinstance(self.inner, MockCalendar):
            return self.inner.ensure_planner_calendar()
        self._log("calendars.insert", {"summary": PLANNER_CALENDAR, "timeZone": str(TZ)})
        return "dry-run-planner-calendar"

    def list_exams(self, now):
        return self.inner.list_exams(now)

    def busy_intervals(self, day):
        return self.inner.busy_intervals(day)

    def list_planner_events(self, calendar_id, day):
        if calendar_id == "dry-run-planner-calendar":
            return []
        return self.inner.list_planner_events(calendar_id, day)

    def insert_event(self, calendar_id, body):
        self._log("events.insert", {"calendarId": calendar_id, "body": body})
        return dict(body, id="dry-run")

    def delete_event(self, calendar_id, event_id):
        self._log("events.delete", {"calendarId": calendar_id, "eventId": event_id})


# --------------------------------------------------------------------------
# Google backend
# --------------------------------------------------------------------------
class GoogleCalendar(CalendarBackend):
    """Google Calendar API v3 backend (OAuth desktop flow).

    Needs ``credentials.json`` from Google Cloud Console (OAuth client of type
    "Desktop app"). The token is cached in ``token.json``. Both files are
    git-ignored.
    """

    def __init__(self, credentials_path="credentials.json", token_path="token.json"):
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build

        creds = None
        if Path(token_path).exists():
            creds = Credentials.from_authorized_user_file(token_path, SCOPES)
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                flow = InstalledAppFlow.from_client_secrets_file(credentials_path, SCOPES)
                creds = flow.run_local_server(port=0)
            Path(token_path).write_text(creds.to_json())
        self.service = build("calendar", "v3", credentials=creds)

    def find_planner_calendar(self) -> str | None:
        page = None
        while True:
            resp = self.service.calendarList().list(pageToken=page).execute()
            for cal in resp.get("items", []):
                if cal.get("summary") == PLANNER_CALENDAR:
                    return cal["id"]
            page = resp.get("nextPageToken")
            if not page:
                return None

    def ensure_planner_calendar(self) -> str:
        cid = self.find_planner_calendar()
        if cid:
            return cid
        cal = (
            self.service.calendars()
            .insert(body={"summary": PLANNER_CALENDAR, "timeZone": str(TZ)})
            .execute()
        )
        return cal["id"]

    def list_exams(self, now):
        resp = (
            self.service.events()
            .list(
                calendarId="primary",
                timeMin=now.isoformat(),
                q="Exam",
                singleEvents=True,
                orderBy="startTime",
                maxResults=50,
            )
            .execute()
        )
        return [
            Exam(ev["summary"], _parse_dt(ev["start"]))
            for ev in resp.get("items", [])
            if "exam" in ev.get("summary", "").lower()
        ]

    def busy_intervals(self, day):
        lo, hi = day_bounds(day)
        # Only the main calendar: the planner's own events get replaced anyway.
        ids = [{"id": "primary"}]
        resp = (
            self.service.freebusy()
            .query(
                body={
                    "timeMin": lo.isoformat(),
                    "timeMax": hi.isoformat(),
                    "timeZone": str(TZ),
                    "items": ids,
                }
            )
            .execute()
        )
        busy = []
        for cal in resp.get("calendars", {}).values():
            for b in cal.get("busy", []):
                busy.append((_parse_dt({"dateTime": b["start"]}), _parse_dt({"dateTime": b["end"]})))
        return sorted(busy)

    def list_planner_events(self, calendar_id, day):
        lo, hi = day_bounds(day)
        resp = (
            self.service.events()
            .list(
                calendarId=calendar_id,
                timeMin=lo.isoformat(),
                timeMax=hi.isoformat(),
                privateExtendedProperty="planner=bayes",
                singleEvents=True,
            )
            .execute()
        )
        return [ev for ev in resp.get("items", []) if is_planner_event(ev)]

    def insert_event(self, calendar_id, body):
        return self.service.events().insert(calendarId=calendar_id, body=body).execute()

    def delete_event(self, calendar_id, event_id):
        self.service.events().delete(calendarId=calendar_id, eventId=event_id).execute()


# --------------------------------------------------------------------------
# Free time and event writing
# --------------------------------------------------------------------------
def free_gaps(
    busy: list[tuple[datetime, datetime]],
    day: date,
    start: time = DAY_START,
    end: time = DAY_END,
    not_before: datetime | None = None,
) -> list[tuple[datetime, datetime]]:
    """Free intervals inside the study window, after merging busy periods."""
    lo = datetime.combine(day, start, tzinfo=TZ)
    hi = datetime.combine(day, end, tzinfo=TZ)
    if not_before is not None and not_before > lo:
        lo = not_before
    gaps, cursor = [], lo
    for s, e in sorted(busy):
        if e <= cursor:
            continue
        if s > cursor:
            gaps.append((cursor, min(s, hi)))
        cursor = max(cursor, e)
        if cursor >= hi:
            break
    if cursor < hi:
        gaps.append((cursor, hi))
    return [(s, e) for s, e in gaps if e > s]


def hours(gap) -> float:
    return (gap[1] - gap[0]).total_seconds() / 3600


def event_title(action: str, weakest: str | None = None, p_weakest: float | None = None) -> str:
    if action == "Intense5h":
        return "Intense review: all concepts (mandatory)"
    if action == "Targeted2h":
        return f"Focus: Concept {weakest} (P(mastery) = {p_weakest:.2f})"
    if action == "Light1h":
        return "Light review"
    return "Rest day"


def plan_blocks(action: str, gaps, allow_split: bool = False):
    """Pick concrete time blocks for ``action`` from today's free gaps.

    Returns a list of (start, end) tuples, [] for Rest, or None if infeasible.
    """
    need = {"Intense5h": 5.0, "Targeted2h": 2.0, "Light1h": 1.0, "Rest": 0.0}[action]
    if need == 0:
        return []
    for g in gaps:
        if hours(g) >= need:
            return [(g[0], g[0] + timedelta(hours=need))]
    if action == "Intense5h" and allow_split:
        halves = [g for g in gaps if hours(g) >= need / 2][:2]
        if len(halves) == 2:
            return [(g[0], g[0] + timedelta(hours=need / 2)) for g in halves]
    return None


def write_plan(
    backend: CalendarBackend,
    day: date,
    action: str,
    blocks: list,
    title: str,
    run_id: str | None = None,
    description: str = "",
) -> list[dict]:
    """Replace today's planner-tagged events with the new plan (idempotent)."""
    run_id = run_id or uuid.uuid4().hex[:12]
    cid = backend.ensure_planner_calendar()
    for ev in backend.list_planner_events(cid, day):
        backend.delete_event(cid, ev["id"])

    tag = {"private": dict(PLANNER_TAG, run_id=run_id, action=action)}
    created = []
    if action == "Rest":
        body = {
            "summary": title,
            "description": description,
            "start": {"date": day.isoformat()},
            "end": {"date": (day + timedelta(days=1)).isoformat()},
            "transparency": "transparent",
            "extendedProperties": tag,
        }
        created.append(backend.insert_event(cid, body))
        return created

    for i, (s, e) in enumerate(blocks):
        suffix = f" (part {i + 1}/{len(blocks)})" if len(blocks) > 1 else ""
        body = {
            "summary": title + suffix,
            "description": description,
            "start": {"dateTime": s.isoformat(), "timeZone": str(TZ)},
            "end": {"dateTime": e.isoformat(), "timeZone": str(TZ)},
            "extendedProperties": tag,
        }
        created.append(backend.insert_event(cid, body))
    return created
