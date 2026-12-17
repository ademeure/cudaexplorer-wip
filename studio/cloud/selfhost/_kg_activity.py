"""What a personal studio does now and did lately, and how long people waited, read from the studio's private files.

`cudaexplorer activity` prints one JSON document, which activity_page.py fetches over ssh and draws as a local page;
`cudaexplorer people --activity` prints the finished operations as a table, and `cudaexplorer people --load` reads the front's
counters here. The files are this user's alone (mode 600, outside every person's serve's view), and no door route
answers what they hold, with the owner token or without it.

Only counts, times and words from fixed lists leave this module: each reader keeps the fields it knows and checks them
one by one, so a person's id, a name, an address or a kernel that a file held would not come out."""
from __future__ import annotations

import argparse
import json
import os
import re
import stat
import sys
import time
from pathlib import Path

from _kg_common import LOAD_KINDS, _kg

SCHEMA = "kernelgod-activity@1"
HOURS, HOURS_MAX = 24, 30 * 24          # the history printed, and the most the log keeps (activity_log.KEEP_DAYS)
OPERATIONS_MAX = 5000                   # the newest operations printed
MINUTE = "%Y-%m-%dT%H:%MZ"              # the form of a line's ``at``

# KernelScope's serve/activity_log.py FILE_RE, DAY_MAX_BYTES, KINDS, OUTCOMES, LIVE_FILE, STATES and ACTIVE_MINUTES and
# serve/people.py TALLY_FILE, restated because importing them would bring in the serve; tests/test_kg_activity.py holds
# them equal.
DAY_FILE = re.compile(r"\.activity-(\d{4}-\d{2}-\d{2})\.jsonl")
DAY_MAX_BYTES = 4 << 20
OPERATION_KINDS = frozenset({"run", "time", "ncu", "ktime", "trace", "sass_trace", "compare", "sweep", "build_run",
                             "patch_run", "climb", "compileiq", "other", "compile", "visitor_compile", "work"})
OUTCOMES = frozenset({"ok", "failed", "refused", "cancelled", "unknown"})
LIVE_FILE = ".activity-now.json"
STATES = frozenset({"room", "workspace", "working", "gpu_queue", "gpu_call", "gpu"})
ACTIVE_MINUTES = (5, 60)
LIVE_STALE_S = 180                      # the front writes it every minute at least (activity_log.LIVE_QUIET_S)
TALLY_FILE = ".front-tally.json"
REQUEST_REFUSALS = ("too_fast", "person_hour_budget")       # people_http.REQUEST_REFUSAL_CODES
FRONT_QUIET_S = 300                     # the front writes its counters each minute (people.TALLY_EVERY_S)

SPANS = ("start_s", "gpu_start_s", "gpu_end_s", "end_s", "gpu_s", "queue_s")
COLUMNS = ("at", "kind", "start_s", "gpu_start_s", "gpu_end_s", "end_s", "cpu_s", "gpu_s", "queue_s",
           "others_ahead", "others_behind", "outcome")
ROOM_STATES = ("seated", "turn", "waiting", "away")         # door_room.py's four states of a person


def people_dir() -> Path:
    return _kg().home() / "data" / "kscope" / "people"


def _read(path: Path, limit: int) -> bytes:
    """A regular file's bytes, never through a link and never a pipe that would wait for a writer. -> OSError for
    anything else, and for a file over ``limit``."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    with os.fdopen(fd, "rb") as f:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f"{path.name} is not a regular file")
        data = f.read(limit + 1)
    if len(data) > limit:
        raise OSError(f"{path.name} is over {limit} bytes")
    return data


def _number(value, least=-1e15, most=1e15):
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and least <= value < most
    return value if ok else None


def _period(doc) -> "dict | None":
    """One period of the front's counters: its known counts and times alone, by known kind."""
    if not isinstance(doc, dict):
        return None

    def by_name(key, names):
        value = doc.get(key) if isinstance(doc.get(key), dict) else {}
        return {name: value[name] for name in names if _number(value.get(name)) is not None}
    return {**{key: _number(doc.get(key)) for key in ("since", "until", "shown", "mark_p50", "mark_max")},
            **{key: by_name(key, LOAD_KINDS) for key in ("lets", "waited", "refused", "wait_p50_s", "wait_p95_s")},
            "requests_refused": by_name("requests_refused", REQUEST_REFUSALS)}


def front_counters() -> "tuple[dict | None, str | None]":
    """``({"current", "previous"}, None)``: the front's counters since it started and the ones of the front before it
    (people.py:PersonalFront._write_tally), or ``(None, why)`` when the file says nothing that can be read."""
    try:
        doc = json.loads(_read(people_dir() / TALLY_FILE, 1 << 16))
    except FileNotFoundError:
        return None, "the front has written none yet"
    except OSError:
        return None, "the file cannot be read"
    except (ValueError, RecursionError):
        return None, "the file is not JSON"
    current = _period(doc)
    if current is None or current["since"] is None or current["until"] is None:
        return None, "the file is not a front's"
    return {"current": current, "previous": _period(doc.get("previous"))}, None


def _known(doc, spans) -> "dict | None":
    """An operation's minute, kind, ``spans`` and counts of others, or None for what is no operation."""
    if not isinstance(doc, dict):
        return None
    at = doc.get("at")
    if not (isinstance(at, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}Z", at, re.ASCII)):
        return None
    time.strptime(at, MINUTE)                   # ValueError for a minute no calendar has
    kind = doc.get("kind")
    out = {"at": at, "kind": kind if isinstance(kind, str) and kind in OPERATION_KINDS else "other",
           **{key: _number(doc.get(key), 0, 1e9) for key in (*spans, "others_ahead", "others_behind")}}
    return {key: value for key, value in out.items() if value is not None}


def _operation(doc) -> "dict | None":
    """One line of the activity log, its known fields alone, or None for a line that is none."""
    out = _known(doc, (*SPANS, "cpu_s"))
    if out is not None:
        outcome = doc.get("outcome")
        out["outcome"] = outcome if isinstance(outcome, str) and outcome in OUTCOMES else "unknown"
    return out


def operations(hours: float, most: int = OPERATIONS_MAX) -> "tuple[list, bool]":
    """The newest ``most`` operations submitted in the last ``hours``, oldest first, and whether the studio may have
    had others in that time: more than ``most``, a day whose file was full, or one that cannot be read."""
    now = _kg().time.time()
    first, last = (_kg().time.strftime(MINUTE, _kg().time.gmtime(t)) for t in (now - hours * 3600, now))
    try:
        days = sorted((m.group(1), name) for name in os.listdir(people_dir())
                      if (m := DAY_FILE.fullmatch(name)) and m.group(1) >= first[:10])
    except OSError:
        return [], True
    found: list = []
    incomplete = False
    for _day, name in reversed(days):
        if len(found) >= most:
            incomplete = True
            break
        try:
            data = _read(people_dir() / name, DAY_MAX_BYTES)
        except OSError:
            incomplete = True
            continue
        incomplete = incomplete or len(data) > DAY_MAX_BYTES - 1024          # no room for another line
        for line in data.splitlines():
            try:
                row = _operation(json.loads(line))
            except (ValueError, RecursionError):        # a line the front is writing now, or a cut one
                continue
            if row is not None and first <= row["at"] <= last:
                found.append(row)
    found.sort(key=lambda row: row["at"])
    return found[-most:], incomplete or len(found) > most


def _person(doc) -> "int | None":
    """The random number the front gave an operation's person until the next UTC midnight or restart."""
    number = doc.get("person") if isinstance(doc, dict) else None
    return number if type(number) is int and 0 < number < 10 ** 9 else None


def _under_way(doc) -> "dict | None":
    """One operation under way, its known fields alone, or None for what is none."""
    out = _known(doc, ("for_s", "state_s"))
    if out is None or not (isinstance(doc.get("state"), str) and doc["state"] in STATES):
        return None
    return {**out, "state": doc["state"]}


def running() -> "tuple[dict | None, list, str | None]":
    """``(now, recent, None)`` from the front's live file (activity_log.py): when it was written and since when it
    counts, how many people and networks were active, and the operations under way; and the day's newest lines that
    carry a person's number, as (line, what it adds to the line). ``(None, [], why)`` when it says nothing of now, as
    after a midnight, when its numbers are the day's before."""
    try:
        doc = json.loads(_read(people_dir() / LIVE_FILE, 4 << 20))
    except FileNotFoundError:
        return None, [], "the front has written none yet"
    except OSError:
        return None, [], "the file cannot be read"
    except (ValueError, RecursionError):
        return None, [], "the file is not JSON"
    at, since = (_number(doc.get(key), 0, 1e11) for key in ("at", "since")) if isinstance(doc, dict) else (None, None)
    if at is None or since is None:
        return None, [], "the file is not a front's"
    now = _kg().time.time()
    if abs(now - at) > LIVE_STALE_S or _kg().utc(now)[:10] != _kg().utc(at)[:10]:
        return None, [], f"the front last wrote it at {_kg().utc(at)}"

    def rows(key, read):
        out = []
        for row in doc.get(key) if isinstance(doc.get(key), list) else ():
            try:
                known = read(row)
            except ValueError:
                continue
            if known is not None:
                added = {"person": _person(row), "room_s": _number(row.get("room_s"), 0, 1e9)}
                out.append((known, {name: value for name, value in added.items() if value is not None}))
        return out

    def count(key):
        counts = doc.get(key) if isinstance(doc.get(key), dict) else {}
        return {str(m): _number(counts.get(str(m)), 0, 1e9) for m in ACTIVE_MINUTES}
    return {"at": _kg().utc(at), "since": _kg().utc(since), "people": count("people"), "networks": count("networks"),
            "operations": [{**row, **added} for row, added in rows("operations", _under_way)]}, \
        [(row, added) for row, added in rows("recent", _operation) if "person" in added], None


def _numbered(rows: list, recent: list) -> list:
    """The log's ``rows``, each with its person's number and its wait for room where ``recent`` holds the same line. The
    log itself holds neither, and two equal lines look alike to the reader whichever takes which."""
    added: dict = {}
    for line, more in recent:
        added.setdefault(json.dumps(line, sort_keys=True), []).append(more)
    out = []
    for row in rows:
        left = added.get(json.dumps(row, sort_keys=True))
        out.append({**row, **left.pop()} if left else row)
    return out


def seats(cfg: dict) -> "tuple[dict | None, str | None]":
    """How many people hold a seat, have a seat kept for them, wait in line and were moved away, of how many seats:
    counts of the lists in the door's room.json, never the ids they hold. ``(None, why)`` when there are none."""
    import frontdoor
    places = cfg.get("seats", frontdoor.SEATS)
    if not isinstance(places, int) or isinstance(places, bool) or not 0 < places < 10 ** 6:
        return None, "this studio has no seats"
    try:
        doc = json.loads(_read(_kg().home() / "door" / "room.json", 4 << 20))
    except FileNotFoundError:
        return None, "nobody has taken one yet"
    except (OSError, ValueError, RecursionError):
        doc = None
    if not isinstance(doc, dict) or not all(isinstance(doc.get(state), list) for state in ROOM_STATES):
        return None, "the door's file cannot be read"
    return {"seats": places, **{state: len(doc[state]) for state in ROOM_STATES}}, None


def _keeps_a_log() -> bool:
    """Whether this user's studio keeps an activity log, saying on stderr why when it does not."""
    cfg = _kg().settings()
    if not cfg:
        why = f"no install.json in {_kg().config_dir()}: run this as the studio's own user"
    elif not _kg().runs_personal(cfg):
        why = "this studio keeps no activity log, because it has no workspace per person"
    else:
        return True
    print(f"cudaexplorer: {why}", file=sys.stderr)
    return False


def cmd_activity(a) -> int:
    """One JSON document for the owner's page (activity_page.py). It asks no port, writes nothing and names nobody."""
    if not _keeps_a_log():
        return 1
    rows, incomplete = operations(a.hours)
    front, front_unread = front_counters()
    now, recent, now_unread = running()
    room, no_seats = seats(_kg().settings())
    print(json.dumps({
        "schema": SCHEMA, "at": _kg().utc(_kg().time.time()), "hours": a.hours,
        "now": now, "now_unread": now_unread,
        "seats": room, "no_seats": no_seats, "front": front, "front_unread": front_unread,
        # the CPU seconds stay in the log: the reply names an operation's kind, times, queue and state
        "operations": [{key: value for key, value in row.items() if key != "cpu_s"} for row in _numbered(rows, recent)],
        "operations_incomplete": incomplete}, separators=(",", ":")))
    return 0


def activity_hours(text: str) -> int:
    """`cudaexplorer activity --hours N`, from 1 to HOURS_MAX."""
    if not text.isascii() or not text.isdigit() or not 1 <= int(text) <= HOURS_MAX:
        raise argparse.ArgumentTypeError(f"a whole number of hours from 1 to {HOURS_MAX}")
    return int(text)


def _median(values) -> str:
    values = sorted(value for value in values if value is not None)
    return str(round(values[len(values) // 2], 2)) if values else "-"


def people_activity() -> int:
    """Print the activity log's newest operations as a table, one line each, naming nobody, oldest first, with their
    times in seconds after the minute in ``at``, then each kind's medians."""
    if not _keeps_a_log():
        return 1
    rows, incomplete = operations(HOURS_MAX)
    print("  ".join(COLUMNS))
    for row in rows:
        print("  ".join(str(row.get(column, "-")) for column in COLUMNS))
    for kind in sorted({row["kind"] for row in rows}):
        of_kind = [row for row in rows if row["kind"] == kind]
        print(f"{kind}: {len(of_kind)} operations; median seconds from submission to the GPU "
              f"{_median([row.get('gpu_start_s') for row in of_kind])}, on the GPU "
              f"{_median([row.get('gpu_s') for row in of_kind])}, to the end "
              f"{_median([row.get('end_s') for row in of_kind])}")
    if incomplete:
        print("cudaexplorer: some operations are not here: there were more than fit, or a day's file was full or not "
              "readable", file=sys.stderr)
    return 0
