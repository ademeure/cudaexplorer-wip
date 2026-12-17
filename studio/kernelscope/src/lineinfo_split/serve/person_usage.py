"""The owner's access log: what each person has used of a shared studio, by person key (people.guest_id), kept by the
people front (people.py) in USAGE_FILE in the people directory, which only the front writes. The workspaces op
(people_ops.py) hands it to the front door, whose people listing `kernelgod people` prints beside each registered name.

For each person:

- ``builds``: their requests that reached their serve and were charged a build (person_budget.charge, as the hourly
  budget charges them: an op that may compile, so a build that its cache answers, or that its serve refuses, counts
  too);
- ``gpu_runs``: their requests that reached their serve and were charged a run on the shared GPU (the same charge,
  so a run that their serve refuses counts too, and a run on their own Modal GPU does not). As on the hourly budget, a
  build that arms an early run counts that run and leaves a credit for its collect, which then counts no run again
  (CREDIT_S), and a request whose run the hour stripped (person_budget.Ticket.strip) counts none;
- ``gpu_s``: the time those GPU-run requests took, from when the front let each through to their serve to the end of
  its reply, and for a run that its serve answered pending (the page sends its runs with a wait_s of 2 s), on until
  their serve has fewer such runs going than the log times (``wait`` and ``ended``: PersonalFront._time_runs asks the
  serve each second, run_pending.Registry.going). So a wait in the GPU's line, a build first and the result's way
  back count too. The serve names no run, so of two runs that overlap the one that ends first may end the other's
  time; the total is the same. A pending run of another kind going beside them (on their own Modal GPU) holds their
  time open until it ends too, and a run still going when the front stops is not counted past then;
- ``used_s``: time used, the sum of the pauses between their requests that move their activity clock
  (PersonalFront.backend, so never a poll), each counted whole up to ACTIVE_GAP_S and not at all past it, when they
  had gone away;
- ``first`` and ``last``: the wall times of their first and latest such request.

Nothing here limits anyone (the hourly budget does, person_budget.py). The counts begin when a front first kept them,
so a person's use before that is not in them. A forgotten person leaves the file at once (PersonalFront.forget), and
the switch away from personal workspaces removes it, as it removes the hourly budget's file (check_people_policy).
"""
from __future__ import annotations

import collections
import contextlib
import json
import threading
import time

USAGE_FILE = ".person-usage.json"
SCHEMA = "kscope-person-usage@1"
ACTIVE_GAP_S = 600.0        # a pause between two of a person's requests longer than this is time away, not use
SAVE_EVERY_S = 30.0         # the front's loop writes the file at most this often, and its close at once
FILE_MAX_BYTES = 4 << 20    # the largest file read back, about 37,000 people
COUNTS = ("builds", "gpu_runs", "gpu_s", "used_s")
CREDIT_S = 3600.0           # how long an armed early run's credit waits for its collect, as person_budget.HOUR_S
COUNT_MAX = 1e15            # a count or time past this in the file is no count (and float() of a huge int raises)


class UsageLog:
    """Every person's use, in memory, and in the file at ``path`` (None keeps it in memory only). ``wall`` is the
    clock the times are kept on."""

    def __init__(self, path, wall=time.time):
        self.path, self.wall = path, wall
        self._mu = threading.Lock()             # the rows, which every counted request takes for a moment
        self._write_mu = threading.Lock()       # one write of the file at a time, so an older one never lands last
        self._saved_at = float("-inf")          # when save() last looked (monotonic)
        self._written = None                    # the document the file holds, as far as this front knows
        self._people = self._load()
        # in memory only, by person: the monotonic times of the early runs their builds armed and counted, each spent
        # by one collect or dropped after CREDIT_S; and the times their serve answered a GPU run pending, each run's
        # time going on until their serve has fewer such runs going (ended)
        self._credits, self._waits = {}, {}
        # the people a delete forgot: a request of theirs still on its way counts nothing and puts no row back. Each
        # sign-up gets a new key (door_people.new_person_id), so a forgotten one never comes back
        self._gone = set()

    def _row(self, person, now):
        return self._people.setdefault(person, {**dict.fromkeys(COUNTS, 0), "first": now, "last": now})

    def seen(self, person):
        """A request of ``person``'s that moves their activity clock: their time used grows by the pause since their
        last one, when that pause was at most ACTIVE_GAP_S."""
        now = self.wall()
        with self._mu:
            if person in self._gone:
                return
            row = self._row(person, now)
            if 0 < now - row["last"] <= ACTIVE_GAP_S:
                row["used_s"] += now - row["last"]
            row["last"] = max(row["last"], now)

    def used(self, person, builds, gpu_runs, gpu_s, *, arms=False, collects=False):
        """A request of ``person``'s that reached their serve, charged ``builds`` and ``gpu_runs``, whose GPU runs took
        ``gpu_s`` seconds at the front. A build that ``arms`` an early run leaves a credit for its collect, and a
        collect (``collects``) that finds one counts its time but no run, which its build counted."""
        now = time.monotonic()
        with self._mu:
            if person in self._gone:
                return
            credits = self._credits.setdefault(person, collections.deque())
            while credits and now - credits[0] >= CREDIT_S:
                credits.popleft()
            if collects and gpu_runs and credits:
                credits.popleft()
                gpu_runs -= 1
            if arms and gpu_runs:
                credits.append(now)
            if not credits:
                del self._credits[person]
            row = self._row(person, self.wall())
            row["builds"] += builds
            row["gpu_runs"] += gpu_runs
            row["gpu_s"] += gpu_s

    def wait(self, person):
        """A GPU run of ``person``'s that their serve answered pending: its time goes on from now (ended)."""
        with self._mu:
            if person not in self._gone:
                self._waits.setdefault(person, []).append(time.monotonic())

    def waiting(self):
        """The people with a pending GPU run whose time goes on."""
        with self._mu:
            return list(self._waits)

    def ended(self, person, going):
        """Their serve has ``going`` runs answered pending still going (0 when it is stopped): the time of each timed
        run past that many ends now, oldest first. A person forgotten meanwhile gets no row back."""
        now = time.monotonic()
        with self._mu:
            times = self._waits.get(person, [])
            while len(times) > max(going, 0):
                start = times.pop(0)
                if person in self._people:
                    self._people[person]["gpu_s"] += now - start
            if not times:
                self._waits.pop(person, None)

    def forget(self, person):
        """Drop a deleted account's use, from the file too, at once, and count nothing of theirs from now."""
        with self._mu:
            self._gone.add(person)
            self._people.pop(person, None)
            self._credits.pop(person, None)
            self._waits.pop(person, None)
        self.save(now=True)

    def rows(self):
        """{person: their use}: counts, GPU seconds to a tenth, and the other times in whole seconds."""
        with self._mu:
            return {person: {"builds": int(row["builds"]), "gpu_runs": int(row["gpu_runs"]),
                             "gpu_s": round(row["gpu_s"], 1), "used_s": round(row["used_s"]),
                             "first": round(row["first"]), "last": round(row["last"])}
                    for person, row in self._people.items()}

    def save(self, now=False):
        """Write the rows to ``path`` when they differ from what it holds, at most each SAVE_EVERY_S unless ``now``,
        from the front's loop and at its close, never on a request's path. A write that fails is tried again next
        time and costs at most the use since the last one, at a restart."""
        if self.path is None:
            return
        with self._write_mu:
            if not now and time.monotonic() - self._saved_at < SAVE_EVERY_S:
                return
            self._saved_at = time.monotonic()
            document = {"schema": SCHEMA, "people": self.rows()}
            if document == self._written:
                return
            from rsi_core.io import atomic_write_json
            try:
                atomic_write_json(self.path, document, mode=0o600)
            except OSError:
                return
            self._written = document

    def _load(self):
        """The rows the file holds, read as the front reads any file in the people directory (a regular one of at
        most FILE_MAX_BYTES, never through a link), by valid person keys with a number for each count and time. A
        missing, unreadable or malformed file starts empty and never refuses the start."""
        if self.path is None:
            return {}
        from ..nofollow import read_regular
        from .people import person_dir_ok
        with contextlib.suppress(OSError, ValueError, RecursionError, OverflowError):
            document = json.loads(read_regular(self.path, max_bytes=FILE_MAX_BYTES))
            people = document.get("people") if isinstance(document, dict) and document.get("schema") == SCHEMA else {}
            return {person: {key: float(row[key]) for key in (*COUNTS, "first", "last")}
                    for person, row in (people.items() if isinstance(people, dict) else ())
                    if person_dir_ok(person) and isinstance(row, dict)
                    and all(_is_count(row.get(key)) for key in (*COUNTS, "first", "last"))}
        return {}


def charged(charge):
    """(builds, GPU runs) of a request's charge on the hourly budget (person_budget.charge), a charge of the rest of
    the hour (person_budget.REST_OF_HOUR, a trace of every kernel) as one."""
    from .person_budget import REST_OF_HOUR
    return tuple(1 if n is REST_OF_HOUR else int(n or 0) for n in (charge.get("builds"), charge.get("gpu_runs")))


def _is_count(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value < COUNT_MAX
