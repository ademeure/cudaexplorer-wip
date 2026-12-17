"""The pristine-pair waiver's row reading for tests, recorded from the real one: the cpu tier has no
scheduler bundle, so the waiver's tests read the real answers for exactly their rows from a JSON
fixture per unit. A missing row raises FixtureMiss, a BaseException the waiver's own
``except Exception`` cannot swallow, and fails its test even when caught (``track``).
ROW_RW_RECORD=1 (with the bundle) records into the fixture, ROW_RW_RECORD_TO=<file> elsewhere;
each unit's corpus test (``check_unit``) requires the same rows and answers."""
from __future__ import annotations

import atexit
import contextlib
import json
import os
import subprocess
import sys
import threading
from typing import Callable, Dict, List, Optional

FORMAT = "row-rw-fixture@1"
_LOCK = threading.Lock()
_DOCS: Dict[str, dict] = {}
_DIRTY: set = set()
#: every (fixture, arch, row) asked that the fixture lacks, this process
MISSES: List[tuple] = []
#: misses ever recorded, and how many a test report has already accounted
#: for (``track``): monotonic, so a test that trims MISSES cannot hide one
_COUNT = 0
_CHECKED = 0


class FixtureMiss(BaseException):
    """A row the recorded reading lacks: a test defect (re-record), never a row the waiver may
    refuse as unread."""


def _record_target(path: str) -> Optional[str]:
    to = os.environ.get("ROW_RW_RECORD_TO", "").strip()
    if to:
        return to
    if os.environ.get("ROW_RW_RECORD", "").strip() == "1":
        return path
    return None


def recording() -> bool:
    return bool(os.environ.get("ROW_RW_RECORD_TO", "").strip()
                or os.environ.get("ROW_RW_RECORD", "").strip() == "1")


def _load(path: str, missing_ok: bool) -> dict:
    try:
        with open(path) as f:
            doc = json.load(f)
    except FileNotFoundError:
        if not missing_ok:
            raise
        doc = {"format": FORMAT, "arches": {}}
    if doc.get("format") != FORMAT:
        raise ValueError("%s is not a %s fixture" % (path, FORMAT))
    return doc


def _doc(path: str, missing_ok: bool = False) -> dict:
    with _LOCK:
        doc = _DOCS.get(path)
        if doc is None:
            doc = _DOCS[path] = _load(path, missing_ok)
        return doc


def _flush():
    with _LOCK:
        for path in sorted(_DIRTY):
            doc = _DOCS[path]
            doc["arches"] = {a: dict(sorted(r.items())) for a, r in sorted(doc["arches"].items())}
            with open(path, "w") as f:
                json.dump(doc, f, indent=0)
                f.write("\n")
        _DIRTY.clear()


atexit.register(_flush)


def _encode(got) -> Optional[list]:
    return None if got is None else [sorted(got[0]), sorted(got[1])]


def reader(path: str, arch: str, live: Optional[Callable[[str], Callable]] = None,
           record: Optional[bool] = None):
    """``text -> (reads, writes) | None`` for ``arch`` from the fixture at ``path``; recording
    (module docstring), from ``live(arch)``."""
    target = None if record is False else _record_target(path)
    if target is not None:
        if live is None:
            raise RuntimeError("recording needs the live reading")
        doc = _doc(target, missing_ok=True)
        real = live(arch)

        def read(text):
            got = real(text)
            with _LOCK:
                doc["arches"].setdefault(arch, {})[text] = _encode(got)
                _DIRTY.add(target)
            return got
        return read
    rows = _doc(path)["arches"].get(arch, {})

    def read(text):
        if text not in rows:
            global _COUNT
            with _LOCK:
                MISSES.append((os.path.basename(path), arch, text))
                _COUNT += 1
            raise FixtureMiss("row %r (%s) is not in %s: re-record it (ROW_RW_RECORD=1 "
                              "with the scheduler bundle)" % (text, arch, path))
        v = rows[text]
        return None if v is None else (frozenset(v[0]), frozenset(v[1]))
    return read


def track(report) -> None:
    """For a unit conftest's ``pytest_runtest_makereport`` wrapper: a miss recorded since the last
    report fails THIS report (setup, call or teardown) even when the test caught the
    FixtureMiss."""
    global _CHECKED
    with _LOCK:
        new = MISSES[len(MISSES) - (_COUNT - _CHECKED):] if _COUNT > _CHECKED else []
        missed = _COUNT - _CHECKED
        _CHECKED = _COUNT
    if missed and hasattr(report, "wasxfail"):
        # an xfail must not absorb a miss: pytest leaves a report that
        # carries wasxfail out of session.testsfailed
        del report.wasxfail
        report.outcome = "passed"
    if missed and report.outcome != "failed":
        report.outcome = "failed"
        report.longrepr = ("row_rw_fixture: %d row(s) missing from the recorded reading "
                           "(re-record with ROW_RW_RECORD=1 and the scheduler bundle): %r"
                           % (missed, new[:3]))


@contextlib.contextmanager
def expect_misses():
    """A test that provokes misses on purpose: they do not fail it."""
    global _CHECKED
    yield
    with _LOCK:
        _CHECKED = _COUNT


def session_failed(session) -> None:
    """For a unit conftest's ``pytest_sessionfinish``: a miss anywhere in the session (even one
    some code swallowed) fails it."""
    if MISSES:
        sys.stderr.write("row_rw_fixture: %d row(s) missing from the recorded "
                         "reading, e.g. %r: re-record (ROW_RW_RECORD=1)\n"
                         % (len(MISSES), MISSES[0]))
        session.exitstatus = 1


def check_unit(path: str, cwd: str, tests: List[str], env_extra: Dict[str, str],
               scratch: str) -> List[str]:
    """Re-run ``tests`` (the unit's waiver tests, cpu selection) recording the live reading into
    ``scratch``; return why the fixture at ``path`` differs (rows it lacks, rows no test asks,
    answers that changed)."""
    env = dict(os.environ, ROW_RW_RECORD_TO=scratch, **env_extra)
    env.pop("ROW_RW_RECORD", None)
    if os.path.exists(scratch):
        os.unlink(scratch)
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                          "-m", "not corpus", *tests], cwd=cwd, env=env,
                         capture_output=True, text=True, timeout=1800)
    if run.returncode != 0:
        return ["the recording run failed: %s" % (run.stdout[-1500:] + run.stderr[-500:])]
    want = _load(scratch, missing_ok=False)["arches"]
    have = _load(path, missing_ok=False)["arches"]
    out = []
    for arch in sorted(set(want) | set(have)):
        w, h = want.get(arch, {}), have.get(arch, {})
        out += ["%s: no recorded row %r" % (arch, t) for t in sorted(set(w) - set(h))]
        out += ["%s: recorded row %r no test asks" % (arch, t) for t in sorted(set(h) - set(w))]
        out += ["%s: %r reads %s live, %s recorded" % (arch, t, w[t], h[t])
                for t in sorted(set(w) & set(h)) if w[t] != h[t]]
    return out
