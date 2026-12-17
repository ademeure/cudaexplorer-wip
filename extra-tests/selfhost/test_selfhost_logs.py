"""How long a self-hosted studio keeps what names a person after their delete (studio/cloud/docs/PERSON_DATA.md): a log
line names a person by their id at most, and it lives LOG_KEEP_DAYS + 1 days at most, in the supervisor's logs, the
door's record and the serve's call log alike; no rollback snapshot carries the call log; and the account page says
how long."""
import calendar
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent

import frontdoor                                      # noqa: E402
import installer                                      # noqa: E402
import kernelgod                                      # noqa: E402
from person_traces import traces                      # noqa: E402
from rsi_core import calllog                          # noqa: E402

PID = "pqqqqqqqqqqqq"
DAY = 86400


def test_every_log_that_names_a_person_lets_go_of_them_within_the_page_s_days(tmp_path, monkeypatch):
    logs, calls = tmp_path / "logs", tmp_path / "work/.calllog"
    logs.mkdir()
    day0 = calendar.timegm((2026, 11, 1, 12, 0, 0))
    # the door's record goes to its own log once the supervisor names it, never to the journal
    monkeypatch.setattr(frontdoor, "AUDIT_FILE", logs / "door.log")
    frontdoor.audit(f"guest-{PID} deleted their account")
    (logs / "serve.log").write_text(f"[people] {PID}'s serve stopped\n")
    calllog.append(str(calls), {"time": "2026-11-01T12:00:00Z", "op": "state", "actor": f"human:guest-{PID}"})
    assert len(traces([logs, calls], PID)) == 3
    for day in range(0, kernelgod.LOG_KEEP_DAYS + 2):
        kernelgod.rotate_logs(logs, day0 + day * DAY, [calls])
        kernelgod.rotate_logs(logs, day0 + day * DAY + 60, [calls])    # twice a day changes nothing more
        if day == 0:
            assert (logs / "serve.log").stat().st_size == 0 and (logs / "serve.log.20261101").exists()
            assert os.stat(logs / "door.log.20261101").st_mode & 0o777 == 0o600
        if day < kernelgod.LOG_KEEP_DAYS:
            assert traces([logs], PID), day                     # still there, for a while
    assert traces([logs, calls], PID) == []
    # the days the page gives are the ones the code keeps
    assert calllog.KEEP_DAYS == kernelgod.LOG_KEEP_DAYS
    assert f"for {kernelgod.LOG_KEEP_DAYS + 1} days at most" in frontdoor.ACCOUNT_HTML


def test_a_link_at_a_logs_name_is_never_followed_or_emptied(tmp_path):
    logs, elsewhere = tmp_path / "logs", tmp_path / "elsewhere.log"
    logs.mkdir()
    elsewhere.write_text("not a log of the studio's\n")
    (logs / "serve.log").symlink_to(elsewhere)
    kernelgod.rotate_logs(logs, calendar.timegm((2026, 11, 1, 12, 0, 0)))
    assert elsewhere.read_text() == "not a log of the studio's\n" and sorted(os.listdir(logs)) == ["serve.log"]


@pytest.mark.linux
def test_a_rollback_snapshot_carries_neither_people_nor_the_call_log(tmp_path):
    store = tmp_path / "kscope"
    for rel in ("data/k.json", "work/state.json", "work/.calllog/calls.jsonl", f"people/{PID}/data/k.json"):
        (store / rel).parent.mkdir(parents=True, exist_ok=True)
        (store / rel).write_text(f"guest-{PID}" if "calllog" in rel or "people" in rel else "{}")
    installer.copy_tree(store, tmp_path / "snap", exclude={"people", "work/.calllog"})
    assert sorted(str(p.relative_to(tmp_path / "snap")) for p in (tmp_path / "snap").rglob("*")) == \
        ["data", "data/k.json", "work", "work/state.json"]
    assert traces([tmp_path / "snap"], PID) == []


def test_the_supervisor_ages_out_every_copy_of_the_call_log_a_rollback_keeps(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    kg = tmp_path / "kg"
    for rel in ("data/kscope/work/.calllog", "snapshots/r1/kscope/work/.calllog",
                "data/kscope.before-rollback-20261101T000000/work/.calllog"):
        (kg / rel).mkdir(parents=True)
    sup = kernelgod.Supervisor.__new__(kernelgod.Supervisor)
    sup.data = kg / "data/kscope"
    assert [str(p.relative_to(kg)) for p in sup.call_logs()] == [
        "data/kscope/work/.calllog", "snapshots/r1/kscope/work/.calllog",
        "data/kscope.before-rollback-20261101T000000/work/.calllog"]


def test_rotation_leaves_alone_a_log_linked_elsewhere_or_a_fifo(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    other = tmp_path / "other.txt"
    other.write_text("someone else's\n")
    os.link(other, logs / "serve.log")                         # a hard link: emptying it would empty the other
    os.mkfifo(logs / "kbox.log")                               # a FIFO with no reader: never blocks the supervisor
    kernelgod.rotate_logs(logs, calendar.timegm((2026, 11, 1, 12, 0, 0)))
    assert other.read_text() == "someone else's\n" and sorted(os.listdir(logs)) == ["kbox.log", "serve.log"]


def test_a_log_linked_elsewhere_during_its_copy_is_never_emptied(tmp_path, monkeypatch):
    logs, other = tmp_path / "logs", tmp_path / "other.log"
    logs.mkdir()
    (logs / "serve.log").write_text("a line\n")
    copy = kernelgod.shutil.copyfileobj
    def link_during_copy(src, dst):
        copy(src, dst)
        os.link(logs / "serve.log", other)
    monkeypatch.setattr(kernelgod.shutil, "copyfileobj", link_during_copy)
    kernelgod.rotate_logs(logs, calendar.timegm((2026, 11, 1, 12, 0, 0)))
    assert other.read_text() == "a line\n"


def test_no_backup_outlives_14_days_with_one_sweep_a_day(tmp_path):
    made = calendar.timegm((2026, 11, 1, 12, 0, 0))
    (tmp_path / "config-backup-20261101T120000Z").mkdir()
    for day in range(2, 20):
        sweep = calendar.timegm((2026, 11, day, 0, 0, 30))
        kernelgod.prune_backups(tmp_path, sweep)
        if os.listdir(tmp_path):
            assert sweep + DAY - made <= kernelgod.LOG_KEEP_DAYS * DAY, day     # it is gone before the next sweep
    assert os.listdir(tmp_path) == []


def test_release_backups_go_once_14_days_old_release_or_not(tmp_path):
    now = calendar.timegm((2026, 11, 20, 12, 0, 0))
    for name in ("store-backup-20261101T000000Z", "config-backup-20261101T000000Z", "store-backup-20261110T000000Z",
                 "store-backup-notadate", "my-store-backup-20261101T000000Z"):
        (tmp_path / name).mkdir()
    (tmp_path / "config-backup-20261102T000000Z").symlink_to(tmp_path / "store-backup-20261110T000000Z")
    kernelgod.prune_backups(tmp_path, now)
    assert sorted(os.listdir(tmp_path)) == ["config-backup-20261102T000000Z", "my-store-backup-20261101T000000Z",
                                            "store-backup-20261110T000000Z", "store-backup-notadate"]


@pytest.mark.linux
def test_a_snapshot_copies_a_linked_directory_as_a_link(tmp_path):
    store, outside = tmp_path / "kscope", tmp_path / "outside"
    (outside / ".calllog").mkdir(parents=True)
    (outside / ".calllog/calls.jsonl").write_text("x")
    store.mkdir()
    (store / "work").symlink_to(outside)
    installer.copy_tree(store, tmp_path / "snap", exclude={"people", "work/.calllog"})
    assert (tmp_path / "snap/work").is_symlink()


def test_a_fifo_at_the_doors_log_never_holds_a_sign_in(tmp_path, monkeypatch):
    os.mkfifo(tmp_path / "door.log")
    monkeypatch.setattr(frontdoor, "AUDIT_FILE", tmp_path / "door.log")
    frontdoor.audit("a sign-in")                               # returns at once, the line lost
