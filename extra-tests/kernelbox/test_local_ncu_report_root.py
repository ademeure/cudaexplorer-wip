from __future__ import annotations
from types import SimpleNamespace
from kernelbox import ncu_run
from kernelbox.mcp import app, settings


def test_the_worker_stages_under_its_file_root_when_the_payload_names_none(monkeypatch):
    monkeypatch.setenv("KBOX_ONE_OFF_FILE_ROOT", "/srv/tasks")
    opts = ncu_run._parse_report_options({"return_report": True, "report_sink": "volume"})
    assert opts["report_volume_root"] == "/srv/tasks"

    assert ncu_run._parse_report_options(
        {"return_report": True, "report_sink": "volume",
         "report_volume_root": "/x"})["report_volume_root"] == "/x"
    monkeypatch.delenv("KBOX_ONE_OFF_FILE_ROOT")
    assert ncu_run._parse_report_options(
        {"return_report": True})["report_volume_root"] == "/var/kbox-task-store"


DEFAULT = "/var/kbox-task-store/ncu_reports"


def _s(ncu_report_dir=DEFAULT, env_set=frozenset(), root=None):
    return SimpleNamespace(ncu_report_dir=ncu_report_dir, env_set=env_set,
                           one_off_file_root=root)


def test_a_local_server_reads_reports_where_its_worker_stages_them(monkeypatch):

    monkeypatch.setenv("KBOX_ONE_OFF_FILE_ROOT", "/srv/tasks")
    s = settings.Settings.from_env()
    assert app._ncu_report_dir(s) == "/srv/tasks/ncu_reports"
    staged = ncu_run._parse_report_options({"return_report": True, "report_sink": "volume"})
    assert app._ncu_report_dir(s) == staged["report_volume_root"] + "/ncu_reports"


def test_an_explicit_report_dir_wins(monkeypatch):
    assert app._ncu_report_dir(_s("/elsewhere", root="/srv/tasks")) == "/elsewhere"

    assert app._ncu_report_dir(_s(env_set=frozenset({"ncu_report_dir"}), root="/srv/tasks")) == DEFAULT


def test_without_a_usable_worker_root_the_reader_keeps_the_worker_default(monkeypatch):

    assert app._ncu_report_dir(_s()) == DEFAULT

    assert app._ncu_report_dir(_s(root="~/tasks")) == DEFAULT
