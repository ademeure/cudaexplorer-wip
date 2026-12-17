"""`cudaexplorer notice` (kernelgod.py:cmd_notice), a release's countdown on every open page of a self-hosted studio
(docs/self-hosting.md, "Update"): it writes the notice file in the serve's work directory, which the serve
reads on each page's activity poll (KernelScope's serve/release_notice.py), withdraws it with --clear, and takes
nothing but a whole number of seconds."""
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent

import kernelgod                                      # noqa: E402
from lineinfo_split.serve import release_notice      # noqa: E402


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.setattr(kernelgod, "home", lambda: tmp_path)
    work = tmp_path / "data/kscope/work"
    work.mkdir(parents=True)
    return work


def test_notice_in_writes_the_restart_time_and_clear_withdraws_it(work, capsys):
    before = time.time()
    assert kernelgod.main(["notice", "--in", "90"]) == 0
    at = release_notice.file_at(str(work))
    assert at is not None and before + 90 <= at <= time.time() + 91
    assert "every open page counts down to a restart in 90 s" in capsys.readouterr().out
    assert kernelgod.main(["notice", "--clear"]) == 0
    assert not Path(release_notice.path(str(work))).exists()
    assert "the release's notice is withdrawn" in capsys.readouterr().out
    assert kernelgod.main(["notice", "--clear"]) == 0
    assert "no notice stood" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [
    ["notice"], ["notice", "--in", "0"], ["notice", "--in", "3601"], ["notice", "--in", "1.5"],
    ["notice", "--in", "-5"], ["notice", "--in", "soon"], ["notice", "--in", "²"], ["notice", "--in", "90", "--clear"],
])
def test_notice_takes_a_whole_number_of_seconds_or_clear_and_nothing_else(work, argv, capsys):
    with pytest.raises(SystemExit):
        kernelgod.main(argv)
    assert not Path(release_notice.path(str(work))).exists()
    assert len(capsys.readouterr().err) < 600          # a short refusal, never a list of every allowed value


def test_notice_with_no_serve_work_directory_says_so_and_writes_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(kernelgod, "home", lambda: tmp_path)
    assert kernelgod.main(["notice", "--in", "60"]) == 1
    assert "no serve would read one" in capsys.readouterr().out
    assert not (tmp_path / "data").exists()
