"""scripts/pin_audit.py end to end, in a scratch repo: the patch check is warn-only, names a patch on a
re-export copy and writes its findings for the next wave to read. facts() parses many files in a
process pool only while multiprocessing's temp dir leaves room for the forkserver's socket."""
import json
import subprocess
import sys
import tempfile
from multiprocessing import current_process
from pathlib import Path

import pin_audit

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "pin_audit.py"


def _repo(root: Path, files: dict) -> Path:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    subprocess.run(["git", "init", "-q", str(root)], check=True)    # untracked files count: no commit
    return root


def _audit(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *args, "--root", str(root), "--no-cache"],
                          capture_output=True, text=True, timeout=120)


def test_the_self_test_finds_every_shape():
    r = subprocess.run([sys.executable, str(SCRIPT), "--self-test"], capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr


def test_the_patch_check_is_warn_only_and_names_a_patch_on_a_reexport(tmp_path):
    root = _repo(tmp_path / "repo", {
        "pkg/__init__.py": "",
        "pkg/own.py": "_X = 1\ndef value():\n    return _X\n",
        "pkg/reexp.py": "from pkg.own import _X  # noqa: F401 (re-exported)\n",
        "tests/test_p.py": "from pkg import own, reexp\ndef test_p(monkeypatch):\n"
                           "    monkeypatch.setattr(reexp, '_X', 2)\n    monkeypatch.setattr(own, '_X', 3)\n"
                           "    assert own.value() == 3\n"})
    r = _audit(root, "patches")
    assert r.returncode == 0 and "copy 1" in r.stdout and "defines 1" in r.stdout, r.stdout + r.stderr
    report = json.loads((root / ".test-pins" / "patch_targets.json").read_text())
    assert [(f["file"], f["line"], f["verdict"], f["read_here"], f["owner"]) for f in report["flagged"]] == [
        ("tests/test_p.py", 3, "copy", False, "pkg/own.py")], report["flagged"]
    assert report["copy_hosts"]["pkg/reexp.py"]["through_reexport"] == 1, report["copy_hosts"]


def _modules(root: Path, n: int) -> list:
    """``n`` small module files under ``root``, more than facts() parses in this process."""
    rels = [f"pkg/m{i}.py" for i in range(n)]
    for i, rel in enumerate(rels):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(f"_X = {i}\ndef value():\n    return _X\n")
    return rels


class _InProcessPool:
    """A stand-in for ProcessPoolExecutor that records that facts() opened it and maps in this process."""
    opened = 0

    def __init__(self, *args, **kwargs):
        type(self).opened += 1

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def map(self, fn, jobs, chunksize=1):
        return map(fn, jobs)


def _no_pool(*args, **kwargs):
    raise AssertionError("facts() opened a process pool where the forkserver's socket path is too long")


def _expected(root: Path, rels) -> dict:
    return {rel: pin_audit.module_facts((root / rel).read_text()) for rel in rels}


def test_facts_parse_in_this_process_when_the_temp_dir_is_too_long_for_the_forkserver_socket(
        tmp_path, monkeypatch):
    """multiprocessing makes its pymp-XXXXXXXX folder in a real, long temp dir, and facts() measures that
    folder: the listener's path would pass AF_UNIX's limit, so the files parse here, with the same facts."""
    long_tmp = tmp_path / ("t" * 100)
    long_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(long_tmp))
    monkeypatch.setitem(current_process()._config, "tempdir", None)     # get_temp_dir() makes a new one
    monkeypatch.setattr(pin_audit, "ProcessPoolExecutor", _no_pool)
    rels = _modules(tmp_path / "repo", 45)
    got = pin_audit.facts(tmp_path / "repo", rels, "module", pin_audit.FactCache(None))
    assert got == _expected(tmp_path / "repo", rels)


def test_a_78_character_tmpdir_parses_serially(tmp_path, monkeypatch):
    """A gate that gives the repo lints a 78-character TMPDIR. multiprocessing's folder in it is 92 bytes
    and the listener 110, past the limit, though the folder alone (92) is under it."""
    tmpdir_66b = "/" + "t" * 77
    monkeypatch.setattr(tempfile, "tempdir", tmpdir_66b)
    monkeypatch.setitem(current_process()._config, "tempdir", tmpdir_66b + "/pymp-abcdefgh")   # get_temp_dir()'s
    monkeypatch.setattr(pin_audit, "ProcessPoolExecutor", None)
    rels = _modules(tmp_path / "repo", 45)
    got = pin_audit.facts(tmp_path / "repo", rels, "module", pin_audit.FactCache(None))
    assert got == _expected(tmp_path / "repo", rels)


def test_cached_multiprocessing_directory(tmp_path, monkeypatch):
    """The forkserver uses the temp dir multiprocessing cached, not tempfile's, so facts() measures that one."""
    monkeypatch.setattr(tempfile, "tempdir", "/tmp")
    monkeypatch.setitem(current_process()._config, "tempdir", "/tmp/" + "x" * 100)
    monkeypatch.setattr(pin_audit, "ProcessPoolExecutor", _no_pool)
    rels = _modules(tmp_path / "repo", 45)
    got = pin_audit.facts(tmp_path / "repo", rels, "module", pin_audit.FactCache(None))
    assert got == _expected(tmp_path / "repo", rels)


def test_no_usable_tempdir_parses_serially(tmp_path, monkeypatch):
    def no_tempdir():
        raise FileNotFoundError("no usable temporary directory")
    monkeypatch.setattr(tempfile, "gettempdir", no_tempdir)
    monkeypatch.setitem(current_process()._config, "tempdir", None)     # get_temp_dir() has to make one
    monkeypatch.setattr(pin_audit, "ProcessPoolExecutor", _no_pool)
    rels = _modules(tmp_path / "repo", 45)
    got = pin_audit.facts(tmp_path / "repo", rels, "module", pin_audit.FactCache(None))
    assert got == _expected(tmp_path / "repo", rels)


def test_empty_batch_needs_no_tempdir(tmp_path, monkeypatch):
    def no_tempdir():
        raise FileNotFoundError("no usable temporary directory")
    monkeypatch.setattr(tempfile, "gettempdir", no_tempdir)
    assert pin_audit.facts(tmp_path, [], "module", pin_audit.FactCache(None)) == {}


def test_facts_still_use_the_pool_under_a_short_temp_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", "/tmp")
    monkeypatch.setitem(current_process()._config, "tempdir", "/tmp/pymp-abcdefgh")
    monkeypatch.setattr(_InProcessPool, "opened", 0)
    monkeypatch.setattr(pin_audit, "ProcessPoolExecutor", _InProcessPool)
    rels = _modules(tmp_path / "repo", 45)
    got = pin_audit.facts(tmp_path / "repo", rels, "module", pin_audit.FactCache(None))
    assert _InProcessPool.opened == 1
    assert got == _expected(tmp_path / "repo", rels)
