"""rsi_core.gatecache: a stored PASS is reused only while every declared input
is unchanged, and never anything but a PASS.

Each test is a positive control (docs/VERIFY_THE_ARTEFACT.md): it changes one
input and shows the cache misses and the real check runs, or shows a
failure is not stored. The gate is a shell command that counts its runs in a
file, so "ran" and "reused" are observed, not inferred from messages.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
from rsi_core import gatecache as gc
from rsi_core import treewalk

GIT = ["git", "-c", "user.email=t@example.invalid", "-c", "user.name=t", "-c", "commit.gpgsign=false"]

def _git(repo, *args):
    subprocess.run([*GIT, "-C", str(repo), *args], check=True, capture_output=True)

#: the names a test keeps from the caller's environment; the rest go
#: (_clean_env)
_ENV_KEPT = {"USER", "LOGNAME", "SHELL", "LANG", "TMPDIR", "TMP", "TEMP"}

@pytest.fixture(autouse=True)
def _clean_env(monkeypatch, tmp_path_factory):
    """The key reads the caller's environment, and a value naming a
    directory in another git checkout is keyed by that checkout's files: a
    PYTHONPATH, SASS_ISA_ROOT, a venv's PATH entry or VIRTUAL_ENV, a HOME
    holding a checkout. Their ignored files counted against a test's cap
    and the walk took minutes. Each test starts from the process basics,
    the system PATH (git, sh) and a fresh HOME; a test that wants a name
    sets it."""
    for name in list(os.environ):
        if name not in _ENV_KEPT and not name.startswith(("LC_", "PYTEST_")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("PATH", "/usr/local/bin:/usr/bin:/bin")
    monkeypatch.setenv("HOME", str(tmp_path_factory.mktemp("home")))

@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A git repo with src/a.py and data/d.txt committed, an ignored build/,
    and a store in the tmp dir."""
    r = tmp_path / "repo"
    (r / "src").mkdir(parents=True)
    (r / "data").mkdir()
    (r / "src" / "a.py").write_text("A = 1\n")
    (r / "data" / "d.txt").write_text("d\n")
    (r / ".gitignore").write_text("build/\n")
    _git(r, "init", "-q")
    _git(r, "add", ".")
    _git(r, "commit", "-q", "-m", "init")
    monkeypatch.setenv("GATECACHE_DIR", str(tmp_path / "store"))
    monkeypatch.delenv("GATECACHE", raising=False)
    monkeypatch.delenv("GATECACHE_MAX_AGE_S", raising=False)
    monkeypatch.chdir(r)
    return r

def gate(repo, script="exit 0", **kw):
    """(spec, argv) of a gate that appends a line to runs.log, then runs ``script``."""
    log = repo.parent / "runs.log"
    argv = ["sh", "-c", f'echo ran >> "{log}"; {script}']
    spec = gc.Spec(gate=kw.pop("name", "t"), trees=kw.pop("trees", ["src"]), cwd=str(repo), **kw)
    return spec, argv

def runs(repo):
    log = repo.parent / "runs.log"
    return len(log.read_text().splitlines()) if log.exists() else 0

def test_a_pass_is_reused_and_a_tree_change_misses(repo, capsys):
    spec, argv = gate(repo)
    assert gc.run(spec, argv) == 0 and runs(repo) == 1
    assert gc.run(spec, argv) == 0 and runs(repo) == 1          # reused
    assert "HIT t: PASS reused" in capsys.readouterr().err
    (repo / "src" / "a.py").write_text("A = 2\n")                # an edit, not committed
    assert gc.run(spec, argv) == 0 and runs(repo) == 2
    (repo / "src" / "a.py").write_text("A = 1\n")                # back to the stored content
    assert gc.run(spec, argv) == 0 and runs(repo) == 2
    (repo / "src" / "new.py").write_text("")                     # an untracked file in the tree
    assert gc.run(spec, argv) == 0 and runs(repo) == 3
    (repo / "src" / "new.py").unlink()
    (repo / "src" / "a.py").unlink()                             # a deleted tracked file
    assert gc.run(spec, argv) == 0 and runs(repo) == 4

def test_an_assume_unchanged_or_skip_worktree_file_is_read_from_disk(repo):
    # git status and diff-files do not look at these entries: an edit to one
    # must still be a miss
    spec, argv = gate(repo)
    assert gc.run(spec, argv) == 0 and runs(repo) == 1
    _git(repo, "update-index", "--assume-unchanged", "src/a.py")
    assert gc.run(spec, argv) == 0 and runs(repo) == 1          # same bytes: reused
    (repo / "src" / "a.py").write_text("A = 7\n")
    assert gc.run(spec, argv) == 0 and runs(repo) == 2
    _git(repo, "update-index", "--no-assume-unchanged", "src/a.py")
    _git(repo, "update-index", "--skip-worktree", "src/a.py")
    (repo / "src" / "a.py").write_text("A = 8\n")
    assert gc.run(spec, argv) == 0 and runs(repo) == 3

def test_a_file_outside_the_tree_is_no_input_unless_declared(repo):
    spec, argv = gate(repo)
    assert gc.run(spec, argv) == 0 and runs(repo) == 1
    (repo / "data" / "d.txt").write_text("changed\n")
    assert gc.run(spec, argv) == 0 and runs(repo) == 1          # not declared: reused
    spec, argv = gate(repo, files=["build/out.bin"])             # ignored, declared as a file
    assert gc.run(spec, argv) == 0 and runs(repo) == 2
    (repo / "build").mkdir()
    (repo / "build" / "out.bin").write_bytes(b"x")               # absent -> present
    assert gc.run(spec, argv) == 0 and runs(repo) == 3
    assert gc.run(spec, argv) == 0 and runs(repo) == 3
    (repo / "build" / "out.bin").write_bytes(b"y")
    assert gc.run(spec, argv) == 0 and runs(repo) == 4

def test_a_failure_is_never_stored(repo, capsys):
    spec, argv = gate(repo, "exit 3")
    assert gc.run(spec, argv) == 3 and gc.run(spec, argv) == 3 and runs(repo) == 2
    assert gc.entries("t") == []
    spec, argv = gate(repo, "echo UNMEASURED; exit 2")
    assert gc.run(spec, argv) == 2 and gc.entries("t") == []

def test_a_signal_is_never_stored(repo):
    spec, argv = gate(repo, "kill -TERM $$")
    assert gc.run(spec, argv) == 128 + signal.SIGTERM
    assert gc.entries("t") == []

def test_a_gate_that_traps_the_signal_and_exits_0_is_not_stored(repo):
    # the cache passes SIGTERM on; the gate traps it and exits 0: it was
    # stopped, not checked, so the cache exits 128+15 and stores nothing
    env = dict(os.environ, PYTHONPATH=str(HERE.parents[1] / "core"))
    ready = repo.parent / "ready"
    cmd = [sys.executable, "-m", "rsi_core.gatecache", "run", "--gate", "s", "--tree", "src", "--",
           "sh", "-c", "trap 'kill $!; exit 0' TERM; touch \"$0\"; sleep 30 >/dev/null 2>&1 & wait",
           str(ready)]
    p = subprocess.Popen(cmd, cwd=repo, env=env, stderr=subprocess.PIPE, text=True)
    for _ in range(300):
        if ready.exists():
            break
        time.sleep(0.05)
    p.send_signal(signal.SIGTERM)
    _out, err = p.communicate(timeout=30)
    assert p.returncode == 128 + signal.SIGTERM, err
    assert "not a PASS" in err and gc.entries("s") == []

def test_a_submodule_or_a_nested_repository_is_not_keyed(repo, capsys):
    # their commit and worktree are not read, so there is no key and the
    # gate runs every time, storing nothing
    nested = repo / "src" / "nested"
    nested.mkdir()
    (nested / "x.py").write_text("x = 1\n")
    _git(nested, "init", "-q")
    _git(nested, "add", ".")
    _git(nested, "commit", "-q", "-m", "n")
    spec, argv = gate(repo)
    with pytest.raises(gc.GateCacheError, match="nested repository"):
        gc.key(spec, argv)
    assert gc.run(spec, argv) == 0 and gc.run(spec, argv) == 0 and runs(repo) == 2
    assert gc.entries("t") == [] and "no key" in capsys.readouterr().err
    head = subprocess.run(["git", "-C", str(nested), "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip()
    _git(repo, "update-index", "--add", "--cacheinfo", f"160000,{head},src/nested")
    with pytest.raises(gc.GateCacheError, match="submodule"):
        gc.key(spec, argv)

def test_off_runs_every_time_and_stores_nothing(repo, monkeypatch):
    monkeypatch.setenv("GATECACHE", "off")
    spec, argv = gate(repo)
    assert gc.run(spec, argv) == 0 and gc.run(spec, argv) == 0 and runs(repo) == 2
    assert gc.entries("t") == []
    monkeypatch.setenv("GATECACHE", "bogus")
    with pytest.raises(gc.GateCacheError):
        gc.run(spec, argv)

def test_verify_fails_loudly_when_a_stored_pass_no_longer_holds(repo, monkeypatch, capsys):
    # the gate reads data/d.txt, which is NOT declared: the cache cannot see
    # the change, and verify is what catches it
    spec, argv = gate(repo, 'grep -q "^d$" data/d.txt')
    assert gc.run(spec, argv) == 0 and len(gc.entries("t")) == 1
    (repo / "data" / "d.txt").write_text("broken\n")
    assert gc.run(spec, argv) == 0 and runs(repo) == 1          # the blind spot, reused
    monkeypatch.setenv("GATECACHE", "verify")
    assert gc.run(spec, argv) == 1 and runs(repo) == 2
    assert "GATECACHE VERIFY MISMATCH t" in capsys.readouterr().err
    assert gc.entries("t") == []                                 # the entry is dropped
    monkeypatch.setenv("GATECACHE", "on")
    assert gc.run(spec, argv) == 1 and runs(repo) == 3

def test_verify_reruns_a_pass_and_keeps_it(repo, monkeypatch):
    spec, argv = gate(repo)
    assert gc.run(spec, argv) == 0
    monkeypatch.setenv("GATECACHE", "verify")
    assert gc.run(spec, argv) == 0 and runs(repo) == 2 and len(gc.entries("t")) == 1

def test_tool_env_probe_and_dir_changes_miss(repo, monkeypatch, tmp_path):
    tool = tmp_path / "bin" / "mytool"
    tool.parent.mkdir()
    tool.write_text("#!/bin/sh\necho v1\n")
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tool.parent}{os.pathsep}{os.environ['PATH']}")
    data = tmp_path / "bundle"
    data.mkdir()
    (data / "t.json").write_text("{}")
    spec, argv = gate(repo, tools=["mytool"], probes=["mytool"], dirs=[str(data)], env=["MY_KNOB"])
    assert gc.run(spec, argv) == 0 and runs(repo) == 1
    tool.write_text("#!/bin/sh\necho v2\n")                      # the tool's bytes
    assert gc.run(spec, argv) == 0 and runs(repo) == 2
    monkeypatch.setenv("MY_KNOB", "1")                           # a named env knob
    assert gc.run(spec, argv) == 0 and runs(repo) == 3
    monkeypatch.setenv("SASS_ANY_NEW_KNOB", "1")                 # a keyed family
    assert gc.run(spec, argv) == 0 and runs(repo) == 4
    monkeypatch.setenv("ZSTD_SYS_USE_PKG_CONFIG", "1")           # a -sys build script's
    monkeypatch.setenv("CFLAGS_x86_64_unknown_linux_gnu", "-O0")
    assert gc.run(spec, argv) == 0 and runs(repo) == 5
    monkeypatch.delenv("ZSTD_SYS_USE_PKG_CONFIG")
    monkeypatch.delenv("CFLAGS_x86_64_unknown_linux_gnu")
    assert gc.run(spec, argv) == 0 and runs(repo) == 5
    (data / "t2.json").write_text("{}")                          # a new file in the dir
    assert gc.run(spec, argv) == 0 and runs(repo) == 6
    st = os.stat(data / "t.json")
    (data / "t.json").write_text("[]")                           # same size, in place...
    os.utime(data / "t.json", ns=(st.st_atime_ns, st.st_mtime_ns))   # ...the mtime put back
    assert gc.run(spec, argv) == 0 and runs(repo) == 7          # the ctime moved
    monkeypatch.setenv("TMPDIR", str(tmp_path))                  # a volatile name: no input
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw9")
    assert gc.run(spec, argv) == 0 and runs(repo) == 7

def test_a_tool_named_by_path_that_loses_its_execute_bit_misses(repo, tmp_path):
    """Running it would now fail, so a PASS kept from when it ran must not stand; the bytes are the same."""
    tool = tmp_path / "bin" / "mytool"
    tool.parent.mkdir()
    tool.write_text("#!/bin/sh\necho v1\n")
    tool.chmod(0o755)
    spec, argv = gate(repo, tools=[str(tool)])
    assert gc.run(spec, argv) == 0 and runs(repo) == 1
    assert gc.run(spec, argv) == 0 and runs(repo) == 1
    tool.chmod(0o644)
    assert gc.run(spec, argv) == 0 and runs(repo) == 2


def test_a_shared_tool_this_account_can_no_longer_run_misses(repo, tmp_path, monkeypatch):
    """Another account's tool going from 0755 to 0744 keeps its owner's execute bit, so a key of
    that bit alone kept a PASS that the gate account could no longer earn. os.access stands in for the other
    owner, which a test cannot be."""
    tool = tmp_path / "bin" / "shared"
    tool.parent.mkdir()
    tool.write_text("#!/bin/sh\necho v1\n")
    tool.chmod(0o755)
    spec, argv = gate(repo, tools=[str(tool)])
    assert gc.run(spec, argv) == 0 and runs(repo) == 1
    real = os.access
    monkeypatch.setattr(gc.os, "access", lambda p, mode, **k: False if (os.fspath(p) == str(tool) and mode & os.X_OK)
                        else real(p, mode, **k))
    assert tool.stat().st_mode & 0o100                              # the owner's bit is still set
    assert gc.run(spec, argv) == 0 and runs(repo) == 2


def test_a_rustup_proxy_is_keyed_by_the_toolchain_binary(repo, monkeypatch, tmp_path):
    # cargo and rustc on PATH may be rustup's proxy (every proxy is the same
    # rustup binary): the key reads the toolchain binary `rustup which` names
    bindir, tc = tmp_path / "proxybin", tmp_path / "toolchain"
    bindir.mkdir()
    tc.mkdir()
    rustup = bindir / "rustup"
    rustup.write_text(f'#!/bin/sh\n[ "$1" = which ] && echo "{tc}/$2"\n')
    rustup.chmod(0o755)
    (bindir / "cargo").symlink_to(rustup)
    real = tc / "cargo"
    real.write_text("#!/bin/sh\necho cargo 1\n")
    real.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    assert gc.resolve_tool("cargo", str(repo)) == str(real)
    spec, argv = gate(repo, tools=["cargo"])
    assert gc.run(spec, argv) == 0 and gc.run(spec, argv) == 0 and runs(repo) == 1
    real.write_text("#!/bin/sh\necho cargo 2\n")               # a new toolchain, same proxy
    assert gc.run(spec, argv) == 0 and runs(repo) == 2

def test_a_nul_separated_listing_keys_a_path_with_a_newline(repo):
    weird = repo / "build" / "we\nird.sh"
    weird.parent.mkdir()
    weird.write_text("a\n")
    lister = "printf 'build/we\\nird.sh\\0'"
    assert gc._files_from(lister, str(repo)) == ["build/we\nird.sh"]
    spec, argv = gate(repo, files_from=[lister])
    assert gc.run(spec, argv) == 0 and gc.run(spec, argv) == 0 and runs(repo) == 1
    weird.write_text("b\n")
    assert gc.run(spec, argv) == 0 and runs(repo) == 2

def test_an_env_value_naming_a_file_keys_its_bytes(repo, monkeypatch, tmp_path):
    # SASS_SERVE_BIN=/path/sass: a new build at the same path is a miss
    binf = tmp_path / "sass"
    binf.write_bytes(b"build 1")
    monkeypatch.setenv("SASS_SERVE_BIN", str(binf))
    spec, argv = gate(repo)
    assert gc.run(spec, argv) == 0 and gc.run(spec, argv) == 0 and runs(repo) == 1
    binf.write_bytes(b"build 2")
    assert gc.run(spec, argv) == 0 and runs(repo) == 2
    monkeypatch.setattr(gc, "FILE_READ_MAX", 1)                 # a big file: its stat
    monkeypatch.setattr(gc, "RACY_S", 0.0)                       # just written, so not yet keyed by stat
    assert gc.run(spec, argv) == 0 and runs(repo) == 3
    assert gc.run(spec, argv) == 0 and runs(repo) == 3
    binf.write_bytes(b"build 3")
    assert gc.run(spec, argv) == 0 and runs(repo) == 4

def test_the_pkg_config_path_keys_its_pc_files(repo, monkeypatch, tmp_path):
    pc = tmp_path / "pkgconfig"
    pc.mkdir()
    (pc / "libzstd.pc").write_text("Version: 1.5.7\n")
    monkeypatch.setenv("PKG_CONFIG_PATH", str(pc))
    spec, argv = gate(repo)
    assert gc.run(spec, argv) == 0 and gc.run(spec, argv) == 0 and runs(repo) == 1
    (pc / "libzstd.pc").write_text("Version: 1.5.8\n")          # same path, new .pc
    assert gc.run(spec, argv) == 0 and runs(repo) == 2

def test_a_big_declared_file_is_keyed_by_its_stat_identity(repo, monkeypatch, tmp_path):
    big = tmp_path / "row_cache.bin"
    big.write_bytes(b"x" * 64)
    monkeypatch.setattr(gc, "FILE_READ_MAX", 16)
    monkeypatch.setattr(gc, "RACY_S", 0.0)                       # just written, but the test edits it later
    spec, argv = gate(repo, files=[str(big)])
    k1, man = gc.key(spec, argv)
    assert man["files"][str(big)].startswith("stat:")
    assert gc.run(spec, argv) == 0 and gc.run(spec, argv) == 0 and runs(repo) == 1
    st = os.stat(big)
    big.write_bytes(b"y" * 64)                                   # same size, in place,
    os.utime(big, ns=(st.st_atime_ns, st.st_mtime_ns))           # the mtime put back
    assert gc.run(spec, argv) == 0 and runs(repo) == 2

def test_a_big_file_changed_within_racy_s_gets_no_key(repo, monkeypatch, tmp_path):
    """A second same-size write in the same timestamp tick would keep a just-written file's stat, so the gate runs
    uncached and stores nothing until the file is RACY_S old."""
    big = tmp_path / "row_cache.bin"
    big.write_bytes(b"x" * 64)
    monkeypatch.setattr(gc, "FILE_READ_MAX", 16)
    spec, argv = gate(repo, files=[str(big)])
    with pytest.raises(gc.GateCacheError, match="RACY_S"):
        gc.key(spec, argv)
    assert gc.run(spec, argv) == 0 and gc.run(spec, argv) == 0 and runs(repo) == 2
    # the ctime alone decides: an mtime a day ahead keys once the ctime is RACY_S old
    os.utime(big, ns=(time.time_ns(), time.time_ns() + 86400 * 10**9))
    monkeypatch.setattr(gc, "RACY_S", 0.05)
    time.sleep(0.1)
    assert gc.key(spec, argv)[1]["files"][str(big)].startswith("stat:")

def test_a_big_untracked_file_in_another_checkout_is_keyed_by_its_stat(repo, monkeypatch, tmp_path):
    """An env dir in another checkout keys its untracked files, and one past FILE_READ_MAX (a dump, a
    trace) is keyed by its stat identity, never read whole on each cold key; an in-place edit still misses."""
    other = tmp_path / "other"
    (other / "tools").mkdir(parents=True)
    (other / "tools" / "t.py").write_text("X = 1\n")
    _git(other, "init", "-q")
    _git(other, "add", ".")
    _git(other, "commit", "-qm", "init")
    big = other / "tools" / "dump.bin"
    big.write_bytes(b"x" * 64)
    monkeypatch.setattr(gc, "FILE_READ_MAX", 16)
    monkeypatch.setenv("SASS_ISA_TOOLS", str(other / "tools"))
    real_hash = gc._hash_file

    def hash_small(path, kind):
        assert os.path.getsize(path) <= gc.FILE_READ_MAX, f"read {path} whole"
        return real_hash(path, kind)
    monkeypatch.setattr(gc, "_hash_file", hash_small)
    with pytest.raises(gc.GateCacheError, match="RACY_S"):      # just written: its stat is not keyed yet
        gc.key(*gate(repo))
    monkeypatch.setattr(gc, "RACY_S", 0.0)
    k0 = gc.key(*gate(repo))[0]
    st = os.stat(big)
    big.write_bytes(b"y" * 64)                                   # same size, in place,
    os.utime(big, ns=(st.st_atime_ns, st.st_mtime_ns))           # the mtime put back
    assert gc.key(*gate(repo))[0] != k0

@pytest.mark.skipif(sys.platform == "darwin", reason="APFS refuses a file name that is not UTF-8")
def test_a_listed_name_that_is_not_utf8_is_keyed(repo):
    raw = os.fsencode(str(repo / "build")) + b"/bad-\xff.py"
    os.makedirs(repo / "build")
    with open(raw, "wb") as f:
        f.write(b"a = 1\n")
    lister = "printf 'build/bad-\\377.py\\0'"
    spec, argv = gate(repo, files_from=[lister])
    assert gc.run(spec, argv) == 0 and gc.run(spec, argv) == 0 and runs(repo) == 1
    with open(raw, "wb") as f:
        f.write(b"a = 2\n")
    assert gc.run(spec, argv) == 0 and runs(repo) == 2

def test_off_the_main_thread_nothing_is_stored(repo):
    # no signal handler can be installed off the main thread, so a signal
    # the gate or check swallowed would go unseen: run it, store nothing
    import threading
    spec, argv = gate(repo)
    out = {}
    t = threading.Thread(target=lambda: out.update(
        rc=gc.run(spec, argv), chk=gc.check(lambda: None, gc.Spec(gate="thr", trees=["src"], cwd=str(repo)))))
    t.start()
    t.join()
    assert out == {"rc": 0, "chk": False} and runs(repo) == 1
    assert gc.entries("t") == [] and gc.entries("thr") == []
    assert gc.run(spec, argv) == 0 and len(gc.entries("t")) == 1  # the main thread stores

def test_a_flag_string_keys_the_files_it_names(repo, monkeypatch, tmp_path):
    # RUSTFLAGS="-C linker=/abs/cc": a new linker at the same path is a miss
    linker = tmp_path / "mylinker"
    linker.write_text("#!/bin/sh\nexit 0\n")
    monkeypatch.setenv("RUSTFLAGS", f"-C linker={linker} -C opt-level=3")
    spec, argv = gate(repo)
    assert gc.run(spec, argv) == 0 and gc.run(spec, argv) == 0 and runs(repo) == 1
    linker.write_text("#!/bin/sh\nexit 1\n")
    assert gc.run(spec, argv) == 0 and runs(repo) == 2

def test_dir_files_keys_the_top_level_files_only(repo, tmp_path):
    data = tmp_path / "bundle"
    (data / "chunks").mkdir(parents=True)
    (data / "t.json").write_text("{}")
    spec, argv = gate(repo, dir_files=[str(data)])
    assert gc.run(spec, argv) == 0 and runs(repo) == 1
    (data / "chunks" / "c.bin").write_text("x")                  # inside a subdirectory
    (data / "sub2").mkdir()                                      # a new subdirectory
    assert gc.run(spec, argv) == 0 and runs(repo) == 1          # neither is an input
    (data / "t.json").write_text("[]")
    assert gc.run(spec, argv) == 0 and runs(repo) == 2
    (data / "t2.json").write_text("{}")
    assert gc.run(spec, argv) == 0 and runs(repo) == 3

def test_a_bare_program_name_in_the_env_keys_its_binary(repo, monkeypatch, tmp_path):
    # CC=myclang, AR="ccache myar": the binaries PATH resolves them to
    bindir = tmp_path / "pbin"
    bindir.mkdir()
    for name in ("myclang", "myar", "ccache"):
        (bindir / name).write_text("#!/bin/sh\nexit 0\n")
        (bindir / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("CC", "myclang")
    monkeypatch.setenv("AR", "ccache myar")
    spec, argv = gate(repo)
    assert gc.run(spec, argv) == 0 and gc.run(spec, argv) == 0 and runs(repo) == 1
    (bindir / "myclang").write_text("#!/bin/sh\nexit 1\n")      # another compiler build
    assert gc.run(spec, argv) == 0 and runs(repo) == 2
    (bindir / "ccache").write_text("#!/bin/sh\nexit 2\n")       # the wrapper word of AR
    assert gc.run(spec, argv) == 0 and runs(repo) == 3
    (bindir / "myar").write_text("#!/bin/sh\nexit 3\n")         # the word after the wrapper
    assert gc.run(spec, argv) == 0 and runs(repo) == 4
    (bindir / "myld").write_text("#!/bin/sh\nexit 0\n")
    (bindir / "myld").chmod(0o755)
    monkeypatch.setenv("RUSTFLAGS", "-C linker=myld -C opt-level=3")   # joined to an option
    assert gc.run(spec, argv) == 0 and gc.run(spec, argv) == 0 and runs(repo) == 5
    (bindir / "myld").write_text("#!/bin/sh\nexit 4\n")
    assert gc.run(spec, argv) == 0 and runs(repo) == 6
    (repo / "tools").mkdir()
    (repo / "tools" / "ld").write_text("#!/bin/sh\nexit 0\n")
    monkeypatch.setenv("RUSTFLAGS", "-C linker=./tools/ld")          # a relative path
    assert gc.run(spec, argv) == 0 and gc.run(spec, argv) == 0 and runs(repo) == 7
    (repo / "tools" / "ld").write_text("#!/bin/sh\nexit 5\n")
    assert gc.run(spec, argv) == 0 and runs(repo) == 8
    (repo / "h.h").write_text("#define V 17\n")
    monkeypatch.setenv("RUSTFLAGS", "")
    monkeypatch.setenv("CFLAGS", "-O2 -include./h.h")                # joined to the option
    assert gc.run(spec, argv) == 0 and gc.run(spec, argv) == 0 and runs(repo) == 9
    (repo / "h.h").write_text("#define V 18\n")
    assert gc.run(spec, argv) == 0 and runs(repo) == 10

def test_a_path_joined_to_an_option_keys_its_file(repo, monkeypatch, tmp_path):
    header = tmp_path / "force.h"
    header.write_text("#define X 1\n")
    monkeypatch.setenv("CFLAGS", f"-O2 -include{header}")
    spec, argv = gate(repo)
    assert gc.run(spec, argv) == 0 and gc.run(spec, argv) == 0 and runs(repo) == 1
    header.write_text("#error no\n")
    assert gc.run(spec, argv) == 0 and runs(repo) == 2

def test_system_libraries_through_pkg_config_mean_no_key(repo, monkeypatch, capsys):
    # their bytes are not read, so a gate built against them is not cached
    monkeypatch.setenv("ZSTD_SYS_USE_PKG_CONFIG", "1")
    spec, argv = gate(repo)
    with pytest.raises(gc.GateCacheError, match="ZSTD_SYS_USE_PKG_CONFIG"):
        gc.key(spec, argv)
    assert gc.run(spec, argv) == 0 and gc.run(spec, argv) == 0 and runs(repo) == 2
    assert gc.entries("t") == []
    monkeypatch.setenv("ZSTD_SYS_USE_PKG_CONFIG", "0")            # explicitly off: bundled
    assert gc.run(spec, argv) == 0 and gc.run(spec, argv) == 0 and runs(repo) == 3

def test_a_value_under_a_fresh_run_dir_keys_the_same(repo, monkeypatch, tmp_path):
    # tier.py points SASS_SCHED_DATA at an empty dir under each run's own dir
    spec, argv = gate(repo)
    keys = []
    for run in ("run1", "run2"):
        d = tmp_path / run
        (d / "no-bundle").mkdir(parents=True)
        monkeypatch.setenv("TIER_RUN_DIR", str(d))
        monkeypatch.setenv("SASS_SCHED_DATA", str(d / "no-bundle"))
        keys.append(gc.key(spec, argv)[0])
    assert keys[0] == keys[1]
    monkeypatch.setenv("SASS_SCHED_DATA", str(tmp_path / "run2"))    # another place in it
    assert gc.key(spec, argv)[0] != keys[1]

def test_a_value_under_a_fresh_test_run_dir_keys_the_same(repo, monkeypatch, tmp_path):
    # rsi_core.testrun: the conftests point KBOX_MCP_CONFIG_DIR (and the verdict
    # store) at a dir under each test run's own RSI_TEST_RUN_DIR
    spec, argv = gate(repo)
    monkeypatch.delenv("TIER_RUN_DIR", raising=False)
    keys = []
    for run in ("run1", "run2"):
        d = tmp_path / run
        (d / "no-kbox").mkdir(parents=True)
        monkeypatch.setenv("RSI_TEST_RUN_DIR", str(d))
        monkeypatch.setenv("KBOX_MCP_CONFIG_DIR", str(d / "no-kbox"))
        keys.append(gc.key(spec, argv)[0])
    assert keys[0] == keys[1]
    monkeypatch.setenv("KBOX_MCP_CONFIG_DIR", str(tmp_path / "run2"))    # another place in it
    assert gc.key(spec, argv)[0] != keys[1]

def test_a_per_process_dir_under_a_fresh_test_run_dir_keys_the_same(repo, monkeypatch, tmp_path):
    # the conftests' KBOX_MCP_CONFIG_DIR is testrun.subdir(..., per_process=True):
    # <run dir>/<name>-<pid>, so two pytest sessions differ in the pid as well
    spec, argv = gate(repo)
    monkeypatch.delenv("TIER_RUN_DIR", raising=False)
    keys = []
    for run, pid in (("run1", os.getpid()), ("run2", os.getpid() + 1)):
        d = tmp_path / run
        (d / f"sass_isa-no-kbox-{pid}").mkdir(parents=True)
        monkeypatch.setenv("RSI_TEST_RUN_DIR", str(d))
        monkeypatch.setenv("KBOX_MCP_CONFIG_DIR", str(d / f"sass_isa-no-kbox-{pid}"))
        monkeypatch.setattr(os, "getpid", lambda pid=pid: pid)
        keys.append(gc.key(spec, argv)[0])
    assert keys[0] == keys[1]
    # a child gatecache run inherits its parent's dir, so its own pid is not the one there
    parent = os.getpid()
    monkeypatch.setattr(os, "getpid", lambda: parent + 100)
    monkeypatch.setattr(os, "getppid", lambda: parent)
    assert gc.key(spec, argv)[0] == keys[1]
    # another process's dir is another input
    monkeypatch.setenv("KBOX_MCP_CONFIG_DIR", str(tmp_path / "run2" / f"sass_isa-no-kbox-{parent + 7}"))
    assert gc.key(spec, argv)[0] != keys[1]

def test_a_per_process_dir_in_another_value_stays_an_input(repo, monkeypatch, tmp_path):
    # two processes' include dirs can hold different headers: only the
    # conftests' empty KernelBox config dir is keyed without its pid
    spec, argv = gate(repo)
    monkeypatch.delenv("TIER_RUN_DIR", raising=False)
    keys = []
    for run, pid in (("run1", os.getpid()), ("run2", os.getpid() + 1)):
        d = tmp_path / run
        (d / f"headers-{pid}").mkdir(parents=True)
        monkeypatch.setenv("RSI_TEST_RUN_DIR", str(d))
        monkeypatch.setenv("CFLAGS", f"-I{d / f'headers-{pid}'}")
        monkeypatch.setattr(os, "getpid", lambda pid=pid: pid)
        keys.append(gc.key(spec, argv)[0])
    assert keys[0] != keys[1]

def test_the_agent_session_id_is_not_an_input(repo, monkeypatch):
    # a suite started from another Claude Code session runs the same gate
    spec, argv = gate(repo)
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "0f6f-one")
    k1 = gc.key(spec, argv)[0]
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "1f6f-two")
    assert gc.key(spec, argv)[0] == k1

def test_an_excluded_env_name_is_no_input_but_the_exclusion_is(repo, monkeypatch, tmp_path):
    # the stall_pool gate never reads a records checkout, which may commit every few minutes
    spec, argv = gate(repo)
    monkeypatch.setenv("RSI_RECORDS", str(tmp_path / "one"))
    k_with = gc.key(spec, argv)[0]
    monkeypatch.setenv("RSI_RECORDS", str(tmp_path / "two"))
    assert gc.key(spec, argv)[0] != k_with                  # keyed by default
    ex = gc.Spec(**{**spec.__dict__, "env_exclude": ["RSI_RECORDS"]})
    k1 = gc.key(ex, argv)[0]
    monkeypatch.setenv("RSI_RECORDS", str(tmp_path / "one"))
    assert gc.key(ex, argv)[0] == k1
    monkeypatch.delenv("RSI_RECORDS")
    assert gc.key(ex, argv)[0] == k1
    assert gc.key(spec, argv)[0] != k1                      # the exclusion is key material

def test_an_exclusion_ending_in_a_star_leaves_out_a_whole_family(repo, monkeypatch):
    # a session or runner family whose names the SASS_ prefix family takes straight from the environment:
    # a fixed pattern leaves them all out, so the list stays the same whatever the shell set
    spec, argv = gate(repo)
    monkeypatch.setenv("SASS_ISA_SELFTEST_CACHE_X", "one")
    k_with = gc.key(spec, argv)[0]
    monkeypatch.setenv("SASS_ISA_SELFTEST_CACHE_X", "two")
    assert gc.key(spec, argv)[0] != k_with                  # keyed by default
    by_name = gc.Spec(**{**spec.__dict__, "env_exclude": ["SASS_ISA_SELFTEST_CACHE"]})
    k_name = gc.key(by_name, argv)[0]
    monkeypatch.setenv("SASS_ISA_SELFTEST_CACHE_X", "one")
    assert gc.key(by_name, argv)[0] != k_name               # a plain entry is one name, not a prefix
    star = gc.Spec(**{**spec.__dict__, "env_exclude": ["SASS_ISA_SELFTEST_CACHE*"]})
    k1, man = gc.key(star, argv)
    assert "SASS_ISA_SELFTEST_CACHE_X" not in man["env"] and man["env_exclude"] == ["SASS_ISA_SELFTEST_CACHE*"]
    monkeypatch.setenv("SASS_ISA_SELFTEST_CACHE_X", "two")
    monkeypatch.setenv("SASS_ISA_SELFTEST_CACHE_Y", "new")
    assert gc.key(star, argv)[0] == k1
    monkeypatch.setenv("SASS_SCHED_CEILING", "1")             # the rest of the family still keys
    assert gc.key(star, argv)[0] != k1

def test_extra_keys_what_it_returns_and_the_manifest_says_which_part_moved(repo, tmp_path):
    # a value that names the checkout keys alike in another worktree of the same tree
    other = tmp_path / "other"
    _git(repo, "worktree", "add", "-q", "--detach", str(other))
    inputs = {"corpus": ["a", 1], "engine": None}

    def spec(wt):
        return gc.Spec(gate="t", trees=["src"], cwd=str(wt),
                       extra=lambda: {**inputs, "where": str(wt / "src")})
    k1, man1 = gc.key(spec(repo), ["true"])
    assert sorted(man1["extra"]) == ["corpus", "engine", "where"]
    assert gc.key(spec(other), ["true"])[0] == k1
    inputs["corpus"] = ["a", 2]
    k2, man2 = gc.key(spec(repo), ["true"])
    assert k2 != k1 and [f for f in man1["extra"] if man1["extra"][f] != man2["extra"][f]] == ["corpus"]
    assert gc.key(gc.Spec(gate="t", trees=["src"], cwd=str(repo), extra=lambda: "one"), ["true"])[0] != \
        gc.key(gc.Spec(gate="t", trees=["src"], cwd=str(repo), extra=lambda: "two"), ["true"])[0]
    assert "extra" not in gc.key(gc.Spec(gate="t", trees=["src"], cwd=str(repo)), ["true"])[1]

def test_an_extra_that_raises_or_moves_during_the_run_stores_nothing(repo, capsys):
    calls = []

    def unreadable():
        raise OSError("the corpus is gone")
    spec = gc.Spec(gate="x", trees=["src"], cwd=str(repo), extra=unreadable)
    assert gc.check(lambda: calls.append(1), spec) is False and gc.check(lambda: calls.append(1), spec) is False
    assert len(calls) == 2 and gc.entries("x") == []          # no key: it runs uncached, every time
    assert "no key (Spec.extra: OSError('the corpus is gone'))" in capsys.readouterr().err
    value = ["one"]
    moving = gc.Spec(gate="x", trees=["src"], cwd=str(repo), extra=lambda: value[0])
    assert gc.check(lambda: value.__setitem__(0, "two"), moving) is False
    assert gc.entries("x") == [] and "an input changed during the run" in capsys.readouterr().err
    assert gc.check(lambda: None, moving) is False and len(gc.entries("x")) == 1

def test_a_gates_own_age_bound_is_kept_and_the_global_one_still_holds(repo, monkeypatch):
    calls = []
    spec = gc.Spec(gate="age", trees=["src"], cwd=str(repo), max_age_s=3600.0)
    assert gc.check(lambda: calls.append(1), spec) is False
    assert gc.check(lambda: calls.append(1), spec) is True and len(calls) == 1
    k, _ = gc.key(spec, ())
    path = Path(gc.store_dir()) / "age" / f"{k}.json"
    entry = json.loads(path.read_text())
    entry["created"] -= 3601                                      # older than the gate allows, within the 7 days
    path.write_text(json.dumps(entry))
    assert gc.check(lambda: calls.append(1), spec) is False and len(calls) == 2
    assert gc.check(lambda: calls.append(1), spec) is True and len(calls) == 2
    monkeypatch.setenv("GATECACHE_MAX_AGE_S", "0")              # a shorter global bound still wins
    time.sleep(0.01)
    assert gc.check(lambda: calls.append(1), spec) is False and len(calls) == 3

def test_a_pass_returned_as_not_stored_is_a_pass_that_stores_nothing(repo, monkeypatch, capsys):
    spec = gc.Spec(gate="ns", trees=["src"], cwd=str(repo))
    for _ in range(2):                                            # nothing stored: it runs each time
        assert gc.check(lambda: gc.NotStored("a cubin timed out"), spec) is False
    assert gc.entries("ns") == []
    assert "ns: PASS not stored: a cubin timed out" in capsys.readouterr().err
    assert gc.check(lambda: None, spec) is False and len(gc.entries("ns")) == 1
    # under verify, such a pass is no mismatch, and the PASS stored before stays
    monkeypatch.setenv("GATECACHE", "verify")
    assert gc.check(lambda: gc.NotStored("a cubin timed out"), spec) is False and len(gc.entries("ns")) == 1
    monkeypatch.setenv("GATECACHE", "off")
    assert gc.check(lambda: gc.NotStored("a cubin timed out"), spec) is False

def test_a_duplicate_path_entry_keys_the_same(repo, monkeypatch, tmp_path):
    # a nested shell prepends entries PATH already holds; the first one still wins
    spec, argv = gate(repo)
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    monkeypatch.setenv("PATH", os.pathsep.join([str(a), str(b), "/usr/bin", "/bin"]))
    k = gc.key(spec, argv)[0]
    monkeypatch.setenv("PATH", os.pathsep.join([str(a), str(b), str(a), "/usr/bin", "/bin", str(b)]))
    assert gc.key(spec, argv)[0] == k
    monkeypatch.setenv("PATH", os.pathsep.join([str(b), str(a), "/usr/bin", "/bin"]))
    assert gc.key(spec, argv)[0] != k                       # the order is an input

def test_files_from_keys_the_listed_files_even_ignored_ones(repo):
    (repo / "build").mkdir()
    (repo / "build" / "gen.py").write_text("x = 1\n")
    spec, argv = gate(repo, files_from=["echo build/gen.py"])
    assert gc.run(spec, argv) == 0 and gc.run(spec, argv) == 0 and runs(repo) == 1
    (repo / "build" / "gen.py").write_text("x = 2\n")
    assert gc.run(spec, argv) == 0 and runs(repo) == 2

def test_an_input_changed_during_the_run_is_not_stored(repo, capsys):
    spec, argv = gate(repo, "echo 'A = 3' > src/a.py")
    assert gc.run(spec, argv) == 0
    assert gc.entries("t") == []
    assert "an input changed during the run" in capsys.readouterr().err

@pytest.mark.parametrize("read_as", ["index", "file"])
def test_an_input_written_back_to_its_bytes_during_the_run_is_not_stored(repo, capsys, read_as):
    """A run that changes an input, uses it and puts its bytes back leaves the content key as it was, but not
    the file's ctime: no PASS is stored, for a tracked file the key reads from the index or one it reads itself,
    by check or by run. A clean run after it stores."""
    src = repo / "src" / "a.py"
    spec = gc.Spec(gate="wb", trees=["src"] if read_as == "index" else [], cwd=str(repo),
                   files=["src/a.py"] if read_as == "file" else [])
    data = src.read_bytes()
    assert gc.check(lambda: (src.write_bytes(b"A = 9\n"), src.write_bytes(data)), spec) is False
    assert gc.entries("wb") == [] and "written during the run" in capsys.readouterr().err
    script = 'cp src/a.py a.keep && echo "A = 9" > src/a.py && cp a.keep src/a.py'
    _, argv = gate(repo, script)
    assert gc.run(spec, argv) == 0
    assert gc.entries("wb") == [] and "written during the run" in capsys.readouterr().err
    assert gc.check(lambda: None, spec) is False and len(gc.entries("wb")) == 1

@pytest.mark.parametrize("change", ["write_back", "retarget_back", "parent_link_back", "hop_link_back"])
def test_a_file_an_extra_watches_written_during_the_run_is_not_stored(repo, tmp_path, capsys, change):
    """A Spec.extra reads files by routes gatecache cannot name; gatecache.watch holds such a file, the file it
    leads to and each link on the way (one a link's target passes through included) to the written-during-the-run
    check, while a clean run stores."""
    data = tmp_path / "data"
    (data / "v1").mkdir(parents=True)
    (data / "v2").mkdir()
    for v in ("v1", "v2"):
        (data / v / "a.bin").write_bytes(b"same bytes")
    (tmp_path / "hop").symlink_to(data)                           # a link that cur's target passes through
    (tmp_path / "cur").symlink_to(tmp_path / "hop" / "v1")       # a folder link on the way
    (data / "v1" / "l.bin").symlink_to("a.bin")                  # a file link
    path = tmp_path / "cur" / "l.bin"
    spare = tmp_path / "spare"
    shutil.copytree(data, spare, symlinks=True)

    def extra():                                                 # reads as a corpus row does: only watch() records
        gc.watch(path)
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def during():
        if change == "write_back":
            target = data / "v1" / "a.bin"
            target.write_bytes(b"other bytes")
            target.write_bytes(b"same bytes")
        elif change == "retarget_back":
            link = data / "v1" / "l.bin"
            link.unlink()
            link.symlink_to("../v2/a.bin")
            link.unlink()
            link.symlink_to("a.bin")
        elif change == "parent_link_back":
            link = tmp_path / "cur"
            link.unlink()
            link.symlink_to(tmp_path / "hop" / "v2")
            link.unlink()
            link.symlink_to(tmp_path / "hop" / "v1")
        else:
            link = tmp_path / "hop"
            link.unlink()
            link.symlink_to(spare)
            link.unlink()
            link.symlink_to(data)
    spec = gc.Spec(gate="w", cwd=str(repo), extra=extra)
    assert gc.check(during, spec) is False
    assert gc.entries("w") == [] and "written during the run" in capsys.readouterr().err
    assert gc.check(lambda: None, spec) is False and len(gc.entries("w")) == 1
    gc.watch(str(path))                                          # outside a key: nothing to record, no error

@pytest.mark.parametrize("via", ["tool", "env_file"])
def test_a_link_gatecache_follows_retargeted_during_the_run_is_not_stored(repo, tmp_path, monkeypatch, capsys, via):
    """A tool found on PATH, or a file an env value names, behind a chain of links: the middle link pointed at
    another program for the run and back leaves every byte the key reads the same, but not that link's ctime."""
    bins = tmp_path / "bins"
    bins.mkdir()
    for name, text in (("good", "echo good"), ("other", "echo other")):
        (bins / name).write_text(f"#!/bin/sh\n{text}\n")
        (bins / name).chmod(0o755)
    (bins / "current").symlink_to("good")
    (bins / "gctool").symlink_to("current")
    if via == "tool":
        monkeypatch.setenv("PATH", f"{bins}:/usr/bin:/bin")
        spec = gc.Spec(gate="lk", cwd=str(repo), tools=["gctool"])
    else:
        monkeypatch.setenv("GC_TEST_BIN", str(bins / "gctool"))
        spec = gc.Spec(gate="lk", cwd=str(repo), env=["GC_TEST_BIN"])

    def during():
        current = bins / "current"
        current.unlink()
        current.symlink_to("other")
        current.unlink()
        current.symlink_to("good")
    assert gc.check(during, spec) is False
    assert gc.entries("lk") == [] and "written during the run" in capsys.readouterr().err
    assert gc.check(lambda: None, spec) is False and len(gc.entries("lk")) == 1

@pytest.mark.parametrize("via", ["dirs", "pkg_config", "other_checkout"])
def test_a_folder_link_retargeted_during_the_run_is_not_stored(repo, tmp_path, monkeypatch, capsys, via):
    """A folder a key lists or keys by its files (a Spec.dirs entry, a pkg-config folder, a folder in another
    checkout an env value names), reached through a link pointed at another folder for the run and back."""
    pools = tmp_path / "pools"
    for v in ("v1", "v2"):
        (pools / v).mkdir(parents=True)
        (pools / v / "chunk.bin").write_bytes(b"same bytes")
    if via == "other_checkout":
        _git(pools, "init", "-q")
        _git(pools, "add", ".")
        _git(pools, "commit", "-q", "-m", "init")
    cur = tmp_path / "cur"
    cur.symlink_to(pools / "v1")
    if via == "dirs":
        spec = gc.Spec(gate="fl", cwd=str(repo), dirs=[str(cur)])
    else:
        name = "PKG_CONFIG_PATH" if via == "pkg_config" else "GC_TEST_DIR"
        monkeypatch.setenv(name, str(cur))
        spec = gc.Spec(gate="fl", cwd=str(repo), env=[name])

    def during():
        cur.unlink()
        cur.symlink_to(pools / "v2")
        cur.unlink()
        cur.symlink_to(pools / "v1")
    assert gc.check(during, spec) is False
    assert gc.entries("fl") == [] and "written during the run" in capsys.readouterr().err
    assert gc.check(lambda: None, spec) is False and len(gc.entries("fl")) == 1

def test_a_dotdot_after_a_link_climbs_from_where_the_link_leads(repo, tmp_path):
    """one/link -> ../two/child, so one/link/../corpus is two/corpus, as the kernel resolves it: a key that
    normalised the path first would look for one/corpus and make no key at all."""
    (tmp_path / "two" / "child").mkdir(parents=True)
    (tmp_path / "two" / "corpus").mkdir()
    (tmp_path / "two" / "corpus" / "x.bin").write_bytes(b"x")
    (tmp_path / "one").mkdir()
    (tmp_path / "one" / "link").symlink_to("../two/child")
    path = os.path.join(tmp_path, "one", "link", "..", "corpus", "x.bin")
    spec = gc.Spec(gate="dd", cwd=str(repo), extra=lambda: (gc.watch(path), gc.digest(path))[1])
    assert gc.check(lambda: None, spec) is False and gc.check(lambda: None, spec) is True

def test_a_tracked_link_that_git_reads_again_keeps_one_signature(repo, capsys):
    """A tracked link git lists as changed (stat-dirty) is read by git_blob_id, a clean one through the index:
    both record the link's own lstat, so a run whose index refresh cleans it stores its PASS."""
    (repo / "src" / "l.py").symlink_to("a.py")
    _git(repo, "add", "src/l.py")
    _git(repo, "commit", "-q", "-m", "a link")
    st = os.lstat(repo / "src" / "l.py")
    os.utime(repo / "src" / "l.py", ns=(st.st_atime_ns, st.st_mtime_ns + 10**9), follow_symlinks=False)
    spec = gc.Spec(gate="ln", trees=["src"], cwd=str(repo))
    assert gc.check(lambda: _git(repo, "update-index", "-q", "--refresh"), spec) is False
    assert len(gc.entries("ln")) == 1, capsys.readouterr().err

def test_two_worktrees_of_one_tree_share_the_key(repo, tmp_path):
    other = tmp_path / "other"
    _git(repo, "worktree", "add", "-q", "--detach", str(other))
    def spec(wt):   # a tool and a probe named by the checkout's absolute path
        return gc.Spec(gate="t", trees=["src"], cwd=str(wt), tools=[f"{wt}/src/a.py"],
                       probes=[f"cat {wt}/src/a.py"])
    k1, _ = gc.key(spec(repo), ["sh", "-c", f"{repo}/x"])
    k2, _ = gc.key(spec(other), ["sh", "-c", f"{other}/x"])
    assert k1 == k2
    (other / "src" / "a.py").write_text("A = 9\n")
    k3, _ = gc.key(spec(other), ["sh", "-c", f"{other}/x"])
    assert k3 != k1

def test_an_entry_past_its_age_is_not_reused(repo, monkeypatch):
    spec, argv = gate(repo)
    assert gc.run(spec, argv) == 0
    monkeypatch.setenv("GATECACHE_MAX_AGE_S", "0")
    time.sleep(0.01)
    assert gc.run(spec, argv) == 0 and runs(repo) == 2

def test_a_forged_or_failed_entry_is_not_reused(repo):
    spec, argv = gate(repo)
    k, _ = gc.key(spec, argv)
    d = Path(gc.store_dir()) / "t"
    d.mkdir(parents=True)
    (d / f"{k}.json").write_text(json.dumps({"format": gc.FORMAT, "gate": "t", "key": k,
                                             "verdict": "FAIL", "created": time.time()}))
    assert gc.run(spec, argv) == 0 and runs(repo) == 1

def test_the_digest_memo_sees_a_same_size_same_mtime_rewrite(tmp_path, monkeypatch):
    monkeypatch.setenv("GATECACHE_DIR", str(tmp_path / "store"))
    # the racy window counts the ctime too, which utime() sets to now: open
    # the window to 0 s here, so the first digest is memoized
    monkeypatch.setattr(gc, "RACY_S", 0.0)
    f = tmp_path / "f.bin"
    f.write_bytes(b"aaaa")
    old = time.time_ns() - 10 * 10**9
    os.utime(f, ns=(old, old))
    d1 = gc.digest(str(f))
    gc._MEMO.save()
    assert gc._MEMO.get(f"sha256:{f}", os.stat(f)) == d1         # memoized: not racy
    f.write_bytes(b"bbbb")                                       # same size...
    os.utime(f, ns=(old, old))                                   # ...and the mtime put back
    assert gc.digest(str(f)) != d1                               # the ctime moved
    monkeypatch.setattr(gc, "RACY_S", 2.0)
    g = tmp_path / "fresh.bin"
    g.write_bytes(b"x")
    gc.digest(str(g))
    assert gc._MEMO.get(f"sha256:{g}", os.stat(g)) is None      # racy: hashed, not memoized

def test_check_reuses_in_process_and_verify_raises(repo, monkeypatch):
    calls = []
    spec = gc.Spec(gate="inproc", trees=["src"], cwd=str(repo))
    assert gc.check(lambda: calls.append(1), spec) is False
    assert gc.check(lambda: calls.append(1), spec) is True and len(calls) == 1

    def boom():
        raise AssertionError("real failure")
    monkeypatch.setenv("GATECACHE", "verify")
    with pytest.raises(gc.GateCacheMismatch, match="VERIFY MISMATCH inproc"):
        gc.check(boom, spec)
    monkeypatch.setenv("GATECACHE", "on")
    with pytest.raises(AssertionError, match="real failure"):
        gc.check(boom, spec)                                     # dropped: runs, fails
    assert gc.entries("inproc") == []

def test_check_does_not_store_a_pass_after_a_trapped_signal(repo):
    # the process traps SIGTERM and carries on: the check was interrupted,
    # so its PASS is not stored (and the handler still ran)
    seen = []
    old = signal.signal(signal.SIGTERM, lambda n, f: seen.append(n))
    try:
        spec = gc.Spec(gate="sig", trees=["src"], cwd=str(repo))
        assert gc.check(lambda: os.kill(os.getpid(), signal.SIGTERM), spec) is False
        assert seen == [signal.SIGTERM] and gc.entries("sig") == []
        assert gc.check(lambda: None, spec) is False and len(gc.entries("sig")) == 1
    finally:
        signal.signal(signal.SIGTERM, old)

def test_an_identical_concurrent_run_waits_and_takes_the_pass(repo):
    env = dict(os.environ, PYTHONPATH=str(HERE.parents[1] / "core"))
    log = repo.parent / "runs.log"
    cmd = [sys.executable, "-m", "rsi_core.gatecache", "run", "--gate", "c", "--tree", "src",
           "--", "sh", "-c", f'echo ran >> "{log}"; sleep 2']
    a = subprocess.Popen(cmd, cwd=repo, env=env, stderr=subprocess.PIPE, text=True)
    time.sleep(0.8)
    b = subprocess.run(cmd, cwd=repo, env=env, capture_output=True, text=True)
    assert a.wait() == 0 and b.returncode == 0
    assert runs(repo) == 1, b.stderr
    assert "waiting for its verdict" in b.stderr and "HIT c" in b.stderr

def test_the_cli_runs_a_gate_and_lists_it(repo):
    env = dict(os.environ, PYTHONPATH=str(HERE.parents[1] / "core"))
    cmd = [sys.executable, "-m", "rsi_core.gatecache"]
    r = subprocess.run([*cmd, "run", "--gate", "cli", "--tree", "src", "--", "true"],
                       cwd=repo, env=env, capture_output=True, text=True)
    assert r.returncode == 0 and "PASS stored" in r.stderr
    r = subprocess.run([*cmd, "ls"], cwd=repo, env=env, capture_output=True, text=True)
    assert r.stdout.startswith("cli ")
    r = subprocess.run([*cmd, "run", "--gate", "cli", "--tree", "src", "--", "false"],
                       cwd=repo, env=env, capture_output=True, text=True)
    assert r.returncode == 1
    r = subprocess.run([*cmd, "clear", "--gate", "cli"], cwd=repo, env=env, capture_output=True, text=True)
    assert "cleared 1" in r.stdout

@pytest.mark.skipif(not __import__("shutil").which("strace"), reason="needs strace")
def test_audit_names_an_undeclared_input(repo):
    spec = gc.Spec(gate="a", trees=["src"], cwd=str(repo))
    assert gc.audit(spec, ["cat", "src/a.py"]) == 0
    assert gc.audit(spec, ["cat", "src/a.py", "data/d.txt"]) == 1

def test_an_audit_that_could_not_trace_is_not_clean(repo, monkeypatch, tmp_path):
    # a strace that cannot attach (ptrace not permitted) traces nothing: the
    # audit must refuse (2), not report "0 undeclared inputs" (0)
    fake = tmp_path / "fakebin" / "strace"
    fake.parent.mkdir()
    fake.write_text('#!/bin/sh\necho "strace: attach: ptrace(PTRACE_SEIZE): Operation not permitted" >&2\n'
                    'while [ "$1" != -- ]; do [ "$1" = -o ] && { shift; : > "$1"; }; shift; done; shift\n'
                    'exec "$@"\n')
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}{os.pathsep}{os.environ['PATH']}")
    spec = gc.Spec(gate="a", trees=["src"], cwd=str(repo))
    assert gc.audit(spec, ["cat", "src/a.py", "data/d.txt"]) == 2

def test_env_scan_keys_the_names_the_sources_read(repo, monkeypatch):
    (repo / "src" / "k.rs").write_text('fn f() { std::env::var("MY_RUST_KNOB").ok(); }\n')
    (repo / "src" / "k.py").write_text('import os\nos.environ.get("MY_PY_KNOB")\n')
    (repo / "src" / "h.rs").write_text('fn g() { schema_or_fail("MY_HELPER_KNOB"); }\n')
    spec, argv = gate(repo, env_scan=["src"])
    assert gc.run(spec, argv) == 0 and runs(repo) == 1
    monkeypatch.setenv("MY_UNREAD_KNOB", "1")                   # read by nothing: no input
    assert gc.run(spec, argv) == 0 and runs(repo) == 1
    monkeypatch.setenv("MY_RUST_KNOB", "1")
    assert gc.run(spec, argv) == 0 and runs(repo) == 2
    monkeypatch.setenv("MY_PY_KNOB", "1")
    assert gc.run(spec, argv) == 0 and runs(repo) == 3
    monkeypatch.setenv("MY_HELPER_KNOB", "1")                   # read through a helper
    assert gc.run(spec, argv) == 0 and runs(repo) == 4
    assert gc.scan_env(["src"], repo=str(repo)) == ["MY_HELPER_KNOB", "MY_PY_KNOB", "MY_RUST_KNOB"]

def test_an_ignored_file_under_a_tree_is_keyed_but_build_outputs_are_not(repo, tmp_path):
    """A stale PASS: cudaparsers' tests read the ignored local
    corpus test_data/cubins, which no tree listing held. A bad cubin planted
    there must be a miss that runs the real (failing) check."""
    (repo / "src" / ".gitignore").write_text("corpus/\ntarget/\n__pycache__/\nlocal.bin\n")
    _git(repo, "add", "src/.gitignore")
    _git(repo, "commit", "-qm", "ignore")
    # the gate fails on a corpus file holding "bad", like a parity test
    spec, argv = gate(repo, "! grep -rqs bad src/corpus src/local.bin")
    assert gc.run(spec, argv) == 0 and runs(repo) == 1
    (repo / "src" / "corpus").mkdir()
    (repo / "src" / "corpus" / "x.cubin").write_text("bad\n")   # planted in an ignored dir
    assert gc.run(spec, argv) == 1 and runs(repo) == 2           # a miss, and the real verdict
    (repo / "src" / "corpus" / "x.cubin").write_text("good\n")
    assert gc.run(spec, argv) == 0 and runs(repo) == 3
    assert gc.run(spec, argv) == 0 and runs(repo) == 3           # reused
    (repo / "src" / "local.bin").write_text("bad\n")             # an ignored file, not a dir
    assert gc.run(spec, argv) == 1 and runs(repo) == 4
    (repo / "src" / "local.bin").unlink()
    assert gc.run(spec, argv) == 0 and runs(repo) == 4           # back to the stored inputs
    # build and bytecode outputs are no inputs: writing them is no miss
    for out in ("src/target/debug/x", "src/__pycache__/a.cpython-312.pyc", "src/corpus/__pycache__/c"):
        (repo / out).parent.mkdir(parents=True, exist_ok=True)
        (repo / out).write_text("bad\n")
    assert gc.run(spec, argv) == 0 and runs(repo) == 4

def test_an_ignored_link_under_a_tree_is_followed_or_keyed_dangling(repo, tmp_path):
    (repo / "src" / ".gitignore").write_text("corpus\n")
    _git(repo, "add", "src/.gitignore")
    _git(repo, "commit", "-qm", "ignore")
    outside = tmp_path / "big_corpus"
    outside.mkdir()
    (outside / "a.cubin").write_text("1\n")
    (repo / "src" / "corpus").symlink_to(outside)                 # the whole dir is a link
    spec, argv = gate(repo)
    k0 = gc.key(spec, argv)[0]
    (outside / "a.cubin").write_text("2\n")                      # an edit behind the link
    k1 = gc.key(spec, argv)[0]
    assert k1 != k0
    (outside / "sub").mkdir()
    (outside / "sub" / "link_back").symlink_to(outside)          # a cycle is walked once
    (outside / "sub" / "b.cubin").write_text("3\n")
    k2 = gc.key(spec, argv)[0]
    assert k2 != k1
    (repo / "src" / "corpus").unlink()
    (repo / "src" / "corpus").symlink_to(tmp_path / "gone")      # a dangling link
    k3 = gc.key(spec, argv)[0]
    (repo / "src" / "corpus").unlink()
    assert gc.key(spec, argv)[0] not in (k0, k1, k2, k3)         # absent: yet another key
    assert len({k0, k1, k2, k3}) == 4

def test_a_dangling_link_is_not_an_absent_file(repo, tmp_path):
    # RowCache::resolve_path refuses a broken row_cache.bin alias beside the
    # .zst it would take when the alias is absent
    spec, argv = gate(repo, files=["build/row_cache.bin"])
    absent = gc.key(spec, argv)[0]
    (repo / "build").mkdir()
    (repo / "build" / "row_cache.bin").symlink_to(tmp_path / "nowhere")
    assert gc.key(spec, argv)[0] != absent
    spec, argv = gate(repo, files_from=["printf 'build/row_cache.bin\\n'"])
    dangling = gc.key(spec, argv)[0]
    (repo / "build" / "row_cache.bin").unlink()
    assert gc.key(spec, argv)[0] != dangling

def test_an_env_dir_in_another_checkout_keys_its_files(repo, monkeypatch, tmp_path):
    """SASS_ISA_ROOT or a PYTHONPATH entry naming another checkout: an edit
    there changes what the gate imports, so it is a miss."""
    other = tmp_path / "other"
    (other / "tools").mkdir(parents=True)
    (other / "tools" / "t.py").write_text("X = 1\n")
    _git(other, "init", "-q")
    _git(other, "add", ".")
    _git(other, "commit", "-qm", "init")
    for name, value in (("SASS_ISA_TOOLS", str(other / "tools")),
                        ("PYTHONPATH", f"{repo / 'src'}{os.pathsep}{other / 'tools'}")):
        monkeypatch.setenv(name, value)
        spec, argv = gate(repo)
        k0 = gc.key(spec, argv)[0]
        (other / "tools" / "t.py").write_text("X = 2\n")                 # a worktree edit
        k1 = gc.key(spec, argv)[0]
        (other / "tools" / "new.py").write_text("")                      # an untracked file
        k2 = gc.key(spec, argv)[0]
        assert len({k0, k1, k2}) == 3, name
        (other / "tools" / "new.py").unlink()
        (other / "tools" / "t.py").write_text("X = 1\n")
        assert gc.key(spec, argv)[0] == k0, name
        monkeypatch.delenv(name)
    # a directory in this repo is its trees' job, and one in no checkout is
    # keyed by name: neither reads a listing
    monkeypatch.setenv("SASS_ISA_TOOLS", str(repo / "data"))
    k0 = gc.key(*gate(repo))[0]
    (repo / "data" / "d.txt").write_text("changed\n")
    assert gc.key(*gate(repo))[0] == k0

def test_an_idle_lock_with_no_entry_is_pruned_but_never_a_held_one(repo, monkeypatch):
    import fcntl
    spec, argv = gate(repo, "exit 1")
    assert gc.run(spec, argv) == 1                               # a failure leaves its lock
    d = Path(gc._gate_dir("t"))
    locks = list(d.glob("*.lock"))
    assert len(locks) == 1
    gc._prune("t")
    assert locks[0].exists()                                     # not idle yet
    monkeypatch.setattr(gc, "LOCK_IDLE_S", -1)
    fd = os.open(locks[0], os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX)                               # a run holds it
    try:
        gc._prune("t")
        assert locks[0].exists()
    finally:
        os.close(fd)
    gc._prune("t")
    assert not locks[0].exists()
    # a lock beside a stored PASS stays
    spec, argv = gate(repo)
    assert gc.run(spec, argv) == 0
    assert len(list(d.glob("*.lock"))) == 1 and len(gc.entries("t")) == 1

def test_a_lock_pruned_under_a_waiting_run_is_opened_again(repo):
    """A pruner may unlink a key lock (holding it) after a second run opened
    it: that run must not go ahead on the unlinked inode while a third locks
    the new file. It notices and opens the path again."""
    import fcntl
    import threading
    d = Path(gc._gate_dir("t"))
    d.mkdir(parents=True)
    path = d / "k.lock"
    fd = os.open(path, os.O_RDWR | os.O_CREAT)
    fcntl.flock(fd, fcntl.LOCK_EX)
    seen = {}

    def waiter():
        with gc._key_lock("t", "k"):
            probe = os.open(path, os.O_RDWR)
            try:
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                seen["held"] = False                             # the path's file was free
            except BlockingIOError:
                seen["held"] = True
            finally:
                os.close(probe)
    t = threading.Thread(target=waiter)
    t.start()
    time.sleep(0.5)                                               # the waiter blocks on the old inode
    os.unlink(path)                                               # the pruner, holding it, unlinks it
    os.close(fd)
    t.join(10)
    assert seen == {"held": True}

def test_an_env_dir_in_a_checkout_that_holds_this_repo_is_keyed_by_name(tmp_path, monkeypatch):
    # a dotfiles repo at $HOME holds the repo, ~/.cargo and ~/bin: listing
    # all of it on every key would be slow and no code the gate imports
    home = tmp_path / "home"
    (home / ".cargo").mkdir(parents=True)
    (home / ".cargo" / "env").write_text("x\n")
    _git(home, "init", "-q")
    _git(home, "add", ".cargo/env")
    _git(home, "commit", "-qm", "dotfiles")
    r = home / "code" / "repo"
    (r / "src").mkdir(parents=True)
    (r / "src" / "a.py").write_text("")
    _git(r, "init", "-q")
    _git(r, "add", ".")
    _git(r, "commit", "-qm", "init")
    monkeypatch.setenv("GATECACHE_DIR", str(tmp_path / "store"))
    monkeypatch.setenv("CARGO_HOME", str(home / ".cargo"))
    spec = gc.Spec(gate="t", trees=["src"], cwd=str(r))
    k0 = gc.key(spec, ["true"])[0]
    (home / ".cargo" / "env").write_text("y\n")
    assert gc.key(spec, ["true"])[0] == k0

def test_a_link_retargeted_to_same_bytes_is_a_miss(repo, tmp_path):
    # RowCache::resolve_path refuses a row_cache.bin alias that resolves to
    # another file than its .zst sibling, however alike their bytes
    for f in ("a", "b"):
        (tmp_path / f).write_bytes(b"same bytes")
    (repo / "build").mkdir()
    link = repo / "build" / "row_cache.bin"
    link.symlink_to(tmp_path / "a")
    for kw in ({"files": ["build/row_cache.bin"]}, {"files_from": ["printf 'build/row_cache.bin\\n'"]}):
        spec, argv = gate(repo, **kw)
        k0 = gc.key(spec, argv)[0]
        link.unlink()
        link.symlink_to(tmp_path / "b")
        assert gc.key(spec, argv)[0] != k0, kw
        link.unlink()
        link.symlink_to(tmp_path / "a")

def test_a_virtualenv_under_a_tree_is_not_walked(repo):
    (repo / "src" / ".gitignore").write_text("venv/\ndata/\n")
    _git(repo, "add", "src/.gitignore")
    _git(repo, "commit", "-qm", "ignore")
    venv = repo / "src" / "venv"
    (venv / "lib").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\n")
    spec, argv = gate(repo)
    k0 = gc.key(spec, argv)[0]
    (venv / "lib" / "pkg.py").write_text("x = 1\n")                # a package update
    assert gc.key(spec, argv)[0] == k0
    (repo / "src" / "data").mkdir()
    (repo / "src" / "data" / "d.bin").write_text("1\n")            # an ignored data file is keyed
    assert gc.key(spec, argv)[0] != k0

def test_an_ignored_file_in_an_env_named_checkout_is_keyed(repo, monkeypatch, tmp_path):
    other = tmp_path / "other"
    (other / "tools").mkdir(parents=True)
    (other / "tools" / "t.py").write_text("X = 1\n")
    (other / ".gitignore").write_text("gen/\n")
    _git(other, "init", "-q")
    _git(other, "add", ".")
    _git(other, "commit", "-qm", "init")
    (other / "tools" / "gen").mkdir()
    (other / "tools" / "gen" / "mod.py").write_text("Y = 1\n")        # an ignored generated module
    monkeypatch.setenv("PYTHONPATH", str(other / "tools"))
    spec, argv = gate(repo)
    k0 = gc.key(spec, argv)[0]
    (other / "tools" / "gen" / "mod.py").write_text("Y = 2\n")
    assert gc.key(spec, argv)[0] != k0

def test_two_links_to_one_ignored_dir_and_a_self_loop_are_keyed(repo, tmp_path):
    # a second link to an already-walked directory is a new corpus entry the
    # tests read (a .cubin that is a directory fails them); a link to itself
    # is a broken entry, not a reason to give up the key
    (repo / "src" / ".gitignore").write_text("corpus/\n")
    _git(repo, "add", "src/.gitignore")
    _git(repo, "commit", "-qm", "ignore")
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "a.cubin").write_text("1\n")
    corpus = repo / "src" / "corpus"
    corpus.mkdir()
    (corpus / "a_alias").symlink_to(shared)
    spec, argv = gate(repo)
    k0 = gc.key(spec, argv)[0]
    (corpus / "z_bad.cubin").symlink_to(shared)
    k1 = gc.key(spec, argv)[0]
    assert k1 != k0
    (corpus / "loop").symlink_to(corpus / "loop")
    k2 = gc.key(spec, argv)[0]                                    # no OSError, and keyed
    assert k2 != k1
    (tmp_path / "empty").mkdir()
    (corpus / "empty.cubin").symlink_to(tmp_path / "empty")       # a link to an empty directory
    k3 = gc.key(spec, argv)[0]
    assert k3 != k2
    (corpus / "pycache_only" / "__pycache__").mkdir(parents=True)  # a leftover real dir: no entry
    assert gc.key(spec, argv)[0] == k3
    (corpus / "z_empty.cubin").mkdir()                             # an empty real dir is an entry
    assert gc.key(spec, argv)[0] != k3

def test_an_unbounded_ignored_walk_refuses(repo, monkeypatch, capsys):
    (repo / "src" / ".gitignore").write_text("corpus/\n")
    _git(repo, "add", "src/.gitignore")
    _git(repo, "commit", "-qm", "ignore")
    (repo / "src" / "corpus").mkdir()
    for i in range(5):
        (repo / "src" / "corpus" / f"{i}.bin").write_text("")
    monkeypatch.setattr(gc, "IGNORED_MAX_ENTRIES", 3)
    spec, argv = gate(repo)
    with pytest.raises(gc.GateCacheError):
        gc.key(spec, argv)
    for i in range(5):                                             # entries met, not recorded, count
        (repo / "src" / "corpus" / f"{i}.bin").unlink()
        (repo / "src" / "corpus" / f"d{i}" / "__pycache__").mkdir(parents=True)
    with pytest.raises(gc.GateCacheError):
        gc.key(spec, argv)
    for i in range(5):                                             # skipped names count too
        (repo / "src" / "corpus" / f"d{i}" / "__pycache__").rmdir()
        (repo / "src" / "corpus" / f"d{i}").rmdir()
        (repo / "src" / "corpus" / f"{i}.pyc").write_text("")
    with pytest.raises(gc.GateCacheError):
        gc.key(spec, argv)
    assert gc.run(spec, argv) == 0 and gc.entries("t") == []    # runs, uncached
    assert "no key" in capsys.readouterr().err

def test_an_ignored_dir_that_cannot_be_listed_gives_no_key(repo, capsys):
    # a directory under an ignored tree that cannot be listed may hold what the gate reads: its
    # error escapes, as os.listdir's did, and the gate runs uncached rather than store a PASS that
    # a change inside it would outlive
    if os.geteuid() == 0:
        pytest.skip("root lists a directory without read permission")
    (repo / "src" / ".gitignore").write_text("corpus/\n")
    _git(repo, "add", "src/.gitignore")
    _git(repo, "commit", "-qm", "ignore")
    hidden = repo / "src" / "corpus" / "hidden"
    hidden.mkdir(parents=True)
    (hidden / "a.cubin").write_text("1\n")
    hidden.chmod(0o300)                                            # searchable, not listable
    try:
        with pytest.raises(PermissionError):
            gc.ignored_files(["src"], repo=str(repo))
        spec, argv = gate(repo)
        assert gc.run(spec, argv) == 0 and runs(repo) == 1 and gc.entries("t") == []
        assert "no key" in capsys.readouterr().err
    finally:
        hidden.chmod(0o755)

def test_an_ignored_entry_gone_since_its_directory_was_listed_is_left_out(repo, monkeypatch):
    # a file listed in an ignored directory and gone before its stat leaves no entry, as the stat
    # and readlink of it found nothing; a dangling link keeps its text
    (repo / "src" / ".gitignore").write_text("corpus/\n")
    _git(repo, "add", "src/.gitignore")
    _git(repo, "commit", "-qm", "ignore")
    corpus = repo / "src" / "corpus"
    corpus.mkdir()
    (corpus / "gone.bin").write_text("x\n")
    (corpus / "dangling").symlink_to(repo / "nowhere")
    real_scandir = os.scandir

    def scandir_then_remove(fd):
        with real_scandir(fd) as it:
            listing = list(it)
        if any(e.name == "gone.bin" for e in listing):
            (corpus / "gone.bin").unlink()             # gone after the listing, before its stat
        return _Listing(listing)
    monkeypatch.setattr(os, "scandir", scandir_then_remove)
    got = gc.ignored_files(["src"], repo=str(repo))
    assert got == {"src/corpus/dangling": "broken:" + str(repo / "nowhere")}

class _Listing(list):
    """A finished os.scandir listing that a with statement can hold, as the iterator it stands for."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

def _corpus_with_a_link(repo, target):
    (repo / "src" / ".gitignore").write_text("corpus/\n")
    _git(repo, "add", "src/.gitignore")
    _git(repo, "commit", "-qm", "ignore")
    corpus = repo / "src" / "corpus"
    corpus.mkdir()
    (corpus / "l").symlink_to(target)
    return corpus


def _act_before_the_second_open(monkeypatch, corpus, act):
    """Run ``act`` once, after the walk of ``corpus`` has listed it and before it opens the link."""
    real_walk = treewalk.walk_tree
    pops = []

    def before_each_open():
        pops.append(1)
        if len(pops) == 2:
            act()

    def walk(path, **kwargs):
        if path == str(corpus):
            kwargs["on_dir_check"] = before_each_open
        return real_walk(path, **kwargs)
    monkeypatch.setattr(treewalk, "walk_tree", walk)
    return pops


@pytest.mark.parametrize("link_goes_too", [False, True])
def test_an_ignored_link_whose_target_goes_before_it_is_walked_gives_no_key(repo, tmp_path, monkeypatch,
                                                                            link_goes_too):
    # a directory link classed while its target was there, the target removed before the walk
    # opens it, with or without the link: the old walk's listdir raised and the gate ran uncached.
    # It is never keyed as the live link it was, whose key equals the one stored while its target
    # was an empty directory.
    target = tmp_path / "external"
    target.mkdir()
    corpus = _corpus_with_a_link(repo, target)

    def remove():
        target.rmdir()
        if link_goes_too:
            (corpus / "l").unlink()
    pops = _act_before_the_second_open(monkeypatch, corpus, remove)
    with pytest.raises(FileNotFoundError):
        gc.ignored_files(["src"], repo=str(repo))
    assert len(pops) == 2


def test_an_ignored_link_retargeted_before_it_is_walked_is_walked_where_it_leads_now(repo, tmp_path,
                                                                                    monkeypatch):
    # the link led to an empty directory when its parent was listed and leads to a full one by the
    # time the walk opens it. The old walk listed through the link, so it keyed the full one's
    # file. A walk that opened the place the link led before would key the link with no contents.
    empty, full = tmp_path / "empty", tmp_path / "full"
    empty.mkdir()
    full.mkdir()
    (full / "h").write_text("changed")
    corpus = _corpus_with_a_link(repo, empty)

    def retarget():
        (corpus / "l").unlink()
        (corpus / "l").symlink_to(full)
    pops = _act_before_the_second_open(monkeypatch, corpus, retarget)
    keyed = gc.ignored_files(["src"], repo=str(repo))
    assert len(pops) == 2                     # the corpus and the directory the link leads to
    assert [k for k in keyed if k.endswith(os.path.join("l", "h"))], sorted(keyed)

def test_an_ignored_link_is_keyed_with_the_text_read_before_its_target_is_listed(repo, tmp_path, monkeypatch):
    # the link is moved to another directory after the walk listed where it led. The old walk read a
    # link's text before its listdir, so its key named the directory whose contents it keyed. A key
    # that named the new target beside the old one's contents could equal one stored for the new
    # target while it held nothing.
    one, two = tmp_path / "t_one", tmp_path / "t_two"
    one.mkdir()
    two.mkdir()
    corpus = _corpus_with_a_link(repo, one)
    real_walk = treewalk.walk_tree

    def walk(path, **kwargs):
        for entry in real_walk(path, **kwargs):
            if entry.kind == "dir" and entry.rel == "l":       # its target is listed by now
                (corpus / "l").unlink()
                (corpus / "l").symlink_to(two)
            yield entry
    monkeypatch.setattr(treewalk, "walk_tree", walk)
    keyed = gc.ignored_files(["src"], repo=str(repo))
    of_the_link = [value for key, value in keyed.items() if key.endswith(os.sep + "l")]
    assert len(of_the_link) == 1, sorted(keyed)
    assert str(one) in of_the_link[0] and str(two) not in of_the_link[0], of_the_link


def test_an_ignored_link_is_read_when_its_turn_comes_after_its_sibling_files(repo, tmp_path, monkeypatch):
    # the link is moved while a file beside it is hashed. The old walk read a link's text when it
    # came to the link and listed it at once, so the text and the contents were the new target's.
    # A walk that read every link of a directory before hashing its files would key the old
    # target's text beside the new target's contents.
    one, two = tmp_path / "t_one", tmp_path / "t_two"
    one.mkdir()
    two.mkdir()
    (two / "h").write_text("h")
    corpus = _corpus_with_a_link(repo, one)
    (corpus / "a").write_text("a")
    real_identity = gc.file_identity

    def identity(path, *args, **kwargs):
        if os.path.basename(str(path)) == "a":
            (corpus / "l").unlink()
            (corpus / "l").symlink_to(two)
        return real_identity(path, *args, **kwargs)
    monkeypatch.setattr(gc, "file_identity", identity)
    keyed = gc.ignored_files(["src"], repo=str(repo))
    of_the_link = [value for key, value in keyed.items() if key.endswith(os.sep + "l")]
    assert len(of_the_link) == 1, sorted(keyed)
    assert str(two) in of_the_link[0] and str(one) not in of_the_link[0], of_the_link
    assert [key for key in keyed if key.endswith(os.path.join("l", "h"))], sorted(keyed)


def test_ignored_files_keeps_the_order_of_the_old_walk(repo):
    # the recursive walk before treewalk keyed a directory's entries by name, each subdirectory's
    # own at its place: a/f before z. The digest sorts its keys, so no stored value depends on it.
    (repo / "src" / ".gitignore").write_text("corpus/\n")
    _git(repo, "add", "src/.gitignore")
    _git(repo, "commit", "-qm", "ignore")
    corpus = repo / "src" / "corpus"
    (corpus / "a").mkdir(parents=True)
    (corpus / "a" / "f").write_text("f\n")
    (corpus / "z").write_text("z\n")
    got = gc.ignored_files(["src"], repo=str(repo))
    assert [p for p in got if p.startswith("src/corpus/")] == ["src/corpus/a/f", "src/corpus/z"]

def test_an_untracked_link_to_a_corpus_dir_keys_what_it_holds(repo, tmp_path):
    # cudaparsers' `cubins/` rule ignores a directory, not a link: a cubins
    # link to an external corpus is untracked, and git keys only its text
    (repo / "src" / ".gitignore").write_text("cubins/\n")
    _git(repo, "add", "src/.gitignore")
    _git(repo, "commit", "-qm", "ignore")
    corpus = tmp_path / "external"
    corpus.mkdir()
    (corpus / "a.cubin").write_text("1\n")
    (repo / "src" / "cubins").symlink_to(corpus)
    spec, argv = gate(repo, "! grep -qs bad src/cubins/a.cubin")
    assert gc.run(spec, argv) == 0 and runs(repo) == 1
    (corpus / "a.cubin").write_text("bad\n")
    assert gc.run(spec, argv) == 1 and runs(repo) == 2

def test_an_empty_ignored_dir_git_lists_reads_like_none(repo):
    # an empty local corpus dir supplies nothing: checkouts with and without
    # one share the key (an empty dir inside a corpus is an entry: see
    # test_two_links_to_one_ignored_dir_and_a_self_loop_are_keyed)
    (repo / "src" / ".gitignore").write_text("cubins/\n")
    _git(repo, "add", "src/.gitignore")
    _git(repo, "commit", "-qm", "ignore")
    spec, argv = gate(repo)
    k0 = gc.key(spec, argv)[0]
    (repo / "src" / "cubins").mkdir()
    assert gc.key(spec, argv)[0] == k0
    (repo / "src" / "cubins" / "x.cubin").mkdir()
    assert gc.key(spec, argv)[0] != k0

@pytest.mark.skipif(sys.platform == "darwin", reason="the file case reads as unchanged on macOS; Linux runs it")
@pytest.mark.parametrize("tracked", [True, False])
@pytest.mark.parametrize("kind", ["file", "dir"])
def test_a_link_to_outside_the_repo_keys_what_it_leads_to(repo, tmp_path, tracked, kind):
    # git keys a link by its text; a gate reads the bytes behind it
    ext = tmp_path / "ext"
    if kind == "dir":
        ext.mkdir()
        target, data = ext, ext / "x.cubin"
    else:
        target = data = ext
    data.write_text("good\n")
    (repo / "src" / "link").symlink_to(target)
    if tracked:
        _git(repo, "add", "src/link")
        _git(repo, "commit", "-qm", "link")
    spec, argv = gate(repo, "! grep -rqs bad src/link/ src/link")
    assert gc.run(spec, argv) == 0 and runs(repo) == 1
    assert gc.run(spec, argv) == 0 and runs(repo) == 1
    data.write_text("bad\n")
    assert gc.run(spec, argv) == 1 and runs(repo) == 2

def test_the_cap_counts_git_listed_skipped_names(repo, monkeypatch):
    (repo / "src" / ".gitignore").write_text("*.pyc\n")
    _git(repo, "add", "src/.gitignore")
    _git(repo, "commit", "-qm", "ignore")
    for i in range(5):
        (repo / "src" / f"{i}.pyc").write_text("")               # listed by git one by one
    monkeypatch.setattr(gc, "IGNORED_MAX_ENTRIES", 3)
    with pytest.raises(gc.GateCacheError):
        gc.key(*gate(repo))
    monkeypatch.setattr(gc, "IGNORED_MAX_ENTRIES", 6)             # 5 names + the link pass: counted once
    gc.key(*gate(repo))

def test_a_link_text_and_an_exec_bit_are_keyed(repo, tmp_path):
    (repo / "src" / ".gitignore").write_text("local/\n")
    _git(repo, "add", "src/.gitignore")
    _git(repo, "commit", "-qm", "ignore")
    (repo / "src" / "local").mkdir()
    (repo / "src" / "local" / "data").write_text("d\n")
    (repo / "src" / "local" / "alias").symlink_to("data")
    (repo / "build").mkdir()
    (repo / "build" / "tool").write_text("#!/bin/sh\n")
    for spec, argv in (gate(repo), gate(repo, files=["build/tool"])):
        k0 = gc.key(spec, argv)[0]
        (repo / "src" / "local" / "alias").unlink()
        (repo / "src" / "local" / "alias").symlink_to("./data")         # same file, other text
        k1 = gc.key(spec, argv)[0]
        (repo / "src" / "local" / "alias").unlink()
        (repo / "src" / "local" / "alias").symlink_to("data")
        (repo / "src" / "local" / "data").chmod(0o755)                  # an exec bit
        (repo / "build" / "tool").chmod(0o755)
        k2 = gc.key(spec, argv)[0]
        (repo / "src" / "local" / "data").chmod(0o644)
        (repo / "build" / "tool").chmod(0o644)
        assert gc.key(spec, argv)[0] == k0
        if spec.files:
            assert k2 != k0                                             # the declared file's bit
        else:
            assert len({k0, k1, k2}) == 3

def test_the_runners_progress_file_is_not_an_input_even_while_it_grows(repo, tmp_path, monkeypatch, capsys):
    """testing/tier.py gives every pytest leg RSI_PROGRESS_FILE (a file the plugin appends to as tests start and end).
    An RSI_ value is keyed, and a value that names a file adds that file's identity: a gate whose run overlaps other
    tests appending to it saw the key move during the run, stored no PASS, and every reuse test went red."""
    progress = tmp_path / "leg.progress"
    progress.write_text("C\ta\n")
    monkeypatch.setenv("RSI_PROGRESS_FILE", str(progress))
    monkeypatch.setenv("RSI_PROGRESS_OWNER", "4242")
    spec, argv = gate(repo, script=f'echo "S\\tb" >> "{progress}"')            # the run itself appends to it
    assert gc.run(spec, argv) == 0 and runs(repo) == 1
    assert "PASS stored" in capsys.readouterr().err
    progress.write_text(progress.read_text() + "R\tb\n")                       # and so does everything between runs
    monkeypatch.setenv("RSI_PROGRESS_OWNER", "9999")                           # another leg's runner
    assert gc.run(spec, argv) == 0 and runs(repo) == 1                          # reused
    assert "HIT t: PASS reused" in capsys.readouterr().err

def test_every_per_run_scratch_name_the_runner_exports_is_volatile():
    """The names testing/tier.py and testing/rsi_pytest.py set per leg or per session must be in VOLATILE."""
    for name in ("RSI_PROGRESS_FILE", "RSI_PROGRESS_OWNER", "TIER_RUN_DIR", "TMPDIR", "SYNTH_TMP"):
        assert name in gc.VOLATILE, name

def test_a_test_run_dir_that_gains_files_mid_run_is_not_an_input(repo, tmp_path, monkeypatch, capsys):
    """core/rsi_core/testrun.py exports RSI_TEST_RUN_DIR (one scratch dir per test run, a fresh value each run) into
    every pytest process and nested run, and workers create files under it while a cached run is in flight. RSI_ is a
    keyed family: that value, and what it names, must not be part of a key (the c11 progress-file bug, again)."""
    run_dir = tmp_path / "rsi-test-runs" / "123-456-aaaa"
    run_dir.mkdir(parents=True)
    (run_dir / "a").write_text("x")
    monkeypatch.setenv("RSI_TEST_RUN_DIR", str(run_dir))
    spec, argv = gate(repo, script=f'echo y > "{run_dir}/gained-during-the-run"')      # the run itself adds a file
    assert gc.run(spec, argv) == 0 and runs(repo) == 1
    assert "PASS stored" in capsys.readouterr().err
    (run_dir / "gained-between-runs").write_text("z")
    other = tmp_path / "rsi-test-runs" / "789-012-bbbb"                                 # and another run's value
    other.mkdir()
    monkeypatch.setenv("RSI_TEST_RUN_DIR", str(other))
    assert gc.run(spec, argv) == 0 and runs(repo) == 1
    assert "HIT t: PASS reused" in capsys.readouterr().err

def test_an_unset_registry_addition_keeps_the_key(repo, monkeypatch):
    """Registering a knob nobody sets moves no key: an unset name is not hash
    material (a set one is, even when empty): once
    31 new env.tsv rows, all unset, changed every gate's key."""
    spec, argv = gate(repo)
    base = list(gc._registered_env())
    monkeypatch.delenv("KG_NOT_A_KNOB_UNSET_X", raising=False)
    k0, _ = gc.key(spec, argv)
    monkeypatch.setattr(gc, "_registered_env", lambda: base + ["KG_NOT_A_KNOB_UNSET_X"])
    k1, _ = gc.key(spec, argv)
    assert k1 == k0
    # control: set (even to empty) it is an input, and unset differs from empty
    monkeypatch.setenv("KG_NOT_A_KNOB_UNSET_X", "")
    k2, _ = gc.key(spec, argv)
    monkeypatch.setenv("KG_NOT_A_KNOB_UNSET_X", "1")
    k3, _ = gc.key(spec, argv)
    assert len({k0, k2, k3}) == 3

#: kg-memgate's admission and caps: where and how big a run may be, not what it tests
MEMGATE_NAMES = ("KG_MEM_MAX_GB", "KG_SWAP_MAX_GB", "KG_MEM_FLOOR_GB", "KG_MEM_SCOPE",
                 "RSI_GB_PER_WORKER")

def test_memgate_caps_are_volatile():
    for name in MEMGATE_NAMES:
        assert name in gc.VOLATILE, name

def test_a_memory_cap_change_reuses_a_pass(repo, monkeypatch, capsys):
    spec, argv = gate(repo)
    monkeypatch.setenv("KG_MEM_MAX_GB", "32")
    monkeypatch.setenv("RSI_GB_PER_WORKER", "2")
    assert gc.run(spec, argv) == 0 and runs(repo) == 1
    assert "PASS stored" in capsys.readouterr().err
    monkeypatch.setenv("KG_MEM_MAX_GB", "56")
    monkeypatch.setenv("RSI_GB_PER_WORKER", "4")
    assert gc.run(spec, argv) == 0 and runs(repo) == 1
    assert "HIT t: PASS reused" in capsys.readouterr().err

def launch_env(tmp_path, n: int) -> dict:
    """What launch ``n`` adds to the environment when a gate runs as a systemd user service, through
    kg-memgate's scope and slot: each of these names takes a new value at each launch or manager start."""
    watch = tmp_path / "cgroup" / f"run-p{900 + n}-i{n}.service" / "memory.pressure"
    watch.parent.mkdir(parents=True)
    watch.write_text(f"some avg10=0.0{n} avg60=0.00 avg300=0.00 total={n}\n")
    return {"INVOCATION_ID": f"{n:032x}", "JOURNAL_STREAM": f"10:263683484{n}",
            "SYSTEMD_EXEC_PID": str(870440 + n), "MANAGERPID": str(3312200 + n),
            "MANAGERPIDFDID": str(330376120 + n), "MEMORY_PRESSURE_WATCH": str(watch),
            "MEMORY_PRESSURE_WRITE": f"some {n}00000 2000000", "KG_FULLSUITE_SLOT": str(n % 2),
            "TRIGGER_UNIT": f"gate-{n}.timer", "TRIGGER_PATH": f"/run/gate-{n}",
            "TRIGGER_TIMER_REALTIME_USEC": str(1792034536675514 + n),
            "TRIGGER_TIMER_MONOTONIC_USEC": str(5425951 + n)}

def test_a_launch_under_another_systemd_unit_keys_the_same(repo, monkeypatch, tmp_path):
    """A gate whose sources read a launch's names keys them (sass-isa/tools/rebind/receipt.py spells
    INVOCATION_ID and JOURNAL_STREAM): each launch under a new unit would miss. They name no input;
    a variable that can change a verdict still moves the key."""
    launches = [launch_env(tmp_path, n) for n in (1, 2)]
    (repo / "src" / "launch.py").write_text(
        "import os\n" + "".join(f"os.environ.get({n!r})\n" for n in sorted(launches[0])))
    spec, argv = gate(repo, env_scan=["src"])
    keys = []
    for launch in launches:
        for k, v in launch.items():
            monkeypatch.setenv(k, v)
        keys.append(gc.key(spec, argv))
    (a, man_a), (b, man_b) = keys
    assert a == b, sorted(n for n in set(man_a["env"]) | set(man_b["env"]) if man_a["env"].get(n) != man_b["env"].get(n))
    (tmp_path / "lib").mkdir()
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "lib"))
    assert gc.key(spec, argv)[0] != b
