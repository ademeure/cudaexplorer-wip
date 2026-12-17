"""rsi_pytest: the repo's one pytest plugin (-p rsi_pytest): tier markers, zero work and selected
skips fail, known reds only as strict KI xfails, timing/optin/durations filters, the Modal deploy
nets and the signal guard (testing/README.md, "The rules the plugin enforces"). test_rsi_pytest.py
proves that removing any line tagged ``# guard: <name>`` turns a named control red."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import time
import warnings
import tomllib
from collections import OrderedDict
from pathlib import Path

import pytest

# Under pytest, an in-repo import of a module's old KernelBox path fails loudly, so no old
# spelling survives in the repo (kernelbox/_moved.py). KG_MOVED_STRICT=0 turns it off.
os.environ.setdefault("KG_MOVED_STRICT", "1")

TIERS = ("cpu", "corpus", "gpu", "modal", "browser")
RANK = ("modal", "gpu", "browser", "corpus", "cpu")  # most demanding first
FIXTURE_TIER = {"kbox_boundary": "gpu", "browser": "browser", "sched_bundle": "corpus",
                "corpus_root": "corpus", "modal_app": "modal"}
# A known-red reason starts with a bug id: letters, then at least one digit.
# A GitHub issue number (`#1234`) is a bug id too: new known reds cite their issue.
BUG_ID = re.compile(r"#\d+(?!\w)|[A-Za-z][\w.#/-]*\d")
LEAD_ID = re.compile(r"#\d+|[A-Za-z][\w.#/-]*[\w#/]")
# the ids docs/KNOWN_ISSUES.md defines: a `### KI-<n> ...` or `### #<issue> ...` heading, a `| KI-<n> |`
# table row, and the issue number a `| KI-<n> | #<issue> |` row maps an older id to
DEFINED_ID = re.compile(r"^(?:#+[ \t]+|\|[ \t]*)(KI-\d+[a-z]?|#\d+)\b", re.M)
MAPPED_ID = re.compile(r"^\|[ \t]*(KI-\d+[a-z]?)[ \t]*\|[ \t]*(#\d+)\b", re.M)
MAPPED_ROW_LINE = re.compile(r"^\|[ \t]*KI-\d+[a-z]?[ \t]*\|[ \t]*#\d+\b.*$", re.M)
_START = pytest.StashKey[float]()
_KNOWN = pytest.StashKey[object]()
_UNITS = pytest.StashKey[object]()
_RECORDED = pytest.StashKey[dict]()
_RECORDED_TIERS = pytest.StashKey[dict]()   # {node id: the tier that owns the test}, beside _RECORDED
_LOAD = pytest.StashKey[object]()    # the box's load per core when a recording run started (or None)
_SPEED = pytest.StashKey[list]()     # [tests deselected by --fast/--slow, their recorded seconds]
_ROTATED = pytest.StashKey[list]()   # [tests deselected by --rotate, their recorded seconds]
_TIMING_LEG = pytest.StashKey[object]()   # a --timing defer leg's _timing_leg_record (None: a filter refused)
#: [tests collected, [(filter, tests it deselected), ...], tests left]: what the
#: plugin's own filters did to the run (an xdist worker's, on the controller)
_FILTERED = pytest.StashKey[list]()
_DURATIONS = pytest.StashKey[dict]()
_LOAD_START = pytest.StashKey[object]()   # the box's 1-minute load when the run began (None: unknown)
#: the declared timing count an xdist worker found wrong: its UsageError would reach the controller as a bare
#: crash, so the controller says it and fails the run (pytest_testnodedown, pytest_sessionfinish)
_MISCOUNT = pytest.StashKey[str]()
#: tests whose tier their unit's units.toml row does not declare: no make check* target runs them,
#: handed from an xdist worker to the controller like _MISCOUNT
_UNDECLARED = pytest.StashKey[str]()
#: the xdist workers that went down before they ended their session, each "gwN (why)": a worker that exits in its
#: session's cleanup, after its tests passed, leaves no failed report, so the controller fails the run
_WORKERS_DOWN = pytest.StashKey[list]()
#: on a test item: its timeout's clock is open (a ``B`` written, its ``E`` not yet)
_CLOCK_OPEN = pytest.StashKey[bool]()
_TIERS = pytest.StashKey[dict]()      # {unit name: the tiers its units.toml row declares}
#: --tier-census: {test file's absolute path: {tier: tests}} over what was collected, before any filter
_CENSUS = pytest.StashKey[dict]()
#: {pytest.Dir or pytest.Package node: its first collect report in this session} (pytest_make_collect_report_once)
_DIR_REPORTS = pytest.StashKey[dict]()
#: single tests left out of every tier on purpose (repo-relative id: why); each runs only by hand. A run
#: that collects an entry's file but not the entry fails, so an entry cannot outlive its test.
BY_HAND_ONLY: dict = {}
FAST_DEFAULT_S = 2.0
#: --rotate: a test recorded at this many seconds or more runs in one run of N; a quicker or unrecorded one in all
ROTATE_S = 0.25
#: the tests --rotate always runs, by repo-relative file, test or node id (docs/dev/TEST_TIERS.md); it always runs
#: a test marked tree_scan too
ROTATE_KEEP = "testing/regular_keep.txt"
#: beside a leg's progress file (RSI_PROGRESS_FILE): the tests its --rotate left out, one repo-relative id a line
ROTATED_SUFFIX = ".rotated.txt"
#: beside a --timing defer leg's progress file: what its timing leg will select (_timing_leg_record), as JSON
TIMING_SUFFIX = ".timing.json"
_OPTIN_MARKER = ("optin_env(*names): runs only when every named environment variable is set (machine-local "
                 "state); otherwise deselected as the --optin filter (testing/rsi_pytest.py, job 7)")
_TREE_SCAN_MARKER = ("tree_scan: the test scans the whole tree or a whole registry (a lint, an allow table, a "
                     "module list, a golden of public names), so a test list built from a diff misses it; "
                     "make quick runs every such test of each unit it reaches, and --rotate never leaves "
                     "one out (scripts/tree_scan_lint.py finds an unmarked one)")
#: a recorded duration above this is garbage, not a test (a day)
MAX_TEST_S = 86400.0
#: a recording run on a box busier than this (1-min load average per core, the higher of the run's start
#: and end) is loaded: part of its seconds are the box's, so they only add the tests with no seconds yet
#: and lower the others; a quiet run's replace them. A make check alone took a 24-core box to a load of
#: 2-13; past one runnable process per core, tests only run slower.
QUIET_LOAD_PER_CORE = 1.0


#: RSI_SKIPS_OK=1 lets a test or a module skip without failing the run. The suites were written for Linux, where a
#: skip in a tier run is a failure; testing/tier.py sets it on other systems, where a test that needs /proc, strace
#: or a CUDA toolkit skips for a reason that is no bug, and says so in its header.
SKIPS_OK_ENV = "RSI_SKIPS_OK"


def skips_allowed() -> bool:
    return os.environ.get(SKIPS_OK_ENV) == "1"


def nonempty(xs, what):
    """Return ``xs`` (materialized if it is an iterator); fail if it is empty."""
    if not hasattr(xs, "__len__"):
        xs = list(xs)
    if len(xs) == 0:
        pytest.fail(f"{what}: empty. A check over nothing passes without checking anything.", pytrace=False)  # guard: nonempty
    return xs


#: B200's arch, which a test that repeats itself per arch always keeps (two_arches)
MAIN_ARCH = "sm_100a"


def two_arches(arches, key):
    """The arches for a test that asserts the same things on each arch: sm_100a (B200), the arch we care
    about most, and one other from ``arches``, picked by a hash of ``key``, a string naming the test (its
    name, plus its other parameters when it has some). Tests pick different second arches, so the suite as a
    whole still reaches every arch while each test runs twice. The order of ``arches`` is
    kept, so the node ids are the full sweep's. Not for a test whose point is the arch itself: a per-arch
    table, encoding, floor or golden."""
    arches = list(arches)
    others = [a for a in arches if a != MAIN_ARCH]
    if MAIN_ARCH not in arches or not others:
        raise ValueError(f"two_arches: {list(arches)} needs {MAIN_ARCH} and another arch")
    pick = others[int(hashlib.sha256(key.encode()).hexdigest(), 16) % len(others)]
    return [a for a in arches if a in (MAIN_ARCH, pick)]


def pytest_addoption(parser):
    parser.addoption("--tier", choices=TIERS, default=None,
                     help="run only this tier; a skip of a selected test is a failure")
    parser.addoption("--timing", choices=("all", "auto", "defer", "only"), default="all",
                     help="tests marked `timing` (a wall-clock budget or a race window): all (the "
                          "default) = run them with the rest, defer = leave them out of this run, only = "
                          "run just them; auto = leave them out of a parallel (xdist) run that selected "
                          "other tests too, fail the run for it and print the command that runs them alone")
    parser.addoption("--timing-count", type=int, default=None,
                     help="with --timing only or defer: the number of timing tests this run must select, "
                          "or leave out")
    parser.addoption("--rotate-never-empty", action="store_true",
                     help="with --rotate: a run whose every test the sample would leave out runs them all, as make "
                          "quick asks, since a run of nothing vouches for nothing")
    parser.addoption("--rotate-keep", action="append", default=[], metavar="FILE",
                     help=f"with --rotate: a line more for this run's keep list ({ROTATE_KEEP}), as make quick "
                          "names a changed test file")
    parser.addoption("--only-test", action="append", default=[], metavar="ID",
                     help="run only this test of its file: a repo-relative id (path::test, every case of it, or "
                          "path::test[params]). The file's other tests are deselected; when any id of the file "
                          "names none of its tests (a rename), the whole file runs, so a stale id never fails or "
                          "empties the run (make quick's browser smokes, testing/essential.txt)")
    parser.addoption("--record-durations", action="store_true",
                     help="merge each test's seconds into the unit's durations file "
                          "(RSI_DURATIONS_DIR or ~/.cache/rsi-tier/durations/<unit>.json)")
    parser.addoption("--fast", nargs="?", type=float, const=FAST_DEFAULT_S, default=None, metavar="S",
                     help=f"deselect tests whose recorded duration is >= S seconds (default "
                          f"{FAST_DEFAULT_S:g}); says how many and how to run them")
    parser.addoption("--slow", nargs="?", type=float, const=FAST_DEFAULT_S, default=None, metavar="S",
                     help="run only the tests --fast S would deselect")
    parser.addoption("--rotate", default=None, metavar="K/N",
                     help=f"the regular tier's sample: a test recorded at {ROTATE_S:g} s or more runs only when its "
                          f"slot (a hash of its id, mod N) is K, unless {ROTATE_KEEP} names it; N runs with "
                          "K = 0..N-1 run every test (docs/dev/TEST_TIERS.md)")
    parser.addoption("--part", default=None, metavar="K/N",
                     help="run only the test files in part K of N (1 <= K <= N): a file's part is a hash of its "
                          "repo-relative path, so its tests stay together and parts 1 to N run each test once. "
                          "It acts after --timing, so a --timing-count still counts the whole collection's timing "
                          "tests (testing/tier.py splits a unit's leg so, as units.toml `parts` asks)")
    parser.addoption("--vouched", choices=("tree_scan",), default=None,
                     help="leave out each test with this mark in a file that names it, for a caller that has already run "
                          "them on this very tree")
    parser.addoption("--tier-census", action="store_true",
                     help="print `[rsi tier census] {file: {tier: tests}}` for every collected file that holds a "
                          "test of another tier than --tier (every file without --tier), counted before any "
                          "filter, a module that collects nothing or skips whole as `vacuous` "
                          "(testing/affected.py reads it)")


def _numbered_dir_with_cause(orig):
    """pytest's make_numbered_dir swallows every mkdir error, so ENOSPC reads as a vanished dir;
    one probe mkdir after a failure gets the real errno."""
    def make_numbered_dir(root, prefix, mode=0o700):
        try:
            return orig(root, prefix, mode)
        except OSError as e:
            if "could not create numbered dir" not in str(e):
                raise
            probe = Path(root) / f"{prefix}.rsi-probe-{os.getpid()}"
            try:
                probe.mkdir(mode=mode)
            except OSError as why:
                raise OSError(why.errno, f"{e} ({why.strerror}: mkdir {probe}); "
                                         f"{'inodes' if why.errno == 28 else 'the cause'}: df -i {root}") from why
            probe.rmdir()
            raise
    make_numbered_dir.__wrapped__ = orig
    return make_numbered_dir


#: The Modal environment every test sees unless marked ``modal_live``: one that does not exist, so a
#: call leaking past a test's patches fails instead of deploying into the real default environment.
NULL_MODAL_ENV = "kg-pytest-null"


class RealModalDeployRefused(AssertionError):
    pass


def _refuse_real_deploy(self, *args, **kwargs):
    raise RealModalDeployRefused("a test reached the real modal App.deploy(): its patch missed what the code "
                                 "uses (mark the test modal_live to deploy for real)")


def _refuse_runner_deploy(*args, **kwargs):
    raise RealModalDeployRefused("a test reached the real modal.runner.deploy_app (the CLI's and App.deploy's "
                                 "own deploy): its patch missed what the code uses (mark the test modal_live "
                                 "to deploy for real)")


async def _refuse_runner_deploy_async(*args, **kwargs):
    _refuse_runner_deploy()


# The child's own `--env main` beats the null environment, so the net refuses a child whose command
# line deploys (modal deploy, -m kernelbox.deploy, studio/cloud/deploy.py ... deploy), also inside a
# shell script or behind a wrapper (timeout, uv run, env -u X).

#: the modal CLI's options that take a value (twin of rsi_core.deploy_guard's; the plugin needs no rsi_core)
_MODAL_VALUE_OPTIONS = frozenset(("--profile", "--name", "--tag", "--strategy", "-e", "--env"))
_SHELL_ENDS = ("&&", "||", ";", "|", "&")


def _shell_words(text: str) -> list:
    lex = shlex.shlex(text.replace("\n", " ; "), posix=True, punctuation_chars=True)
    lex.whitespace_split = True
    try:
        return list(lex)
    except ValueError:
        return text.split()


def _argv_words(args) -> list:
    if isinstance(args, (str, bytes, os.PathLike)):
        return _shell_words(os.fsdecode(args))
    try:
        return [os.fsdecode(a) if isinstance(a, (bytes, os.PathLike)) else str(a) for a in args]
    except TypeError:
        return [str(args)]


def _modal_command(words) -> "str | None":
    i = 0
    while i < len(words):
        w = words[i]
        if w in _MODAL_VALUE_OPTIONS:
            i += 2
            continue
        if not w.startswith("-"):
            return w
        i += 1
    return None


def _real_modal_cli(word: str, after_m: bool, env_path, cwd) -> bool:
    path = word.replace("\\", "/")
    if after_m:
        return word == "modal"
    if path.endswith("/modal/__main__.py"):
        return True
    if os.path.basename(path) not in ("modal", "modal.exe"):
        return False
    import shutil
    base = os.fspath(cwd) if cwd else os.getcwd()
    if "/" in path:
        found = os.path.join(base, path)
    else:
        dirs = os.get_exec_path() if env_path is None else env_path
        dirs = [os.path.join(base, os.fsdecode(d)) for d in dirs]
        found = shutil.which(word, path=os.pathsep.join(dirs))
    try:
        with open(found, "rb") as f:
            head = f.read(4096)
    except (OSError, TypeError):
        return False
    return b"modal.__main__" in head or b"modal.cli" in head


def deploy_command(args, env_path=None, cwd=None) -> "str | None":
    """What a child's command line would deploy (the net refuses it), or None."""
    if isinstance(env_path, (str, bytes)):
        env_path = os.fsdecode(env_path).split(os.pathsep)
    words = _argv_words(args)
    for i, w in enumerate(words):
        if isinstance(args, (list, tuple)) and any(c.isspace() or c in ";&|" for c in w):
            inner = deploy_command(w, env_path, cwd)          # a script handed to a shell
            if inner:
                return inner
        rest = []
        for x in words[i + 1:]:
            if x in _SHELL_ENDS:
                break
            rest.append(x)
        after_m = i > 0 and words[i - 1] == "-m"
        # the modal program anywhere but as an option's value (`--boundary modal`): a wrapper may come
        # first (`timeout 60 modal ...`, `uv run modal ...`, `env -u X modal ...`)
        if (after_m or i == 0 or not words[i - 1].startswith("-")) and _modal_command(rest) == "deploy" \
                and _real_modal_cli(w, after_m, env_path, cwd):
            return "modal deploy"
        helped = {"-h", "--help"} & set(rest)
        if after_m and w == "kernelbox.deploy" and not helped \
                and (not rest or rest[0].startswith("-") or rest[0] in ("deploy", "deploy-gpu")):
            # deploy-gpu: the GPU app's child of `deploy` (kernelbox.gpu_app_state)
            return "python -m kernelbox.deploy " + (rest[0] if rest and not rest[0].startswith("-")
                                                    else "deploy")
        if w.replace("\\", "/").endswith("cloud/deploy.py") and "deploy" in rest and not helped:
            return "studio/cloud/deploy.py deploy"
    return None


_REAL_POPEN_INIT = subprocess.Popen.__init__


def _refusing_popen_init(self, args, *a, **k):
    # the arguments as Popen takes them (positional or keyword): executable= replaces the program word,
    # and the child's PATH (str or bytes keys, the default path for an env without one) and cwd count
    import inspect
    try:
        bound = inspect.signature(_REAL_POPEN_INIT).bind(self, args, *a, **k).arguments
    except TypeError:
        bound = {}
    env, cwd, exe = bound.get("env"), bound.get("cwd"), bound.get("executable")
    words = args
    if exe is not None and not bound.get("shell"):
        words = [exe, *_argv_words(args)[1:]]
    what = deploy_command(words, os.get_exec_path(env) if env is not None else None, cwd)
    if what:
        raise RealModalDeployRefused(f"a test started a child process that would deploy to Modal ({what}: "
                                     f"{_argv_words(args)[:8]}); fake it, or mark the test modal_live")
    _REAL_POPEN_INIT(self, args, *a, **k)


_refusing_popen_init.__wrapped__ = _REAL_POPEN_INIT     # inspect.signature: Popen's own (a copy of the plugin wraps this one)


#: The nets are the SESSION's (installed at configure, so collection and session fixtures are inside them) and
#: owned by one MonkeyPatch of the plugin's own: a test's monkeypatch.undo() cannot lift them. A modal_live
#: test gets the real environment and deploy back for its duration (_modal_live below).
_NET = pytest.StashKey[dict]()
#: the MODAL_ENVIRONMENT a session started with, handed to its xdist workers (they inherit the controller's
#: already-nulled one): "set:<value>" or "unset"; the process that made it removes it
_ORIG_ENV_VAR = "RSI_ORIG_MODAL_ENVIRONMENT"


def _net_state(config) -> dict:
    return config.stash.setdefault(_NET, {"mp": None, "env": None})


def _install_net(config) -> None:
    st = _net_state(config)
    if st["mp"] is None:
        st["mp"] = pytest.MonkeyPatch()
        # a worker of a netted controller inherits the null environment and the controller's marker: trust the
        # marker only then. A process with its own environment (a session nested in a test, a first session) starts
        # from that, and puts back whatever marker it found when it ends
        if os.environ.get("MODAL_ENVIRONMENT") == NULL_MODAL_ENV and _ORIG_ENV_VAR in os.environ:
            st["env"] = os.environ[_ORIG_ENV_VAR]
        else:
            if "owns_orig" not in st:
                st["owns_orig"] = True
                st["prev_orig"] = os.environ.get(_ORIG_ENV_VAR)
            os.environ[_ORIG_ENV_VAR] = ("set:" + os.environ["MODAL_ENVIRONMENT"]
                                         if "MODAL_ENVIRONMENT" in os.environ else "unset")
            st["env"] = os.environ[_ORIG_ENV_VAR]
        st["mp"].setenv("MODAL_ENVIRONMENT", NULL_MODAL_ENV)
    if subprocess.Popen.__init__ is not _refusing_popen_init:
        st["mp"].setattr(subprocess.Popen, "__init__", _refusing_popen_init)
    modal = sys.modules.get("modal")
    app = getattr(modal, "App", None)
    if app is not None and getattr(app.deploy, "__name__", "") != "_refuse_real_deploy":
        st["mp"].setattr(app, "deploy", _refuse_real_deploy)
    # App.deploy's implementation and the CLI's own binding of it, once modal has them imported (modal
    # imports modal.runner lazily: one imported inside a test is netted from the next test on; App.deploy,
    # the way in, is netted from the start)
    for mod_name, attr, refuse in (("modal.runner", "deploy_app", _refuse_runner_deploy),
                                   ("modal.runner", "_deploy_app", _refuse_runner_deploy_async),
                                   ("modal.cli.run", "deploy_app", _refuse_runner_deploy)):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, attr) and getattr(mod, attr) is not refuse:
            st["mp"].setattr(mod, attr, refuse)


def _remove_net(config) -> None:
    st = _net_state(config)
    if st["mp"] is not None:
        st["mp"].undo()
        st["mp"] = None


@pytest.fixture(autouse=True)
def _modal_live(request):
    config = request.config
    _install_net(config)                         # modal may have been imported since the last call
    if request.node.get_closest_marker("modal_live") is None:
        yield
        return
    st = _net_state(config)
    _remove_net(config)
    if st["env"] == "unset":                        # the environment the session started with, not the nulled one
        os.environ.pop("MODAL_ENVIRONMENT", None)   # a worker inherited (a modal_live test keeps what it was given)
    else:
        os.environ["MODAL_ENVIRONMENT"] = st["env"][len("set:"):]
    try:
        yield
    finally:
        _install_net(config)


def pytest_collection_finish(session):
    if _DIR_REPORTS in session.stash:            # as pytest clears its own collection cache here, so the kept reports'
        del session.stash[_DIR_REPORTS]          # unnamed module nodes are not held for the whole run
    _install_net(session.config)                 # modal imported by the collected files: net it before any session fixture
    _progress_collected(session.config, session.items)   # (an xdist controller collects nothing)


def pytest_unconfigure(config):
    _remove_net(config)
    if config in _SESSIONS:                      # a session whose start failed never reached pytest_sessionfinish
        _SESSIONS.remove(config)
    _progress_close(config)
    st = _net_state(config)
    if st.pop("owns_orig", False):
        prev = st.pop("prev_orig", None)
        if prev is None:
            os.environ.pop(_ORIG_ENV_VAR, None)
        else:
            os.environ[_ORIG_ENV_VAR] = prev


# The signal guard: os.kill/killpg (and posix's) refuse a pid <= 1 or this process's own group
# (unless own_group_signal) before the kernel sees it, and the refusal fails the test that sent it
# even when swallowed (testing/README.md). A process a test execs does not inherit it.

try:                                             # os.kill IS posix.kill: an early-bound posix.kill would
    import posix as _posix                       # bypass a guard on os alone, so both modules carry it
except ImportError:                              # (not a POSIX host)
    _posix = None
_SIGNAL_MODULES = tuple(m for m in (os, _posix) if m is not None)
#: one state per pytest session, the innermost last: a pytester run nests a session in-process, and its
#: start must not clear the outer one's refusals or own-group permission
_GUARD_STACK = [{"own_ok": False, "refused": []}]


class SignalRefusedByTestGuard(ProcessLookupError, PermissionError):
    """os.kill/os.killpg refused inside a test (see the signal guard above)."""


def _guard_state() -> dict:
    return _GUARD_STACK[-1]


def _refuse(what: str):
    _guard_state()["refused"].append(what)
    raise SignalRefusedByTestGuard(f"[rsi_pytest] refused {what}: a test may not signal a pid <= 1 "
                                   "or its own process group (testing/rsi_pytest.py, the signal guard)")


def _not_one_process(target) -> bool:
    return isinstance(target, bool) or not isinstance(target, int) or target <= 1


def _make_guard(inner, kind: str):
    """Chains to whatever kill/killpg is installed (a recorder included), never swapping it for the
    real call, so a recorder's fake pids never reach the kernel."""
    if kind == "kill":
        def guard(pid, sig):
            if sig != 0 and _not_one_process(pid):
                _refuse(f"os.kill({pid!r}, {sig!r})")
            return inner(pid, sig)
        guard.__name__ = "_guarded_kill"
    else:
        def guard(pgid, sig):
            if sig != 0 and (_not_one_process(pgid)
                             or (pgid == os.getpgrp() and not _guard_state()["own_ok"])):
                _refuse(f"os.killpg({pgid!r}, {sig!r})")
            return inner(pgid, sig)
        guard.__name__ = "_guarded_killpg"
    guard._rsi_signal_guard = True
    guard.__wrapped__ = inner
    return guard


def _install_signal_guard() -> None:
    for mod in _SIGNAL_MODULES:
        for name in ("kill", "killpg"):
            cur = getattr(mod, name, None)
            if cur is not None and not getattr(cur, "_rsi_signal_guard", False):
                setattr(mod, name, _make_guard(cur, name))


#: how often a test's serve_forever looks for shutdown(). socketserver's default poll is 0.5 s, and each test
#: serve paid up to that again at its teardown, when shutdown() waits for the next poll: 45 s of the cloud
#: unit's 195 tests. It also sets how often service_actions()
#: runs, which no serve here overrides.
TEST_SERVE_POLL_S = 0.05


def _install_quick_serve_poll() -> None:
    import socketserver
    cur = socketserver.BaseServer.serve_forever
    if getattr(cur, "_rsi_quick_poll", False):
        return

    def serve_forever(self, poll_interval=TEST_SERVE_POLL_S):
        return cur(self, poll_interval)
    serve_forever._rsi_quick_poll = True
    socketserver.BaseServer.serve_forever = serve_forever


def _signal_session_start(session) -> None:
    _install_signal_guard()
    _GUARD_STACK.append({"own_ok": False, "refused": []})


def _signal_nodedown(node, error=None) -> None:
    refused = (getattr(node, "workeroutput", None) or {}).get("rsi_signal_refused") or []
    _guard_state()["refused"].extend(f"{r} [on {getattr(node, 'gateway', None) and node.gateway.id}]"
                                     for r in refused)


@pytest.hookimpl(optionalhook=True)              # xdist's hook: a run without xdist must still load the class
def _signal_nodedown_hook(node, error):
    _signal_nodedown(node, error)


def _signal_session_finish(session) -> None:
    st = _GUARD_STACK.pop() if len(_GUARD_STACK) > 1 else _guard_state()
    out = getattr(getattr(session, "config", None), "workeroutput", None)
    if out is not None and st["refused"]:
        # an xdist worker's exit status never reaches the controller: hand the refusals over
        # (pytest_testnodedown below), and the controller's own session finish fails the run
        out["rsi_signal_refused"] = list(st["refused"])
    if st["refused"]:
        sys.stderr.write("\n[rsi_pytest] the signal guard refused, outside any test: "
                         + "; ".join(st["refused"]) + " (testing/rsi_pytest.py)\n")
        if not session.exitstatus:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED


@pytest.fixture(autouse=True)
def _signal_guard(request):
    _install_signal_guard()                      # a test's own monkeypatch of os.kill is undone after it
    st = _guard_state()
    start, prev_own = len(st["refused"]), st["own_ok"]
    st["own_ok"] = request.node.get_closest_marker("own_group_signal") is not None
    try:
        yield
    finally:
        st["own_ok"] = prev_own
        mine = st["refused"][start:]
        del st["refused"][start:]
        if mine:
            pytest.fail("the signal guard refused " + "; ".join(mine)
                        + " (a pid <= 1 or this process's own group: testing/rsi_pytest.py)", pytrace=False)


def _hangup_survived(signum, frame):
    """SIGHUP's handler in a test of a run started under nohup: the run outlives a hangup, as nohup meant."""


#: signals a backgrounded shell leaves IGNORED, and what each test runs with instead
_BACKGROUND_IGNORED = ((signal.SIGINT, signal.default_int_handler), (signal.SIGHUP, _hangup_survived))


@pytest.fixture(autouse=True)
def _signals_are_as_a_terminal_leaves_them():
    """A shell that backgrounds a job (``&``, the harness's background Bash)
    starts it with SIGINT IGNORED, and ``nohup`` ignores SIGHUP too. Python then
    installs no ``default_int_handler``: ``_thread.interrupt_main()`` does
    nothing, a ``getsignal`` read finds SIG_IGN, ``tier.main`` leaves an ignored
    signal alone, and a runner or ``bash`` trap the tests spawn inherits the
    ignore (a trap cannot catch a signal ignored on entry). Six tier and
    membudget signal tests failed in a background ``make check``,
    and scripts' side_deploy ctrl-C probe test under nohup. The tests
    mean to run with the signals as a terminal leaves them, so put them back for
    the test, in every unit; the children it spawns then start with the default
    (a handler, unlike SIG_IGN, is not inherited across exec). SIGHUP gets a
    handler that does nothing rather than SIG_DFL, so a run started under nohup
    still outlives a hangup (its pane closing), as it did before. SIGINT gets
    Python's default_int_handler, because the tier and membudget tests need a
    real KeyboardInterrupt, so a group SIGINT (``kill -INT -<pgid>``) can stop
    a nohup'd run during a test. Only a child that execs starts at the
    defaults: one forked without exec (``os.fork``, multiprocessing's fork)
    keeps the do-nothing SIGHUP handler."""
    restore = []
    for sig, default in _BACKGROUND_IGNORED:
        if signal.getsignal(sig) is signal.SIG_IGN:
            signal.signal(sig, default)  # guard: terminal-signals
            restore.append(sig)
    yield
    for sig in restore:
        signal.signal(sig, signal.SIG_IGN)


_SIGNAL_MARKER = ("own_group_signal: the test may os.killpg its own process group "
                  "(the signal guard refuses it otherwise; testing/rsi_pytest.py)")


class _NetOnly:
    _modal_live = _modal_live
    _signal_guard = _signal_guard
    _signals_are_as_a_terminal_leaves_them = _signals_are_as_a_terminal_leaves_them
    pytest_sessionstart = staticmethod(_signal_session_start)
    pytest_sessionfinish = staticmethod(_signal_session_finish)
    pytest_testnodedown = staticmethod(_signal_nodedown_hook)
    pytest_collection_finish = staticmethod(pytest_collection_finish)
    pytest_unconfigure = staticmethod(pytest_unconfigure)

    @staticmethod
    def pytest_configure(config):
        config.addinivalue_line("markers", "modal_live: the test talks to a real Modal environment and keeps the "
                                "MODAL_ENVIRONMENT it was started with (every other test sees " + NULL_MODAL_ENV + ")")
        config.addinivalue_line("markers", _SIGNAL_MARKER)
        config.addinivalue_line("markers", _OPTIN_MARKER)   # registered; the test's own skip stands in a bare run
        config.addinivalue_line("markers", _TREE_SCAN_MARKER)
        _install_signal_guard()
        _install_net(config)


def ensure_modal_net(config) -> None:
    """Called from a unit's conftest pytest_configure: the Modal nets are on whether or not the
    tier plugin is (a bare pytest once reached Modal's real deploy). A no-op when the plugin
    carries them."""
    pm = config.pluginmanager
    # the tier plugin may be loaded by a qualified name (-p testing.rsi_pytest): match the module's last part
    if pm.hasplugin("rsi_modal_net_only") or any(
            getattr(p, "__name__", "").rsplit(".", 1)[-1] == "rsi_pytest" for p in pm.get_plugins()):
        return
    pm.register(_NetOnly, "rsi_modal_net_only")


class _SignalOnly:
    _signal_guard = _signal_guard
    _signals_are_as_a_terminal_leaves_them = _signals_are_as_a_terminal_leaves_them
    pytest_sessionstart = staticmethod(_signal_session_start)
    pytest_sessionfinish = staticmethod(_signal_session_finish)
    pytest_testnodedown = staticmethod(_signal_nodedown_hook)

    @staticmethod
    def pytest_configure(config):
        config.addinivalue_line("markers", _SIGNAL_MARKER)
        config.addinivalue_line("markers", _OPTIN_MARKER)   # registered; the test's own skip stands in a bare run
        config.addinivalue_line("markers", _TREE_SCAN_MARKER)
        _install_signal_guard()


def ensure_signal_guard(config) -> None:
    """Called from a unit's conftest pytest_configure: the signal guard is on in a bare pytest too.
    A no-op when the plugin or the Modal nets carry it."""
    pm = config.pluginmanager
    if pm.hasplugin("rsi_signal_guard") or pm.hasplugin("rsi_modal_net_only") or any(
            getattr(p, "__name__", "").rsplit(".", 1)[-1] == "rsi_pytest" for p in pm.get_plugins()):
        return
    pm.register(_SignalOnly, "rsi_signal_guard")


def _note_xdist_controller(config) -> None:
    _TRIM["config"] = config
    _TRIM["controller"] = None


def _default_tmp_retention(config) -> None:
    """pytest keeps every test's tmp_path for 3 days (47 runs held 172k of /tmp's inodes); default
    the policy to failed unless the caller set one."""
    name = "tmp_path_retention_policy"
    if any(o.partition("=")[0].strip() == name for o in (config.getoption("override_ini", default=None) or [])):
        return                                       # ``-o``: pytest 7 and 8 keep it apart from the ini values
    with warnings.catch_warnings():                  # pytest 9 warns that ``inicfg`` goes away; -W error must not abort
        warnings.simplefilter("ignore")
        if name in (getattr(config, "inicfg", None) or {}):    # an ini file or (pytest 9) ``-o`` named it
            return
    cache = getattr(config, "_inicache", None)       # what getini returns once read (pytest 7 to 9); a conftest that
    if isinstance(cache, dict):                      # read it earlier cached "all", the default: take it over
        cache[name] = "failed"


# pytest deletes a passing test's tmp_path in the tmp_path fixture's own teardown, which runs BEFORE the fixtures set
# up earlier (monkeypatch): a test that patched os.open to fail had a delete that failed its TEARDOWN (c17 gate,
# kernelbox test_result_spill). The delete is held until the whole test protocol is over (every fixture torn down,
# the report logged), runs with the real functions saved at import, and a failure there never fails a test.
from shutil import rmtree as _REAL_RMTREE      # noqa: E402 (kept apart: the saved reference)
_HELD: list = []
_IN_TEST = [False]


def _held_rmtree(path, *args, **kwargs):
    if _IN_TEST[0]:
        _HELD.append((path, args, kwargs))
    else:
        _REAL_RMTREE(path, *args, **kwargs)


def _flush_held() -> None:
    while _HELD:
        path, args, kwargs = _HELD.pop()
        try:
            _REAL_RMTREE(path, *args, **{**kwargs, "ignore_errors": True})
            # keep the numbered dir's NAME as an empty marker: pytest numbers a new dir after the highest existing
            # one, so without it the next test of that name (a parametrize) gets the same path back, and a
            # memo keyed by path (kernelbox doctor's probe) answers for the previous script
            os.mkdir(path, 0o700)
        except BaseException as e:             # noqa: BLE001 - a failed cleanup is a leak, never a failed test
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                raise


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    _IN_TEST[0] = True
    try:
        yield
    finally:
        _IN_TEST[0] = False
        _flush_held()


# A module- or session-scoped fixture whose setup fails is cached with its exception, and pytest raises that same
# exception for every later test of its scope, at 0 s each. That suits a broken fixture, and it is wrong when the
# setup only lost to a busy box: in one full run two setups that reached the 900 s timeout and one nvdisasm
# slot refusal turned into 137 reds at 0 s. So a setup that failed this way is dropped and the next test of the scope
# builds it again. It happens once per fixture, because a second timeout has spent another 900 s of its worker.
_BUSY_SETUP = ("from pytest-timeout.", "no nvdisasm slot freed before the deadline")
_RETRIED_SETUP: set = set()


@pytest.hookimpl(wrapper=True)
def pytest_fixture_setup(fixturedef, request):
    try:
        return (yield)
    except (Exception, pytest.fail.Exception) as e:
        if (fixturedef.scope != "function" and fixturedef not in _RETRIED_SETUP
                and any(words in str(e) for words in _BUSY_SETUP)):
            _RETRIED_SETUP.add(fixturedef)
            fixturedef.finish(request)  # guard: busy-setup-retry
        raise


@pytest.hookimpl(tryfirst=True)       # before pytest's tmpdir plugin reads the retention policy into its factory
def pytest_configure(config):
    _default_tmp_retention(config)
    _note_xdist_controller(config)
    _pin_toolkit()
    from _pytest import tmpdir as _tmpdir
    if getattr(_tmpdir, "rmtree", None) is not None and _tmpdir.rmtree is not _held_rmtree:
        _tmpdir.rmtree = _held_rmtree
    _progress_open(config)
    pm = getattr(config, "pluginmanager", None)          # (a test hands in a bare stand-in config)
    if pm is not None and not pm.has_plugin("rsi-timeout-clock"):
        pm.register(_TimeoutClock, "rsi-timeout-clock")
    from _pytest import pathlib as _pl
    if not hasattr(_pl.make_numbered_dir, "__wrapped__"):
        _pl.make_numbered_dir = _numbered_dir_with_cause(_pl.make_numbered_dir)
    # tmpdir imported the function BY NAME (its own reference: the tmp_path
    # factory's mktemp), so patching pathlib's alone leaves that one generic
    from _pytest import tmpdir as _td
    if getattr(_td, "make_numbered_dir", None) is not None and not hasattr(_td.make_numbered_dir, "__wrapped__"):
        _td.make_numbered_dir = _pl.make_numbered_dir
    for t in TIERS: config.addinivalue_line("markers", f"{t}: rsi test tier (testing/rsi_pytest.py)")  # guard: markers
    config.addinivalue_line("markers", _OPTIN_MARKER)
    config.addinivalue_line("markers", _TREE_SCAN_MARKER)
    config.addinivalue_line("markers", "timing: a wall-clock budget or race window; the tier run "
                            "runs it alone after the parallel legs (--timing, testing/tier.py)")
    config.addinivalue_line("markers", "modal_live: the test talks to a real Modal environment and keeps the "
                            "MODAL_ENVIRONMENT it was started with (every other test sees " + NULL_MODAL_ENV + ")")
    config.addinivalue_line("markers", "xdist_spread: this test (or every test of the module, as ``pytestmark``) "
                            "does not stay with its file's other tests on one xdist worker: it is independent "
                            "of them, and the leg is not as long as the file (testing/README.md, scheduling)")
    config.addinivalue_line("markers", _SIGNAL_MARKER)
    _install_signal_guard()
    _install_quick_serve_poll()
    _install_net(config)
    config.stash[_START] = time.monotonic()
    config.stash[_LOAD_START] = _load_1min()
    if config.getoption("fast") is not None and config.getoption("slow") is not None:
        raise pytest.UsageError("--fast and --slow are complements; give one")
    if os.environ.get("RSI_COV_DIR"):     # per-test coverage and setup cost, opt-in (rsi_cov.py)
        import rsi_cov
        rsi_cov.install(config)


class Vacuous(pytest.Item):
    """Stands in for a collector that produced no work, so it fails as a test."""

    def __init__(self, *, why, **kw):
        super().__init__(**kw)
        self.why = why
        for t in TIERS: self.add_marker(t)  # guard: vacuous-every-tier

    def runtest(self):
        pytest.fail(f"{self.why}. Zero work is a failure, not a pass.", pytrace=False)

    def reportinfo(self):
        return self.path, None, f"{self.parent.nodeid}: {self.why}"


def _reason(longrepr):
    if isinstance(longrepr, tuple):  # (path, lineno, "Skipped: <reason>")
        return str(longrepr[2]).removeprefix("Skipped: ")
    return str(longrepr)


def _collected_once(collector) -> bool:
    """Whether the session keeps ``collector``'s first collect report for its later collections: a directory's or a
    package's, but under --keep-duplicates none, because there each naming of a file gets its own module node and so
    its own module-scoped fixtures, which one kept report would share."""
    if collector.config.getoption("keepduplicates"):
        return False  # guard: keep-duplicates-afresh
    return isinstance(collector, (pytest.Dir, pytest.Package))


@pytest.hookimpl(tryfirst=True, specname="pytest_make_collect_report")
def pytest_make_collect_report_once(collector):
    """The first collect report of a directory or package, when the session collects that node again.
    For each test file named on the command line, pytest 9 collects the file's directory once more, because
    Session.collect passes handle_dupes=False there and so skips its own cache. A leg that names N files of a
    directory of M files then builds N x M nodes: kernelscope's quick leg built 209,450 for 119 of its 1,755 files,
    and collecting the 119 took as long as collecting all 1,755. A directory's children do not change within a
    session, so the passed report that pytest_make_collect_report kept the first time serves again. A failed or
    skipped one is made again each time, as pytest does, and every other collector is collected as before."""
    if _collected_once(collector):
        return collector.session.stash.get(_DIR_REPORTS, {}).get(collector)  # guard: dir-collected-once
    return None


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(collector):
    rep = yield
    if rep.passed and _collected_once(collector):
        # the report as pytest made it, before the zero-work check below, which then judges it the same each time
        collector.session.stash.setdefault(_DIR_REPORTS, {}).setdefault(collector, rep)
    why = None
    if rep.skipped and not skips_allowed():
        why = "skipped whole: " + _reason(rep.longrepr)  # guard: skipped-collector
    elif rep.passed and isinstance(collector, pytest.Module) and not rep.result:
        why = "collected 0 tests"  # guard: empty-module
    if why is None:
        return rep
    item = Vacuous.from_parent(collector, name="rsi-vacuous", why=why)
    return pytest.CollectReport(rep.nodeid, "passed", None, [item])


def _keep_files_together(items) -> None:
    """--dist loadgroup: a file's tests on one worker (they may share module state), except
    xdist_spread tests, which go to any idle worker. A group name the runner cannot strip from the
    reported id (_GROUP_SUFFIX) is refused, because its tests would record and rerun under wrong ids."""
    for item in items:
        for m in item.iter_markers("xdist_group"):
            name = str(m.kwargs.get("name", m.args[0] if m.args else ""))
            if not name or set(name) & set("@[]:"):
                raise pytest.UsageError(f"{item.nodeid}: xdist_group name {name!r} is empty or holds '@', '[', "
                                        "']' or ':', which the runner cannot strip from the test's reported id")
        if item.get_closest_marker("xdist_group") is None and item.get_closest_marker("xdist_spread") is None:
            item.add_marker(pytest.mark.xdist_group(name=item.nodeid.split("::")[0]))


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    _keep_files_together(items)
    for item in items:
        names = getattr(item, "fixturenames", ())
        for t in {FIXTURE_TIER[f] for f in names if f in FIXTURE_TIER}: item.add_marker(t)  # guard: fixture-tier
        if not any(item.get_closest_marker(t) for t in TIERS):
            item.add_marker("cpu")  # guard: unmarked-cpu
        item.rsi_tiers = [t for t in RANK if item.get_closest_marker(t)]
        if not isinstance(item, Vacuous):  # several tier marks: the most demanding one owns the test
            item.rsi_tiers = item.rsi_tiers[:1]  # guard: tier-rank
        # the owning tier rides on the test's reports (an xdist worker's too) to the durations recorder
        item.user_properties.append(("rsi_tier", item.rsi_tiers[0] if item.rsi_tiers else "cpu"))
    filtered = config.stash[_FILTERED] = [len(items), [], None]
    tier = config.getoption("tier")
    if config.getoption("tier_census"):
        census: dict = {}
        for i in items:   # a module that collects nothing or skips whole fails in every tier: `vacuous`
            got = census.setdefault(str(i.path), {})
            t = "vacuous" if isinstance(i, Vacuous) else i.rsi_tiers[0]
            got[t] = got.get(t, 0) + 1
        config.stash[_CENSUS] = {f: n for f, n in census.items() if not tier or set(n) - {tier}}
    if tier and (bad := _undeclared_tiers(config, items)):
        config.stash[_UNDECLARED] = bad  # guard: undeclared-tier
    if tier:
        drop = [i for i in items if tier not in i.rsi_tiers]
        filtered[1].append(("tier", f"--tier {tier}", len(drop)))
        if drop:
            config.hook.pytest_deselected(items=drop)
            items[:] = [i for i in items if tier in i.rsi_tiers]  # guard: tier-select
    if config.getoption("only_test"):
        drop = _only_test_drops(config, items, config.getoption("only_test"))
        filtered[1].append(("only", "--only-test", len(drop)))
        if drop:
            config.hook.pytest_deselected(items=drop)
            gone = {id(i) for i in drop}
            items[:] = [i for i in items if id(i) not in gone]
    timing = config.getoption("timing")
    if timing not in ("all", "auto"):          # auto: _timing_auto, once -m and -k have chosen
        want = timing == "only"
        before = list(filtered[1])
        drop = [i for i in items if bool(i.get_closest_marker("timing")) != want]
        filtered[1].append(("timing", f"--timing {timing}", len(drop)))
        if drop:
            config.hook.pytest_deselected(items=drop)
            items[:] = [i for i in items if bool(i.get_closest_marker("timing")) == want]
        # the leg's timing tests, whether this run keeps them (only) or leaves them to the timing leg
        # (defer): the concurrent leg checks the count too, so a unit that declares none needs no
        # timing leg to catch a new mark (tier.timing_leg)
        marked = items if want else drop
        count = config.getoption("timing_count")
        if count is not None and len(marked) != count:
            if hasattr(config, "workerinput"):
                config.stash[_MISCOUNT] = str(_timing_count_error(marked, count, timing))
            else:
                raise _timing_count_error(marked, count, timing)  # guard: timing-count
        if not want:
            config.stash[_TIMING_LEG] = _timing_leg_record(config, before, len(items), drop)
    # after the timing filter and its count, which stay the whole collection's: a part leaves the timing tests
    # (--timing defer) to its unit's one timing leg
    if config.getoption("part"):
        k, n = part_option(config.getoption("part"))
        drop = [i for i in items if file_part(_test_key(config, i.nodeid).split("::", 1)[0], n) != k]
        filtered[1].append(("part", f"--part {k}/{n}", len(drop)))
        if drop:
            config.hook.pytest_deselected(items=drop)
            gone = {id(i) for i in drop}
            items[:] = [i for i in items if id(i) not in gone]  # guard: part-deselect
    # after the timing filter: a unit's declared timing count holds whatever the environment names
    kept, steps = _after_timing(config, items)
    for name, flag, drop, counted in steps:
        filtered[1].append((name, flag, len(drop)))
        if name in ("--fast", "--slow"):
            config.stash[_SPEED] = counted
        if name == "rotate":
            config.stash[_ROTATED] = counted
            # The leg's record of what it left out, beside its progress file, so that a later reader never takes a
            # test this run did not run for one it ran green.
            progress = _sidecar_base(config)
            if progress is not None:
                _rsi_io().atomic_write_text(progress.with_suffix(ROTATED_SUFFIX),
                                            "".join(_test_key(config, i.nodeid) + "\n" for i in drop))
        if drop:
            config.hook.pytest_deselected(items=drop)
    items[:] = kept
    filtered[2] = len(items)


def _vouched(items: list) -> list:
    """The tests --vouched tree_scan leaves out: each that carries the mark in a file whose text names it, as a
    tree scan picks them (git grep for the mark, then the mark on each test it collected), so each is one that
    scan ran. A test that gets the mark from another file (a class it imports) stays, and so does a
    module's zero work."""
    names: dict = {}

    def names_mark(path) -> bool:
        if path not in names:
            try:
                names[path] = b"tree_scan" in Path(path).read_bytes()
            except OSError:
                names[path] = False
        return names[path]
    return [i for i in items if not isinstance(i, Vacuous) and i.get_closest_marker("tree_scan") is not None
            and names_mark(i.path)]


def _after_timing(config, items: list) -> tuple[list, list]:
    """The filters after --timing, in their order: --vouched, then --optin, then --fast or --slow, then --rotate.
    Returns (the tests they keep, [(name, flag, the tests it left out, what the summary counts of them), ...]) and
    deselects nothing, so a --timing defer leg puts its timing tests through the very same filters to learn
    what its timing leg will select (_timing_leg_record)."""
    steps = []
    if config.getoption("vouched"):
        drop = _vouched(items)
        steps.append(("vouched", f"--vouched {config.getoption('vouched')}", drop, None))
        gone = {id(i) for i in drop}
        items = [i for i in items if id(i) not in gone]  # guard: vouched-deselect
    unset = {}
    for i in items:
        if isinstance(i, Vacuous):   # zero work fails whatever the environment names
            continue  # guard: optin-vacuous
        marks = list(i.iter_markers("optin_env"))   # a module's or class's pytestmark and the test's own: all of them
        if marks:
            names = [n for m in marks for n in m.args]
            if not all(m.args for m in marks) or not all(isinstance(n, str) and n for n in names):
                raise pytest.UsageError(f"{i.nodeid}: optin_env needs the environment variable names it reads")
            unset[id(i)] = sorted({n for n in names if not os.environ.get(n)})
    drop = [i for i in items if unset.get(id(i))]
    if drop:
        names = sorted({n for i in drop for n in unset[id(i)]})
        steps.append(("optin", f"--optin {','.join(names)}", drop, None))
        items = [i for i in items if not unset.get(id(i))]  # guard: optin-deselect
    fast, slow = config.getoption("fast"), config.getoption("slow")
    if fast is not None or slow is not None:
        durations = _durations(config)
        limit = fast if fast is not None else slow
        secs = {i.nodeid: durations.get(_test_key(config, i.nodeid), 0.0) for i in items}
        if fast is not None:
            drop = [i for i in items if secs[i.nodeid] >= limit]  # guard: fast-deselect
        else:
            drop = [i for i in items if secs[i.nodeid] < limit]  # guard: slow-select
        flag = f"--fast={fast:g}" if fast is not None else f"--slow={slow:g}"
        steps.append((flag.split("=")[0], flag, drop, [len(drop), sum(secs[i.nodeid] for i in drop)]))
        gone = {id(i) for i in drop}
        items = [i for i in items if id(i) not in gone]
    if config.getoption("rotate"):
        k, n = rotate_option(config.getoption("rotate"))
        durations, keep = _durations(config), _rotate_keep(config)
        keys = {id(i): _test_key(config, i.nodeid) for i in items}
        # a Vacuous item is a module's zero work, which fails in every run
        slow = [i for i in items if not isinstance(i, Vacuous) and durations.get(keys[id(i)], 0.0) >= ROTATE_S
                and not _rotate_kept(keys[id(i)], keep)]
        # a tree_scan test reads the files it checks instead of importing them, so no diff reaches it, and a sample
        # that left it out hid its red on main
        slow = [i for i in slow if i.get_closest_marker("tree_scan") is None]  # guard: rotate-keeps-tree-scan
        drop = [i for i in slow if rotate_slot(keys[id(i)], n) != k]  # guard: rotate-deselect
        if config.getoption("rotate_never_empty") and len(drop) == len(items):
            drop = []
        steps.append(("rotate", f"--rotate {k}/{n}", drop, [len(drop), sum(durations[keys[id(i)]] for i in drop)]))
        gone = {id(i) for i in drop}
        items = [i for i in items if id(i) not in gone]
    return items, steps


def _timing_leg_record(config, before: list, others: int, timed: list) -> dict | None:
    """What the timing leg of this --timing defer leg (the same argv with --timing only, tier.timing_leg) will
    select: ``timed``, the timing tests this leg leaves out, through the filters after --timing. ``before`` is the
    filter record up to --timing and ``others`` the tests --timing only leaves out. Returns {"selected": [repo-
    relative id, ...], "emptied": the timing leg's `[rsi nothing selected]` text or None, "optin": its `[rsi optin]`
    lines, "rotated": the tests its sample (--rotate) will leave out, "durations_dir" (absolute: a relative
    RSI_DURATIONS_DIR names a dir under the unit's, not the tier's, directory) and "seconds": {timing test:
    the recorded seconds the filters read, None for none}}, or None when a filter refuses one of the tests: the
    timing leg then runs and says so itself."""
    try:
        kept, steps = _after_timing(config, list(timed))
    except pytest.UsageError:
        return None  # guard: timing-record-refused
    rec = [config.stash[_FILTERED][0], [*before, ("timing", "--timing only", others),
                                        *((name, flag, len(drop)) for name, flag, drop, _n in steps)], len(kept)]
    rotated = [_test_key(config, i.nodeid) for name, _flag, drop, _n in steps if name == "rotate" for i in drop]
    # the seconds the filters read, which the timing leg reads again in the run's tail: another run on the box may
    # record new ones meanwhile, and tier.timing_leg_empty then launches the leg
    timed_s = any(config.getoption(o) is not None for o in ("fast", "slow", "rotate"))
    seconds = {_test_key(config, i.nodeid): _durations(config).get(_test_key(config, i.nodeid)) for i in timed} \
        if timed_s else {}
    return {"selected": [_test_key(config, i.nodeid) for i in kept], "emptied": _emptied_text(rec),
            "optin": _optin_lines(rec), "rotated": rotated, "durations_dir": os.path.abspath(durations_dir()),
            "seconds": seconds}


def _sidecar_base(config) -> Path | None:
    """The leg's progress file (RSI_PROGRESS_FILE), beside which it writes its sidecar records, when this session
    owns it (never a pytest nested in a test) and is the one process that writes them: under xdist gw0, since all
    workers collect alike."""
    fh = _PROGRESS_FH[0] if config is _PROGRESS_OWNER_CFG[0] else None
    if fh is None or getattr(config, "workerinput", {}).get("workerid", "gw0") != "gw0":
        return None
    return Path(fh.name)


@pytest.hookimpl(wrapper=True, specname="pytest_collection_modifyitems")
def pytest_collection_modifyitems_timing_record(session, config, items):
    """Once every filter of the collection is done (pytest's -m and -k too): a --timing defer leg's record of what
    its timing leg will select (TIMING_SUFFIX, read by tier.timing_leg_empty), written only after a collection
    that raised nothing, found the declared timing count and had no error, since a module that failed to import
    hides its timing tests. No record and the tier runner launches the timing leg as it always did, so a record
    that cannot be written costs only that, never the leg."""
    yield
    record = config.stash.get(_TIMING_LEG, None)
    progress = _sidecar_base(config)
    if record is None or progress is None:
        return
    if session.testsfailed:
        return  # guard: timing-record-error
    if _MISCOUNT in config.stash:      # an xdist worker's wrong count (a process of its own raises it)
        return  # guard: timing-record-miscount
    try:
        _rsi_io().atomic_write_text(progress.with_suffix(TIMING_SUFFIX), json.dumps(record, indent=0) + "\n")
    except (OSError, ImportError) as e:
        sys.stderr.write(f"[rsi timing] the timing leg's record was not written: {type(e).__name__}: {e}\n")


@pytest.hookimpl(trylast=True, specname="pytest_collection_modifyitems")
def pytest_collection_modifyitems_timing_auto(config, items):
    """--timing auto, once -m and -k have chosen: an xdist worker's run that selected timing tests
    and other tests leaves the timing ones out (their budgets would time the crowd). The
    controller fails the run for it (pytest_sessionfinish) and prints the command that runs them."""
    rec = config.stash.get(_FILTERED, None)
    if config.getoption("timing") != "auto" or not hasattr(config, "workerinput") or rec is None:
        return
    drop = [i for i in items if i.get_closest_marker("timing")]
    if not drop or len(drop) == len(items):    # one kind only: a run of timing tests keeps them
        return
    rec[1].append(("timing", "--timing auto", len(drop)))
    config.hook.pytest_deselected(items=drop)
    items[:] = [i for i in items if not i.get_closest_marker("timing")]  # guard: timing-auto


def _deferred_timing(config) -> int:
    rec = config.stash.get(_FILTERED, None)
    return sum(n for _name, flag, n in (rec[1] if rec else ()) if flag == "--timing auto")


def durations_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return Path(os.environ.get("RSI_DURATIONS_DIR") or Path(base) / "rsi-tier" / "durations")


def _units(config):
    if _UNITS not in config.stash:
        root = next((d for d in (config.rootpath, *config.rootpath.parents) if (d / "units.toml").is_file()), None)
        rows, tiers = [], {}
        if root is not None:
            try:
                units = tomllib.loads((root / "units.toml").read_text()).get("unit", [])
                # a unit at the root (path ".") holds every test, as path "" does
                # a test belongs to the unit whose `tests` folder holds it (extra-tests/<unit>/...), and
                # any other file to the unit whose path holds it
                rows = [("" if u["path"].rstrip("/") in (".", "") else u["path"].rstrip("/"), u["name"])
                        for u in units]
                rows += [(t.rstrip("/"), u["name"]) for u in units for t in u.get("tests", [])]
                # the plugin is copied alone into test repos, so it keeps testing/units.py's default
                tiers = {u["name"]: list(u.get("tiers", ["cpu"])) for u in units}
            except (OSError, ValueError, KeyError, TypeError):
                rows, tiers = [], {}
        config.stash[_TIERS] = tiers
        if root is None or not rows:
            root, rows = config.rootpath, [("", config.rootpath.name)]
        config.stash[_UNITS] = (root, sorted(rows, key=lambda r: -len(r[0])))
    return config.stash[_UNITS]


#: xdist's loadgroup reports a grouped test as ``<nodeid>@<group>``: the test file's path, or the name of the
#: test's own xdist_group (several joined with "_"). The same rule as testing/tier_rerun.py:GROUP_SUFFIX, copied
#: because the plugin loads on its own.
_GROUP_SUFFIX = re.compile(r"@[^@\[\]:]+$")


def strip_group_suffix(nodeid: str) -> str:
    """The test's own id: without the ``@<group>`` xdist loadgroup adds to a grouped test's report."""
    return _GROUP_SUFFIX.sub("", nodeid)


def _test_key(config, nodeid: str) -> str:
    root, _rows = _units(config)
    path, sep, rest = strip_group_suffix(nodeid).partition("::")
    rel = os.path.relpath(os.path.normpath(config.rootpath / path), root).replace(os.sep, "/")
    return rel + sep + rest


def _unit_for(config, key: str, strict: bool = False) -> str | None:
    """The unit whose units.toml path holds ``key``; without one, the last row (a durations record needs
    a name) or, ``strict``, None."""
    _root, rows = _units(config)
    return next((name for path, name in rows if not path or key == path or key.startswith(path + "/")),
                None if strict else rows[-1][1])


def rotate_option(text: str) -> tuple[int, int]:
    """(K, N) of ``--rotate K/N``."""
    m = re.fullmatch(r"(\d+)/(\d+)", text)
    if not m or not int(m.group(1)) < int(m.group(2)):
        raise pytest.UsageError(f"--rotate {text}: K/N with 0 <= K < N")
    return int(m.group(1)), int(m.group(2))


def rotate_slot(key: str, n: int) -> int:
    """The one run in ``n`` that runs the slow test ``key`` (its repo-relative node id)."""
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % n


def part_option(text: str) -> tuple[int, int]:
    """(K, N) of ``--part K/N``."""
    m = re.fullmatch(r"(\d+)/(\d+)", text)
    if not m or not 1 <= int(m.group(1)) <= int(m.group(2)):
        raise pytest.UsageError(f"--part {text}: K/N with 1 <= K <= N")
    return int(m.group(1)), int(m.group(2))


def file_part(path: str, n: int) -> int:
    """The part, 1 to ``n``, that runs the tests of the file at ``path`` (repo-relative)."""
    return rotate_slot(path, n) + 1


def _rotate_keep(config) -> tuple:
    root, _rows = _units(config)
    try:
        lines = (Path(root) / ROTATE_KEEP).read_text().splitlines()
    except OSError:
        lines = []
    return (*(ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")), *config.getoption("rotate_keep"))


def _rotate_kept(key: str, keep: tuple) -> bool:
    """A kept line names a test file, a test (every case of it) or one node id."""
    return any(key == k or key.startswith((k + "::", k + "[")) for k in keep)


def _only_test_hit(key: str, wanted: str) -> bool:
    """Whether test ``key`` is what an --only-test id names: the id itself, a test's every case or a class's tests,
    and only that case when the id names one (``[params]``), so ``[default]`` never takes ``[default][extra]``.
    testing/sample.py:names keeps the same rule, because the plugin is copied alone into test repos."""
    return key == wanted or (not wanted.endswith("]") and key.startswith((wanted + "::", wanted + "[")))


def _only_test_drops(config, items: list, wanted: list) -> list:
    """The tests --only-test leaves out: in each file that a ``wanted`` id names, the tests no id names, unless an
    id of that file matches none of its tests (the test was renamed or moved to another tier), when the whole file
    runs. Files no id names keep all their tests. Asked of the file's tests that the tier filter kept, so a smoke
    moved to the cpu tier runs its file's browser tests instead."""
    by_file: dict = {}
    for k in wanted:
        by_file.setdefault(k.partition("::")[0], []).append(k)
    keys = {id(i): _test_key(config, i.nodeid) for i in items}
    drop = []
    for path, ids in by_file.items():
        mine = [i for i in items if keys[id(i)].partition("::")[0] == path]
        hits = [{id(i) for i in mine if _only_test_hit(keys[id(i)], k)} for k in ids]
        if all(hits):
            hit = set().union(*hits)
            drop += [i for i in mine if id(i) not in hit]  # guard: only-test-deselect
    return drop


def _durations(config) -> dict:
    """Every xdist worker takes the controller's copy, so all select the same tests."""
    if _DURATIONS not in config.stash:
        given = getattr(config, "workerinput", {}).get("rsi_durations")
        config.stash[_DURATIONS] = read_durations(durations_dir()) if given is None else given
    return config.stash[_DURATIONS]


def read_durations(d: Path) -> dict:
    """{repo-relative node id: recorded seconds} of every unit's file in the durations dir ``d``, a later file's
    entry over an earlier one's (tier.recorded_test_seconds reads them alike, to see whether a record's seconds
    still hold)."""
    out: dict = {}
    for f in sorted(d.glob("*.json")) if d.is_dir() else ():
        try:
            out.update(_recorded_tests(json.loads(f.read_text())))
        except (OSError, ValueError):
            continue
    return out


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node):
    """xdist controller: hand each worker the same durations table, and the progress file (the
    worker appends its tests' own timeouts to it)."""
    if _PROGRESS_FH[0] is not None and not _PROGRESS_WORKER[0] and node.config is _PROGRESS_OWNER_CFG[0]:
        node.workerinput["rsi_progress"] = os.environ.get("RSI_PROGRESS_FILE")
    if any(node.config.getoption(o) is not None for o in ("fast", "slow", "rotate")):
        node.workerinput["rsi_durations"] = _durations(node.config)


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node, error):
    """xdist controller: a worker's --fast/--slow count and filter record (all workers collect
    alike)."""
    _signal_nodedown(node, error)
    if error is not None:     # xdist passes no error for a worker that ended its session
        wid = getattr(getattr(node, "gateway", None), "id", "?")
        why = " ".join(str(error).split())[:300] or "-"
        _progress_write(node.config, "W", wid, why)    # at once: a kill would lose the controller's buffered output
        node.config.stash.setdefault(_WORKERS_DOWN, []).append(f"{wid} ({why})")
    out = getattr(node, "workeroutput", {})
    if out.get("rsi_speed"):
        node.config.stash[_SPEED] = out["rsi_speed"]
    if out.get("rsi_rotated"):
        node.config.stash[_ROTATED] = out["rsi_rotated"]
    if out.get("rsi_filtered"):
        node.config.stash[_FILTERED] = out["rsi_filtered"]
    if "rsi_census" in out:
        node.config.stash[_CENSUS] = out["rsi_census"]
    if out.get("rsi_timing_miscount"):
        node.config.stash[_MISCOUNT] = out["rsi_timing_miscount"]
    if out.get("rsi_undeclared_tier"):
        node.config.stash[_UNDECLARED] = out["rsi_undeclared_tier"]  # guard: undeclared-tier-xdist


def longest_first(units: dict, seconds: dict, hops: dict | None = None) -> list:
    """The scopes of ``units`` ({scope: [test key, ...]}), nearest the change first when ``hops``
    ({repo-relative test file: hops from the change}, a reach.json's "files") reaches any of a scope's
    files, then longest first: a unit's estimate is the sum of its tests' recorded ``seconds``, a test
    with no record counted at the mean of the recorded ones (none recorded: 1 s each, so the order is
    by test count, xdist's own). Ties keep the given order."""
    known = [seconds[k] for keys in units.values() for k in keys if k in seconds]
    mean = sum(known) / len(known) if known else 1.0
    estimate = {scope: sum(seconds.get(k, mean) for k in keys) for scope, keys in units.items()}
    near = {scope: min((hops[f] for f in {k.partition("::")[0] for k in keys} if f in (hops or {})),
                       default=math.inf) for scope, keys in units.items()}
    return sorted(units, key=lambda scope: (near[scope], -estimate[scope]))


def reach_hops() -> dict:
    """The "files" of the reach.json that RSI_REACH_FILE names (tier.py --since writes it), or {}: none
    named, or one that does not read, which leaves the order longest first."""
    try:
        files = json.loads(Path(os.environ["RSI_REACH_FILE"]).read_text())["files"]
        return {f: d for f, d in files.items() if isinstance(d, int)}
    except (KeyError, OSError, ValueError, TypeError, AttributeError):
        return {}


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_make_scheduler(config, log):
    """xdist controller: ``--dist loadgroup`` hands its work units (a file, or an xdist_spread
    test) out nearest the change first (reach_hops), then longest first by recorded seconds. xdist
    orders them by test count, so a slow file of few tests or a spread test started last and set the
    leg's end (kbm02, 198 s, started 379 s into the 630 s kernelbox leg)."""
    if config.getvalue("dist") != "loadgroup":
        return None
    return _longest_first_scheduler(config, log)  # guard: longest-first


def _longest_first_scheduler(config, log):
    from xdist.scheduler import LoadGroupScheduling   # lazy: xdist is optional, and only its controller gets here

    seconds, hops = _durations(config), reach_hops()

    class LongestFirstScheduling(LoadGroupScheduling):
        ordered = False

        def _assign_work_unit(self, node):
            # schedule() fills the queue, by test count, then assigns the first units: order it once, here
            if not self.ordered:
                self.ordered = True
                keys = {scope: [_test_key(config, nodeid) for nodeid in tests]
                        for scope, tests in self.workqueue.items()}
                self.workqueue = OrderedDict((scope, self.workqueue[scope])
                                             for scope in longest_first(keys, seconds, hops))
            super()._assign_work_unit(node)

        def remove_node(self, node):
            # xdist's own puts back every unit a dead worker was ever given, finished ones too. Here only the
            # units with a test left go back, at the end of the queue as there (at the front, a test that
            # kills every worker would use up the restarts before the rest ran); then every worker is
            # topped up.
            workload = self.assigned_work.pop(node)
            left = [(scope, unit) for scope, unit in workload.items() if not all(unit.values())]
            if not left:
                return None
            crashed = next(nodeid for _scope, unit in left for nodeid, done in unit.items() if not done)
            self.workqueue.update(left)
            for other in list(self.assigned_work):
                self._reschedule(other)
            return crashed

        def _reschedule(self, node):
            # A replacement still collecting has no collection to map a unit onto: xdist popped one for it
            # and raised, which left that unit with a worker that never got it.
            if node not in self.registered_collections:
                return
            super()._reschedule(node)
            self._top_up(node)  # guard: crash-requeue

        def _top_up(self, node):
            # A worker runs a test only once it holds the next one, or its shutdown. xdist adds one unit
            # per call, so a dead worker's replacement, given a unit of one test, waited forever with work
            # still queued and no test to finish (batch 0725a's kernelscope leg: 35 tests never ran, ended
            # by the stall kill). Add units until it holds two tests, or shut it down once none is left.
            while not node.shutting_down and self._pending_of(self.assigned_work.get(node, {})) < 2:
                super()._reschedule(node)

    return LongestFirstScheduling(config, log)


@pytest.hookimpl(trylast=True)
def pytest_sessionstart(session):
    _signal_session_start(session)
    config = session.config
    _SESSIONS.append(config)
    if config.getoption("record_durations") and not hasattr(config, "workerinput"):
        config.stash[_RECORDED] = {}
        config.stash[_RECORDED_TIERS] = {}
        config.stash[_LOAD] = _load_per_core()
        config.pluginmanager.register(_Recorder(config), "rsi-durations-recorder")


class _Recorder:
    def __init__(self, config):
        self.config = config
        self.reused: set = set()    # node ids whose PASS the gate result cache reused

    def pytest_runtest_logreport(self, report):
        rec = self.config.stash[_RECORDED]
        props = dict(getattr(report, "user_properties", None) or ())
        # a test whose stored PASS rsi_core.gatecache reused (sass-isa's test_gates.py says so during the call)
        # ran nothing, so none of its reports count: its setup's fraction of a second, counted before the call
        # report says so, would replace the gate's minutes on a quiet box (merge_recorded), and longest_first
        # would then start it last when it next runs
        if props.get("gatecache") == "reused" or report.nodeid in self.reused:
            self.reused.add(report.nodeid)
            rec.pop(report.nodeid, None)  # guard: durations-reused
            return
        rec[report.nodeid] = rec.get(report.nodeid, 0.0) + (report.duration or 0.0)
        # the tier pytest_collection_modifyitems gave the test, carried on its report (keywords would
        # also hold parametrize ids and directory names), so make quick can price a cpu leg by its cpu
        # tests alone
        tier = props.get("rsi_tier")
        if tier in TIERS:
            self.config.stash[_RECORDED_TIERS][report.nodeid] = tier  # guard: durations-tier


def _recorded_tests(data) -> dict:
    tests = data.get("tests") if isinstance(data, dict) else None
    if not isinstance(tests, dict):
        return {}
    out: dict = {}
    for k, v in tests.items():       # a record from before the scheduling change may carry the group suffix
        if isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool) \
                and 0 <= v <= MAX_TEST_S:   # NaN, inf and 10**309 are not durations
            out[strip_group_suffix(k)] = max(float(v), out.get(strip_group_suffix(k), 0.0))
    return out


def _recorded_tiers(data) -> dict:
    """{node id: tier} a durations file records (none in a file written before tiers were)."""
    tiers = data.get("tiers") if isinstance(data, dict) else None
    if not isinstance(tiers, dict):
        return {}
    return {strip_group_suffix(k): v for k, v in tiers.items() if isinstance(k, str) and v in TIERS}


def _load_per_core() -> float | None:
    try:
        return os.getloadavg()[0] / (os.cpu_count() or 1)
    except OSError:
        return None


def merge_recorded(stored: dict, got: dict, loaded: bool) -> dict:
    """A unit's recorded seconds after a run that measured ``got``: a quiet run's replace the stored
    ones; a loaded run's only add the tests with none and lower the others (seconds measured on a busy
    box are an upper bound on the test's own)."""
    out = dict(stored)
    for k, v in got.items():
        if loaded and k in out:
            v = min(out[k], v)  # guard: durations-loaded
        out[k] = v
    return out


def _write_durations(config) -> None:
    try:
        _merge_durations(config)
    except Exception as e:  # noqa: BLE001 -- recording must not change a verdict
        sys.stderr.write(f"[rsi --record-durations] not recorded: {type(e).__name__}: {e}\n")


def _rsi_core(name: str):
    """rsi_core.<name>, loaded only when a hook needs it (the plugin itself needs no rsi_core): the
    venv's, else this checkout's core/."""
    import importlib
    try:
        return importlib.import_module(f"rsi_core.{name}")
    except ImportError:
        sys.path.append(str(Path(__file__).resolve().parents[1] / "core"))
        return importlib.import_module(f"rsi_core.{name}")


def _rsi_io():
    """rsi_core.io, loaded only when durations or a sample's left-out tests are recorded."""
    return _rsi_core("io")


def _pin_toolkit() -> None:
    """Every test compiles with the toolkit rsi_core resolves, never the release a stale shell's
    PATH names first (rsi_core.toolkit.pin_path): a shell started before a toolkit move kept the old
    release ahead, so a bare nvcc, ptxas or cuobjdump in a test changed with the shell. A checkout
    whose rsi_core does not load is left as it is."""
    try:
        tk = _rsi_core("toolkit")
        if tk.pin_path(os.environ) and any(tk.oracle_tool(n) for n in tk.ORACLE_TOOLS) \
                and tk.oracle_bin() is None:
            # the runner's header says it too; a pytest started by hand says it here
            sys.stderr.write("rsi_pytest: WARNING: no directory of this user's under /tmp takes the "
                             "nvdisasm oracle's link, so a bare nvdisasm here runs the compile toolkit's\n")
    except (ImportError, AttributeError):
        pass


def _toolkit_line() -> str | None:
    """``[rsi toolkit] nvcc V (path), ptxas V (path), nvdisasm V (path, the ISA oracle)``: the tools this run
    compiled and disassembled with (rsi_core.toolkit.resolved), or None when this checkout's rsi_core cannot
    say. Every pytest prints it, a leg's, a rerun's alone and a bare one, so each log names its toolkit."""
    try:
        tk = _rsi_core("toolkit")
        return "[rsi toolkit] " + tk.describe(tk.resolved())
    except Exception:       # a summary line never fails a run
        return None


def _merge_durations(config) -> None:
    rec = config.stash.get(_RECORDED, None)
    if not rec:
        return
    root, _rows = _units(config)
    if not os.environ.get("RSI_DURATIONS_DIR") and not (root / "units.toml").is_file():
        # the unit would be named after the run's own dir: a forged leg in a test's temp dir wrote
        # `test_the_rerun_records_the_tre0.json` into the box's durations
        sys.stderr.write(f"[rsi --record-durations] not recorded: no units.toml at or above {config.rootpath} "
                         "names a unit, and RSI_DURATIONS_DIR does not say where\n")
        return  # guard: durations-no-unit
    loads = [x for x in (config.stash.get(_LOAD, None), _load_per_core()) if x is not None]
    loaded = not loads or max(loads) > QUIET_LOAD_PER_CORE   # no load figure: keep what is recorded
    if loaded:
        sys.stderr.write("[rsi --record-durations] the box was loaded ("
                         + (f"{max(loads):.2f} per core" if loads else "load unknown")
                         + f", quiet is at most {QUIET_LOAD_PER_CORE:g}): its seconds only add tests "
                         "and lower recorded ones\n")
    rsi_io = _rsi_io()
    by_unit: dict = {}
    tiers_by_unit: dict = {}
    rec_tiers = config.stash.get(_RECORDED_TIERS, None) or {}
    for nodeid, secs in rec.items():
        key = _test_key(config, nodeid)
        unit = _unit_for(config, key)
        by_unit.setdefault(unit, {})[key] = round(secs, 3)
        if nodeid in rec_tiers:
            tiers_by_unit.setdefault(unit, {})[strip_group_suffix(key)] = rec_tiers[nodeid]
    d = durations_dir()
    d.mkdir(parents=True, exist_ok=True)   # an OSError here is the caller's warning
    for unit, got in by_unit.items():
        path = d / f"{unit}.json"
        try:
            with rsi_io.locked(d / f".{unit}", mkdir=False):
                try:
                    data = json.loads(path.read_text())
                except (OSError, ValueError):
                    data = {}
                tests = merge_recorded(_recorded_tests(data), got, loaded)
                tiers = _recorded_tiers(data)
                tiers.update(tiers_by_unit.get(unit, {}))
                # timing hints a quiet run records again: no fsync, as before
                rsi_io.atomic_write_json(path, {"version": 1, "tests": tests,
                                                "tiers": {k: v for k, v in tiers.items() if k in tests}},
                                         sort_keys=True, indent=0, fsync=False)
        except OSError as e:
            sys.stderr.write(f"[rsi --record-durations] {unit}: not recorded: {e}\n")


def pytest_sessionfinish(session):
    _signal_session_finish(session)
    config = session.config
    if _SESSIONS and _SESSIONS[-1] is config:
        _SESSIONS.pop()
    if hasattr(config, "workerinput"):
        if _SPEED in config.stash:
            config.workeroutput["rsi_speed"] = config.stash[_SPEED]
        if _ROTATED in config.stash:
            config.workeroutput["rsi_rotated"] = config.stash[_ROTATED]
        if _FILTERED in config.stash:
            config.workeroutput["rsi_filtered"] = config.stash[_FILTERED]
        if _CENSUS in config.stash:
            config.workeroutput["rsi_census"] = config.stash[_CENSUS]
        if _MISCOUNT in config.stash:
            config.workeroutput["rsi_timing_miscount"] = config.stash[_MISCOUNT]
        if _UNDECLARED in config.stash:
            config.workeroutput["rsi_undeclared_tier"] = config.stash[_UNDECLARED]
        return
    if _MISCOUNT in config.stash:
        # what pytest prints for a UsageError, and its exit code: never rerun as a test failure
        sys.stderr.write(f"ERROR: {config.stash[_MISCOUNT]}\n")
        session.exitstatus = pytest.ExitCode.USAGE_ERROR  # guard: timing-count-xdist
    if _UNDECLARED in config.stash:
        sys.stderr.write(f"ERROR: {config.stash[_UNDECLARED]}\n")
        session.exitstatus = pytest.ExitCode.USAGE_ERROR  # guard: undeclared-tier-exit
    _write_durations(config)
    if _deferred_timing(config) and not session.exitstatus:
        # the tests --timing auto left out did not run: never a green exit for them, even with no
        # terminal (-p no:terminal) or a report (--junitxml) that only lists what ran
        session.exitstatus = pytest.ExitCode.TESTS_FAILED  # guard: timing-auto-exit
    down = config.stash.get(_WORKERS_DOWN, None)
    # not only over a pass: a run its filters emptied (exit 5) reads as empty and green too
    if down and session.exitstatus in (pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED):
        sys.stderr.write(f"\n[rsi worker down] {len(down)} xdist worker(s) went down before ending their session: "
                         f"{', '.join(down)}. Their tests may have passed, but a worker that dies is no pass, so the "
                         "run fails\n")
        session.exitstatus = pytest.ExitCode.TESTS_FAILED  # guard: worker-down


def _emptied_by(config) -> str | None:
    return _emptied_text(config.stash.get(_FILTERED, None))


def _emptied_text(rec) -> str | None:
    """What a filter record (_FILTERED) says when the plugin's own filters left nothing: the text of the
    `[rsi nothing selected]` line, or None."""
    if not rec or rec[0] == 0 or rec[2] != 0:
        return None
    hit = [(name, flag, n) for name, flag, n in rec[1] if n]
    names = [name for name, _flag, _n in hit]
    what = " and ".join(names) + (" filters" if len(names) > 1 else " filter")
    return (f"after the {what}: {rec[0]} collected, "
            + ", ".join(f"{flag} deselected {n}" for _name, flag, n in hit))


def _rerun_command(config, flag: str, limit: float) -> str:
    args, out, skip = list(config.invocation_params.args), [], False
    for i, a in enumerate(args):
        if skip:
            skip = False
            continue
        if a in ("--fast", "--slow"):
            nxt = args[i + 1] if i + 1 < len(args) else ""
            skip = bool(re.fullmatch(r"\d+(\.\d*)?", nxt))
            continue
        if a.startswith(("--fast=", "--slow=")):
            continue
        out.append(a)
    return shlex.join([sys.executable, "-m", "pytest", *out, f"{flag}={limit:g}"])


def _undeclared_tiers(config, items) -> str:
    """Why the tests whose tier their unit does not declare would run in no ``make check*`` target, or "".
    Only a test inside a units.toml row's path is checked, and BY_HAND_ONLY's tests always pass (while
    the run still collects them)."""
    _units(config)
    declared = config.stash.get(_TIERS, {})
    bad: dict = {}
    keys, files = set(), set()
    for i in items:
        if isinstance(i, Vacuous) or not i.rsi_tiers:
            continue
        key = _test_key(config, i.nodeid)
        keys.add(key)
        files.add(key.split("::", 1)[0])
        unit, t = _unit_for(config, key, strict=True), i.rsi_tiers[0]
        if unit in declared and t not in declared[unit] and key not in BY_HAND_ONLY:
            bad.setdefault((unit, t), []).append(i.nodeid)
    out = [f"unit {u!r} declares no {t!r} tier in units.toml, so no make check* target runs its {len(ids)} "
           f"{t} test(s): give the row that tier: {', '.join(ids[:5])}{' ...' if len(ids) > 5 else ''}"
           for (u, t), ids in sorted(bad.items())]
    # only a run that collects whole files can tell a stale entry (-k, -m or a test id select less)
    whole = not config.getoption("keyword") and not config.getoption("markexpr") \
        and not any("::" in str(a) for a in config.args)
    out += [f"BY_HAND_ONLY names {k!r}, which its file no longer collects: drop the entry"
            for k in sorted(BY_HAND_ONLY) if whole and k.split("::", 1)[0] in files and k not in keys]
    return "; ".join(out)


def _timing_count_error(marked, count, mode):
    return pytest.UsageError(
        f"--timing {mode} {'selected' if mode == 'only' else 'left out'} {len(marked)} timing test(s), "
        f"--timing-count expects {count} (units.toml `timing`); a timing mark was added or dropped: "
        + (", ".join(i.nodeid for i in marked) or "none"))


def _defined_ids(text):
    """The ids docs/KNOWN_ISSUES.md defines. A mapping row defines its issue number only while its KI id
    is an entry of its own, and never defines the KI id itself, so deleting an entry retires both."""
    rows = MAPPED_ID.findall(text)
    own = set(DEFINED_ID.findall(MAPPED_ROW_LINE.sub("", text)))
    return own | {issue for ki, issue in rows if ki in own}


def _known_ids(config):
    if _KNOWN not in config.stash:
        f = next((d / "docs" / "KNOWN_ISSUES.md" for d in (config.rootpath, *config.rootpath.parents)
                  if (d / "docs" / "KNOWN_ISSUES.md").is_file()), None)
        text = f.read_text() if f else None
        config.stash[_KNOWN] = _defined_ids(text) if text is not None else None
    return config.stash[_KNOWN]


def _bad_xfail(item):
    if (m := item.get_closest_marker("xfail")) is None:
        return None
    if not m.kwargs.get("strict", item.config.getini("xfail_strict")):
        return "xfail without strict=True: a known red is carried only as xfail(strict=True, reason=<bug id>)"
    if not m.kwargs.get("run", True):
        return "xfail(run=False) never runs the test: a known red must run and fail"  # guard: xfail-run
    reason = str(m.kwargs.get("reason", ""))
    if not BUG_ID.match(reason):
        return f"xfail reason {reason!r} does not start with a bug id (e.g. '#1234: ...')"
    ids, bug = _known_ids(item.config), LEAD_ID.match(reason).group(0)
    if ids is not None and bug not in ids:
        return f"xfail id {bug!r} is not an entry of docs/KNOWN_ISSUES.md"  # guard: xfail-known-id
    return None


def _xfail_active(item) -> bool:
    """A marker with a false condition declares nothing, so an imperative pytest.xfail() under it
    is a skip like any other."""
    try:
        from _pytest.skipping import evaluate_xfail_marks
    except ImportError:   # pytest moved it: fall back to the marker's presence
        return item.get_closest_marker("xfail") is not None
    return evaluate_xfail_marks(item) is not None


def _fail(rep, msg):
    rep.outcome, rep.longrepr = "failed", msg
    if hasattr(rep, "wasxfail"):
        del rep.wasxfail


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    rep = yield
    if rep.failed and call.excinfo is not None:      # the progress file's F line (xdist sends it with the report)
        rep.rsi_exception = call.excinfo.typename
    tier = item.config.getoption("tier")
    if not tier:
        return rep
    # setup: the marks the test was collected with; call: one the test added
    # while it ran (request.node.add_marker) is held to the same rules
    bad = _bad_xfail(item) if rep.when in ("setup", "call") else None
    if bad:
        _fail(rep, f"[rsi --tier {tier}] {bad}")  # guard: xfail-shape
    elif rep.skipped and not (hasattr(rep, "wasxfail") and _xfail_active(item)) and not skips_allowed():
        why = rep.wasxfail if hasattr(rep, "wasxfail") else _reason(rep.longrepr)
        _fail(rep, f"[rsi --tier {tier}] a skip is a failure in a tier run: {why}")  # guard: tier-skip
    return rep


def pytest_report_header(config):
    """The toolkit this run resolves, through rsi_core's resolvers rather than the shell's PATH, which
    a session started before a toolkit move still carries (``python3 -m rsi_core toolkit`` checks it
    whole). Paths only: no tool runs."""
    try:
        from rsi_core import nvdisasm, toolkit
    except ImportError:
        return None

    def found(resolve):
        try:
            return resolve() or "missing"
        except Exception as exc:     # a refusal is part of the header, never a failed session
            return f"refused ({type(exc).__name__})"
    tools = {name: found(lambda name=name: toolkit.cuda_tool(name)) for name in ("nvcc", "ptxas", "cuobjdump")}
    tools["nvdisasm"] = found(nvdisasm.path)
    return (f"toolkit: epoch {toolkit.EPOCH or 'none'}, root {toolkit.ROOT}, "
            + ", ".join(f"{name} {where}" for name, where in tools.items()))


def pytest_terminal_summary(terminalreporter, config):
    stats, keys = terminalreporter.stats, ("passed", "failed", "error", "skipped", "xfailed", "xpassed", "deselected")
    xdist = config.pluginmanager.has_plugin("dsession")  # xdist workers deselect; the controller never sees it
    counts = " ".join(f"{k}={'?' if xdist and k == 'deselected' else len(stats.get(k, []))}" for k in keys)
    secs = time.monotonic() - config.stash.get(_START, time.monotonic())
    line = f"[rsi] unit={config.rootpath.name} tier={config.getoption('tier') or 'all'} {counts} seconds={secs:.1f}"
    load = f"{_load_text(config.stash.get(_LOAD_START, None))}->{_load_text(_load_1min())}/{_cores()}"
    line += f" load={load}"  # guard: load-stamp
    toolkit = None if hasattr(config, "workerinput") else _toolkit_line()
    if toolkit:      # before the [rsi] line, which tier.py reads as the last "[rsi]" one
        terminalreporter.write_line(toolkit)
    terminalreporter.write_line(line)  # guard: summary
    empty = _emptied_by(config)
    if empty:
        terminalreporter.write_line(f"[rsi nothing selected] {empty}")  # guard: emptied-by
    if config.getoption("tier_census") and not hasattr(config, "workerinput"):
        census = json.dumps(config.stash.get(_CENSUS, {}), sort_keys=True, separators=(",", ":"))
        terminalreporter.write_line(f"[rsi tier census] {census}")
    for optin in _optin_lines(config.stash.get(_FILTERED, None)):
        terminalreporter.write_line(optin)
    fast, slow = config.getoption("fast"), config.getoption("slow")
    if fast is not None or slow is not None:
        n, s = config.stash.get(_SPEED, [0, 0.0])
        if fast is not None:
            terminalreporter.write_line(
                f"[rsi --fast={fast:g}] deselected {n} slow test(s) (recorded >= {fast:g}s each, "
                f"{s:.0f}s in all); run them: {_rerun_command(config, '--slow', fast)}")
        else:
            terminalreporter.write_line(
                f"[rsi --slow={slow:g}] deselected {n} test(s) recorded under {slow:g}s (or never "
                f"recorded); the rest: {_rerun_command(config, '--fast', slow)}")
    if config.getoption("rotate"):
        n, s = config.stash.get(_ROTATED, [0, 0.0])
        terminalreporter.write_line(
            f"[rsi --rotate {config.getoption('rotate')}] left {n} slow test(s) to the other slots (recorded >= "
            f"{ROTATE_S:g}s each, {s:.0f}s in all); the extreme tier runs every one (docs/dev/TEST_TIERS.md)")
    if hasattr(config, "workerinput"):
        return
    deferred = _deferred_timing(config)
    if deferred:
        timing_line = (f"[rsi timing] {deferred} timing test(s) left out of this parallel run (--timing "
                       f"auto): their budget would time the xdist crowd, not the code; the run is red "
                       f"until they pass alone: {_serial_command(config, ['--timing', 'only'])}")
        terminalreporter.write_line(timing_line)  # guard: timing-follow-up
    reds = _reds(stats)
    if reds:
        timed = sum(reds.values())
        alone = (f"[rsi load] {len(reds)} failed at load {_load_text(_load_1min())}/{_cores()} "
                 f"({timed} marked timing): a red that passes alone is still a bug, in the test or the code, "
                 f"so file it in the issue tracker rather than retry it; "
                 f"rerun them alone: {_alone_command(config, list(reds))}")
        terminalreporter.write_line(alone)  # guard: rerun-alone


def _optin_lines(rec) -> list[str]:
    """The `[rsi optin]` line of a filter record (_FILTERED), which testing/affected.py reads, if its optin
    filter left any test out."""
    return [f"[rsi optin] {n} opt-in test(s) not selected: set {flag.split(' ', 1)[1].replace(',', ', ')} to run them"
            for name, flag, n in (rec[1] if rec else ()) if name == "optin" and n]


def _load_1min() -> float | None:
    try:
        return os.getloadavg()[0]
    except OSError:                    # no load average on this platform
        return None


def _load_text(load) -> str:
    return "?" if load is None else f"{load:.1f}"


def _cores() -> str:
    return str(os.cpu_count() or "?")


def _reds(stats) -> dict:
    """{node id: marked timing} of the run's failed and errored reports, in order, once each."""
    out: dict = {}
    for key in ("failed", "error"):
        for rep in stats.get(key, []):
            nodeid = strip_group_suffix(getattr(rep, "nodeid", "") or "")
            if nodeid:
                out[nodeid] = out.get(nodeid, False) or "timing" in getattr(rep, "keywords", {})
    return out


def _in_dir(where, argv: list) -> str:
    """``argv`` as a shell command that runs in ``where``, whichever directory it is pasted in."""
    return f"cd {shlex.quote(str(where))} && {shlex.join(argv)}"


def _alone_command(config, ids: list) -> str:
    """One process for ``ids`` and nothing else, with this run's tier."""
    argv = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider"]
    if config.pluginmanager.hasplugin("xdist"):
        argv += ["-n", "0"]
    if config.getoption("tier"):
        argv += ["--tier", config.getoption("tier")]
    return _in_dir(config.rootpath, [*argv, *ids])     # node ids are rootdir-relative


#: xdist's options that take a value: the serial follow-up of a parallel run drops them
_XDIST_VALUE_OPTS = ("-n", "--numprocesses", "--maxprocesses", "--dist", "--tx")


def _serial_command(config, extra: list) -> str:
    """This run's own arguments without xdist's options or --timing, plus ``extra``, in one process."""
    out, skip = [], False
    for a in config.invocation_params.args:
        if skip:
            skip = False
            continue
        name = a.split("=", 1)[0]
        if name in (*_XDIST_VALUE_OPTS, "--timing"):
            skip = "=" not in a
            continue
        if a.startswith("-n") and not a.startswith("--") and len(a) > 2:    # -n4, -nauto
            continue
        out.append(a)
    # the run's own arguments are relative to where it was started, not to its rootdir
    return _in_dir(config.invocation_params.dir, [sys.executable, "-m", "pytest", *out, *extra, "-n", "0"])


def _stdout_file() -> str | None:
    """The file this run's output goes to (``> run.log``), or None for a terminal or a pipe."""
    try:
        path = os.readlink("/proc/self/fd/1")
    except OSError:
        return None
    return path if os.path.isfile(path) else None


# ---- progress: what was collected, started and finished (tier.py reads it when it kills a hung leg)
#
# ``RSI_PROGRESS_FILE`` (set by tier.run_leg, an absolute path) names a file one process appends to as the run goes,
# one tab-separated line per event, flushed at once: ``C <id>`` per collected test, ``T <id> <seconds>`` for a test
# with its own ``timeout`` marker (pytest-timeout), with a last field ``call`` when that timeout bounds the call alone
# (``func_only``; its seconds are ``-`` for the run's default), ``B <id> <Unix time> <worker>`` when the test's
# timeout starts to run (its protocol, or its call for a ``call`` one), ``E <id> <worker>`` when it stops (its
# protocol ends, or a ``call`` one's call), the worker being the xdist worker's id or ``-``,
# ``S <id>`` when a test starts, ``R <id>`` when it is finished
# (its teardown reported, or a crash xdist reported for it), ``W <worker id> <why>`` from the xdist controller when a
# worker goes down before it ends its session, ``D <id> <seconds>`` for each setup, call and
# teardown report's duration, and ``F <id> <exception type>`` for each failed report (``-`` when no exception made
# it, such as a crashed worker); a reader takes the fields it knows and ignores any that follow, so a later field can
# be added. A hung run leaves exactly what was running, and a killed one the failures pytest never summarised. Ids have
# backslash, tab, newline and carriage return escaped. The process that opens it (the xdist controller, or the only
# process) marks itself in ``RSI_PROGRESS_OWNER``: a pytest run nested inside a test, which inherits the environment,
# never touches the file; xdist workers append only their ``T``, ``B`` and ``E`` lines. ``B`` comes from the process that runs
# the test, so a reader that was paused still times the test from when it really started.

_SESSIONS: list = []                 # the pytest sessions running in this process, innermost last
_PROGRESS_OWNER_CFG: list = [None]   # the config whose session opened the file: a pytest.main() inside one of its tests
                                     # (the same process, the same plugin) neither writes to it nor closes it
_PROGRESS_FH: list = [None]          # the open file in this process
_PROGRESS_WORKER: list = [False]     # ...and whether this process is an xdist worker (it writes ``T``, ``B`` and ``E`` only)
_PROGRESS_COLLECTED: list = [False]


def _escape_id(nodeid: str) -> str:
    return (strip_group_suffix(nodeid).replace("\\", "\\\\").replace("\t", "\\t").replace("\n", "\\n")
            .replace("\r", "\\r"))


def _progress_open(config) -> None:
    path = os.environ.get("RSI_PROGRESS_FILE")
    owner = os.environ.get("RSI_PROGRESS_OWNER")
    if not path or _PROGRESS_FH[0] is not None:
        return
    _PROGRESS_COLLECTED[0] = False                       # a new session in this interpreter starts over
    try:
        if hasattr(config, "workerinput"):               # an xdist worker of the owning controller: T, B and E lines
            given = config.workerinput.get("rsi_progress")      # handed over by pytest_configure_node
            if given:
                _PROGRESS_FH[0] = open(given, "a")
                _PROGRESS_WORKER[0] = True
                _PROGRESS_OWNER_CFG[0] = config          # a pytest.main() inside one of its tests is not its own
        elif owner is None:                              # nothing owns it yet: this process does
            open(path, "w").close()                      # truncated once; every writer then appends (a handle
            _PROGRESS_FH[0] = open(path, "a")            # opened "w" would overwrite what the workers append)
            _PROGRESS_OWNER_CFG[0] = config
            os.environ["RSI_PROGRESS_OWNER"] = str(os.getpid())
    except OSError:
        pass


def _progress_close(config=None) -> None:
    if config is not None and _PROGRESS_OWNER_CFG[0] is not None and config is not _PROGRESS_OWNER_CFG[0]:
        return                                           # an inner session's end is not the file's
    _PROGRESS_OWNER_CFG[0] = None
    fh, _PROGRESS_FH[0] = _PROGRESS_FH[0], None
    _PROGRESS_WORKER[0] = False
    if fh is not None:
        fh.close()
        if os.environ.get("RSI_PROGRESS_OWNER") == str(os.getpid()):
            os.environ.pop("RSI_PROGRESS_OWNER", None)


def _progress_write(config, kind: str, nodeid: str, extra: str = "") -> None:
    fh = _PROGRESS_FH[0]
    if fh is None or (_PROGRESS_WORKER[0] and kind not in ("T", "B", "E")):
        return
    if _SESSIONS and _PROGRESS_OWNER_CFG[0] is not None and _SESSIONS[-1] is not _PROGRESS_OWNER_CFG[0]:
        return                                           # an inner pytest.main(): not this run's tests
    try:
        fh.write(f"{kind}\t{_escape_id(nodeid)}" + (f"\t{extra}" if extra else "") + "\n")
        fh.flush()
    except (OSError, ValueError):
        pass


def _func_only_ini(config) -> bool:
    try:
        return bool(config.getini("timeout_func_only"))
    except (ValueError, KeyError):                       # no pytest-timeout: no such ini key
        return False


def _own_timeout(item, func_only: bool = False) -> tuple[float | None, bool]:
    """``(the test's own pytest-timeout bound: None for the run's default, 0 for none; whether it bounds the call
    alone)``. ``func_only`` is the ini's ``timeout_func_only``, which a marker's own ``func_only`` overrides: then
    setup and teardown are outside the bound, and the call is inside it (it was written as no bound, so a
    call that timed out and then hung was never overdue)."""
    marker = item.get_closest_marker("timeout")
    if marker is not None:
        func_only = bool(marker.kwargs.get("func_only", func_only))
    if marker is None:
        return None, func_only
    try:
        return float(marker.args[0] if marker.args else marker.kwargs.get("timeout")), func_only
    except (TypeError, ValueError):
        return None, func_only


def _progress_collected(config, items) -> None:
    only = not hasattr(config, "workerinput")
    func_only = _func_only_ini(config)
    for item in items:
        if only:
            _progress_write(config, "C", item.nodeid)
        limit, call_only = _own_timeout(item, func_only)
        if limit is not None or call_only:
            _progress_write(config, "T", item.nodeid, ("-" if limit is None else f"{limit:g}") + ("\tcall" if call_only else ""))


def _call_only(item) -> bool:
    return _PROGRESS_FH[0] is not None and _own_timeout(item, _func_only_ini(item.config))[1]


def _progress_clock(item, kind: str) -> None:
    """``B`` (its timeout starts to run now) or ``E`` (it stopped), with the xdist worker that runs the test, which
    runs one at a time: the reader keys each stamp by it, since the controller's S and R lines come in no fixed
    order against these."""
    worker = os.environ.get("PYTEST_XDIST_WORKER") or "-"
    item.stash[_CLOCK_OPEN] = kind == "B"
    _progress_write(item.config, kind, item.nodeid, (f"{time.time():.3f}\t" if kind == "B" else "") + worker)


@pytest.hookimpl(wrapper=True, trylast=True)
def pytest_runtest_call(item):
    """A timeout of the call alone runs from ``B`` to ``E``, written inside pytest-timeout's own timer (trylast: the
    innermost wrapper, so a call wrapper of another plugin or a conftest that waits is outside both). Only a call that returns stops the clock here: one that raised (pytest-timeout fired, say) keeps it until its
    protocol ends, after its failed report is written (_TimeoutClock), and one that never returns writes no ``E``,
    so it stays overdue."""
    call_only = _call_only(item)
    if call_only:
        _progress_clock(item, "B")
    result = yield
    if call_only:
        _progress_clock(item, "E")
    return result


class _TimeoutClock:
    """The clock of a timeout over setup, call and teardown: its ``B`` is written in a tryfirst protocol hookwrapper,
    outside pytest-timeout's own, whose timer starts before setup, so the stamp is at or before that start. Its ``E``, and that of a call-only clock whose call raised, is written when the protocol ends;
    a protocol that never ends writes none. A plugin of its own, since the module's own protocol wrapper keeps
    its place."""

    @staticmethod
    @pytest.hookimpl(hookwrapper=True, tryfirst=True)
    def pytest_runtest_protocol(item, nextitem):
        if _PROGRESS_FH[0] is not None and not _call_only(item):
            _progress_clock(item, "B")
        try:
            yield
        finally:
            if _PROGRESS_FH[0] is not None and item.stash.get(_CLOCK_OPEN, False):
                _progress_clock(item, "E")


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_node_collection_finished(node, ids):
    """xdist controller: the first worker's collection is every worker's."""
    if not _PROGRESS_COLLECTED[0]:
        _PROGRESS_COLLECTED[0] = True
        for tid in ids:
            _progress_write(node.config, "C", tid)


# A worker's resident set grows over a leg and glibc keeps freed heap: the c20 trace had four kernelscope workers at
# 5.3 / 4.6 / 2.8 / 2.0 GB, and a probe found one file whose tests left 2.8 GB resident of which malloc_trim(0) gave back
# 1.8 GB (gc.collect gave back nothing: the memory was free, not live). The plugin trims the heap when the next test
# file starts. RSI_MALLOC_TRIM=0 turns it off.
_TRIM = {"file": None, "libc": None, "n": 0, "controller": False, "last": 0.0}
#: no trim under this resident set (nothing worth giving back), and no two closer than this (a trim on a multi-GB heap
#: can take a second; xdist replays logstart in its controller too, where it is skipped altogether)
_TRIM_MIN_RSS_GB = 0.5
_TRIM_MIN_GAP_S = 5.0


def _rss_gb() -> float:
    try:
        with open("/proc/self/statm") as fh:
            return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2 ** 30
    except (OSError, ValueError, IndexError):
        return 0.0


def _malloc_trim() -> int | None:
    try:
        if _TRIM["libc"] is None:
            import ctypes
            _TRIM["libc"] = ctypes.CDLL("libc.so.6")
        got = int(_TRIM["libc"].malloc_trim(0))
        _TRIM["n"] += 1
        return got
    except (OSError, AttributeError):          # not glibc: nothing to give back
        _TRIM["libc"] = False
    except Exception:                          # noqa: BLE001 - a memory courtesy never fails a test
        pass
    return None


#: `sass serve` children a worker keeps from one test file to the next. Each holds its whole schema, 0.5-2 GB, and a
#: worker kept one per schema any earlier file used: integ's kernelscope worker of batch 0725a held eight, 6.8 GB beside
#: its own 4.2 GB. At a file boundary the least recently used go (sass_client.park_idle, which sass-isa's conftest also
#: calls); a parked one starts again on its next request (1-7 s) and replays its sessions. RSI_PARK_SERVES=0 keeps them.
_KEEP_SERVES = 2


def _park_idle_serves() -> int:
    """Park all but the _KEEP_SERVES most recently used `sass serve` children of every sass_client this worker
    loaded (tools/ modules are imported by bare name, and some under a package path too); how many stopped."""
    stopped = 0
    for name, mod in list(sys.modules.items()):
        if mod is None or name.rsplit(".", 1)[-1] != "sass_client" or not hasattr(mod, "park_idle"):
            continue
        try:
            stopped += int(mod.park_idle(_KEEP_SERVES) or 0)
        except Exception:                      # noqa: BLE001 - a memory courtesy never fails a test
            pass
    return stopped


def _off(name: str) -> bool:
    return os.environ.get(name, "1").strip().lower() in ("0", "false", "no", "off")


def _trim_at_file_boundary(nodeid: str) -> None:
    if _TRIM["controller"] is None:            # the xdist controller replays every worker's logstart: it never trims
        cfg = _TRIM.get("config")
        _TRIM["controller"] = bool(cfg is not None and cfg.pluginmanager.hasplugin("dsession"))
    if _TRIM["controller"]:
        return
    f = nodeid.split("::", 1)[0]
    if _TRIM["file"] is not None and f != _TRIM["file"]:
        if not _off("RSI_PARK_SERVES"):
            _park_idle_serves()  # guard: park-serves
        now = time.monotonic()
        if not _off("RSI_MALLOC_TRIM") and _TRIM["libc"] is not False and now - _TRIM["last"] >= _TRIM_MIN_GAP_S \
                and _rss_gb() >= _TRIM_MIN_RSS_GB:
            _malloc_trim()
            _TRIM["last"] = time.monotonic()
    _TRIM["file"] = f


def pytest_runtest_logstart(nodeid, location):
    _progress_write(None, "S", nodeid)
    _trim_at_file_boundary(nodeid)


def pytest_runtest_logreport(report):
    if report.when in ("setup", "call", "teardown"):
        _progress_write(None, "D", report.nodeid, str(report.duration))
    if report.failed:
        _progress_write(None, "F", report.nodeid, getattr(report, "rsi_exception", None) or "-")
    # finished: its teardown reported (a test that hangs in a fixture's teardown is still running), or a crash that
    # xdist reports under a made-up phase
    if report.when == "teardown" or report.when not in ("setup", "call"):
        _progress_write(None, "R", report.nodeid)
