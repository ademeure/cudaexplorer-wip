"""Kill what a pytest session left behind (from a unit conftest's pytest_unconfigure): a
``sass oracle --listen`` daemon detaches and outlives the session. An xdist worker kills only its
own descendants (not resident workflow workers); the controller also kills orphaned engine
daemons (told apart by executable) whose command line names this run's SYNTH_TMP or temp root.
Only orphans are swept, and only by the session that owns SYNTH_TMP (RSI_REAP_SESSION): a nested
pytest's sweep once killed the leg's live probes. The session that made the run's directory also
kills the warm nvdisasm daemons its run started (WARM_ARG)."""
from __future__ import annotations

import os
import re
import sys

ENGINE_EXES = {"sass", "seed-gen", "audit"}
#: The warm nvdisasm fork server (core/native/nvdisasm_forkserver) detaches too, with 8 pre-forked
#: workers, and left alone it idles out only NVFS_IDLE_EXIT_S (600 s) after its last call: a browser
#: leg left 9 to 27 of them. Each names its socket's nvfs_<hash>.sock.warm file on its command line,
#: which no cold nvdisasm call does, and carries the environment of the test that started it, so the run's
#: RSI_TEST_RUN_DIR (rsi_core.testrun) tells this run's from any other's (nvdisasm_warm.c's
#: drop_starter_scratch must keep passing it on). A client whose daemon is gone decodes cold, so another
#: run, or a session nested in this one, that shared the socket pays a daemon restart, never a wrong answer.
WARM_ARG = ".sock.warm"
RUN_DIR_ENV = "RSI_TEST_RUN_DIR"   # rsi_core.testrun.ENV
SESSION_ENV = "RSI_REAP_SESSION"
#: what kerneltools.workflow_pool sets on its resident workers and their
#: children (workflow_pool._MEMBER_ENV; a kernelbox test pins the two equal)
POOL_MEMBER_ENV = "KBOX_WORKFLOW_POOL_MEMBER"
# A worker's sweep leaves pool members alone, and once their spawner exits
# they are orphans outside the controller's sweep too: their idle exit is
# what ends them. The pool's defaults (2 h warm, 2 min short) would keep a
# ~1.4 GB worker pair per identity alive long after the run whenever a
# shell holds their scope, so every unit that sweeps gets KernelScope's
# test idle (its conftest set it first). Workers inherit it; a test that
# sets its own value still wins.
os.environ.setdefault("KBOX_WORKFLOW_WARM_IDLE_S", "5")
os.environ.setdefault("KBOX_WORKFLOW_IDLE_S", "5")
os.environ.setdefault(SESSION_ENV, f"{os.getpid()}:{os.environ.get('SYNTH_TMP', '')}")
# what adopts a detached daemon: pid 1 and the user's systemd, or a
# container's init
_ADOPTERS = {"systemd", "init", "tini", "docker-init", "dumb-init"}


def _all_visible() -> bool:
    if not sys.platform.startswith("linux"):
        return True
    try:
        from rsi_core.pidreclaim import sees_all_processes
    except ImportError:
        return False
    return sees_all_processes()


def _synth_is_borrowed(psutil) -> bool:
    owner, _, synth = os.environ.get(SESSION_ENV, "").partition(":")
    if not owner.isdigit() or int(owner) == os.getpid():
        return False
    if synth == os.environ.get("SYNTH_TMP", "") and not _all_visible():
        return True       # a pid namespace of its own: the owner may live where this /proc cannot see it
    return synth == os.environ.get("SYNTH_TMP", "") and psutil.pid_exists(int(owner))


def _orphaned(p) -> bool:
    try:
        q = p.parent()
        while q is not None and q.pid != 1 and os.path.basename(q.exe() or "") in ENGINE_EXES:
            q = q.parent()
        return q is None or q.pid == 1 or q.name() in _ADOPTERS
    except Exception as e:  # noqa: BLE001 - psutil is imported by the caller
        # an ancestor that exited mid-walk owns nothing; one we may not read
        # (another user's) may still own it, so it is not swept
        return type(e).__name__ in ("NoSuchProcess", "ZombieProcess")


def _ours_to_keep(p):
    try:
        return "multiprocessing.resource_tracker" in " ".join(p.cmdline())
    except Exception:  # noqa: BLE001 - gone or unreadable: nothing to keep
        return False


def _names_a_root(cmdline, roots):
    return any(re.search(re.escape(r.rstrip(os.sep)) + r"(?![^\s/=:,;'\"])", cmdline) for r in roots)


def _env_is(p, name, value) -> bool:
    try:
        return p.environ().get(name) == value
    except Exception:  # noqa: BLE001 - gone or unreadable: not a match
        return False


def _leftovers(psutil, roots, worker=False, run_dir=None):
    left = {p.pid: p for p in psutil.Process().children(recursive=True)
            if not _ours_to_keep(p) and not (worker and _env_is(p, POOL_MEMBER_ENV, "1"))}
    roots = [r for r in roots if r]
    if roots or run_dir:
        for p in psutil.process_iter(["pid", "exe", "cmdline", "uids"]):
            try:
                exe = os.path.basename(p.info["exe"] or "")
                if exe in ENGINE_EXES and roots:
                    if (p.info["uids"].real == os.getuid() and _orphaned(p)
                            and _names_a_root(" ".join(p.info["cmdline"] or ()), roots)):
                        left.setdefault(p.pid, p)
                elif run_dir and any(os.path.basename(a).startswith("nvfs_") and a.endswith(WARM_ARG)
                                     for a in p.info["cmdline"] or ()):
                    if p.info["uids"].real == os.getuid() and _env_is(p, RUN_DIR_ENV, run_dir):
                        left.setdefault(p.pid, p)
            except (psutil.Error, TypeError, AttributeError):
                pass
    return list(left.values())


def _made_run_dir(path) -> bool:
    """Did this process make the run directory ``path`` (rsi_core.testrun: <pid>-<start>-*, ns-<pid>-*
    in a pid namespace of its own, or flat rsi-test-run-<pid>-*)? Only its maker removes it, and a nested session that inherits it must leave
    the outer run's daemons warm."""
    m = re.match(r"(?:rsi-test-run-|ns-)?(\d+)-", os.path.basename(path.rstrip(os.sep)))
    return m is not None and int(m.group(1)) == os.getpid()


def reap(config) -> list[str]:
    """Kill the session's leftovers; return their executables' names."""
    try:
        import psutil
    except ImportError:
        return []
    roots, run_dir = [], None
    if not hasattr(config, "workerinput"):
        base = getattr(config, "_tmp_path_factory", None)
        roots = [None if _synth_is_borrowed(psutil) else os.environ.get("SYNTH_TMP"),
                 str(base.getbasetemp()) if base is not None and base._basetemp is not None else None]
        run_dir = os.environ.get(RUN_DIR_ENV)
        run_dir = run_dir if run_dir and _made_run_dir(run_dir) else None
    left, names = _leftovers(psutil, roots, worker=hasattr(config, "workerinput"), run_dir=run_dir), []
    for p in left:
        try:
            names.append(os.path.basename(p.exe() or p.name()))
            p.kill()
        except psutil.Error:
            pass
    psutil.wait_procs(left, timeout=10)
    return names


def report(config, names, who):
    if names:
        where = getattr(config, "workerinput", {}).get("workerid", "controller")
        print(f"\n[{who}] {where}: reaped {len(names)} leftover process(es): "
              f"{', '.join(sorted(set(names)))}", file=sys.stderr)
