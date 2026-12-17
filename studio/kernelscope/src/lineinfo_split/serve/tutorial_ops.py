"""``POST /api/tutorial_offer``: the shipped tutorial kernels for an existing
state (docs/TUTORIAL_BUNDLES.md). An op, so it holds every tutorial's lanes
(:func:`lane_names`) and the shared RW gate; the work is a nice-19 child so the
lane worker keeps its priority. A new person's starting kernels come from the front's bake
(serve/starting_bake.py), never from this op; it installs them into the owner's workspace."""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import time
from typing import Dict, List, Optional, Tuple

from .. import tied_start
from ..names import is_twin, twin_name
from .memnote import killed_words
from .validate import _ARCH_RE, _OpConfig, _ms, refuse, unknown_keys

OFFER_KEYS = frozenset({"arch", "again", "dry_run", "restore", "sources_only", "starting", "only"})

# one offer builds every tutorial: about 40 s on a 2-CPU container
_TIMEOUT_S = 1800


def lane_names(starting: bool = False) -> List[str]:
    """Every artifact name an offer may write: each tutorial and its twin, or with ``starting``
    each starting kernel and its twin (one lane when the manifest cannot be read, and the
    install refuses)."""
    if starting:
        from ..starting_kernels import names
        return sorted(names()) or ["starting_kernels"]
    from ..tutorial import installed_kernels
    return sorted(n for d in installed_kernels() for n in (d.name, twin_name(d.name)))


def _op_tutorial_offer(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Install the shipped tutorial kernels this state lacks and replace an unedited older one, once per tutorial set; never touches a kernel of yours. `dry_run`: say what it would do (an offer or a restore). `restore`: put back the version an upgrade replaced. `starting`: the starting kernels instead, and `only` (a list of their names) just those, such as a new one into the owner's workspace."""
    err = unknown_keys(body, OFFER_KEYS, "tutorial_offer")
    if err is not None:
        return err
    t0 = time.monotonic()
    starting = body.get("starting", False)
    if not isinstance(starting, bool):
        return refuse(400, "request", "bad_request", "'starting' must be a boolean or absent")
    if "only" in body and not starting:
        return refuse(400, "request", "bad_request", "'only' goes with 'starting': true")
    if starting:
        # a new person's store gets the starting kernels, and nothing else (starting_kernels.py); `only`
        # picks some of them, as the owner's install of a new one into an existing workspace does
        other = sorted(k for k in body if k not in ("starting", "arch", "only"))
        if other:
            return refuse(400, "request", "bad_request",
                          f"'starting' takes only 'arch' and 'only' beside it ({', '.join(other)})")
        from ..starting_kernels import names
        listed = sorted(n for n in names() if not is_twin(n))
        only = body.get("only")
        # a null is not an absent filter: it would install the whole set
        if "only" in body and not (isinstance(only, list) and only
                                   and all(isinstance(n, str) and n in listed for n in only)):
            return refuse(400, "request", "bad_request",
                          f"'only' is a list of starting kernel names ({', '.join(listed)})")
        arch = body.get("arch", cfg.arch)
        if not (isinstance(arch, str) and _ARCH_RE.match(arch)):
            return refuse(400, "request", "bad_request",
                          "'arch' must be an arch like sm_90a (this serve names none)")
        return _child(["install", "--data", cfg.data_dir, "--work", cfg.workdir, "--arch", arch,
                       *(a for n in (only or []) for a in ("--only", n))],
                      t0, "starting", module="lineinfo_split.starting_kernels")
    restore = body.get("restore")
    if restore is not None:
        from ..tutorial import installed_kernels
        if not isinstance(restore, str) or restore not in {d.name for d in installed_kernels()}:
            return refuse(400, "request", "bad_request",
                          "'restore' must name a shipped tutorial, e.g. \"crash_hang_debug\"")
        other = sorted(k for k in ("arch", "again", "sources_only") if k in body)
        if other:
            return refuse(400, "request", "bad_request",
                          f"'restore' takes no other key but 'dry_run' ({', '.join(other)}): it "
                          "rebuilds the prior version for the arch it was built for")
        dry = body.get("dry_run", False)
        if not isinstance(dry, bool):
            return refuse(400, "request", "bad_request", "'dry_run' must be a boolean or absent")
        argv = ["restore", "--data", cfg.data_dir, "--work", cfg.workdir, "--kernel", restore,
                *(["--dry-run"] if dry else [])]
        code, rep = _child(argv, t0, "restore")
        if isinstance(rep.get("would_refuse"), dict):
            # the refusal the real op would return: _child stamps its stage
            rep["would_refuse"] = {**rep["would_refuse"], "stage": "restore"}
        return code, rep
    arch = body.get("arch", cfg.arch)
    if not (isinstance(arch, str) and _ARCH_RE.match(arch)):
        return refuse(400, "request", "bad_request",
                      "'arch' must be an arch like sm_90a (this serve names none)")
    flags = []
    # sources_only: seed no recordings, and record that in the store so every later offer keeps to
    # it (a hosted studio restored from its Volume turns it on through its start-up offer)
    for key in ("again", "dry_run", "sources_only"):
        v = body.get(key, False)
        if not isinstance(v, bool):
            return refuse(400, "request", "bad_request", f"'{key}' must be a boolean or absent")
        if v:
            flags.append("--" + key.replace("_", "-"))
    argv = ["offer", "--data", cfg.data_dir, "--work", cfg.workdir, "--arch", arch, *flags]
    return _child(argv, t0, "offer")


#: an absolute path in a child's message: a "/" that no name character comes before, then its parts
_ABS_PATH = re.compile(r"(?<![\w.~-])/(?:[\w.+@~-]+/)*[\w.+@~-]+")


def _no_server_paths(line: str, roots: Dict[str, str]) -> str:
    """``line`` naming no directory of the server: a path under one of ``roots`` (a directory the child was
    given -> the label it goes by, such as ``<work>``) by that label, the root itself included, and any other
    absolute path by its last part (``.../k.cubin``). A root counts only as whole parts, never inside a
    longer name."""
    named: Dict[str, str] = {}
    for root, label in roots.items():
        for r in (root, os.path.realpath(root)):
            named[r.rstrip(os.sep) or os.sep] = label

    def one(m: "re.Match") -> str:
        path = m.group(0)
        for r in sorted(named, key=len, reverse=True):
            if path == r or path.startswith(r + "/"):
                return named[r] + path[len(r):]
        return ".../" + path.rpartition("/")[2]
    return _ABS_PATH.sub(one, line)


def _child_failed_words(stage: str, returncode: int, stderr_lines: List[str],
                        roots: Optional[Dict[str, str]] = None) -> str:
    """Why a child that ended with neither a report nor a refusal failed: the signal that killed it, with the
    cgroup's memory figures for a SIGKILL (memnote.killed_words), or its exit code, then its last stderr line,
    quoted as only that. The child writes progress lines to stderr as well as errors, so that line alone names
    no cause: an offer the OOM killer stopped once reported "sass_sched: fast-load sm_120a: tables hit, rw_synth
    hit" as its error, and the kill went unsaid. After an uncaught exception (exit code 1), the last line
    is the exception's own."""
    if returncode < 0:
        words = killed_words(returncode)
        if not words:
            try:
                words = f"; killed by {signal.Signals(-returncode).name}"
            except ValueError:
                words = f"; killed by signal {-returncode}"
        how = f"the {stage} process ended (exitcode={returncode}){words}"
    else:
        how = f"the {stage} process exited with code {returncode}"
    if not stderr_lines:
        return f"{how}; it wrote nothing to stderr"
    last = _no_server_paths(stderr_lines[-1], roots or {})
    return f"{how}; the last line it wrote to stderr was {last[:300]!r}"


def child_env() -> dict:
    """The environment of a child that builds shipped kernels (an offer, the starting kernels' bake,
    serve/starting_bake.py): the serve's own build settings and the ISA tools' knobs, never its credentials (it is
    offline: it reaches no boundary); KG_STUDIO_DEPLOY_ENV words a refusal for a hosted studio."""
    from ..nvtools import _repo_tool_env
    env = _repo_tool_env(extra_allow=("KERNELBOX_DIR", "QRC_SM", "KG_STUDIO_DEPLOY_ENV"), extra_prefixes=(
        "KSCOPE_", "KERNELSCOPE_", "LINEINFO_SPLIT_", "INLINE_SASS_", "KBOX_"))
    # the KSCOPE_ names hold one credential, the people's KernelBox and its token (zygote.py:_PEOPLE_NAMES), which
    # the front keeps for its people's serves and no build reads
    return {k: v for k, v in env.items() if not k.startswith(_PEOPLE_KBOX_PREFIX)}


#: the names of the people's KernelBox, its address and its token, which child_env never passes on
_PEOPLE_KBOX_PREFIX = "KSCOPE_PERSONAL_KBOX_"


def _child(args: List[str], t0: float, stage: str,
           module: str = "lineinfo_split.tutorial") -> Tuple[int, dict]:
    """``python -m MODULE ARGS`` at nice 19 -> the op's reply. On Linux it is tied to this worker (tied_start): nothing
    may write after a stop's last sync."""
    command = ["-m", module, *args]
    # the starting install compiles with NVRTC as the person's serve does, over the serve's channel: a
    # child that built with nvcc left memo entries the serve's first rebuild of the same text missed
    from .. import nvrtc_path
    held = nvrtc_path.channel_for_child() if module == "lineinfo_split.starting_kernels" else None
    channel = None if held is None else held[0]
    if held is not None:
        command += ["--nvrtc-channel", f"{held[0]}:{held[1]}"]
    from .pipe_memo import stamp_child
    env = stamp_child(child_env())
    try:
        # a channel that closed before the fork reaches the child as a bad descriptor, and the child
        # then builds with nvcc (starting_kernels.main)
        r = subprocess.run(tied_start.argv(command, nice=19), env=env, capture_output=True, text=True,
                           timeout=_TIMEOUT_S, pass_fds=() if channel is None else (channel,))
    except subprocess.TimeoutExpired:
        return 200, {"ok": False, "stage": stage,
                     "error": f"the {stage} did not finish in {_TIMEOUT_S} s",
                     "elapsed_ms": _ms(t0)}
    if r.returncode != 0:
        lines = (r.stderr or "").strip().splitlines()
        try:
            ref = json.loads(lines[-1]) if lines else None
        except ValueError:
            ref = None
        if isinstance(ref, dict) and ref.get("ok") is False and ref.get("code"):
            # a refusal of the tutorial module: its own code, error and hint
            return 409, {**ref, "stage": stage, "elapsed_ms": _ms(t0)}
        # the dirs the child was given go by their flag's name (<data>, <work>), and no other path shows
        roots = {a: f"<{flag.lstrip('-')}>" for flag, a in zip(args, args[1:])
                 if flag.startswith("--") and os.path.isabs(a)}
        return 200, {"ok": False, "stage": stage, "error": _child_failed_words(stage, r.returncode, lines, roots),
                     "elapsed_ms": _ms(t0)}
    try:
        rep = json.loads(r.stdout)
    except ValueError:
        return 200, {"ok": False, "stage": stage,
                     "error": f"the {stage} printed no report", "elapsed_ms": _ms(t0)}
    return 200, {**rep, "ok": True, "stage": "done", "elapsed_ms": _ms(t0)}
