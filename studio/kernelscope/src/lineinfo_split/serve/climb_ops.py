"""``climb``: kbox climb (studio/kernelbox/docs/CLIMB.md) from the MCP.

The serve runs ``python -m kernelbox.climb <verb> ... --json`` in a subprocess, so the gates, the hidden
inputs, the journal and the paired promotion test are climb's own. A kernel's climb lives in
``<workdir>/.climb/<name>``. Its candidates are versions of that kernel, and a version whose bytes
climb's build would not make again is refused (_not_rebuildable). ``load`` makes a shell climb's try a
version: it only builds, and starts no tool of climb's. The reads run in the serve on no lane.

The child, our own Python, runs unwrapped, so on a serve that sandboxes its tools it runs under
``lineinfo_split.run_sandboxed``, whose tools reach only the climb's candidates and the op's temp dir
(_tools). It reaches only the KernelBox its op reaches, as the op's client id (_reach_refusal, _run)."""
from __future__ import annotations

import contextlib
import glob
import json
import os
import re
import stat
import subprocess
import sys
import tomllib
from typing import Optional, Tuple

from rsi_core.arches import canonical_arch
from rsi_core.io import atomic_write_text
from rsi_core.mcp import redact_urls

from .op_schema_keys import _NAME, _k, _s
from .validate import _checked_dir, _OpConfig, _req_name, refuse, unknown_keys

READ_ACTIONS = ("status", "log", "best", "show")
_ACTIONS = ("init", "try", "load") + READ_ACTIONS
# init takes the repo's own tasks only, so the ref.py a climb runs on this host is installed code
_TASK_GLOBS = ("bench/*/*", "examples/climb/*")
# each include, with "<" for a <system> header
_INCLUDE = re.compile(r"^\s*#\s*include\s*(<?)", re.M)
_NEXT = 'climb {name, action: "log"} lists the tries, and action "show" with candidate reads one'
_NEXT_INIT = ('get_version {name} reads the baseline source; build a change with propose_version '
              '{name, source, gpu_type}, then climb {name, action: "try"} judges it')
_NEXT_REFUSED = "init refused the baseline, and its gates say why: fix that, then init with force: true"
# kbox climb under run_sandboxed, which takes its own flags before the module (_CLIMB[:_RUNNER]). -P: the
# serve's working directory never goes on the child's import path, where a planted mcp.py would run
_CLIMB = (sys.executable, "-P", "-m", "lineinfo_split.run_sandboxed", "-m", "kernelbox.climb")
_RUNNER = 4
# a verb's exits that did what it asked (status 1: no incumbent; try 1, 2: a verdict); a crash prints no JSON
_DONE = {"status": (0, 1), "init": (0, 2), "try": (0, 1, 2)}
# no reply holds a path into the climb, nor a record's bulk (climb show prints it)
_DROP = frozenset(("first_timing", "calls", "gpu", "schema", "power", "times", "out0",
                   "path", "dir", "source", "src"))
_ROW = ("id", "kind", "verdict", "accepted", "refused_by", "note", "unverified")

CLIMB_SCHEMAS = {
    "climb": {
        "summary": "kbox climb: init a repo task, try a version (kept if right on hidden inputs and "
                   "faster; its '// climb-launch:' line sets its launch), load a shell try, or read",
        "request": {"name": _NAME,
                    "action": _k("string", "init, try or load; status, log, best or show read",
                                 required=True, enum=list(_ACTIONS)),
                    "task": _k("string", "init: bench/<board>/<task> or examples/climb/<task>"),
                    "version_id": _k("string", "try: the candidate; default the current version"),
                    "note": _k("string", "try: the idea, journaled"),
                    "force": _k("boolean", "init: start this kernel's climb over"),
                    "again": _k("boolean", "try: a version tried before goes through every gate again"),
                    "allow_unverified": _k("boolean", "init, try: take a schedule climb cannot read"),
                    "workdir": _k("string", "load: a kbox climb workdir under the read roots"),
                    "candidate": _k("integer", "load, show: a try id; load defaults to the incumbent"),
                    "gpu_type": _k("string", "init: the GPU whose arch the task is built for (B200: "
                                   "sm_100a); try: a GPU of that arch",
                                   note="On an arch whose GPUs differ in SM count (sm_89), init pins "
                                        "the climb to the GPU it names (by default the saved default "
                                        "GPU, else the serve's, named by the count it serves), and "
                                        "try and load take only that GPU. try and load default to "
                                        "the saved default GPU. load: the GPU the version is built "
                                        "for; next names it only when the request sends it, and a "
                                        "pinned climb's ktime call in next names its boundary, "
                                        "and its pin unless a call naming no GPU runs on the pin "
                                        "with its frozen SM count; next_withheld says why next "
                                        "has no ktime call."),
                    "wait_s": _s("number")},
        "reply": "ok, action, id, verdict, accepted, refused_by, gates, shapes, candidate, incumbent, "
                 "version_id, launches (a try's own launch on each shape, which the plan does not hold: "
                 "next is the ktime call with one), gpu_type and num_sms (a pinned climb's GPU "
                 "and the SM count its task is frozen for), "
                 "next, and next_withheld (why a try or load with its own launch has no ktime call "
                 "in next); a read: versions and status, log, best or show",
        "next": _NEXT,
    },
}
CLIMB_KEYS = frozenset(CLIMB_SCHEMAS["climb"]["request"])


def _dir(cfg: _OpConfig, name: str, create: bool = False) -> Tuple[Optional[str], Optional[Tuple]]:
    """``<workdir>/.climb/<name>``, made 0700 when ``create``, and its ``kscope`` (a try's ``<vid>.cu``,
    ``baseline``: #0's version id), made in any climb. A planted symlink on the way is refused."""
    path = cfg.workdir
    for comp, what, out in ((".climb", "climb directory", "the workdir"), (name, "climb", "the workdir's "
                            ".climb"), ("kscope", "climb candidates", "the climb")):
        path, why = _checked_dir(path, comp, what, out, create or comp == "kscope" and os.path.isdir(path))
        if why is not None:
            return None, refuse(409, "request", "climb_path", why)
    path = os.path.dirname(path)
    if create:
        os.chmod(path, 0o700)       # climb.json in it holds the hidden-input secret
    elif not os.path.isfile(os.path.join(path, "climb.json")):
        return None, refuse(404, "request", "no_climb", f"{name!r} has no climb on this serve",
                            hint='climb {name, action: "init", task}')
    return path, None


def _read(wd: str, rel: str) -> str:
    """A regular file of climb workdir ``wd`` reached through no symlink, which a jailed tool may plant
    in cands/ (one to climb.json would hand a build the secret); OSError otherwise."""
    path = os.path.join(os.path.realpath(wd), rel)
    if os.path.realpath(path) != path:
        raise OSError(f"{rel} is a symlink or reached through one")
    with open(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), encoding="utf-8") as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise OSError(f"{rel} is not a regular file")
        return f.read()


def _versions(wd: str, recs) -> dict:
    """Each try's version id by try id, from the records ``recs`` (climb log)."""
    kdir = os.path.realpath(os.path.join(wd, "kscope"))
    out = {str(r.get("id")): os.path.basename(r["path"])[:-3] for r in recs
           if isinstance(r.get("path"), str) and r["path"].endswith(".cu")
           and os.path.dirname(os.path.realpath(r["path"])) == kdir}
    with contextlib.suppress(OSError):
        out["0"] = _read(wd, "kscope/baseline")
    return out


def _not_rebuildable(source: str, what: str, desc=None, art=None) -> Optional[Tuple]:
    """The refusal of a source (and its version ``desc``, ``art``) whose bytes climb's build would not
    make: a derived or unroll1 build, inline SASS, or a header no version holds (beside it, CPATH)."""
    from ..parse_inputs import INCLUDE_PATH_ENV, NVCC_FLAGS_ENV
    kind, unroll = ((desc or {}).get("lineage") or {}).get("kind"), (art or {}).get("unroll1")
    paths = [v for v in INCLUDE_PATH_ENV + NVCC_FLAGS_ENV if os.environ.get(v)]
    includes = [m.group(1) for m in _INCLUDE.finditer(source)]
    why = (f"{what} is a {kind or 'derived'} build, not a plain source build" if desc is not None
           and (kind != "source-build" or not (desc.get("capabilities") or {}).get("source_recompilable"))
           else f"{what} was built from a source its unroll setting rewrote"
           if (unroll.get("enabled") if isinstance(unroll, dict) else unroll)
           # kbox climb sends these through the inline-SASS CLI (build.inline_sass_source)
           else f"{what}'s source holds __sass__, __clk__ or __print_cycles__ blocks, which climb splices "
                "itself" if any(t in source for t in ("__sass__", "__clk__", "__print_cycles__"))
           else f"{what} includes a file beside it, which climb's copy reads from the climb's own "
                "directory" if "" in includes
           else f"{what} includes a header, and this serve's {', '.join(paths)} adds header "
                "directories no version records" if includes and paths else None)
    return None if why is None else refuse(
        409, "request", "not_rebuildable", why + ", so climb would judge other bytes than it holds",
        hint="try a version built from plain CUDA with no unroll setting, including only <system> "
             "headers; kbox climb in a shell takes __sass__ blocks")


def _catalog_counts(arch) -> dict:
    """``{gpu_type: num_sms}`` of the packaged catalog's GPUs of ``arch`` that give a count, or
    ``{}`` when it cannot be read."""
    try:
        from kerneltools.gpu_catalog import load_catalog
        return {g["gpu_type"]: g["num_sms"] for g in load_catalog().get("gpus") or []
                if isinstance(g, dict) and g.get("sm_arch") == arch and g.get("num_sms")
                and isinstance(g.get("gpu_type"), str)}
    except Exception:
        return {}


def _pinnable(gpu_type) -> bool:
    """Is ``gpu_type`` a GPU of an arch whose catalog GPUs differ in SM count (sm_89), the only
    arch a climb is pinned on? Only such a GPU is checked against a climb's pin."""
    from kerneltools.gpu_catalog import sm_count_row
    return sm_count_row(gpu_type) is not None


def _catalog_once():
    """The op's one read of its boundary's cached catalog (_served_catalog), made on first use:
    a pinned climb's load or try reads it at most once, so _version and _next_fields see the
    same answer, and an unpinned climb's never reads it."""
    got = []

    def read() -> Optional[dict]:
        if not got:
            got.append(_served_catalog(cache_only=True))
        return got[0]
    return read


def _served_catalog(cache_only: bool) -> Optional[dict]:
    """This op's boundary's gpu_catalog reply, or None. ``cache_only``: the cached one only;
    else the cache, or one live probe of a named boundary whose cache is cold
    (validate._boundary_catalog)."""
    from . import validate
    if cache_only:
        with validate.catalog_cache_only():
            served = validate._boundary_catalog()
    else:
        served = validate._boundary_catalog()
    return served if isinstance(served, dict) else None


def _where(cfg: _OpConfig) -> Optional[str]:
    """The op's boundary by name: the request's, else the one this serve resolved, or None."""
    from rsi_core import mcp
    return cfg.boundary or mcp.current_boundary_name()


def _count_mismatch(gpu_type, want, served: Optional[dict], where, words: str) -> Optional[Tuple]:
    """The refusal of a run of ``gpu_type`` sized for ``want`` SMs when ``served``, the
    gpu_catalog reply of boundary ``where``, serves that GPU with another count or with none;
    else None, and None with no catalog. Only a GPU of an arch whose GPUs differ is checked.
    ``words`` say what asked for that count. The refusal states facts only: each remedy once
    offered was false somewhere (a board whose count no catalog GPU has, a GPU the caller
    cannot select)."""
    if served is None or not _pinnable(gpu_type):
        return None
    from kerneltools.gpu_catalog import sm_count_row
    label = sm_count_row(gpu_type)["gpu_type"]
    got = next((g.get("num_sms") for g in served.get("gpus") or []
                if isinstance(g, dict) and g.get("gpu_type") == label), None)
    if got is not None and got == want:
        return None
    on = f"boundary {where!r}" if where else "this op's boundary, which has no name,"
    return refuse(409, "request", "gpu_count_mismatch",
                  f"{words}; {on} "
                  + (f"serves the {label} with {got} SMs" if got else
                     f"gives no SM count for the {label}, so the SM count it would run on is "
                     "unknown"))


def _count_refusal(gpu_type, served: Optional[dict], where, who: str) -> Optional[Tuple]:
    """Before an init: the refusal of ``gpu_type`` when ``served`` serves it with another SM
    count than the catalog gives it, or with none (a local L40S serves the L4 label with 142
    SMs), else None. ``who`` names where the GPU came from: "gpu_type" (the request's), "the
    saved default GPU" or "this serve's default GPU"."""
    from kerneltools.gpu_catalog import sm_count_row
    row = sm_count_row(gpu_type) or {}
    return _count_mismatch(gpu_type, row.get("num_sms"), served, where,
                           f"{who} {row.get('gpu_type')} has {row.get('num_sms')} SMs in the GPU "
                           "catalog")


def _pin_refusal(pinned: str, frozen, served: Optional[dict], where) -> Optional[Tuple]:
    """The refusal of a climb pinned to ``pinned`` and frozen for ``frozen`` SMs (the count kbox
    climb checks, from its JSON) when ``served`` serves the pin with another count or with
    none, else None. A JSON with no count is refused, in words that say so."""
    from kerneltools.gpu_catalog import sm_count_row
    label = (sm_count_row(pinned) or {}).get("gpu_type")
    return _count_mismatch(pinned, frozen, served, where,
                           f"this climb is pinned to the {label} and frozen for {frozen} SMs"
                           if frozen is not None else
                           f"this climb is pinned to the {label}, and the climb's show or try "
                           "JSON gave no frozen SM count")


def _withheld_words(gpu: str, where: Optional[str], served: Optional[dict],
                    refused: Optional[Tuple]) -> Optional[str]:
    """Why a pinned climb's next has no ktime call, or None when it may have one. The words state
    the fact only: each remedy offered here was false somewhere (a reload builds another
    version; a resent try is not always a DUPLICATE; a probe does not reach every worker)."""
    if not where:
        return (f"no ktime call: this op's boundary has no name, so a ktime call on the {gpu} "
                "this climb is pinned to could not name the boundary")
    if served is None:
        return (f"no ktime call: this serve has no GPU catalog cached for boundary {where!r}, so "
                f"it cannot check that boundary's SM count for the {gpu} this climb is pinned to")
    if refused:
        return f"no ktime call: {refused[1]['error']}"
    return None


def _init_gpu_type(gpu_type, cfg: _OpConfig, arch: str) -> Tuple[Optional[str], Optional[Tuple]]:
    """``(the GPU an init names, None)``, or ``(None, refusal)``: the request's GPU, else the saved
    default (which _run sends), else, only for an arch whose catalog GPUs differ in SM count
    (sm_89: the L4 has 58, the L40S 142), the serve's default GPU that the arch came from, named
    by the count the boundary serves for it. A local board is served under its arch's first
    catalog label with its own count (a local L40S as the L4, with 142 SMs), so the GPU named is
    the arch's catalog GPU with that count. kbox climb sizes a num_sms launch by the GPU init names
    and runs every later try on it, so the task is sized for the GPU it runs on; a served count
    that no GPU of the arch has is refused here, before anything is built or wiped."""
    if gpu_type or cfg.gpu_type:
        return gpu_type, None
    counts = _catalog_counts(arch)
    if len(set(counts.values())) < 2:
        return None, None
    from . import validate
    served = validate._boundary_catalog() or {}
    runs_on = validate._single_device_default_gpu() or served.get("default_gpu_type")
    if not (isinstance(runs_on, str) and runs_on):
        return None, None
    row = next((g for g in served.get("gpus") or []
                if isinstance(g, dict) and g.get("gpu_type") == runs_on), None)
    n = (row or {}).get("num_sms")
    if not isinstance(n, int) or isinstance(n, bool) or counts.get(runs_on) == n:
        return runs_on, None             # its own count, or none (which the count check refuses)
    named = next((g for g, c in counts.items() if c == n), None)
    if named:
        return named, None
    return None, refuse(409, "request", "gpu_count_unknown",
                        f"this serve's default GPU is served as the {runs_on} with {n} SMs, and no "
                        f"{arch} GPU in the catalog has {n} ("
                        + ", ".join(f"{g} {c}" for g, c in counts.items()) + ")")


def _run(cfg: _OpConfig, verb: str, *args, gpu_type=None) -> Tuple[Optional[object], Optional[Tuple]]:
    """``python -m kernelbox.climb verb ... --json``: (its JSON, a list of records for ``log``, None),
    or (None, refusal) in climb's words when it refused (``ok: false``), crashed or could not run."""
    from rsi_core import mcp
    from rsi_core.paths import child_pythonpath
    gpu = verb in ("init", "try")
    # a person's run goes only to a KernelBox that keeps nothing, checked before each send
    private = ["--private-sends"] if gpu and cfg.private_workspace else []
    # sys.executable now, not at this module's load (person_view.use_ordinary_program)
    cmd = [sys.executable, *_CLIMB[1:_RUNNER], *private, *_CLIMB[_RUNNER:], verb, *map(str, args), "--json"]
    env = dict(os.environ, PYTHONPATH=child_pythonpath(
        ("lineinfo_split", "kernelbox", "kerneltools", "rsi_core"), os.environ.get("PYTHONPATH", "")))
    if gpu:
        cmd += ["--priority", "background"]
        if cfg.boundary:
            cmd += ["--boundary", cfg.boundary]
        if gpu_type or cfg.gpu_type:
            cmd += ["--gpu-type", gpu_type or cfg.gpu_type]
        # the op's own KernelBox identity (op_worker._op_client): a person's rate bucket, turn and sends
        client = mcp.current_user_client()[0]
        if client:
            env[mcp.CLIENT_ID_ENV] = client
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL)
    try:
        out = [json.loads(ln) for ln in p.stdout.splitlines()] if verb == "log" else json.loads(p.stdout)
    except ValueError:
        out = None
    failed = isinstance(out, dict) and out.get("ok") is False
    if out is not None and not failed and p.returncode in _DONE.get(verb, (0,)):
        return out, None
    # kbox climb says why on stderr, or on stdout without --json (best with no incumbent yet)
    why = str((out.get("error") if failed else None) or
              ((p.stderr.strip() or p.stdout.strip()).splitlines() or [f"exit {p.returncode}"])[-1])
    for root in {cfg.workdir, os.path.realpath(cfg.workdir)}:
        why = why.replace(root.rstrip(os.sep) + os.sep, "")        # no server path in a reply
    keys = {"--" + k.replace("_", "-"): k
            for k in ("force", "again", "allow_unverified", "workdir", "gpu_type")}
    return None, refuse(409, "climb", "climb_error", redact_urls(why)[:2000], hint=", ".join(
        f"{f} is this tool's key {k}" for f, k in keys.items() if f in why) or None)


def _saved_default_advice(err, gpu_type, cfg: _OpConfig):
    """``err`` with advice that fits when kbox climb refused the serve's saved default GPU, which
    _run sent as --gpu-type although the request named none: the hint says the GPU is the saved
    default, not the request's, and names no GPU to send instead."""
    if err is None or gpu_type or not cfg.gpu_type:
        return err
    code, body = err
    if not (isinstance(body, dict) and f"--gpu-type {cfg.gpu_type} " in str(body.get("error"))):
        return err
    return code, dict(body, hint=f"--gpu-type {cfg.gpu_type} is this serve's saved default GPU, not "
                      "the request's")


def _tools(wd: str):
    """A climb's tool roots on a serve that sandboxes its tools: the climb's ``cands/`` and the op's temp
    dir, never ``climb.json`` (the hidden-input secret). A no-op without the sandbox."""
    from .. import toolbox
    tmp = toolbox.tool_tmpdir()
    dirs = [os.path.join(wd, "cands"), *([tmp] if tmp else [])]
    return toolbox.op_scope(read_dirs=dirs, write_dirs=dirs, tmpdir=tmp)


def _reach_refusal(cfg: _OpConfig) -> Optional[Tuple]:
    """Why this op's init or try may not start its child, or None. The child reaches only the
    KernelBox the op reaches: never the page's relay (own GPU), never one the op is offline from, and
    in a person's backend only in the storeless form (private_remote.track_calls)."""
    from rsi_core import mcp
    hint, why = None, ("this serve's GPU calls go through your page's relay, which a climb's own process "
                       "cannot use" if mcp.relayed() else mcp.offline_reason())
    if why is None and cfg.private_workspace:
        from .private_remote import _ACTIVE
        op = _ACTIVE.get()
        if op is None or not op.storeless:
            from ..kbox_client import form_refusal
            err = form_refusal(op.refused) if op is not None and op.refused else None
            why = str(err) if err is not None else "this private operation sends no runs"
            hint = getattr(err, "hint", None)
    return None if why is None else refuse(409, "request", "climb_unavailable", why, hint=hint)


def _arch_refusal(cfg: _OpConfig, arch, gpu_type, built=None, vid=None) -> Optional[Tuple]:
    """The refusal of a version ``vid`` built for another arch than the climb's ``arch`` (an __CUDA_ARCH__
    branch differs), or of a GPU (``gpu_type``, else the serve's default) not of it, before any send."""
    from .validate import _validated_arch_core
    if vid is not None and canonical_arch(built, alias=True) != canonical_arch(arch, alias=True):
        return refuse(409, "request", "arch_mismatch", f"{vid} is built for {built} and the climb's task "
                      f"for {arch}", hint=f"propose_version the source with a {arch} gpu_type, then try it")
    refused = _validated_arch_core({"arch": arch, "gpu_type": gpu_type}, cfg, runs=True)[1]
    if refused is None or refused[1].get("code") != "arch_mismatch":
        return refused
    return refuse(409, "request", "arch_mismatch", f"the climb was started for {arch}, and the GPU it "
                  f"would run on is {refused[1]['accepted_arch']}", hint="send the gpu_type its init "
                  "sent, or init a climb of another name on this GPU")


def _task(wd: str) -> Tuple[str, dict, Optional[Tuple]]:
    """Climb workdir ``wd``'s task.toml and its ``[task]`` table, or the refusal. The table's arch is
    the one init built for (climb.json), which may differ from the task's own."""
    try:
        text = _read(wd, "task/task.toml")
        task = tomllib.loads(text).get("task") or {}
        built = (json.loads(_read(wd, "climb.json")).get("task") or {}).get("arch")
        return text, dict(task, arch=built or task.get("arch")), None
    except (OSError, ValueError, AttributeError) as e:
        return "", {}, refuse(409, "climb", "climb_files", f"the climb's task: {e}")


def _version(cfg: _OpConfig, name: str, wd: str, cid: int, gpu_type, *, catalog,
             ran: bool = False) -> Tuple[Optional[dict], Optional[Tuple]]:
    """Climb workdir ``wd``'s try ``cid`` as a version of kernel ``name``, built with the try's flags and
    the task's plan: ``({version_id, function, launches}, None)`` or ``(None, refusal)``. ``ran``:
    kbox climb just ran the climb on its GPU (init), checking the count it is served with there,
    so the count is not checked again here and ``catalog`` may be None. ``catalog``: the op's
    one read of its boundary's cached catalog (_catalog_once), which _next_fields reads too, so
    the two never disagree."""
    from . import plan_ops, recompile
    from ..versions import resolve_snapshot
    from .exptree import recorded_build
    from .look_measure import kept_verify
    rec, err = _run(cfg, "show", cid, "-w", wd)    # no --gpu-type: show says if it is pinned
    if err is not None:
        return None, err
    pinned = rec.get("gpu_type")                   # a pinned climb's own GPU
    asked = gpu_type or cfg.gpu_type
    if pinned and asked and asked != pinned:
        # a pinned climb refuses any other GPU, whatever its arch, as try does: show says so in
        # kbox climb's words (and takes the pin's other spellings)
        _, err = _run(cfg, "show", cid, "-w", wd, "--gpu-type", asked)
        if err is not None:
            return None, _saved_default_advice(err, gpu_type, cfg)
    gpu_type = pinned or gpu_type
    if pinned and not ran:
        # the version and next run on the pin: a serve that serves it with another count than
        # the task is frozen for is refused (no cached catalog withholds only next:
        # _next_fields). An unpinned climb's count is not checked, whatever GPU is asked.
        refused = _pin_refusal(pinned, rec.get("num_sms"), catalog(), _where(cfg))
        if refused:
            return None, refused
    plan, task, err = _task(wd)
    try:
        source = _read(wd, f"cands/{cid:04d}/source.cu")
    except OSError as e:
        source, err = "", err or refuse(409, "climb", "not_rebuildable", f"try #{cid} has no CUDA source "
                                        f"to build (a cubin try has none): {e.strerror or e}")
    if rec.get("nvcc_flags") is None:
        err = err or refuse(409, "climb", "climb_files", f"try #{cid}'s record keeps no nvcc flags")
    refused = err or _not_rebuildable(source, f"try #{cid}")
    if refused is not None:
        return None, refused
    # KernelScope adds its own line info, and takes a define by name; the try's flags and defines
    # are passed even when empty, so the kernel's launch settings add none of theirs
    flags = [f for f in rec["nvcc_flags"] if f != "-lineinfo"]
    body = {"name": name, "source": source, "arch": task.get("arch"), "gpu_type": gpu_type,
            "nvcc_flags": [f for f in flags if not f.startswith("-D")],
            "defines": dict((f[2:].split("=", 1) + [None])[:2] for f in flags if f.startswith("-D")),
            # in the mode the kernel's current build was asked for (look_measure.kept_verify)
            "verify": kept_verify(cfg.data_dir, name)}
    body = {k: v for k, v in body.items() if v is not None}
    code, out = recorded_build(cfg, name, lambda: recompile._op_recompile(cfg, body))
    if not (isinstance(out, dict) and out.get("ok") and out.get("version_id")):
        return None, (code, out)
    vid = out["version_id"]
    refused = _not_rebuildable(source, f"{vid}, try #{cid}'s build here,", art=resolve_snapshot(
        cfg.data_dir, vid, require_cubin=False, kernel=name)[1] or {})
    if refused is not None:
        return None, refused
    code, saved = plan_ops._op_plan(cfg, {"name": name, "function": task.get("entry"), "source": plan})
    if not (isinstance(saved, dict) and saved.get("ok")):
        return None, (code, saved)
    return {"version_id": vid, "function": task.get("entry"),
            **({"gpu_type": pinned, "num_sms": rec.get("num_sms")} if pinned else {}),
            **{k: v for k, v in _view(rec).items() if k == "launches"}}, None


def _view(x):
    """``x`` (climb's JSON) without its bulk and paths (``_DROP``), at any depth, and a try's own
    launch on each shape (show and try's ``launches``) in the keys run and ktime take."""
    if isinstance(x, dict):
        return {k: {n: {"grid": ln["grid"], "block": ln["block"], "shmem": ln["smem"]}
                    for n, ln in v.items()} if k == "launches" and isinstance(v, dict) else _view(v)
                for k, v in x.items() if k not in _DROP}
    return [_view(v) for v in x] if isinstance(x, list) else x


def _unnamed_call_runs_pin(cfg: _OpConfig, pinned: str, frozen, served: Optional[dict]) -> bool:
    """Does a ktime call that names no GPU run on the GPU this climb is pinned to, with the SM
    count it is frozen for? Only then may a pinned climb's next leave its pin's name out, as kbox
    climb's own calls do, because a standard token is refused any gpu_type not opened to it, the
    default's own name included (kbox_client.gpu_type_refusal).

    The GPU is the one ktime's own resolution lands on (run/gpu.py validated_gpu_type): the saved
    default GPU when there is one, which kbox climb refused unless it is the pin, so the pin is
    named; else the first selectable GPU of the pin's arch, the boundary's default first
    (gpu_for_arch, on ``served``, the cached catalog the pin's count was checked on); else none,
    and the boundary runs its default GPU. The default_gpu_type row says which: on a local box it
    carries the board's own arch and count (a local L40S is served under the L4 label with 142
    SMs), and kbox climb's omitted_gpu_type_serves reads the same row. A catalog whose
    omitted_gpu_type_runs_on is null knows no GPU an omitted gpu_type runs on, so the pin is
    named."""
    if served is None or cfg.gpu_type:
        return False
    from kerneltools.gpu_catalog import sm_count_row
    from .run import gpu_for_arch
    arch = (sm_count_row(pinned) or {}).get("sm_arch")
    default = served.get("default_gpu_type")
    runs_on = gpu_for_arch(arch, catalog=served) or (
        default if served.get("omitted_gpu_type_runs_on", default) is not None else None)
    row = next((g for g in served.get("gpus") or []
                if isinstance(g, dict) and g.get("gpu_type") == runs_on), None)
    return row is not None and row.get("sm_arch") == arch and row.get("num_sms") == frozen


def _next_fields(cfg: _OpConfig, name: str, got: dict, gpu_type, catalog) -> dict:
    """``{"next": ...}`` after a try or load: with its own launch (the plan does not hold it), the
    ktime call with it, on the GPU a pinned climb runs on (kbox climb's ``gpu_type``, which
    refused any other), else the request's; with none, the plain pointer. ktime checks no SM
    count, so a pinned climb's ktime call needs a named boundary whose cached catalog
    (``catalog``, read only here and in _version) serves the pin with the count its task is
    frozen for (kbox climb's ``num_sms``); else
    next is the plain pointer and ``next_withheld`` says why (a try that never reached the GPU,
    a DUPLICATE, was checked by no Remote). That call names the boundary the count was checked
    on, the request's or else the one this serve resolved, so it runs there. It names the pin
    too, unless the request named no GPU and an unnamed call runs on the pin anyway
    (_unnamed_call_runs_pin). An unpinned climb's call names no boundary, and its catalog is
    never read."""
    if not got.get("launches"):
        return {"next": _NEXT}
    pinned = got.get("gpu_type")
    where = _where(cfg) if pinned else None
    served = None
    if pinned and _pinnable(pinned):
        served = catalog() if where else None
        why = _withheld_words(pinned, where, served,
                              _pin_refusal(pinned, got.get("num_sms"), served, where))
        if why:
            return {"next": _NEXT, "next_withheld": why}
    if pinned and not gpu_type and _unnamed_call_runs_pin(cfg, pinned, got.get("num_sms"), served):
        pinned = None                              # ktime's own pick for no GPU is the pin
    gpu_type = pinned or gpu_type                 # a pinned climb's, which refused any other
    shape, launch = next(iter(got["launches"].items()))
    call = {"name": name, "version_id": got["version_id"], "function": got["function"], "shape": shape,
            **launch, "quick": True, "summary_only": True, **({"gpu_type": gpu_type} if gpu_type else {}),
            **({"boundary": where} if where else {})}
    return {"next": f"ktime {json.dumps(call)} times it with its own launch (run takes the same "
                    "keys); " + _NEXT}


def _task_dir(task) -> Tuple[Optional[str], Optional[Tuple]]:
    """The repo task directory ``task`` names, or the refusal that lists them."""
    from rsi_core.paths import Unresolved, unit_root
    try:
        kb = unit_root("kernelbox")
    except Unresolved as e:
        return None, refuse(409, "request", "climb_unavailable", f"this serve has no repo tasks: {e}")
    task = str(task or "").removeprefix("studio/kernelbox/").strip("/")
    tasks = sorted(os.path.relpath(os.path.dirname(p), kb) for g in _TASK_GLOBS
                   for p in glob.glob(os.path.join(kb, g, "task.toml")))
    if task not in tasks:
        return None, refuse(404, "request", "unknown_task",
                            f"no climb task {task!r}: init takes one of the repo's tasks, "
                            f"{', '.join(tasks) or 'none on this serve'}",
                            hint='climb {name, action: "init", task: "examples/climb/saxpy"}')
    return os.path.join(kb, task), None


def _flags(body: dict, *names: str) -> list:
    return [f"--{n.replace('_', '-')}" for n in names if body.get(n) is True]


def _op_climb(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """``climb {name, action}``: init a repo task as kernel ``name``, try a version of it, load a
    shell climb's candidate as a version, or read the climb."""
    bad = unknown_keys(body, CLIMB_KEYS, "climb")
    if bad is not None:
        return bad
    name, nerr = _req_name(body)
    if nerr is not None:
        return nerr
    action = body.get("action")
    if not name or action not in _ACTIONS:
        return refuse(400, "request", "bad_request",
                      f"climb takes a name and an action, one of {', '.join(_ACTIONS)}")
    if action in ("init", "try"):
        refused = _reach_refusal(cfg)
        if refused is not None:
            return refused
    if action in ("init", "try", "load"):
        # an agent with its own copy of a person's kernel climbs its copy, as propose_version
        # builds it, and never moves the person's climb
        from .agent_copy import use_your_copy
        mine = use_your_copy(cfg.workdir, "recompile", {"name": name}, cfg.actor)
        if mine is not None:
            return mine
    gpu_type, cid = body.get("gpu_type"), body.get("candidate")
    if not (cid is None or type(cid) is int) or not (gpu_type is None or isinstance(gpu_type, str)):
        return refuse(400, "request", "bad_request", "'candidate' must be a try id, and 'gpu_type' a string")
    if action == "init":
        tdir, err = _task_dir(body.get("task"))
        # the task is built for the arch of the GPU it runs on, the task's own by default
        from .validate import _validated_arch_core
        arch, err = (None, err) if err is not None else _validated_arch_core(
            {"gpu_type": gpu_type}, cfg, runs=True)
        named, err = (None, err) if err is not None else _init_gpu_type(gpu_type, cfg, arch)
        # the GPU init pins (the saved default when _run sends it) must be served with the
        # catalog's count, checked before kbox climb runs, so `force` wipes nothing it refuses
        pin = named or cfg.gpu_type
        who = ("gpu_type" if gpu_type else "the saved default GPU" if cfg.gpu_type
               else "this serve's default GPU")
        err = err or (_count_refusal(pin, _served_catalog(cache_only=False), _where(cfg), who)
                      if _pinnable(pin) else None)
        wd, err = (None, err) if err is not None else _dir(cfg, name, create=True)
        if err is not None:
            return err
        with _tools(wd):
            rec, err = _run(cfg, "init", tdir, "--workdir", wd, f"--arch={arch}",
                            *_flags(body, "force", "allow_unverified"), gpu_type=named)
        if err is not None:
            return err
        with contextlib.suppress(FileNotFoundError):
            os.unlink(os.path.join(wd, "kscope", "baseline"))   # a new journal: old ids name no version
        reply = {"ok": True, "stage": "done", "action": "init", **_view(rec)}
        if rec.get("accepted"):
            # the baseline becomes the kernel's version, with the task's plan
            got, err = _version(cfg, name, wd, 0, gpu_type, catalog=None, ran=True)
            if err is not None:
                return err
            atomic_write_text(os.path.join(wd, "kscope", "baseline"), got["version_id"])
            reply.update(got, incumbent={"id": 0, "version_id": got["version_id"]})
        return 200, dict(reply, next=_NEXT_INIT if rec.get("accepted") else _NEXT_REFUSED)
    if action == "load":
        from .import_ops import _under, read_roots
        raw = body.get("workdir")
        real = os.path.realpath(os.path.expanduser(raw)) if isinstance(raw, str) and raw else None
        if real is None or not any(_under(real, r) for r in read_roots()):
            return refuse(403, "request", "outside_read_root",
                          f"load reads a kbox climb workdir under this serve's read roots "
                          f"({read_roots() or 'none: start it with KSCOPE_IMPORT_ROOTS'})")
        if cid is None:
            st, err = _run(cfg, "status", "-w", real)
            if err is not None:
                return err
            cid = st.get("incumbent")
            if not isinstance(cid, int):
                return refuse(409, "climb", "no_incumbent", f"{raw} has no incumbent yet")
        catalog = _catalog_once()
        got, err = _version(cfg, name, real, cid, gpu_type, catalog=catalog)
        if err is not None:
            return err
        return 200, {"ok": True, "stage": "done", "action": "load", "id": cid, **got,
                     **_next_fields(cfg, name, got, gpu_type, catalog)}
    wd, err = _dir(cfg, name)
    if err is not None:
        return err
    if action != "try":
        if action == "show" and cid is None:
            return refuse(400, "request", "bad_request", "show takes the try's id as candidate")
        recs, err = _run(cfg, "log", "-w", wd)
        out, err = (None, err) if err is not None or action == "log" else \
            _run(cfg, action, *([cid] if action == "show" else []), "-w", wd)
        if err is not None:
            return err
        out = _view(out) if action != "log" else [
            {**{k: r[k] for k in _ROW if k in r}, "speedup": {
                n: s["speedup"] for n, s in (r.get("shapes") or {}).items() if "speedup" in s}}
            for r in recs]
        return 200, {"ok": True, "stage": "done", "action": action,
                     "versions": _versions(wd, recs), action: out}
    from ..clang_setup import validate_define
    from ..versions import alias_version_id, resolve_snapshot
    from .nvcc_policy import validate_flags
    from .verdict import version_source_payload
    vid = body.get("version_id") or alias_version_id(cfg.data_dir, name + ".json")
    desc, art = (resolve_snapshot(cfg.data_dir, vid, require_cubin=False, kernel=name)
                 if isinstance(vid, str) else (None, None))
    code, src = version_source_payload(desc, art) if art is not None else (404, {})
    if code != 200 or len(art.get("files") or ()) > 1:
        return refuse(404, "request", "unknown_version",
                      f"{name!r} has no built version {vid!r} with a single source file")
    _, task, err = _task(wd)
    if err is not None:
        return err
    built = (desc.get("target") or {}).get("arch") or art.get("arch")
    # the version's own flags, its defines among them (-D, one token each). climb's build runs outside
    # the serve's tool sandbox, so it takes only the safe policy's flags, and only the defines the
    # define check passes, since nvcc runs a define's value through a shell
    flags = list(art.get("nvcc_flags") or ())

    def unsafe(flag: str) -> bool:
        if flag[:2] != "-D":
            return validate_flags([flag], policy="safe")[1] is not None
        try:
            validate_define(flag[2:])
        except ValueError:
            return True
        return False
    bad = [f for f in flags if unsafe(f)]
    refused = (_arch_refusal(cfg, task.get("arch"), gpu_type, built, desc["id"])
               or _not_rebuildable(src["source"], desc["id"], desc, art) or bad and refuse(
                   409, "request", "unsafe_flags", f"{desc['id']}'s nvcc flags {bad} are past the safe "
                   "policy, which climb's own build keeps to", hint="propose_version it without them"))
    if refused:
        return refused
    path = os.path.join(wd, "kscope", f"{desc['id']}.cu")
    atomic_write_text(path, src["source"])
    with _tools(wd):
        rec, err = _run(cfg, "try", path, "-w", wd, f"--note={body.get('note') or desc['id']}",
                        *(f"--nvcc-flag={f}" for f in flags), *_flags(body, "again", "allow_unverified"),
                        gpu_type=gpu_type)
    if err is not None:
        return _saved_default_advice(err, gpu_type, cfg)
    reply = {"ok": True, "stage": "done", "action": "try", **_view(rec), "version_id": desc["id"]}
    inc = rec.get("incumbent_after")
    if isinstance(inc, int):
        reply["incumbent"] = {"id": inc, **({"version_id": desc["id"]} if rec.get("accepted") else {})}
    return 200, dict(reply, **_next_fields(cfg, name, dict(reply, function=task.get("entry")),
                                           gpu_type, _catalog_once()))
