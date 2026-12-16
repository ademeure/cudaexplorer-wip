"""``kbox doctor``: check the environment the kbox verbs need and print the ``export`` lines
that fix what is missing. The local profile checks ``rsi_core``, the regen-rs ``sass``
decoder and assembler, ``cuda-edit``, CUDA 13.5 ``nvdisasm`` and the scheduler bundle, and
probes every path the verbs write; ``--agent`` adds the boundary, priority, watchdog, token
class and client id. Exit 0 when nothing FAILs."""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

# Required subcommands, then optional ones with what is lost without them.
_CUDA_EDIT_NEEDED = ("dump", "apply", "patch-words")
_CUDA_EDIT_OPTIONAL = {
    "line-map": "apply-project keeps the stale DWARF line tables",
    "param-append": "ktime cannot append its buffer parameter",
    "regcount": "ktime / text-edit cannot raise a kernel's register count",
}


class Check:
    """One report line; ``status`` is ok, warn, FAIL, info or skip."""

    def __init__(self, name, status, detail, fix=()):
        self.name, self.status, self.detail = name, status, detail
        self.fix = list(fix)

    def to_json(self):
        return {"name": self.name, "status": self.status,
                "detail": self.detail, "fix": self.fix}


def _repo_root():
    """The checkout whose core/rsi_core sits beside this package: the standalone KernelBox export
    (kernelbox/python/kernelbox/) or the monorepo (studio/kernelbox/python/kernelbox/)."""
    for root in Path(__file__).resolve().parents[3:5]:
        if (root / "core" / "rsi_core").is_dir():
            return root
    return None


def _main_worktree():
    """The main worktree of a linked one: its build products are offered, never used silently."""
    try:
        out = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse",
             "--path-format=absolute", "--git-common-dir", "--show-toplevel"],
            capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    lines = out.stdout.split()
    if out.returncode or len(lines) != 2:
        return None
    common, top = Path(lines[0]), Path(lines[1])
    main = common.parent if common.name == ".git" else None
    return main if main and main.resolve() != top.resolve() else None


def _built(rel: str, extra=(), works=None):
    """The first executable ``rel`` under the main worktree that ``works(path)`` accepts."""
    main = _main_worktree()
    for cand in ([main / rel] if main else []) + [Path(p) for p in extra]:
        if cand.is_file() and os.access(cand, os.X_OK) and (works is None or works(str(cand))):
            return cand
    return None


def _file_identity(path: str):
    """Size, mtime and inode: a temp path can come back for another file."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_size, st.st_mtime_ns, st.st_ino)


def _sass_stale(path: str):
    return _sass_stale_at(path, _file_identity(path))


#: The commands SASS edits run, which ``sass --help`` lists one per line.
_SASS_COMMANDS = ("decode", "assemble", "serve")


@functools.lru_cache(maxsize=None)
def _sass_stale_at(path: str, identity):
    """Why the ``sass`` at ``path`` cannot serve today's edits, or None: it must run and list
    decode, assemble and serve, the persistent decoder and assembler every SASS edit talks to."""
    try:
        out = subprocess.run([path, "--help"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"{path} does not run: {e}"
    listed = {line.split()[0] for line in out.stdout.splitlines() if line.startswith("  ") and line.split()}
    missing = [c for c in _SASS_COMMANDS if c not in listed]
    if out.returncode != 0 or missing:
        return f"{path} is not a current sass build: `{path} --help` does not list {', '.join(missing) or 'its commands'}"
    return None


_sass_stale.cache_clear = _sass_stale_at.cache_clear  # what memo-resetting callers call
_sass_stale.cache_info = _sass_stale_at.cache_info


def _sass_ok(path: str) -> bool:
    return _sass_stale(path) is None


def _sass_serves(path: str) -> bool:
    return _sass_serves_at(path, _file_identity(path))


@functools.lru_cache(maxsize=None)
def _sass_serves_at(path: str, identity) -> bool:
    """A SASS_SERVE_BIN candidate must pass the same check as the binary in use."""
    return _sass_ok(path)


def _rebuild_fix(names, found):
    """``make sass-native`` builds the in-tree binary, which a stale override would shadow."""
    return ([f"unset {' '.join(names)}   # {found} is stale"] if names else []) + [
        "make sass-native   # at the repo root: builds regen-rs/target/release/sass"]


def check_rsi_core():
    try:
        import rsi_core
        import rsi_core.mcp  # noqa: F401  (the MCP client transport)
    except ImportError as e:
        root = _repo_root()
        fix = ([f"export PYTHONPATH={root / 'core'}:$PYTHONPATH"] if root else
               ["uv pip install -e <checkout>/core"])
        return Check("rsi_core", "FAIL", f"not importable ({e}): the kbox SASS "
                     "verbs and every boundary call need it", fix)
    return Check("rsi_core", "ok", str(Path(rsi_core.__file__).parent))


def check_mcp_sdk():
    try:
        import mcp  # noqa: F401  (the SDK rsi_core.mcp opens connections with)
    except ImportError as e:
        return Check("mcp SDK", "FAIL", f"the `mcp` package is missing ({e}): "
                     "rsi_core.mcp cannot open a connection",
                     ["uv pip install 'mcp>=1.30,<2'"])
    return Check("mcp SDK", "ok", "importable")


def check_sass_decoder():
    """The regen-rs ``sass`` that every SASS decode and assemble runs (rsi_core.paths.sass_bin, the
    one finder) must exist and run."""
    from rsi_core import paths
    named = [n for n in paths.SASS_BIN_ENV if (os.environ.get(n) or "").strip()]
    try:
        found = paths.sass_bin()
    except paths.Unresolved as e:
        other = _built("sass-isa/regen-rs/target/release/sass", works=_sass_serves)
        if e.expected is None and len(named) > 1:     # they disagree: no single export fixes it
            fix = [f"unset all but one of {' '.join(named)}, or point them at one file"]
        elif e.expected is None:      # the retired name, or no sass-isa root: the detail says which
            fix = ["unset SASS_ORACLE_BIN if it is set (a retired name); else export "
                   "SASS_ISA_ROOT=<a sass-isa checkout> or SASS_SERVE_BIN=<the sass binary>"]
        else:
            fix = ([f"export {n}={other}" for n in named or ["SASS_SERVE_BIN"]] if other else
                   _rebuild_fix(named, e.expected))
        return Check("sass decoder", "FAIL", f"{e}: every SASS decode and assemble needs it "
                     "(there is no Python fallback)", fix)
    why = _sass_stale(found)
    if why is not None:
        other = _built("sass-isa/regen-rs/target/release/sass", works=_sass_serves)
        fix = ([f"export {n}={other}" for n in named or ["SASS_SERVE_BIN"]]
               if other and str(other) != found else _rebuild_fix(named, found))
        return Check("sass decoder", "FAIL", why, fix)
    return Check("sass decoder", "ok",
                 found + ("" if named else " (in-tree; SASS_SERVE_BIN and its aliases are unset)")
                 + f": {_engine_label(found)}")


def _engine_label(path: str) -> str:
    """The engine's label in sass-isa's words (tools/pinned_engine.py engine_label): pinned when its
    sha256 is the sass of the generation ops/release/engine_pin.json names, by the ENGINE record
    (modal_bins.engine_record reads sass-isa's tools/ruler.py), else unpinned, so no evidence speaks
    for it. A KernelBox without the monorepo reads its own pin, modal_bins.PIN, instead."""
    from kernelbox import modal_bins  # lazy: it imports rsi_core, which check_rsi_core may find missing
    from rsi_core import paths
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    except OSError as exc:
        return f"not labelled, it does not read ({exc})"
    sha = h.hexdigest()
    try:
        pin = json.loads((Path(paths.unit_root("sass-isa")).parent / "ops" / "release"
                          / "engine_pin.json").read_text())
        engine, want = pin["engine"], modal_bins.engine_record(pin["engine"])["sass"]
        # the record may hold a declared prefix of 16 or more hex digits (ruler.hashes_match)
        pinned = want.startswith(str(pin["sass"])) and len(want) >= 16 and sha.startswith(want)
    except (OSError, ValueError, KeyError, paths.Unresolved, modal_bins.ModalBinsError):
        engine, want = modal_bins.PIN["sass"]["engine"], modal_bins.PIN["sass"]["sha256"]
        pinned = want == sha
    if pinned:
        return f"pinned engine {engine} ({sha[:12]})"
    return f"unpinned engine ({sha[:12]}): evidence not earned"


def check_cuda_edit():
    try:
        from rsi_core import paths
        exe = paths.cuda_edit()
    except Exception as e:
        other = _built("cudaparsers/target/release/cuda-edit")
        fix = ([f"export CUDA_EDIT={other}"] if other else
               ["make cuda-edit   # at the repo root"])
        return Check("cuda-edit", "FAIL", f"not found ({e})", fix)
    try:
        out = subprocess.run([exe], capture_output=True, text=True, timeout=10)
        usage = out.stdout + out.stderr
    except (OSError, subprocess.TimeoutExpired) as e:
        return Check("cuda-edit", "FAIL", f"{exe} does not run: {e}",
                     ["make cuda-edit   # at the repo root"])
    have = {ln.split()[1] for ln in usage.splitlines()
            if ln.strip().startswith("cuda-edit ") and len(ln.split()) > 1}
    missing = [c for c in _CUDA_EDIT_NEEDED if c not in have]
    if "--no-disasm" not in usage:
        missing.append("dump --no-disasm")
    if "--assembler" not in usage:
        missing.append("apply --assembler")
    if missing:
        return Check("cuda-edit", "FAIL", f"{exe} lacks {', '.join(missing)} "
                     "(too old for the SASS workflow)",
                     ["make cuda-edit   # rebuild at the repo root"])
    weak = [f"{c} ({why})" for c, why in _CUDA_EDIT_OPTIONAL.items() if c not in have]
    if weak:
        return Check("cuda-edit", "warn", f"{exe} lacks " + "; ".join(weak),
                     ["make cuda-edit   # rebuild at the repo root"])
    return Check("cuda-edit", "ok", f"{exe} ({', '.join(sorted(have))})")


def check_nvdisasm():
    from rsi_core import nvdisasm as nvd
    from rsi_core import toolkit
    rel = toolkit.ORACLE_RELEASE
    fix = [f"export NVDISASM={toolkit.ORACLE_ROOT}/bin/nvdisasm"]
    try:
        ident = nvd.identity()
    except nvd.Unavailable as e:
        return Check("nvdisasm", "FAIL", f"{e} — it is the encoding oracle every edit is gated "
                     "by", fix)
    if not ident.banner:                # the shell ran it, nothing answered --version
        return Check("nvdisasm", "FAIL", f"{ident.path} does not run (its --version printed "
                     "nothing) — it is the encoding oracle every edit is gated by", fix)
    if f"release {rel}" not in ident.banner:
        ver = next((ln.strip() for ln in ident.banner.splitlines() if "release" in ln), "?")
        return Check("nvdisasm", "warn", f"{ident.path} is not CUDA {rel} ({ver}): the "
                     f"ISA oracle of record is {rel}'s", fix)
    return Check("nvdisasm", "ok", f"{ident.path} (CUDA {rel})")


# The paths the SASS verbs, inline SASS and ktime write.


def _dir_refusal(path: str) -> "str | None":
    """None when this process can create a file in ``path`` (or its nearest ancestor), else why;
    a sandbox can pass ``os.access`` and refuse the write."""
    import tempfile
    p = Path(path).expanduser()
    while not os.path.lexists(p):
        if p.parent == p:
            return f"{path}: no existing parent"
        p = p.parent
    if p.is_symlink() and not p.exists():
        # A tool's makedirs under it raises FileExistsError.
        return f"{p} is a dangling symlink"
    if not p.is_dir():
        return f"{p} is not a directory"
    try:
        fd, probe = tempfile.mkstemp(prefix=".kbox-doctor-", dir=str(p))
    except OSError as e:
        return f"{p} is not writable ({e.strerror or e})"
    os.close(fd)
    try:
        os.unlink(probe)
    except OSError:
        pass
    return None


def _file_refusal(path: str, *, dir_too: bool = False) -> "str | None":
    """None when ``path`` opens for writing or can be created, else why; ``dir_too``
    for SQLite's -wal and -shm."""
    p = Path(path).expanduser()
    if not p.exists() or dir_too:
        why = _dir_refusal(str(p.parent))
        if why is not None or not p.exists():
            return why
    try:
        os.close(os.open(str(p), os.O_RDWR))
    except OSError as e:
        return f"{p} is not writable ({e.strerror or e})"
    return None


def _writable_base() -> str:
    """Where fixes move what cannot stay: the first writable of $TMPDIR, cwd and /tmp."""
    for cand in (os.environ.get("TMPDIR"), os.getcwd(), "/tmp"):
        if cand and os.path.isdir(cand) and _dir_refusal(cand) is None:
            return os.path.join(cand, "kbox-agent")
    return "<a writable dir>/kbox-agent"


def _nvdisasm_paths():
    """(the door's store, or None when NVDISASM_CACHE is off; the slot-lock dir)."""
    from rsi_core import nvdisasm as nvd
    db = nvd.db_path() if nvd.cache_on() else None
    return db, nvd.slot_dir()


def check_write_paths():
    """Every path the verbs write is writable, else the line that moves it (a read-only home
    once failed ktime five times, one path at a time)."""
    import glob
    import tempfile
    base = _writable_base()
    out = []

    def add(name, why, ok_detail, fix):
        out.append(Check(name, "ok", ok_detail) if why is None else
                   Check(name, "FAIL", why, fix))

    try:
        tmp = tempfile.gettempdir()
        why = _dir_refusal(tmp)
    except OSError as e:  # FileNotFoundError: none usable
        tmp, why = "(none)", f"no usable temp directory: {e}"
    add("write TMPDIR", why, f"{tmp} (build scratch)",
        [f"mkdir -p {base}/tmp && export TMPDIR={base}/tmp"])
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    add("write cache home", _dir_refusal(cache),
        f"{cache} (synth scratch, nvrtc, workflow pool, provenance, header PCH)",
        [f"mkdir -p {base}/cache && export XDG_CACHE_HOME={base}/cache"])
    synth = os.environ.get("SYNTH_TMP")
    if synth:  # else under the cache home, checked above
        add("write SYNTH_TMP", _dir_refusal(synth), synth,
            [f"mkdir -p {base}/synth && export SYNTH_TMP={base}/synth"])
    db, slots = _nvdisasm_paths()
    if db is None:
        out.append(Check("write nvdisasm cache", "info", "off (NVDISASM_CACHE=0)"))
    else:
        why = _file_refusal(db, dir_too=True)
        for side in (db + "-wal", db + "-shm"):
            if why is None and os.path.exists(side):
                why = _file_refusal(side)
        add("write nvdisasm cache", why, db,
            [f"export NVDISASM_CACHE_DB={base}/nvdisasm.sqlite"])
    why = _dir_refusal(slots)
    for f in sorted(glob.glob(os.path.join(slots, "nvdisasm.*slot.*")))[:64]:
        if why is None:
            why = _file_refusal(f)
    add("write nvdisasm slots", why, f"{slots} (the host-wide nvdisasm slot locks)",
        [f"mkdir -p -m 700 {base}/run && export XDG_RUNTIME_DIR={base}/run"
         "   # the slots then limit this sandbox only"])
    return out


def check_sched(arch, load: bool):
    from kerneltools import sassedit as _se_api
    from rsi_core import paths
    try:
        why = _se_api.sched_unavailable_reason()
    except (paths.Unresolved, SystemExit) as e:
        # a bad override (Unresolved) or no checkout at all (SystemExit) is what doctor diagnoses
        why = str(e)
    fix = ["export SASS_SCHED_DATA=<the sass_sched artifact bundle>   # default: the checkout's scheduler/"]
    if why is not None:
        return Check("sched bundle", "FAIL", why + ": scheduling edits refuse",
                     fix if "SASS_SCHED_DATA" in why else
                     ["export SASS_ISA_STALL=<checkout>/sass-isa/tools/stall"])
    data = paths.sched_data_dir()
    if not load or not arch:
        return Check("sched bundle", "ok" if not load else "warn",
                     f"{data} exists" + ("" if not load else
                     " (not loaded: pass --arch, or --agent to take the "
                     "boundary's GPU arch)"))
    t0 = time.monotonic()
    engine, err = _se_api.load_scheduler(arch, _se_api.DEFAULT_SCHED_MODE)
    if engine is None:
        return Check("sched bundle", "FAIL", f"{data}: the {arch} "
                     f"{_se_api.DEFAULT_SCHED_MODE} scheduler does not load: {err}",
                     fix)
    return Check("sched bundle", "ok", f"{data}: {arch} {_se_api.DEFAULT_SCHED_MODE} "
                 f"loads ({time.monotonic() - t0:.1f} s)")


def _boundary_names(mcp):
    try:
        info = mcp.boundaries()
    except Exception:
        return []
    return [(b["name"], b.get("label") or "") for b in info.get("boundaries") or []]


def check_boundary(boundary, timeout_s):
    """The boundary a run would take and its
    ``server_status``/``gpu_catalog`` probe; URLs redacted."""
    from rsi_core import mcp
    from kernelbox.remote_run import redact
    checks = []
    off = mcp.offline_reason()
    if off:
        return [Check("boundary", "FAIL", f"KBOX_MCP_OFFLINE is set: {off}",
                      ["unset KBOX_MCP_OFFLINE"])], None
    names = _boundary_names(mcp)
    pick = ("export KBOX_MCP_BOUNDARY=<name>   # " + "; ".join(
        f"{n}: {lab}" for n, lab in names)) if names else None
    with mcp.using(boundary):
        try:
            url, _token, label = mcp.resolve_boundary()
        except mcp.KboxMcpError as e:
            return [Check("boundary", "FAIL", redact(f"[{e.stage}] {e}"),
                          [pick] if pick else [])], None
        name = mcp.current_boundary_name() or "(unnamed)"
        # the transport's own answer (rsi_core.mcp refuses a billed dispatch nothing chose)
        how = "--boundary" if boundary else mcp.boundary_chosen_by()
        detail = f"{name} -> {redact(url)} as {label} (from {how or 'the registry default'})"
        where = Check("boundary", "ok", detail)
        if how is None:
            where = Check("boundary", "warn", detail + ": nothing selects it; a "
                          "run goes wherever the default points",
                          [pick] if pick else [])
        checks.append(where)
        t0 = time.monotonic()
        probe = mcp.probe(timeout_s=timeout_s)
    if not probe.get("ok"):
        checks.append(Check("boundary answers", "FAIL", redact(
            f"[{probe.get('stage')}] {probe.get('error')}"
            + (f" (hint: {probe['hint']})" if probe.get("hint") else ""))))
        return checks, None
    ss = probe.get("server_status") or {}
    cat = probe.get("gpu_catalog") or {}
    dflt = cat.get("default_gpu_type")
    gpu = next((g for g in cat.get("gpus") or [] if g.get("gpu_type") == dflt), {})
    code = ss.get("code_version") or {}
    backend = (ss.get("backends") or {}).get("gpu") or cat.get("gpu_backend")
    if how is None and backend != "local":
        # rsi_core.mcp refuses this, and so do the remote verbs (Remote.preflight).
        where.status = "FAIL"
        where.detail = (detail + f": nothing selects it, and it runs on the "
                        f"{backend or 'an unnamed'} backend (billed per run), so "
                        "kbox run and kbox sass ab --remote refuse it until a "
                        "boundary is selected")
    checks.append(Check(
        "boundary answers", "ok",
        "%.1f s; server %s%s%s, %s backend, default GPU %s (%s, %s SMs); you: %s "
        "tier, class %s" % (
            time.monotonic() - t0, str(code.get("commit") or "?")[:9],
            " dirty" if code.get("dirty") else "",
            " STALE CODE" if ss.get("stale_code") else "",
            backend or "?", dflt or "?", gpu.get("sm_arch") or "?",
            gpu.get("num_sms") or "?", ss.get("your_tier") or "?",
            ss.get("your_class") or "?")))
    return checks, probe


def check_priority(probe):
    ss = probe.get("server_status") or {}
    caps = ss.get("capabilities") or {}
    out = []
    if caps.get("priority_hint") is True:
        out.append(Check("priority", "ok", "the server takes priority=background: "
                         "kbox run and kbox sass ab --remote send it by default"))
    else:
        out.append(Check("priority", "warn", "the server lists no priority_hint: "
                         "runs take your token's class line (%s)"
                         % (ss.get("your_class") or "?")))
    env = os.environ.get("KBOX_MCP_PRIORITY", "").strip().lower()
    if env not in ("background", "llm", "low", "defer", "agent"):
        out.append(Check("KBOX_MCP_PRIORITY", "warn",
                         "unset: KernelScope's CLIs (ktime, sass-trace) and other "
                         "rsi_core callers run on your token's class line",
                         ["export KBOX_MCP_PRIORITY=background"]))
    else:
        out.append(Check("KBOX_MCP_PRIORITY", "ok", env))
    return out


# The fix a human-class agent is told.
_LLM_TOKEN_FIX = ("use an llm-class agent token for this boundary: the operator "
                  "adds one with \"class\": \"llm\" and \"subclients\": true "
                  "and "
                  "points the boundary's agent at it")


def check_agent_identity(probe):
    """The token's class (a human-class token runs on the human line whenever priority is
    forgotten) and the X-Kbox-Client id."""
    from rsi_core import mcp
    ss = probe.get("server_status") or {}
    out = []
    cls = ss.get("your_class")
    if cls == "llm":
        out.append(Check("agent class", "ok", "llm: your runs take the "
                         "background line whatever a call forgets to pass"))
    else:
        out.append(Check("agent class", "warn",
                         "%s: this boundary's token is not an agent token, so any "
                         "call without priority=background runs on the HUMAN line "
                         "ahead of the owner's own work" % (cls or "unknown"),
                         [_LLM_TOKEN_FIX]))
    cid, source = mcp.client_identity()
    sent = "sent %s: %s (from %s)" % (mcp.CLIENT_HEADER, cid, source)
    state = ss.get("your_client_state")
    if state == "used":
        out.append(Check("mcp client", "ok", sent + "; the server keys your fair "
                         "share, rate bucket and gpu_queue 'mine' by it"))
    elif state is None:
        out.append(Check("mcp client", "info", sent + "; this server does not echo "
                         "your_client (it predates sub-clients): every agent on the "
                         "token shares one fair-share line and rate bucket"))
    else:
        why = {"ignored": "the token has no \"subclients\": true",
               "invalid": "the id is not [A-Za-z0-9_.@-]{1,64}",
               "folded": "the token is at its cap of live sub-clients",
               "self": "the id is the token's own agent id"}.get(state, state)
        out.append(Check("mcp client", "warn", sent + "; the server keys you by the "
                         "token alone (%s): every agent on it shares one fair-share "
                         "line and rate bucket" % why,
                         [_LLM_TOKEN_FIX] if state == "ignored" else []))
    return out


def check_watchdog(probe):
    from kernelbox import remote_run as rr
    ss = probe.get("server_status") or {}
    q = ss.get("gpu_queue") or {}
    background = ss.get("your_class") == "llm" or (
        (ss.get("capabilities") or {}).get("priority_hint") is True)
    detail = ("per launch: %g s when a run sets no eval_timeout_s (the worker "
              "default), at most %g s asked" % (rr.WORKER_DEFAULT_EVAL_TIMEOUT_S, 60))
    if background and q.get("priority_scheduler"):
        detail += ("; background runs are capped at the server's "
                   "KBOX_MCP_BG_EVAL_TIMEOUT_MAX_S when its operator set one "
                   "(off by default; the reply names it as eval_timeout_cap_s)")
    return Check("watchdog", "info", detail)


def run_checks(a):
    checks = [check_rsi_core()]
    have_core = checks[0].status == "ok"
    probe = None
    arch = a.arch
    if a.agent:
        checks.append(check_mcp_sdk())
        if have_core:
            bchecks, probe = check_boundary(a.boundary, a.timeout_s)
            checks += bchecks
            if probe is not None:
                checks += check_priority(probe)
                checks.append(check_watchdog(probe))
                checks += check_agent_identity(probe)
                if arch is None:
                    cat = probe.get("gpu_catalog") or {}
                    arch = next((g.get("sm_arch") for g in cat.get("gpus") or []
                                 if g.get("gpu_type") == cat.get("default_gpu_type")),
                                None)
    if have_core:
        checks += [check_sass_decoder(), check_cuda_edit(),
                   check_nvdisasm(), check_sched(arch, load=not a.no_sched_load)]
        checks += check_write_paths()
    else:
        checks.append(Check("SASS toolchain", "skip", "needs rsi_core first"))
    return checks


def build_parser():
    p = argparse.ArgumentParser(
        prog="kbox doctor",
        description="Check the environment the kbox verbs need and print the "
                    "export lines that fix what is missing. --agent adds the "
                    "GPU-less agent checks: the boundary, priority, watchdog.")
    p.add_argument("--agent", action="store_true",
                   help="also check the KernelBox MCP boundary a run would use "
                        "(server_status + gpu_catalog; no GPU work)")
    p.add_argument("--boundary", default=None,
                   help="the boundary to check (default: KBOX_MCP_BOUNDARY, "
                        "else the registry default)")
    p.add_argument("--arch", default=None,
                   help="load the scheduler for this arch (default with --agent: "
                        "the boundary's default GPU arch)")
    p.add_argument("--no-sched-load", dest="no_sched_load", action="store_true",
                   help="check the scheduler bundle's files only (a load takes "
                        "a few seconds and ~0.4 GB)")
    p.add_argument("--timeout-s", dest="timeout_s", type=float, default=30.0,
                   help="seconds to wait for the boundary (default 30)")
    p.add_argument("--json", action="store_true")
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        checks = run_checks(a)
    finally:
        if a.agent:                  # close the probe's session, if it opened one
            try:
                from rsi_core import mcp
                mcp.reset_session_cache()
            except Exception:
                pass
    fixes = []
    for c in checks:
        if c.status in ("FAIL", "warn"):
            fixes += [f for f in c.fix if f not in fixes]
    failed = any(c.status == "FAIL" for c in checks)
    if a.json:
        print(json.dumps({"ok": not failed, "profile": "agent" if a.agent else "local",
                          "checks": [c.to_json() for c in checks], "fix": fixes}))
        return 1 if failed else 0
    print("kbox doctor (%s profile)" % ("agent" if a.agent else "local"))
    width = max(len(c.name) for c in checks)
    for c in checks:
        print("  %-5s %-*s  %s" % (c.status, width, c.name, c.detail))
    if fixes:
        print("\nfix:")
        for f in fixes:
            print("  " + f)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
