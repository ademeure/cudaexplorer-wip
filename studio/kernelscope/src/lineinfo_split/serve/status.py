"""GET /api/status and its blocks: toolchain, boundary, capabilities, lanes, the shared GPU
queue, and the UI's capability vocabularies."""
from __future__ import annotations

import os
import re
import threading
from rsi_core import forksafe
import time
from typing import Optional, Tuple

from rsi_core import serve_mode as _serve_mode
from rsi_core.mcp import redact_urls

from .. import __version__, nvtools
from ..build_info import build_info as _build_info
from .. import audience as _audience
from . import drain as _drain
from . import run_pending as _run_pending
from . import import_ops as _import_ops
from . import kbox_resched as _kbox_resched
from . import kernel_templates as _kernel_templates
from . import page_identity as _page_identity
from . import page_surface as _page_surface
from . import share_ops as _share_ops
from . import sol_ops as _sol_ops
from .bank_ops import bank_caps
from .inline_sass_ops import inline_sass_caps
from .ktime_blocks import owed_summary as _ktime_owed_summary
from .lanes import _LaneRun, _progress_view
from .ncu_source import ncu_caps as _ncu_caps
from .op_table import _OPS
from .patches import (_PATCHES_SCHEMA, _history_load_refusal, _history_status,
                      _load_patches, _stack_entries, _writer_is_gone)
from . import long_function
from .pipe_ops import pipe_caps
from .profile_diff import PROFILE_MODES
from .run import IMPORT_VERBS_LIVE as _IMPORT_VERBS_LIVE
from .sasslint import sasslint_caps
from .textedit import textedit_caps
from .validate import _ms, _sanitize_name, compile_only_words, cuda_releases
from . import validate as _validate


def _server_import_run_switch() -> bool:
    from .server import import_run_switch
    return import_run_switch()
from .worker_pool import _max_parallel_ops, _max_workers, journals_left_status
from rsi_core import mcp as _mcp

# The one home of the verb, mode and tab lists the web UI renders (the `ui` block of
# /api/status); the UI keeps no copies.
_UI_CAPS = {
    "verb_order": ["run", "time", "ktime", "trace", "sass_trace", "profile", "build"],
    "kind_verbs": {"artifact": ["run", "time", "ktime", "trace", "sass_trace",
                                "profile", "build"],
                   "project": ["build", "run", "time", "trace"]},
    "autorun_modes": ["run", "time", "ktime", "trace", "sass_trace", "profile"],
    "formats": ["toml", "python"],
    "prof_modes": list(PROFILE_MODES),
    "tabs": ["overview", "launch", "compiler", "sweep", "timing", "ktime",
             "waveform", "sasstrace", "profile", "stdout", "details", "h5"],
    "after_choices": ["target", "overview", "h5", "timing", "waveform", "profile",
                      "stdout", "details", "stay"],
    "kernel_templates": _kernel_templates.catalog(),
}
# The pane verbs that can launch an imported kernel (`time` is the run engine timed).
_UI_CAPS["import_verbs"] = [
    v for v in _UI_CAPS["verb_order"] if {"time": "run"}.get(v, v) in _IMPORT_VERBS_LIVE]

# A cpu-only server (KG_CPU_ONLY) lists no verb that runs on a GPU, so the page shows none:
# build is the one verb left, and no autorun or import launch
_UI_CAPS_CPU_ONLY = dict(
    _UI_CAPS, verb_order=["build"], kind_verbs={"artifact": ["build"], "project": ["build"]},
    autorun_modes=[], import_verbs=[])


def build_targets() -> list:
    """The targets a CPU-only server builds for. Prefer the in-tree catalog's ``[{gpu_type, sm_arch}]``
    for each supported architecture. An architecture without a listed GPU can
    still have full SASS support, as on Turing."""
    from kerneltools import gpu_catalog
    from rsi_core.distribution import cuda_only
    from .validate import compile_arches
    ok = set(compile_arches())
    try:
        gpus = gpu_catalog.load_catalog()["gpus"]
    except Exception:
        gpus = []
    # one target per arch, the catalog's first GPU of it: an H200 builds what an H100 builds
    out, seen = [], set()
    for g in gpus:
        if g.get("sm_arch") in ok and g["sm_arch"] not in seen and not cuda_only(g["sm_arch"]):
            seen.add(g["sm_arch"])
            out.append({"gpu_type": g["gpu_type"], "sm_arch": g["sm_arch"]})
    # The CPU picker also offers architectures that have no execution target.
    for arch in sorted(ok - seen):
        label = {"sm_75": "Turing", "sm_107a": "Vera Rubin"}.get(arch, "Build target")
        if cuda_only(arch):
            label += " · CUDA only"
        if any(t["gpu_type"] == label for t in out):
            label += f" {arch}"
        out.append({"gpu_type": label, "sm_arch": arch, "arch_only": True})
    return out


def ui_caps() -> dict:
    """The ``ui`` block of /api/status for this server's mode."""
    return _UI_CAPS_CPU_ONLY if _serve_mode.cpu_only() else _UI_CAPS


# a bare `arch: sm_89` once read as the GPU to use for an sm_90a build
SERVE_ARCH_NOTE = ("arch is this serve's default build target, for a build with no "
                   "gpu_type; a build with gpu_type targets that GPU's arch, and each "
                   "build and tutorial names its own")


def isa_viewer_url() -> Optional[str]:
    """KSCOPE_ISA_VIEWER_URL when it is an absolute http(s) URL, else None, so a typo
    turns the ISA links off instead of pointing somewhere odd."""
    from urllib.parse import urlsplit
    raw = (os.environ.get("KSCOPE_ISA_VIEWER_URL") or "").strip()
    if not raw or any(c.isspace() or ord(c) < 32 for c in raw):
        return None
    try:
        u = urlsplit(raw)
        host = u.hostname
        u.port                          # raises on a port out of range
    except ValueError:
        return None
    if u.scheme not in ("http", "https") or not host:
        return None
    return raw


# The assembler probe's answer is refreshed in the background once this old.
_ASM_PROBE_TTL_S = 60.0
_ASM_CHECKING_WHY = ("not known yet: the assembler capability probe "
                     "(crossval_asm.available) is still running; read /api/status again")


def _asm_probe_fn() -> Tuple[bool, str]:
    from .. import crossval_asm         # resolved at call time: a test stubs it
    return crossval_asm.available()


class _CapProbe:
    """A capability probe answered off the request path.

    :meth:`read` never runs the probe: it returns the last ``(ok, why)``, or None while the
    first probe runs, and starts one on a daemon thread when there is no answer or it is
    ``ttl_s`` old.  Fails closed: only an exact True is ok, a raising probe answers
    ``(False, <the exception>)``, and a probe thread that could not start answers
    ``(False, <why>)`` until the next read retries."""

    def __init__(self, fn, name: str, ttl_s: float):
        self._fn = fn
        self._name = name
        self._ttl_s = ttl_s
        self._lock = threading.Lock()
        self._answer = None          # (ok, why, monotonic stamp) | None
        self._running = False
        self._start_error = None     # why the last start failed | None

    def start(self) -> bool:
        """Start a probe unless one is running; True when this call started one."""
        with self._lock:
            if self._running:
                return False
            self._running = True
        try:
            self._spawn()
        except Exception as e:       # no thread: the next read tries again
            with self._lock:
                self._running = False
                self._start_error = ("the capability probe could not start: "
                                     f"{type(e).__name__}: {e}")
            return False
        return True

    def _spawn(self) -> None:
        threading.Thread(target=self._run, daemon=True, name=self._name).start()

    def _run(self) -> None:
        ok, why = False, "the capability probe did not answer"
        try:
            got, reason = self._fn()
            ok = got is True
            why = "" if ok else str(reason or "the probe gave no reason")
        except Exception as e:       # noqa: BLE001 - a raising probe fails closed
            why = f"the capability probe raised {type(e).__name__}: {e}"
        finally:
            with self._lock:
                self._answer = (ok, why, time.monotonic())
                self._running = False

    def retry_failed(self, after_s: float) -> None:
        """Probe again, sooner than the TTL, when the last answer is a failure ``after_s`` old."""
        with self._lock:
            ans = self._answer
        if ans is not None and not ans[0] and time.monotonic() - ans[2] >= after_s:
            self.start()

    def read(self) -> Optional[Tuple[bool, str]]:
        with self._lock:
            ans = self._answer
            due = ans is None or time.monotonic() - ans[2] >= self._ttl_s
        if due:
            self.start()
        if ans is None:
            with self._lock:
                ans = self._answer
                if ans is None:
                    # "checking" only while a probe really runs; a proved answer is never
                    # replaced by a start failure
                    if self._running or self._start_error is None:
                        return None
                    return False, self._start_error
        return ans[0], ans[1]


# /api/status's phased_timing block: one capability probe per KernelBox endpoint, answered off
# the request path, and run at most once per kbox_client._CAPS_TTL_S while that endpoint's
# capability cache stays cold
_PHASED_PROBES: dict = {}
_PHASED_PROBES_LOCK = forksafe.fresh(threading.Lock())


def _phased_probe(url: str, boundary: Optional[str]) -> "_CapProbe":
    from .. import kbox_client

    def fn() -> Tuple[bool, str]:
        with _mcp.using(boundary):
            caps = kbox_client.capabilities()
        return (True, "") if caps else (
            False, "the KernelBox server did not answer the capability probe")
    with _PHASED_PROBES_LOCK:
        probe = _PHASED_PROBES.get(url)
        if probe is None:
            probe = _PHASED_PROBES[url] = _CapProbe(fn, "kscope-status-caps",
                                                    kbox_client._CAPS_TTL_S)
        return probe


def phased_timing_block(caps: dict) -> dict:
    """The ``phased_timing`` block a KernelBox server's capabilities (a server_status reply's
    ``capabilities``) say: its ``run_cubin_phased_timing`` block passed through unchanged, or
    ``{"unavailable": why}`` when the server lacks the capability or exports another schema
    version. Where the capabilities come from is the caller's: the stock status reads
    kbox_client's cache."""
    from kerneltools import phased as phased_timing
    spec = caps.get(phased_timing.CAPABILITY)
    if not isinstance(spec, dict):
        return {"unavailable": "the KernelBox server does not advertise "
                               f"{phased_timing.CAPABILITY}: its GPU workers run no phased timing"}
    if spec.get("schema") != phased_timing.SCHEMA:
        return {"unavailable": "the KernelBox server's phased timing schema is "
                               f"{spec.get('schema')!r:.60}, and this CUDA Explorer reads "
                               f"{phased_timing.SCHEMA} only"}
    return dict(spec)


def power_samples_block(caps: dict) -> dict:
    """The ``power_samples`` block a KernelBox server's capabilities say: ``{"raw": true}`` when
    it advertises ``run_cubin_power_samples`` (kerneltools.power.CAPABILITY), else
    ``{"unavailable": why}``. The caller supplies the capabilities, as for phased_timing_block."""
    from kerneltools import power as bench_power
    if caps.get(bench_power.CAPABILITY) is not True:
        return {"unavailable": "the KernelBox server does not advertise "
                               f"{bench_power.CAPABILITY}: it returns no raw power readings"}
    return {"raw": True}


def phased_timing_status() -> dict:
    """``/api/status``'s ``phased_timing`` (design section 4.3): the current boundary's
    ``run_cubin_phased_timing`` capability block, passed through unchanged (its ``schema``,
    bounds, defaults and ``defaults_by_gpu``, as kerneltools.phased.schema() exports them on
    that server), read from the cached capabilities with no network call on the request path.
    ``{"checking": true}`` while that endpoint's cache is cold and a background probe runs (one
    at most per kbox_client._CAPS_TTL_S); ``{"unavailable": why}`` offline, without a boundary,
    when the probe found no answer, or when the server lacks the capability or exports another
    schema version."""
    from .. import kbox_client
    why = _mcp.offline_reason()
    if why is not None:
        return {"unavailable": f"KernelBox calls are off here ({why})"}
    ok, why = _mcp.configured()
    if not ok:
        return {"unavailable": f"no KernelBox boundary is configured ({why})"}
    try:
        caps = kbox_client._caps_peek()
        url = _mcp.endpoint_url()
    except Exception as e:                      # noqa: BLE001 - a peek never fails status
        return {"unavailable": f"the cached capabilities could not be read: {e}"}
    if not caps:
        ans = _phased_probe(url, _mcp.current_boundary_name()).read()
        if ans is not None and ans[0] is False:
            return {"unavailable": ans[1]}
        return {"checking": True}
    return phased_timing_block(caps)


def power_samples_status() -> dict:
    """``/api/status``'s ``power_samples``: whether the current boundary's KernelBox server
    returns a timed run's raw power readings (``bench.power: "raw"``, the
    ``run_cubin_power_samples`` capability, kerneltools.power.CAPABILITY), so the web UI asks
    for them only where they are advertised. ``{"raw": true}`` when it is; ``{"checking":
    true}`` and ``{"unavailable": why}`` as phased_timing_status says them, from the same
    cached capabilities and the same one background probe, with no network call here."""
    from .. import kbox_client
    why = _mcp.offline_reason()
    if why is not None:
        return {"unavailable": f"KernelBox calls are off here ({why})"}
    ok, why = _mcp.configured()
    if not ok:
        return {"unavailable": f"no KernelBox boundary is configured ({why})"}
    try:
        caps = kbox_client._caps_peek()
        url = _mcp.endpoint_url()
    except Exception as e:                      # noqa: BLE001 - a peek never fails status
        return {"unavailable": f"the cached capabilities could not be read: {e}"}
    if not caps:
        ans = _phased_probe(url, _mcp.current_boundary_name()).read()
        if ans is not None and ans[0] is False:
            return {"unavailable": ans[1]}
        return {"checking": True}
    return power_samples_block(caps)


# /api/status's locality block: the current boundary's KernelBox server_status ``locality`` block
# (kernelbox.locality_facts), from kbox_client's cached capabilities (kbox_shapes.LOCALITY_KEY),
# with no network call on the request path. A failed probe is tried again after
# LOCALITY_RETRY_S, not the capability TTL, and a KernelBox still reading its own GPUs
# ("reading") is asked again sooner (kbox_client.capabilities).
LOCALITY_FORMAT = "locality@1"
LOCALITY_RETRY_S = 5.0


def locality_block(blk) -> dict:
    """A KernelBox's ``locality`` block passed through unchanged, or ``{"unavailable": why}`` when
    the server predates the block or sends another format."""
    if not isinstance(blk, dict):
        return {"unavailable": "the KernelBox server's status has no locality block (a server "
                               "older than kernelbox.locality_facts)"}
    if blk.get("format") != LOCALITY_FORMAT:
        return {"unavailable": f"the KernelBox server's locality block is "
                               f"{blk.get('format')!r:.60}, and this CUDA Explorer reads "
                               f"{LOCALITY_FORMAT} only"}
    return dict(blk)


def locality_status() -> dict:
    """``/api/status``'s ``locality``: the current boundary's KernelBox ``locality`` block
    (format locality@1: the kernel-mode driver, the driver API, and per GPU the locality domains,
    the guaranteed SMs per domain, the allocation granularity and whether %locality_domain_id
    reads true values) passed through unchanged. ``{"checking": true}`` and ``{"unavailable":
    why}`` as phased_timing_status says them, from the same cached capabilities and probe."""
    from .. import kbox_client
    why = _mcp.offline_reason()
    if why is not None:
        return {"unavailable": f"KernelBox calls are off here ({why})"}
    ok, why = _mcp.configured()
    if not ok:
        return {"unavailable": f"no KernelBox boundary is configured ({why})"}
    try:
        caps = kbox_client._caps_peek()
        probe = _phased_probe(_mcp.endpoint_url(), _mcp.current_boundary_name())
    except Exception as e:                      # noqa: BLE001 - a peek never fails status
        return {"unavailable": f"the cached capabilities could not be read: {e}"}
    if not caps:
        ans = probe.read()
        if ans is not None and ans[0] is False:
            probe.retry_failed(LOCALITY_RETRY_S)
            return {"unavailable": ans[1]}
        return {"checking": True}
    blk = locality_block(caps.get(kbox_client.LOCALITY_KEY))
    # a read still running is asked again at once; an aged entry is refreshed behind, so a failed
    # read, a finished one or a driver swap on the server reaches status by polling alone
    if blk.get("state") == "reading" or kbox_client._caps_refresh_due():
        probe.start()
    return blk


def seen_by(srv, row: dict, viewer: str) -> dict:
    """``row``, a record of someone's work, as ``viewer`` sees it. A public serve (KSCOPE_PUBLIC=1) is
    one workspace for every viewer, so there the row, and the holder it waits behind, keep their op and
    kernel but name whose they are only to that actor. Every other serve shows its rows whole."""
    if not getattr(srv, "public", False):
        return row
    row = {k: v for k, v in row.items() if k != "actor" or v == viewer}
    if row.get("blocked_by"):
        row["blocked_by"] = seen_by(srv, row["blocked_by"], viewer)
    return row


def shared_session_settings(srv, actor) -> Optional[list]:
    """The status's ``session_settings`` for ``actor`` (the request's principal, loopback included,
    as the settings save reads it) on a serve that is not a person's own, or None for every
    setting: on a serve several people share, the keep-warm window and the default GPU and
    boundary are the owner's alone (principal.owns_gpu_pool, handler_api.OWNER_KEYS), so everyone
    else sees them read-only, and a public serve keeps no shared settings but that window and the
    ceiling on each person's Keep previous H5, which only its owner saves, each alone
    (handler_api._settings_update)."""
    from .handler_api import KEEP_WARM_KEY, OWNER_KEYS, PAGE_SERVER_KEYS
    from .principal import owns_gpu_pool
    from .run_h5 import KEEP_PREVIOUS_MAX_SETTING
    owner = owns_gpu_pool(srv, actor)
    if getattr(srv, "public", False):
        return [KEEP_WARM_KEY, KEEP_PREVIOUS_MAX_SETTING] if owner else []
    return None if owner else sorted(PAGE_SERVER_KEYS - OWNER_KEYS)


def lanes_seen_by(srv, lanes: dict, viewer: str) -> dict:
    """``lanes`` as ``viewer`` sees them: each running and waiting row ``seen_by`` them."""
    if not getattr(srv, "public", False):
        return lanes
    return {**lanes, "active": [seen_by(srv, r, viewer) for r in lanes["active"]],
            "pending": [seen_by(srv, r, viewer) for r in lanes["pending"]]}


# What a status, settings or boundary answer names of the install's layout: its folders, the compiler's and the
# solver's and the solver's error text, and the KernelBox addresses, whose host and path redact_urls keeps. The owner
# and admins read them to diagnose (gpu_queue_ops.sees_layout); anyone else gets the answer without them.
_LAYOUT_KEYS = ("webui_dir", "data_dir", "workdir", "endpoint", "boundaries_path")
_LAYOUT_PARTS = {"toolchain": ("cuda_bin",), "sasspatch": ("solver_root", "error"),
                 "execution": ("url", "endpoint", "boundaries_path")}
# The texts that say why something is not set up, which may name those folders and addresses again: the compiler's
# folder (compile.why), the KernelBox config folder (configured_why, hint) or the boundaries file (boundaries_error).
_LAYOUT_TEXT_KEYS = frozenset(("configured_why", "hint", "boundaries_error", "error", "why"))
_ADDRESS = re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s'\"`]+", re.I)
_PATH = re.compile(r"(?<![\w.])~?/[^\s/'\"`:;,()]+(?:/[^\s'\"`:;,()]*)+")


def _without_layout(value):
    """``value`` with every address and every absolute or home path of two parts or more in its texts said in words,
    at any depth."""
    if isinstance(value, dict):
        return {k: (_PATH.sub("(a path of the install)", _ADDRESS.sub("(an address of the install)", v))
                    if k in _LAYOUT_TEXT_KEYS and isinstance(v, str) else _without_layout(v))
                for k, v in value.items()}
    if isinstance(value, list):
        return [_without_layout(v) for v in value]
    return value


def for_person(payload: dict) -> dict:
    """``payload``, a status, settings or boundary answer, without the install's layout (_LAYOUT_KEYS, _LAYOUT_PARTS,
    each listed boundary's ``url`` and the paths and addresses in _LAYOUT_TEXT_KEYS' texts), for a viewer who is not
    the owner or an admin."""
    out = {k: v for k, v in payload.items() if k not in _LAYOUT_KEYS}
    for part, keys in _LAYOUT_PARTS.items():
        if isinstance(out.get(part), dict):
            out[part] = {k: v for k, v in out[part].items() if k not in keys}
    for holder in (out, out.get("execution")):
        if isinstance(holder, dict) and isinstance(holder.get("boundaries"), list):
            holder["boundaries"] = [{k: v for k, v in b.items() if k != "url"} if isinstance(b, dict) else b
                                    for b in holder["boundaries"]]
    return _without_layout(out)


class StatusMixin:
    """LiveServer's status blocks."""

    def _retention_status(self) -> dict:
        from . import retention as _ret
        # version retention is the root workspace's (a person's workspace has its own rules)
        pol, why = _ret.load_and_why(self.root_data_dir)
        out = {"mode": pol["mode"], "last": _ret.last(self.root_data_dir)}
        if why:
            out["error"] = why
        # the workspace rules (serve/space_rules.py): their mode and the last pass's totals
        from .space_rules import summary
        last = summary(self.root_data_dir) or {}
        out["rules"] = {"mode": pol["rules"][self.workspace_class()]["mode"],
                        **{k: last[k] for k in ("t_ns", "now", "applied", "error") if k in last}}
        return out

    def _in_flight(self) -> dict:
        """What a restart would cut off, by kind, so a release can tell a long proof from a held request."""
        counter = self.__dict__.get("_dispatching")
        cut = _drain.agents_cut(self.workdir)
        # a pending run that waits at KernelBox is inside its own dispatch, but a restart hands it
        # over instead of cutting it, so no release waits for it; a person's serve whose front
        # drains hands none over, so the release waits for those too
        handed = 0 if _drain.front_draining() else _run_pending.REGISTRY.handable_count(people_only=cut)
        by = {"requests": max(0, counter.held_for(self.workdir) - handed) if counter is not None else 0,
              "pending_replies": _run_pending.REGISTRY.owed(_drain.OWED_REPLY_S, people_only=cut),
              # a phased build's background proof, which holds no request, so a release may restart through
              # it; in_flight stays the sum, which release-deploy.sh checks
              "proofs": self.parked_builds()}
        front = getattr(self, "people", None)
        if front is not None:
            # a person's serve runs a run it answered pending, and compiles a phased build's phase B, after the
            # front's request has ended, and does work of its own (an import); a restart of the front ends them,
            # and no person's serve hands a run over (people.py:PersonalFront.work_after_replies)
            runs, builds, serves = front.work_after_replies()
            by["person_runs"] = runs
            by["person_serves"] = serves
            by["proofs"] += builds
        return {"in_flight": sum(by.values()), "in_flight_by": by}

    def _people_acted(self) -> dict:
        """A people front's count of the people who acted lately (people.PersonalFront.acted_lately), which a
        release window reads (kernelgod quiet); nothing on any other serve. A count, never who. ``within_s`` is the
        span it covers, shorter than ACTED_LATELY_S for that long after the serve started, since the front keeps its
        count in memory only: the window then reads who acted as unknown, never as nobody."""
        front = getattr(self, "people", None)
        if front is None:
            return {}
        from .people import ACTED_LATELY_S
        span = min(ACTED_LATELY_S, max(0, int(time.time() - front.counted_since)))
        return {"people_acted": {"count": front.acted_lately(), "within_s": span}}

    def status(self, actor=None) -> dict:
        """GET /api/status for ``actor``, whose role decides whether the own-GPU block is offered
        (own_gpu.relays); a caller with no principal gets the serve's own view."""
        out = self._status_blocks(actor)
        # the caller's workspace, a person's own or the shared one, with its size and rules
        # (serve/server.py:workspace_report)
        report = getattr(self, "workspace_report", None)
        rep = report() if report is not None else None
        if rep is not None:
            out["workspace"] = rep
        # a person may change only their own settings (handler_api.PERSONAL_KEYS) and, no dearer than the
        # server's value sent here as its ceiling, the capped ones (CAPPED_KEYS), so the page shows every
        # other server-kept one read-only and marks the choices dearer than a ceiling
        if getattr(self, "personal_client", lambda: False)():
            from .handler_api import session_settings
            out["session_settings"], out["setting_ceilings"] = session_settings(self.data_dir)
        # a person's serve: how busy the box is, how many actions wait at the front, and this person's place
        # there (people.FRONT_HEADER, the host_SHARED_MEMORY.md at tag archive-tier1-20261129 section 8)
        person = getattr(self, "person", None)
        if person is not None and person.front is not None:
            out["front"] = person.front
        # the root's personal front: the request bodies it holds before their serves have them, the most held at once,
        # and each cap's refusals since it started (people.HeldBodies), which a load test reads
        bodies = getattr(getattr(self, "people", None), "bodies", None)
        if bodies is not None:
            out["front_bodies"] = bodies.status()
        # the root's personal front: whether it starts a person's serve only with its own filesystem view, CPU share
        # and memory cap, under a cap on all persons together (KSCOPE_REQUIRE_PERSON_ISOLATION, people.PersonalFront).
        # Only the owner and the owner's own callers reach the root's status; a person's or a visitor's is their
        # serve's own
        front = getattr(self, "people", None)
        if front is not None:
            out["person_isolation"] = "required" if front.require_person_isolation else "off"
        return out

    def _serve_mode_status(self, actor=None) -> dict:
        from . import own_gpu
        out = {"cpu_only": _serve_mode.cpu_only()}
        block = own_gpu.status_block(self, actor)
        if block is not None:
            out["own_gpu"] = block
        return out

    def _status_blocks(self, actor=None) -> dict:
        worker = getattr(self, "_durability_worker", None)
        try:
            from ..clang_setup import resolve_parse_mode
            parse_mode = resolve_parse_mode("auto")
        except Exception as e:
            parse_mode = f"unavailable: {e}"
        return {
            "ok": True,
            "schema": "lineinfo-split/serve-status@1",
            "durability": worker.status() if worker is not None else None,
            "version": __version__,
            # what is running, stamped by the deploy (build_info.py): the About box and MCP status
            "build": _build_info(),
            # this serve's code and web UI files (page_identity.py): a page whose own stamp differs
            # was served by other code or older files, so it offers a reload
            "identity": _page_identity.identity(getattr(self, "webui_dir", None),
                                                getattr(self, "private_roots", ())),
            "toolchain": {"cuda_bin": nvtools.CUDA_BIN,
                          "nvcc_release": self._nvcc_version,
                          "available": nvtools.have_toolchain()},
            "parse_mode": parse_mode,
            # config only; GET /api/boundary does the live probe
            "execution": self._execution_status(),
            # the current boundary's phased-timing capability, passed through from the cached
            # capabilities: the Timing tab's bounds and defaults (design section 4.3)
            "phased_timing": phased_timing_status(),
            "power_samples": power_samples_status(),
            # the KernelBox server's locality facts (help {topic: "sides"}), passed through
            "locality": locality_status(),
            "peaks": _sol_ops.status_peaks(),
            "allow_run": self.allow_run,
            "arch": (None if self.cpu_only else self.compile_only_arch) or self.arch,
            "arch_note": SERVE_ARCH_NOTE,
            "watch": ({"enabled": False} if getattr(self, "personal_client", lambda: False)()
                      else self.watch.status()),
            "imports": ({"enabled": False} if getattr(self, "personal_client", lambda: False)()
                        else _import_ops.import_status(getattr(self, "import_inbox", None))),
            # trust.local_python: whether this serve runs a python plan (serve/providers.py)
            "trust_local_python": self.trust_local_python,
            # cpu-only (rsi_core.serve_mode), and where this caller may use it the own-GPU relay
            # (serve/own_gpu.py): what the page and clients branch on
            "serve_mode": self._serve_mode_status(actor),
            # whether /mcp answers (KSCOPE_MCP, off on a public serve): the page hides MCP-only help
            "mcp": bool(getattr(self, "mcp_on", True)),
            # a public normal serve (KSCOPE_PUBLIC=1): the page's own requests only
            "public": bool(getattr(self, "public", False)),
            # whether the page's Import cubin takes a bundle here (page_surface.page_imports): not on a shared public serve
            "page_import": _page_surface.page_imports(bool(getattr(self, "public", False))),
            # whether a public serve runs imports, as our own ptxas build of their PTX (KSCOPE_IMPORT_RUN)
            "import_run": bool(getattr(self, "public", False)) and _server_import_run_switch(),
            # whether share_create makes links here: the page offers "Share public link…" only then
            "share_links": _share_ops.offered(self),
            # a link of this personal workspace's, which its people front keeps (serve/person_links.py), lets anyone
            # edit and compile a copy, and the person lists and revokes theirs ("Shared links…"); said only then
            **({"share_guests": True} if self.personal_client() and getattr(self, "share_links", False) is True
               else {}),
            "trace_runner": "kernelbox-mcp (per-response runner fields are authoritative)",
            "sasspatch": self._sasspatch_caps(),
            # probes the same seam the apply op uses, so the UI gate cannot drift from it
            "sass_textedit": textedit_caps(),
            # cheap: the heavy inline-SASS engine is not imported here
            "inline_sass": inline_sass_caps(),
            "crossval": self._crossval_caps(),
            "sass_banks": bank_caps(),
            "sass_pipe": pipe_caps(),
            # the CUDA releases the compiler picker offers for the first compile, each installed here or not
            # (validate.cuda_releases); a compile-only preview's page takes it too (studio/cloud/preview_build.py)
            "cuda_releases": cuda_releases(),
            # a function with more SASS rows than this is long: its features need a section
            # (serve/long_function.py), and the page asks nothing for it without one
            "long_function_rows": long_function.LONG_FUNCTION_ROWS,
            "ncu_source": _ncu_caps(),
            "sass_fastload": self.fastload_status(),
            # version retention: its mode and the background run's last result (lineinfo_split/retention.py)
            "retention": self._retention_status(),
            # which arches each arch-bound tool serves, before an agent meets a refusal
            "arch_support": {
                "kbox_reschedule": _kbox_resched.reschedule_caps(),
                "sass_banks": {"see": "sass_banks.laws"},
                "sass_pipe": {"see": "sass_pipe.laws"}},
            "ui": ui_caps(),
            "webui_dir": self.webui_dir,
            "data_dir": self.data_dir,
            "workdir": self.workdir,
            "busy": self.op_lock.locked() or self.op_lock.readers > 0,
            # a release's drain (serve/drain.py) waits for in_flight, every request held, to reach 0
            "draining": _drain.draining(self.workdir),
            **self._in_flight(),
            **self._people_acted(),
            "lanes": self.lanes_status(),
            "gpu_queue": self.gpu_queue_status(),
            "ops": self.ops_here(),         # the recent-operation log; GET /api/ops lists ops
            "op_names": sorted(_OPS),
            "isa_viewer_url": isa_viewer_url(),
        }

    # The KernelBox server runs one GPU for every client at once, and a run that waits there
    # looks, from here, like a slow kernel: gpu_queue is that picture.  Never on the
    # status path: a TTL cache refreshed on a daemon thread, one per boundary, so after a
    # switch the new server reads `pending` until it answers, never the old answer.
    # KSCOPE_QUEUE_VISIBILITY: all, session (this serve's rows) or off; KernelBox has its
    # own setting and the narrower wins.
    # The cache refreshes only when something reads it, so after an idle spell its first reader
    # gets the old snapshot (a cold agent's status once showed one 973 s old). An op that
    # may have sent GPU work marks the cache stale when its dispatch ends (gpu_queue_mark_stale),
    # because its run, refusal or cancel changed the queue, and the MCP status tool asks for a
    # current snapshot and waits briefly for it (gpu_queue_ask_current, gpu_queue_wait_current).
    # Neither adds a polling loop.
    _GPU_QUEUE_TTL_S = 2.0
    _GPU_QUEUE_VIS_VALUES = ("all", "session", "off")
    _gpu_queue_marked = 0.0          # time.monotonic() of the last gpu_queue_mark_stale

    @staticmethod
    def gpu_queue_visibility() -> str:
        from .server import LiveServer
        raw = (os.environ.get("KSCOPE_QUEUE_VISIBILITY") or "all").strip().lower()
        if raw in LiveServer._GPU_QUEUE_VIS_VALUES:
            return raw
        return "all"

    def gpu_queue_status(self) -> dict:
        if _serve_mode.cpu_only():
            return {"visibility": "off", "shown": False, "cpu_only": True}
        mode = self.gpu_queue_visibility()
        if mode == "off":
            return {"visibility": "off", "shown": False}
        now = time.monotonic()
        # `b` is what the reply names; `sel` is resolved once: the cache key and the
        # refresh's pin, so a switch mid-call cannot file one server's answer as another's
        b = self.default_boundary
        sel = self._selected_boundary(b)
        with self._gpu_queue_lock:
            cache = self._gpu_queue_entry_locked(sel)
            if not self._gpu_queue_current_locked(cache, now, self._GPU_QUEUE_TTL_S,
                                                  self._gpu_queue_marked):
                self._gpu_queue_ask_locked(sel, cache)
            payload = cache["payload"]
            age_ms = None if cache["t"] == 0 else int((now - cache["t"]) * 1000)
        if payload is None:
            return {"visibility": mode, "shown": True, "pending": True, "boundary": b}
        out = dict(payload)
        out["visibility"] = mode
        out["shown"] = True
        out["age_ms"] = age_ms
        out["boundary"] = b
        if mode == "session" and isinstance(out.get("entries"), list):
            kept = [e for e in out["entries"] if e.get("mine")]
            out["hidden"] = int(out.get("hidden") or 0) + (len(out["entries"]) - len(kept))
            out["entries"] = kept
        return out

    def _gpu_queue_entry_locked(self, sel: Optional[str]) -> dict:
        """The cache entry of boundary ``sel``: the snapshot ``payload``, ``t`` when it arrived,
        ``asked`` when its read began, and ``done``, the event the read in flight sets."""
        return self._gpu_queue_cache.setdefault(
            sel or "", {"t": 0.0, "asked": 0.0, "payload": None, "inflight": False})

    @staticmethod
    def _gpu_queue_current_locked(cache: dict, now: float, max_age_s: float,
                                  since: float) -> bool:
        """Whether ``cache`` holds a snapshot at most ``max_age_s`` old whose read was asked for at
        or after ``since`` (a ``gpu_queue_mark_stale`` time)."""
        return ((now - cache["t"]) < max_age_s and cache.get("asked", 0.0) >= since)

    def _gpu_queue_ask_locked(self, sel: Optional[str],
                              cache: dict) -> Optional[threading.Event]:
        """Start a read of boundary ``sel``'s queue unless one is in flight. -> the event that read
        sets when its answer is in the cache, or None when no thread could be started for it."""
        if not cache["inflight"]:
            cache["inflight"] = True
            cache["done"] = threading.Event()
            try:
                threading.Thread(target=self._gpu_queue_refresh, args=(sel,),
                                 name="gpu-queue-refresh", daemon=True).start()
            except RuntimeError:            # out of threads: the next read tries again
                cache["inflight"] = False
                cache.pop("done").set()
                return None
        return cache["done"]

    def gpu_queue_mark_stale(self) -> None:
        """An op that may have sent GPU work ended (dispatch.py ``dispatch``): its run, refusal or
        cancel changed KernelBox's queue, so the next read asks KernelBox again, whatever the TTL
        says. One assignment: the read itself happens only when someone looks."""
        with self._gpu_queue_lock:
            self._gpu_queue_marked = time.monotonic()

    def gpu_queue_ask_current(self, max_age_s: float) -> Optional[float]:
        """Start a read of the GPU queue now unless the snapshot is current (at most ``max_age_s``
        old and asked for since the last ``gpu_queue_mark_stale``), so the MCP status tool's other
        waits overlap it. -> that mark, for ``gpu_queue_wait_current``; None when the queue is not
        shown."""
        if _serve_mode.cpu_only() or self.gpu_queue_visibility() == "off":
            return None
        sel = self._selected_boundary(self.default_boundary)
        with self._gpu_queue_lock:
            since, cache = self._gpu_queue_marked, self._gpu_queue_entry_locked(sel)
            if cache["payload"] is None or not self._gpu_queue_current_locked(
                    cache, time.monotonic(), max_age_s, since):
                self._gpu_queue_ask_locked(sel, cache)
        return since

    def gpu_queue_wait_current(self, wait_s: float, max_age_s: float,
                               since: Optional[float] = None) -> None:
        """Wait up to ``wait_s`` for a GPU queue snapshot that is current: at most ``max_age_s``
        old and asked for at or after ``since``, the last ``gpu_queue_mark_stale`` before the
        caller asked (``gpu_queue_ask_current``; by default, the one now). The MCP status tool
        calls it, so an agent never acts on a snapshot from before its own last run ended, nor on
        one an idle serve kept for minutes. Marks made while it waits, by other people's ops on a
        busy serve, do not lengthen the wait. The page never waits. Each pass waits on one read's
        event, so there is no polling; a read asked for before ``since`` takes one more pass."""
        if _serve_mode.cpu_only() or self.gpu_queue_visibility() == "off":
            return
        sel = self._selected_boundary(self.default_boundary)
        end = time.monotonic() + wait_s
        with self._gpu_queue_lock:
            since = self._gpu_queue_marked if since is None else since
        while True:
            now = time.monotonic()
            with self._gpu_queue_lock:
                cache = self._gpu_queue_entry_locked(sel)
                if now >= end or (cache["payload"] is not None and self._gpu_queue_current_locked(
                        cache, now, max_age_s, since)):
                    return
                done = self._gpu_queue_ask_locked(sel, cache)
            if done is None:
                return
            done.wait(end - now)

    @staticmethod
    def _selected_boundary(b: Optional[str]) -> Optional[str]:
        """The boundary a call made now goes to: the serve's default, else the process's
        own selection, else None.  Pin a call with ``using(sel or UNNAMED)``."""
        if b:
            return b
        return _mcp.selected_boundary()

    def gpu_queue_reader(self) -> str:
        """The client id the cached GPU queue was read as, "" for the serve's own: a person's own
        serve reads it as that person (_gpu_queue_refresh), and their rows are the ones KernelBox
        marked mine for that id (gpu_queue_ops.for_viewer), with no request waiting on KernelBox."""
        sel = self._selected_boundary(self.default_boundary)
        with self._gpu_queue_lock:
            return (self._gpu_queue_cache.get(sel or "") or {}).get("reader") or ""

    def _gpu_queue_refresh(self, boundary: Optional[str] = None) -> None:
        payload: dict
        reader = ""
        asked = time.monotonic()
        try:
            from .. import kbox_client
            from rsi_core import serve_mode
            # UNNAMED pins the single-boundary path; using(None) would pin nothing
            with _mcp.using(boundary or _mcp.UNNAMED):
                if serve_mode.is_private_backend():
                    # a person's serve learns its KernelBox's mode first, and one it must not use
                    # (kbox_client.private_refusal) leaves it GPU-off before the queue is asked
                    kbox_client.private_mode()
                    # it reads the queue as the client its person's runs go as, so KernelBox
                    # marks their rows mine and cancellable (gpu_queue_ops.queue_client)
                    from .private_remote import storeless_client
                    reader = storeless_client() or ""
                with _mcp.user_client(reader):
                    # as the person, the read keeps no session: an idle one would hold their id
                    # among the token's sub-clients for good
                    payload = _mcp.call("gpu_queue", {}, timeout_s=10.0,
                                        **({"keep_open": False} if reader else {}))
            if not isinstance(payload, dict):
                payload = {"error": "gpu_queue returned %s" % type(payload).__name__}
        except Exception as exc:                  # never propagate into status
            payload = {"error": f"{type(exc).__name__}: {exc}"[:300]}
            reader = ""
        with self._gpu_queue_lock:
            done = (self._gpu_queue_cache.get(boundary or "") or {}).get("done")
            self._gpu_queue_cache[boundary or ""] = {
                "t": time.monotonic(), "asked": asked, "payload": payload, "inflight": False,
                "reader": reader}
        if done is not None:
            done.set()

    def _fastload_workers(self) -> list:
        with self._lanes_lock:
            return [(lane["key"], lane["worker"]) for lane in self._lanes.values()
                    if lane.get("worker") is not None
                    and lane["worker"]["proc"].is_alive()]

    def fastload_status(self, wait_s: float = 0.0) -> dict:
        return self._fastload.status(wait_s=wait_s)

    def lanes_status(self) -> dict:
        rows = []
        with self._lanes_lock:
            for lane in self.lanes_here():
                w = lane.get("worker")
                alive = w is not None and w["proc"].is_alive()
                busy = lane.get("busy")
                if not alive and busy is None:
                    continue
                row = {"lane": lane["key"], "worker": alive}
                if busy:
                    row["op"] = busy.get("op")
                    row["name"] = busy.get("name")
                    row["actor"] = busy.get("actor")
                    row["elapsed_ms"] = _ms(busy["t0"])
                    if isinstance(busy, _LaneRun):
                        row["state"] = busy.state
                        if busy.stage:
                            row["stage"] = busy.stage
                        if busy.job and busy.job != busy.get("op"):
                            row["job"] = busy.job   # a deferred-proof collect
                    prog = _progress_view(lane)
                    if prog:
                        row["progress"] = prog
                rows.append(row)
        from .dispatch import person_wait_status
        out = {"max_parallel_ops": _max_parallel_ops(), "person_ops": getattr(self, "person_ops", 0),
               # a signed person's last queue wait for an op and the worst in 5 minutes, for an operator's
               # probe (AGENT-LOOP's ops/release/person_probe.py reads it once it knows the key)
               "person_wait_s": person_wait_status(self),
               "max_workers": _max_workers(), "active": rows,
               # every request the server holds, lane or not: `active` alone cannot
               # answer "do you have my request"
               "pending": self.pending_status()}
        left = journals_left_status(self)
        if left:
            # GPU runs of dead workers whose batch_cancel KernelBox did not answer yet: each
            # later retire, and the shutdown, try them again
            out["kbox_cancels_left"] = left
        return out

    def _execution_status(self) -> dict:
        """Config-level boundary status (no network): configured, endpoint, default GPU."""
        from .. import kbox_client
        # one resolution answers configured, why, hint and url together
        st = kbox_client.boundary_state()
        ok, why = st["ok"], st["why"]
        out = {"boundary": "kernelbox-mcp",
               "configured": ok, "gpu_type": self.gpu_type, "url": st["url"],
               "boundary_name": _mcp.current_boundary_name(), **self.boundary_status()}
        if not self.gpu_type:
            # gpu_type stays the saved default (the page reads it so). With none saved, name the
            # GPU a call without gpu_type runs on, as validate picks it: a dedicated box's
            # one device, from the cached catalog only, since status makes no probe.
            with _validate.catalog_cache_only():
                only = _validate._single_device_default_gpu()
                cat = _validate._boundary_catalog() if only else None
            if only:
                # the board itself: default_gpu_type is a catalog label matched by arch (an RTX 4090
                # box says L4), so it is no name to pass, and omitting gpu_type runs there anyway
                out["runs_on"] = (cat or {}).get("omitted_gpu_type_runs_on") or only
                out["runs_on_why"] = ("the boundary's only GPU (KernelBox catalog, cached up to 24 h); "
                                      "omit gpu_type to run there")
        out["audience"] = _audience.audience()
        out["cpu_only"] = _serve_mode.cpu_only()
        if out["cpu_only"]:
            # what the page's Build for picker offers: a build may target any of these
            out["build_targets"] = build_targets()
        if not ok:
            out["configured_why"] = why
            # compile only is a choice, not a broken setup: its own hint
            out["hint"] = (compile_only_words(self.compile_only_arch)[1] or st["hint"])
            ow = st["operator_words"]
            if ow:
                out["operator_words"] = {"configured_why": ow.get("error"), "hint": ow.get("hint")}
        out["compile"] = nvtools.compile_status()
        from .nvcc_policy import policy_status
        out["nvcc_flags"] = policy_status(self.nvcc_flags_policy)
        return redact_urls(out)         # the endpoint may be signed or carry a token

    def _sasspatch_caps(self) -> dict:
        """The key keeps its historical name: settings.js gates the compare on
        ``sasspatch.solver_available``."""
        try:
            from .. import sasspatch
            return {"solver_available": sasspatch.solver_available(),
                    "solver_root": sasspatch.solver_root(),
                    "run_available": _mcp.configured()[0]}
        except Exception as e:
            return {"solver_available": False, "error": f"{type(e).__name__}: {e}",
                    "run_available": False}

    def start_capability_probes(self) -> bool:
        """Start the slow assembler probe now, so the first status read finds it answered
        or in flight."""
        return self._asm_probe.start()

    def _crossval_caps(self) -> dict:
        """Availability of the three oracle checks, never running them.  The assembler's
        probe takes 0.3-0.9 s once per process, so status reads its cached answer and says
        ``asm_checking`` until it lands: not known yet is never available."""
        try:
            from .. import crossval, crossval_rw
            value_ok, vwhy = crossval.available()
            ra, rwhy = crossval_rw.available()
            out = {"value_available": value_ok, "rw_available": ra}
            if not value_ok:
                out["value_unavailable_why"] = vwhy
            if not ra:
                out["rw_unavailable_why"] = rwhy
        except Exception as e:
            out = {"value_available": False, "rw_available": False,
                   "error": f"{type(e).__name__}: {e}"}
        asm = self._asm_probe.read()
        if asm is None:
            out.update(asm_available=False, asm_checking=True,
                       asm_unavailable_why=_ASM_CHECKING_WHY)
        else:
            out["asm_available"], out["asm_checking"] = asm[0], False
            if not asm[0]:
                out["asm_unavailable_why"] = asm[1]
        return out

    def patches_status(self, name: str) -> dict:
        """GET /api/patches?name=: cubin presence, the patch stack, the capability flags,
        and the __sass__ blocks a capture of the active patch owes each kernel."""
        name = _sanitize_name(name)
        rel = self.cubins.get(name) or os.path.join(name, name + ".cubin")
        cubin_path = os.path.join(self.workdir, rel)
        pj = _load_patches(self.workdir, name)
        caps = self._sasspatch_caps()
        load_refusal = _history_load_refusal(pj, name)
        if load_refusal is not None:
            return {
                **load_refusal[1], "schema": _PATCHES_SCHEMA,
                "cubin": None, "arch": None, "active_patch": None,
                "stack": [], "patches": {},
                "history": _history_status(pj), **caps,
                **textedit_caps(),
                **sasslint_caps(),
            }
        return {"ok": True, "schema": _PATCHES_SCHEMA, "name": name,
                "cubin": rel if os.path.exists(cubin_path) else None, "arch": pj.get("arch"),
                "active_patch": pj["stack"][-1] if pj["stack"] else 0, "stack": _stack_entries(pj),
                "patches": pj.get("patches", {}), "history": _history_status(pj),
                "sass_blocks": _ktime_owed_summary(pj), **caps, **textedit_caps(),
                **sasslint_caps()}

    def patch_mode_diff(self, name: str, patch: str, sha: str = "") -> Tuple[int, dict]:
        """GET /api/patches?name=&patch=&sha=: one record's report-only mode diff, which the
        background tail stamps after an apply replied "computing". The whole history runs to
        hundreds of KB per patch, so the details view re-reads only this until it lands. ``sha``,
        the bytes the asking line was drawn for, refuses a patch id a rebuild gave to new bytes."""
        name = _sanitize_name(name)

        def read():
            rec = (_load_patches(self.workdir, name).get("patches") or {}).get(str(patch).strip())
            if not isinstance(rec, dict):
                return None, None, (404, {"ok": False, "stage": "request", "code": "unknown_patch",
                                          "name": name, "error": f"{name} has no patch {patch!r}"})
            if sha and rec.get("sha256") and rec["sha256"] != sha:
                return None, None, (409, {"ok": False, "stage": "request", "code": "patch_replaced",
                                          "name": name, "error": f"{name}'s patch {patch} now holds "
                                          "other bytes: a rebuild started its history again"})
            sched = rec.get("sched") if isinstance(rec.get("sched"), dict) else {}
            return rec, rec.get("mode_diff") or sched.get("mode_diff"), None
        rec, md, refusal = read()
        if refusal:
            return refusal
        writer = rec.get("op_writer")
        if isinstance(md, dict) and md.get("status") == "computing" and _writer_is_gone(writer):
            # read again: the tail may have stored the diff and ended between the read and the check
            rec, md, refusal = read()
            if refusal:
                return refusal
            if (isinstance(md, dict) and md.get("status") == "computing"
                    and rec.get("op_writer") == writer):
                # the process whose tail owed it is gone, so nothing will ever store it
                md = {"status": "skipped", "why": "the serve restarted first",
                      "detail": "the process that applied this patch ended before its diff was stored"}
        return 200, {"ok": True, "name": name, "patch_id": rec.get("id", patch), "mode_diff": md}

