"""One run_cubin item for the KernelBox MCP boundary (mcp_exec.py:build_run_item): the seed, cubin and
return wire forms, the item and staging sizes, the L2 start and warm kernel, the pre-launch steps, the span
and phased-timing checks, and the capability answers they read. mcp_exec.py re-exports every name here.

Tests patch some of these names on mcp_exec.py, so the code here reads each name a test patches, each name
mcp_exec.py keeps (its capability probes, their clocks and cap_eval_timeout), the one name it takes from
mcp_dispatch.py (``_group_return_refusal``, which would otherwise be a circular import) and kerneltools'
``phased`` module (tests/test_no_bypass.py allows that import in mcp_exec.py only) through :func:`_me`
when it runs.
"""
from __future__ import annotations

import contextlib
import contextvars
import ctypes as C
import dataclasses
import functools
import hashlib
import json
import math
import os
import time
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

from rsi_core import digest as _dg, serve_mode as _serve_mode, tensormap, wire as _wire
from rsi_core.io import sha256_bytes
from rsi_core.mcp import url_pending

from . import cubin_cluster, input_transform as xform, launch_attrs as _launch_attrs
from . import gridsym, kbox_client, sasspatch, stages
from rsi_core import mcp as _mcp
from . import page_side as _page_side
from .abi import ELEM_BYTES
from .kbox_client import KboxMcpError
from rsi_core.l2_policy import resolve_l2
from .mcp_result import cubin_sm_arch, dispatch_arch_refusal
from .mcp_seeds import (SeedDigestRefusal, SeedRow, _ARG_NAMES, _ELEM_SPEC, _pattern_expect,
                        _recipe_understood, expand_param_bytes, out_slot, output_ptr, quant_spec_refusal)
from .sasspatch import _run_refuse


def _me():
    """mcp_exec.py, looked up when called, so that a test's patch of a name there reaches the code here."""
    from . import mcp_exec
    return mcp_exec


# sassrun scalar -> plan dtype. Native width is kept: the packer aligns by dtype size, so a
# short param must ride int16, never a widened int32.
_SCALAR_NP = {"f32": "float32", "f64": "float64", "i32": "int32",
              "u32": "uint32", "i64": "int64", "u64": "uint64",
              "i16": "int16", "u16": "uint16", "i8": "int8", "u8": "uint8"}

_DEFAULT_EVAL_TIMEOUT_S = 5.0


# The boundary refuses a whole dispatch when an item's eval_timeout_s exceeds its submission
# timeout or the worker's 60 s watchdog cap; ktime's ~290 s ask never ran, so clamp it here.
BOUNDARY_SUBMISSION_TIMEOUT_S = float(os.environ.get("KBOX_MCP_SUBMISSION_TIMEOUT_S", "120"))

BOUNDARY_WATCHDOG_CAP_S = 60.0


# Modal answers 401 on blob-auth above ~2 MiB; an oversized item must be a structured refusal.
_MAX_ITEM_BYTES = int(os.environ.get("KBOX_MCP_MAX_ITEM_BYTES", str(1900 * 1024)))


# A private operation (rsi_core.serve_mode) stages nothing, so seeds, cubins and outputs ride inline,
# and the item ceiling that exists to push bytes onto KernelBox's Volume gives way to a storeless
# KernelBox's 64 MiB item cap. The 2 MiB item ceiling came from a hardened container's return, which
# a storeless KernelBox's local worker is not. A request is still bounded by KernelBox's body cap in
# both modes (request_budget).
EPHEMERAL_ITEM_BYTES = 64 << 20


# Seed wire forms, cheapest first: zeros, a pattern recipe, a staged file, inline zlib+b64.
# Every non-inline form must be echoed back by the worker: an old worker that ignored a recipe
# would run on zeros and report ok.
_STAGE_MIN_BYTES = int(os.environ.get("KBOX_STAGE_MIN_BYTES", str(1 << 20)))


# Real-data seeds this big ride staged: a 16 KB inline seed pushed an item past Modal's
# ~8 KiB spawn-arg limit onto its blob path (729-994 ms of modal_spawn vs 120-180 ms).
_SEED_STAGE_MIN_BYTES = int(os.environ.get("KBOX_SEED_STAGE_MIN_BYTES", "4096"))


# Cubins at or above this ride staged for the same reason (the iterate loop re-dispatches
# one cubin across trace/run/bench).
_CUBIN_STAGE_MIN_BYTES = int(os.environ.get("KBOX_CUBIN_STAGE_MIN_BYTES", "4096"))


# Inline readback above this rides the task-store volume: the result leg dies ~2 MiB on Modal.
_RETURN_INLINE_MAX = int(os.environ.get("KBOX_RETURN_INLINE_MAX_BYTES", str(1 << 20)))


# The wire cap mirrors the worker's _MAX_HEAD_BYTES; the full cap is floored at twice it, else
# head mode would stage nothing and silently lose data.
_HEAD_WIRE_MAX_BYTES = 4096

_HEAD_FULL_MAX_BYTES = max(int(os.environ.get("KSCOPE_HEAD_FULL_MAX_BYTES",
                                              str(32 << 20))),
                           2 * _HEAD_WIRE_MAX_BYTES)


# the capability a KernelBox server names its per-step params cap by (kernelbox mcp/tools/meta.py)
STEP_PARAMS_CAP = "max_plan_step_params"


# the l2_start every run item built inside l2_start_scope asks for
_L2_START_WIRE: "contextvars.ContextVar[Optional[str]]" = \
    contextvars.ContextVar("kscope_l2_start_wire", default=None)


@dataclasses.dataclass(frozen=True)
class WarmKernel:
    """The uninstrumented kernel whose normal run warms L2 under ``l2_start: warm`` for a
    capture that times an instrumented copy. ``n_params`` counts its own params
    (:func:`kernel_param_count`), which the copy's buffer follows."""
    cubin: bytes
    function: str
    launch: dict
    n_params: int


_L2_WARM_KERNEL: "contextvars.ContextVar[Optional[WarmKernel]]" = \
    contextvars.ContextVar("kscope_l2_warm_kernel", default=None)


@dataclasses.dataclass(frozen=True)
class PreLaunch:
    """A kernel launched right before an item's own, as plan step 0 on the same stream with
    no host wait (ktime's GPU-state kernel). It runs after the L2
    preparation, so it must not touch global memory but its record: a zero-seeded u32
    output of ``record_words`` words, the item's last output. The record output rides every
    item of such a dispatch, because a batch shares a worker session only when output specs
    match."""
    cubin: bytes
    function: str
    grid: tuple
    block: tuple
    params: tuple
    record_words: int

    def ident(self) -> tuple:
        """``(function, cubin sha256)`` as the worker's identity record lists it."""
        return (self.function, hashlib.sha256(bytes(self.cubin)).hexdigest())


@contextlib.contextmanager
def l2_start_scope(wire: Optional[str], *, warm_kernel: Optional[WarmKernel] = None):
    """Every run item built inside carries ``l2_start: wire`` (None sends no key, which also
    means ``none``). Under ``warm``, an item whose kernel is not ``warm_kernel`` warms with it,
    so the warm launch is the kernel's normal run, not the instrumented copy's."""
    token = _L2_START_WIRE.set(wire)
    wtoken = _L2_WARM_KERNEL.set(warm_kernel)
    try:
        yield
    finally:
        _L2_WARM_KERNEL.reset(wtoken)
        _L2_START_WIRE.reset(token)


def _hidden_row(a) -> bool:
    """A hidden ``[buffers]`` row (docs/LAUNCH_PLAN.md §1.7): an output, no kernel parameter."""
    return isinstance(a, dict) and a.get("kind") == "buffer" and bool(a.get("hidden"))


def kernel_param_count(args_spec) -> int:
    """Kernel parameters ``args_spec`` launches with: hidden rows excluded, a ``param_bytes``
    row counting every step param it expands into (docs/IMPORT_BINARY.md §8.6)."""
    return sum(sasspatch.param_bytes_rows(a)
               if isinstance(a, dict) and a.get("kind") == "param_bytes"
               else 1 for a in args_spec if not _hidden_row(a))


def l2_warm_kernel() -> Optional[WarmKernel]:
    """The kernel the items built now warm L2 with (:func:`l2_start_scope`)."""
    return _L2_WARM_KERNEL.get()


def l2_warm_record(wk: WarmKernel) -> dict:
    """What a capture's document says warmed L2: the uninstrumented kernel."""
    return {"by": "uninstrumented", "function": wk.function,
            "cubin_sha256": hashlib.sha256(bytes(wk.cubin)).hexdigest()}


def in_l2_start_scope(fn, wire: Optional[str]):
    """``fn`` run inside :func:`l2_start_scope`."""
    @functools.wraps(fn)
    def scoped(*args, **kwargs):
        with l2_start_scope(wire):
            return fn(*args, **kwargs)
    return scoped


def l2_start_wire() -> Optional[str]:
    """The ``l2_start`` the run items built now carry, for a caller shaping its own item."""
    return _L2_START_WIRE.get()


def l2_start_record(wire: Optional[str], *, echoed: bool) -> dict:
    """What a capture records about its L2 start: the echoed state, or ``unconfirmed`` plus
    the request when no result could be checked (a salvaged hang or fault)."""
    state = _me().l2_start_state(wire)
    if wire is None or echoed:
        return {"l2_start": state}
    return {"l2_start": "unconfirmed", "l2_start_requested": state}


def l2_start_request(asked: Optional[str], *, what: str = "the capture"
                     ) -> Tuple[str, Optional[str], Optional[str]]:
    """``(state, wire, note)`` for a capture's L2 start (ValueError for a bad ``asked``).
    The default, full-clean, is asked for only when the server advertises
    ``run_cubin_l2_start`` (an older server refuses the unknown key); otherwise the capture
    starts from ``none`` and the note says why. The result's echo is the check."""
    if asked is not None:
        state, _mode = resolve_l2({"l2_start": asked}, label="l2_start")
        return state, (None if state == "none" else asked), None
    clock = _me()._capability_reprobed.setdefault("run_cubin_l2_start", [float("-inf")])
    caps: dict = {}
    for _ in _me()._asks(clock):
        caps = _me()._caps_answer()[0]
        if caps.get("run_cubin_l2_start"):
            return "full-clean", "full-clean", None
    if not caps:
        return "none", None, None
    return "none", None, (
        f"{what} started from whatever L2 held (l2_start none): the KernelBox server predates "
        "l2_start, so the default, full-clean, was not asked for; redeploy the server, or ask "
        "for l2_start explicitly")


def _inline_only() -> bool:
    """kbox_client.inline_only, from what this process already knows inside abi.caps_from_cache (a
    dry run, the readback preview), so they never ask the KernelBox, nor start a refresh behind
    the answer. A price on a KernelBox that stages (:func:`assuming` UNKNOWN_CAPS, one way an
    undecided storage may go) sets a cached storeless answer aside, since the run reads the
    KernelBox's mode again and may find it staging (finding 2): only this
    process's own mode keeps everything inline there."""
    from . import abi
    if abi.caps_cache_only():
        if (_ASSUMED.get() or {}).get(kbox_client.STORELESS_KEY) is False:
            return _serve_mode.remote_keep_nothing()
        return kbox_client.inline_only(ask=False, refresh=False)
    return kbox_client.inline_only()


# What a dry run or the preview assumes of a KernelBox whose capabilities nothing has cached: the
# most capable one, which stages a buffer's rest behind a head return for the serve to fetch,
# brings a pack group past the inline threshold back through a volume return, and bounds returns
# on the GPU, so a price made from it is never below the run's. readback.readback_answer prices an
# undecided storage on it joined with the cache, whatever the cache holds, since the run reads the
# capabilities again (readback._shapes), and an "auto" past 1 MiB at the most of its outcomes; a
# head return keeps fewer values when the run ends, so it prices one without head returns too. It is
# not storeless (kbox_client.STORELESS_KEY), so such a price never takes a cached storeless answer
# over (_inline_only).
UNKNOWN_CAPS = {"run_cubin_return_head": True, "run_cubin_return_volume": True, "fetch_blob": True,
                "run_cubin_return_bounded": True, kbox_client.STORELESS_KEY: False}

# Capabilities a dry run's or the preview's price assumes beside the cached ones (:func:`assuming`).
_ASSUMED: contextvars.ContextVar = contextvars.ContextVar("mcp_exec._ASSUMED", default=None)


@contextlib.contextmanager
def assuming(caps: dict):
    """Price inside this block as on a KernelBox that advertises ``caps`` ({capability: True or
    False}) over what kbox_client has cached (or UNKNOWN_CAPS). It acts only inside
    abi.caps_from_cache, where readback.readback_answer prices each way an undecided "auto" may
    go; a run reads its KernelBox's own answer."""
    tok = _ASSUMED.set(dict(caps))
    try:
        yield
    finally:
        _ASSUMED.reset(tok)


# The return forms a ktime build's key names, set around the build (ktime.memo.building): an
# encoder that reads the worker during the build and is offered other forms notes it, so the build
# is not kept under that key, even when the worker offers the key's forms again by the time the
# build is stored.
_KEY_FORMS: contextvars.ContextVar = contextvars.ContextVar("ktime_key_forms", default=None)


@contextlib.contextmanager
def expecting_forms(forms: Optional[dict]):
    """Within the block, a :class:`SeedEncoder` that reads the worker and is offered return forms
    other than ``forms`` notes it (operation_budget.transient); None expects nothing."""
    token = _KEY_FORMS.set(forms)
    try:
        yield
    finally:
        _KEY_FORMS.reset(token)


def _probe_failed(exc) -> None:
    """Note a failed capability probe (operation_budget.transient): the forms the caller then
    counts with are not the worker's, so a build whose after-plan check counted them, or whose
    key named them (ktime.check.return_forms), is not kept in the ktime build memo."""
    from . import operation_budget
    operation_budget.transient(exc)


# The files rsi_core.mcp.discover reads in its config directory; it takes one it cannot read for
# one that is not there.
_DISCOVERED = ("config.json", "tokens.json", "url")


def _read_whole(path: str) -> bool:
    """Whether ``path`` is surely absent or reads whole (a JSON file parses). A file that cannot
    be read or even checked (a directory that lost its search permission) or a
    half-written config is neither, while a token file with no address in it is the
    first."""
    try:
        with open(path, "rb") as f:
            data = f.read()
    except (FileNotFoundError, NotADirectoryError):
        return True
    except OSError:
        return False
    if path.endswith(".json"):
        try:
            json.loads(data)
        except ValueError:
            return False
    return True


def _boundary() -> tuple:
    """Which KernelBox this process would ask: ``("at", url, agent)`` when a boundary resolves;
    ``("none",)`` when none is set up, by the resolver's own word (no address, the installer's
    placeholder) or because the process is offline, the same on every build; ``("doubt",)`` when
    the resolver failed for another reason (a token file or a registry it could not read), or
    said "no address" while a file discovery reads does not read whole, which discovery takes
    for one that is not there."""
    if _mcp.offline_reason() is not None:
        return ("none",)
    try:
        url, _token, agent = _mcp.resolve_boundary()
    except KboxMcpError as e:
        if getattr(e, "reason", None) not in _mcp.SETUP_REASONS:
            return ("doubt",)
        if _mcp.discovery_enabled() and not all(
                _read_whole(os.path.join(_mcp.config_dir(), name)) for name in _DISCOVERED):
            return ("doubt",)
        return ("none",)
    except Exception:                                   # noqa: BLE001 - unknown
        return ("doubt",)
    return ("at", url, agent)


def _seed_caps() -> dict:
    """The KernelBox's capabilities as the seed encoder and the readback read them. Inside
    abi.caps_from_cache (a dry run, the readback preview) they come from kbox_client's cache alone,
    and nothing is asked of the KernelBox; with none cached, UNKNOWN_CAPS stands in, and
    :func:`assuming` adds what a price assumes."""
    from . import abi
    cache_only = abi.caps_cache_only()
    capability_error = None
    before = _boundary()            # a boundary that failed or moved during the probe shows after
    try:
        caps = dict(kbox_client._caps_peek() or UNKNOWN_CAPS, **(_ASSUMED.get() or {})) \
            if cache_only else kbox_client.capabilities()
    except KboxMcpError as e:
        caps, capability_error = {}, e.to_payload()
        _probe_failed(e)
    except Exception as e:
        # an unanswered probe is no reason to refuse: inline forms work everywhere
        caps, capability_error = {}, None
        _probe_failed(e)
    if not caps and capability_error is None:
        # capabilities() returns {} on a failed probe; tell that apart from a healthy old
        # worker without a second probe
        p = kbox_client.cached_probe()
        if p is not None and not p.get("ok"):
            capability_error = p
        elif url_pending(os.environ.get("KBOX_MCP_URL")):
            # a fresh worker has no cached probe: the resolver says whether only the
            # installer's placeholder URL exists
            try:
                _mcp.resolve_boundary()
            except KboxMcpError as e:
                capability_error = e.to_payload()
            except Exception:       # another resolver failure says nothing of the boundary
                capability_error = None
        # What is noted, apart from what the caller is told: {} is the forms of a box with no
        # KernelBox set up (a status poll's cached error included), the same on every build, or
        # of a healthy old worker while this process holds {} as its answer. A boundary the
        # resolver could not read or that moved during the probe
        # is noted, and so is a configured one whose answer is not held: a probe that failed, or
        # one a concurrent forget or a move discarded.
        after = _boundary()
        if "doubt" in (before[0], after[0]) or before != after:
            _probe_failed(RuntimeError("the KernelBox boundary could not be read, or moved, "
                                       "during the capability probe"))
        elif after[0] == "at" and kbox_client.held_caps(after[1]) != {}:
            _probe_failed(RuntimeError(f"the worker's capabilities are not known (probe: {p})"))

    def listed(key: str) -> frozenset:
        v = caps.get(key)
        return frozenset(v) if isinstance(v, list) else frozenset()
    dig = caps.get("run_cubin_seed_digests")
    staging, fetching = bool(caps.get("stage_blob")), bool(caps.get("fetch_blob"))
    inline_only = _inline_only()
    if inline_only:
        # nothing goes through KernelBox's Volume: no staged file, volume return or head
        staging = fetching = False
    return {"capability_error": capability_error,
            # the one reading the forms below and the encoder's count take (SeedEncoder)
            "inline_only": inline_only,
            # digest algorithms the worker checks; an older one reads only sha256
            "digests": tuple(str(x) for x in dig) if isinstance(dig, list) else ("sha256",),
            "patterns": listed("run_cubin_seed_patterns"),
            # optional recipe keys ('fast', 'wrap'); without them such a fill is built here
            "tuning": listed("run_cubin_seed_tuning"),
            "file": bool(caps.get("run_cubin_seed_file")) and staging,
            # an {artifact} seed, which the worker binds from what put_artifact staged
            "artifact": bool(caps.get("run_cubin_seed_artifact")) and staging,
            "expected_file": bool(caps.get("run_cubin_expected_file")) and staging,
            "cubin_file": bool(caps.get("run_cubin_cubin_file")) and staging,
            "cubin_z64": bool(caps.get("run_cubin_cubin_z64")),
            "return_volume": bool(caps.get("run_cubin_return_volume")) and fetching,
            "return_head": bool(caps.get("run_cubin_return_head")) and fetching,
            "return_bounded": bool(caps.get("run_cubin_return_bounded")),
            # an older worker ignores tma_desc.offset, so offset maps are refused without it
            "tma_offset": caps.get("run_cubin_tma_offset") is True,
            # an older worker refuses role "probe"
            "probe_outputs": caps.get("run_cubin_probe_outputs") is True,
            # an older worker refuses per_gpu_readback as an unknown key
            "per_gpu": caps.get(PER_GPU_CAPABILITY) is True,
            # the cluster and L2 launch keys (launch_attrs.py)
            "launch_attrs": caps.get(_launch_attrs.CAPABILITY) is True,
            "smem_carveout": caps.get(_launch_attrs.CARVEOUT_CAPABILITY) is True}


# the capability saying the worker returns every GPU's copy of each output (per_gpu_readback)
PER_GPU_CAPABILITY = "run_cubin_per_gpu_readback"


# the capability saying the worker takes outputs[i].role "probe"
PROBE_CAPABILITY = "run_cubin_probe_outputs"


def cubin_wire(cubin_bytes: bytes, *, caps: Optional[dict] = None):
    """One cubin's wire form: a staged reference ``{"file", "sha256"}`` when the worker reads
    them and the cubin is big, else inline. Stage-behind: a cubin not yet staged rides inline
    this time while it uploads in the background, since a synchronous upload put 1-2 s inside
    every new-cubin run of an edit loop. A stale reference is re-staged by
    _dispatch_with_restage."""
    c = caps if caps is not None else _me()._seed_caps()
    if len(cubin_bytes) >= _CUBIN_STAGE_MIN_BYTES \
            and (c.get("cubin_file") or c.get("cubin_z64")):
        sha = hashlib.sha256(cubin_bytes).hexdigest()
        path = None
        if c.get("cubin_file"):
            try:
                path = kbox_client.stage_blob_behind(cubin_bytes, sha256=sha)
            except KboxMcpError:
                path = None
        if path is not None:
            return {"file": path, "sha256": sha}
        if c.get("cubin_z64"):
            # A fresh raw cubin crossed Modal's ~8 KiB spawn-arg limit onto its blob path
            # (662-710 ms of spawn vs 146-178 ms); compressed, real cubins land at 2-4.6 KB.
            return {"data_z64": _wire.encode_bytes(cubin_bytes, compressed=True),
                    "sha256": sha}
    return _wire.encode_bytes(cubin_bytes)


def stage_inline_cubins(item: dict) -> bool:
    """Upload every inline cubin of ``item`` and swap in its staged reference; False when
    there was none. For items that cannot carry a fresh cubin inline (an instrumented trace
    build ships twice and can pass the transport ceiling). KboxMcpError when refused."""
    staged, changed = {}, False
    cubins = item.get("cubins") or []
    for i, c in enumerate(cubins):
        if isinstance(c, str):
            raw = _wire.decode_bytes(c)
        elif isinstance(c, dict) and "data_z64" in c:
            raw = _wire.decode_bytes(c["data_z64"], encoding="zlib+b64")
        else:
            continue
        sha = hashlib.sha256(raw).hexdigest()
        if sha not in staged:
            try:
                staged[sha] = kbox_client.stage_blob(raw, sha256=sha)
            except KboxMcpError as e:
                raise KboxMcpError(e.stage, f"staging the cubin: {e}",
                                   hint=e.hint, detail=e.detail) from e
        cubins[i] = {"file": staged[sha], "sha256": sha}
        changed = True
    return changed


class SeedEncoder:
    """Per-item seed encoder: ``seed()`` returns ``(wire seed, expected echo)``; ``fit()``
    then promotes inline seeds to staged files until the item fits ``_MAX_ITEM_BYTES``, or
    calls ``refuse(text)``, which must raise."""

    def __init__(self, kernel_name: str, *, caps: Optional[dict] = None):
        self.kernel_name = kernel_name
        c = caps if caps is not None else _me()._seed_caps()
        self.patterns = c["patterns"]
        self.tuning = c.get("tuning", frozenset())
        self.digests = tuple(c.get("digests") or ("sha256",))
        self.files = c["file"]
        self.artifacts = c.get("artifact", False)
        self.expected_files = c.get("expected_file", False)
        self.return_volume = c.get("return_volume", False)
        self.return_head = c.get("return_head", False)
        self.return_bounded = c.get("return_bounded", False)
        # one reading of the mode for the forms and for the count that picks a pack group's
        # return (_spec_returns), so a mode that changes in between cannot count with forms the
        # comparison below did not see: the capability answer's own reading,
        # else (caps without it) one read now, which inside abi.caps_from_cache asks nothing
        self.inline_only = bool(c["inline_only"] if "inline_only" in c
                                else _inline_only())
        self.capability_error = c.get("capability_error")
        self.cubin_files = c.get("cubin_file", False)
        self.cubin_z64 = c.get("cubin_z64", False)
        self.tma_offset = c.get("tma_offset", False)
        self.probe_outputs = c.get("probe_outputs", False)
        self.per_gpu = c.get("per_gpu", False)
        self.launch_attrs = c.get("launch_attrs", False)
        self.smem_carveout = c.get("smem_carveout", False)
        self._inline: List[tuple] = []       # (output index, the bytes a staged file holds, sha)
        want = _KEY_FORMS.get()
        if caps is None and want is not None and self.return_forms() != want:
            _probe_failed(RuntimeError("the worker offered return forms other than the ones the "
                                       "build's key names"))

    def return_forms(self) -> dict:
        """The return forms this encoder may pick, which the dispatch count reads beside the
        arguments: the ktime build memo keys them (ktime.check.return_forms)."""
        return {"volume": bool(self.return_volume), "head": bool(self.return_head),
                "bounded": bool(self.return_bounded), "inline_only": self.inline_only}

    def expected(self, raw: bytes, *, atol: float, rtol: float) -> dict:
        """``outputs[].expected``: staged when big and the worker reads expected files, else
        inline. Never a recipe: expected arrays are real data."""
        if self.expected_files:
            sha = hashlib.sha256(raw).hexdigest()
            path = _staged_path(raw, sha)
            if path is not None:
                return {"file": path, "sha256": sha, "atol": atol, "rtol": rtol}
        return {"data_b64": _wire.encode_bytes(raw, compressed=True),
                "encoding": "zlib+b64", "atol": atol, "rtol": rtol}

    def return_block(self, rb_bytes: int, *,
                     full_bytes: Optional[int] = None,
                     selected_only: bool = False) -> dict:
        """``outputs[].return``: inline up to _RETURN_INLINE_MAX, the volume above it. With
        ``full_bytes`` and a small leading slice, the head form keeps the full bytes fetchable
        for about five minutes (docs/HEAD_READBACK.md).

        A volume return also names ``inline_up_to``, so the worker sends bytes inline once
        their zlib fits it and the item's inline wire cap, and writes the volume only past
        that. A default ktime capture's clock buffer is 1,048,608 bytes, 32 over the inline
        cap, so it went to the volume and cost a fetch_blob round trip of 1.0-1.4 s
        (RTX-PRO-6000, 10-20, n 4) for about 0.54 MB of zlib."""
        if rb_bytes <= 0:
            # no preview needs no bytes or digest; older workers ignore the hint
            return {"mode": "none", "hash": False}
        if selected_only:
            if not self.return_bounded:
                raise ValueError("selected-only readback requires a worker with "
                                 "run_cubin_return_bounded; update KernelBox")
            if self.return_volume and rb_bytes > _me()._RETURN_INLINE_MAX:
                return _promotable({"mode": "volume", "max_bytes": rb_bytes, "hash": False})
            return {"mode": "inline", "max_bytes": rb_bytes, "hash": False}
        if (self.return_head and full_bytes is not None and rb_bytes <= _HEAD_WIRE_MAX_BYTES):
            cap_full = min(full_bytes, _me()._HEAD_FULL_MAX_BYTES)
            if rb_bytes < cap_full:
                # head is worth it only when the worker stages more than the glimpse
                return {"mode": "head", "head_bytes": rb_bytes, "max_bytes": cap_full}
        if self.return_volume and rb_bytes > _me()._RETURN_INLINE_MAX:
            return _promotable({"mode": "volume", "max_bytes": rb_bytes})
        return {"mode": "inline", "max_bytes": rb_bytes}

    def seed(self, raw: bytes, *, out_index: int, recipe=None,
             head: Optional[bytes] = None) -> Tuple[dict, dict]:
        """``(wire, expect)`` of a buffer's initial bytes ``raw``. ``head``: raw's start, when
        only zeros follow it; a staged file then holds just the head, since the worker zero-fills
        a buffer past its file (kernelbox _seed_raw_bytes), so a guard in front of a
        zero-filled record (ktime runner.GUARD_FILL) never uploads the record's zeros."""
        if raw.count(0) == len(raw):
            return {"fill": "zeros"}, {"source": "zeros"}
        # The recipe rides only where the worker rebuilds the pattern with every tuning key and
        # shares a digest algorithm; otherwise the bytes ship.
        alg = _dg.preferred(self.digests)
        if isinstance(recipe, SeedRow):
            understood, recipe = recipe.understood, recipe.recipe()
        else:
            understood = (recipe is not None and alg is not None
                          and _recipe_understood(self, recipe, recipe.get("pattern")))
        if recipe is not None and alg is not None and understood:
            got = _dg.of_bytes(raw, alg)
            wire = dict(recipe)
            wire.update(_dg.recipe_wire(got))
            return wire, _pattern_expect(got)
        blob = raw if head is None else head
        sha = hashlib.sha256(blob).hexdigest()
        path = _staged_path(blob, sha) if self.files else None
        if head is not None:
            # staged, the buffer rides as its head alone; inline, as the whole of it. Which one
            # depends on what this worker has staged, so a restart does not hand this send over.
            kbox_client.process_shaped()
        if path is not None:
            return {"file": path, "sha256": sha}, {"source": "file", "sha256": sha}
        self._inline.append((out_index, blob, sha))
        return ({"data_b64": _wire.encode_bytes(raw, compressed=True),
                 "encoding": "zlib+b64"}, {"source": "inline"})

    def cubin(self, cubin_bytes: bytes):
        """``item["cubins"][i]`` (:func:`cubin_wire` with this probe's capability)."""
        return _me().cubin_wire(cubin_bytes,
                          caps={"cubin_file": self.cubin_files,
                                "cubin_z64": self.cubin_z64})

    def _file(self, raw: bytes, sha: str) -> Tuple[dict, dict]:
        path = kbox_client.stage_blob(raw, sha256=sha)
        return ({"file": path, "sha256": sha}, {"source": "file", "sha256": sha})

    def fit(self, item: dict, outputs: List[dict], expects: List[dict], refuse) -> int:
        """Final encoded size; promoted seeds rewrite ``outputs`` / ``expects`` in place."""
        cap = _me().max_item_bytes()
        size = len(json.dumps(item, separators=(",", ":")))
        if size <= cap:
            return size
        if self.files and self._inline:
            # largest first: each promotion buys the most room per upload
            for oi, raw, sha in sorted(self._inline, key=lambda t: -len(t[1])):
                wire, exp = self._file(raw, sha)
                outputs[oi]["seed"] = wire
                # a promoted sm_side map still names its chip on the output, so its expect does too
                on = expects[oi].get("measured_on") if isinstance(expects[oi], dict) else None
                expects[oi] = dict(exp, measured_on=on) if on else exp
                size = len(json.dumps(item, separators=(",", ":")))
                if size <= cap:
                    self._inline = []
                    return size
            self._inline = []
        if self.cubin_files and stage_inline_cubins(item):
            size = len(json.dumps(item, separators=(",", ":")))
            if size <= cap:
                return size
        if _inline_only():
            # nothing can be staged here, whatever the probe said
            refuse(f"encoded run item is {size} bytes, over this server's {cap}-byte item cap; "
                   "nothing is staged on this KernelBox, so every seed and the cubin ride inline "
                   "— shrink the buffer counts (the plan's n) or use 'zero' fills")
        if self.capability_error and not self.files:
            # the probe never answered, so nothing could be staged: that is the cause
            p = self.capability_error
            refuse(str(p.get("error") or "the KernelBox capability probe failed")
                   + (f" ({p['hint']})" if p.get("hint") else "")
                   + f". With no capabilities read, no seed could be staged and the run item "
                   f"(~{size // 1024} KiB) went over the MCP transport ceiling: fix the above")
        worst = sorted(
            ((len(o["seed"].get("data_b64", "")), i)
             for i, o in enumerate(outputs) if isinstance(o.get("seed"), dict)),
            reverse=True)[:3]
        cub = sum(len(c) if isinstance(c, str) else
                  len(json.dumps(c)) for c in item.get("cubins") or []) // 1024
        refuse(f"encoded run item is ~{size // 1024} KiB — over the {_me()._MAX_ITEM_BYTES // 1024} "
               f"KiB MCP transport ceiling. Cubin {cub} KiB; largest inline seeds: "
               + ", ".join(f"output[{i}]≈{b // 1024}KiB" for b, i in worst)
               + (" — shrink the buffer counts (the plan's n) or use 'zero' fills" if not self.files
                  else " — the seeds were already staged; the cubin itself is over budget"))
        raise AssertionError("refuse() must raise")   # pragma: no cover


def _staged_path(raw: bytes, sha: str) -> Optional[str]:
    """``raw``'s staged copy: uploaded now when too big to ride inline at all, else staged
    behind as in cubin_wire (None while that upload runs: this time it rides inline)."""
    if len(raw) >= _me()._STAGE_MIN_BYTES:
        return kbox_client.stage_blob(raw, sha256=sha)
    if len(raw) >= _me()._SEED_STAGE_MIN_BYTES:
        return kbox_client.stage_blob_behind(raw, sha256=sha)
    return None


def seed_preflight(args_spec: List[dict], caps: Optional[dict] = None, *,
                   input_transform: Optional[dict] = None,
                   names: Optional[list] = None) -> Optional[str]:
    """Preview the seed budget of a run, refusal text or None."""
    token = _ARG_NAMES.set(list(names) if names else None)
    try:
        return _expansion_refusal(args_spec, caps, input_transform is not None)
    finally:
        _ARG_NAMES.reset(token)


def _expansion_refusal(args_spec, caps, transformed: bool):
    known = caps
    if known is None:
        known = _me()._seed_caps() if _me()._caps_answer()[0] else None
    enc = (SimpleNamespace(patterns=known["patterns"], tuning=known["tuning"])
           if known is not None else None)
    plan = _me().compile_seeds(args_spec, enc, transformed=transformed)
    why = plan.refusal()
    if why is not None and caps is None and not transformed \
            and plan.unbuilt and _me()._caps_reask_due():
        # The cached capability answer may be a day old: ask once more without wiping the shared
        # cache (a forget made concurrent callers trust every recipe); no answer keeps the refusal.
        _me()._CAPS_REASK_AT[0] = time.monotonic()
        try:
            raw = kbox_client._fresh_caps()
        except Exception:
            raw = None
        if not isinstance(raw, dict) or not raw:
            return (why + " (the boundary was asked again for its "
                          "capabilities and did not answer, so this rests on its last answer)")
        fenc = SimpleNamespace(
            patterns=frozenset(raw.get("run_cubin_seed_patterns") or ()),
            tuning=frozenset(raw.get("run_cubin_seed_tuning") or ()))
        why = _me().compile_seeds(args_spec, fenc, transformed=transformed).refusal()
    return why


def _expected_of(expected, pi: int, a: dict):
    """A buffer's expected bytes: from the ``expected`` map, or inline on the row."""
    ex = (expected or {}).get(pi)
    if ex is None and isinstance(a.get("expected"), dict) \
            and a["expected"].get("bytes") is not None:
        ex = a["expected"]
    return ex


def _cap_missing(enc, cap: str) -> Optional[str]:
    """None when the server advertises ``cap`` (asked once more), else why not ("" unknown)."""
    ok, why = _me().capability_supported(cap)
    if ok:
        return None
    if why is None and enc.capability_error:
        why = enc.capability_error.get("error")
    return why or ""


# the capability a KernelBox server takes exec_side "any", exec_sm_count and exec_coschedule by
# (kernelbox mcp/tools/meta.py); an older server refuses them only as unknown or malformed keys
EXEC_SPLIT_CAP = "run_cubin_exec_split"
# ... and a thread-block cluster under exec_side, which an older server's worker refuses
EXEC_CLUSTER_CAP = "run_cubin_exec_side_cluster"


def _exec_split_refusal(enc, side: dict) -> Optional[str]:
    """Why the selected server cannot take the plan's [exec] side = "any", sm_count or
    coschedule, or None (also when [exec] asks for none of them)."""
    asked = (['side = "any"'] if side["side"] == "any" else []) + [
        k for k in ("sm_count", "coschedule") if side.get(k)]
    if not asked:
        return None
    why = _cap_missing(enc, EXEC_SPLIT_CAP)
    if why is None:
        return None
    return (f"the plan's [exec] asks for {' and '.join(asked)}, and the KernelBox server does not "
            f"advertise {EXEC_SPLIT_CAP}{f' ({why})' if why else ''} (exec_split_unsupported)")


def _wire_params(args_spec: List[dict], out_index: dict, refuse) -> List[dict]:
    """The kernel's step params, in order; a hidden [buffers] row is an output with none."""
    params = []
    for pi, a in enumerate(args_spec):
        if _hidden_row(a):
            continue
        if a["kind"] == "param_bytes":
            # an imported kernel's captured parameter buffer (docs/IMPORT_BINARY.md §8.6)
            try:
                params.extend(expand_param_bytes(a, out_index))
            except ValueError as e:
                refuse(f"param_bytes: {e}", stage="param-bytes")
        elif a["kind"] == "tensor_map":
            # the worker encodes the CUtensorMap at the buffer's address plus the map's
            # offset; a packed member's offset joins it
            gi, member_off = out_slot(out_index[a["buffer"]])
            params.append(tensormap.wire(a["tensor_map"], "output", gi, base_offset=member_off))
        elif a["kind"] == "buffer":
            params.append(output_ptr(out_index[pi], int(a.get("ptr_offset", 0))))
        elif a.get("gpu_id") or a.get("num_gpu"):
            params.append({"gpu_id" if a.get("gpu_id") else "num_gpu": _SCALAR_NP[a["ctype"]]})
        else:
            # through the ctype first (c_int32 wraps, c_float rounds) so every backend
            # launches identical scalar bits
            cname, pycast = sasspatch._ELEM_CTYPES[a["ctype"]]
            cval = getattr(C, cname)(pycast(a["value"])).value
            params.append({"scalar": _SCALAR_NP[a["ctype"]], "value": cval})
    return params


def _per_gpu_ask(enc, args_spec: list, ctx: dict, plan: dict, n_outputs: int) -> dict:
    """KernelBox's ``per_gpu_readback`` object: one return per output, sized to the bytes its
    buffers' copies keep (a pack group to its farthest member end), and the outputs read
    before the launch, those whose every buffer is an input. An output no buffer maps to (a
    pre-launch record) brings no copy home."""
    ends: dict = {}
    members: dict = {}
    for pi in ctx["buf_params"]:
        a = args_spec[pi]
        oi, off = out_slot(ctx["out_index"][pi])
        n = int(plan["elems"].get(pi, 0)) * ELEM_BYTES[a["elem"]]
        if n > 0:
            ends[oi] = max(ends.get(oi, 0), off + n)
        members.setdefault(oi, []).append(pi)
    before = set(plan.get("before") or ())
    returns = [None] * n_outputs
    for oi, end in ends.items():
        # inline, or a plain volume past the inline cap (fit_inline_promotions sees only
        # outputs[], so a copy takes no inline_up_to)
        rb = enc.return_block(end)
        returns[oi] = {"mode": rb["mode"], "max_bytes": rb["max_bytes"]}
    first = sorted(oi for oi, pis in members.items() if oi in ends and all(p in before for p in pis))
    return {"returns": returns, "before_launch": first}


def build_run_item(cubin_bytes: bytes, kernel_name: str, launch: dict,
                   args_spec: List[dict],
                   *, eval_timeout_s: float = _DEFAULT_EVAL_TIMEOUT_S,
                   watchdog_cap_s: float = BOUNDARY_WATCHDOG_CAP_S,
                   benchmark: Optional[dict] = None,
                   input_transform: Optional[dict] = None,
                   expected: Optional[dict] = None,
                   sanitizer: Optional[dict] = None,
                   readback_storage: str = "full",
                   stage_rest: bool = True,
                   share_identical_cubins: bool = False,
                   salvage: Optional[dict] = None,
                   pre_launch: Optional[PreLaunch] = None,
                   pre_launch_step: bool = False,
                   inline_cubins: bool = False,
                   per_gpu: Optional[dict] = None
                   ) -> Tuple[dict, dict]:
    """Validate (sasspatch's validators) and shape one run_cubin item -> ``(item, ctx)``;
    ``ctx`` carries what the readback needs. A validator refusal raises :class:`_SpecError`.

    ``launch``: ``{grid, block, shmem?, cooperative?}``; ``cooperative`` goes on the wire only
    when asked and the result must echo it. ``pre_launch`` adds its zero-seeded record as the
    last output; with ``pre_launch_step`` its kernel also runs as plan step 0. ``salvage``:
    ``{"params", "snapshots", "interval_s", "on_error"?}`` (kbox_help("salvage")) reads the
    named buffers of a hung (or, with on_error, faulted) launch. ``expected``: ``{param:
    {"bytes", "atol", "rtol"}}`` compared by the worker over the whole buffer. ``sanitizer``:
    ``{"tool": ...}`` (docs/SANITIZE.md); ctx records the ask so an ignored key cannot pass
    as clean. ``input_transform`` fake-quantizes float seed bytes here, since every sassrun
    buffer is an output and the worker's transform only reaches inputs; a transform that
    touches nothing refuses.

    Pack groups: buffers with ``pack: {group, offset, bytes}`` share one uint8 output, member
    seeds composed at their offsets, params ``{"ptr": "output", "idx": g, "offset": off}``
    (offset omitted at 0, so an unpacked item keeps the old wire form).

    ``stage_rest`` False (the page's Off, serve/run/readback.py:stages_rest) gives no buffer the
    head form, so the worker stages no rest of any buffer: each comes back inline with the same
    bytes and whole-buffer digest a head return carries, and nothing is left to fetch.

    ``per_gpu`` (a multi-GPU launch only; serve/run/readback.py:per_gpu_copy_plan's ``{"elems":
    {param: elements}, "before": [params]}``) asks the worker for every GPU's copy of each
    output beside GPU zero's (KernelBox's ``per_gpu_readback``), each sized by its own
    elements whatever GPU zero's return, and read before the launch when every buffer in it is
    named in ``before``. The result must carry them, and :class:`mcp_result._ResultReader`
    reads them into ``RunResult.per_gpu``."""
    lv = _validate_run_request(kernel_name, launch, args_spec)
    # before any seed is compiled or staged
    _pre_capability(kernel_name, benchmark)
    grid, _block, _shmem, cooperative = lv
    grid_expr = launch.get("grid_expr")
    canon = _normalized_transform(kernel_name, input_transform)
    try:
        enc = _me().SeedEncoder(kernel_name)
    except KboxMcpError as e:
        raise _refused(kernel_name, f"seed encoding: {e}", stage=e.stage, hint=e.hint) from None
    cluster = launch.get("cluster") if launch.get("exec") is not None else None
    why = _cap_missing(enc, EXEC_CLUSTER_CAP) if cluster is not None else None
    if why is not None:
        raise _refused(kernel_name, "the plan's [exec] with a thread-block cluster needs a KernelBox "
                       "server whose worker checks that the cluster fits the domain's SMs "
                       f"(capabilities.{EXEC_CLUSTER_CAP}), and this one does not advertise it"
                       f"{f' ({why})' if why else ''} (exec_cluster)", stage="exec-side",
                       hint="redeploy the KernelBox MCP server, or take [exec] or cluster out of the plan")
    # The expansion cap, per buffer and summed, before any seed is built; this worker's own
    # patterns decide what rides bytes-free, and a transform makes a recipe's sha count too.
    seeds = _me().compile_seeds(args_spec, enc, transformed=canon is not None)
    why = seeds.refusal()
    if why is not None:
        raise _refused(kernel_name, why, stage="seed-expand")
    total_buffer_bytes = _buffer_bytes(args_spec)
    selected_only = _readback_selected(kernel_name, enc, readback_storage, total_buffer_bytes)
    args_spec, span_pi = _span_param(kernel_name, benchmark, args_spec)
    outs = _RunOutputs(kernel_name, args_spec, enc, seeds, canon, expected, selected_only,
                       stage_rest)
    outs.build()
    if span_pi is not None:
        # a numeric grid says its CTAs, so KernelBox counts them and the echo must match; a
        # grid of num_sms leaves the count to the server
        benchmark = dict(benchmark, span={"output": _span_output(outs, span_pi),
                                          **({} if grid_expr else {"ctas": math.prod(grid)})})
    params = _wire_params(args_spec, outs.out_index, outs.refuse)
    offset_maps = [i for i, p in enumerate(params) if tensormap.wire_offset(p)]
    why = offset_maps_refusal(enc, len(offset_maps))
    if why is not None:
        raise _refused(kernel_name, why, stage="capability",
                       hint="redeploy the KernelBox MCP server, or give each map a buffer of its own")
    dispatch_bytes, cluster_info = _me()._cluster_dispatch(cubin_bytes, kernel_name, launch, grid)
    raws = [dispatch_bytes]         # every cubin the item ships, in order, for inline_cubins
    item = _launch_item(enc.cubin(dispatch_bytes), kernel_name, lv, grid_expr, params, outs,
                        eval_timeout_s=eval_timeout_s, watchdog_cap_s=watchdog_cap_s,
                        benchmark=benchmark, share_identical_cubins=share_identical_cubins)
    pre_ident = None
    if (benchmark or {}).get("pre") is not None:
        symbol = benchmark["pre"].get("symbol")
        benchmark = item["benchmark"] = _pre_steps(item, raws, enc, dispatch_bytes, lv,
                                                   grid_expr, params, benchmark, outs.refuse)
        # the worker lists the pre-phase's function among the session's kernels, after the plan's
        pre_ident = (symbol, sha256_bytes(dispatch_bytes))
    l2_wire = _L2_START_WIRE.get()
    l2_warm = warm_ident = None
    if l2_wire is not None:
        # the result must echo it; a server predating the key refuses it by name
        item["l2_start"] = l2_wire
        if _me().l2_start_state(l2_wire) == "warm":
            l2_warm, warm_ident = _warm_l2(item, raws, enc, cubin_bytes, kernel_name, args_spec,
                                           lv, grid_expr, params, outs.refuse)
    pre_ctx = (_add_pre_launch(item, raws, outs, pre_launch, pre_launch_step)
               if pre_launch is not None else None)
    if sanitizer is not None:
        # Additive: an older server drops the key, and the result reader turns the missing
        # echo into a refusal instead of a silent "clean".
        item["sanitizer"] = dict(sanitizer)
    salvage_params = _add_salvage(item, outs, salvage) if salvage is not None else None
    # Requests pass to >= 2.3 MB (the ~2 MiB 401 is the result leg), so 1900 KiB is conservative.
    try:
        approx = enc.fit(item, outs.outputs, outs.seed_expects, outs.refuse)
    except KboxMcpError as e:
        outs.refuse(f"staging a seed: {e}" if "staging the cubin" not in str(e)
                    else str(e), stage=e.stage, hint=e.hint)
    # Attach after fit: staging may replace a seed's wire form. The base fill digest
    # still identifies that fill, and the worker separately echoes the post-fill edits.
    for pi, a in enumerate(args_spec):
        if "nonfinite" not in a:
            continue
        oi = outs.out_index.get(pi)
        if not isinstance(oi, int):
            outs.refuse("NaN and Inf injection needs an unpacked float input", stage="seed-layout")
        outs.outputs[oi]["seed"] = dict(outs.outputs[oi]["seed"], nonfinite=a["nonfinite"])
        outs.seed_expects[oi] = dict(outs.seed_expects[oi], nonfinite=a["nonfinite"],
                                    nonfinite_elements=a["count"])
    stages.note(item_bytes=approx)
    arch = cubin_sm_arch(cubin_bytes)
    _refuse_for_silicon(kernel_name, args_spec, arch, outs.placed_req)
    ps_req = _page_side.request(
        outs.ps_rows, form="run",
        absolute=_page_side.needs_absolute(args_spec, placed=bool(outs.placed_req)))
    ctx = {"buf_params": outs.buf_params, "out_index": outs.out_index,
           "readback_storage": "selected" if selected_only else "full",
           "total_buffer_bytes": total_buffer_bytes,
           "n_outputs": len(outs.outputs),
           "seed_expects": outs.seed_expects, "benchmark_requested": benchmark,
           "l2_start": l2_wire,
           # the pre-phase's kernel (bench.pre), which the identity record lists next
           "pre_kernel": pre_ident,
           # what the warm launch ran; the identity record then lists it
           "l2_warm": l2_warm, "warm_kernel": warm_ident,
           # the pre-launch record, and its kernel when it ran
           "pre_launch": pre_ctx,
           "cooperative": bool(cooperative),
           "gpu_count": launch.get("gpu_count", 1),
           # maps sent at a nonzero offset: the result must echo the count
           "tma_offset_maps": len(offset_maps),
           "sanitizer": dict(sanitizer) if sanitizer else None,
           "salvage_params": salvage_params,
           "placed_req": dict(outs.placed_req),
           "page_side": ps_req,
           "launch": dict(_launch_record(lv, grid_expr, launch.get("cluster"), launch.get("gpu_count", 1),
                                         launch.get("exec")),
                          **({"launch_attrs": launch["launch_attrs"]} if launch.get("launch_attrs") else {})),
           # the bytes the worker loads (the cluster-injected cubin when one was given)
           "cubin_sha256": sha256_bytes(dispatch_bytes),
           # the artifact's own cubin: the run's identity
           "source_cubin_sha256": sha256_bytes(cubin_bytes),
           "cluster_injected": (dict(cluster_info) if cluster_info
                                else None),
           "input_transform": outs.transform_provenance()}
    from .plan_eval import resolve_gpu_count
    ctx["gpu_count"] = resolve_gpu_count(launch, implied=any(
        a.get("gpu_id") or a.get("num_gpu") for a in args_spec))
    if ctx["gpu_count"] != 1 or "gpu_count" in launch:
        item["plan"]["gpu_count"] = ctx["gpu_count"]
    if "multi_gpu" in launch:
        item["plan"]["multi_gpu"] = launch["multi_gpu"]
    side = launch.get("exec")
    if side is not None:
        # the plan's [exec]: the worker runs on that locality domain's SMs, and the result must say so
        if ctx["gpu_count"] != 1:
            raise _refused(kernel_name, "the plan's [exec] runs on one GPU's locality domain, so it cannot "
                           "go with gpu_count or multi_gpu", stage="exec-side")
        why = _exec_split_refusal(enc, side)
        if why is not None:
            raise _refused(kernel_name, why, stage="exec-side",
                           hint="redeploy the KernelBox MCP server, or take side = \"any\", sm_count "
                                "and coschedule out of [exec]")
        item["exec_side"] = side["side"]
        if side.get("supplemental"):
            item["exec_supplemental"] = True
        item.update({f"exec_{k}": side[k] for k in ("sm_count", "coschedule") if side.get(k)})
        # a grid of num_sms was sized on the host from a count the worker's split must grant
        mult = gridsym.parse_token(grid_expr) if grid_expr else None
        host = grid[0] // mult if mult else None
        ctx["exec_side"] = {"domain": side["side"], "supplemental": bool(side.get("supplemental")),
                            **{k: side[k] for k in ("sm_count", "coschedule") if side.get(k)},
                            **({"cluster": list(cluster)} if cluster is not None else {}),
                            **({"host_sm_count": host} if host else {})}
    if per_gpu:
        if ctx["gpu_count"] == 1:
            raise _refused(kernel_name, "every GPU's buffers were asked for, but this launch "
                           "runs on one GPU: per-GPU copies need a plan with gpu_count above 1 "
                           "(or multi_gpu = true)", stage="per-gpu")
        if not enc.per_gpu:
            raise _refused(kernel_name, "this KernelBox server cannot return every GPU's "
                           f"buffers (its capabilities lack {PER_GPU_CAPABILITY}): redeploy it, "
                           "or untick \"Save every GPU's inputs and outputs\" (h5_every_gpu) "
                           "to save GPU 0's only",
                           stage="per-gpu")
        item["per_gpu_readback"] = _per_gpu_ask(enc, args_spec, ctx, per_gpu,
                                                len(item["outputs"]))
        ctx["per_gpu_rb"] = {pi: int(per_gpu["elems"].get(pi, 0)) for pi in ctx["buf_params"]}
    if launch.get("launch_attrs"):
        if why := _launch_attrs.capability_refusal(launch["launch_attrs"], enc):
            raise _refused(kernel_name, why[1], stage="capability", code=why[0])
        try:
            item["launch_attrs"] = ctx["launch_attrs"] = _launch_attrs.item_attrs(
                launch["launch_attrs"], _launch_attrs.args_slot(args_spec, outs.out_index))
        except ValueError as e:
            raise _refused(kernel_name, str(e), stage="launch-attrs", code="l2_window_param") from None
    if inline_cubins:
        item["cubins"] = [_wire.encode_bytes(raw) for raw in raws]
    return item, ctx


class _SpecError(Exception):
    """A sasspatch-validator refusal (shared semantics, no backend tag)."""


def _refused(kernel_name: str, reason: str, **detail) -> _SpecError:
    """A request refusal as every runner words it (``backend`` first in its detail)."""
    return _SpecError(_run_refuse(kernel_name, reason, backend="kernelbox-mcp", **detail))


def _validate_run_request(kernel_name: str, launch: dict, args_spec: List[dict]) -> tuple:
    """sasspatch's spec and launch validators, then what only this runner refuses ->
    ``(grid, block, shmem, cooperative)``."""
    err = sasspatch._validate_args_spec(args_spec, kernel_name)
    if err is not None:
        raise _SpecError(err)
    qerr = quant_spec_refusal(args_spec)
    if qerr is not None:
        # refused before any staging, or a recipe with a carried sha ships unexpanded
        raise _refused(kernel_name, qerr, stage="seed-layout")
    lv, err = sasspatch._validate_launch(launch, kernel_name)
    if err is not None:
        raise _SpecError(err)
    if lv[3] and any(isinstance(a, dict) and a.get("kind") == "param_bytes" for a in args_spec):
        # the driver refuses the param-buffer ABI for cooperative kernels, and the
        # kernelParams path holds 64 params
        raise _refused(kernel_name, "a cooperative launch cannot replay a captured parameter "
                       "buffer: the driver refuses the param-buffer ABI for cooperative kernels "
                       "(cooperative_param_bytes)", stage="request")
    return lv


def _normalized_transform(kernel_name: str, input_transform: Optional[dict]) -> Optional[dict]:
    if input_transform is None:
        return None
    try:
        return xform.normalize(input_transform, label=f"{kernel_name}.input_transform")
    except xform.TransformRefusal as e:
        raise _refused(kernel_name, str(e), stage=e.stage, hint=e.hint) from None


def _buffer_bytes(args_spec) -> int:
    """A spec's physical buffer bytes, previews off included: a pack group once, at its
    stated size with its gaps."""
    bufs = [a for a in args_spec if isinstance(a, dict) and a.get("kind") == "buffer"]
    groups = {a["pack"]["group"]: int(a["pack"]["bytes"])
              for a in bufs if isinstance(a.get("pack"), dict)}
    return sum(groups.values()) + sum(int(a["count"]) * ELEM_BYTES[a["elem"]]
                                      for a in bufs if not isinstance(a.get("pack"), dict))


# ``auto`` storage keeps whole buffers while they total under this many bytes
AUTO_WHOLE_BYTES = 1 << 20

#: the KernelBox capability for a return sliced on the GPU (``return: {hash: false, max_bytes}``)
RETURN_BOUNDED_CAP = "run_cubin_return_bounded"


def _selects(readback_storage: str, buffer_bytes: int) -> bool:
    """Does ``readback_storage`` keep only the selected bytes? ``auto`` does from
    AUTO_WHOLE_BYTES of buffers up, on a server that bounds returns (:func:`auto_whole_reason`
    turns "auto" into "full" where it does not)."""
    return readback_storage == "selected" or (readback_storage == "auto"
                                              and buffer_bytes >= AUTO_WHOLE_BYTES)


def auto_whole_reason(*, compare: bool = False, cache_only: bool = False) -> Optional[str]:
    """Why readback_storage "auto" reads every buffer back whole on this KernelBox, whatever its
    size, or None when "auto" may select. It selects only where bounded returns are known to
    work, so a server that does not advertise run_cubin_return_bounded (an older or
    bring-your-own one) or a capability probe that went unanswered reads whole, as every run did
    before "auto" was the default. A compare reads whole too on a server that cannot compare
    whole buffers on the GPU (run_cubin_reference_compare), so whole-buffer digests still decide
    its equality. The hint a dry run or the preview gives (``cache_only``, or code inside
    abi.caps_from_cache; readback.resolve_storage) reads kbox_client's cached capabilities alone,
    as :func:`phased_timing_capable` peeks, so it never asks the KernelBox, not even again for a
    cached "no" as a run does."""
    from . import abi
    peek = kbox_client._caps_peek() if cache_only or abi.caps_cache_only() else None
    if peek is None:
        c = _me()._seed_caps()
        bounded, unanswered = c.get("return_bounded"), c.get("capability_error")
    else:
        bounded, unanswered = peek.get(RETURN_BOUNDED_CAP), None
    if not bounded:
        if unanswered:
            return ("the KernelBox capability probe went unanswered, so returns bounded on the "
                    "GPU are not known to work")
        return (f"this KernelBox does not advertise {RETURN_BOUNDED_CAP} (an older or "
                "bring-your-own server), so it reads every buffer back whole")
    if compare and not (peek.get(REFERENCE_COMPARE_CAP) is True if peek is not None
                        else _me().capability_supported(REFERENCE_COMPARE_CAP)[0]):
        return (f"this KernelBox cannot compare whole buffers on the GPU (no "
                f"{REFERENCE_COMPARE_CAP}), so whole-buffer digests decide the compare")
    return None


def caps_cached() -> bool:
    """Whether kbox_client holds this KernelBox's capabilities (memory or disk), the last answer a
    dry run's or the preview's hint for "auto" reads (readback.resolve_storage). It never asks."""
    return bool(kbox_client._caps_peek())


def _readback_selected(kernel_name: str, enc, readback_storage: str, buffer_bytes: int) -> bool:
    """Whether the run keeps only the selected bytes. "auto" selects only on a bounded-return
    worker and otherwise keeps every buffer whole; an explicit "selected" there refuses."""
    if readback_storage not in ("auto", "selected", "full"):
        raise _refused(kernel_name, "readback_storage must be 'auto', 'selected' or 'full'",
                       stage="readback")
    selected_only = _selects(readback_storage, buffer_bytes)
    if selected_only and not enc.return_bounded:
        if readback_storage == "auto":
            return False
        if enc.capability_error:
            p = enc.capability_error
            raise _refused(kernel_name, p.get("error", "KernelBox capability probe failed"),
                           stage=p.get("stage", "mcp-connect"), hint=p.get("hint"))
        raise _refused(kernel_name, "readback_storage \"selected\" needs a KernelBox whose worker "
                       f"slices returns on the GPU ({RETURN_BOUNDED_CAP}), and this server does "
                       "not advertise it (an older or bring-your-own KernelBox)", stage="readback",
                       hint="send readback_storage \"full\", or \"auto\", which keeps every "
                            "buffer whole on this server; or redeploy KernelBox")
    return selected_only


class _RunOutputs:
    """The item's outputs, one per buffer (one per pack group), and the bookkeeping the
    readback and the echo checks need. Every sassrun buffer is an output: seeded with exact
    bytes (or a recipe the worker rebuilds and echoes), and read back as asked."""

    def __init__(self, kernel_name: str, args_spec: List[dict], enc, seeds, canon,
                 expected: Optional[dict], selected_only: bool, stage_rest: bool = True):
        self.kernel, self.spec, self.enc, self.seeds = kernel_name, args_spec, enc, seeds
        self.canon, self.expected, self.selected_only = canon, expected, selected_only
        self.stage_rest = stage_rest
        self.packed_of, self.group_members, self.group_bytes = seeds.pack_layout
        self.buf_params = [pi for pi, a in enumerate(args_spec) if a["kind"] == "buffer"]
        self.outputs: List[dict] = []
        self.seed_expects: List[dict] = []
        self.out_index: dict = {}    # pi -> output index, or (output index, byte offset) packed
        self.group_out: Dict[str, int] = {}
        self.placed_req: Dict[int, str] = {}    # output index -> requested place
        self.ps_rows: List[dict] = []           # page_side / side_hash tables
        self.xf_params: List[int] = []          # buffers the input transform changed
        self.xf_skipped: List[int] = []

    def refuse(self, text: str, **detail):
        raise _refused(self.kernel, text, **detail)

    def build(self) -> None:
        for pi in self.buf_params:
            a = self.spec[pi]
            if pi in self.packed_of:
                self._pack_member(pi, a)
            elif _page_side.is_table(a):
                self._table(pi, a)
            else:
                self._plain(pi, a)
        for r in self.ps_rows:
            # the target as the worker names it: its (unpacked) output index
            if r["fill"] == _page_side.PAGE_SIDE:
                r["target"] = self.out_index[r["target"]]
                self.outputs[r["out"]]["seed"] = _page_side.run_seed(r["fill"], r["target"])
        self._assign_roles()
        self._check_transform()


    def _member_seed(self, pi: int) -> bytes:
        """Seed bytes with the input transform applied (packed and unpacked alike)."""
        a = self.spec[pi]
        try:
            seed = _me()._seed_bytes(a, pi)
        except ValueError as e:
            # a quantized layout that does not match its count, or an ungeneratable fill
            raise _refused(self.kernel, f"param {pi}: {e}", stage="seed-expand") from None
        if self.canon is not None:
            try:
                seed, applied = xform.apply_to_bytes(
                    seed, elem=a["elem"], count=a["count"], canon=self.canon,
                    label=f"{self.kernel} param {pi}")
            except xform.TransformRefusal as e:
                raise _refused(self.kernel, str(e), stage=e.stage, hint=e.hint) from None
            (self.xf_params if applied else self.xf_skipped).append(pi)
        return seed

    def _append(self, pi: int, a: dict, entry: dict) -> None:
        if a.get("place"):
            # die-side placement (protocol v5), written only when asked
            entry["place"] = a["place"]
            self.placed_req[len(self.outputs)] = a["place"]
        self.out_index[pi] = len(self.outputs)
        self.outputs.append(entry)

    def _pack_member(self, pi: int, a: dict) -> None:
        g, off = self.packed_of[pi]
        # The worker compares whole outputs, and this output is the group: refuse a
        # worker-side expected (a host-judged bf16 one reads the member's own slice).
        ex = _expected_of(self.expected, pi, a)
        if ex is not None and not ex.get("host"):
            self.refuse(f"param {pi} is packed (group {g!r}) and carries a worker-side expected "
                        "compare, but the worker compares whole buffers and this one is its "
                        "group's: unpack it, or drop the expected")
        if g not in self.group_out:
            self._group_output(g)
        self.out_index[pi] = (self.group_out[g], off)

    def _group_output(self, g: str) -> None:
        """The group's one uint8 output: members composed at their offsets (gaps stay zero),
        literal bytes since no worker pattern stands for the layout, one return up to the
        farthest member end, sliced host-side."""
        buf = bytearray(self.group_bytes[g])
        for mpi in self.group_members[g]:
            ms = self._member_seed(mpi)
            moff = self.packed_of[mpi][1]
            buf[moff:moff + len(ms)] = ms
        try:
            wire, exp = self.enc.seed(bytes(buf), out_index=len(self.outputs), recipe=None)
        except KboxMcpError as e:
            self.refuse(f"staging the seed for pack group {g!r}: {e}", stage=e.stage, hint=e.hint)
        self.seed_expects.append(exp)
        ret = self._group_return(g)
        if self.selected_only:
            ret["hash"] = False
        self.group_out[g] = len(self.outputs)
        self.outputs.append({"spec": f"uint8;n={len(buf)}", "seed": wire, "return": ret})

    def _group_return(self, g: str) -> dict:
        rb_end = max(_read_end(self.spec[mpi]) for mpi in self.group_members[g])
        why = _me()._group_return_refusal(self.enc, g, rb_end)
        if why:
            self.refuse(why)
        if rb_end <= _me().readback_total_bytes():
            return self.enc.return_block(rb_end, selected_only=self.selected_only)
        return {"mode": "volume", "max_bytes": rb_end}

    def _table(self, pi: int, a: dict) -> None:
        """A measured table (docs/LAUNCH_PLAN.md §1.6b): a marker seed the worker replaces
        before the first launch; its target's index is bound once every output exists."""
        self.seed_expects.append({"source": a["init"]})
        entry = {"spec": _page_side.run_spec(a), "seed": _page_side.run_seed(a["init"], 0),
                 "return": _plain_return(self.enc, a, self.selected_only, self.stage_rest)}
        self.ps_rows.append({"param": pi, "fill": a["init"], "out": len(self.outputs),
                             "target": a.get("page_side_of"),
                             "bytes": a["count"] * ELEM_BYTES[a["elem"]],
                             "target_bytes": _page_side.target_bytes(self.spec, pi)})
        self._append(pi, a, entry)

    def _plain(self, pi: int, a: dict) -> None:
        row = self.seeds.rows[pi]
        # A fill priced as a ~100-byte recipe becomes literal bytes on a worker without the
        # pattern: past the value-carrying cap, refuse before materializing.
        why = row.tier_refusal()
        if why is not None:
            self.refuse(why, stage="seed-tier")
        # Bytes-free first (zeros by name, or the eval-computed fill sha); a transform always
        # materializes.
        try:
            fast = row.wire(worker=True)
        except SeedDigestRefusal as e:
            self.refuse(str(e), stage="seed-digest")
        if fast is not None:
            wire, exp = fast
        else:
            why = self.seeds.row_refusal(pi)
            if why is not None:
                # a multi-GiB generated fill must never be built here just to hash it
                self.refuse(why, stage="seed-expand")
            seed = self._member_seed(pi)
            try:
                # a transformed buffer is real bytes now
                wire, exp = self.enc.seed(
                    seed, out_index=len(self.outputs),
                    recipe=row if self.canon is None else None,
                    head=(bytes(a["seed_bytes"]) if a.get("init") == "bytes"
                          and self.canon is None else None))
            except KboxMcpError as e:
                self.refuse(f"staging the seed for param {pi}: {e}", stage=e.stage, hint=e.hint)
        if a.get("measured_on"):
            # an sm_side map with its chip: on another chip the worker measures its own map
            # instead, and the echo names the fill (smside_ops.check_maps checks the bytes)
            exp = dict(exp, measured_on=a["measured_on"])
        self.seed_expects.append(exp)
        spec_dtype, _np_dtype = _ELEM_SPEC[a["elem"]]
        entry = {"spec": f"{spec_dtype};n={a['count']}", "seed": wire,
                 "return": _plain_return(self.enc, a, self.selected_only, self.stage_rest)}
        if a.get("measured_on"):
            entry["measured_on"] = a["measured_on"]
        if a.get("digest") is True:
            # the worker's default: hash the whole buffer before any cap
            entry["return"].pop("hash", None)
        expected = self._worker_expected(pi, a)
        if expected is not None:
            if "compare_elem" in expected and _cap_missing(self.enc, "run_cubin_compare_elem") is not None:
                self.refuse(f"comparing an expected {a['elem']} buffer needs a worker with "
                            "run_cubin_compare_elem", stage="capability")
            entry["expected"] = expected
        self._append(pi, a, entry)

    def _worker_expected(self, pi: int, a: dict) -> Optional[dict]:
        """``outputs[].expected`` for a buffer the worker compares whole; a bf16 expected is
        judged on the host instead (the worker would compare int16 bits)."""
        ex = _expected_of(self.expected, pi, a)
        if ex is None or ex.get("host"):
            return None
        raw = bytes(ex["bytes"])
        need = a["count"] * ELEM_BYTES[a["elem"]]
        if len(raw) != need:
            self.refuse(f"expected bytes for param {pi} are {len(raw)} bytes, the buffer is "
                        f"{need}: the worker compares whole buffers, so make them as long")
        try:
            wire = self.enc.expected(raw, atol=float(ex.get("atol", 1e-5)),
                                     rtol=float(ex.get("rtol", 1e-5)))
            # The worker stores these unsigned buffers in signed tensors.
            if a["elem"] in ("u16", "u32", "u64"):
                wire["compare_elem"] = a["elem"]
            return wire
        except KboxMcpError as e:
            self.refuse(f"staging the expected bytes for param {pi}: {e}",
                        stage=e.stage, hint=e.hint)

    def _assign_roles(self) -> None:
        """Role "input" for an output whose every buffer is read_only (benchmark.l2_note then
        counts only written buffers and KernelBox warns on a write); role "probe"
        (docs/LAUNCH_PLAN.md §1.11) for outputs that change every launch, returned but never
        verified. A pack group is one output, so plans refuse a probe there. A probe on a buffer
        declared const (read_only) is role probe: the probe says the kernel writes it."""
        read_only_out: Dict[int, bool] = {}
        for pi in self.buf_params:
            oi = out_slot(self.out_index[pi])[0]
            a = self.spec[pi]
            read_only_out[oi] = read_only_out.get(oi, True) and (
                a.get("read_only") is True and not _page_side.is_table(a)
                and not a.get("probe"))
        for oi, ro in read_only_out.items():
            if ro:
                self.outputs[oi]["role"] = "input"
        probe_out = sorted({out_slot(self.out_index[pi])[0] for pi in self.buf_params
                            if self.spec[pi].get("probe")})
        if not probe_out:
            return
        if not self.enc.probe_outputs:
            why = _cap_missing(self.enc, PROBE_CAPABILITY)
            if why is not None:
                self.refuse(f"the plan names {len(probe_out)} probe output(s), "
                            "and this KernelBox server does not advertise "
                            f"{PROBE_CAPABILITY}: an older worker refuses role "
                            "'probe'" + (f" — {why}" if why else ""),
                            stage="capability",
                            hint="redeploy the KernelBox MCP server, or drop "
                                 "'probes' from the plan (the bench check then "
                                 "judges those buffers too)")
        for oi in probe_out:
            if self.outputs[oi].get("role") == "input" or "expected" in self.outputs[oi]:
                self.refuse(f"output {oi} is a probe and also read-only or "
                            "expected: a probe is a written buffer that is "
                            "never verified (probe_conflict)", stage="spec")
            self.outputs[oi]["role"] = "probe"

    def _check_transform(self) -> None:
        if self.canon is not None and not self.xf_params:
            # untransformed data must never be reported as transformed
            raise _refused(
                self.kernel,
                f"input transform {xform.describe(self.canon)} was requested but "
                f"{self.kernel} has no floating-point buffer to apply it to "
                f"(buffer elems: {[self.spec[pi]['elem'] for pi in self.buf_params]}) "
                "— refusing to report an untransformed run as transformed",
                stage=xform.STAGE,
                hint="fake-quantization is meaningless on integer buffers; drop "
                     "the input_transform for this kernel")

    def transform_provenance(self) -> Optional[dict]:
        if self.canon is None:
            return None
        # group assembly visits members out of order; sorted for deterministic provenance
        return xform.provenance(self.canon, params=sorted(self.xf_params),
                                skipped=sorted(self.xf_skipped), where="host")


def _plain_return(enc, a: dict, selected_only: bool, stage_rest: bool = True) -> dict:
    """An unpacked buffer's ``outputs[].return``; glimpse_only rides inline, so the worker
    stages no full bytes nobody will fetch, and so does every buffer of a run that stages no rest
    (``stage_rest`` False, the page's Off), whose inline bytes and digest are the head form's.
    ``prefixed`` (``{header_bytes, record_bytes}``, ktime's drained ring) asks for the
    worker's ``count_prefixed`` layout, as SASS trace's probe buffer does: the header, then only
    the records its first word counts."""
    isz = ELEM_BYTES[a["elem"]]
    prefixed = a.get("prefixed")
    ret = enc.return_block(int(a.get("read_back", 0) or 0) * isz,
                           full_bytes=(None if a.get("glimpse_only") or prefixed or not stage_rest
                                       else int(a["count"]) * isz),
                           selected_only=selected_only)
    if prefixed and ret.get("mode") in ("inline", "volume"):
        ret = dict(ret, layout="count_prefixed", header_bytes=int(prefixed["header_bytes"]),
                   record_bytes=int(prefixed["record_bytes"]))
    return ret


def _read_end(a: dict) -> int:
    """Where a pack member's readback ends in its group's buffer (0: it reads nothing)."""
    isz, rb = ELEM_BYTES[a["elem"]], int(a.get("read_back", 0) or 0)
    return int(a["pack"].get("offset", 0)) + rb * isz if rb > 0 else 0


def _launch_item(cubin_wire_form, kernel_name: str, lv: tuple, grid_expr, params: List[dict],
                 outs: "_RunOutputs", *, eval_timeout_s: float, watchdog_cap_s: float,
                 benchmark: Optional[dict], share_identical_cubins: bool) -> dict:
    """The item's one-step plan over its outputs, and how it launches."""
    grid, block, shmem, cooperative = lv
    item = {
        "cubins": [cubin_wire_form],
        "func_names": [kernel_name],
        "plan": {"steps": [{"kernel": 0,
                            "grid": ([grid_expr, grid[1], grid[2]] if grid_expr else list(grid)),
                            "block": list(block),
                            "smem": shmem, "params": params,
                            "clear_outputs": False}]},
        "outputs": outs.outputs,
        # the largest logical count: a pack group's byte size never inflates it
        "n": max([outs.spec[pi]["count"] for pi in outs.buf_params], default=1),
        "eval_timeout_s": _me().cap_eval_timeout(eval_timeout_s, watchdog_cap_s),
    }
    if item["n"] > 0xffffffff:
        # the legacy default-size field is uint32 on the worker wire and unused here
        item["n"] = 1
        item["plan"]["steps"][0]["n"] = 1
    if share_identical_cubins:
        # The grouped session executor holds one cubin twice only when the joining item
        # says so (a warm-up and its measured twin are the same bytes on purpose).
        item["share_identical_cubins"] = True
    if cooperative:
        # an old worker ignores the key, so result_to_runresult refuses a result without the echo
        item["cooperative"] = True
    if benchmark is not None:
        _check_phased(kernel_name, benchmark)
        _check_last_launch(kernel_name, benchmark)
        item["benchmark"] = benchmark
    return item


def _span_param(kernel_name: str, benchmark: Optional[dict], args_spec: List[dict]
                ) -> Tuple[List[dict], Optional[int]]:
    """``bench.span`` (plan_eval.SPAN_KEY) as ``{"param": index}``, the buffer each CTA writes
    its stamps into, which the run resolved from the plan's name (serve/run/plan_layers.py:
    _apply_bench_span) -> ``(args_spec with it a probe, its index)``, or ``(args_spec, None)``
    without one. A server that does not advertise run_cubin_bench_span refuses here, before
    staging."""
    from .plan_eval import SPAN_CAPABILITY, SPAN_KEY
    span = (benchmark or {}).get(SPAN_KEY)
    if span is None:
        return args_spec, None
    pi = span.get("param") if isinstance(span, dict) else None
    if not isinstance(pi, int) or not 0 <= pi < len(args_spec) \
            or args_spec[pi].get("kind") != "buffer":
        raise _refused(kernel_name, f"bench.span {span!r:.60} names no buffer parameter of this "
                       "launch (this path resolves no parameter names)", stage="request")
    if args_spec[pi].get("elem") not in ("u64", "i64"):
        raise _refused(kernel_name, f"bench.span's buffer holds {args_spec[pi].get('elem')} "
                       "elements, and the stamps are 64-bit integers", stage="request")
    ok, why = _me().capability_supported(SPAN_CAPABILITY)
    if not ok:
        raise _refused(kernel_name, f"bench.span: the KernelBox server does not advertise "
                       f"{SPAN_CAPABILITY}; nothing was run" + (f" ({why})" if why else ""),
                       stage="capability", hint="leave bench.span out, or redeploy KernelBox")
    args_spec = list(args_spec)
    args_spec[pi] = dict(args_spec[pi], probe=True)
    return args_spec, pi


def _pre_capability(kernel_name: str, benchmark: Optional[dict]) -> None:
    """``bench.pre`` goes only resolved, and only to a server that advertises
    run_cubin_bench_pre_steps; both are asked before anything is staged."""
    from .plan_eval import PRE_KEY, PRE_STEPS_CAPABILITY
    pre = (benchmark or {}).get(PRE_KEY)
    if pre is None:
        return
    if not isinstance(pre, dict) or not isinstance(pre.get("symbol"), str):
        raise _refused(kernel_name, f"bench.pre {pre!r:.60} names a function this path does not "
                       "resolve (a ktime timed base or a program binds none): time the pre-phase "
                       "with run", stage="request")
    ok, why = _me().capability_supported(PRE_STEPS_CAPABILITY)
    if not ok:
        raise _refused(kernel_name, f"bench.pre: the KernelBox server does not advertise "
                       f"{PRE_STEPS_CAPABILITY}; nothing was run" + (f" ({why})" if why else ""),
                       stage="capability", hint="leave bench.pre out, or redeploy KernelBox")


def _pre_steps(item: dict, raws: List[bytes], enc, cubin_bytes: bytes, lv: tuple, grid_expr,
               params: List[dict], benchmark: dict, refuse) -> dict:
    """``bench.pre`` as the run resolved it (``{symbol, n_params, grid?, block?, smem?}``,
    serve/run/plan_layers.py:_apply_bench_pre) -> the benchmark with KernelBox's ``pre_steps``:
    the function, from the kernel's own cubin, on the kernel's first ``n_params`` arguments and,
    unless the plan says otherwise, its grid, block and shared memory."""
    from .plan_eval import PRE_KEY
    pre = benchmark[PRE_KEY]
    if int(pre["n_params"]) > len(params):
        refuse(f"bench.pre {pre['symbol']!r} takes {pre['n_params']} params and this launch has "
               f"{len(params)}", stage="request")
    grid, block, shmem, _cooperative = lv
    step = {"kernel": _add_cubin(item, raws, enc, bytes(cubin_bytes), pre["symbol"]),
            "grid": pre.get("grid") or ([grid_expr, grid[1], grid[2]] if grid_expr else list(grid)),
            "block": pre.get("block") or list(block), "smem": pre.get("smem", shmem),
            "params": params[:int(pre["n_params"])], "clear_outputs": False}
    return dict({k: v for k, v in benchmark.items() if k != PRE_KEY}, pre_steps=[step])


def _span_output(outs: "_RunOutputs", pi: int) -> int:
    """The output the span's parameter ``pi`` is: one of its own, never a pack group's member."""
    oi = outs.out_index[pi]
    if not isinstance(oi, int):
        outs.refuse("bench.span's buffer is a member of a pack group, and its records must be a "
                    "buffer of their own", stage="request")
    return oi


def _phased_spec_answer() -> Tuple[Optional[dict], Optional[str]]:
    """The selected server's phased-timing schema (its capability block, as
    kerneltools.phased.schema() exports it there) -> ``(schema, None)``, or ``(None, why the
    probe failed, or None)`` when it advertises none. A cached "no" is asked again
    (:func:`_asks`). The one answer :func:`_check_phased` and :func:`phased_timing_capable`
    both read, so a request's "plan" choice and its dispatch never disagree."""
    cap = _me().phased_timing.CAPABILITY
    spec, why = None, None
    for _ in _me()._asks(_me()._capability_reprobed.setdefault(cap, [float("-inf")])):
        caps, why = _me()._caps_answer()
        spec = caps.get(cap)
        if isinstance(spec, dict):
            return spec, None
    return None, why


def phased_timing_capable(*, peek: bool = False) -> Tuple[bool, Optional[str]]:
    """Whether the selected KernelBox server runs phased timing -> ``(yes, why the probe failed
    or None)``, by :func:`_phased_spec_answer`. ``peek`` (a dry run) reads the cached
    capabilities only and never makes a network call."""
    if peek:
        try:
            caps = kbox_client._caps_peek()
        except Exception as e:                  # noqa: BLE001 - a peek never fails a dry run
            return False, f"{type(e).__name__}: {e}"
        return isinstance(caps.get(_me().phased_timing.CAPABILITY), dict), None
    spec, why = _phased_spec_answer()
    return spec is not None, why


def served_phased_spec() -> Optional[dict]:
    """The phased-timing schema the selected server advertised, from the cached capabilities
    (never a network call), or None when the cache holds none: what a serve's bench check
    judges bounds by before dispatch (design section 4.3)."""
    try:
        spec = kbox_client._caps_peek().get(_me().phased_timing.CAPABILITY)
    except Exception:                           # noqa: BLE001 - None leaves bounds to dispatch
        return None
    return spec if isinstance(spec, dict) else None


def _check_last_launch(kernel_name: str, benchmark: dict) -> None:
    """bench.verify_last_launch and bench.readback_last_launch go only to a server that
    advertises them (an older one refuses either by name); this says so before staging. Beside
    ``phased`` KernelBox refuses either, so a block wired without plan_eval.bench_wire is
    refused here in KernelScope's words."""
    from . import mcp_bench
    from .plan_eval import phased_last_launch, phased_last_launch_refusal
    if hits := phased_last_launch(benchmark):
        raise _refused(kernel_name, phased_last_launch_refusal(hits) + "; nothing was run",
                       stage="request", hint="leave " + " and ".join(hits) + " out of this "
                       'phased run, or time it unphased with phased_timing "off" (the Perf press)')
    for key, cap in mcp_bench.LAST_LAUNCH_CAPABILITIES.items():
        if not (isinstance(benchmark, dict) and benchmark.get(key) is True):
            continue
        ok, why = _me().capability_supported(cap)
        if not ok:
            raise _refused(
                kernel_name, f"bench.{key}: the KernelBox server does not advertise {cap}; "
                "nothing was run" + (f" ({why})" if why else ""),
                stage="capability", hint=f"leave bench.{key} out, or redeploy KernelBox")


def _check_phased(kernel_name: str, benchmark: dict) -> None:
    """A benchmark with ``phased`` goes only to a server that advertises phased timing, and is
    judged by the bounds that server exports with the capability (kerneltools.phased.schema()),
    the authority on bounds: the plan evaluator checks keys, types and refused keys only, and a
    serve's own bench check judges bounds only when its capability cache is warm. So a dev
    server that lifts a cap is honoured, and anything else refuses before staging."""
    if not isinstance(benchmark, dict) or _me().phased_timing.REQUEST_KEY not in benchmark:
        return
    cap = _me().phased_timing.CAPABILITY
    spec, why = _phased_spec_answer()
    if not isinstance(spec, dict):
        raise _refused(
            kernel_name, f"bench.phased: the KernelBox server has no phased timing yet (it does "
            f"not advertise {cap}); nothing was run" + (f" (the capability probe: {why})"
                                                        if why else ""),
            stage="capability", hint="leave bench.phased out to time with benchtime, or use a "
                                     "KernelBox server whose GPU worker runs phased timing")
    try:
        _me().phased_timing.check_bench(benchmark, spec=spec, label="bench")
    except _me().phased_timing.PhasedError as e:
        raise _refused(kernel_name, f"{e} (the bounds this KernelBox server enforces)",
                       stage="capability") from None


def _launch_record(lv: tuple, grid_expr, cluster, gpu_count=1, exec_side=None) -> dict:
    """The launch as the RunResult reports it."""
    grid, block, shmem, cooperative = lv
    return {"grid": list(grid), "block": list(block), "shmem": shmem,
            **({"gpu_count": gpu_count} if gpu_count != 1 else {}),
            **({"exec": dict(exec_side)} if exec_side else {}),
            **({"grid_expr": grid_expr} if grid_expr else {}),
            **({"cooperative": True} if cooperative else {}),
            **({"cluster": list(cluster)} if cluster is not None else {})}


def offset_maps_refusal(enc, n_maps: int) -> Optional[str]:
    """Why ``n_maps`` tensor maps at an offset into their buffer cannot ride to ``enc``'s
    worker, or None: an older worker encodes every map at its buffer's base."""
    why = None if not n_maps or enc.tma_offset else _cap_missing(enc, tensormap.OFFSET_CAPABILITY)
    if why is None:
        return None
    return (f"{n_maps} tensor map(s) start at an offset into their buffer, and this KernelBox "
            f"server does not advertise {tensormap.OFFSET_CAPABILITY}: an older worker would "
            "encode each at the buffer's base" + (f" — {why}" if why else ""))


def _cluster_dispatch(cubin_bytes: bytes, kernel_name: str, launch: dict, grid) -> tuple:
    """``(bytes to dispatch, injection record or None)``. The worker launches a cluster only
    when the cubin requires one, so the dispatched bytes (never the artifact's cubin) get
    compile-time cluster dims (docs/IMPORT_BINARY.md §8.7)."""
    if launch.get("cluster") is None:
        return cubin_bytes, None
    try:
        return cubin_cluster.for_dispatch(cubin_bytes, kernel_name, launch["cluster"], grid)
    except cubin_cluster.ClusterError as e:
        raise _refused(kernel_name, e.message, stage="cluster", code=e.code) from None


def _add_cubin(item: dict, raws: List[bytes], enc, raw: bytes, function: str) -> int:
    """Ship one more kernel with the item -> its index in ``item["cubins"]``."""
    raws.append(raw)
    item["cubins"].append(enc.cubin(raw))
    item["func_names"].append(function)
    return len(item["cubins"]) - 1


def _warm_l2(item: dict, raws: List[bytes], enc, cubin_bytes: bytes, kernel_name: str,
             args_spec: List[dict], lv: tuple, grid_expr, params: List[dict], refuse
             ) -> Tuple[str, Optional[tuple]]:
    """Under ``l2_start: warm``: ``(l2_warm echo, warm kernel identity)``. The plan's own
    launch warms L2, unless the scope's warm kernel is another (an instrumented item warms with
    the kernel's normal run, as warm_steps)."""
    wk = _L2_WARM_KERNEL.get()
    if wk is None:
        return "plan", None
    wlv, werr = sasspatch._validate_launch(wk.launch, wk.function)
    if werr is not None:
        raise _SpecError(werr)
    wgrid, wblock, wshmem, wcoop = wlv
    wexpr = wk.launch.get("grid_expr")
    grid, block, shmem, cooperative = lv
    same = (bytes(wk.cubin) == bytes(cubin_bytes)
            and wk.function == kernel_name
            and wk.n_params == kernel_param_count(args_spec)
            and (tuple(wgrid), tuple(wblock), wshmem, wcoop, wexpr)
            == (tuple(grid), tuple(block), shmem, cooperative, grid_expr))
    if same:
        return "plan", None
    if wk.n_params > len(params):
        refuse(f"the warm kernel takes {wk.n_params} params and "
               f"this launch has {len(params)}", stage="l2-start")
    item["warm_steps"] = [{
        "kernel": _add_cubin(item, raws, enc, bytes(wk.cubin), wk.function),
        "grid": ([wexpr, wgrid[1], wgrid[2]] if wexpr else list(wgrid)),
        "block": list(wblock), "smem": wshmem,
        "params": params[:wk.n_params], "clear_outputs": False,
        **({"cooperative": True} if wcoop else {})}]
    return "steps", (wk.function, hashlib.sha256(bytes(wk.cubin)).hexdigest())


def _add_pre_launch(item: dict, raws: List[bytes], outs: _RunOutputs, pre_launch: PreLaunch,
                    pre_launch_step: bool) -> dict:
    """The pre-launch record output (on every item of the dispatch) and, with
    ``pre_launch_step``, its kernel as plan step 0 -> the ctx's ``pre_launch``."""
    words = int(pre_launch.record_words)
    rec_idx = len(outs.outputs)
    outs.outputs.append({"spec": f"uint32;n={words}",
                         "seed": {"fill": "zeros"},
                         "return": outs.enc.return_block(4 * words, full_bytes=4 * words,
                                                         selected_only=outs.selected_only)})
    outs.seed_expects.append({"source": "zeros"})
    # one request for the plan: the step queues right behind the pre-launch
    item["per_step_dispatch"] = False
    pre_ctx = {"record_index": rec_idx, "ran": bool(pre_launch_step), "record_words": words}
    if pre_launch_step:
        item["plan"]["steps"].insert(0, {
            "kernel": _add_cubin(item, raws, outs.enc, bytes(pre_launch.cubin), pre_launch.function),
            "grid": list(pre_launch.grid), "block": list(pre_launch.block),
            "smem": 0,
            "params": [{"ptr": "output", "idx": rec_idx}]
            + [dict(p) for p in pre_launch.params],
            # step 0 clears outputs and inherits an item-level cooperative flag by
            # default; this one must do neither
            "clear_outputs": False, "cooperative": False})
        pre_ctx["kernel"] = pre_launch.ident()
    return pre_ctx


def _add_salvage(item: dict, outs: _RunOutputs, salvage: dict) -> List[int]:
    """The salvage request for the named buffers -> those params. A server without the key
    refuses it by name, so a hang never loses its evidence."""
    want = salvage.get("params")
    params = list(outs.buf_params) if want is None else [int(p) for p in want]
    bad = [p for p in params if p not in outs.buf_params]
    if bad or not params:
        outs.refuse(f"salvage names params {bad or params} that are not "
                    f"buffers of this launch", stage="salvage")
    item["salvage"] = {"outputs": sorted({out_slot(outs.out_index[p])[0] for p in params}),
                       "snapshots": int(salvage.get("snapshots", 2)),
                       "interval_s": float(salvage.get("interval_s", 0.25))}
    if salvage.get("on_error"):
        item["salvage"]["on_error"] = True
    return params


def _refuse_for_silicon(kernel_name: str, args_spec: List[dict], arch: Optional[str],
                        placed_req: dict) -> None:
    """What the cubin's own silicon cannot do, refused before anything ships, then
    the boundary's placement hint."""
    silicon = dispatch_arch_refusal(args_spec, arch)
    if silicon is not None:
        why, stage = silicon
        raise _refused(kernel_name, why, **({"stage": stage} if stage else {}))
    if placed_req:
        pre = _me().place_precheck(placed_req, arch=arch)
        if pre is not None:
            raise _refused(kernel_name, pre)


# A volume return of at most this many bytes names inline_up_to; past it, its zlib would need to
# shrink it below a third to fit, and the worker's trial compress (0.43 s for 16 MiB of floats on
# the host) is GPU time billed for nothing.
_INLINE_PROMOTE_MAX = 2 * _RETURN_INLINE_MAX


def _promotable(ret: dict) -> dict:
    if ret["max_bytes"] <= _INLINE_PROMOTE_MAX:
        ret["inline_up_to"] = _me()._RETURN_INLINE_MAX
    return ret


#: the KernelBox capability for ``outputs[].reference`` (kernelbox mcp/tools/meta.py)
REFERENCE_COMPARE_CAP = "run_cubin_reference_compare"
#: and for its rms_err and ``argmax_row`` (a ``compare: "summary"`` run's per-row argmax)
COMPARE_SUMMARY_CAP = "run_cubin_compare_summary"
