"""Run one cubin, or A/B two, on a GPU across the KernelBox MCP boundary.

The run/verify/A-B loop for a host with no GPU. Every GPU call is one
``run_cubin_batch`` through ``rsi_core.mcp.call`` on the selected boundary,
on the background line by default. A boundary nothing selected is refused
when its backend bills per run (:meth:`Remote.preflight`).

``kbox run`` (:func:`main`) runs one item; ``kbox sass ab --remote`` builds
its two items here and judges them with :func:`paired_verdict`. A launch is
described by ``--buf``/``--args`` (cubin_run's grammar), an args_spec JSON
(seeded with KernelScope's salt rule, :func:`fill_salt`, so one args file
gives the same bytes here and in ktime), or a KernelScope TOML plan that
KernelScope resolves (:func:`plan_launch`).

Every result is read fail-closed: each output, seed echo, benchmark and
repeat verdict must be there and well formed. Printed text carries no URL
credentials (:func:`redact`). Import is torch-free and GPU-free.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys

from rsi_core.wire import decode_bytes

from rsi_core.l2_policy import L2_STARTS
from kernelbox.power_sampler import CAPABILITY as POWER_CAPABILITY
from kerneltools.phased import decode_artifact_item
# One arm's power over its rounds: kerneltools.power owns it, so KernelScope pools alike.
from kerneltools.power import pool_power  # noqa: F401  (re-exported)
from kerneltools.ab_verdict import (  # noqa: F401  (re-exported)
    bench_verify_failure, event_quantum_us, gpu_facts,
    isolated_overhead_us, paired_noise, paired_verdict, t95,
    timed_launch_check, timer_summary)
from ._remote_launch import (  # noqa: F401  (re-exported)
    CALL_INLINE_CEILING_BYTES, CHAIN_KEEPS_L2, CLOCK_GUARD_FRAC,
    DEFAULT_BENCHTIME_S, DEFAULT_LAUNCHES, DEFAULT_MAX_BATCH_ITEMS,
    DEFAULT_READBACK_BUDGET_BYTES, ELEM_BYTES, ELEM_SPEC, L2_MODES,
    NULL_KERNEL_NAME, NULL_KERNEL_SOURCE, PRIORITIES, RemoteRunError,
    SCALAR_WIRE, WORKER_DEFAULT_EVAL_TIMEOUT_S, buffer_seed, attach_expected,
    attach_plan_expected, check_call_inline, fill_salt, is_args_spec,
    launch_from_args_spec, launch_from_buffers, launch_from_cli,
    launch_from_plan, load_args_spec, make_item, output_returns, parse_defines,
    plan_launch, print_plan_notes, profile_item, read_target, redact,
    multi_gpu_echo_problem, exec_side_echo_problem, exec_fields, exec_host_kw, redact_tree, target_fields, tma_offset_maps,
)
from ._remote_report import (  # noqa: F401  (re-exported)
    BENCH_FIELDS, DEFAULT_MIN_SPEEDUP, TIMINGS_WITHHELD, _num, apply_dither,
    arm_clock_mhz, check_echoes, clock_guard, contention_guard, fmt_time,
    gpu_of, head_values, item_error, pool_rounds, power_line, promote_verdict,
    ran, render, roof_of, round_clock_mhz, summarize, summary_headline,
    timer_line, timer_step_ms,
)


# ── the boundary ──────────────────────────────────────────────────────


def _rsi_mcp():
    try:
        from rsi_core import mcp
    except ImportError as e:
        raise RemoteRunError(
            "setup", f"rsi_core is not importable ({e}): the MCP client "
            "transport lives in the monorepo's core/",
            hint="Run uv run cx.py --help from the checkout. See docs/clients.md.") from None
    import importlib.util
    if importlib.util.find_spec("mcp") is None:
        # rsi_core.mcp would report a missing SDK as "cannot reach the server"
        raise RemoteRunError(
            "setup", "the `mcp` package (the MCP client SDK) is not installed "
            f"in this interpreter ({sys.executable})",
            hint="Use uv run cx.py --help for the managed client, or install mcp==1.30.0 in this interpreter. See docs/clients.md.")
    return mcp


def seed_digest_algs(caps: dict) -> tuple:
    """The server's ``run_cubin_seed_digests``; sha256 only on an older one."""
    algs = caps.get("run_cubin_seed_digests")
    return tuple(algs) if isinstance(algs, list) else ("sha256",)


def fit_seed_digests(items: list, caps: dict) -> int:
    """Re-hash, on this host and streamed, every seed digest the server cannot
    check into the fastest common algorithm, verifying the old one in the same
    pass when possible. Refuses a seed with no common algorithm. Returns the
    re-hash count."""
    from rsi_core import digest as _digest
    from kerneltools import seed_patterns as sp
    peer = seed_digest_algs(caps)
    n = 0
    for it in items:
        for o in it.get("outputs") or []:
            seed = o.get("seed") if isinstance(o, dict) else None
            if not isinstance(seed, dict) or seed.get("pattern") is None:
                continue
            try:
                have = _digest.recipe_digest(seed)
            except ValueError as e:
                raise RemoteRunError("seed", f"a {seed.get('pattern')} seed's "
                                     f"digest is not usable: {e}") from None
            if have is None:
                continue
            have_alg = _digest.parse(have)[0]
            if have_alg in peer:
                # sha256 keeps the old key: an older worker refuses 'digest'
                bare = {k: v for k, v in seed.items() if k not in ("digest", "sha256")}
                o["seed"] = dict(bare, **_digest.recipe_wire(have))
                continue
            if have_alg not in _digest.available():
                # replacing a guard this host cannot verify would drop it
                raise RemoteRunError(
                    "capability", f"a {seed.get('pattern')} seed carries a "
                    f"{have_alg} digest, this KernelBox server checks only "
                    f"{list(peer)}, and this host cannot check a {have_alg} "
                    "digest to verify it before sending another "
                    f"({_digest.unavailable_words(have_alg)})",
                    hint="install the blake3 package here, or redeploy the "
                         "KernelBox MCP server")
            alg = _digest.preferred(peer)
            if alg is None:
                raise RemoteRunError(
                    "capability", f"a {seed.get('pattern')} seed carries a "
                    f"{_digest.parse(have)[0]} digest, and this KernelBox server "
                    f"checks only {list(peer)}, none of which this host can "
                    f"compute ({list(_digest.available())})",
                    hint="install the blake3 package here, or redeploy the "
                         "KernelBox MCP server")
            bare = {k: v for k, v in seed.items() if k not in ("digest", "sha256")}
            try:
                got = sp.recipe_digest_of(bare, [alg, have_alg])
                sp.check_digest(seed, got[have_alg])
            except ValueError as e:
                raise RemoteRunError("seed", str(e)) from None
            o["seed"] = dict(bare, **_digest.recipe_wire(got[alg]))
            n += 1
    return n


def check_mix_capability(items: list, caps: dict) -> None:
    """Refuse a ``fast: "mix"`` seed unless the server lists ``fast:mix``:
    an older worker refuses it only after the GPU is paid for."""
    n_mix = sum(1 for it in items for o in it.get("outputs") or []
                if isinstance(o.get("seed"), dict)
                and o["seed"].get("fast") == "mix")
    if n_mix and "fast:mix" not in (caps.get("run_cubin_seed_tuning") or ()):
        raise RemoteRunError(
            "capability", f"{n_mix} seed(s) ask for the mix fill (fast = "
            "\"mix\") and this KernelBox server does not advertise "
            "fast:mix in run_cubin_seed_tuning",
            hint="redeploy the KernelBox MCP server, or set fast = false "
                 "on those fills (the full draw)")


def check_profile_capability(items: list, remote) -> None:
    """Refuse a cooperative profile item unless the server lists ``profile_cubin_cooperative``:
    an older one profiles it with a plain launch, and only the echo check fails it afterwards."""
    if any(it.get("cooperative") for it in items) \
            and remote.capabilities().get("profile_cubin_cooperative") is not True:
        raise RemoteRunError(
            "capability", "the launch is cooperative and this KernelBox server does not "
            "advertise profile_cubin_cooperative: it would profile the kernel with a plain "
            "launch, where grid.sync() is no barrier",
            hint="redeploy the KernelBox MCP server")


class Remote:
    """One boundary for a command's life: the credential resolves once, so a
    registry edit cannot split an A/B across servers. ``priority``
    "background" sends the hint when the server lists ``priority_hint``.
    :meth:`preflight` refuses an unselected boundary whose backend bills per
    run: an agent that forgot KBOX_MCP_BOUNDARY must not start billed work
    on the registry default. rsi_core.mcp refuses the same dispatch for every
    caller; preflight says so first, in the same words."""

    def __init__(self, boundary: str | None = None, *,
                 priority: str | None = "background",
                 gpu_type: str | None = None,
                 timeout_s: float | None = None,
                 prog: str = "kbox run",
                 whole_step: bool = True,
                 keep_warm_s: int | None = None,
                 check_served_count: bool = True):
        priority = "background" if priority is None else priority
        if priority not in PRIORITIES:
            raise RemoteRunError("spec", f"--priority must be one of {PRIORITIES}")
        self.mcp = _rsi_mcp()
        self.boundary = boundary or None
        self.priority = priority
        self.gpu_type = gpu_type
        # kbox climb checks its frozen count itself, in its own words (climb cli's
        # _check_served_count); every other command checks a named GPU's count here
        self.check_served_count = bool(check_served_count)
        self.timeout_s = timeout_s
        self.prog = prog
        self.name = None
        self.selected_by = None
        self.backend = None
        self.priority_sent = None
        # one run or A/B is one step of the caller (`whole_step`)
        self.whole_step = bool(whole_step)
        self.whole_step_sent = None
        # --keep-warm-s: the pool's idle window after this command's batch (None: its own)
        self.keep_warm_s = keep_warm_s
        self._cfg = None
        self._status = None
        self._checked = False
        self._catalog = {}

    def _error(self, e) -> RemoteRunError:
        return RemoteRunError(getattr(e, "stage", "mcp-connect"), str(e),
                              hint=getattr(e, "hint", None))

    def config(self):
        if self._cfg is None:
            with self.mcp.using(self.boundary):
                # the transport's own answer, so preflight and rsi_core.mcp never disagree
                self.selected_by = ("--boundary" if self.boundary
                                    else self.mcp.boundary_chosen_by())
                try:
                    self._cfg = self.mcp.resolve_config()
                except self.mcp.KboxMcpError as e:
                    raise self._error(e) from None
                self.name = (self.mcp.current_boundary_name() or self.boundary
                             or ("(unnamed: %s)" % redact(self._cfg[0])))
        return self._cfg

    def wait_s(self) -> float | None:
        """``--call-timeout``, else the server's GPU task deadline plus a margin
        (a 300 s task was given up at 240 s), else None."""
        if self.timeout_s is not None or self._status is None:
            return self.timeout_s
        cfg = self._status.get("config")
        return self.mcp.call_timeout_for_task_s(
            cfg.get("gpu_task_timeout_s") if isinstance(cfg, dict) else None,
            cfg.get("placement_s") if isinstance(cfg, dict) else None)

    def call(self, tool: str, args: dict):
        cfg = self.config()
        # under the selection that resolved cfg, so the transport's billing check sees it too
        with self.mcp.using(self.boundary):
            try:
                return self.mcp.call(tool, args, timeout_s=self.wait_s(),
                                     config=cfg)
            except self.mcp.KboxMcpError as e:
                raise self._error(e) from None

    def status(self) -> dict:
        if self._status is None:
            st = self.call("server_status", {})
            self._status = st if isinstance(st, dict) else {}
        return self._status

    def capabilities(self) -> dict:
        caps = self.status().get("capabilities")
        return caps if isinstance(caps, dict) else {}

    def preflight(self) -> None:
        """Before the first dispatch: refuse an unselected billed boundary, then
        name boundary, backend, GPU and priority on stderr. No GPU work."""
        if self._checked:
            return
        st = self.status()
        be = (st.get("backends") or {}).get("gpu") if isinstance(st.get("backends"), dict) \
            else None
        self.backend = be if isinstance(be, str) and be else None
        billed = self.backend != "local"
        if billed and self.selected_by is None:
            raise self._error(self.mcp.unchosen_billed_error(self.name, self.backend))
        cat = self.call("gpu_catalog", {})
        cat = cat if isinstance(cat, dict) else {}
        self._catalog = cat
        from kerneltools.gpu_catalog import served_count_refusal
        refusal = self.check_served_count and served_count_refusal(cat, self.gpu_type)
        if refusal:
            raise RemoteRunError("gpu-count", refusal)
        gpu_type = self.gpu_type or cat.get("default_gpu_type")
        g = next((x for x in cat.get("gpus") or []
                  if isinstance(x, dict) and x.get("gpu_type") == gpu_type), {})
        if self.priority == "background":
            self.priority_sent = self.capabilities().get("priority_hint") is True
        self.whole_step_sent = (self.whole_step and
                                self.capabilities().get("whole_step_hint") is True)
        line = ("background line" if self.priority_sent else
                "token class line" if self.priority == "none" else
                "token class line (the server takes no priority hint)")
        print("%s: boundary %s (from %s) · %s backend%s · GPU %s (%s, %s SMs) · %s"
              % (self.prog, self.name, self.selected_by or "the registry default",
                 self.backend or "unnamed", " (billed per run)" if billed else "",
                 gpu_type or "?", g.get("sm_arch") or "?", g.get("num_sms") or "?",
                 line), file=sys.stderr, flush=True)
        if self.keep_warm_s is not None:
            # the served price: none off Modal, where no window applies (the one formatter's words)
            from kerneltools.gpu_catalog import idle_tail_line
            price = g.get("price_per_hour_usd")
            text = idle_tail_line(price if isinstance(price, (int, float))
                                  and not isinstance(price, bool) else None,
                                  gpu_type, self.keep_warm_s)[1]
            print(f"{self.prog}: --keep-warm-s {self.keep_warm_s} {text}.",
                  file=sys.stderr, flush=True)
        self._checked = True

    def served_catalog(self) -> dict:
        """The server's gpu_catalog reply, which :meth:`preflight` reads once: what a plan's
        implicit SM count needs (plan_args.implicit_num_sms), at no call beyond the preflight's."""
        self.preflight()
        return self._catalog

    def check_cubins_load(self, items: list) -> None:
        """Refuse, before any GPU is placed, a cubin the GPU this command would land on cannot
        load. kbox never swaps in another GPU: see ``gpu_catalog.cubin_gpu_refusal``."""
        from kerneltools.gpu_catalog import cubin_gpu_refusal
        from kernelbox.phase_dither import cubin_sm
        from rsi_core.distribution import advanced_refusal
        self.preflight()
        for item in items:
            for cubin in item.get("cubins") or ():
                sm = cubin_sm(decode_bytes(cubin))
                if why := advanced_refusal(sm):
                    raise RemoteRunError("cuda_only_arch", why)
                refusal = sm and cubin_gpu_refusal(self._catalog, f"sm_{sm}", self.gpu_type)
                if refusal:
                    raise RemoteRunError("gpu-arch", refusal[0], hint=refusal[1])

    def max_items(self) -> int:
        return max_items_of(self.capabilities())

    def check_limits(self, items: list) -> None:
        """Refuse before dispatch: too many items or too much inline readback."""
        check_limits(items, self.capabilities())

    def run_batch(self, items: list, *, host_sm_count=None) -> dict:
        """One run_cubin_batch call, its echoes checked. ``host_sm_count`` is the count a grid of
        num_sms was sized from under the plan's [exec] (launch_from_plan's
        ``exec_host_sm_count``), which the split must have granted."""
        self.check_cubins_load(items)
        self.check_limits(items)
        n_off = [tma_offset_maps(it) for it in items]
        if any(n_off) and self.capabilities().get("run_cubin_tma_offset") is not True:
            # an older worker ignores tma_desc.offset and encodes every map at
            # its buffer's base
            raise RemoteRunError(
                "capability", f"{sum(n_off)} tensor map(s) start at an offset "
                "into their buffer, and this KernelBox server does not "
                "advertise run_cubin_tma_offset: an older worker would encode "
                "each at the buffer's base",
                hint="redeploy the KernelBox MCP server, or give each map a "
                     "[buffers] tensor of its own")
        check_mix_capability(items, self.capabilities())
        fit_seed_digests(items, self.capabilities())
        args = {"items": items}
        if self.gpu_type:
            args["gpu_type"] = self.gpu_type
        if self.priority_sent:
            args["priority"] = "background"
        if self.whole_step_sent:
            args["whole_step"] = True
        if self.keep_warm_s is not None:
            args["keep_warm_s"] = self.keep_warm_s
        env = self.call("run_cubin_batch", args)
        res = env.get("results") if isinstance(env, dict) else None
        if not isinstance(res, list) or len(res) != len(items) \
                or not all(isinstance(r, dict) for r in res):
            raise RemoteRunError(
                "echo", f"run_cubin_batch answered without one result per "
                f"item ({len(items)} sent)")
        for k, (n, r) in enumerate(zip(n_off, res)):
            if n and (r.get("ok") or r.get("outputs")) \
                    and r.get("tma_offset_maps") != n:
                # the echo is the check: a cached capability can outlive a rollback
                raise RemoteRunError(
                    "echo", f"item {k}: the worker did not echo "
                    f"tma_offset_maps: {n} (it said {r.get('tma_offset_maps')!r}): "
                    "an older KernelBox worker encodes a tensor map at its "
                    "buffer's base, ignoring the offset",
                    hint="redeploy the KernelBox MCP server")
        for k, (it, r) in enumerate(zip(items, res)):
            why = multi_gpu_echo_problem(it, r) if (r.get("ok") or r.get("outputs")) else None
            if why is not None:
                raise RemoteRunError(
                    "echo", f"item {k}: {why}: an older KernelBox server ignores gpu_count "
                    "and runs on one GPU",
                    hint="redeploy the KernelBox MCP server; the plan's gpu_count, "
                         "multi_gpu or gpu_id/num_gpu parameters ask for more than one GPU")
            why = (exec_side_echo_problem(it, r, host_sm_count)
                   if (r.get("ok") or r.get("outputs")) else None)
            if why is not None:
                raise RemoteRunError(
                    "echo", f"item {k}: {why}: an older KernelBox server ignores exec_side "
                    "and runs on every SM",
                    hint="redeploy the KernelBox MCP server, or take [exec] out of the plan")
        return env

    def run_batches(self, items: list, *, host_sm_count=None) -> list:
        """``items`` over as many calls as the caps need, one envelope per call.
        Not for an A/B: its arms must share one dispatch (:meth:`run_batch`)."""
        self.preflight()
        out = []
        for chunk in split_batches(items, max_items=self.max_items()):
            out.append(self.run_batch(chunk, host_sm_count=host_sm_count))
        return out

    def queue_snapshot(self) -> dict | None:
        """One ``gpu_queue`` reading, or None."""
        try:
            q = self.call("gpu_queue", {})
        except RemoteRunError:
            return None
        return q if isinstance(q, dict) else None

    def close(self) -> None:
        try:
            self.mcp.reset_session_cache()
        except Exception:
            pass


def max_items_of(caps: dict | None) -> int:
    cap = (caps or {}).get("max_run_cubin_items")
    return cap if isinstance(cap, int) and not isinstance(cap, bool) \
        and cap >= 1 else DEFAULT_MAX_BATCH_ITEMS


def check_limits(items: list, caps: dict | None) -> None:
    """The item cap, then the inline readback budget."""
    cap = max_items_of(caps)
    if len(items) > cap:
        raise RemoteRunError(
            "spec", f"{len(items)} items in one run_cubin_batch call; the "
            f"server takes {cap}",
            hint="split the work into calls of at most %d items "
                 "(Remote.run_batches does it), or fewer --rounds" % cap)
    check_readback(items)


def readback_budget_bytes() -> int:
    raw = os.environ.get("KBOX_READBACK_TOTAL_BYTES", "").strip()
    try:
        v = int(raw) if raw else DEFAULT_READBACK_BUDGET_BYTES
    except ValueError:
        v = DEFAULT_READBACK_BUDGET_BYTES
    return v if v > 0 else DEFAULT_READBACK_BUDGET_BYTES


def item_readback_bytes(item: dict) -> int:
    """Raw bytes the item's inline returns ask for: ``max_bytes`` or the full
    output, from ``return.offset``. Other modes ride elsewhere."""
    total = 0
    for o in item.get("outputs") or ():
        ret = o.get("return") if isinstance(o, dict) else None
        if not isinstance(ret, dict) or ret.get("mode", "inline") != "inline":
            continue
        mb = ret.get("max_bytes")
        size = _spec_nbytes(o.get("spec"))
        off = ret.get("offset")
        if size and isinstance(off, int) and not isinstance(off, bool) \
                and off > 0:
            if off >= size:
                continue                 # past the end: the server refuses it
            size -= off
        if isinstance(mb, int) and not isinstance(mb, bool) and mb >= 0:
            total += min(mb, size) if size else mb
        else:
            total += size
    return total


# bytes per element of each output dtype (_spec_parse._DTYPE_MAP, torch-free)
_SPEC_ELEM_BYTES = {
    **dict.fromkeys(("float32", "float", "f32", "int32", "int", "i32",
                     "uint32"), 4),
    **dict.fromkeys(("float64", "double", "f64", "int64", "long", "i64"), 8),
    **dict.fromkeys(("float16", "half", "f16", "bfloat16", "bf16", "int16",
                     "i16"), 2),
    **dict.fromkeys(("int8", "i8", "uint8", "u8", "bool"), 1)}


def _spec_nbytes(spec) -> int:
    """``"float32;n=1024"`` -> 4096; an unsizable spec counts 0 (the server's
    caps still hold)."""
    try:
        dtype, _, rest = str(spec).partition(";")
        n = int(dict(kv.split("=", 1) for kv in rest.split(";") if "=" in kv)["n"])
        return n * _SPEC_ELEM_BYTES[dtype.strip()]
    except (KeyError, ValueError):
        return 0


def check_readback(items: list) -> None:
    """Refuse an over-budget call, naming the biggest items."""
    budget = readback_budget_bytes()
    per = [item_readback_bytes(it) for it in items]
    if sum(per) > budget:
        top = sorted(range(len(per)), key=lambda i: -per[i])[:3]
        raise RemoteRunError(
            "spec", "the call asks for %d bytes of inline readback over %d "
            "items; one call brings back at most %d (%s)" % (
                sum(per), len(items), budget,
                ", ".join("item %d: %d" % (i, per[i]) for i in top)),
            hint="lower read_back (--head) on the big outputs, return only the "
                 "sha256 (mode none), or split the items over more calls "
                 "(KBOX_READBACK_TOTAL_BYTES sets the budget)")


def split_batches(items: list, *, max_items: int = DEFAULT_MAX_BATCH_ITEMS,
                  budget: int | None = None) -> list:
    """``items`` cut, in order, into lists of at most ``max_items`` whose
    inline readback fits ``budget``.  One item over the budget alone is
    refused (no split can bring it back)."""
    budget = readback_budget_bytes() if budget is None else budget
    out, cur, cur_b = [], [], 0
    for i, it in enumerate(items):
        b = item_readback_bytes(it)
        if b > budget:
            raise RemoteRunError(
                "spec", f"item {i} alone asks for {b} bytes of inline "
                f"readback; one call brings back at most {budget}",
                hint="lower its read_back (--head), or return only the sha256")
        if cur and (len(cur) >= max_items or cur_b + b > budget):
            out.append(cur)
            cur, cur_b = [], 0
        cur.append(it)
        cur_b += b
    if cur:
        out.append(cur)
    return out


# ── `kbox run` ────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="kbox run",
        description="Run one cubin (or a .cu the server compiles with NVRTC) "
                    "on a GPU across the KernelBox MCP boundary: one "
                    "run_cubin_batch item, on the background line by default.",
        epilog="Launch description: --plan-file K.toml [--shape NAME] "
               "[--source K.cu] (a KernelScope TOML launch plan: args by "
               "name, fills, shapes, [expected]), --buf NAME:DWORDS + --args A,B,64,1.5 "
               "(zeroed int32 buffers), or --args @args.json / --args "
               "'[...]' (the run_cubin@1 args_spec). A plan's CUtensorMap parameters ride as the "
               "launch-plan tma_desc rows KernelScope sends (a map at an "
               "offset needs the server's run_cubin_tma_offset). "
               "A boundary nothing selected is refused when it bills "
               "per run. Exit: 0 ok, 1 an output failed its --expect "
               "or the benchmark's check launch (timings withheld), 2 "
               "refused or failed. "
               "See docs/clients.md for the KernelBox CLI.")
    p.add_argument("target", help=".cubin, or CUDA source the server compiles")
    p.add_argument("--kernel", default=None,
                   help="kernel name (default: the cubin's only kernel)")
    p.add_argument("--grid", default=None,
                   help="X or X,Y,Z (required without --plan-file)")
    p.add_argument("--block", default=None,
                   help="X or X,Y,Z (required without --plan-file)")
    p.add_argument("--smem", type=int, default=None,
                   help="dynamic shared memory bytes (default 0, or the plan's)")
    p.add_argument("--cooperative", action="store_true",
                   help="a cooperative grid launch (what grid.sync() needs)")
    p.add_argument("--buf", action="append", default=[], metavar="NAME:DWORDS",
                   help="a zeroed int32 buffer (repeatable)")
    p.add_argument("--args", default="",
                   help="with --buf: a comma list of buffer names / ints / "
                        "floats; alone: @args.json or a JSON args_spec list")
    from kernelbox import plan_args as _pa
    _pa.add_flags(p)
    p.add_argument("--define", action="append", default=[],
                   metavar="NAME[=VALUE]", help="NVRTC -D for a .cu target")
    p.add_argument("--no-fast-math", action="store_true",
                   help="a .cu target compiles with --use_fast_math by default; "
                        "this compiles it IEEE (no fast math)")
    p.add_argument("--expect", action="append", default=[], metavar="KEY=FILE",
                   help="compare an output on the worker with FILE (raw "
                        "bytes, or .npy); KEY: a --buf name, or an args_spec "
                        "parameter index (2 or arg2)")
    p.add_argument("--atol", type=float, default=None,
                   help="the --expect tolerance (default 1e-5); with a plan it "
                        "also outranks the plan's [expected] tolerances")
    p.add_argument("--rtol", type=float, default=None,
                   help="as --atol (default 1e-5)")
    p.add_argument("--bench", action="store_true",
                   help="also time it (GPU events, L2 prepared per iteration)")
    p.add_argument("--benchtime", type=float, default=None,
                   help=f"seconds of timed launches (implies --bench; "
                        f"default {DEFAULT_BENCHTIME_S})")
    p.add_argument("--warmup", type=int, default=10)
    add_l2_args(p)
    add_timing_args(p)
    p.add_argument("--bytes", type=int, default=None, metavar="N",
                   help="bytes the kernel moves to and from DRAM per launch: "
                        "prints GB/s and the percent of the GPU's copy roof "
                        "and DRAM peak (kbox_help('machine'))")
    p.add_argument("--power-raw", dest="power_raw", default=None, metavar="FILE",
                   help="also return the power readings themselves "
                        "(benchmark.power \"raw\") and write them to FILE as JSON: "
                        "every NVML reading of the timed window with its host "
                        "time, energy, SM clock and throttle bits")
    add_phased_args(p)
    p.add_argument("--head", type=int, default=8,
                   help="elements of each output to print (0 = the hash only)")
    add_boundary_args(p)
    p.add_argument("--keep-warm-s", dest="keep_warm_s", type=keep_warm_seconds, default=None,
                   metavar="SECONDS", help=keep_warm_help())
    p.add_argument("--eval-timeout", dest="eval_timeout_s", type=float,
                   default=None,
                   help="per-launch watchdog in seconds (default: the "
                        f"worker's {WORKER_DEFAULT_EVAL_TIMEOUT_S:g} s; the "
                        "server caps background callers)")
    p.add_argument("--json", action="store_true",
                   help="print {summary, response}: the compact result and "
                        "the server's full reply")
    p.add_argument("--dry-run", dest="dry_run", action="store_true",
                   help="print the run_cubin_batch request (cubin bytes "
                        "elided) and exit without calling the boundary")
    p.add_argument("--emit-request", dest="emit_request", default=None,
                   metavar="FILE",
                   help="write the whole run_cubin_batch request (cubin "
                        "bytes included; '-' = stdout) and exit with no GPU "
                        "work; it passes the live run's limits from the "
                        "boundary's server_status, else the built-in "
                        "defaults (stderr says which). Its items (and gpu_type) are "
                        "the arguments of the KernelBox MCP's "
                        "submit_cubin_batch or run_cubin_batch. With "
                        "--plan-file it converts a KernelScope TOML launch "
                        "plan for an MCP caller; --bench adds the dither's "
                        "reference and twin items unless --no-dither")
    return p


# The longest --keep-warm-s: the server's modal_sandbox.GPU_WARM_MAX_S, which refuses past it (a
# test pins the two together; the client never imports modal_sandbox, which imports modal).
KEEP_WARM_MAX_S = 600


def keep_warm_seconds(text: str) -> int:
    """argparse type of --keep-warm-s: what KernelBox takes, a whole number of seconds 0..600."""
    t = str(text).strip()
    if not t.isdigit() or int(t) > KEEP_WARM_MAX_S:
        raise argparse.ArgumentTypeError(
            f"must be a whole number of seconds from 0 to {KEEP_WARM_MAX_S}, got {text!r}")
    return int(t)


def keep_warm_help() -> str:
    from kerneltools.gpu_catalog import IDLE_STOP_NOTE
    return (f"keep the GPU warm this many seconds after the run, 0..{KEEP_WARM_MAX_S} (0 and 1 let "
            "it go at once: Modal keeps it about 2 s); sent as keep_warm_s with the batch, on the "
            "trusted posture of a Modal boundary. Idle time is billed at the GPU's price, and the "
            f"command prints one run's cost on stderr. {IDLE_STOP_NOTE}")


def add_boundary_args(p, *, priority_default: str | None = "background") -> None:
    """Boundary flags shared with ``kbox sass ab --remote``, which passes
    ``priority_default=None`` so a local A/B sees (and refuses) them."""
    p.add_argument("--boundary", default=None,
                   help="the named KernelBox MCP boundary (default: "
                        "KBOX_MCP_BOUNDARY, else the registry default)")
    p.add_argument("--gpu-type", dest="gpu_type", default=None,
                   help="the server's gpu_type (default: its own; a cubin that GPU cannot "
                        "load is refused before any GPU work, naming the cheapest that can)")
    p.add_argument("--priority", choices=PRIORITIES, default=priority_default,
                   help="background (default): queue behind interactive "
                        "work; none: send no hint, the token's class decides")
    p.add_argument("--call-timeout", dest="call_timeout_s", type=float,
                   default=None,
                   help="seconds to wait for the reply (default: "
                        "KBOX_MCP_CALL_TIMEOUT_S, else the server's GPU task "
                        "timeout + 120, at least 240)")
    p.add_argument("--no-whole-step", dest="whole_step", action="store_false",
                   help="do not declare this call your whole step (by default "
                        "it is: its results alone let you resume, so a server "
                        "with a short lane runs it ahead of queued campaign "
                        "batches)")


def add_l2_args(p) -> None:
    """``--l2-start`` / ``--l2-mode``: the L2 state each timed launch starts from."""
    g = p.add_mutually_exclusive_group()
    g.add_argument("--l2-start", dest="l2_start", choices=L2_STARTS, default=None,
                   help="the L2 state each timed sample starts from (default: "
                        "the server's, full-clean); warm and none chain "
                        "launches by default (kbox_help('l2_start'))")
    g.add_argument("--l2-mode", dest="l2_mode", choices=L2_MODES, default=None,
                   help="the older spelling: the L2 preparation before each "
                        "timed sample (memset_read = full-clean)")


def l2_start_of(a) -> str:
    """The asked L2 start; the server's default (full-clean) when none."""
    from rsi_core.l2_policy import resolve_l2
    if getattr(a, "l2_start", None):
        return resolve_l2({"l2_start": a.l2_start})[0]
    if getattr(a, "l2_mode", None):
        return resolve_l2({"l2_mode": a.l2_mode})[0]
    return "full-clean"


def add_timing_args(p) -> None:
    p.add_argument("--launches", default=None, metavar="N|auto",
                   help="launches per timed sample, back to back between one "
                        "event pair; stats are per launch. Default, on a "
                        "server that takes it: auto (a ~200 us sample) under "
                        "--l2-start warm or none, else 1 (under full-clean "
                        "only a chain's first launch starts clean). 1 = one "
                        "launch per pair, timed on the GPU's ~2 us completion "
                        "tick")
    p.add_argument("--launch-window-us", dest="launch_window_us", type=float,
                   default=None,
                   help="auto's target sample length in us (default 200); "
                        "giving it asks for auto")
    p.add_argument("--no-dither", dest="dither", action="store_false",
                   default=True,
                   help="time one launch per event pair without the phase "
                        "dither. By default such timings run a 1-3 tick "
                        "spin first inside the event pair plus a reference "
                        "item (the spin alone): the mean then resolves "
                        "below the GPU's ~2 us completion tick, whose phase "
                        "is otherwise locked (kbox_help('machine'), "
                        "kernelbox.phase_dither)")
    p.add_argument("--no-verify", dest="verify", action="store_false",
                   default=True,
                   help="skip the checked launch after the timed ones (by "
                        "default an output it leaves at its start state, or "
                        "that fails --expect, withholds the timings; outputs "
                        "that change run to run only warn)")
    p.add_argument("--no-power", dest="power", action="store_false",
                   default=True,
                   help="do not sample the GPU's power during the timed "
                        "launches (benchmark.power false; by default a server "
                        "with it samples NVML on its own thread and reports a "
                        "few numbers per timed item)")


def parse_launches(v):
    if v is None or v == "auto":
        return v
    try:
        n = int(v)
    except (TypeError, ValueError):
        raise RemoteRunError("spec", f"--launches {v!r}: expected an int "
                             "1..1024 or auto") from None
    if not 1 <= n <= 1024:
        raise RemoteRunError("spec", "--launches must be 1..1024 or auto")
    return n


def timing_options(a, caps: dict) -> dict:
    """Benchmark keys from the timing flags. An explicit ask the server
    cannot honour is refused; the defaults are dropped on an older server."""
    launches = parse_launches(getattr(a, "launches", None))
    window = getattr(a, "launch_window_us", None)
    verify = getattr(a, "verify", True)
    out = {}
    has_launches = caps.get("run_cubin_bench_launches") is True
    has_verify = caps.get("run_cubin_bench_verify") is True
    if launches is not None or window is not None:
        if not has_launches:
            raise RemoteRunError(
                "spec", "--launches/--launch-window-us: this server times one "
                "launch per event pair (no capability run_cubin_bench_launches)",
                hint="drop the flag, or use a server deployed after the "
                     "bench-integrity change")
    if window is not None and not 10 <= window <= 100000:
        raise RemoteRunError("spec", "--launch-window-us must be in [10, 100000]")
    if has_launches:
        if launches is None and (window is not None
                                 or l2_start_of(a) in CHAIN_KEEPS_L2):
            launches = DEFAULT_LAUNCHES
        if launches is not None:
            out["launches"] = launches
        if window is not None:
            out["launch_window_us"] = float(window)
    if not verify:
        if not has_verify:
            raise RemoteRunError("spec", "--no-verify: this server has no "
                                 "benchmark check to skip (no capability "
                                 "run_cubin_bench_verify)")
        out["verify"] = False
    out.update(power_options(a, caps))
    return out




#: the phased timing flags: (flag word, settings key, what it sets)
PHASE_FLAGS = (
    ("pre", "pre_ms", "the longest the pre phase waits for power and temperature to settle"),
    ("idle", "idle_ms", "the idle warm-up before the measured phase (0: none)"),
    ("measure", "measure_ms", "the measured phase"),
    ("interval", "interval_ms", "each interval of the measured phase (0: one interval)"),
    ("post", "post_ms", "the cool-down reads after the measured phase"),
)


def add_phased_args(p) -> None:
    """``--phased`` and one flag per phased setting."""
    g = p.add_argument_group(
        "phased timing (benchmark.phased; bounds and defaults: the server's capability "
        "run_cubin_phased_timing)")
    g.add_argument("--phased", action="store_true",
                   help="time the kernel in phases: a settle wait, an idle warm-up, the "
                        "launches back to back cut into intervals, each with its GPU time "
                        "and the board's power, clocks and temperature, then a cool-down "
                        "(implies --bench; the server's defaults unless a --phase-* flag "
                        "sets a key; --power-raw also writes the intervals and the series)")
    for word, key, what in PHASE_FLAGS:
        g.add_argument(f"--phase-{word}-ms", dest=f"phase_{word}_ms", type=int, default=None,
                       metavar="MS", help=f"{what}, in ms (implies --phased)")
    g.add_argument("--phase-dev", dest="phase_dev", default=None, metavar="JSON",
                   help="a dev deploy's measurement knobs (benchmark.phased_dev, only on a "
                        "server with phased_dev_caps): a JSON object of trailing_us, poll_ms, "
                        "poll_extra, sampled_queries, markers, pause_sampler, extra_module, "
                        "idle_mode, host_gap_ms, boundary, and the test hooks stall, sigstop, "
                        "force_refill, readback, counts")


def phased_request(a):
    """``benchmark.phased`` from the flags: None without them, True for the server's defaults,
    else the keys the flags set."""
    keys = {key: getattr(a, f"phase_{word}_ms") for word, key, _what in PHASE_FLAGS
            if getattr(a, f"phase_{word}_ms", None) is not None}
    if keys:
        return keys
    if getattr(a, "phased", False) or getattr(a, "phase_dev", None):
        return True
    return None


def phased_block(a, asked, caps: dict | None) -> dict:
    """The benchmark block of a phased item: the warm-up, ``phased``, and the verify, power and
    dev keys. The keys phased timing refuses are refused here with the server's reasons."""
    from kerneltools import phased as _phased
    if a.benchtime is not None:
        raise RemoteRunError("spec", "--benchtime cannot go with --phased: the measured "
                                     "phase's length is --phase-measure-ms")
    if getattr(a, "launches", None) is not None \
            or getattr(a, "launch_window_us", None) is not None:
        raise RemoteRunError("spec", f"--launches/--launch-window-us cannot go with --phased: "
                                     f"{_phased.REFUSED['launches']}")
    if getattr(a, "l2_mode", None) or (getattr(a, "l2_start", None)
                                       and a.l2_start not in _phased.L2_STARTS):
        raise RemoteRunError("spec", "--l2-mode and --l2-start other than warm cannot go with "
                                     f"--phased: {_phased.REFUSED['l2_mode']}")
    if a.warmup < 0:
        raise RemoteRunError("spec", "--warmup must be >= 0")
    b = {"warmup": a.warmup, _phased.REQUEST_KEY: asked}
    if caps is None:
        return b
    spec = caps.get(_phased.CAPABILITY)
    if not isinstance(spec, dict):
        raise RemoteRunError(
            "spec", f"--phased: this server has no phased timing (no capability "
                    f"{_phased.CAPABILITY})", hint="use a KernelBox deployed with phased timing")
    try:
        settings = _phased.check_bench(b, spec=spec)
    except _phased.PhasedError as e:
        raise RemoteRunError("spec", str(e)) from None
    if not getattr(a, "verify", True):
        b["verify"] = False
    b.update(power_options(a, caps))
    if getattr(a, "phase_dev", None):
        try:
            dev = json.loads(a.phase_dev)
        except ValueError as e:
            raise RemoteRunError("spec", f"--phase-dev is not JSON: {e}") from None
        # the server's own check, so a malformed knob or hook is refused before a dispatch;
        # whether the server has phased_dev_caps at all only the server knows
        from kernelbox._run_bench_spec import check_dev
        try:
            check_dev(dev, allowed=True, label="--phase-dev", settings=settings)
        except ValueError as e:
            raise RemoteRunError("spec", str(e)) from None
        b["phased_dev"] = dev
    return b


def power_options(a, caps: dict) -> dict:
    """``--no-power``/``--power-raw`` keys, only for a server with the
    capability; ``--power-raw`` to an older one is refused."""
    from kernelbox import power_sampler as _power
    has = caps.get(_power.CAPABILITY) is True
    out = {}
    if not getattr(a, "power", True) and has:
        out[_power.REQUEST_KEY] = False
    if getattr(a, "power_raw", None):
        if not getattr(a, "power", True):
            raise RemoteRunError("spec", "--power-raw and --no-power: pick one")
        if not has:
            raise RemoteRunError("spec", "--power-raw: this server samples no power "
                                 f"(no capability {_power.CAPABILITY})")
        out[_power.REQUEST_KEY] = _power.RAW_VALUE
    return out


def benchmark_block(a, caps: dict | None = None) -> dict | None:
    """The item's benchmark block from the flags, against ``caps``."""
    asked = phased_request(a)
    if asked is not None:
        return phased_block(a, asked, caps)
    if not (a.bench or a.benchtime is not None):
        return None
    bt = DEFAULT_BENCHTIME_S if a.benchtime is None else a.benchtime
    if not 0 < bt <= 10:
        raise RemoteRunError("spec", "--benchtime must be in (0, 10] seconds")
    if a.warmup < 0:
        raise RemoteRunError("spec", "--warmup must be >= 0")
    b = {"benchtime": bt, "warmup": a.warmup}
    if getattr(a, "l2_start", None):
        b["l2_start"] = a.l2_start
    elif a.l2_mode:
        b["l2_mode"] = a.l2_mode
    if caps is not None:
        b.update(timing_options(a, caps))
    return b


def elide(obj):
    """The request with cubins and long inline data shortened, for printing."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k == "cubins" and isinstance(v, list):
                out[k] = [f"<cubin: {len(x) * 3 // 4 - (len(x) - len(x.rstrip('=')))} bytes>"
                          if isinstance(x, str) else x for x in v]
            elif k in ("data_b64", "kernel_source") and isinstance(v, str) \
                    and len(v) > 200:
                out[k] = f"<{len(v)} chars>"
            else:
                out[k] = elide(v)
        return out
    if isinstance(obj, list):
        return [elide(x) for x in obj]
    return obj


def dithers(bench: dict | None, *, flag: bool = True) -> bool:
    """Does the block time one launch per event pair, so the dither applies? Never for a
    phased block, whose launches run back to back (PHASED_TIMING.md §5.3)."""
    return (bool(flag) and isinstance(bench, dict) and bench.get("launches", 1) == 1
            and "phased" not in bench)


def dither_items(a, item: dict, caps: dict | None = None) -> tuple:
    """``([item], note)``, or ``([dithered, reference, null twin], None)``
    for a one-launch item without ``--no-dither``. ``note`` says why an item
    stays undithered, or why the twin could not be built."""
    if not dithers(item.get("benchmark"), flag=getattr(a, "dither", True)):
        return [item], None
    from kernelbox import phase_dither as pd
    note = None
    try:
        items = list(pd.prepare(item, twin=True))
    except pd.DitherError as e:
        try:
            items = list(pd.prepare(item))
        except pd.DitherError as e2:
            return [item], str(e2)
        note = f"the null twin could not be built: {e}"
    if (caps or {}).get("run_cubin_bench_samples") is True:
        for it in items:
            it["benchmark"]["samples"] = True
    return items, note


def run(a) -> tuple:
    """``(exit code, summary or refusal dict, full reply or None)``."""
    if a.emit_request is not None:
        # an empty path is falsy and must not fall through to a real run;
        # '-' beside --json would put two documents on stdout
        if not a.emit_request:
            raise RemoteRunError("spec", "--emit-request needs a file, or - "
                                 "for stdout")
        if a.emit_request == "-" and a.json:
            raise RemoteRunError("spec", "--emit-request - and --json both "
                                 "write stdout: give --emit-request a file")
    # The run's Remote is made at its first use, or earlier only when a symbolic grid whose arch's
    # GPUs differ in SM count needs the server's default GPU (plan_args.implicit_num_sms): the
    # plan's own errors still come first, but the checks after the grid is sized, the target's
    # own among them, then come after that read (SASS_EDITING.md). An emitted request asks the
    # boundary, with or
    # without --dry-run, and when none answers it falls back to the catalog's default, as its
    # limits fall back to the built-in ones; a plain dry run asks no server and takes that default.
    from kernelbox import plan_args as pa
    made = []

    def remote_now() -> "Remote":
        if not made:
            made.append(Remote(a.boundary, priority=a.priority, gpu_type=a.gpu_type,
                               timeout_s=a.call_timeout_s, whole_step=a.whole_step,
                               keep_warm_s=a.keep_warm_s))
        return made[0]
    emit_made = []          # the emitted request's one Remote, or the error making it raised
    handed = []             # emit_capabilities took it over (and keeps it: the reported case)

    def emit_remote() -> "Remote":
        # an emitted request's one Remote (emit_capabilities' own), made when first
        # wanted and tried once: one that could not be made is not tried again
        if not emit_made:
            try:
                emit_made.append(Remote(a.boundary, priority=a.priority, gpu_type=a.gpu_type,
                                        timeout_s=min(a.call_timeout_s or 30.0, 30.0),
                                        whole_step=a.whole_step))
            except Exception as e:              # noqa: BLE001 — each caller falls back on it
                emit_made.append(e)
        if isinstance(emit_made[0], Exception):
            raise emit_made[0]
        return emit_made[0]

    def emit_capabilities_remote() -> "Remote":
        # only emit_capabilities calls this: it keeps the Remote it is given
        handed.append(1)
        return emit_remote()
    if a.emit_request is not None:
        served = _emit_served(emit_remote)
    elif a.dry_run:
        served = pa.CATALOG_DEFAULT
    else:
        def served():
            return remote_now().served_catalog()
    taken = []              # the run itself took the Remote, and closes it

    def run_remote() -> "Remote":
        taken.append(1)
        return remote_now()
    try:
        return _run(a, served, run_remote, emit_remote, emit_capabilities_remote)
    finally:
        # a Remote only the served-catalog read made (a refused plan): closed here, once
        if made and not taken:
            made[0].close()
        # the served-catalog read's Remote, on a path where emit_capabilities never took it
        # (a refused plan): closed here, as _emit_served closed its own before
        if emit_made and not handed and not isinstance(emit_made[0], Exception):
            emit_made[0].close()


def _emit_served(emit_remote):
    """An emitted request's served catalog: a function that reads the boundary's gpu_catalog
    reply through the request's one Remote (``emit_remote()``, which emit_capabilities uses too),
    or gives plan_args.CATALOG_DEFAULT when no boundary answers, inside the same kind of handler
    as emit_capabilities, whose limits fall back to the built-in defaults the same way."""
    from kernelbox import plan_args as pa

    def read():
        try:
            cat = emit_remote().call("gpu_catalog", {})
        except Exception:                       # noqa: BLE001 — no answer: the catalog's default
            return pa.CATALOG_DEFAULT
        return cat if isinstance(cat, dict) else pa.CATALOG_DEFAULT
    return read


def _emit_count_check(a, emit_remote) -> None:
    """An emitted request that names a GPU of an arch whose GPUs differ in SM count is refused,
    as the live run's preflight refuses it, when its boundary serves that GPU with another count
    (gpu_catalog.served_count_refusal). One that no boundary answers keeps the catalog's count."""
    from kerneltools.gpu_catalog import served_count_refusal, sm_count_row
    if not sm_count_row(a.gpu_type):
        return
    try:
        cat = emit_remote().call("gpu_catalog", {})
    except Exception:                           # noqa: BLE001 — no answer: the catalog's count
        return
    refusal = isinstance(cat, dict) and served_count_refusal(cat, a.gpu_type)
    if refusal:
        raise RemoteRunError("gpu-count", refusal)


def _run(a, served, remote_now, emit_remote, emit_capabilities_remote) -> tuple:
    """The run, given its Remote makers: ``remote_now`` (the live run's), ``emit_remote`` (an
    emitted request's, for a read that leaves it to run()'s cleanup) and
    ``emit_capabilities_remote`` (the same Remote, for emit_capabilities, which keeps it)."""
    pl = plan_launch(a, a.target, expected=True, served=served)
    if pl is None and (a.grid is None or a.block is None):
        raise RemoteRunError("spec", "--grid and --block are required (or "
                             "--plan-file K.toml, whose launch gives them)")
    try:
        fields, kernel = read_target(
            a.target, kernel=(pl or {}).get("symbol") or a.kernel,
            defines=parse_defines(a.define),
            math="ieee" if getattr(a, "no_fast_math", False) else None)
        if pl is not None:
            print_plan_notes(pl)
            a.cooperative = pl["cooperative"]
            launch = launch_from_plan(pl, ship_bytes=True)
        else:
            launch = launch_from_cli(a.buf, a.args, grid=a.grid, block=a.block,
                                     smem=a.smem or 0)
        if a.head < 0:
            raise RemoteRunError("spec", "--head must be >= 0")
        output_returns(launch, head=a.head)
        attach_expected(launch, a.expect,
                        atol=1e-5 if a.atol is None else a.atol,
                        rtol=1e-5 if a.rtol is None else a.rtol)
        if pl is not None:
            attach_plan_expected(launch, pl, a.expect, atol=a.atol, rtol=a.rtol)
    finally:
        if pl is not None and pl.get("expected_dir"):
            shutil.rmtree(pl["expected_dir"], ignore_errors=True)
    if a.bytes is not None and (a.bytes <= 0 or not (a.bench or a.benchtime
                                                     or phased_request(a) is not None)):
        raise RemoteRunError("spec", "--bytes needs --bench and a positive "
                             "byte count")
    parse_launches(a.launches)
    if a.dry_run or a.emit_request is not None:
        # --dry-run asks no server; --emit-request asks server_status (no GPU
        # work) so the request carries what a live run would send
        from kerneltools import phased as _phased
        dry_caps = {"run_cubin_bench_launches": True,
                    "run_cubin_bench_verify": True,
                    POWER_CAPABILITY: True,
                    # the local schema stands in for the server's
                    _phased.CAPABILITY: _phased.schema()}
        limits_from = None
        if a.emit_request is not None:
            _emit_count_check(a, emit_remote)
            dry_caps, limits_from = emit_capabilities(a, dry_caps, emit_capabilities_remote)
        item = make_item(fields, launch, eval_timeout_s=a.eval_timeout_s,
                         benchmark=benchmark_block(a, dry_caps),
                         cooperative=a.cooperative)
        items, _note = dither_items(
            a, item, dry_caps if limits_from and item.get("benchmark") else None)
        check_call_inline(launch, items)
        req = {"items": items, **({"gpu_type": a.gpu_type} if a.gpu_type else {}),
               **({"priority": "background"} if a.priority == "background" else {}),
               **({"whole_step": True} if a.whole_step else {}),
               **({"keep_warm_s": a.keep_warm_s} if a.keep_warm_s is not None else {})}
        if a.emit_request is not None:
            check_limits(items, dry_caps)
            n_off = sum(tma_offset_maps(it) for it in items)
            if n_off and dry_caps.get("run_cubin_tma_offset") is not True:
                # the run's own gate, failing closed: an unknown capability
                # is none; the submitter checks the tma_offset_maps echo
                known = not limits_from.startswith(EMIT_DEFAULTS_FROM)
                raise RemoteRunError(
                    "capability", f"{n_off} tensor map(s) start at an offset "
                    "into their buffer, and "
                    + (f"{limits_from} lists no run_cubin_tma_offset"
                       if known else
                       "the server's capabilities could not be read "
                       f"({limits_from})")
                    + ": an older worker would encode each map at the "
                    "buffer's base",
                    hint="select a reachable current KernelBox MCP boundary "
                         "(--boundary NAME), or give each map a [buffers] "
                         "tensor of its own")
            check_mix_capability(items, dry_caps)
            fit_seed_digests(items, dry_caps)
            return 0, {"dry_run": True, "emit_request": a.emit_request,
                       "limits_from": limits_from, "request": req}, None
        return 0, {"dry_run": True, "boundary": a.boundary,
                   "request": elide(req)}, None
    remote = remote_now()
    try:
        bench = benchmark_block(a, remote.capabilities()
                                if (a.bench or a.benchtime is not None
                                    or phased_request(a) is not None) else None)
        item = make_item(fields, launch, eval_timeout_s=a.eval_timeout_s,
                         benchmark=bench, cooperative=a.cooperative)
        items, note = dither_items(a, item, remote.capabilities()
                                   if item.get("benchmark") else None)
        for it in items[1:]:
            b = it.get("benchmark") or {}
            if b.get("power") == "raw":
                b.pop("power")          # the default: on, no readings
        check_call_inline(launch, items)
        env = remote.run_batch(items, **exec_host_kw(launch))
        if getattr(a, "power_raw", None) and env.get("results"):
            fetch_power_raw(remote, env["results"][0], a.power_raw)
        s = summarize(env, items[0], launch, remote, kernel=kernel or "(auto)",
                      head=a.head, nbytes=a.bytes,
                      reference=env["results"][1] if len(items) > 1 else None,
                      twin=(env["results"][2] if len(items) > 2 else
                            {"not_built": note} if len(items) == 2 else None),
                      dither_note=note)
    finally:
        remote.close()
    if fields.get("cubins"):
        s["schedule"] = schedule_verdict(decode_bytes(fields["cubins"][0]))
    return (0 if s["ok"] else 1 if s["status"] == "mismatch" else 2), s, env


def fetch_power_raw(remote, result: dict, path: str) -> None:
    """``--power-raw FILE``: write the timed item's power readings as JSON.
    A failure is a warning: the run's result stands."""
    from kernelbox import power_sampler as _power
    b = result.get("benchmark") if isinstance(result, dict) else None
    p = b.get(_power.RESULT_KEY) if isinstance(b, dict) else None
    raw = p.get(_power.RAW_RESULT_KEY) if isinstance(p, dict) else None
    try:
        if not isinstance(raw, dict):
            raise ValueError("the result carries no power readings ("
                             + power_line(p) + ")")
        if "data" in raw:
            body = _power.decode_raw(raw)
        elif isinstance(raw.get("artifact"), dict) and raw["artifact"].get("id"):
            body = _artifact_item(remote, raw["artifact"]["id"], raw.get("item"))
        else:
            raise ValueError(str(raw.get("unavailable") or raw))
        phased = b.get("phased") if isinstance(b, dict) else None
        if isinstance(phased, dict) and "schema" in phased:
            # a phased item's file holds its intervals beside the series (PHASED_TIMING.md §5.2)
            body = {"series": body, "phased": phased}
        rows = body.get("rows", ((body.get("series") or {}).get("polled") or {}).get("rows"))
        with open(path, "w") as f:
            json.dump(body, f)
        print(f"kbox run: wrote {rows} power readings to {path}",
              file=sys.stderr)
    except (OSError, ValueError, TypeError, AttributeError, KeyError,
            RemoteRunError) as e:
        print(f"kbox run: WARNING: --power-raw {path}: {e}", file=sys.stderr)


def _artifact_item(remote, artifact_id: str, item) -> dict:
    chunks, offset = [], 0
    while True:
        page = remote.call("artifact_read", {"artifact_id": artifact_id,
                                             "offset": offset,
                                             "max_bytes": 4 << 20,
                                             "decode_json": False})
        if not isinstance(page, dict) or "content" not in page:
            raise ValueError(f"artifact_read {artifact_id} answered {str(page)[:200]}")
        chunks.append(page["content"])
        offset += int(page.get("bytes") or 0)
        if page.get("eof") or not page.get("bytes"):
            break
    return decode_artifact_item(json.loads("".join(chunks)), item,
                                label=f"artifact {artifact_id}")


def schedule_verdict(cubin: bytes) -> dict:
    """The verdict store's word on a cubin (no record: unverified). A store that fails, or a libidwalk
    that cannot walk the verifier's trees, reads unverified with its text, so the finished run's
    summary still prints."""
    from kerneltools import sassedit as _se_api
    from rsi_core.idwalk import Unusable     # kerneltools imports rsi_core, so it is here too
    try:
        v = _se_api.cubin_verdict(cubin)
    except (OSError, ValueError, Unusable) as e:
        return {"state": "unverified", "line": "unverified (verdict store: %s)" % e,
                "header": _se_api.verdict_header({"state": "unverified",
                                                  "sha256": hashlib.sha256(cubin).hexdigest(),
                                                  "why": "verdict store: %s" % e})}
    return {"state": v["state"], "line": _se_api.verdict_line(v), "header": _se_api.verdict_header(v)}


# --emit-request's capabilities when no boundary answers: a current server's
EMIT_DEFAULT_CAPS = {"run_cubin_bench_launches": True,
                     "run_cubin_bench_verify": True,
                     "run_cubin_bench_samples": True,
                     POWER_CAPABILITY: True,
                     # this kbox's own seed vocabulary (meta._seed_tuning_names)
                     "run_cubin_seed_tuning": ["fast", "wrap", "fast:mix"],
                     # sha256 only: a server may not check another digest
                     "run_cubin_seed_digests": ["sha256"]}


EMIT_DEFAULTS_FROM = "kbox's built-in defaults"


def emit_capabilities(a, fallback: dict, make_remote=None) -> tuple:
    """``(caps, where from)``: the boundary's capabilities, else the defaults. ``make_remote``
    gives the request's one Remote, which a served-catalog read may have made already."""
    try:
        remote = make_remote() if make_remote is not None else Remote(
            a.boundary, priority=a.priority, gpu_type=a.gpu_type,
            timeout_s=min(a.call_timeout_s or 30.0, 30.0), whole_step=a.whole_step)
        caps = remote.capabilities()
        if not caps:
            raise RemoteRunError("echo", "server_status listed no capabilities")
        try:
            name = remote.mcp.current_boundary_name()
        except Exception:                       # noqa: BLE001 — words only
            name = None
        return caps, (f"the {name} boundary's server_status" if name
                      else "the boundary's server_status")
    except Exception as e:                      # noqa: BLE001 — fall back
        why = str(e).splitlines()[0][:200] if str(e) else type(e).__name__
        return dict(fallback, **EMIT_DEFAULT_CAPS), (
            f"{EMIT_DEFAULTS_FROM} (no boundary answered: {why})")


def emit_request(req: dict, path: str, limits_from: str | None = None) -> int:
    """``--emit-request``: the request as JSON to ``path`` (``-``: stdout only)."""
    text = json.dumps(req, separators=(",", ":"))
    if path == "-":
        print(text)
    else:
        try:
            with open(path, "w") as f:
                f.write(text + "\n")
        except OSError as e:
            print(f"error [spec]: --emit-request {path}: {e}", file=sys.stderr)
            return 2
    n = len(req.get("items") or [])
    print(f"kbox run: wrote the run_cubin_batch request ({n} item"
          f"{'' if n == 1 else 's'}) to {'stdout' if path == '-' else path}; "
          "pass its items (and gpu_type) to the KernelBox MCP's "
          "submit_cubin_batch or run_cubin_batch", file=sys.stderr)
    if limits_from:
        print(f"kbox run: limits and capabilities from {limits_from}",
              file=sys.stderr)
    return 0


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        rc, s, env = run(a)
    except RemoteRunError as e:
        if a.json:
            print(json.dumps({"summary": e.to_payload(), "response": None}))
        else:
            print(f"error [{e.stage}]: {e}", file=sys.stderr)
            if e.hint:
                print(f"hint: {e.hint}", file=sys.stderr)
        return 2
    if s.get("emit_request"):
        rc = emit_request(s["request"], s["emit_request"], s.get("limits_from"))
        if a.json and rc == 0:
            print(json.dumps({"summary": {
                "emit_request": s["emit_request"],
                "items": len(s["request"].get("items") or []),
                "limits_from": s.get("limits_from")},
                "response": None}))
        return rc
    if a.json:
        if isinstance(s, dict) and s.get("ok") is False and rc == 0:
            rc = 2
        # the reply carries the server's own words: redact every string
        print(json.dumps(redact_tree({"summary": s, "response": env}), default=str))
    elif s.get("dry_run"):
        print(json.dumps(s["request"], separators=(",", ":")))
    else:
        print("\n".join(render(s)))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())


def keep_apart(items, caps) -> None:
    """Ask a session of its own for every item of a batch that puts a reference beside the cubin
    it judges or times, on a KernelBox that knows ``own_session``: a grouping box (Modal's warm
    class) would otherwise run them in one CUDA context, whose local memory, shared memory and
    globals outlive a launch, so the edit could read what the reference left."""
    if (caps or {}).get("run_cubin_own_session") is True:
        for it in items:
            if isinstance(it, dict):
                it["own_session"] = True


def shared_session(results):
    """The index of the first result that says it ran in a grouped session beside other items,
    which :func:`keep_apart`'s batch must not, or None."""
    for i, r in enumerate(results or ()):
        g = r.get("group") if isinstance(r, dict) else None
        if isinstance(g, dict) and g.get("mode") == "grouped" and g.get("size") != 1:
            return i
    return None
