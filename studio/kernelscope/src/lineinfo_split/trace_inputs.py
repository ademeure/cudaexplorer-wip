"""The inputs of a value trace's launch, and the record of them a capture keeps.

Two bindings. The heuristic one seeds each spelled pointer type with the lis ramp
(:func:`seed_array`, the same fill runs and crossval use) and gives integer scalars the thread
count. The general one (:class:`GeneralSeeds`) builds the buffers a run of the same finalized
spec gets: pack groups as one literal output, measured tables as marker seeds, every other
buffer its bytes-free wire or its literal bytes. Both stay under the host seed cap
(``SEED_MAX_BYTES``) and the worker's buffer cap, and refuse by raising
:class:`trace_scan.TraceRefused`."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from rsi_core import tensormap

from . import abi, mcp_exec, sasspatch
from . import page_side as _page_side
from .kbox_client import KboxMcpError
from .mcp_exec import _SCALAR_NP
from .mcp_seeds import _ELEM_SPEC, SeedDigestRefusal, _zeros_sha256, compile_seeds, output_ptr
from .trace_scan import TraceRefused, _unsupported


# Integer buffers use the same (i + param index) lis ramp as runs/crossval.
# Changing their fill changes capture inputs (generator v2).
BUF_TYPES = {
    "float": ("float32", "f"), "double": ("float64", "d"),
    "int": ("int32", "i"), "unsigned int": ("int32", "i"),
    "long": ("int64", "i"),
    "unsigned": ("int32", "i"), "long long": ("int64", "i"),
    "unsigned long": ("int64", "i"), "unsigned long long": ("int64", "i"),
    "size_t": ("int64", "i"),
}


SCALAR_TYPES = {
    "int": "int32", "unsigned": "uint32", "unsigned int": "uint32",
    "long": "int64", "size_t": "uint64", "float": "float32",
    "double": "float64",
}


# Wider-than-16-bit integer scalars take thread count, as in the general binder.
NTHREAD_SCALARS = ("int", "unsigned", "unsigned int", "long", "size_t",
                    "long long", "unsigned long", "unsigned long long")


NP_OF = {"float32": np.float32, "float64": np.float64, "int32": np.int32, "int64": np.int64}


def buffer_cap_refusal(kernel: str, n_unpacked: int, groups) -> Optional[dict]:
    """The worker's per-launch buffer cap against this trace's buffers (probe output, one
    per unpacked buffer, one per pack group) -> a refusal naming the kernel, or None. The cap
    is the worker's own, read from kerneltools (``mcp_exec.worker_max_buffers``); without
    kerneltools, no check."""
    cap = mcp_exec.worker_max_buffers()
    total = 1 + n_unpacked + len(groups)
    if cap is None or total <= cap:
        return None
    packed = f" and {len(groups)} pack group(s)" if groups else ""
    return _unsupported(
        f"{kernel!r} needs {total} worker buffers — the trace's probe output "
        f"plus {n_unpacked} unpacked buffer parameter(s){packed} — and the "
        f"KernelBox worker takes at most {cap} per launch (kbox_protocol.h "
        "MAX_BUFS). Pack buffers into groups — the plan's [packs] table "
        "with per-argument pack/offset, or a request's args[i].pack — "
        "which the trace shares as a run does, or give the kernel fewer buffer parameters",
        buffers=n_unpacked, pack_groups=len(groups), cap=cap)


def spec_refusal(kernel: str, args_spec, sym: str) -> Optional[dict]:
    """A finalized general-ABI spec the dispatch cannot bind -> a refusal, or None: the
    run's own packing validator (a trace skips ``build_run_item``), then the buffer cap."""
    groups, n = set(), 0
    for a in args_spec or ():
        if a.get("kind") != "buffer":
            continue
        pk = a.get("pack")
        if isinstance(pk, dict) and pk.get("group") is not None:
            groups.add(pk["group"])
        else:
            n += 1
    if any(a.get("kind") == "tensor_map" for a in args_spec or ()):
        # Use run’s tensor-map bounds/parameter-cap gate.
        err = sasspatch._validate_tensor_maps(args_spec, sym)
        if err is not None:
            unbound = any(a.get("kind") == "tensor_map"
                          and "tensor_map" not in a for a in args_spec)
            return _unsupported(err.reason,
                                **({"code": "tensor_map_unbound"}
                                   if unbound else {}))
    if groups or _page_side.tables(args_spec):
        # Trace returns no data buffers: ignore inherited readback, but validate cross-row table rules.
        err = sasspatch._validate_args_spec(
            [dict(a, read_back=0) if a.get("kind") == "buffer" else a
             for a in args_spec], sym)
        if err is not None:
            return _unsupported(err.reason)
    return buffer_cap_refusal(kernel, n, groups)


def seed_array(kind: str, count: int, pi: int, np_dtype) -> np.ndarray:
    """A pointer parameter's seed: ``count`` elements of the lis fill, built in about its
    own size (a float pattern's 13-element period tiled, the integer ramp a slice at a time)
    with the one-pass formula's bytes (16M floats: under 0.1 s, from 4 s)."""
    if kind in ("f", "d"):
        ft = np.float32 if kind == "f" else np.float64
        period = (((np.arange(13, dtype=np.int64) + pi * 5) % 13).astype(ft)
                  * ft(0.5) + ft(0.5))
        return np.tile(period, -(-count // 13))[:count]
    if kind == "i":
        out = np.empty(count, dtype=np_dtype)
        step = 1 << 18
        for lo in range(0, count, step):
            hi = min(lo + step, count)
            out[lo:hi] = np.arange(lo + pi, hi + pi, dtype=np.int64).astype(np_dtype)
        return out
    return np.zeros(count, dtype=np_dtype)


def _env_bytes(name: str, default: int, hard_max: Optional[int] = None) -> int:
    """A positive byte count from the environment, else the default; clamped to ``hard_max``,
    so an operator cannot raise a memory cap past what the host holds. It reads the environment
    itself: the env registry's scan (rsi_core.env.literal_reads) follows a name only through a
    reader in the same file."""
    try:
        v = int(os.environ.get(name, "").strip() or default)
    except ValueError:
        return default
    if v <= 0:
        return default
    return min(v, hard_max) if hard_max is not None else v


# the host seed cap covers every trace buffer (and so crossval's evidence); peak storage is
# ~2x the seed bytes for fixed buffers and ~3x for packed groups, so the override is clamped
_SEED_HARD_MAX = 1 << 30
SEED_MAX_BYTES = _env_bytes("KSCOPE_TRACE_SEED_MAX_BYTES", 256 << 20, _SEED_HARD_MAX)


def _seed_cap_refusal(kernel: str, nbytes: List[int], what: str, fix: str) -> Optional[str]:
    """Why seeds of ``nbytes`` each would pass ``SEED_MAX_BYTES``, or None."""
    total = sum(nbytes)
    if total <= SEED_MAX_BYTES:
        return None
    return (f"{kernel!r} needs {total} bytes of seed data built on the host "
            f"({len(nbytes)} {what}), and a trace builds at most "
            f"{SEED_MAX_BYTES} (KSCOPE_TRACE_SEED_MAX_BYTES); nothing ran. {fix}")


def seed_bytes_refusal(kernel: str, elem_bytes: List[int], n_elem: int) -> Optional[str]:
    """Why ``n_elem``-element seeds of ``elem_bytes`` per entry would pass
    ``SEED_MAX_BYTES``, or None; asked before any seed is built."""
    return _seed_cap_refusal(
        kernel, [n_elem * b for b in elem_bytes],
        f"pointer buffer(s) of {n_elem} elements, one per launched thread",
        "Launch fewer threads")


def scalar_value(t: str, nthreads: int):
    return nthreads if t in NTHREAD_SCALARS else 1


@dataclasses.dataclass
class Seeded:
    """The item's outputs (output 0 is the probe) and what the document records of their
    inputs."""
    outputs: List[dict]
    seed_expects: List[dict]                   # per output, the seed echo it must return
    n_elem: int
    params: Optional[List[Tuple[str, str]]]    # the parameters the launch description names
    kparams: List[Optional[dict]] = dataclasses.field(default_factory=list)
    seed_shas: List[dict] = dataclasses.field(default_factory=list)
    arg_ident: List[dict] = dataclasses.field(default_factory=list)   # general: input_model args
    placed_req: Dict[int, str] = dataclasses.field(default_factory=dict)
    groups_at: Dict[int, str] = dataclasses.field(default_factory=dict)
    ps_req: Optional[dict] = None
    tma_offset_maps: int = 0
    # param -> (output, byte offset) of every buffer, hidden rows too (an L2 window names one)
    buf_out: Dict[int, Tuple[int, int]] = dataclasses.field(default_factory=dict)

    def add(self, entry: dict, expect: dict) -> int:
        """Append one output and its seed echo -> its index."""
        self.seed_expects.append(expect)
        self.outputs.append(entry)
        return len(self.outputs) - 1


def seed_heuristic(nthreads: int, enc, buffers, seeded: Seeded) -> None:
    """One lis-ramp output per pointer parameter; integer scalars carry the thread count."""
    out_index = {pi: 1 + bi for bi, (pi, _b) in enumerate(buffers)}
    seeded.buf_out.update((pi, (oi, 0)) for pi, oi in out_index.items())
    for pi, base in buffers:
        dtype_name, kind = BUF_TYPES[base]
        arr = seed_array(kind, seeded.n_elem, pi, NP_OF[dtype_name])
        raw = np.ascontiguousarray(arr, dtype=NP_OF[dtype_name]).tobytes()
        # sibling captures prove equal inputs by this sha, not by trusting a shared formula
        seeded.seed_shas.append({"param": pi, "nbytes": len(raw),
                                 "sha256": hashlib.sha256(raw).hexdigest()})
        try:
            wire, exp = enc.seed(raw, out_index=len(seeded.outputs))
        except KboxMcpError as e:
            raise TraceRefused.mcp(e, f"staging the seed for param {pi}: {e}") from None
        seeded.add({"spec": f"{dtype_name};n={seeded.n_elem}", "seed": wire,
                    "return": {"mode": "none"}}, exp)
    for pi, (t, _name) in enumerate(seeded.params):
        if pi in out_index:
            seeded.kparams.append({"ptr": "output", "idx": out_index[pi]})
        else:
            seeded.kparams.append({"scalar": SCALAR_TYPES[t],
                                   "value": scalar_value(t, nthreads)})


class GeneralSeeds:
    """The general ABI's outputs, as a run of the same spec builds them, minus readback: pack
    members share one literal uint8 output (zero gaps, exact offsets; unpacking would change
    the run's memory domain and can pass the worker's buffer cap), a measured table rides a
    marker seed, every other buffer its bytes-free wire or its literal bytes."""

    def __init__(self, kernel: str, enc, args_spec: List[dict], seeded: Seeded):
        self.kernel, self.enc, self.spec, self.seeded = kernel, enc, args_spec, seeded
        self.plan = compile_seeds(args_spec, enc)
        self.packed_of, self.group_members, self.group_bytes = self.plan.pack_layout
        self.fast_of: dict = {}
        self.group_out: Dict[str, int] = {}
        self.member_sha: Dict[int, str] = {}
        self.buf_out = seeded.buf_out                   # param -> (output, byte offset)
        self.map_slots: List[Tuple[int, int]] = []      # (kparam slot, param) bound last
        self.ps_rows: List[dict] = []

    def build(self, target_arch: str) -> None:
        self._refuse_host_bytes()
        n_ctx = 1
        for pi, a in enumerate(self.spec):
            if a["kind"] == "tensor_map":
                # a map may name a hidden buffer row further on: bound once every output exists
                self.map_slots.append((len(self.seeded.kparams), pi))
                self.seeded.kparams.append(None)
                self.seeded.arg_ident.append({"param": pi, "kind": "tensor_map",
                                              "buffer": a.get("buffer"),
                                              "tensor_map": a.get("tensor_map")})
            elif a["kind"] != "buffer":
                self.seeded.kparams.append(
                    {"gpu_id" if a.get("gpu_id") else "num_gpu": _SCALAR_NP[a["ctype"]]}
                    if a.get("gpu_id") or a.get("num_gpu") else
                    {"scalar": _SCALAR_NP[a["ctype"]], "value": a["value"]})
                self.seeded.arg_ident.append({"param": pi, "kind": "scalar",
                                              "ctype": a["ctype"], "value": a["value"]})
            else:
                self._buffer(pi, a)
                n_ctx = max(n_ctx, a["count"])
        self._bind_tensor_maps()
        self._bind_tables(target_arch)
        self.seeded.n_elem = n_ctx

    def _refuse_host_bytes(self) -> None:
        """Bytes-free identities resolve first (reused when the rows bind); what is left is
        built here, under the host seed cap."""
        try:
            self.fast_of = self.plan.fast_wires(identity=True, algs=("sha256",))
        except SeedDigestRefusal as e:
            raise TraceRefused.unsupported(str(e), code="seed_digest") from None
        why = _seed_cap_refusal(
            self.kernel, self.plan.host_bytes(self.fast_of),
            "buffer(s) whose bytes the trace builds itself",
            "Shrink the buffers, or run through a saved plan so each "
            "fill's eval-computed sha rides and the worker builds it")
        if why is not None:
            raise TraceRefused.unsupported(why, code="seed_bytes_over_cap")

    def _buffer(self, pi: int, a: dict) -> None:
        ident = {"param": pi, "kind": "buffer", "elem": a["elem"], "count": a["count"]}
        if a.get("ptr_offset"):
            # the kernel sees the buffer from here on, so two offsets are two inputs
            ident["ptr_offset"] = int(a["ptr_offset"])
        seed_ident = {"param": pi, "nbytes": a["count"] * abi.ELEM_BYTES[a["elem"]]}
        if pi in self.packed_of:
            g, off = self.packed_of[pi]
            if g not in self.group_out:
                self._pack_group(g)
            ident.update(seed_sha256=self.member_sha[pi],
                         pack={"group": g, "offset": off, "bytes": self.group_bytes[g]})
            seed_ident["sha256"] = self.member_sha[pi]
            self.buf_out[pi] = (self.group_out[g], off)
        elif _page_side.is_table(a):
            # the worker replaces a measured table's marker using this item's own buffers
            ident["measured"] = seed_ident["measured"] = a["init"]
            if "page_side_of" in a:
                ident["page_side_of"] = a["page_side_of"]
            oi = self.seeded.add({"spec": _page_side.run_spec(a),
                                  "seed": _page_side.run_seed(a["init"], 0),
                                  "return": {"mode": "none"}}, {"source": a["init"]})
            self.ps_rows.append({"param": pi, "fill": a["init"], "out": oi,
                                 "target": a.get("page_side_of"),
                                 "bytes": a["count"] * abi.ELEM_BYTES[a["elem"]],
                                 "target_bytes": _page_side.target_bytes(self.spec, pi)})
            self.buf_out[pi] = (oi, 0)
        else:
            oi, ident_sha = self._plain(pi, a)
            ident["seed_sha256"] = seed_ident["sha256"] = ident_sha
            self.buf_out[pi] = (oi, 0)
        oi, off = self.buf_out[pi]
        if pi not in self.packed_of and a.get("place"):
            self.seeded.outputs[oi]["place"] = self.seeded.placed_req[oi] = ident["place"] = a["place"]
        if not a.get("hidden"):
            self.seeded.kparams.append(output_ptr((oi, off), int(a.get("ptr_offset", 0))))
        self.seeded.arg_ident.append(ident)
        self.seeded.seed_shas.append(seed_ident)

    def _pack_group(self, g: str) -> None:
        """Group ``g``'s one output: its members' bytes composed at their offsets, shipped as
        literal bytes (no worker recipe stands for a group's layout)."""
        buf = bytearray(self.group_bytes[g])
        for mpi in self.group_members[g]:
            try:
                ms = mcp_exec._seed_bytes(dict(self.spec[mpi], read_back=0), mpi)
            except ValueError as e:
                raise TraceRefused.unsupported(f"param {mpi}: {e}") from None
            moff = self.packed_of[mpi][1]
            buf[moff:moff + len(ms)] = ms
            self.member_sha[mpi] = hashlib.sha256(ms).hexdigest()
        try:
            wire, exp = self.enc.seed(bytes(buf), out_index=len(self.seeded.outputs), recipe=None)
        except KboxMcpError as e:
            raise TraceRefused.mcp(e, f"staging the seed for pack group {g!r}: {e}") from None
        oi = self.seeded.add({"spec": f"uint8;n={len(buf)}", "seed": wire,
                              "return": {"mode": "none"}}, exp)
        self.group_out[g] = oi
        self.seeded.groups_at[oi] = g

    def _plain(self, pi: int, a: dict) -> Tuple[int, str]:
        """An unpacked buffer's output -> ``(output index, sha256 of its storage bytes)``: its
        bytes-free wire when there is one, else its bytes, built here."""
        spec_dtype, _np_dtype = _ELEM_SPEC[a["elem"]]
        nbytes = a["count"] * abi.ELEM_BYTES[a["elem"]]
        fast = self.fast_of.get(pi)
        if fast is not None:
            wire, exp = fast
            # a recipe's sha names its storage bytes; zeros hash in bounded memory
            ident_sha = exp["sha256"] if exp.get("source") == "pattern" else _zeros_sha256(nbytes)
        else:
            # after earlier rows were built and staged, as a run refuses
            why = self.plan.rows[pi].tier_refusal() or self.plan.row_refusal(pi)
            if why is not None:
                raise TraceRefused.unsupported(why)
            try:
                seed = mcp_exec._seed_bytes(dict(a, read_back=0), pi)
            except ValueError as e:
                # a quantized generator or layout this host cannot build
                raise TraceRefused.unsupported(f"param {pi}: {e}") from None
            # the content hash binds a mutable path or dataset to the exact bytes sent
            ident_sha = hashlib.sha256(seed).hexdigest()
            try:
                wire, exp = self.enc.seed(seed, out_index=len(self.seeded.outputs),
                                          recipe=self.plan.rows[pi])
            except KboxMcpError as e:
                raise TraceRefused.mcp(e, f"staging the seed for param {pi}: {e}") from None
        entry = {"spec": f"{spec_dtype};n={a['count']}", "seed": wire, "return": {"mode": "none"}}
        if a.get("measured_on"):
            # an sm_side map with its chip: on another chip the worker measures its own map
            # instead, and the echo names the fill (record_measured_maps, the serve's check)
            entry["measured_on"] = a["measured_on"]
            exp = dict(exp, measured_on=a["measured_on"])
        return self.seeded.add(entry, exp), ident_sha

    def _bind_tensor_maps(self) -> None:
        if not self.map_slots:
            return
        kparams = self.seeded.kparams
        for slot, pi in self.map_slots:
            oi, member_off = self.buf_out[self.spec[pi]["buffer"]]
            kparams[slot] = tensormap.wire(self.spec[pi]["tensor_map"], "output", oi,
                                           base_offset=member_off)
        n_off = sum(1 for p in kparams if tensormap.wire_offset(p))
        why = mcp_exec.offset_maps_refusal(self.enc, n_off)
        if why is not None:
            raise TraceRefused.unsupported(why, code="capability")
        self.seeded.tma_offset_maps = n_off

    def _bind_tables(self, target_arch: str) -> None:
        """A page_side table names its target by the worker's output index."""
        for r in self.ps_rows:
            if r["fill"] == _page_side.PAGE_SIDE:
                r["target"] = self.buf_out[r["target"]][0]
                self.seeded.outputs[r["out"]]["seed"] = _page_side.run_seed(r["fill"], r["target"])
        if not self.ps_rows:
            return
        why = _page_side.arch_refusal(self.spec, target_arch)
        if why is not None:
            raise TraceRefused.unsupported(why, code="page_side_arch")
        self.seeded.ps_req = _page_side.request(
            self.ps_rows, form="run",
            absolute=_page_side.needs_absolute(self.spec, placed=bool(self.seeded.placed_req)))


def record_measured_tables(seeded: Seeded, result: dict, hang: Optional[dict], t: dict) -> None:
    """A measured table's bytes are capture input: its seed sha is what the worker measured."""
    block = result.get("page_side")
    rows = {r.get("output"): r for r in ((block or {}).get("buffers")
                                          or []) if isinstance(r, dict)}
    out_of = {r["param"]: r for r in seeded.ps_req["tables"]}
    for e in seeded.seed_shas:
        r = out_of.get(e.get("param"))
        if r is None or block is None:
            continue
        e["sha256"] = (rows.get(r["out"], {}).get("sha256")
                       if r["fill"] == _page_side.PAGE_SIDE else
                       _page_side.mask_sha256(block.get("side_hash")))
    if hang is not None:
        t["page_side"] = dict(_page_side.provenance(block) or {}, salvaged_hang=True)


def record_measured_maps(seeded: Seeded, result: dict) -> None:
    """An sm_side map the worker measured in place of the one sent is capture input as the
    worker applied it, so its seed sha is the echo's, which the serve's map check held to the
    measured bytes (smside_cache.maps_read) before this runs."""
    echo = result.get("seeds") if isinstance(result.get("seeds"), list) else []
    measured = {oi: echo[oi].get("sha256") for oi, exp in enumerate(seeded.seed_expects)
                if isinstance(exp.get("measured_on"), dict) and oi < len(echo)
                and isinstance(echo[oi], dict)
                and echo[oi].get("source") == exp["measured_on"].get("fill")}
    sha_of = {pi: measured[oi] for pi, (oi, _off) in seeded.buf_out.items() if oi in measured}
    for row in seeded.seed_shas:
        if row.get("param") in sha_of:
            row["sha256"] = sha_of[row["param"]]
    for row in seeded.arg_ident:
        if row.get("param") in sha_of:
            row["seed_sha256"] = sha_of[row["param"]]


def input_model(seeded: Seeded, smem: int) -> dict:
    """The general ABI's deterministic-input record. @2 covers counts, scalar values and bytes;
    @1 covered only the types."""
    ident = {"schema": "lineinfo-split/deterministic-input@2",
             "generator": "general-abi-finalized-v1",
             "parameter_types": [" ".join(str(ty).split())
                                 for ty, _n in (seeded.params or [])],
             "args": seeded.arg_ident, "shmem": int(smem)}
    ident["sha256"] = hashlib.sha256(json.dumps(
        ident, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False).encode()).hexdigest()
    return ident
