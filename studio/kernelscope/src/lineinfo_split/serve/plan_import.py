"""The default plan of an imported binary, generated from the launches its capture recorded."""
from __future__ import annotations

import base64
import os
import re
from typing import Optional

from rsi_core.io import atomic_path

from ..plan_eval import PlanError
from .plan_names import base_stem
from .plan_render import _render_param_bytes_table, _toml_key, render_python_state, toml_value
from .validate import _OpConfig, Refusal


# An imported kernel's plan: [param_bytes] (docs/IMPORT_BINARY.md §8.5). Fills for buffers with no
# shipped content never need the DSL's numerics: both compare sides get the same bytes.
_IMPORT_FLOAT_DTYPES = {"float16": "float16", "bfloat16": "bfloat16",
                        "float32": "float32", "float64": "float64",
                        "half": "float16", "float": "float32",
                        "double": "float64"}
_IMPORT_BYTE_FILLS = {"float4_e2m1fn_x2": "e2m1_uniform",
                      "float8_e4m3fn": "e4m3_randn",
                      "float8_e5m2": "e5m2",
                      "float8_e8m0fnu": "ue8m0"}
_IMPORT_INT_DTYPES = {"int8": "int8", "uint8": "uint8", "int16": "int16",
                      "uint16": "uint16", "int32": "int32",
                      "uint32": "uint32", "int64": "int64",
                      "uint64": "uint64", "bool": "uint8"}
_SPEC_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8,
               "int8": 1, "uint8": 1, "int16": 2, "uint16": 2, "int32": 4,
               "uint32": 4, "int64": 8, "uint64": 8}
# The worker holds 16 buffers and keeps one for a tool's own (plan_eval._MAX_HIDDEN_BUFFERS).
_IMPORT_MAX_BUFFERS = 15
_POOL_ALIGN = 256          # kernelbox._worker_proto._ARENA_ALIGN: a worker buffer's base


def _import_marker(cfg: _OpConfig, sub: dict) -> Optional[dict]:
    if sub.get("kind") != "artifact":
        return None
    from . import import_ops as _io
    return _io.read_marker(cfg.workdir, sub["name"])


def import_plan_context(cfg: _OpConfig, sub: dict) -> Optional[dict]:
    """plan_eval's ``job["import_launch"]`` for an imported artifact, None for any other subject.

    Carries each launch symbol's KPARAM_INFO in the current base cubin: a record captured from
    another layout is stale by name.
    """
    if _import_marker(cfg, sub) is None:
        return None
    from . import import_ops as _io
    from .patches import _find_cubin
    ctx = _io.launch_context(cfg, sub["name"])
    if ctx is None:
        return None
    base = _find_cubin(cfg, sub["name"])
    kp, cc = {}, {}
    if base is not None:
        from .. import cubin_cluster as _cc
        with open(base, "rb") as f:
            cub = f.read()
        for rec in ctx["launches"].values():
            sym = rec.get("symbol")
            if isinstance(sym, str) and sym not in kp:
                kp[sym] = _io.kparams_of(cub, sym)
                try:          # the cluster the cubin itself requires, if any
                    cc[sym] = _cc.required_cluster(cub, sym)
                except _cc.ClusterError:
                    cc[sym] = None
    ctx["kparams"] = kp
    ctx["compiled_cluster"] = cc
    ctx["symbol"] = (sub.get("symbol")
                     or _io.import_symbol(cfg, sub["name"], sub["function"])
                     or sub["function"])
    return ctx


def _group_key(arg: Optional[str], args_all: list) -> Optional[str]:
    """The pool a packed buffer joins: its argument path with the group index wildcarded.

    The group index is the bracketed position whose wildcard leaves the fewest distinct paths over
    every packed argument (first on a tie).
    """
    if not isinstance(arg, str):
        return None
    toks = re.split(r"(\[\d+\])", arg)
    idx_pos = [i for i, t in enumerate(toks) if re.fullmatch(r"\[\d+\]", t)]
    if not idx_pos:
        return arg

    def wild(path, k):
        tt = re.split(r"(\[\d+\])", path)
        ip = [i for i, t in enumerate(tt) if re.fullmatch(r"\[\d+\]", t)]
        if k < len(ip):
            tt[ip[k]] = "[*]"
        return "".join(tt)
    best, best_n = 0, None
    depth = max(len([t for t in re.split(r"(\[\d+\])", a)
                     if re.fullmatch(r"\[\d+\]", t)])
                for a in args_all if isinstance(a, str))
    for k in range(depth):
        n = len({wild(a, k) for a in args_all if isinstance(a, str)})
        if best_n is None or n < best_n:
            best, best_n = k, n
    return wild(arg, best)


def _fill_for(b: dict, pooled: bool = False) -> dict:
    """A captured buffer -> ``{"entry", "content"[, "note"]}``; a pooled one gets no per-tensor layout."""
    dt = b.get("dtype")
    role = b.get("role") or "unknown"
    nbytes = int(b.get("bytes") or 0)
    written = role in ("written", "unknown")
    if isinstance(dt, str) and dt in _IMPORT_FLOAT_DTYPES:
        pd = _IMPORT_FLOAT_DTYPES[dt]
        n = -(-nbytes // _SPEC_BYTES[pd])
        return {"entry": {"dtype": pd, "fill": "randn", "n": n, "fast": True}, "content": False}
    if isinstance(dt, str) and dt in _IMPORT_BYTE_FILLS:
        e = {"dtype": "uint8", "fill": _IMPORT_BYTE_FILLS[dt], "n": nbytes, "fast": True}
        if e["fill"] == "e4m3_randn":
            # e4m3_randn lays codes out as [rows, cols]: use the shape's last dim when it tiles
            sh = b.get("shape")
            cols = sh[-1] if isinstance(sh, list) and sh else None
            if not pooled and isinstance(cols, int) and cols >= 1 and nbytes % cols == 0:
                e["cols"] = cols
            else:
                e["fill"] = "e4m3_uniform"
        return {"entry": e, "content": False}
    if isinstance(dt, str) and dt in _IMPORT_INT_DTYPES:
        pd = _IMPORT_INT_DTYPES[dt]
        n = -(-nbytes // _SPEC_BYTES[pd])
        if b.get("content"):
            return {"entry": {"dtype": pd, "n": n}, "content": True}
        if written:
            # `written` may be read-modify-write: random, never zeros
            return {"entry": {"dtype": "uint8", "fill": "randbytes",
                              "n": nbytes, "fast": True}, "content": False}
        return {"entry": {"dtype": pd, "fill": "zero", "n": n},
                "content": False,
                "note": "structure data (indices, offsets): bind the real "
                        "values"}
    return {"entry": {"dtype": "uint8", "fill": "randbytes", "n": nbytes,
                      "fast": True}, "content": False}


def _describe(b: dict) -> str:
    bits = [str(b.get("arg") or b.get("source") or "")]
    if b.get("dtype"):
        bits.append(str(b["dtype"]))
    if b.get("shape"):
        bits.append("[" + ",".join(str(x) for x in b["shape"]) + "]")
    bits.append(str(b.get("role") or "unknown"))
    return " ".join(x for x in bits if x)


def _write_launch_h5(path: str, arrays: dict) -> None:
    """The shipped integer contents as the plan's own h5, one dataset per buffer."""
    import h5py
    import numpy as np
    # no fsync: the import that writes it can be run again
    with atomic_path(path, mode=0o644, fsync=False) as tmp, h5py.File(tmp, "w") as f:
        f.attrs["schema"] = "lineinfo-split/import-launch-content@1"
        for nm, (raw, pd) in arrays.items():
            f.create_dataset(nm, data=np.frombuffer(raw, dtype=pd))


def _import_refusal(code: str, error: str, hint: Optional[str] = None):
    return (200, {"ok": False, "stage": "plan", "code": code,
                  "error": error, **({"hint": hint} if hint else {})})


def _refuse(code: str, error: str, hint: Optional[str] = None) -> Refusal:
    return Refusal(_import_refusal(code, error, hint))


def generate_import_default(cfg: _OpConfig, sub: dict, fmt: str, launch: Optional[str] = None):
    """An imported kernel's default plan, replaying its newest launch (or ``launch``) of the current build.

    -> ``(source, notes, refusal)``.
    """
    try:
        ctx = import_plan_context(cfg, sub)
        if ctx is None:
            raise _refuse("not_imported", "not an import")
        lid, rec = _pick_launch(ctx, sub, launch)
        if rec.get("unresolved"):
            raise _refuse("unmapped_pointer",
                          f"launch {lid} holds device address(es) the capture could not size, at "
                          f"parameter byte(s) {[u.get('at') for u in rec['unresolved']]}: no "
                          "plan can re-point them")
        param_len = len(base64.b64decode(rec.get("param_bytes") or ""))
        patches, used = _patched_buffers(rec)
        notes = []
        entries, cmt, member, fills = _buffer_entries(rec, lid, used, notes)
        _bind_content(cfg, sub, lid, used, fills, entries, cmt)
        outs = list(dict.fromkeys(member[b["name"]][0] for b in used
                                  if b.get("role") in ("written", "unknown")))
        readback = _readback(entries, outs, notes)
        pat_rows, pat_notes = _patch_rows(patches, member)
        state = {"grid": list(rec["grid"]), "block": list(rec["block"]),
                 "smem": int(rec.get("smem_dynamic") or 0)}
        cl = (rec.get("attrs") or {}).get("cluster_dim")
        if cl and list(cl) != [1, 1, 1]:
            state["cluster"] = list(cl)
        state.update({"atol": 0, "rtol": 0,
                      **({"buffers": entries} if entries else {}),
                      "param_bytes": {"launch": lid, "patches": pat_rows},
                      "outputs": outs, "readback": readback})
        if fmt == "python":
            return render_python_state(state, sub["label"]), notes, None
        return _toml_plan(sub, lid, rec, param_len, state, cmt, pat_notes), notes, None
    except Refusal as r:
        return None, [], r.reply


def _patched_buffers(rec: dict):
    """``(patches, used)``: the launch's address fields by byte, and the captured allocations they point into."""
    patches = sorted(rec.get("patches") or [], key=lambda p: int(p["at"]))
    used = [b for b in rec.get("buffers") or []
            if b.get("name") in {p["buffer"] for p in patches}]
    return patches, used


def _launches_of_this_build(ctx: dict) -> list:
    """``[(launch id, record)]``, newest first: the stored launches of the current build's symbol."""
    recs = [(lid, ctx["launches"][lid]) for lid in reversed(ctx["order"]) if lid in ctx["launches"]]
    return [(lid, r) for lid, r in recs
            if r.get("cubin_sha256") == ctx["base_cubin_sha256"] and r.get("symbol") == ctx["symbol"]]


def _pick_launch(ctx: dict, sub: dict, launch: Optional[str]):
    """``(launch id, record)``: the newest launch of the current build, or the one asked for."""
    sym = ctx["symbol"]
    mine = _launches_of_this_build(ctx)
    if not mine:
        recs = [(lid, ctx["launches"][lid]) for lid in reversed(ctx["order"]) if lid in ctx["launches"]]
        other = [lid for lid, r in recs if r.get("symbol") == sym]
        raise _refuse(
            "imported_needs_launch",
            f"{sub['label']} is an imported kernel with no captured launch "
            "of its current build"
            + (f" (launch(es) {other} are of an earlier build)" if other
               else "")
            + ": capture a launch (kscope_capture, KSCOPE_LAUNCH)",
            hint='No launch was captured for this build. Import a capture with a recorded launch.')
    if launch is None:
        return mine[0]
    pick = [(lid, r) for lid, r in mine if lid == launch]
    if not pick:
        raise _refuse("unknown_launch" if launch not in ctx["launches"] else "plan_stale",
                      f"launch {launch!r} is not a stored launch of {sub['label']}'s current "
                      f"build (of this build: {[lid for lid, _r in mine]})")
    return pick[0]


def _buffer_entries(rec: dict, lid: str, used: list, notes: list):
    """``(entries, comments, member, fills)``: one ``[buffers]`` entry per allocation, or pools
    past the worker's 15; ``member`` maps a captured name to ``(entry name, byte offset)``."""
    entries, cmt, member = {}, {}, {}
    pooled = len(used) > _IMPORT_MAX_BUFFERS
    fills = {b["name"]: _fill_for(b, pooled) for b in used}
    if not pooled:
        for b in used:
            f = fills[b["name"]]
            entries[b["name"]] = dict(f["entry"])
            cmt[b["name"]] = _describe(b) + (f"; {f['note']}" if f.get("note") else "")
            member[b["name"]] = (b["name"], 0)
        return entries, cmt, member, fills
    own = [b for b in used if fills[b["name"]]["content"]]
    rest = [b for b in used if not fills[b["name"]]["content"]]
    args_all = [b.get("arg") for b in rest]

    def kind(b):
        e = fills[b["name"]]["entry"]
        return f"dtype:{e['dtype']}:{e.get('fill')}"
    pools: dict = {}
    for b in rest:
        pools.setdefault(_group_key(b.get("arg"), args_all) or kind(b), []).append(b)
    if len(pools) + len(own) > _IMPORT_MAX_BUFFERS:
        # the second rule: one pool per (dtype, fill)
        pools = {}
        for b in rest:
            pools.setdefault(kind(b), []).append(b)
    if len(pools) + len(own) > _IMPORT_MAX_BUFFERS:
        raise _refuse("too_many_buffers",
                      f"launch {lid} points into {len(used)} allocations, which pack into "
                      f"{len(pools) + len(own)} buffers; a run holds {_IMPORT_MAX_BUFFERS}")
    for b in own:
        entries[b["name"]] = dict(fills[b["name"]]["entry"])
        cmt[b["name"]] = _describe(b)
        member[b["name"]] = (b["name"], 0)
    taken = {b["name"] for b in rec.get("buffers") or []} | set(entries)
    k_name = 0
    for key, mem in pools.items():
        # never collide with a captured buffer that is itself called pool0
        while f"pool{k_name}" in taken:
            k_name += 1
        pname = f"pool{k_name}"
        taken.add(pname)
        ents = [fills[b["name"]]["entry"] for b in mem]
        same = all((e["dtype"], e.get("fill")) ==
                   (ents[0]["dtype"], ents[0].get("fill")) for e in ents)
        off = 0
        for b in mem:
            member[b["name"]] = (pname, off)
            off = (off + int(b.get("bytes") or 0) + _POOL_ALIGN - 1) \
                // _POOL_ALIGN * _POOL_ALIGN
        if same and ents[0].get("fill") not in ("zero", None):
            pd = ents[0]["dtype"]
            entries[pname] = {"dtype": pd, "fill": ents[0]["fill"],
                              "n": -(-off // _SPEC_BYTES[pd]), "fast": True}
        else:
            # members of different kinds share one recipe: random bytes
            entries[pname] = {"dtype": "uint8", "fill": "randbytes", "n": off, "fast": True}
        cmt[pname] = (f"{len(mem)} allocations ({key}), "
                      f"{sum(1 for b in mem if b.get('role') in ('written', 'unknown'))}"
                      " written, 256-aligned members")
    notes.append(f"{len(used)} allocations packed into {len(entries)} buffers (§8.5 packing)")
    return entries, cmt, member, fills


def _content_arrays(cfg: _OpConfig, sub: dict, lid: str, used: list, fills: dict,
                    entries: dict) -> dict:
    """The shipped integer contents, read and sha-checked: ``{buffer: (bytes, dtype)}``."""
    from . import import_ops as _io
    content_arrays = {}
    for b in used:
        if not fills[b["name"]]["content"]:
            continue
        c = b["content"]
        raw = _io.read_launch_file(cfg.workdir, sub["name"], lid, c["path"], c.get("sha256"))
        if raw is None:
            raise _refuse("launch_content_missing",
                          f"launch {lid}'s content {c.get('path')!r} for {b['name']!r} is "
                          "missing or corrupt on this serve")
        esz = _SPEC_BYTES[entries[b["name"]]["dtype"]]
        content_arrays[b["name"]] = (raw[:len(raw) // esz * esz], entries[b["name"]]["dtype"])
    return content_arrays


def _launch_h5_name(sub: dict, lid: str) -> str:
    """The h5 of launch ``lid``'s captured contents. It is named by the kernel's stem and never by
    the plan's name, so every plan of the function names the same file, and a save writes it
    whatever the plan's text says."""
    return f"{base_stem(sub)}.launch_{lid}.h5"


def _bind_content(cfg: _OpConfig, sub: dict, lid: str, used: list, fills: dict, entries: dict,
                  cmt: dict) -> None:
    """Bind the shipped integer contents to the launch's h5, one dataset per buffer.

    Only the plan text names the h5 here. Generating a plan is a read, and a read never writes under
    the kernel (kernel_delete's fingerprint would move), so a save writes the file
    (:func:`write_launch_contents`)."""
    content_arrays = _content_arrays(cfg, sub, lid, used, fills, entries)
    h5name = _launch_h5_name(sub, lid)
    for nm in content_arrays:
        e = entries[nm]
        entries[nm] = {"dtype": e["dtype"], "h5": h5name, "dataset": nm, "n": e.get("n")}
        cmt[nm] = cmt.get(nm, "") + "; the captured bytes"


def write_launch_contents(cfg: _OpConfig, sub: dict):
    """Write the captured-contents h5 of every stored launch of the current build that has one and
    is missing, so any plan the generator wrote evaluates once it is saved.

    -> ``(refusal reply or None, the paths written)``. A save calls it under the subject's
    evaluation lock, whatever the saved text says, because a plan may name the file in ways no
    scan of its text finds (another plan's text, a python f-string). The bytes come from the
    stored, sha-checked launch files, the ones the generated plan bound. A file already there is
    kept: its name holds the launch id, so its bytes never change. Missing launch content refuses
    by name, as the generator does.
    """
    if _import_marker(cfg, sub) is None:
        return None, []
    from . import import_ops as _io
    ctx = _io.launch_context(cfg, sub["name"])
    if ctx is None:
        return None, []
    ctx["symbol"] = (sub.get("symbol") or _io.import_symbol(cfg, sub["name"], sub["function"])
                     or sub["function"])
    written = []
    for lid, rec in _launches_of_this_build(ctx):
        path = os.path.join(sub["dir"], _launch_h5_name(sub, lid))
        if rec.get("unresolved") or os.path.lexists(path):
            continue
        _patches, used = _patched_buffers(rec)
        try:
            entries, _cmt, _member, fills = _buffer_entries(rec, lid, used, [])
        except Refusal:
            continue            # too many buffers: no plan of this launch is generated
        try:
            arrays = _content_arrays(cfg, sub, lid, used, fills, entries)
        except Refusal as r:
            return r.reply, written
        if not arrays:
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            _write_launch_h5(path, arrays)
        except ImportError:
            return _import_refusal("no_h5py", "h5py is not installed on the serve host, so the "
                                              "launch's captured integer buffers cannot be bound"), written
        written.append(path)
    return None, written


def _readback(entries: dict, outs: list, notes: list) -> dict:
    """Elements read back per output: whole buffers, or a leading window past the result-leg
    budget (both compare sides count)."""
    from ..abi import readback_total_bytes, READBACK_ELEMS
    budget = readback_total_bytes()
    total = 2 * sum(int(entries[en].get("n") or 0) * _SPEC_BYTES.get(entries[en]["dtype"], 1)
                    for en in outs)
    readback = {}
    for en in outs:
        n = int(entries[en].get("n") or 0)
        readback[en] = n if total <= budget else min(n, int(READBACK_ELEMS))
    windowed = [en for en in outs if readback[en] < int(entries[en].get("n") or 0)]
    if windowed:
        notes.append(f"output(s) {windowed} are over the result-leg budget "
                     f"({budget} bytes across both compare sides): compared "
                     "by the worker's full-buffer digest plus a leading "
                     "window (compared: digest+window)")
    return readback


def _patch_rows(patches: list, member: dict):
    """``(rows, notes by byte)``: each address field re-pointed at its buffer entry."""
    rows, notes = [], {}
    maps = 0
    for p in patches:
        en, moff = member[p["buffer"]]
        row = {"at": int(p["at"]), "buffer": en}
        off = moff + int(p.get("offset") or 0)
        if off:
            row["offset"] = off
        rows.append(row)
        if p.get("kind") == "tensor_map":
            what, maps = f"CUtensorMap {maps}: global address", maps + 1
        else:
            what = "pointer"
        notes[int(p["at"])] = what + (f" ({p['buffer']})" if en != p["buffer"] else "")
    return rows, notes


def _toml_plan(sub: dict, lid: str, rec: dict, param_len: int, state: dict, cmt: dict,
               pat_notes: dict) -> str:
    """The toml text of a replay plan, its capture described in the header."""
    cap_ = rec.get("captured") or {}
    tables = [t.get("buffer") for t in rec.get("pointer_tables") or []]
    when = str(cap_.get("at") or "?").replace("T", " ")[:16]
    L = [f"# CUDA Explorer plan for {sub['label']}",
         f"# Replays the launch captured {when}Z on {cap_.get('host', '?')} "
         f"{cap_.get('gpu', '?')} ({cap_.get('sm', '?')}, "
         f"{cap_.get('via', '?')}):",
         f"# its {param_len}-byte parameter buffer as captured, "
         f"{len(state['param_bytes']['patches'])} address field(s) re-pointed at the buffers "
         "below."]
    L.extend("# " + n_ for n_ in replay_notes(rec.get("attrs") or {}))
    if tables:
        L.append("# POINTER TABLES: launch %s saw live device addresses "
                 "inside %s; this plan refuses to run until you check them "
                 "and list the coincidental ones in "
                 "[param_bytes] not_pointer_tables" % (lid, tables))
    L.append(f"grid = {toml_value(state['grid'])}")
    L.append(f"block = {toml_value(state['block'])}")
    L.append(f"smem = {state['smem']}")
    if "cluster" in state:
        L.append(f"cluster = {toml_value(state['cluster'])}     # captured; "
                 "the run gives the cubin these cluster dims (§8.7)")
    L.append("atol = 0")
    L.append("rtol = 0                # the reference is this cubin's own output: bit-exact")
    L.append(f"outputs = {toml_value(state['outputs'])}")
    L.append(f"readback = {toml_value(state['readback'])}")
    entries = state.get("buffers") or {}
    if entries:
        L.append("")
        L.append("[buffers]               # one per allocation the parameters point into")
        width = max(len(_toml_key(k)) for k in entries)
        for k, e in entries.items():
            line = f"{_toml_key(k).ljust(width)} = {toml_value(e)}"
            L.append(line + (f"  # {cmt[k]}" if cmt.get(k) else ""))
    L.append("")
    L.extend(_render_param_bytes_table(state["param_bytes"], pat_notes))
    return "\n".join(L) + "\n"


def replay_notes(attrs: dict) -> list:
    """The replay's comment lines on the launch attributes; a refused attribute is left to the evaluation."""
    from ..plan_eval import replay_attr_notes
    try:
        return replay_attr_notes(attrs)
    except PlanError as e:
        return [f"REFUSED: {e}"]
