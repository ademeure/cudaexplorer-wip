"""The SASS listing an op reads by name: the rows and flow the SASS pane shows.

``sass_pipe`` and ``sass_banks`` take a posted listing; an agent has no pane, so
they (and ``sass_range``, ``sass_deps``, a ``sass_textedit`` dump's ``columns``)
also take ``{name, function, patch_id}`` and read it here as the pane does:
``patch_id`` absent is the shown cubin (``patches._active_cubin``), 0 the base
split cubin's ``split_insns`` and ``flow``, N that retained patch via
``/api/latency_recompute``. The page names its listing this way too (``sass_pipe``,
``sass_pane``) when it is the loaded build's own, with ``generation``, the build its slice
came from (``artifact_slice``): a listing of 190,000 rows is over the request limit as rows
, and another build's rows are refused as ``stale_listing``. Returns a ``Listing`` or
a refusal, never a guess.
"""
from __future__ import annotations

import json
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from rsi_core import forksafe

from .. import items as _items, sass_tail, versions
from ..occupancy import canon_arch
from ..provenance import ARTIFACT_SCHEMA
from .validate import _ARCH_RE, _OpConfig, _req_name, refuse

KEYS = frozenset({"name", "function", "patch_id", "generation"})


@dataclass
class Listing:
    """One function's listing as the SASS pane shows it."""
    name: str
    function: str
    arch: str
    patch_id: int                  # 0 = the base split cubin
    source: str                    # "artifact" | "latency_recompute"
    insns: list                    # split_insns rows (labels included): idx, addr, ic, sass
    flow: dict                     # sassflow@1
    target: dict = field(default_factory=dict)
    # the dead trap and NOP pad the pane hides at the end (instructions)
    tail_hidden: int = 0
    all_insns: Optional[list] = None

    @property
    def n(self) -> int:
        return len(self.flow.get("rw") or ())

    def by_idx(self, tail: bool = False) -> Tuple[List[Optional[str]], List[Optional[str]],
                                                  List[Optional[int]]]:
        """``(ic, sass, addr)`` per flow idx as the pane posts them
        (sasspipe.js requestOf); ``tail`` includes the hidden tail."""
        n = self.n
        ic: List[Optional[str]] = [None] * n
        sass: List[Optional[str]] = [None] * n
        addr: List[Optional[int]] = [None] * n
        for ins in (self.all_insns or self.insns) if tail else self.insns:
            i = ins.get("idx") if isinstance(ins, dict) else None
            if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < n:
                continue
            if isinstance(ins.get("ic"), str):
                ic[i] = ins["ic"]
            if isinstance(ins.get("sass"), str):
                sass[i] = ins["sass"][:512]
            if isinstance(ins.get("addr"), int):
                addr[i] = ins["addr"]
        return ic, sass, addr

    def head(self) -> dict:
        out = {"name": self.name, "function": self.function, "arch": self.arch,
               "patch_id": self.patch_id, "listing": self.source}
        if self.tail_hidden:
            out["tail_hidden"] = self.tail_hidden
        if self.target.get("stale_warning"):
            out["stale_warning"] = self.target["stale_warning"]
        return out


def by_name(body: dict) -> bool:
    """Whether the request names its listing (``name``) rather than posting it."""
    return isinstance(body, dict) and body.get("name") not in (None, "")


def _bad(error: str, hint: Optional[str] = None):
    return refuse(400, "request", "bad_request", error,
                  hint=hint or "send {name, function} (and patch_id for a retained patch), "
                               "or post the listing's rows")


# rows and flow per (path, identity, function), from the one shared parse of each artifact
# version (artifact_parse)
_MEMO: "OrderedDict[tuple, tuple]" = forksafe.fresh(OrderedDict())
_MEMO_CAP = 8
_MEMO_LOCK = forksafe.fresh(threading.Lock())
_MEMO_EPOCH = 0


def clear() -> None:
    """Drop parsed listings and prevent a read already under way from retaining one later."""
    global _MEMO_EPOCH
    with _MEMO_LOCK:
        _MEMO_EPOCH += 1
        _MEMO.clear()


def prune(data_dir=None) -> None:
    """Drop only listings whose artifact changed or disappeared in this workspace."""
    global _MEMO_EPOCH
    root = os.path.realpath(data_dir) if data_dir else None
    with _MEMO_LOCK:
        keys = [key for key in _MEMO
                if root is None or key[0] == root or key[0].startswith(root + os.sep)]
        _MEMO_EPOCH += 1
    from ..statkey import from_stat
    stale = []
    for key in keys:
        try:
            same = from_stat(os.stat(key[0])) == key[1]
        except OSError:
            same = False
        if not same:
            stale.append(key)
    with _MEMO_LOCK:
        for key in stale:
            _MEMO.pop(key, None)


def current_file(data_dir: Optional[str], name: str) -> Optional[str]:
    """The real path of the file that holds kernel ``name``'s current artifact, or None when it
    has none or that file lies outside ``data_dir`` (a link planted as ``<name>.json``), as
    artifact_slice.confined_path refuses one. Its bytes may be gzip-encoded."""
    if not data_dir:
        return None
    try:
        path = os.path.realpath(versions.artifact_path(data_dir, name))
    except OSError:
        return None
    base = os.path.realpath(data_dir)
    return path if os.path.commonpath((base, path)) == base else None


def _artifact_function(path: str, function: str):
    """``(arch, insns, flow, functions)``; ``insns`` None without that function."""
    from ..statkey import from_stat
    key = (path, from_stat(os.stat(path)), function)
    with _MEMO_LOCK:
        epoch = _MEMO_EPOCH
        hit = _MEMO.get(key)
        if hit is not None:
            _MEMO.move_to_end(key)
            return hit
    from .artifact_parse import load
    art = load(path)
    fns = art.get("functions") if isinstance(art, dict) else None
    fns = fns if isinstance(fns, dict) else {}
    F = fns.get(function)
    out = (art.get("arch") if isinstance(art, dict) else None,
           F.get("split_insns") if isinstance(F, dict) else None,
           F.get("flow") if isinstance(F, dict) else None,
           sorted(fns), art.get("schema") if isinstance(art, dict) else None)
    with _MEMO_LOCK:
        if epoch != _MEMO_EPOCH:
            return out
        _MEMO[key] = out
        while len(_MEMO) > _MEMO_CAP:
            _MEMO.popitem(last=False)
    return out


def holds(cfg, path: Optional[str], gen) -> bool:
    """Does the file at ``path`` hold the build ``gen`` names (artifact_slice._generation)?"""
    from .artifact_slice import _generation
    try:
        return path is not None and _generation(cfg.data_dir, path, os.stat(path)) == gen
    except OSError:
        return False


def _stale(name: str):
    return refuse(409, "listing", "stale_listing", f"{name}'s stored build is not the one the page shows",
                  hint="reload the kernel, or post the listing's rows")


def load(cfg: _OpConfig, body: dict, op: str):
    """``(Listing, None)`` or ``(None, (http, payload))``."""
    name, err = _req_name(body)
    if err is not None or not name:
        return None, _bad(f"/api/{op}: 'name' must be an artifact's name (its file without .json)")
    function = body.get("function")
    if not isinstance(function, str) or not function:
        return None, _bad(f"/api/{op}: 'function' is required with 'name' (the kernel)")
    raw_pid = body.get("patch_id")
    if raw_pid is not None and (isinstance(raw_pid, bool) or not isinstance(raw_pid, int)
                                or raw_pid < 0):
        return None, _bad("'patch_id' must be a retained patch id (int), 0 for the original "
                          "cubin, or absent for the one the pane shows")
    pid = raw_pid
    # a plain or demangled name reads its one mangled function (entries.resolve_among)
    apath = current_file(getattr(cfg, "data_dir", None), name)
    gen = body.get("generation")
    if gen is not None and not holds(cfg, apath, gen):
        return None, _stale(name)
    if apath:
        try:
            names = _artifact_function(apath, function)[3]
        except (OSError, ValueError):
            names = None
        if names and function not in names:
            from ..entries import resolve_among
            sym, why = resolve_among(list(names), function)
            if why:
                return None, refuse(400, "request", "ambiguous_function", why,
                                    hint="send one of detail.functions as 'function'",
                                    detail={"functions": list(names)})
            function = sym or function
    if pid is None:
        # the shown node; an import with no cubin still has its listing
        from .patches import _history_load_refusal, _load_patches
        pj = _load_patches(cfg.workdir, name)
        refusal = _history_load_refusal(pj, name)
        if refusal is not None:
            return None, refusal
        pid = int(pj["stack"][-1]) if pj.get("stack") else 0
    if pid == 0:
        # a named generation is read from the file it was checked against, as in the serve a build may publish another
        # meanwhile; without one, the current file, resolved after the patch state chose the base
        path = apath if gen is not None else current_file(getattr(cfg, "data_dir", None), name)
        if path is None:
            return None, refuse(404, "request", "unknown_artifact",
                                f"no artifact {name!r} in the data dir",
                                hint="GET /api/status lists the catalog under `kernels`")
        try:
            arch, insns, flow, fns, schema = _artifact_function(path, function)
        except (OSError, ValueError) as e:
            return None, refuse(500, "artifact", "unreadable_artifact",
                                f"artifact {name}.json is unreadable: {type(e).__name__}: {e}")
        if gen is not None and not holds(cfg, path, gen):
            return None, _stale(name)           # a plain file replaced while it was read
        if schema != ARTIFACT_SCHEMA:
            # versioned JSON fails closed
            return None, refuse(409, "artifact", "unsupported_schema",
                                f"{name}.json is {schema!r}; the SASS lenses read "
                                f"{ARTIFACT_SCHEMA}", detail={"schema": schema})
        if insns is None:
            return None, refuse(404, "request", "unknown_function",
                                f"no function {function!r} in {name}; it has "
                                + ", ".join(repr(f) for f in fns[:6])
                                + (f" and {len(fns) - 6} more" if len(fns) > 6 else ""),
                                hint="send one of detail.functions as 'function'",
                                detail={"functions": fns})
        src, target = "artifact", {"cubin": "base", "patch_id": 0}
    else:
        from .latency_ops import _op_latency_recompute
        q = {"name": name, "function": function, "patch_id": pid, "sections": []}
        # the artifact's own arch, never the serve default
        art_arch = None
        apath = current_file(getattr(cfg, "data_dir", None), name)
        if apath:
            try:
                art_arch = _artifact_function(apath, function)[0]
            except (OSError, ValueError):
                art_arch = None
        if isinstance(art_arch, str) and canon_arch(art_arch):
            q["arch"] = canon_arch(art_arch)
        code, rep = _op_latency_recompute(cfg, q)
        if code != 200 or not rep.get("functions"):
            return None, (code if code != 200 else 409, dict(
                rep, ok=False, stage=rep.get("stage") or "listing",
                error=f"the rows of p{pid} could not be read: {rep.get('error') or 'no rows'}"))
        entry = rep["functions"].get(function) or {}
        insns, flow, arch = entry.get("insns"), entry.get("flow"), rep.get("arch")
        if insns is None and flow is None:
            return None, (409, {"ok": False, "stage": "listing", "code": "no_flow",
                                "error": entry.get("error") or f"no rows for p{pid}"})
        src, target = "latency_recompute", dict(rep.get("target") or {"patch_id": pid})
        if rep.get("stale_warning"):
            target["stale_warning"] = rep["stale_warning"]
    if not isinstance(flow, dict) or not isinstance(flow.get("rw"), list) \
            or not isinstance(flow.get("blocks"), list) or not flow["blocks"]:
        return None, (409, {"ok": False, "stage": "listing", "code": "no_flow",
                            "error": f"{name} {function} has no flow (sassflow is fail-closed "
                                     "for this listing): no pipeline, bank or dependency answer",
                            "name": name, "function": function})
    canon = canon_arch(arch) if isinstance(arch, str) else None
    if canon is None or not _ARCH_RE.match(canon):
        return None, (409, {"ok": False, "stage": "listing", "code": "no_arch",
                            "error": f"{name}'s artifact names no SM arch ({arch!r})"})
    return of_rows(name, function, canon, pid, src, insns, flow, target), None


def of_rows(name: str, function: str, canon: str, pid: int, src: str, insns, flow: dict,
            target: Optional[dict] = None) -> Listing:
    """The listing of rows in hand, as the pane shows them."""
    insns = insns if isinstance(insns, list) else []
    # drop the dead trap and NOP pad (sass_tail.find): a suffix, so idx holds
    # and the hidden rows post as no row, as the pane posts them
    every = insns
    cut = sass_tail.find(insns, flow)
    hidden = 0
    if cut is not None:
        insns, hidden = insns[:cut["arr"]], cut["insns"]
    L = Listing(name, function, canon, pid, src, insns, flow, target or {})
    L.tail_hidden, L.all_insns = hidden, every
    return L


def post_body(L: Listing) -> dict:
    """The body the pane would post (sasspipe.js requestOf)."""
    ic, sass, _addr = L.by_idx()
    fl = L.flow
    return {"arch": L.arch, "function": L.function, "ic": ic, "sass": sass,
            "rw": fl.get("rw"), "regs": fl.get("regs") or [], "blocks": fl.get("blocks"),
            "edges": fl.get("edges") if isinstance(fl.get("edges"), list) else []}


def pane_body(L: Listing) -> dict:
    """The body the pane would post to ``sass_pane`` (sasspane.js bodyOf): its rows in order, a
    label as ``{label}``, and the flow's fields the analyses read."""
    rows = [{"label": str(i["label"])} if i.get("label") is not None
            else {k: i[k] for k in ("idx", "sass", "ic") if i.get(k) is not None} for i in L.insns]
    fl, flow = L.flow, {}
    for k in ("ctrl", "blocks", "edges", "calls", "sb_deps"):
        if fl.get(k) is not None:
            flow[k] = fl[k]
    for k, keep in (("cfg_notes", ("bra_unresolved", "term_indirect")),
                    ("flags", ("indirect_branch_unresolved",))):
        if isinstance(fl.get(k), dict):
            flow[k] = {f: fl[k][f] for f in keep if fl[k].get(f) is not None}
    return {"arch": L.arch, "insns": rows, "flow": flow}


def rows_window(body: dict, n: int, omit: str = "or omit it for every row"):
    """``rows`` -> ``((lo, hi), None)`` clipped to ``n`` (0-based idx, ``hi``
    exclusive), ``(None, None)`` when absent, or ``(None, refusal)`` whose hint
    ends with ``omit``."""
    rows = body.get("rows")
    if rows is None:
        return None, None
    ok = (isinstance(rows, list) and len(rows) == 2
          and all(isinstance(v, int) and not isinstance(v, bool) for v in rows)
          and 0 <= rows[0] < rows[1])
    hint = f"send 'rows': [lo, hi], e.g. [0, 50] for the first 50 rows, {omit}"
    if not ok:
        return None, _bad(f"'rows' must be [lo, hi]: instruction idx, 0-based, 0 <= lo < hi "
                          f"(hi exclusive; the UI's # is idx + 1), got {json.dumps(rows)}", hint)
    if rows[0] >= n:
        return None, _bad(f"'rows' starts at idx {rows[0]}; the listing has {n} rows (idx 0..{n - 1})",
                          hint)
    return (rows[0], min(rows[1], n)), None


def cut_section(body: dict, section):
    """``post_body``'s body cut to ``section``, ``[lo, hi]`` in flow idx (hi exclusive) spanning whole blocks:
    the rows inside, their blocks numbered from 0 with rows from lo, and the edges among them; ``regs`` stays
    whole. -> ``(body, {lo, hi, blocks, edges_dropped}, None)`` or ``(None, None, refusal)``. The edges into
    or out of the section are dropped, so the walk enters it with nothing in flight and ends at its last row."""
    n, blocks = len(body["ic"]), body["blocks"]
    hint = "a section is whole blocks: from a block's first row to after a block's last (flow.blocks)"
    if not (isinstance(section, list) and len(section) == 2
            and all(isinstance(v, int) and not isinstance(v, bool) for v in section)
            and 0 <= section[0] < section[1] <= n):
        return None, None, _bad(f"'section' must be [lo, hi]: flow idx, 0 <= lo < hi <= {n} (hi exclusive), "
                                f"got {json.dumps(section)}", hint)
    lo, hi = section
    if not (any(b["first"] == lo for b in blocks) and any(b["last"] == hi - 1 for b in blocks)):
        wlo = max((b["first"] for b in blocks if b["first"] <= lo), default=0)
        whi = min((b["last"] for b in blocks if b["last"] >= hi - 1), default=n - 1) + 1
        return None, None, _bad(f"'section' [{lo}, {hi}] cuts a block; the whole blocks around it are "
                                f"[{wlo}, {whi}]", hint)
    new = {b["id"]: i for i, b in enumerate(b for b in blocks if lo <= b["first"] and b["last"] < hi)}
    edges = [[new[u], new[v], *rest] for u, v, *rest in body["edges"] if u in new and v in new]
    cut = dict(body, ic=body["ic"][lo:hi], sass=body["sass"][lo:hi], rw=body["rw"][lo:hi], edges=edges,
               blocks=[dict(b, id=new[b["id"]], first=b["first"] - lo, last=b["last"] - lo)
                       for b in blocks if b["id"] in new])
    touching = sum(1 for u, v, *_ in body["edges"] if u in new or v in new)
    return cut, {"lo": lo, "hi": hi, "blocks": len(new), "edges_dropped": touching - len(edges)}, None


def _forget_scope(data_dir) -> None:
    if data_dir is None:
        clear()
    else:
        # A work root can be anywhere. Inspect only this bounded cache's file identities;
        # a valid parse in any other workspace stays warm.
        prune()


_items.on_forget_scope(_forget_scope)
