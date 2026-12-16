"""A run-compare's reference side, bound by parameter name. Args derived from the
current signature would land by position in a reference built from another
signature. The reference's signature comes from its frozen sources: identical
signatures bind positionally, same-named same-typed parameters bind by name
(fills pinned to the current position's salt), and anything else refuses
``ref_signature_differs`` before any launch.
"""
from __future__ import annotations

import os
import tempfile
import threading
from rsi_core import forksafe
import time
from typing import Optional, Tuple

from rsi_core import identity, serve_mode
from .. import items, product_cache

# (artifact sha, kernel, symbol, the build's -I dirs and defines) -> (the answer, what the
# parse read outside the frozen tree); bounded
_MEMO: dict = {}
_MEMO_MAX = 64
_MEMO_LOCK = forksafe.fresh(threading.Lock())           # guards _MEMO
_MEMO_EPOCH = 0

@items.on_forget_scope
def _forget_scope(root=None):
    global _MEMO_EPOCH
    # every run prunes an older run's .h5 payload, which no answer here read (each is a version's
    # frozen source): dropping them all then made each paired run parse its reference again
    if items.forgetting_only({"payload"}):
        return
    with _MEMO_LOCK:
        _MEMO_EPOCH += 1
        _MEMO.clear()


HINT = ("add new parameters at the END of the signature, so an older "
        "reference sees the same prefix, or pin a reference built from the "
        "same signature (ref_set {name, version})")


def _norm(t) -> str:
    return " ".join(str(t or "").split())


def frozen_params(art: dict, art_sha: Optional[str], qualified_name: str,
                  symbol: Optional[str] = None, build: Optional[dict] = None):
    """``(signature, why, dirty)`` for ``qualified_name`` in ``art``'s frozen
    sources, parsed as ``build`` (its version's build block) compiled them.
    ``dirty`` names a fatal diagnostic of a recovered parse, trusted only
    where it cannot change the answer. A clean answer is memoized while every
    header the parse read outside the frozen tree holds its bytes; a refusal,
    a recovered parse or a parse that cannot say what it read is not kept."""
    memo = product_cache.memory_memo(__name__, _MEMO)
    build = build if isinstance(build, dict) else {}
    key = ((art_sha, qualified_name, symbol, repr(build.get("include_dirs")),
            repr(build.get("defines"))) if art_sha else None)
    with _MEMO_LOCK:
        epoch = _MEMO_EPOCH
        hit = memo.get(key) if memo is not None and key is not None else None
    if hit is not None and hit[1].current():
        return hit[0]
    got, reads = _frozen_params(art, qualified_name, symbol, build)
    if memo is not None and key is not None and got[0] is not None and got[2] is None and reads is not None:
        with _MEMO_LOCK:
            if epoch == _MEMO_EPOCH:
                memo.pop(key, None)
                if len(memo) >= _MEMO_MAX:
                    memo.pop(next(iter(memo)))
                memo[key] = (got, reads)
    return got


def _frozen_params(art: dict, qualified_name: str, symbol: Optional[str], build: dict):
    """``((signature, why, dirty), read set)``: :func:`frozen_params` without the memo, with what
    the parse read outside the frozen tree (None when it cannot say). Every build, a tree or one
    file, parses its frozen copy with the search its compiles ran, relative to that copy's root
    (``buildmemo.tree_search_dirs``: a tree's recorded -I dirs in their order, else the root,
    which a one-file build also searched), and never a live directory, so a header the snapshot
    did not keep is missing rather than read as it is now."""
    files = _frozen_files(art)
    if files is None:
        return (None, "the reference's artifact keeps no source", None), None
    why = _escape_why(files, build)
    if why is not None:
        return (None, why, None), None
    from ..entries import (_allowed_dep_roots, _has_include_ok, _scan_text, ast_params_for,
                           list_global_entries)
    from .buildmemo import tree_search_dirs
    with tempfile.TemporaryDirectory(prefix="kscope-refsig-") as root:
        rroot = os.path.realpath(root)
        inside = lambda p: p == rroot or p.startswith(rroot + os.sep)  # noqa: E731
        paths = []
        for f in files:
            p = os.path.join(rroot, os.path.normpath(f["path"]))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w") as fh:
                fh.write(f["orig_source"])
            paths.append(p)
        incs = [os.path.normpath(os.path.join(rroot, d)) for d in tree_search_dirs(build)]
        system: list = []
        started = time.time_ns()
        try:
            listing = list_global_entries(paths[0], includes=incs, project_root=rroot,
                                          defines=build.get("defines") or None,
                                          system_out=system)
        except Exception as e:  # the parse is the authority or nothing
            return (None, f"its frozen source did not parse ({type(e).__name__}: {e})", None), None
        # the frozen tree's bytes are named by the artifact's sha; what lies outside it is not
        deps = listing.get("deps")
        reads = None
        # an absent header a __has_include asked about leaves no read to check, and may appear
        # later: the parse is kept only when entries' closure memo could answer every probe
        # (a literal name inside the tree or the toolkit's dirs, never a macro or an escape)
        allowed = _allowed_dep_roots(incs, rroot)
        probes_ok = all(_has_include_ok(_scan_text(f["orig_source"].encode()), allowed)
                        for f in files)
        if isinstance(deps, list) and probes_ok \
                and all(sig is not None for _raw, _p, sig in system):
            # the system headers by the spelling the parse read them through, whose links
            # Reads checks on the way
            reads = identity.Reads.of([p for p in deps if not inside(p)]
                                      + [raw for raw, _p, _sig in system], started_ns=started)
    # a missing header leaves an error-recovered parse with possibly wrong types;
    # the usual CUDA builtin noise on a .cu file does not
    miss = [m for m in listing.get("missing") or [] if isinstance(m, str)]
    dirty = (f"its frozen source did not parse cleanly ({miss[0][:120]})"
             if miss else None)
    ents = listing.get("entries") or []
    ap = ast_params_for(ents, qualified_name)
    if ap is None and symbol:
        # overloads: the one whose mangling is the symbol
        exact = [e for e in ents if e.get("mangled_guess") == symbol
                 and qualified_name in (e.get("name"), e.get("qualified_name"))]
        ap = exact[0]["params"] if len(exact) == 1 else None
    if ap is None:
        return (None, (f"its frozen source declares no single kernel "
                       f"{qualified_name!r}") + (f"; {dirty}" if dirty else ""), None), None
    return ([(p["name"], p.get("canonical") or p["type"]) for p in ap], None, dirty), reads


def _frozen_files(art) -> Optional[list]:
    """The frozen sources a reference parses, as ``[{path, orig_source}]``: the artifact's tree,
    or its one source as ``kernel.cu``; None when it keeps none."""
    files = art.get("files") if isinstance(art, dict) else None
    if isinstance(files, list) and files and all(
            isinstance(f, dict) and isinstance(f.get("path"), str)
            and isinstance(f.get("orig_source"), str) for f in files):
        return files
    main = art.get("orig_source") if isinstance(art, dict) else None
    return [{"path": "kernel.cu", "orig_source": main}] if isinstance(main, str) else None


def _escape_why(files: list, build: dict) -> Optional[str]:
    """Why a frozen tree cannot be laid out as it was built, or None: a source path or a
    recorded include dir that leaves the tree (the scratch copy holds no links, so the
    spelling decides)."""
    from .buildmemo import tree_search_dirs

    def leaves(p, is_file):
        n = os.path.normpath(p)
        return (os.path.isabs(p) or n == ".." or n.startswith(".." + os.sep)
                or (is_file and n in (".", "")))
    for f in files:
        if leaves(f["path"], True):
            return f"a frozen source path escapes its tree: {f['path']!r}"
    for d in tree_search_dirs(build if isinstance(build, dict) else {}):
        if leaves(d, False):
            return f"a recorded include dir escapes its tree: {d!r}"
    return None


def _render(sig: list, other: list) -> str:
    """``(a, b, ...)`` marking parameters the other side types differently."""
    otypes = dict(other)
    cells = [f"{n}: {t}" if n in otypes and _norm(otypes[n]) != _norm(t) else n
             for n, t in sig]
    if len(cells) <= 8:
        return "(" + ", ".join(cells) + ")"
    diff = [i for i in range(len(sig))
            if i >= len(other) or sig[i][0] != other[i][0]
            or _norm(sig[i][1]) != _norm(other[i][1])][:3]
    keep = {0} | {j for i in diff for j in (i - 1, i, i + 1)
                  if 0 <= j < len(cells)}
    out, last = [], -1
    for i in sorted(keep):
        if i > last + 1:
            out.append("...")
        out.append(cells[i])
        last = i
    if last < len(cells) - 1:
        out.append("...")
    return "(" + ", ".join(out) + ")"


def refusal(ref: Optional[list], cur: list, why: str = "") -> Tuple[int, dict]:
    """The refusal before any launch; ``ref`` None means its signature is unknown."""
    if ref is None:
        return 409, {"ok": False, "stage": "resolve",
                     "code": "ref_signature_unknown",
                     "error": (f"the reference's signature is unknown ({why}), "
                               f"so it cannot be bound to the current "
                               f"{_render(cur, cur)}; it was not launched"),
                     "hint": HINT}
    return 409, {"ok": False, "stage": "resolve", "code": "ref_signature_differs",
                 "error": (f"ref signature differs: {_render(ref, cur)} vs "
                           f"{_render(cur, ref)} (reference vs current)"
                           + (f": {why}" if why else "")
                           + "; the reference cannot be bound by name, so it "
                             "was not launched"),
                 "hint": HINT}


def bind(ref: list, cur: list) -> Tuple[Optional[list], Optional[str]]:
    """``(order, None)`` with ``order[j]`` the current index of reference
    parameter ``j``, or ``(None, why)``."""
    if [(n, _norm(t)) for n, t in ref] == [(n, _norm(t)) for n, t in cur]:
        return list(range(len(cur))), None
    names = [n for n, _t in cur]
    if any(not n for n in names + [n for n, _t in ref]) \
            or len(set(names)) != len(names) \
            or len({n for n, _t in ref}) != len(ref):
        return None, "a parameter has no name, or a name repeats"
    order = []
    for n, t in ref:
        if n not in names:
            return None, f"the current kernel has no parameter {n!r}"
        i = names.index(n)
        if _norm(cur[i][1]) != _norm(t):
            return None, f"{n!r} changed type"
        order.append(i)
    return order, None


def unsupported(args_spec: list, expected_map) -> Optional[str]:
    """Why a by-name binding cannot be built for this run, or None."""
    if expected_map:
        return ("the plan's expected outputs are addressed by position for "
                "both sides of the dispatch")
    for a in args_spec:
        if not isinstance(a, dict):
            return "an argument row is not a plain buffer or scalar"
        if a.get("hidden") or a.get("kind") not in ("buffer", "scalar"):
            return (f"a {a.get('kind')!r} row ([buffers] row, tensor map or "
                    "captured parameter bytes) is addressed by position")
        if a.get("pack") is not None:
            return "a packed buffer is addressed by its group's position"
        if a.get("init") in _PAGE_SIDE_FILLS or a.get("page_side_of") is not None:
            return ("a page_side/side_hash table names its target buffer by "
                    "position")
        if a.get("expected") is not None:
            return "an expected output is addressed by position"
    return None


# the measured side tables (page_side.FILLS) name a target by index
_PAGE_SIDE_FILLS = ("page_side", "side_hash")


def ref_spec(args_spec: list, order: list) -> list:
    """The reference's args by name, position-dependent fills pinned to their current salt."""
    from ..seed_policy import fill_salt, position_dependent
    out = []
    for j, i in enumerate(order):
        a = dict(args_spec[i])
        if a.get("kind") == "buffer" and j != i:
            init = a.get("init", "zero")
            if position_dependent(init, a):
                a["salt"] = fill_salt(init, a, i)
        out.append(a)
    return out


def remap_result(rr, order: list, n: int) -> None:
    """Per-parameter results back at current positions, so the compare matches by name."""
    outs = list(getattr(rr, "outputs", None) or [])
    new = [None] * n
    for j, i in enumerate(order):
        if j < len(outs):
            new[i] = outs[j]
    rr.outputs = new
    op = getattr(rr, "output_params", None)
    if isinstance(op, dict):
        rr.output_params = {k: [order[p] for p in v if 0 <= p < len(order)]
                            for k, v in op.items()}


def binding_block(ref: list, cur: list, order: list) -> dict:
    """The reply's ``ref_binding``: what the reference ran with."""
    sent = set(order)
    return {"by": "name", "ref": [n for n, _t in ref],
            "current": [n for n, _t in cur],
            "not_sent": [cur[i][0] for i in range(len(cur)) if i not in sent]}


def resolve(ref_cubin_path: str, art: dict, art_sha: Optional[str], entry,
            symbol: str, function: str, args_spec: list, meta: list,
            expected_map, build: Optional[dict] = None, pinned_symbol: Optional[str] = None):
    """``(ref_symbol, order, binding, refusal)``; ``order`` None is positional.
    ``build``: the reference version's build block, which its sources parse with. ``pinned_symbol``: the
    reference's function the pin names (ref_set's ``function``), which runs in place of ``symbol``'s namesake;
    its parameters bind to ours by name as any other symbol's do."""
    from ..entries import entry_catalog
    try:
        with open(ref_cubin_path, "rb") as f:
            rcat = entry_catalog(f.read())
    except (OSError, ValueError):
        rcat = None
    qn = entry.get("qualified_name") if isinstance(entry, dict) else None
    rent = None
    if pinned_symbol:
        rent = next((e for e in rcat or [] if e.get("symbol") == pinned_symbol), None)
        if rent is None:
            return symbol, None, None, (409, {
                "ok": False, "stage": "resolve", "code": "ref_function_missing",
                "error": f"the pinned reference has no kernel function {pinned_symbol!r}, the one its pin "
                         "names, so it was not launched",
                "hint": "pin the reference again (ref_set {name, version, function})"})
    elif rcat is not None:
        rent = next((e for e in rcat if e.get("symbol") == symbol), None)
        if rent is None and qn:
            # a changed C++ signature has another mangled symbol: the one entry of the same name
            same = [e for e in rcat if e.get("qualified_name") == qn]
            rent = same[0] if len(same) == 1 else None
        if rent is None:
            return symbol, None, None, (409, {
                "ok": False, "stage": "resolve",
                "error": f"symbol {symbol!r} does not exist in the reference "
                         "version's cubin — the pinned reference predates "
                         "this kernel"})
    ref_symbol = rent["symbol"] if rent is not None else symbol
    rtypes = rent.get("params") if rent is not None else None
    cur = [(m.get("name") or "", m.get("type") or "")
           for a, m in zip(args_spec, meta)
           if not (isinstance(a, dict) and a.get("hidden"))]
    why = _escape_why(_frozen_files(art) or [], build)
    if why is not None:
        # a snapshot laid out outside its tree names nothing, so no positional fallback either
        return symbol, None, None, (409, {
            "ok": False, "stage": "resolve", "code": "ref_snapshot_escapes",
            "error": f"the reference's frozen snapshot cannot be read as it was built ({why}), "
                     "so it was not launched",
            "hint": "pin a reference this serve built (ref_set {name, version})"})
    # frozen names are read even when the symbol vouches for types:
    # k(float* x, float* out) -> k(float* out, float* x) keeps the symbol
    ref, why, dirty = frozen_params(
        art, art_sha, (rent or {}).get("qualified_name") or qn or function,
        symbol=ref_symbol if rtypes is not None else None, build=build)
    if rtypes is not None:
        # a C++ symbol's demangled types are the authority; the source only names them
        if ref is None or len(ref) != len(rtypes):
            if ref_symbol == symbol and rtypes == (entry or {}).get("params"):
                # names unknowable: positional, and said
                return symbol, None, {"by": "position", "names": "unrecovered"}, None
            return symbol, None, None, refusal(None, cur, why or "its frozen "
                                               "source names another parameter count")
        ref = [(n, t) for (n, _t), t in zip(ref, rtypes)]
    if ref is None:
        return symbol, None, None, refusal(None, cur, why)
    # a pinned function (pinned_symbol) is the reference by the person's choice, so its own symbol launches
    same_fn = ref_symbol == symbol or bool(pinned_symbol)
    if [(n, _norm(t)) for n, t in ref] == [(n, _norm(t)) for n, t in cur] and same_fn:
        # an identical signature launches identical args, whatever a parse reported
        return ref_symbol, None, None, None
    if dirty:
        # a different signature from a recovered parse is never bound
        return symbol, None, None, refusal(None, cur, dirty)
    order, why = bind(ref, cur)
    if order is None:
        fb = _positional(ref, cur)
        if fb is not None and fb != "reorder" and ref_symbol == symbol:
            # the same types with names differing only where one side is
            # anonymous or renamed: a rename looks like a swap, so stay positional
            return symbol, None, fb, None
        if fb == "reorder":
            why = ("a parameter both signatures name sits at another "
                   "position: a reorder, not a rename")
        return symbol, None, None, refusal(ref, cur, why)
    if order == list(range(len(cur))) and same_fn:
        return ref_symbol, None, None, None    # the positional binding
    why = unsupported(args_spec, expected_map)
    if why is not None:
        return symbol, None, None, refusal(ref, cur, why)
    return ref_symbol, order, binding_block(ref, cur, order), None


def _anonymous(names: list, generated: bool) -> set:
    """Indexes whose name proves nothing: empty, repeated, or a generated ``p<i>``."""
    return {i for i, n in enumerate(names)
            if not n or names.count(n) > 1 or (generated and n == f"p{i}")}


def _positional(ref: list, cur: list):
    """The positional fallback's ``ref_binding``, ``"reorder"`` when a shared
    name moved, or None; anonymous parameters are wildcards."""
    if len(ref) != len(cur) or any(_norm(a[1]) != _norm(b[1])
                                   for a, b in zip(ref, cur)):
        return None
    rn, cn = [r[0] for r in ref], [c[0] for c in cur]
    ar, ac = _anonymous(rn, False), _anonymous(cn, True)
    real_r = {n: i for i, n in enumerate(rn) if i not in ar}
    real_c = {n: i for i, n in enumerate(cn) if i not in ac}
    if any(real_r[n] != real_c[n] for n in set(real_r) & set(real_c)):
        return "reorder"
    block = {"by": "position"}
    renamed = {rn[i]: cn[i] for i in range(len(rn))
               if i not in ar and i not in ac and rn[i] != cn[i]}
    if renamed:
        block["renamed"] = renamed
    anon = sorted(ar | ac)
    if anon:
        block["anonymous"] = anon
    block["note"] = ("the reference's parameters differ only by name "
                     "(renamed or unnamed) over the same types: bound by position")
    return block
