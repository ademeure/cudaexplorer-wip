"""GET /api/artifact_slice: part of a big artifact, so the webui never parses
the whole file on its main thread.

``function`` keeps one entry of ``functions`` (global sections intact);
``sections`` names the heavy sections to include (the rest are small and always
ship); the two compose, and ``sections`` alone keeps every function. Without
either the reply is the ``slice`` descriptor alone: every function in artifact
order with instruction counts, never a functions-less pseudo-artifact. Kept
values are byte-for-byte the artifact's, dropped sections are absent (never
stubbed), and an unknown function or artifact refuses naming what exists.

``fields`` projects dotted paths (a key of each selected function, else of the
artifact); an unknown path refuses ``unknown_field``, and a function lacking one
is listed in ``slice.missing``. ``rows: [lo, hi)`` cuts row-indexed values per
ROW_RULES and, alone, is all the reply carries. Every other value comes whole,
and ``slice.rows`` says which were cut.

The artifact is parsed once per version and shared with the serve's other readers
(``artifact_parse``), and the descriptor every banner asks for is cached by file
identity.
"""
import collections
import json
import os
import re
import threading
from typing import List, Optional, Tuple

from rsi_core import forksafe

from .. import items
from . import artifact_parse
from ..statkey import stat_key, still

SLICE_SCHEMA = "lineinfo-split/artifact-slice@1"

# The heavy sections (per-function, then global): the only names ``sections=`` accepts.
FN_SECTIONS = ("split_insns", "orig_insns", "ptx_insns", "flow", "latency",
               "register_map")
GLOBAL_SECTIONS = ("ptx_source",)
SECTIONS = FN_SECTIONS + GLOBAL_SECTIONS

# The one other name a reader may give: a version item's frozen artifact, which a descriptor's
# ``resources.artifact`` names and diff references point at (versions.py). It is an item reference
# (``items.ref``), or a publication's own path, and is opened in the item's live publication.
_PUBLICATION = re.compile(r"(?:@[0-9a-f]{32})?")


def _version_artifact(name: str) -> bool:
    """Whether ``name`` is a version item's frozen artifact: ``items/version/<id>[@<nonce>]/
    artifact.json``, ``<id>`` any form a version id takes (versions.is_version_id)."""
    if "/" not in name:
        return False
    from ..versions import ARTIFACT_FILE, KIND, is_version_id
    parts = name.split("/")
    if len(parts) != 4 or parts[0] != "items" or parts[1] != KIND or parts[3] != ARTIFACT_FILE:
        return False
    iid, at, nonce = parts[2].partition("@")
    return is_version_id(iid) and bool(_PUBLICATION.fullmatch(at + nonce))


def _generation(data_dir: str, real: str, st) -> str:
    """Which build the file at ``real`` holds. A version item's artifact is named by its content,
    the version id and the sha256 of its decoded bytes, which stay when the same bytes move to a new
    publication in another encoding. Any other file is named
    by its identity."""
    from ..versions import ARTIFACT_FILE, KIND
    parent = os.path.dirname(real)
    if os.path.basename(real) == ARTIFACT_FILE and \
            os.path.dirname(parent) == os.path.realpath(os.path.join(items.root(data_dir), KIND)):
        iid = os.path.basename(parent).partition("@")[0]
        try:
            doc = items.get(data_dir, KIND, iid)
        except items.ItemError:
            doc = None
        meta = (doc or {}).get("meta")
        hashes = meta.get("hashes") if isinstance(meta, dict) else None
        sha = hashes.get("artifact_sha256") if isinstance(hashes, dict) else None
        if isinstance(sha, str) and sha:
            return f"{iid}:{sha}"
    return f"{st.st_mtime_ns}:{st.st_size}:{st.st_ino}"


_DESC_CACHE: dict = forksafe.fresh({})           # realpath -> ((mtime_ns, size), descriptor)
_DESC_CACHE_MAX = 64
# Serialized replies keyed by file identity: panes asking for their own section
# share bytes, and a rebuilt artifact is never served from here.
_BODY_CACHE: dict = forksafe.fresh({})           # key -> bytes
_BODY_CACHE_MAX = 96 * 1024 * 1024
_BYTES = forksafe.fresh(collections.Counter())    # "bodies": the bytes _BODY_CACHE holds, emptied with it
_BODY_LOCK = forksafe.fresh(threading.Lock())
_CACHE_EPOCH = 0


def _forget_scope(data_dir):
    global _CACHE_EPOCH
    root = os.path.realpath(data_dir) if data_dir is not None else None
    with _BODY_LOCK:
        _CACHE_EPOCH += 1
        for key in list(_BODY_CACHE):
            if root is None or key[0] == root:
                _BYTES["bodies"] -= len(_BODY_CACHE.pop(key))
        for path in list(_DESC_CACHE):
            if root is None or path.startswith(root + os.sep):
                _DESC_CACHE.pop(path, None)


# how ``rows`` cuts each row-indexed value: "idx" by the item's idx, "pos"
# parallel to idx, "edge" either end of [a, b, ...], "span" a {first, last} overlap
ROW_RULES = {
    ("split_insns",): "idx", ("orig_insns",): "idx",
    ("flow", "ctrl"): "pos", ("flow", "rw"): "pos", ("flow", "live_counts"): "pos",
    ("flow", "raw_deps"): "edge", ("flow", "sb_deps"): "edge",
    ("flow", "blocks"): "span", ("latency", "blocks"): "span",
}
_NAMES_SHOWN = 40
# names agents reach for, aliased only where the artifact has no such key;
# ``slice.aliases`` says what was read
FIELD_ALIASES = {"source": "orig_source", "src": "orig_source", "cuda": "orig_source",
                 "cu": "orig_source", "ptx": "ptx_source", "sass": "orig_insns",
                 "registers": "register_map", "regmap": "register_map"}
COMMON_FIELDS = ("orig_source", "ptx_source", "arch", "orig_insns", "split_insns",
                 "flow.blocks", "register_map.by_register", "latency.blocks")


def parse_fields(spec) -> Tuple[Optional[list], str]:
    """``fields`` as dotted paths (list or comma-separated string), or ``(None, error)``."""
    if spec is None:
        return None, ""
    if isinstance(spec, str):
        spec = [x.strip() for x in spec.split(",")]
    if not isinstance(spec, list) or not all(isinstance(x, str) for x in spec) \
            or not spec:
        return None, ("'fields' must be a list of dotted paths (or one "
                      "comma-separated string), e.g. [\"flow.blocks\", \"arch\"]")
    for f in spec:
        if not f or any(not seg for seg in f.split(".")):
            return None, f"'fields' has an empty path segment in {f!r}"
    return list(dict.fromkeys(spec)), ""


def parse_rows(spec) -> Tuple[Optional[Tuple[int, int]], str]:
    """``rows`` as ``(lo, hi)`` from ``[lo, hi]`` or ``"lo:hi"``, or ``(None, error)``."""
    if spec is None:
        return None, ""
    if isinstance(spec, str):
        a, sep, b = spec.partition(":")
        try:
            spec = [int(a), int(b)] if sep else None
        except ValueError:
            spec = None
    ok = (isinstance(spec, (list, tuple)) and len(spec) == 2
          and all(isinstance(x, int) and not isinstance(x, bool) for x in spec)
          and 0 <= spec[0] < spec[1])
    if not ok:
        return None, ("'rows' must be [lo, hi] or \"lo:hi\": SASS rows lo <= idx < hi, "
                      "counted from 0 (the UI's # is idx + 1)")
    return (spec[0], spec[1]), ""


def _names(d: dict) -> str:
    keys = list(d)
    more = f", +{len(keys) - _NAMES_SHOWN} more" if len(keys) > _NAMES_SHOWN else ""
    return ", ".join(map(str, keys[:_NAMES_SHOWN])) + more


def _get_path(value, path):
    for seg in path:
        if not isinstance(value, dict) or seg not in value:
            return False, None
        value = value[seg]
    return True, value


# keys a build gives each section: a missing path under one is a gap, anything else a typo
SECTION_KEYS = {
    "flow": {"schema", "sources", "blocks", "edges", "calls", "cfg_notes", "ctrl", "regs",
             "live", "live_counts", "rw", "raw_deps", "raw_deps_xcall", "sb_deps",
             "flags", "validation"},
    "register_map": {"schema", "level", "method", "bindings", "by_register", "unrolled_suspects"},
    "latency": {"schema", "model", "block_model", "disclaimer", "cannot_say", "sources",
                "classes_source", "classes", "blocks", "flags", "cache_levels", "path",
                "attribution"},
}


def _known_gap(field: str) -> bool:
    parts = field.split(".")
    if parts[0] not in FN_SECTIONS:
        return False
    if len(parts) == 1:
        return True
    return len(parts) == 2 and parts[1] in SECTION_KEYS.get(parts[0], set())


def _put_path(out: dict, path, value) -> None:
    for seg in path[:-1]:
        out = out.setdefault(seg, {})
    out[path[-1]] = value


def _field_refusal(field: str, fn_sample: dict, art: dict) -> Tuple[int, dict]:
    """Where ``field`` stops resolving, and what exists there."""
    path = field.split(".")
    base, where = (fn_sample, "the function") if path[0] in fn_sample else (art, "the artifact")
    cur, done = base, []
    for seg in path:
        if not isinstance(cur, dict) or seg not in cur:
            break
        cur, done = cur[seg], done + [seg]
    at = ".".join(done) or where
    have = (_names(cur) if isinstance(cur, dict)
            else f"a {type(cur).__name__}, not an object")
    if not done:
        have = (f"function keys: {_names(fn_sample)}; artifact keys: "
                f"{_names({k: 1 for k in art if k != 'functions'})}")
    names = [str(k) for k in cur] if isinstance(cur, dict) else []
    if not done:
        names = [str(k) for k in fn_sample] + [str(k) for k in art if k != "functions"]
    return 400, {"ok": False, "stage": "request", "code": "unknown_field",
                 "error": f"no field {field!r}: at {at} there is {have}",
                 "hint": _field_hint(path[min(len(done), len(path) - 1)], names, done)}


def _field_hint(seg: str, names: list, done: list) -> str:
    """Names near the failed one (substring or difflib), then common fields and aliases."""
    import difflib
    pre = ".".join(done) + "." if done else ""
    near = [n for n in names if len(n) >= 3 and len(seg) >= 3 and (seg in n or n in seg)]
    near += difflib.get_close_matches(seg, names, n=3, cutoff=0.6)
    near = list(dict.fromkeys(near))[:4]
    out = f"did you mean {', '.join(pre + n for n in near)}? " if near else ""
    return (out + f"common: {', '.join(COMMON_FIELDS)}; aliases: "
            + ", ".join(sorted({k for k in FIELD_ALIASES if len(k) > 2})))


def _cut_rows(fn: dict, lo: int, hi: int) -> Tuple[dict, list, list]:
    """``fn`` cut to rows ``[lo, hi)``, with the heavy paths cut and kept whole."""
    out = dict(fn)
    cut = []
    for path, rule in ROW_RULES.items():
        found, v = _get_path(out, path)
        if not found or not isinstance(v, list):
            continue
        if rule == "idx":
            # a label record (no idx) belongs to the row after it, as the SASS pane shows
            new, pending = [], []
            for r in v:
                if not isinstance(r, dict):
                    continue
                if not isinstance(r.get("idx"), int):
                    if "label" in r:
                        pending.append(r)
                    continue
                if lo <= r["idx"] < hi:
                    new += pending + [r]
                pending = []
        elif rule == "pos":
            new = v[lo:hi]
        elif rule == "edge":
            keep = [j for j, e in enumerate(v)
                    if isinstance(e, list) and len(e) >= 2
                    and any(isinstance(x, int) and lo <= x < hi for x in e[:2])]
            new = [v[j] for j in keep]
            if path == ("flow", "raw_deps"):
                remap = {old: j for j, old in enumerate(keep)}
                xc = (out.get("flow") or {}).get("raw_deps_xcall")
                if isinstance(xc, list):
                    out["flow"] = dict(out["flow"], raw_deps_xcall=[
                        remap[i] for i in xc if isinstance(i, int) and i in remap])
                    cut.append("flow.raw_deps_xcall")
        else:
            new = [b for b in v if isinstance(b, dict)
                   and isinstance(b.get("first"), int) and isinstance(b.get("last"), int)
                   and b["first"] < hi and b["last"] >= lo]
        head, last = path[:-1], path[-1]
        if head:
            parent = dict(out[head[0]])
            parent[last] = new
            out[head[0]] = parent
        else:
            out[last] = new
        cut.append(".".join(path))
    # every other container comes whole, named so an agent knows it was not narrowed
    whole = []
    for k, v in fn.items():
        if isinstance(v, dict):
            whole += [f"{k}.{kk}" for kk, vv in v.items()
                      if isinstance(vv, (list, dict)) and f"{k}.{kk}" not in cut]
        elif isinstance(v, list) and k not in cut:
            whole.append(k)
    return out, sorted(cut), sorted(whole)


def parse_sections(spec: Optional[str]) -> Tuple[Optional[frozenset], str]:
    """``"a,b"`` -> the set to keep, ``(None, "")`` for all, or ``(None, error)``
    for an unknown name: a typo must not quietly serve a different artifact."""
    if spec is None:
        return None, ""
    want = [s.strip() for s in spec.split(",") if s.strip()]
    bad = [s for s in want if s not in SECTIONS]
    if bad:
        return None, (f"unknown section(s) {', '.join(sorted(bad))} — "
                      f"choose from {', '.join(SECTIONS)}")
    return frozenset(want), ""


def section_list(value, key: str) -> Tuple[Optional[List[str]], str]:
    """A request's JSON list of section names (``fast_sections``, ``inline_slice.sections``) ->
    ``(names, "")``, ``(None, "")`` when absent, or ``(None, error)``. ``[]`` keeps no section
    (a blank ``?sections=`` on GET keeps them all)."""
    if value is None:
        return None, ""
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        return None, f"{key} must be a list of section names ({', '.join(SECTIONS)})"
    bad = sorted({v for v in value if v not in SECTIONS})
    if bad:
        return None, f"{key}: unknown section(s) {', '.join(bad)} — choose from {', '.join(SECTIONS)}"
    return sorted(set(value)), ""


def slice_spec(value) -> Tuple[Optional[dict], str]:
    """A build request's ``inline_slice`` -> ``({function, sections}, "")``, ``(None, "")`` when
    absent, or ``(None, error)``. ``sections`` absent: every section of the function."""
    if value is None:
        return None, ""
    if (not isinstance(value, dict) or set(value) - {"function", "sections"}
            or not isinstance(value.get("function"), str) or not value["function"]):
        return None, "inline_slice must be {function: <name>, sections: [<section>, ...]}"
    secs, bad = section_list(value.get("sections"), "inline_slice.sections")
    if bad:
        return None, bad
    return {"function": value["function"], "sections": secs}, ""


def view_keys_error(body: dict) -> str:
    """Why a build request's slice-mode keys cannot be honoured, or "": ``fast_sections`` trims
    phase A's view of ``fast_function`` (so it needs both and ``phased``), and ``inline_slice``
    shapes ``inline_artifact``'s reply (so it needs that). Checked before any lock, write-back
    or single-use take."""
    secs, bad = section_list(body.get("fast_sections"), "fast_sections")
    if bad:
        return bad
    if secs is not None and not (body.get("phased") is True and isinstance(body.get("fast_function"), str)
                                 and body["fast_function"]):
        return "fast_sections trims phase A's view of fast_function: it needs phased and fast_function"
    spec, bad = slice_spec(body.get("inline_slice"))
    if bad:
        return bad
    if spec is not None and body.get("inline_artifact") is not True:
        return "inline_slice shapes the reply inline_artifact asks for: send inline_artifact: true"
    return ""


def _fn_meta(fns: dict) -> dict:
    """Per-function instruction counts for the banner (byte sizes would cost a
    json.dumps each)."""
    meta = {}
    for name, f in fns.items():
        f = f if isinstance(f, dict) else {}
        insns = f.get("split_insns") or f.get("orig_insns") or []
        meta[name] = {"insns": len(insns) if isinstance(insns, list) else 0}
    return meta


def name_error(name) -> Optional[str]:
    """Why ``?name=`` is not allowed, or None: a basename, or a version item's artifact.
    Checked before the cache, which is keyed on the resolved path."""
    if not isinstance(name, str) or not name:
        return "missing ?name=<artifact file>"
    if _version_artifact(name):
        return None
    head, tail = os.path.split(name)
    if (not tail or tail.startswith(".") or head
            or "\\" in name or "\0" in name or not name.endswith(".json")):
        return (f"invalid artifact name {name!r} — a plain <file>.json under "
                f"the data dir or a version's artifact")
    return None


def confined_path(data_dir: str, name: str) -> Optional[str]:
    """The real path of ``name`` under ``data_dir`` (symlinks followed, then
    re-checked, as /data does), or None. A version item's artifact is found in
    the item's live publication, and is None once the item is gone."""
    base = os.path.realpath(data_dir)
    if _version_artifact(name):
        try:
            name = items.resolve(data_dir, name)
        except items.ItemError:
            return None
    real = os.path.realpath(os.path.join(data_dir, name))
    try:
        if os.path.commonpath((base, real)) != base:
            return None
    except ValueError:
        return None
    return real


# slice_payload's default for an import's stored check: read it from the record
_READ = object()


def slice_payload(data_dir: str, name: str, function: Optional[str],
                  sections: Optional[str] = None,
                  workdir: Optional[str] = None,
                  launch_rows=None, fields=None, rows=None, doc=None,
                  import_check=_READ, import_marker=_READ) -> Tuple[int, dict]:
    """``(http_code, payload)``. ``name`` is the artifact file under ``data_dir``
    (the ``data/<file>`` key); ``sections`` is a comma-separated subset of
    ``SECTIONS`` to keep. ``doc``: the object the file was just written from (recompile_persist),
    so the cut reads nothing; the stat still names its version."""
    keep, bad = parse_sections(sections)
    if bad:
        return 400, {"ok": False, "stage": "request", "code": "bad_request", "error": bad}
    fields, bad = parse_fields(fields)
    if not bad:
        rows, bad = parse_rows(rows)
    if bad:
        return 400, {"ok": False, "stage": "request", "code": "bad_request", "error": bad}
    bad_name = name_error(name)
    if bad_name:
        return 400, {"ok": False, "stage": "request", "error": bad_name}
    real = confined_path(data_dir, name)
    if real is None:
        return 404, {"ok": False, "stage": "request", "code": "unknown_artifact",
                     "error": f"unknown artifact {name!r}"}
    if os.path.dirname(real) == os.path.realpath(data_dir):
        from ..versions import current_artifact_path
        try:
            real = current_artifact_path(data_dir,os.path.basename(real))
        except FileNotFoundError:
            return 404, {'ok': False, 'stage': 'artifact', 'code': 'unknown_artifact',
                         'error': f'unknown artifact {name!r}'}
        except items.ItemError as error:
            return 409,{'ok':False,'stage':'artifact','code':error.code,'error':str(error)}
    if not os.path.isfile(real):
        return 404,{'ok':False,'stage':'artifact','code':'unknown_artifact','error':f'unknown artifact {name!r}'}
    st = os.stat(real)
    key = stat_key(real)
    with _BODY_LOCK:
        epoch = _CACHE_EPOCH
        hit = _DESC_CACHE.get(real)
    if function is None and keep is None and fields is None and rows is None and doc is None:
        if hit is not None and hit[0] == key:
            return 200, {"ok": True, "slice": dict(hit[1])}
    try:
        # shared: every value below is copied out, never changed in place
        art = doc if doc is not None else artifact_parse.load(real)
        if not isinstance(art, dict):
            raise ValueError("artifact JSON is not an object")
    except (OSError, ValueError) as e:
        # unreadable is not "no artifact"
        return 500, {"ok": False, "stage": "artifact",
                     "error": f"artifact {name!r} is unreadable: "
                              f"{type(e).__name__}: {e}"}
    fns = art.get("functions")
    fns = fns if isinstance(fns, dict) else {}
    order = list(fns.keys())
    if function is not None and function not in fns:
        # a plain or demangled name reads its one mangled function (entries.resolve_among)
        from ..entries import resolve_among
        sym, why = resolve_among(order, function)
        if why:
            return 400, {"ok": False, "stage": "request",
                         "code": "ambiguous_function", "error": why,
                         "functions": order}
        function = sym or function
    if function is not None and function not in fns:
        return 404, {"ok": False, "stage": "request",
                     "error": f"unknown function {function!r} in {name}",
                     "functions": order}
    sel = fns if function is None else {function: fns[function]}
    # left out: only sections the artifact has
    present = set(art) & set(GLOBAL_SECTIONS)
    for f in sel.values():
        if isinstance(f, dict):
            present |= set(f) & set(FN_SECTIONS)
    desc = {
        "schema": SLICE_SCHEMA,
        "artifact_file": name,
        "function": function,
        "functions": order,
        "functions_meta": _fn_meta(fns),
        # the JSON's size, which the page shows, also when the file is stored gzip-encoded
        "total_bytes": items.payload_claimed_size(real),
        # which build answered: a pane fetching its section later must not merge two programs
        "generation": _generation(data_dir, real, st),
        "sections": None if keep is None else sorted(keep),
        "sections_omitted": [] if keep is None else sorted(present - keep),
        # proof before any heavy load: SASS equivalence, verification, import origin
        "verified": art.get("verified"),
        "equivalence": art.get("equivalence"),
        "origin": art.get("origin"),
    }
    if doc is None and key is not None and key[2:4] == (st.st_size, st.st_mtime_ns) \
            and still(real, key):
        with _BODY_LOCK:
            if epoch == _CACHE_EPOCH:
                while len(_DESC_CACHE) >= _DESC_CACHE_MAX:
                    _DESC_CACHE.pop(next(iter(_DESC_CACHE)))
                _DESC_CACHE[real] = (key, dict(desc, function=None,
                                               sections=None, sections_omitted=[]))
    if function is None and keep is None and fields is None and rows is None:
        return 200, {"ok": True, "slice": desc}
    out = {k: v for k, v in art.items()
           if k != "functions" and (keep is None or k not in GLOBAL_SECTIONS
                                    or k in keep)}
    if keep is not None:
        sel = {n: ({k: v for k, v in f.items()
                    if k not in FN_SECTIONS or k in keep}
                   if isinstance(f, dict) else f)
               for n, f in sel.items()}
    if rows is not None:
        lo, hi = rows
        cut, whole = set(), set()
        new = {}
        for n, f in sel.items():
            if isinstance(f, dict):
                f, c, w = _cut_rows(f, lo, hi)
                cut |= set(c)
                whole |= set(w)
            new[n] = f
        sel = new
        desc = dict(desc, rows={"lo": lo, "hi": hi, "cut": sorted(cut),
                                "whole": sorted(whole - cut)})
    if workdir is not None and art.get("origin") == "import":
        # an import's launches live in its record (import_ops.overlay_launches),
        # overlaid before projection so ``fields`` can name them
        from .import_ops import overlay_launches, overlay_name
        nm = overlay_name(data_dir, os.path.join(data_dir, name), workdir)
        if nm is not None:
            given = {} if import_check is _READ else {"check": import_check}
            if import_marker is not _READ:
                given["marker"] = import_marker
            out = overlay_launches(dict(out, functions=sel, slice=desc), workdir, nm,
                                   launch_rows, **given)
            sel, desc = out.pop("functions"), out.pop("slice")
    aliases = {}
    if fields is not None:
        have = set(art) | {k for fv in sel.values() if isinstance(fv, dict) for k in fv}
        named = []
        for f in fields:
            head, dot, rest = f.partition(".")
            real = FIELD_ALIASES.get(head)
            if real is not None and head not in have:
                aliases[head] = real
                f = real + dot + rest
            named.append(f)
        fields = list(dict.fromkeys(named))
    rows_only = rows is not None and fields is None and keep is None
    if rows_only:
        # rows alone answers only the row-indexed values, not the sources and
        # globals around them; anything more is asked for by fields or sections
        fields = [".".join(p) for p in (*ROW_RULES, ("flow", "raw_deps_xcall"))
                  if any(isinstance(fv, dict) and _get_path(fv, list(p))[0]
                         for fv in sel.values())]
    if fields is not None:
        if keep is not None:
            left_out = [f for f in fields if f.split(".")[0] in SECTIONS
                        and f.split(".")[0] not in keep]
            if left_out:
                return 400, {"ok": False, "stage": "request", "code": "unknown_field",
                             "error": f"{left_out} name a section 'sections' leaves "
                                      f"out ({sorted(keep)}): add it, or drop 'sections'"}
        sample = next((f for f in sel.values() if isinstance(f, dict) and f), {})
        fn_fields = [f for f in fields if f.split(".")[0] in FN_SECTIONS
                     or any(isinstance(fv, dict) and f.split(".")[0] in fv
                            for fv in sel.values())]
        glob = [f for f in fields if f not in fn_fields]
        for f in glob:
            if f.split(".")[0] == "functions" or not _get_path(out, f.split("."))[0]:
                return _field_refusal(f, sample, art)
        proj, missing = {}, {}
        for n, fv in sel.items():
            proj[n] = {}
            for f in fn_fields:
                found, v = _get_path(fv, f.split(".")) if isinstance(fv, dict) else (False, None)
                if found:
                    _put_path(proj[n], f.split("."), v)
                else:
                    missing.setdefault(n, []).append(f)
        for f in fn_fields:
            # a path no selected function has is a typo; a known section a
            # build did not make is a gap (``missing``)
            head = f.split(".")[0]
            gap = _known_gap(f) and not any(
                isinstance(fv, dict) and head in fv for fv in sel.values())
            if not gap and all(f in missing.get(n, []) for n in sel):
                return _field_refusal(f, sample, art)
        top = {}
        for f in glob:
            _put_path(top, f.split("."), _get_path(out, f.split("."))[1])
        desc = dict(desc, fields=fields)
        if aliases:
            desc["aliases"] = aliases
        if rows_only:
            desc["rows_only"] = ("rows alone answers the row-indexed values (fields); "
                                 "name fields, or sections, for anything else")
        if "rows" in desc:
            # name only what this reply carries
            def carried(path):
                return any(_get_path(fv, path.split("."))[0] for fv in proj.values())
            desc["rows"] = dict(desc["rows"], cut=[p for p in desc["rows"]["cut"] if carried(p)],
                                whole=[p for p in desc["rows"]["whole"] if carried(p)])
        if missing:
            desc["missing"] = missing
        out = dict(top, functions=proj, slice=desc)
        return 200, out
    out["functions"] = sel
    out["slice"] = desc
    return 200, out


def slice_body(data_dir: str, name: str, function: Optional[str],
               sections: Optional[str] = None,
               workdir: Optional[str] = None,
               fields=None, rows=None) -> Tuple[int, bytes]:
    """``slice_payload`` serialized. 200 replies are cached under the file's
    identity (size, mtime, inode, ctime); refusals never are."""
    # both gates run before the cache: ``versions/../foo.json`` resolves onto a cached file
    bad_name = name_error(name)
    if bad_name:
        return 400, json.dumps({"ok": False, "stage": "request",
                                "error": bad_name}).encode()
    real = confined_path(data_dir, name)
    if real is None:
        return 404, json.dumps({"ok": False, "stage": "request", "code": "unknown_artifact",
                                "error": f"unknown artifact {name!r}"}).encode()
    if os.path.dirname(real) == os.path.realpath(data_dir):
        from ..versions import current_artifact_path
        try:
            real = current_artifact_path(data_dir,os.path.basename(real))
        except FileNotFoundError:
            return 404, json.dumps({'ok': False, 'stage': 'artifact', 'code': 'unknown_artifact',
                                    'error': f'unknown artifact {name!r}'}).encode()
        except items.ItemError as error:
            return 409,json.dumps({'ok':False,'stage':'artifact','code':error.code,'error':str(error)}).encode()
    from ..statkey import from_stat
    try:
        st = os.stat(real)
        # the data root is in the key: two roots must not share a linked file's entry
        key = (os.path.realpath(data_dir), real, from_stat(st),
               function, sections, json.dumps(fields), json.dumps(rows))
    except OSError:
        key = None
    launch, check, marker = None, _READ, _READ
    if workdir is not None:
        # an import's launches and verdict change without the file: one read keys and fills
        from .import_ops import (import_check, launch_rows, launches_digest, overlay_digest,
                                 overlay_name)
        from .import_launches import ours_record
        from .import_records import read_marker
        nm = overlay_name(data_dir, os.path.join(data_dir, name), workdir)
        if nm is not None:
            launch = launch_rows(workdir, nm)
            check = import_check(workdir, nm)
            marker = read_marker(workdir, nm)
            if key is not None:
                key = key + (overlay_digest(launches_digest(workdir, nm, launch), check,
                                            ours_record(marker)),)
    if key is not None:
        with _BODY_LOCK:
            epoch = _CACHE_EPOCH
            hit = _BODY_CACHE.get(key)
        if hit is not None:
            return 200, hit
    code, payload = slice_payload(data_dir, name, function, sections,
                                  workdir=workdir, launch_rows=launch,
                                  import_check=check, import_marker=marker, fields=fields, rows=rows)
    body = json.dumps(payload, allow_nan=False).encode()
    if code == 200 and key is not None and len(body) <= _BODY_CACHE_MAX:
        with _BODY_LOCK:
            if epoch != _CACHE_EPOCH:
                return code, body
            # two threads can miss together: drop the replaced entry first so the
            # byte count does not drift and evict a cache that is not full
            old = _BODY_CACHE.pop(key, None)
            if old is not None:
                _BYTES["bodies"] -= len(old)
            while _BYTES["bodies"] + len(body) > _BODY_CACHE_MAX and _BODY_CACHE:
                _BYTES["bodies"] -= len(_BODY_CACHE.pop(next(iter(_BODY_CACHE))))
            _BODY_CACHE[key] = body
            _BYTES["bodies"] += len(body)
    return code, body


from .. import items as _items
_items.on_forget_scope(_forget_scope)
