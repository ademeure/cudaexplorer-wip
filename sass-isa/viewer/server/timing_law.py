"""The Timing law page: GET /api/timing_law[?arch=] and /api/timing_law_op; and the instruction list's
"Group by: HW pipeline": GET /api/pipe_classes?arch=.

Every value of sass-isa/timing/law.json as a row (timing/table.py's flattener), served live from the
law with its digest, and with each value's evidence (GPU, date, method, rounds, noise and load rounds)
from timing/law_evidence.json while that sidecar was cut for this law.

table.py and resolve.py load by path and reload when either changes. law.json is read by content on
every request; the resolver reads an immutable copy named by that content (table.law_file), and the
answer is cached per App under that digest and the other inputs' identities, with a `stamp` for the
page to revalidate."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sys
import threading

import viewerstore as VS
from viewer.server.cache import LRU, file_identity
from viewer.server.http import _qs

SCHEMA = "sass-isa/timing-law-page@1"
_ARCH_RE = re.compile(r"sm_\d+[a-z]?\Z")


class State:
    def __init__(self, app):
        self.lock = threading.Lock()
        self.mod = None
        self.mod_key = None
        self.mod_err = None
        self.cache = LRU(8)
        self.law = None
        self.tabs = LRU(2)
        self.ops = LRU(256)
        self.classes = LRU(8)                # (law key, arch, schema sha) -> {opcode: pipe class}
        self.classes_lock = threading.Lock()  # one arch's classes are worked out once, however many ask


def _timing_dir(app) -> str:
    return os.path.join(app.repo_dir, "timing")


def _table(app):
    """timing/table.py, loaded again when it or resolve.py changes; None
    (with the reason in ``app.timing_law.mod_err``) where it cannot load."""
    d = _timing_dir(app)
    key = (file_identity(os.path.join(d, "table.py")), file_identity(os.path.join(d, "resolve.py")))
    st = app.timing_law
    with st.lock:
        if st.mod_key == key:
            return st.mod
        mod, err = None, None
        if key[0] is None or key[1] is None:
            err = "no timing law in this tree (sass-isa/timing/table.py, resolve.py)"
        else:
            try:
                spec = importlib.util.spec_from_file_location("sass_isa_timing_table", os.path.join(d, "table.py"))
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
            except Exception as e:  # A broken module: said on the page, not raised.
                mod, err = None, f"{type(e).__name__}: {e}"
        st.mod, st.mod_key, st.mod_err = mod, key, err
        return mod


def _law(app, T):
    """(digest, law, copy path), read by content every call: the resolver caches by path and mtime,
    so it reads an immutable copy named by content."""
    path = os.path.join(_timing_dir(app), "law.json")
    with open(path, "rb") as f:
        raw = f.read()
    digest = hashlib.sha256(raw).hexdigest()[:16]
    st = app.timing_law
    with st.lock:
        doc = st.law[1] if st.law is not None and st.law[0] == digest else None
    if doc is None:
        doc = json.loads(raw)
        R = T.resolver()
        if doc.get("schema") != R.SCHEMA or not isinstance(doc.get("archs"), dict):
            raise ValueError(f"{path} is not a {R.SCHEMA} file")
    # Rewritten whenever missing (a /tmp cleaner).
    got = (digest, doc, T.law_file(raw=raw), raw)
    with st.lock:
        st.law = got
    return got


def _check(T, digest: str, law_path: str) -> None:
    """The resolver's file is the law the answer is keyed under, or nothing is answered or cached."""
    got = T.resolver().law(law_path)["_sha"]
    if got != digest:
        raise ValueError(f"the resolver's copy of the law is {got}, not {digest}")


def _tabled(app, T):
    """The flattened law, once per law content, modules and pipe catalog."""
    digest, law, law_path, raw = _law(app, T)
    archs = list(law.get("archs") or {})
    pipes = tuple(file_identity(os.path.join(app.repo_dir, "schemas", a, "pipes.json")) for a in archs) \
        + (file_identity(os.path.join(_timing_dir(app), "identical.json")),)
    key = (digest, app.timing_law.mod_key, pipes)
    hit = app.timing_law.tabs.lookup(key)
    if hit is None:
        with T.held(raw=raw) as law_path:
            _check(T, digest, law_path)
            hit = {"key": key, "digest": digest, "law": law, "law_path": law_path, "raw": raw,
                   "tab": T.table(law, catalog_root=app.repo_dir, law_path=law_path)}
            _check(T, digest, law_path)
        app.timing_law.tabs.put(key, hit)
    return hit





def _evidence(app, digest: str) -> "tuple[dict, str | None]":
    """timing/law_evidence.json ({arch: {rows, scopes}}) when it was cut for this law, else ({}, why).
    law.json carries no provenance of its own (compiled libraries pin its digest), so the GPU, date,
    method, rounds, noise and load of each value live in this sidecar (timing/law_evidence.py)."""
    path = os.path.join(_timing_dir(app), "law_evidence.json")
    try:
        with open(path) as f:
            doc = json.load(f)
    except FileNotFoundError:
        return {}, "no evidence sidecar (sass-isa/timing/law_evidence.json) in this tree"
    except (OSError, ValueError) as e:
        return {}, f"the evidence sidecar does not read: {type(e).__name__}"
    if not str(doc.get("law_sha256") or "").startswith(digest):
        return {}, "the evidence sidecar was cut for another law.json: rerun sass-isa/timing/law_evidence.py"
    return doc.get("archs") or {}, None


def _with_evidence(rows: list, scopes: dict, ev: dict) -> "tuple[list, dict]":
    """The law's rows and scopes with the sidecar's words merged in, the rows' own fields first."""
    if not ev:
        return rows, scopes
    by_row, by_scope = ev.get("rows") or {}, ev.get("scopes") or {}
    rows = [dict(by_row[r["path"]], **r) if r["path"] in by_row else r for r in rows]
    scopes = {sid: dict(by_scope.get(sid) or {}, **sc) for sid, sc in scopes.items()}
    return rows, scopes


def build(app, arch: "str | None") -> dict:
    """Every arch's summary, and the rows and scopes of one arch (the named one, else all), with each
    value's evidence where the sidecar holds it."""
    T = _table(app)
    if T is None:
        return {"ok": False, "error": app.timing_law.mod_err or "no timing law in this tree"}
    try:
        tb = _tabled(app, T)
    except Exception as e:  # Said on the page, not raised.
        print(f"[viewer] /api/timing_law: {type(e).__name__}: {e}", file=sys.stderr)
        return {"ok": False, "error": "the timing law does not read"}
    ev_path = os.path.join(_timing_dir(app), "law_evidence.json")
    stamp = hashlib.sha256(repr((tb["key"], file_identity(ev_path))).encode()).hexdigest()[:16]
    key = (stamp, arch)
    hit = app.timing_law.cache.lookup(key)
    if hit is not None:
        return hit
    digest, tab = tb["digest"], tb["tab"]
    evidence, ev_err = _evidence(app, digest)
    want = arch if arch in tab else "" if arch else None
    out_archs = {}
    for a, t in tab.items():
        stats: dict = {}
        for r in t["rows"]:
            stats[r["status"]] = stats.get(r["status"], 0) + 1
        ent = {"silicon": t.get("silicon"), "calibration": t.get("calibration"), "rows_n": len(t["rows"]),
               "statuses": stats}
        if t.get("error"):
            ent["error"] = t["error"]
        if want is None or a == want:
            rows, scopes = _with_evidence(t["rows"], t["scopes"], evidence.get(a))
            ent.update(rows=rows, scopes=scopes)
        out_archs[a] = ent
    out = {"ok": True, "schema": SCHEMA, "table_schema": T.SCHEMA, "stamp": stamp,
           "law": {"digest": digest, "path": "sass-isa/timing/law.json", "archs": list(tab)},
           "archs": out_archs, "statuses": list(T.STATUS_ORDER), "evidence": {"error": ev_err}}
    if arch and arch not in tab:
        out["missing_arch"] = arch
    app.timing_law.cache.put(key, out)
    return out


_OP_RE = re.compile(r"[A-Z][A-Z0-9_]*(\.[A-Z0-9_]+){0,12}\Z")


def api_timing_law_op(app, query_string: str = "") -> dict:
    """GET /api/timing_law_op?arch=&op=: the resolver's view of one opcode: `rows` {path: {statuses,
    holds}} on the rows it reads, `names` its unit values, `cls` its class-wide values.
    """
    qs = _qs(query_string)
    arch = (qs.get("arch", [""])[0] or "").strip().lower()
    op = (qs.get("op", [""])[0] or "").strip().upper()
    if not _ARCH_RE.fullmatch(arch):
        return {"ok": False, "error": "arch must look like sm_120a"}
    if not _OP_RE.fullmatch(op):
        return {"ok": False, "error": "op must be a SASS mnemonic or form, e.g. LDGSTS.E.LTC128B"}
    T = _table(app)
    if T is None:
        return {"ok": False, "error": app.timing_law.mod_err or "no timing law in this tree"}
    try:
        tb = _tabled(app, T)
    except Exception as e:
        return {"ok": False, "error": f"the timing law does not read: {type(e).__name__}: {e}"}
    if arch not in tb["tab"]:
        return {"ok": False, "error": f"no timing law for {arch}", "arch": arch}
    key = (tb["key"], arch, op)
    got = app.timing_law.ops.lookup(key)
    if got is None:
        try:
            with T.held(raw=tb["raw"]) as path:
                _check(T, tb["digest"], path)
                got = T.op_status(arch, tb["law"]["archs"][arch], tb["tab"][arch]["rows"], op, path,
                                  root=app.repo_dir)
                _check(T, tb["digest"], path)
        except Exception as e:  # Never cached as "unknown".
            return {"ok": False, "error": f"the resolver cannot read {op}: {type(e).__name__}: {e}"}
        app.timing_law.ops.put(key, got)
    return {"ok": True, "law": {"digest": tb["digest"]}, "arch": arch, "op": op, "rows": got["rows"],
            "names": got["names"], "cls": got["cls"]}


def pipe_class(answer: dict) -> "str | None":
    """The pipe an opcode is drawn under, named as the atlas's timing row names it (atlas/timing.js
    timingParts): the pipe catalog's label unless the law overrides it, else the law's unit; None when
    neither names one."""
    label, unit = answer.get("pipe_label") or {}, answer.get("pipe") or {}
    if label.get("value") is not None and not label.get("law_overrides"):
        return str(label["value"])
    if unit.get("value") is not None:
        v = str(unit["value"])
        return v[len("pipe_"):] if v.startswith("pipe_") else v
    return None


def op_names(variants) -> list:
    """The opcodes the page lists for a schema (app/arch.js indexSchema): each variant's base_name, else
    its key's second part, else the key. A native schema's base names are read by the library alone
    (viewerstore.field_items), never by parsing the variants."""
    names = set()
    for key, base in VS.field_items(variants, "base_name", or_empty=True):
        parts = str(key).split(".")
        names.add(base if isinstance(base, str) and base else (parts[1] if len(parts) > 1 and parts[1] else str(key)))
    return sorted(names)


def _schema_key(app, arch: str):
    """What names the arch's schema without loading it: the primary's sha (a start snapshot), a sibling's
    file identity (siblings reload when their file changes)."""
    return ("sha", app.schema_sha256) if arch == app.arch else ("file", file_identity(app.arch_paths[arch]))


def api_pipe_classes(app, query_string: str = "") -> dict:
    """GET /api/pipe_classes?arch=: {opcode: pipe class} for every opcode of a served arch's schema, from
    the resolver (resolve.resolve) over the live law, for the instruction list's "Group by: HW pipeline".
    An opcode no source gives a pipe is left out. The arch must be one this viewer serves; one the law
    lacks is classed from its pipe catalog, as the atlas does. The answer is worked out once per law,
    modules, pipe catalogs and schema, one arch at a time,
    then cached; the arch's schema is loaded only to work one out. Errors are said without internals,
    which go to the log."""
    qs = _qs(query_string)
    arch = (qs.get("arch", [""])[0] or "").strip().lower()
    if not _ARCH_RE.fullmatch(arch):
        return {"ok": False, "error": "arch must look like sm_120a"}
    if arch not in app.arch_paths:
        return {"ok": False, "error": f"this viewer serves no ISA schema for {arch} (see /api/archs)", "arch": arch}
    T = _table(app)
    if T is None:
        print(f"[viewer] /api/pipe_classes: {app.timing_law.mod_err}", file=sys.stderr)
        return {"ok": False, "error": "no timing law in this viewer"}
    try:
        tb = _tabled(app, T)
    except Exception as e:  # Said, not raised.
        print(f"[viewer] /api/pipe_classes: the law does not read: {type(e).__name__}: {e}", file=sys.stderr)
        return {"ok": False, "error": "the timing law does not read"}
    st = app.timing_law
    # tb["key"] names the law's arches' pipe catalogs; an arch the law lacks still has its own (the atlas
    # names its pipes from it), so that file is named here too.
    own_catalog = file_identity(os.path.join(app.repo_dir, "schemas", arch, "pipes.json"))
    key = (tb["key"], arch, own_catalog, _schema_key(app, arch))
    got = st.classes.lookup(key)
    if got is None:
        with st.classes_lock:
            got = st.classes.lookup(key)
            if got is None:
                try:
                    classes, unread, loaded = _classes(app, T, tb, arch)
                    # Kept under the schema it was worked out from, and only while the law's and the arch's
                    # catalogs are still the ones named above: a file that moved meanwhile is asked again.
                    same = (_tabled(app, T)["key"], file_identity(os.path.join(app.repo_dir, "schemas", arch,
                                                                               "pipes.json"))) == (tb["key"], own_catalog)
                except (OSError, RuntimeError, ValueError, KeyError, TypeError, MemoryError) as e:  # Never cached.
                    print(f"[viewer] /api/pipe_classes {arch}: {type(e).__name__}: {e}", file=sys.stderr)
                    return {"ok": False, "error": f"the pipe classes of {arch} could not be worked out", "arch": arch}
                got = (classes, unread)
                if same:
                    st.classes.put((tb["key"], arch, own_catalog, loaded), got)
    classes, unread = got
    if not classes:
        return {"ok": False, "error": f"no pipe data for {arch}", "arch": arch}
    out = {"ok": True, "arch": arch, "law": {"digest": tb["digest"]}, "classes": classes}
    if unread:
        out["unread"] = unread  # opcodes the resolver could not read, so in no class
    return out


def _classes(app, T, tb, arch: str) -> tuple:
    """({opcode: pipe class}, [opcodes the resolver could not read], the loaded schema's key) for the arch's
    schema as it is now, read by the resolver from the law the answer is keyed under. An opcode whose law or
    catalog entry is malformed is left out and named, as the atlas leaves its timing row out, so one opcode
    never fails the arch; a failure of the machine (a file that cannot be read, memory) fails the answer,
    which is then not kept."""
    ctx = app.arch_ctx(arch)
    variants = ((ctx["schema"] if ctx else app.schema).get("variants")) or {}
    loaded = ("sha", app.schema_sha256) if ctx is None else ("file", ctx["identity"])
    R = T.resolver()
    classes, unread = {}, []
    with T.held(raw=tb["raw"]) as path:
        _check(T, tb["digest"], path)
        for op in op_names(variants):
            try:
                c = pipe_class(R.resolve(arch, op, path=path, root=app.repo_dir))
            except (ValueError, KeyError, TypeError, IndexError, AttributeError) as e:  # Malformed data, one opcode.
                print(f"[viewer] /api/pipe_classes {arch} {op}: {type(e).__name__}: {e}", file=sys.stderr)
                unread.append(op)
                continue
            if c:
                classes[op] = c
        _check(T, tb["digest"], path)
    return classes, unread, loaded


def api_timing_law(app, query_string: str = "") -> dict:
    """Every arch's summary and one arch's rows (the named one, else all)."""
    qs = _qs(query_string)
    raw = (qs.get("arch", [""])[0] or "").strip().lower() or None
    if raw is not None and not _ARCH_RE.fullmatch(raw):
        return {"ok": False, "error": "arch must look like sm_120a"}
    return build(app, raw)
