"""The ISA atlas: /api/atlas, /api/atlas_bridge, /api/atlas_index, /api/atlas_resolve and /api/atlas_rw.

tools/isa_atlas.py builds one document per mnemonic (and an index) from the served schema and the
arch's sidecars, resolved through their owning families (evidence, witness, assets) so the atlas
never reads evidence another endpoint would refuse. One Inputs bundle per arch is cached by schema
sha and input identities, its documents living and leaving with it, and held to what its builds
read: each build runs inside an rsi_core.identity read set, so a file a loader notes (sass_rw.py,
which the classifier runs from disk; the timing law's resolve.py, pipes.json and
rw_annotations.json) retires the bundle when its bytes change. A cold build takes a heavy slot; a hit
takes none; one inputs build per arch at a time, with no lock another arch waits on.
"""
from __future__ import annotations

import json
import re
import threading

import viewerstore as VS

from rsi_core import identity
from viewer.server import assets as AS, decode as D, evidence as EV, memory as MEM, witness as W
from viewer.server.cache import LRU, file_identity
from viewer.server.http import _qs

_OP_RE = re.compile(r"[A-Z][A-Z0-9_]{0,31}\Z")
_BUSY = {"ok": False, "error": "server busy — retry", "_status": 503}


class Entry:
    """One arch's Inputs and what was built from them, with what those builds read (`reads`, an
    rsi_core.identity read set; None once a build could not say, and then the entry is not
    served again)."""
    __slots__ = ("key", "inp", "docs", "index", "schema", "views", "rows", "reads", "lock", "with_rw")

    def __init__(self, key, inp, schema=None, reads=None, *, with_rw=True):
        # An attempted load can return None. That is a refusal, distinct from a map
        # that deliberately skipped the classifier.
        self.with_rw = with_rw
        self.key, self.inp, self.schema = key, inp, schema
        self.docs = LRU(256)
        self.index = None
        self.views: dict = {}
        self.rows = LRU(2048)
        self.reads = reads
        self.lock = threading.Lock()        # guards reads

    def current(self) -> bool:
        with self.lock:
            reads = self.reads
        return reads is not None and reads.current()

    def built(self, fn):
        """(fn(), kept): fn runs inside a read set that joins this entry's, because a document
        built from the entry's inputs may read more files (the timing law reads its catalogs
        lazily). kept is False when the entry can no longer say what it holds (fn's read set is
        unknown, or names a file at other bytes than the entry's), so the caller stores nothing
        and the entry is not served again."""
        with identity.reading() as r:
            out = fn()
        got = r.capture()
        with self.lock:
            self.reads = identity.Reads.merge([self.reads, got]) if self.reads is not None else None
            kept = self.reads is not None
        return out, kept


class State:
    def __init__(self, app):
        self.lock = threading.Lock()
        self.building: dict = {}
        self.inputs = LRU(3)
        self.warmed: set = set()
        self.warm_todo: list = []
        self.warm_busy = False

    def forget_warm(self, arch: str) -> None:
        """Let the lab warm-up run again for `arch`, whose index was dropped."""
        with self.lock:
            self.warmed -= {k for k in self.warmed if k[0] == arch}


def _arch_lock(app, arch: str) -> threading.Lock:
    with app.atlas.lock:
        return app.atlas.building.setdefault(arch, threading.Lock())


def _engine():
    import isa_atlas
    return isa_atlas


def _asset(app, arch: str, name: str) -> "str | None":
    base = AS._arch_asset_path(app, arch, name)
    return AS._concrete_asset(base) if base else None


def _ident(obj):
    return id(obj) if obj else None


def _inputs(app, arch: str, *, with_rw: bool = True):
    """(Entry, None) or (None, error response) for one arch.

    The map and PTX bridge do not read register effects. Their first visit can skip
    hundreds of MiB of tables. The first instruction request replaces those inputs
    under the usual per-arch lock and memory reservation. Never downgrade a full entry.
    """
    ctx, err = app.req_ctx(arch)
    if err:
        return None, err
    ctx = ctx or app.primary
    arch = ctx["arch"]
    A = _engine()
    # loaded with isa_atlas (its tree is on sys.path then); isa_atlas does not re-export them
    from isa_atlas_forms import GLOSSARY_PATH
    from isa_atlas_timing import TIMING_LAW, TIMING_RESOLVE, identical_inputs
    attest = EV._attest(app, arch)
    legality = EV._legality(app, arch)
    witnesses = W._witnesses(app, arch)
    paths = {
        "ptx_correlation": EV._ptx_corr_path(app, arch),
        "pipes": _asset(app, arch, "pipes.json"),
        "descriptions": _asset(app, arch, "descriptions.json"),
    }
    rw_synth = _asset(app, arch, "rw_synth.json")
    # Every SM goes through its evidence binding gate; refused evidence has no row count.
    xarch = {a: (attest if a == arch else EV._attest(app, a)) or None
             for a in sorted(app.arch_paths)}
    # Family-held ids stay stable; None for absence.
    key = (ctx["sha256"], _ident(attest), _ident(legality), _ident(witnesses),
           tuple((k, file_identity(p)) for k, p in sorted(paths.items())),
           file_identity(rw_synth),
           tuple((a, _ident(x)) for a, x in xarch.items()),
           file_identity(GLOSSARY_PATH),
           file_identity(TIMING_RESOLVE), file_identity(TIMING_LAW),
           identical_inputs(arch))

    def cached():
        hit = app.atlas.inputs.lookup(arch)
        if (hit is not None and hit.key == key and (not with_rw or hit.with_rw)
                and hit.current()):
            return hit
        return None

    hit = cached()
    if hit is not None:
        return hit, None
    building = _arch_lock(app, arch)
    if not building.acquire(timeout=30):  # Another request is building it.
        return None, dict(_BUSY)
    try:
        hit = cached()
        if hit is not None:
            return hit, None
        if not app.heavy.acquire(timeout=20):
            return None, dict(_BUSY)
        try:
            # a ptx_correlation the library refuses loads through Python, admitted as the legacy store
            for ptx_native in (True, False):
                try:
                    with MEM.admitted(app, arch, MEM.atlas_per_byte(ctx["schema"], ptx_native),
                                      f"build {arch}'s atlas"), identity.reading() as r:
                        inp = A.load_inputs(arch, ctx["schema"], ctx["sha256"], paths,
                                            xarch_attests=xarch, rw_synth=rw_synth,
                                            preloaded={"corpus_attest": attest or {},
                                                       "silicon_legality": legality or {},
                                                       "witnesses": {"vks": witnesses or {}}},
                                            # Each Atlas loads a private Python classifier even with a
                                            # native schema. Share its repeated operand patterns when
                                            # the audit binds these exact rules, table and schema.
                                            with_rw=with_rw, compact_rw=True,
                                            fallback=not ptx_native)
                    break
                except VS.Refused:
                    continue
        finally:
            app.heavy.release()
        inp.identities["attest"] = "validated" if attest else "unavailable"
        ent = Entry(key, inp, ctx["schema"], r.capture(), with_rw=with_rw)
        # an entry whose build could not say what it read serves this request only
        return (app.atlas.inputs.put(arch, ent) if ent.reads is not None else ent), None
    finally:
        building.release()


def _warm_lab(app, ent: Entry) -> None:
    """The Encoding lab hand-over needs the synthesizer index and router (~10 s cold vs a 15 s page
    budget). Once a document is out to a page that opens the lab in place (`lab=1`), its schema is
    queued for one daemon thread outside the heavy slots (warm-ups holding slots starved requests
    into 503s). The two hold 0.9 to 2.5 GiB per arch, so a page that only reads the atlas (an
    embed, whose lab is another tab) does not ask."""
    schema = ent.schema
    if schema is None:
        return
    key = (ent.inp.arch, id(schema))
    with app.atlas.lock:
        if key in app.atlas.warmed:
            return
        app.atlas.warmed.add(key)
        app.atlas.warm_todo.append(key)
        if app.atlas.warm_busy:
            return
        app.atlas.warm_busy = True

    def current(key):
        # An evicted schema must not stay pinned in the synthesizer and router caches: it is warmed
        # only while its atlas inputs and its context both still hold it.
        # under the lock an eviction holds while it reads what is held and releases the arch, so
        # the arch, held before this check, is either kept or seen gone here
        with app.siblings_lock:
            hit = app.atlas.inputs.lookup(key[0])
            ctx = app.primary if key[0] == app.arch else app.siblings.get(key[0])
        if hit is None or ctx is None or id(hit.schema) != key[1] or ctx["schema"] is not hit.schema:
            return None
        return hit.schema

    def run():
        try:
            import modcombo as MC
            import schema_decode as SD
        except Exception:               # nothing to warm with; drain the queue
            MC = SD = None
        while True:
            with app.atlas.lock:
                if not app.atlas.warm_todo:
                    app.atlas.warm_busy = False
                    return
                key = app.atlas.warm_todo.pop(0)
            # held before the check, so no eviction takes the arch while it warms (memory.py)
            with MEM.request(app):
                MEM.hold(app, key[0])
                todo = current(key)
                if todo is None:  # A later document may queue it again.
                    with app.atlas.lock:
                        app.atlas.warmed.discard(key)
                if MC is None or todo is None:
                    continue
                try:
                    MEM.lab_index(app, key[0], todo)
                    SD.find_variant_keys(todo, [0])
                except MEM.Refused:     # no room now; a later document may queue it again
                    with app.atlas.lock:
                        app.atlas.warmed.discard(key)
                except Exception:       # a warm-up never fails a request
                    pass
    threading.Thread(target=run, name="atlas-warm", daemon=True).start()


def api_atlas(app, query_string: str = "") -> dict:
    """GET /api/atlas?op=IMAD[&arch=sm_103a][&lab=1] — one mnemonic's atlas-op@1; `lab=1` also
    warms the Encoding lab for its arch (_warm_lab), which answers the same either way."""
    qs = _qs(query_string)
    op = (qs.get("op", [""])[0] or "").strip().upper()
    if not _OP_RE.fullmatch(op):
        return {"ok": False, "error": "op must be a SASS mnemonic, e.g. IMAD"}
    raw_arch = (qs.get("arch", [""])[0] or "").strip().lower() or None
    ent, err = _inputs(app, raw_arch)
    if err:
        return err
    inp = ent.inp
    doc = ent.docs.lookup(op)
    if doc is None:
        if op not in inp.by_base:
            return {"ok": False, "error": f"{op} is not in the {inp.arch} schema",
                    "arch": inp.arch}
        if not app.heavy.acquire(timeout=20):
            return dict(_BUSY)
        try:
            doc, kept = ent.built(lambda: _engine().build_op(inp, op))
        finally:
            app.heavy.release()
        doc["inputs"] = dict(inp.identities)
        if kept:
            ent.docs.put(op, doc)
    # The encoding lab uses GiB per architecture. A shared studio builds it on first use.
    # A reference viewer cannot open the lab, even if a cached UI requests it.
    if qs.get("lab", [""])[0] == "1" and not (app.cfg.shared or app.cfg.reference_only):
        _warm_lab(app, ent)
    return {"ok": True, **doc}


class _Busy(Exception):
    """No heavy slot for a cold document build: the request answers 503."""


def api_atlas_resolve(app, query_string: str = "") -> dict:
    """GET /api/atlas_resolve?arch=&text=&context=listing|inline[&ic=]: one SASS line -> atlas-
    resolve@1. Fails closed ({ok: false, stage, code, error}); each cold document takes a heavy
    slot, busy is 503."""
    qs = _qs(query_string)
    first = lambda k: (qs.get(k) or [""])[0]  # noqa: E731
    A = _engine()
    text, context, ic = first("text"), first("context") or "listing", first("ic") or None

    def refuse(code, error):
        return {"ok": False, "stage": "resolve", "code": code, "error": error}
    try:  # Checked before any arch work.
        A.resolve_input(text, context, ic)
    except A.ResolveError as e:
        return refuse(e.code, str(e))
    raw_arch = first("arch").strip().lower() or None
    ent, err = _inputs(app, raw_arch)
    if err:
        if err.get("_status"):
            return err
        code = "arch_unavailable" if "unavailable" in str(err.get("error")) else "bad_arch"
        return {**err, "stage": "resolve", "code": code}
    inp = ent.inp

    def doc(op):
        d = ent.docs.lookup(op)
        if d is None:
            if op not in inp.by_base:
                return None
            if not app.heavy.acquire(timeout=20):
                raise _Busy()
            try:
                d, kept = ent.built(lambda: A.build_op(inp, op))
            finally:
                app.heavy.release()
            d["inputs"] = dict(inp.identities)
            if kept:
                ent.docs.put(op, d)
        return d
    index = ent.index
    if index is None:
        index, kept = ent.built(lambda: A.build_index(inp))
        index["inputs"] = dict(inp.identities)
        if kept:
            ent.index = index
    try:
        r, _kept = ent.built(lambda: A.resolve(inp, text, context=context, ic=ic, doc=doc,
                                               index=index, views=ent.views))
    except _Busy:
        return dict(_BUSY)
    except A.ResolveError as e:
        return refuse(e.code, str(e))
    if context == "inline" and r.get("target"):
        from isa_atlas_defaults import fill_defaults
        held = False

        def assemble_default(text):
            nonlocal held
            if not held:
                if not app.heavy.acquire(timeout=20):
                    raise _Busy()
                held = True
            return D.api_assemble(app, json.dumps({"arch": inp.arch, "sass": text}).encode())
        try:
            fill_defaults(r, doc(r["target"]["op"]), assemble_default)
        except _Busy:
            return dict(_BUSY)
        finally:
            if held:
                app.heavy.release()
    return {"ok": True, **r}


def api_atlas_rw(app, query_string: str = "") -> dict:
    """GET /api/atlas_rw?arch=&text=: one row's register reading, atlas-rw@1
    (isa_atlas.classify_row), used by "Copy as inline SASS"; an uncertain reading is an answer
    (`certain: false`). Fails closed; only a cold arch's inputs take a heavy slot."""
    qs = _qs(query_string)
    first = lambda k: (qs.get(k) or [""])[0]  # noqa: E731
    A = _engine()
    text = first("text")

    def refuse(code, error):
        return {"ok": False, "stage": "rw", "code": code, "error": error}
    try:  # Checked before any arch work.
        A.rw_input(text)
    except A.ResolveError as e:
        return refuse(e.code, str(e))
    ent, err = _inputs(app, first("arch").strip().lower() or None)
    if err:
        if err.get("_status"):
            return err
        code = "arch_unavailable" if "unavailable" in str(err.get("error")) else "bad_arch"
        return {**err, "stage": "rw", "code": code}
    if ent.inp.rw is None:
        return refuse("no_classifier", f"{ent.inp.arch}: no sass_rw classifier loaded, so no register reading")
    r = ent.rows.lookup(text)
    if r is None:
        r, kept = ent.built(lambda: A.classify_row(ent.inp.rw, text))
        if kept:
            ent.rows.put(text, r)
    return {"ok": True, "arch": ent.inp.arch, **r}


def api_atlas_bridge(app, query_string: str = "") -> dict:
    """GET /api/atlas_bridge[?arch=]: each head's exact and corpus PTX links, what every document's
    bridge lists, for the PTX <-> SASS page before a document has come. Only a cold arch's inputs
    take a heavy slot."""
    qs = _qs(query_string)
    ent, err = _inputs(app, (qs.get("arch", [""])[0] or "").strip().lower() or None, with_rw=False)
    if err:
        return err
    return {"ok": True, "arch": ent.inp.arch, "heads": _engine().ptx_bridge(ent.inp)}


def api_atlas_index(app, query_string: str = "") -> dict:
    """GET /api/atlas_index[?arch=] — every mnemonic of one arch, for the map."""
    qs = _qs(query_string)
    raw_arch = (qs.get("arch", [""])[0] or "").strip().lower() or None
    ent, err = _inputs(app, raw_arch, with_rw=False)
    if err:
        return err
    doc = ent.index
    if doc is None:
        doc, kept = ent.built(lambda: _engine().build_index(ent.inp))
        doc["inputs"] = dict(ent.inp.identities)
        if kept:
            ent.index = doc
    return {"ok": True, **doc}

