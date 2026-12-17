"""History for an agent: ``state`` and ``diff`` (docs/ux/HISTORY_STATE_CONTRACTS.md
§2.10), the History pane's view without reading exp_tree's whole forest.

``state {name, at?, limit?}`` lists the target's states newest first (``{state,
label, kind, created_at, parent?, working?, runs, last}``), the working copy and
who last ``moved`` it, the caller's ``undo`` position and ``bookmarks``; ``at``
adds one state's runs with their ``state_match`` (serve/runs_ops.py).

``diff {name, kind, a?, b?, function?}`` diffs two History entries (a state
``v_...``, ``working`` or a run id) through one lens: ``sass`` (sass_diff),
``ncu`` (profile_diff, a state's newest NCU run), ``ktime`` (ktime_diff),
``time`` (bench_ledger ``vs``, the newest benchmarked sassrun) or ``trace``
(trace_diff, trace ids only). ``a`` defaults to the working state; ``b`` to a's
parent for sass and time, else the wrapped op's previous comparable run. The
reply names both sides and carries the wrapped reply under ``result``; its
refusals pass through. Both ops are reads.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

from ..stamps import stamp_key
from . import runs_ops
from .validate import _OpConfig, _ms, refuse, unknown_keys

STATE_KEYS = frozenset({"name", "at", "limit"})
DIFF_KEYS = frozenset({"name", "kind", "a", "b", "function"})

DIFF_KINDS = ("sass", "ncu", "ktime", "time", "trace")
_RUN_KIND = {"ncu": "profile", "ktime": "ktime", "time": "sassrun"}

DEFAULT_STATES = 30
AT_RUNS = 50
MAX_STATES = 500
_MAX_NAME = 200


def _target_versions(data_dir: str, name: str) -> List[dict]:
    """The target's versions newest first (the catalog keeps them oldest first)."""
    from ..versions import catalog_versions
    from .exptree import artifact_of
    out = []
    descriptors = catalog_versions(data_dir, artifacts=(name,), state=True)
    for v in descriptors:
        if not (isinstance(v, dict) and isinstance(v.get("id"), str)):
            continue
        # the artifact as every reader names it (an import's target.kernel is its bare subject)
        art = artifact_of(v)
        if (art if art is not None else (v.get("target") or {}).get("kernel")) == name:
            out.append(v)
    out.reverse()
    return out


def _parent(v: dict) -> Optional[str]:
    """The state this one was made from, as its descriptor asserts
    (exptree.descriptor_parent), never the catalog's neighbour."""
    from .exptree import descriptor_parent
    return descriptor_parent(v)


def _cubin(v: dict) -> Optional[str]:
    return runs_ops._str((v.get("hashes") or {}).get("cubin_sha256"))


def _state_runs(rows: List[dict], v: dict) -> List[dict]:
    """Rows (newest first) that measured ``v``, each with its match."""
    vid, cub = v["id"], _cubin(v)
    out = []
    for r in rows:
        m = runs_ops._state_match(r, vid, cub)
        if m is not None:
            out.append(dict(r, state_match=m))
    return out


def _artifact_rows(cfg: _OpConfig, name: str
                   ) -> Tuple[Optional[List[dict]], Optional[Tuple[int, dict]]]:
    """Stored runs newest first by their own time (an appended older capture
    never becomes the newest)."""
    from ..items.run_pages import is_store
    rows, why = runs_ops._kernel_rows(cfg.data_dir, (name,)) if is_store(cfg.data_dir) \
        else runs_ops._index_rows(cfg.data_dir)
    if rows is None:
        return None, refuse(500, "rindex", "rindex_unreadable", why)
    mine = [r for r in rows if r["artifact"] == name]
    mine.sort(key=lambda r: stamp_key(r.get("created_at")), reverse=True)
    return mine, None


def _name_of(body: dict) -> Tuple[Optional[str], Optional[Tuple[int, dict]]]:
    name = body.get("name")
    if not isinstance(name, str) or not name or len(name) > _MAX_NAME:
        return None, refuse(400, "request", "bad_request",
                            "'name' is required: the target")
    return name, None


def _working(cfg: _OpConfig, name: str
             ) -> Tuple[dict, Optional[Tuple[int, dict]]]:
    """The working state, or why it cannot be read (a corrupt stack is not "build it first")."""
    from .checkout_ops import _Fail, working_state
    try:
        return working_state(cfg, name), None
    except _Fail as e:
        return {}, refuse(409, "working", e.code, e.why,
                          hint="checkout_repair {name, id} finishes an incomplete "
                               "checkout; patches lists the stack")


def _op_state(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """A target's History as an agent reads it: its states newest first, with the runs measured at each, the working copy and your undo position. Hermetic."""
    err = unknown_keys(body, STATE_KEYS, "state")
    if err is not None:
        return err
    t0 = time.monotonic()
    name, err = _name_of(body)
    if err is not None:
        return err
    limit = body.get("limit", DEFAULT_STATES)
    if isinstance(limit, bool) or not isinstance(limit, int) \
            or not 1 <= limit <= MAX_STATES:
        return refuse(400, "request", "bad_request",
                      f"'limit' must be an int 1..{MAX_STATES} (states shown)")
    vs = _target_versions(cfg.data_dir, name)
    if not vs:
        return refuse(404, "request", "not_found",
                      f"no states of {name!r} on this server: build it first")
    at = body.get("at")
    if at is not None and (not isinstance(at, str)
                           or not any(v["id"] == at for v in vs)):
        return refuse(404, "request", "unknown_version",
                      f"'at' must be one of {name!r}'s states (v_...); "
                      "state {name} lists them")
    rows, rerr = _artifact_rows(cfg, name)
    ws, err = _working(cfg, name)
    if err is not None:
        return err
    cur = ws.get("state")
    from .bookmarks import read as _bookmarks
    from .checkout_ops import expect_now
    marks = _bookmarks(cfg.data_dir, getattr(cfg, "actor", None), name)
    starred = {m["state"]: m["label"] for m in marks}
    # retention removes a version whole, so a thinned state is not among ``vs``: the kernel's
    # removals that retention recorded (its ``thinned`` items) are counted, never listed, while
    # versions.thinned_of says the version is still gone
    from .. import items
    from ..versions import thinned_of
    shown = vs
    gone = {((it.get("meta") or {}).get("log") or {}).get("id")
            for it in items.list_items(cfg.data_dir, "thinned", kernel=name)}
    n_thinned = sum(1 for g in gone
                    if isinstance(g, str) and thinned_of(cfg.data_dir, g, kernel=name) is not None)
    states = []
    for v in shown[:limit]:
        mine = _state_runs(rows or [], v)
        counts: Dict[str, int] = {}
        last: Dict[str, str] = {}
        for r in mine:
            k = r["_kind"]
            counts[k] = counts.get(k, 0) + 1
            last.setdefault(k, r["run_id"])
        s = {"state": v["id"], "label": v.get("label"),
             "kind": (v.get("lineage") or {}).get("kind"),
             "created_at": v.get("created_at")}
        if _parent(v):
            s["parent"] = _parent(v)
        if v["id"] == cur:
            s["working"] = True
        if v["id"] in starred:
            s["bookmark"] = starred[v["id"]]
        if counts:
            s["runs"], s["last"] = counts, last
        states.append(s)
    out = {"ok": True, "stage": "done", "op": "state", "name": name,
           # what the next write sends as expect: a patch still to get its version is pending:p<N>
           "working": expect_now(cfg, name, ws) if ws else None,
           "states": states, "total_states": len(shown), "bookmarks": marks,
           # runs by kind; the lens that reads each
           "lenses": {"sassrun": "time (benchmarked) or sass", "profile": "ncu",
                      "ktime": "ktime", "sasstrace": "none"}}
    if rerr is not None:
        # the states stand without the run index; say why runs are missing
        out["notes"] = {"rindex_unreadable": rerr[1].get("error")}
    from .checkout_ops import _last_mover
    moved = _last_mover(cfg.data_dir, name)
    if moved:
        out["moved"] = moved
    from . import undo_list
    if undo_list._person(getattr(cfg, "actor", None)):
        u = undo_list.read(cfg, cfg.actor, name)
        # oldest first, as undo_list indexes cursor, undo_to and redo_to
        out["undo"] = {"cursor": u["cursor"], "undo_to": u["undo_to"],
                       "redo_to": u["redo_to"],
                       "entries_oldest_first": [e["state"] for e in u["entries"]]}
    if at is not None:
        v = next(v for v in vs if v["id"] == at)
        at_runs = _state_runs(rows or [], v)
        out["at"] = {"state": at, "total": len(at_runs), "runs": [
            {k: r.get(k) for k in ("run_id", "kind", "created_at", "function", "gpu", "gpu_type", "device",
                                   "ok", "verdict", "state_match")
             if r.get(k) is not None}
            for r in (runs_ops._with_gpu(cfg, row) for row in at_runs[:AT_RUNS])]}
        if len(at_runs) > AT_RUNS:
            out["at"]["more"] = f"{len(at_runs) - AT_RUNS} older: runs {{name, version_id}} pages them"
    if len(shown) > limit:
        out["more"] = f"{len(shown) - limit} older states: raise 'limit'"
    if n_thinned:
        out["thinned"] = n_thinned
        out["thinned_note"] = ("states whose bytes retention deleted (lineinfo_split/retention.py): "
                               "what it recorded of them stays for history; building the same "
                               "source again brings one back")
    out["next"] = ("diff {name, kind: sass|ncu|ktime|time|trace, a, b}; "
                   "checkout {name, version_id, expect} works from a state")
    out["elapsed_ms"] = _ms(t0)
    return 200, out


def _side(cfg: _OpConfig, name: str, kind: str, token: str, vs: List[dict],
          rows: List[dict], ws: dict, function: Optional[str]
          ) -> Tuple[Optional[dict], Optional[Tuple[int, dict]]]:
    """One side: ``{token, state?, run_id?, match?}``."""
    side = {"token": token}
    state = ws.get("state") if token == "working" else token
    v = next((x for x in vs if x["id"] == state), None) if isinstance(state, str) else None
    if token == "working" and v is None:
        return None, refuse(409, "request", "no_working_state",
                            f"{name!r} has no working state to diff: build it first")
    if v is None:
        if state.startswith("v_"):
            return None, refuse(404, "request", "unknown_version",
                                f"{state} is not one of {name!r}'s states; "
                                "state {name} lists them")
        run = next((r for r in rows if r["run_id"] == token), None)
        if run is not None:
            # a run id reads its own state: an exact match (measured id or bytes)
            # first, a base-stack version_id only as probable; a patched run
            # never reads as its base
            matches = [(runs_ops._state_match(run, x["id"], _cubin(x)), x["id"])
                       for x in vs]
            exact = [vid for m, vid in matches if m == "exact"]
            probable = [vid for m, vid in matches if m == "probable"]
            # states can share bytes: the one the run names wins
            named = run.get("measured_version_id") or run.get("version_id")
            if exact or probable:
                pool = exact or probable
                side["state"] = named if named in pool else pool[0]
            if kind == "sass":
                if "state" not in side:
                    return None, refuse(404, "request", "unknown_version",
                                        f"run {token} names no state of {name!r}")
                return side, None
            side["run_id"] = token
        elif kind == "sass":
            side["state"] = token          # sass_diff reads its own forms
        else:
            side["run_id"] = token
        return side, None
    side["state"] = v["id"]
    if kind == "sass":
        return side, None
    if kind == "trace":
        return None, refuse(400, "request", "bad_request",
                            "a trace diff's sides are trace ids (tr_...): "
                            "trace_list names them")
    want = _RUN_KIND[kind]
    mine = [r for r in _state_runs(rows, v) if r["_kind"].split("/")[0] == want
            and (function is None or r.get("function") == function)]
    if kind == "time":
        # only a benchmarked run has a time
        bench, _notes = runs_ops._bench_join(cfg, mine)
        # a withheld timing is no time
        mine = [r for r in mine
                if any(m is not None for m in (bench.get(r["run_id"]) or {}).values())]
    exact = [r for r in mine if r["state_match"] == "exact"]
    pick = (exact or mine or [None])[0]
    if pick is None:
        what = "benchmarked sassrun" if kind == "time" else f"{want} run"
        return None, refuse(404, "request", "no_run_at_state",
                            f"no {what}{' of ' + function if function else ''} "
                            f"measured {v['id']}: run it there first (from look "
                            "mode, Measure this state)")
    side["run_id"], side["match"] = pick["run_id"], pick["state_match"]
    others = [r["run_id"] for r in (exact + [r for r in mine if r not in exact])
              if r is not pick][:5]
    if others:
        side["others"] = others            # older runs at this state, to name instead
    return side, None


def _parent_state(vs: List[dict], state: Optional[str]) -> Optional[str]:
    """a's parent: its lineage parent, else the state built before it."""
    for i, v in enumerate(vs):
        if v["id"] == state:
            return _parent(v) or (vs[i + 1]["id"] if i + 1 < len(vs) else None)
    return None


def _op_diff(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """One lens's diff between two History entries (a state, working or a run id): sass, ncu, ktime, time or trace. Hermetic."""
    err = unknown_keys(body, DIFF_KEYS, "diff")
    if err is not None:
        return err
    t0 = time.monotonic()
    name, err = _name_of(body)
    if err is not None:
        return err
    kind = body.get("kind")
    if kind not in DIFF_KINDS:
        return refuse(400, "request", "bad_request",
                      f"'kind' must be one of {list(DIFF_KINDS)}")
    a, b, function = body.get("a", "working"), body.get("b"), body.get("function")
    for k, t in (("a", a), ("b", b)):
        if t is not None and (not isinstance(t, str) or not t or len(t) > 300):
            return refuse(400, "request", "bad_request",
                          f"'{k}' must be a state (v_...), working or a run id")
    if function is not None and (not isinstance(function, str) or not function):
        return refuse(400, "request", "bad_request", "'function' must be a kernel name")
    if kind == "trace" and (a == "working" or b is None):
        return refuse(400, "request", "bad_request",
                      "a trace diff names both sides: a and b are trace ids (tr_...)")
    vs = _target_versions(cfg.data_dir, name)
    rows: List[dict] = []
    if kind != "trace":
        # a sass side may be a run id; run lenses pick runs from states
        rows, err = _artifact_rows(cfg, name)
        if err is not None and kind != "sass":
            return err
        rows = rows or []
    ws, err = _working(cfg, name)
    if err is not None and a == "working":
        return err
    sa, err = _side(cfg, name, kind, a, vs, rows, ws, function)
    if err is not None:
        return err
    if b is None and kind in ("sass", "time"):
        pb = _parent_state(vs, sa.get("state"))
        if pb is None:
            return refuse(400, "request", "bad_request",
                          f"{a} has no earlier state of {name!r}: name 'b'")
        b = pb
    sb = None
    if b is not None:
        # b reads the same kernel as a's run, never another kernel's
        fb = function
        if fb is None and sa.get("run_id"):
            fb = next((r.get("function") for r in rows
                       if r["run_id"] == sa["run_id"]), None)
            if fb:
                sa["function"] = fb
        sb, err = _side(cfg, name, kind, b, vs, rows, ws, fb)
        if err is not None:
            return err

    # the wrapped op's gate: an outstanding phase-B upgrade refuses it (phased.py)
    from . import phased
    wrapped = {"sass": "sass_diff", "ncu": "profile_diff", "time": "bench_ledger"}
    if kind in wrapped:
        # the subjects the wrapped op would gate
        g = phased.gate_refusal(cfg.workdir, wrapped[kind],
                                {"a": sa["state"], "b": sb["state"]} if kind == "sass"
                                else {"name": name})
        if g is not None:
            return g
    if kind == "sass":
        from .sassdiff_ops import _op_sass_diff
        # sass_diff reads b against a; History reads A against B, so B goes first
        inner = {"a": sb["state"], "b": sa["state"]}
        if function:
            inner["function"] = function
        code, r = _op_sass_diff(cfg, inner)
    elif kind == "ncu":
        from .profile_read_ops import _op_profile_diff
        inner = {"name": name, "run_id": sa["run_id"]}
        inner.update({"ref_run_id": sb["run_id"]} if sb else {"vs": "previous"})
        code, r = _op_profile_diff(cfg, inner)
    elif kind == "ktime":
        from .ktime_diff_ops import _op_ktime_diff
        inner = {"run_id": sa["run_id"], "name": name}
        if function:
            inner["function"] = function
        inner.update({"ref_run_id": sb["run_id"]} if sb else {"vs": "previous"})
        code, r = _op_ktime_diff(cfg, inner)
    elif kind == "time":
        from .ledger_ops import _op_bench_ledger
        # bench_ledger's vs is [b, a]: the second's time against the first's
        inner = {"name": name, "vs": [sb["run_id"], sa["run_id"]]}
        code, r = _op_bench_ledger(cfg, inner)
    else:
        from .trace_ops import _op_trace_diff
        code, r = _op_trace_diff(cfg, {"a": a, "b": b, "store": False})
    if code != 200 or not (isinstance(r, dict) and r.get("ok", True)):
        if isinstance(r, dict):
            r = dict(r, a=sa, b=sb)
        return code, r
    out = {"ok": True, "stage": "done",
           # the wrapped op's warning (two builds with different math, ...) leads here too
           **({"warning": r["warning"]} if r.get("warning") else {}),
           "op": "diff", "name": name, "kind": kind, "a": sa, "b": sb,
           "result": {k: v for k, v in r.items() if k not in ("ok", "stage")}}
    if kind in ("sass", "time"):
        # the wrapped op reads b against a; History reads A against B
        out["result_sides"] = "the wrapped op's a is this B, its b is this A"
    out["elapsed_ms"] = _ms(t0)
    return 200, out
