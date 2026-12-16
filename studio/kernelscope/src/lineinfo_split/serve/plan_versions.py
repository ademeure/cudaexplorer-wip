"""Which launch plan each state of a target was made under
(docs/EXPERIMENT_TREE.md §4.1).

A plan file is keyed by target, function and plan name, so one plan serves
every version of a function: saving v2's plan (a quarter of the grid, since it
does four elements a thread) also changed how v1 and the reference launch. This
ledger, ``<workdir>/<name>/plan_versions.json``, holds one row per plan per
event: each save, stamped with the working state it was saved for, and each new
state, stamped with the plans in force when it was made (the dispatcher calls
``note_state`` after every op that leaves a new state). A row carries the plan's
text and launch. A state's plan is its newest row, or the newest row of a SASS
patch made on it; a state with no row (made before the ledger, or before its
plan was first saved) has no known plan and is left alone.

Only a scratch kernel's plans are recorded (a project target's plans are the
project's, shared by its build-all).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Optional

LEDGER = "plan_versions.json"
SCHEMA = "kernelscope/plan-versions@2"
MAX_PER_PLAN = 64
MAX_TEXT = 16 * 1024
MAX_LEDGER_BYTES = 8 * 1024 * 1024
#: ``defines`` too: a plan's ``[sass_defines]`` are bound into the inline SASS patch (docs/PLAN_DEFINES.md §4)
LAUNCH_KEYS = ("grid", "block", "shmem", "cluster", "dims", "defines")
# what a run's own launch can show: a request may override these
RUN_KEYS = ("grid", "block", "shmem")
FORMATS = (("toml", ".toml"), ("python", ".py"))


def _path(workdir: str, name: str) -> str:
    return os.path.join(workdir, name, LEDGER)


def plan_key(sub: dict) -> str:
    """The plan file's stem under its plan dir."""
    st = sub["stem"]
    return os.path.relpath(st, sub["dir"]) if os.path.isabs(st) else st


def launch_of(resolved) -> Optional[dict]:
    """The launch facts of an evaluated plan (``resolved.json``) that decide what a run computes."""
    if not isinstance(resolved, dict):
        return None
    out = {k: resolved[k] for k in LAUNCH_KEYS if resolved.get(k) is not None}
    return out or None


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def evaluated_launch(pdir: str, key: str, text: str, resolved) -> Optional[dict]:
    """The launch of the plan file at ``key``, while ``resolved`` is the evaluation of ``text`` with
    its kernel's in-file layer under it (plan_eval.plan_text_hash), else None: a stale evaluation's
    launch is unknown."""
    from ..plan_eval import plan_text_hash
    from .plan_infile_layer import infile_text, read_layer
    fresh = (resolved or {}).get("hash") == plan_text_hash(text, infile_text(read_layer(pdir, key)))
    return launch_of(resolved) if fresh else None


def _states(cfg, name: str):
    """``(state, base)`` of the working copy; state None while phase B of a build runs,
    since the build it is for has no version yet."""
    from . import phased
    from .checkout_ops import _Fail, working_state
    try:
        ws = working_state(cfg, name)
    except _Fail:
        return None, None
    if phased.read_pending(cfg.workdir, name) is not None:
        return None, None           # neither the build it is for nor the one it replaces
    return ws.get("state"), ws.get("version")


def _append(workdir: str, name: str, rows_by_key: dict) -> None:
    from ..cli import _locked_json_index
    with _locked_json_index(_path(workdir, name), SCHEMA, "plans") as idx:
        plans = idx.get("plans") if isinstance(idx.get("plans"), dict) else {}
        idx["plans"], idx["schema"] = plans, SCHEMA
        for key, row in rows_by_key.items():
            rows = [r for r in plans.get(key) or [] if isinstance(r, dict)]
            plans[key] = (rows + [row])[-MAX_PER_PLAN:]
        _trim(plans)


def _trim(plans: dict) -> None:
    """Stay well under the read cap, past which the whole ledger would read as empty: drop
    the oldest rows of the longest plans, then the older rows' texts (a restore needs
    them, a warning does not), then the plans saved longest ago."""
    budget = MAX_LEDGER_BYTES // 2
    if len(json.dumps(plans)) <= budget:
        return
    while len(json.dumps(plans)) > budget:
        longest = max(plans, key=lambda k: len(plans[k]))
        if len(plans[longest]) <= 1:
            break
        plans[longest] = plans[longest][1:]
    # each plan's newest row keeps its text (a save just recorded among them)
    rows = sorted((r for v in plans.values() for r in v[:-1] if "text" in r),
                  key=lambda r: r.get("t") or 0)
    for r in rows:
        if len(json.dumps(plans)) <= budget:
            return
        r.pop("text", None)
    for k in sorted(plans, key=lambda k: plans[k][-1].get("t") or 0):
        if len(json.dumps(plans)) <= budget:
            return
        del plans[k]


def _row(text: str, fmt: str, launch, function, plan_name, state, base, why: str) -> dict:
    row = {"sha": _sha(text), "for": state, "base": base, "t": time.time(), "why": why,
           "fmt": fmt, "function": function, "plan_name": plan_name or "main",
           "launch": launch}
    if len(text.encode("utf-8")) <= MAX_TEXT:
        row["text"] = text
    return row


def note_saved(cfg, sub: dict, fmt: str, text: str, resolved) -> None:
    """Record one plan save against its target's working state; raises OSError."""
    name = sub.get("name")
    d = os.path.join(cfg.workdir, name or "")
    if sub.get("kind") != "artifact" or not name or os.path.islink(d) or not os.path.isdir(d):
        return
    state, base = _states(cfg, name)
    _append(cfg.workdir, name, {plan_key(sub): _row(
        text, fmt, launch_of(resolved), sub.get("function"), sub.get("plan_name"),
        state, base, "saved")})


def note_state(cfg, name: str) -> None:
    """After an op left ``name`` at a new state: stamp each recorded plan in force on
    it. Only plans the ledger already knows are stamped (it learns a plan from its
    first save). Raises OSError."""
    by_key = ledger(cfg.workdir, name)
    if not by_key:
        return
    state, base = _states(cfg, name)
    if state is None:
        return
    pdir = os.path.join(cfg.workdir, name, "plans")
    new = {}
    for key, rows in by_key.items():
        last = rows[-1]
        if last.get("for") == state:
            continue
        got = _plan_file(pdir, key)
        if got is None:
            continue
        text, fmt, resolved = got
        launch = evaluated_launch(pdir, key, text, resolved)
        new[key] = _row(text, fmt, launch, last.get("function"), last.get("plan_name"),
                        state, base, "made")
    if new:
        _append(cfg.workdir, name, new)


def note_kept(cfg, name: str, key: str, own: dict) -> None:
    """A state's own plan could not come back: record it again for the working state, so
    the dispatcher's stamp never takes the plan in force for its own (runs then warn)."""
    state, base = _states(cfg, name)
    if state is None or not isinstance(own.get("text"), str):
        return
    _append(cfg.workdir, name, {key: _row(own["text"], own.get("fmt") or "toml",
                                          own.get("launch"), own.get("function"),
                                          own.get("plan_name"), state, base, "kept")})


def _plan_file(pdir: str, key: str):
    """``(text, format, resolved or None)`` of the plan file at ``key``, or None."""
    if os.path.islink(pdir):
        return None
    for fmt, ext in FORMATS:
        p = os.path.join(pdir, key + ext)
        if os.path.isfile(p) and not os.path.islink(p):
            with open(p, encoding="utf-8") as f:
                text = f.read()
            resolved = None
            try:
                with open(os.path.join(pdir, key + ".resolved.json")) as f:
                    resolved = json.load(f)
            except (OSError, ValueError):
                pass
            return text, fmt, resolved
    return None


def ledger(workdir: str, name: str) -> dict:
    """``{plan key: [rows, oldest first]}``; {} when absent or unreadable."""
    from ..items.views import read_json_stat
    if not name or os.path.islink(os.path.join(workdir, name)):
        return {}
    d, _st = read_json_stat(_path(workdir, name), cap=MAX_LEDGER_BYTES)
    plans = d.get("plans") if isinstance(d, dict) and d.get("schema") == SCHEMA else None
    if not isinstance(plans, dict):
        return {}
    return {k: [r for r in v if isinstance(r, dict)] for k, v in plans.items()
            if isinstance(k, str) and isinstance(v, list) and v}


def plan_of(rows: list, state: Optional[str]) -> Optional[dict]:
    """The row ``state`` was last made or saved under, counting a SASS patch made on it
    (a plan saved on the patch is its base's too), or None when unknown."""
    if not state:
        return None
    mine = [r for r in rows if r.get("for") == state or r.get("base") == state]
    return mine[-1] if mine else None


def _int(x) -> Optional[int]:
    """An integer written as one (``4``, ``4.0``, ``"4"``, ``"4.0"``), else None."""
    if isinstance(x, bool):
        return None
    if isinstance(x, int):
        return x
    if isinstance(x, float):
        return int(x) if x.is_integer() else None
    if isinstance(x, str):
        t = x.strip()
        try:
            return int(t)
        except ValueError:
            try:
                f = float(t)
            except ValueError:
                return None
            return int(f) if f.is_integer() else None
    return None


def _top_parts(s: str) -> list:
    """``s`` split at its top-level commas: ``"ceil_div(n, 32), 1"`` is two parts."""
    parts, depth, cur = [], 0, []
    for ch in s:
        depth += ch in "([{"
        depth -= ch in ")]}"
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def _canon(k: str, v):
    """One spelling of a launch value, so two plans that write it differently compare equal: a
    number as an int, an expression without its spaces, and a grid or block as three parts
    padded with ones (``4``, ``"4,"``, ``"[4, 1]"`` and ``[4, 1, 1]`` are one value). None when
    it cannot be read."""
    def part(x):
        n = _int(x)
        if n is not None:
            return n
        return "".join(x.split()) if isinstance(x, str) and x.strip() else None
    if k == "shmem":
        return 0 if v is None else part(v)          # no shared memory is 0
    if isinstance(v, str):
        t = v.strip()
        if t.startswith("[") and t.endswith("]"):
            t = t[1:-1]
        v = _top_parts(t)
        if len(v) > 1 and not v[-1].strip():
            v = v[:-1]                               # "4," is 4
    elif not isinstance(v, (list, tuple)):
        v = [v]
    if not 1 <= len(v) <= 3:
        return None
    got = [part(x) for x in v]
    return None if None in got else got + [1] * (3 - len(got))


def _concrete(k: str, v):
    """``v`` as numbers to compare (``_canon``), or None when it holds an expression the plan
    evaluates per run (``"n * 4"``, ``["ceil_div(n, 32)", 1, 1]``) or a symbolic grid."""
    c = _canon(k, v)
    if k == "shmem":
        return c if isinstance(c, int) else None
    return c if c is not None and all(isinstance(x, int) for x in c) else None


def _dims(raw) -> Optional[dict]:
    """A plan's recorded ``dims`` resolved to ints as a run resolves them (``OC = "C"`` is C's
    value; abi.resolve_dims), or None when they do not resolve."""
    from .. import abi
    try:
        return abi.resolve_dims(raw if isinstance(raw, dict) else {})
    except Exception:                               # noqa: BLE001 — unknown, not different
        return None


_FUNCS = frozenset({"ceil_div", "cdiv", "min", "max"})


def _names(v) -> set:
    """The dim names an expression (or a list of them) reads."""
    import re
    text = json.dumps(v) if not isinstance(v, str) else v
    return {n for n in re.findall(r"[A-Za-z_]\w*", text) if n not in _FUNCS}


def _evaluated(k: str, v, dims, num_sms: Optional[int] = None) -> Optional[object]:
    """``v`` as numbers, in the order a run reads it (launch/wire.py ``_wire_launch``): as
    written (``_concrete``); a grid whose X is ``num_sms`` with this run's SM count
    (``num_sms``, None when the run's GPU is not known here); else its expression evaluated with
    the plan's own resolved ``dims`` (``ceil_div(n, 32)`` at n = 128 is 4). None when it cannot
    be known here."""
    c = _concrete(k, v)
    if c is not None or v is None:
        return c
    from .. import abi, gridsym
    if k == "grid":
        try:
            mult, rest = gridsym.split(v)
        except Exception:                           # noqa: BLE001 — unknown, not different
            return None
        if mult is not None:
            return ([mult * num_sms, int(rest[0]), int(rest[1])]
                    if isinstance(num_sms, int) and num_sms > 0 else None)
    if dims is None:
        return None
    try:
        if k == "shmem":
            return abi.eval_dim(v, dims)
        got = (abi.eval_dim_csv(v, dims) if isinstance(v, str)
               else [abi.eval_dim(x, dims) for x in v])
    except Exception:                               # noqa: BLE001 — unknown, not different
        return None
    return list(got) + [1] * (3 - len(got)) if 1 <= len(got) <= 3 else None


def _run_differs(own: dict, actual: dict, in_force: Optional[dict], named=(),
                 num_sms: Optional[int] = None) -> list:
    """The run keys a state's own launch and the launch it gets disagree on. An evaluated plan
    keeps a dims expression as written, so the state's own value is evaluated with its plan's
    recorded dims; one that names a run-time value differs only when the plan in force
    (``in_force``, None when the ledger never saw it) defines it otherwise or not at all, or
    when the request set it itself (``named``), since then no plan launched
    it."""
    if not own:
        return []                                   # the state's launch was never recorded
    own_dims = _dims(own.get("dims"))
    out = []
    for k in RUN_KEYS:
        if k not in actual:
            continue
        a = _concrete(k, actual[k])
        if a is None:
            continue                                # a symbolic grid: resolved per GPU
        if own.get(k) is None and (k != "shmem" or not (in_force or {}).get("shmem")):
            continue    # the state's plan did not say, nor (shmem) does the plan in force
        o = _evaluated(k, own.get(k), own_dims, num_sms)
        if o is not None:
            if o != a:
                out.append(k)
        elif k in named:
            out.append(k)
        elif in_force is not None and not (
                _same_def(k, in_force.get(k), own.get(k))
                and _same_dims(own.get(k), own_dims, _dims(in_force.get("dims")))):
            out.append(k)
    return out


def _same_dims(v, a: Optional[dict], b: Optional[dict]) -> bool:
    """Whether two plans' resolved dims agree on every name ``v`` reads (a name neither has,
    such as num_sms, is the run's)."""
    if a is None or b is None:
        return a is None and b is None
    return all(a.get(n) == b.get(n) for n in _names(v))


def _same_def(k: str, a, b) -> bool:
    """Whether two plans define a launch key alike (None: the plan does not define it), each
    in its one spelling (``_canon``)."""
    if a is None or b is None:
        return a is None and b is None
    ca, cb = _canon(k, a), _canon(k, b)
    if ca is not None and cb is not None:
        return ca == cb
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def _norm(k: str, v):
    """A launch value as compared between two plans: its one spelling (``_canon``), else as
    written."""
    if v is None and k != "shmem":
        return None
    if k == "defines":
        return v                                     # {cpp, sass}: compared as the plan gives them
    c = _canon(k, v)
    if c is not None:
        return c
    return list(v) if isinstance(v, (list, tuple)) else v


def launch_differs(own: Optional[dict], now: Optional[dict], keys=LAUNCH_KEYS) -> list:
    """The launch keys of ``keys`` a state's own launch and ``now`` disagree on (no
    shared memory is 0); [] when either is unknown. ``defines`` is compared only when both hold it."""
    if not own or not now:
        return []
    # a ledger row older than the defines key has none, which says nothing about its plan's defines
    return [k for k in keys if ((k in own and k in now) if k == "defines" else (k in own or k in now))
            and _norm(k, own.get(k)) != _norm(k, now.get(k))]


def _subject_rows(cfg, name: str, symbol, pid_: dict) -> list:
    """The ledger rows of exactly the plan file a run resolved (``pid_``, its ``plan_id``): located
    as the plan layer finds it for the build's ``symbol``, and only while that file is the text the
    run was evaluated from; [] otherwise, never a plan another function's history merely shares a
    hash with."""
    from .plan_lookup import locate
    from .run.kernel_source import artifact_function_names
    pname = pid_.get("name") or "main"
    loc, _why = locate(cfg, name, symbol, None if pname == "main" else {"name": pname},
                       artifact_function_names(cfg, name))
    if not loc or loc.get("pdir") != pid_.get("dir") \
            or str((loc.get("doc") or {}).get("hash") or "")[:16] != str(pid_.get("hash") or "?"):
        return []
    return ledger(cfg.workdir, name).get(plan_key({"stem": loc["stem"], "dir": loc["dir"]})) or []


def _short(v) -> str:
    return str(v or "")[:6]


def run_check(cfg, name: str, symbol, plan_wire, state: Optional[str], launch: dict,
              side: str = "this run", named=(), num_sms: Optional[int] = None,
              frozen: bool = False, reference: bool = False) -> Optional[dict]:
    """``{warning, ...}`` when ``state`` runs (with ``launch``, the grid, block and shmem
    it actually gets) otherwise than under the plan it was made under, else None. ``named``:
    the launch keys the request set itself; ``num_sms``: the SM count this run resolves a
    ``num_sms`` grid with. A ``frozen`` state (a look state, or a reference of this kernel) that
    the ledger has no row for, while it knows the plan in force, warns too: its own launch is not
    known, and the working copy's plan may not be it. The warning names the state's own launch
    as its plan wrote it, never as numbers to pass back: those fit only the problem its own plan
    set, which the plan in force or the request may size otherwise (a literal buffer size as much
    as a dim), and no check can prove they fit. Never raises."""
    try:
        pid_ = (plan_wire or {}).get("plan_id") if isinstance(plan_wire, dict) else None
        if not (isinstance(pid_, dict) and state) or pid_.get("shape"):
            return None             # a named shape's launch is not the ledger's default one
        rows = _subject_rows(cfg, name, symbol, pid_)
        own = plan_of(rows, state)
        h8 = str(pid_.get("hash8") or "")
        if own is None and frozen and rows and h8:
            return {"state": state, "differs": [], "made_under": None, "plan": {"hash8": h8[:8]},
                    "warning": (f"{side} launches {_short(state)} under plan {h8[:8]}, and the plan "
                                f"{_short(state)} was made under is not known (it was made before this "
                                "plan was first saved, or its record was trimmed), so its output may "
                                "be wrong for that reason alone: "
                                + ("pass ref_launch on the compare" if reference else
                                   "name its launch on the request") + " if it needs another.")}
        if own is None or str(own.get("sha") or "").startswith(h8):
            return None
        launch = {k: list(v) if isinstance(v, tuple) else v
                  for k, v in (launch or {}).items() if v is not None}
        ol = own.get("launch") or {}
        now = ([r for r in rows if str(r.get("sha") or "").startswith(h8)][-1:]
               or [{"sha": h8, "for": None}])[0]       # an edit the ledger never saw
        keys = _run_differs(ol, launch, now.get("launch") if "launch" in now else None, named,
                            num_sms)
        if not keys:
            return None
        what = "; ".join(f"{k} {ol.get(k)} then, {launch.get(k)} now" for k in keys)
        return {"state": state, "differs": keys,
                "made_under": {"hash8": own["sha"][:8], "saved_for": own.get("for"),
                               "launch": {k: ol.get(k) for k in RUN_KEYS if k in ol}},
                "plan": {"hash8": now["sha"][:8], "saved_for": now.get("for"),
                         "launch": {k: launch.get(k) for k in RUN_KEYS}},
                "warning": (f"{side} launches {_short(state)} under plan {now['sha'][:8]}"
                            + (f", saved for {_short(now.get('for'))}" if now.get("for")
                               and now.get("for") != state else "")
                            + f", but {_short(state)} was made under plan {own['sha'][:8]}, "
                            f"which launched it differently ({what}). Its output may be "
                            "wrong for that reason alone: "
                            # the plan's own ref_launch applies only to the plan's ref, never to
                            # a request's, so the compare is the one place that always works
                            + ("pass ref_launch on the compare if it needs another launch."
                               if reference else
                               "Work from here on it brings its own plan back."))}
    except Exception:                               # noqa: BLE001 — a check, never a refusal
        return None


def launch_mismatch(cfg, name: str, symbol, plan_wire, look, pid, launch: dict, *,
                    ref_state: Optional[str] = None, verb: str = "run", named=(),
                    num_sms: Optional[int] = None, phase_a: bool = False,
                    ref_ours: bool = False) -> list:
    """Each side whose state launches with ``launch`` (the grid, block and shmem it gets)
    otherwise than under the plan it was made under: ``[{side, warning, ...}]``. The state is
    ``look``'s (a saved state measured or run in place), else the working copy's at patch
    ``pid``; ``ref_state`` is a compare's reference side. A ``phase_a`` build has no state yet
    (the store still names the build before it, and it is stamped with the plan in force when it
    lands), so only its reference side is checked. ``verb`` names the launch in the warning
    (run, ktime, profile, sass_trace, trace); ``named`` and ``num_sms`` go to ``run_check``, and a
    look state, or a reference that is a state of this kernel (``ref_ours``), is frozen there.
    Never raises."""
    state = None
    if not phase_a:
        try:
            state = _state_of(cfg, name, look, pid)
        except Exception:                           # noqa: BLE001 — a check, never a refusal
            state = None
    out = []
    for side, st, frozen in (("run", state, getattr(look, "vid", None) is not None),
                             ("reference", ref_state, ref_ours)):
        c = run_check(cfg, name, symbol, plan_wire, st, launch,
                      f"this {verb}" if side == "run" else "the reference side", named, num_sms,
                      frozen, side == "reference")
        if c is not None:
            out.append(dict(c, side=side))
    return out


def _state_of(cfg, name: str, look, pid) -> Optional[str]:
    """The state a launch runs: ``look``'s, else the working copy's at patch ``pid``."""
    from .checkout_ops import _Fail, working_state
    if getattr(look, "vid", None) is not None:
        return look.vid
    try:
        ws = working_state(cfg, name)
    except _Fail:
        ws = {}
    if not pid:
        return ws.get("version")
    if pid == ws.get("patch"):
        return ws.get("patch_version")
    from ..versions import alias_version_id
    return alias_version_id(cfg.data_dir, f"patch:{name}:p{pid}")


def request_named(launch_from) -> set:
    """The launch keys a request set itself, from a resolution's ``launch_from``."""
    return {("shmem" if k == "smem" else k)
            for k, src in (launch_from or {}).items() if src == "request"}


def mismatch_reply(cfg, name: str, symbol, plan_wire, look, pid, launch: dict, verb: str,
                   phase_a: bool = False, launch_from=None) -> dict:
    """``{launch_plan_mismatch}`` for a capture verb's reply head when the state it launches
    was made under another plan (``launch_mismatch``), else nothing."""
    got = launch_mismatch(cfg, name, symbol, plan_wire, look, pid, launch, verb=verb,
                          phase_a=phase_a, named=request_named(launch_from))
    return {"launch_plan_mismatch": got} if got else {}


def listed(row) -> dict:
    """``{plan_differs: [keys]}`` for a listing row whose stored run or failure carried a
    ``launch_plan_mismatch`` (the launch keys it differed in, on any side), else nothing."""
    got = row.get("launch_plan_mismatch") if isinstance(row, dict) else None
    keys = sorted({str(k) for m in got if isinstance(m, dict)
                   for k in (m.get("differs") or [])}) if isinstance(got, list) else []
    return {"plan_differs": keys} if keys else {}
