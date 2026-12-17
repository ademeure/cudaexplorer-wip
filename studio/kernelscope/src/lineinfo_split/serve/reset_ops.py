"""Reset: put a target back to a bookmarked state in one call.

``reset {name, to, expect?}``: ``to`` is ``"original"``, a bookmark's name (yours
or a shared one, matched exactly) or a state id. The target state comes back
through ``checkout`` (Work from here): its frozen bytes exactly, or its source
rebuilt, with its SASS patch re-adopted, all or nothing. Once it succeeded, the
state left is starred for the person as ``before reset MM-DD`` (serve/bookmarks.py)
unless someone already starred it. The dispatcher records the reset as a History
step and pushes an undo step, so nothing is lost and ↶ goes back. An agent's reset
lands on its own copy, as its checkout does.

A tutorial's ``original`` is the shared bookmark the offer writes at install and
upgrade (tutorial.py). A tutorial installed before that has none: the newest state
built (whole, not a scoped inline-SASS apply) from the shipped source is marked and
used, and when there is none the shipped tutorial is built again, its build record,
source and inline SASS, and a failed step puts the previous state back. Resetting a
tutorial to its original also puts back the shipped plans, build record and
reference twin where they differ; one that cannot be put back is a warning. A
starting kernel copied from a tutorial under its own name (demo_raw_sass from
tutorial/raw_sass, starting_kernels.py) gets that tutorial's files back the same
way, as its install wrote them, so a plan saved while it stood on its original never
comes back as the original's; its original is never built again.
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Optional, Tuple

from ..names import twin_name
from .look_measure import kept_verify, verify_of
from .validate import _req_name, refuse, unknown_keys

# the documentation of each op's keys is serve/op_schemas_manage.py
RESET_KEYS = frozenset({"name", "to", "expect", "file"})

_VID_RE = re.compile(r"v_[0-9a-f]{24}")
MAX_TO = 120


def _short(vid) -> str:
    return str(vid)[:10] if vid else "?"


def _tutorial_dir(name: str) -> Optional[Path]:
    """The shipped tutorial kernel directory named ``name``, or None."""
    try:
        from ..tutorial import tutorial_dirs
        return next((d for d in tutorial_dirs() if d.name == name), None)
    except (OSError, ValueError):
        return None


class _Shipped(NamedTuple):
    """The release's files a target's original was built from: those of ``dir``, each read through
    ``rewrite(filename, text)`` as the install that built it read them."""
    dir: Path
    rewrite: Callable[[str, str], str] = lambda filename, text: text

    def text(self, filename: str) -> str:
        return self.rewrite(filename, (self.dir / filename).read_text(encoding="utf-8"))


def _starting_shipped(name: str) -> Optional[_Shipped]:
    """The directory the starting kernel ``name`` was built from (tutorial/raw_sass for demo_raw_sass,
    starting_kernels.py), its files as the workspace got them (person_copy); None for any other name, and for a
    template or a DSL's build."""
    from .. import starting_kernels
    todo = list(starting_kernels.listed().values())
    own = next((r for r in todo if r.name == name), None)
    if own is None or own.source is None or own.builds or not (own.source / f"{own.source.name}.cu").is_file():
        return None
    return _Shipped(own.source, lambda filename, text: starting_kernels.person_copy(todo, own, filename, text))


def _original_files(cfg, name: str, state: str) -> Optional[_Shipped]:
    """The files ``name``'s original ``state`` was built from: its tutorial's, else those of the starting kernel
    it was copied from while ``state`` is built from them (a starting kernel is never upgraded, so a newer
    release's files are not its original's), or None."""
    d = _tutorial_dir(name)
    if d is not None:
        return _Shipped(d)
    shipped = _starting_shipped(name)
    return shipped if shipped is not None and state in _shipped_states(cfg, name, shipped) else None


def _held(data_dir: str, desc: dict) -> bool:
    """Does the version still hold its bytes (not thinned, not deleted)?"""
    from ..versions import resource_path
    path = resource_path(data_dir, desc, "artifact")
    return path is not None and os.path.isfile(path)


def _whole_apply(lin: dict) -> bool:
    """An inline-SASS apply of every function (a tutorial's own), not a scoped one."""
    return not lin.get("function") and not lin.get("unpatched_functions")


def _shipped_plans(shipped: _Shipped) -> Dict[str, str]:
    """``{function: the shipped plan's TOML text}``, as the install that built the original read it."""
    from ..tutorial_bundle import kernel_functions
    return {fn: shipped.text(f"{fn}.toml") for fn in kernel_functions(shipped.dir)}


def _shipped_defines(shipped: _Shipped) -> Optional[Dict[str, Optional[str]]]:
    """The C++ defines the shipped plans' ``[defines]`` give the build, name -> value text, or None when a
    shipped plan does not read (then no build can be shown to be the original's)."""
    from .. import plan_eval
    from ..plan_defines import read_plan_defines
    out: Dict[str, Optional[str]] = {}
    for text in _shipped_plans(shipped).values():
        try:
            out.update(read_plan_defines(plan_eval.load_toml_state(text)).cpp)
        except (plan_eval.PlanError, ValueError):
            return None
    return out


def _built_with(v: dict, defines: Dict[str, Optional[str]]) -> bool:
    """Whether version ``v``'s build compiled exactly ``defines``: its build block records the whole -D set, so a
    build with one more define (a header's NDEBUG, say) is not the original either."""
    from ..plan_defines import token_pairs
    build = v.get("build") if isinstance(v.get("build"), dict) else {}
    return token_pairs(build.get("defines")) == defines


def _shipped_states(cfg, name: str, shipped: _Shipped) -> List[str]:
    """The held states of ``name`` built from the shipped source with the shipped plans' defines, newest first:
    each whole inline-SASS apply when the tutorial applies one, else each source build. The defines count because
    a plan's ``[defines]`` reach nvcc: raw_sass built with the int4 limits its plan suggests has the shipped
    source and the shipped inline SASS, and is still not the original."""
    from ..tutorial_bundle import sha256_hex, twin_ops
    from .history_ops import _target_versions
    src = shipped.text(f"{shipped.dir.name}.cu")
    sha = sha256_hex(src.encode("utf-8"))
    defines = _shipped_defines(shipped)
    if defines is None:
        return []
    vs = [v for v in _target_versions(cfg.data_dir, name) if _held(cfg.data_dir, v)]
    bases = [v for v in vs if (v.get("lineage") or {}).get("kind") == "source-build"
             and (v.get("hashes") or {}).get("source_sha256") == sha and _built_with(v, defines)]
    if "inline_sass" not in twin_ops(src):
        return [b["id"] for b in bases]
    ids = {b["id"] for b in bases}
    return [v["id"] for v in vs if (v.get("lineage") or {}).get("kind") == "inline-sass"
            and _whole_apply(v["lineage"]) and (v["lineage"].get("base_version_id") in ids
                                                or v["lineage"].get("parent_id") in ids)]


def _plan_file(cfg, name: str, function: str) -> Optional[Tuple[str, str]]:
    """``(text, format)`` of ``name``'s main plan of ``function`` where the plan op keeps it, or None."""
    from .plan_files import _artifact_subject, plan_format_of, plan_paths
    try:
        sub = _artifact_subject(cfg, {"name": name}, function, None)
        fmt = plan_format_of(sub, with_layer=False)
        if fmt is None:
            return None
        with open(plan_paths(sub, fmt)[0], encoding="utf-8") as f:
            return f.read(), fmt
    except Exception:                               # noqa: BLE001 — no plan reads as none
        return None


def _plan_text(cfg, name: str, function: str) -> Optional[str]:
    """The text of ``name``'s main plan of ``function`` where the plan op keeps it, or None."""
    got = _plan_file(cfg, name, function)
    return got[0] if got else None


def _plan_saved(code, rep) -> Optional[str]:
    """Why a plan op's reply is not a save of a plan that evaluates, or None."""
    if (rep or {}).get("ok") and not (rep or {}).get("broken"):
        return None
    return str((rep or {}).get("error") or (rep or {}).get("eval") or f"HTTP {code}")


def _put_build(cfg, name: str, want: Optional[dict]) -> Optional[str]:
    """Make ``name``'s build record exactly ``want`` (None: none) -> why not, or None."""
    from ..tutorial import _op
    from .launch_spec import BUILD_FIELDS
    rec = {k: (want or {}).get(k) for k in BUILD_FIELDS}
    code, rep = _op("launch_spec")(cfg, {"name": name, "build": rec})
    return None if (rep or {}).get("ok") else str((rep or {}).get("error") or f"HTTP {code}")


def _build_differs(cfg, name: str, want: Optional[dict]) -> bool:
    from ..tutorial_bundle import build_key, launch_build
    try:
        cur = launch_build(cfg.workdir, name)
    except ValueError:
        return True
    return build_key(cur) != build_key(want)


def _restore_shipped(cfg, name: str, shipped: _Shipped) -> List[dict]:
    """Put back the shipped plans, build record and reference twin of ``shipped`` where
    ``name``'s differ -> what was put back, each ``{what, ok, why?}``."""
    from ..tutorial import _op
    from ..tutorial_bundle import artifact_source_sha, has_twin, kernel_build, states_its_ref, twin_source_sha
    done = []

    def note(what, rep_or_why):
        why = _plan_saved(*rep_or_why) if isinstance(rep_or_why, tuple) else rep_or_why
        done.append({"what": what, "ok": why is None, **({"why": why[:300]} if why else {})})

    d = shipped.dir
    src = shipped.text(f"{d.name}.cu")
    build = kernel_build(d)
    if _build_differs(cfg, name, build):
        note("build settings", _put_build(cfg, name, build))
    if has_twin(src) and not states_its_ref(src):
        want = twin_source_sha(src, d.name)
        if want and artifact_source_sha(cfg.data_dir, twin_name(name)) != want:
            note("reference twin", _op("inline_sass_ref")(cfg, {"name": name}))
    for fn, plan in _shipped_plans(shipped).items():
        # the twin launches with the kernel's plan (serve/plan_names.py:plan_owner)
        if _plan_text(cfg, name, fn) == plan:
            continue
        # the shipped plan is TOML, whatever a converted plan of the user's is
        note(f"plan {name}/{fn}", _op("plan")(cfg, {"name": name, "function": fn,
                                                  "source": plan, "format": "toml"}))
    return done


def _rebuild_shipped(cfg, name: str, d: Path, here: Optional[dict], actor=None) -> Tuple[int, dict]:
    """Build the shipped tutorial again under ``name``: its build record, source, plans and inline SASS, in the
    order tutorial.build_kernel installs it. A plan's ``[defines]`` reach nvcc only once the plan is saved, and a
    plan is judged against a built kernel, so a person's plan that differs from the shipped one is replaced after a
    first recompile and the kernel is compiled again: the original is never built with the person's values, and
    the shipped plans are recorded against the new build, never against the state the reset leaves (whose own plans
    a later checkout of it puts back, serve/plan_versions.py). A failed step puts the previous build record, plans
    and state back (checkout from the previous state's frozen bytes) -> a reply naming the new working state.

    The state it starts from is starred as ``before reset MM-DD`` before the first step, since a process that dies
    between the steps leaves an intermediate build whose plan is the shipped one, and only the star then leads back.
    A save that lands between the two compiles stops the reset (source_stamps.unless_saved), and a build whose
    defines are not exactly the shipped plans' (a main plan of a function the source no longer has adds its own) is
    refused rather than taken for the original."""
    from ..tutorial import _op
    from ..tutorial_bundle import kernel_build, launch_build, twin_ops
    from .checkout_ops import _op_checkout, expect_now, working_state
    src = (d / f"{d.name}.cu").read_text(encoding="utf-8")
    want = kernel_build(d)
    try:
        old_build = launch_build(cfg.workdir, name)
    except ValueError:
        old_build = None
    moved_build = _build_differs(cfg, name, want)
    # a refused recompile still leaves its text in the work dir: keep the file to put back
    from . import source_stamps
    src_path = os.path.join(cfg.workdir, name, f"{name}.cu")
    try:
        with open(src_path, "rb") as f:
            src_before = f.read()
    except OSError:
        src_before = None
    source_stamps.begin(None)           # only the recompile below may have written the file
    shipped_plans = _shipped_plans(_Shipped(d))
    # {function: (text, format) or None}: each plan as the reset found it, for an undo the checkout does not cover
    plans_before = {fn: _plan_file(cfg, name, fn) for fn in shipped_plans}
    if here and here.get("state"):
        from . import bookmarks
        try:
            bookmarks.star_before_reset(cfg.data_dir, actor, name, here["state"])
        except Exception:                           # noqa: BLE001 — the star is a way back, not the reset
            pass

    def undo(why: str, code: str = "rebuild_failed", save_kept: bool = False) -> Tuple[int, dict]:
        lost = []
        # Put the file back only while it is still the text this op's recompile wrote, under the
        # source lock, so a person's save is never written over; after a refusal
        # that kept a save, never. A save that landed after this op's recompile also stops the
        # checkout below, which would write the previous state's source over it.
        with source_stamps.lock(cfg, name):
            saved = not save_kept and source_stamps.saved_here(src_path)
            mine = source_stamps.stamps_here()
            if src_before is not None and not save_kept and source_stamps.written_here(src_path):
                with open(src_path, "rb") as f:
                    if f.read() != src_before:
                        from rsi_core.io import atomic_write_bytes
                        atomic_write_bytes(src_path, src_before)
                        source_stamps.record(mine, src_path, src_before)
        now = working_state(cfg, name)
        if now.get("state") and not (here and here.get("state")):
            lost.append(f"{name} stays on the build {_short(now['state'])} this reset made, as it had no state "
                        "before to go back to")
        if here and here.get("state") and now.get("state") != here["state"]:
            if saved:
                return _saved_during_reset(cfg, name, why, moved_build, old_build)
            # the checkout's build writes the previous state's source, and checks with that write
            # that no save landed since the lock above was let go
            with source_stamps.unless_saved(name, mine) as guard:
                c, r = _op_checkout(cfg, {"name": name, "version_id": here["state"], "via": "undo",
                                          "expect": expect_now(cfg, name, now)})
            if guard.saved is not None:
                return _saved_during_reset(cfg, name, why, moved_build, old_build)
            if not (r or {}).get("ok"):
                lost.append(f"the previous state {_short(here['state'])} did not come back "
                            f"({(r or {}).get('error') or c})")
        if moved_build:
            w = _put_build(cfg, name, old_build)
            if w:
                lost.append(f"the previous build settings did not come back ({w})")
        for fn, before in plans_before.items():
            # only a plan still as this op wrote it: a checkout above put back the previous state's own
            if _plan_text(cfg, name, fn) != shipped_plans[fn] or (before and before[0] == shipped_plans[fn]):
                continue
            if before is None:
                lost.append(f"the shipped plan of {fn} stays, as {name} had none before")
                continue
            w = _plan_saved(*_op("plan")(cfg, {"name": name, "function": fn, "source": before[0],
                                                "format": before[1]}))
            if w:
                lost.append(f"the previous plan of {fn} did not come back ({w})")
        out = {"ok": False, "stage": "reset", "code": code, "name": name,
               "error": f"the shipped {name} did not build again: {why}"}
        if lost:
            # its own line: the refusal before it may end on a fix, which this is not part of
            out["error"] += "\nAlso, " + "; ".join(lost) + "."
            out["nothing_changed"] = False
        else:
            out["error"] = "Nothing changed: " + out["error"]
            out["nothing_changed"] = True
        return 409, out

    if moved_build:
        w = _put_build(cfg, name, want)
        if w:
            return undo(f"its build settings were refused ({w})")
    # the mode the state it replaces was asked for, so a person who builds verbatim gets a verbatim
    # original back (look_measure.kept_verify); none known, the serve's default
    mode = kept_verify(cfg.data_dir, name)
    body = {"name": name, "source": src, "need_ptx": False, **({"verify": mode} if mode is not None else {})}
    code, rep = _op("recompile")(cfg, body)
    if not (rep or {}).get("ok"):
        return undo(f"recompile refused (HTTP {code}): {(rep or {}).get('error')}",
                    save_kept=(rep or {}).get("code") == source_stamps.CODE)
    replaced = [fn for fn, plan in shipped_plans.items() if _plan_text(cfg, name, fn) != plan]
    from . import plan_versions
    rows_before = plan_versions.ledger(cfg.workdir, name)
    for fn in replaced:
        w = _plan_saved(*_op("plan")(cfg, {"name": name, "function": fn, "source": shipped_plans[fn],
                                            "format": "toml"}))
        if w:
            return undo(f"its shipped plan of {fn} was refused ({w})")
    if replaced:
        # now with the shipped plans' defines, over the text the first compile wrote and nothing saved since
        with source_stamps.unless_saved(name, source_stamps.stamps_here()) as guard:
            code, rep = _op("recompile")(cfg, body)
        if guard.saved is not None:
            return _saved_during_reset(cfg, name, "a save landed between its two compiles", moved_build, old_build)
        if not (rep or {}).get("ok"):
            return undo(f"recompile refused (HTTP {code}): {(rep or {}).get('error')}",
                        save_kept=(rep or {}).get("code") == source_stamps.CODE)
        # the build the original is made from keeps the shipped plan as its newest row
        _keep_own_plan_rows(cfg, name, rows_before, shipped_plans, keep_out={working_state(cfg, name).get("state")})
    extra = _defines_beyond_shipped(cfg, name, _Shipped(d))
    if extra:
        return undo(f"its build took defines the shipped plans do not set ({extra}), from a main plan of a function "
                    f"its source no longer has; delete that plan, or reset to a state id",
                    code="original_defines_differ")
    if "inline_sass" in twin_ops(src):
        code, rep = _op("inline_sass")(cfg, {"name": name, "expect": expect_now(cfg, name)})
        if not (rep or {}).get("ok"):
            from ..inline_sass.errors import refusal_words
            return undo(f"its inline SASS was refused (HTTP {code}): {refusal_words(rep)}")
        # the patch's version is written by the deferred tail after the reply
        # (inline_sass_bg): join it, so the state below has its id
        from ..inline_sass_bg import wait_version_snapshot
        pid = rep.get("patch_id") or working_state(cfg, name).get("patch")
        joined = wait_version_snapshot(name, pid, timeout=60.0, data_dir=cfg.data_dir)
    else:
        pid, joined = None, True
    ws = working_state(cfg, name)
    out = {"ok": True, "stage": "done", "name": name, "version_id": ws["state"],
           "working": ws, "rebuilt_from_bundle": True}
    if not ws["state"]:
        why = None
        if joined and pid:
            # the snapshot ended without a version: its patch record says why (a failed freeze)
            from .patches import _load_patches
            rec = (_load_patches(cfg.workdir, name).get("patches") or {}).get(str(pid)) or {}
            why = rec.get("version_warning")
        out["note"] = (f"the shipped {name} built again, but " +
                       ("its version was not recorded" + (f" ({str(why)[:200]})" if why else "")
                        if joined else "its version was still being written") +
                       ", so it is not yet the original")
    if ws.get("patch"):
        out["patch_id"] = ws["patch"]
    return 200, out


def _keep_own_plan_rows(cfg, name: str, rows_before: dict, shipped_plans: Dict[str, str], keep_out=()) -> None:
    """After the reset saved the shipped plans and compiled again: a first compile that reproduced a state the person
    already had (only their plan differed, and a version's id comes from its content) got the shipped plan as that
    state's newest plan row, so a later checkout of it would bring the shipped plan back. Its own newest row goes in
    again, unless that state is in ``keep_out``: the second compile made it again, so it is the original, whose plan
    is the shipped one. The shipped save is found by its own row (the shipped text, new since ``rows_before``), as a
    full ledger drops its oldest row on each append and a count would miss it."""
    from . import plan_versions
    shipped = {plan_versions._sha(text) for text in shipped_plans.values()}
    again = {}
    for key, rows in plan_versions.ledger(cfg.workdir, name).items():
        old = rows_before.get(key) or []
        saves = [r for r in rows if r not in old and r.get("sha") in shipped and r.get("why") == "saved"]
        state = saves[-1].get("for") if saves else None
        own = plan_versions.plan_of(old, state) if state and state not in keep_out else None
        if own is not None and own.get("sha") not in shipped:
            again[key] = dict(own, why="kept over the reset's shipped plan")
    if again:
        try:
            plan_versions._append(cfg.workdir, name, again)
        except OSError:
            pass


def _defines_beyond_shipped(cfg, name: str, shipped: _Shipped) -> Optional[str]:
    """The defines by which the build in force differs from the shipped plans' (``NAME=value, ...``), from its
    build request in the kernel's index row, or None when they are the same or nothing says."""
    from .import_ops import index_row
    from ..plan_defines import token_pairs
    want = _shipped_defines(shipped)
    got = ((index_row(cfg.data_dir, name) or {}).get("build_request") or {}).get("defines")
    if want is None or not isinstance(got, list):
        return None
    built = token_pairs(got)
    diff = [f"{n}={v}" if v is not None else n for n, v in built.items() if want.get(n, object()) != v]
    diff += [f"{n} unset" for n in want if n not in built]
    return ", ".join(diff) or None


def _saved_during_reset(cfg, name: str, why: str, moved_build: bool, old_build) -> Tuple[int, dict]:
    """A failed step of the reset after its rebuild wrote ``<name>.cu`` and a save landed over it, or
    a change of its time alone, which the save lock counts as a save:
    putting the previous state back would write over that save, so the reset stops where it is.
    Its build settings still go back, as they hold no source."""
    from .source_stamps import CODE
    what = f"{name}.cu"
    error = (f"the shipped {name} did not build again: {why}. {what} changed on disk while the reset "
             "ran (a save, or a change of its time alone), so the reset did not put the previous "
             "state back over it: the file is kept as it is, and the kernel stays on the shipped "
             "source's build.")
    w = _put_build(cfg, name, old_build) if moved_build else None
    if w:
        error += f"\nAlso, the previous build settings did not come back ({w})."
    return 409, {"ok": False, "stage": "reset", "code": CODE, "name": name, "file": what,
                 "files": [what], "error": error, "nothing_changed": False}


def _parent(cfg, land: str, name: str) -> str:
    """The person's target whose bookmarks a copy shares: its marker's ``copy_of``."""
    from . import agent_copy
    m = agent_copy.read_marker(cfg.workdir, land) or {}
    return m.get("copy_of") or name


def _resolve(cfg, name: str, land: str, to: str):
    """``to`` as ``(state, label, shipped files or None)``, or ``(None, refusal, None)``. A state
    of None with shipped files means: build the shipped tutorial again."""
    from . import agent_copy, bookmarks
    actor = getattr(cfg, "actor", None)
    base = _parent(cfg, land, name)
    names = list(dict.fromkeys((land, base)))
    if _VID_RE.fullmatch(to):
        # a state the page picked from a bookmark: History still names the bookmark
        marks = [m for n in names for m in (bookmarks.read(cfg.data_dir, actor, n)
                                            or bookmarks.shared(cfg.data_dir, n))]
        mark = next((m for m in marks if m["state"] == to and m["label"]), None)
        return to, (mark["label"] if mark else None), None
    if to == bookmarks.ORIGINAL:
        d = _tutorial_dir(base)
        st = bookmarks.original_of(cfg.data_dir, base)
        if st is not None:
            from .history_ops import _target_versions
            v = next((v for v in _target_versions(cfg.data_dir, base) if v["id"] == st), None)
            # a tutorial's mark counts only while it names a build of the shipped files: a reset of an older
            # release marked the newest build of the shipped source whatever its defines (raw_sass built for int4)
            if v is not None and _held(cfg.data_dir, v) and (
                    d is None or st in _shipped_states(cfg, base, _Shipped(d))):
                return st, to, _original_files(cfg, base, st)
        if d is not None:
            st = next(iter(_shipped_states(cfg, base, _Shipped(d))), None)
            if st is not None and agent_copy.agent_id(actor) is None:
                # a shared mark on the person's target is the person's write, never an agent's
                bookmarks.set_original(cfg.data_dir, base, st)
            return st, to, _Shipped(d)
    for n in names:
        st, hits = bookmarks.find(cfg.data_dir, actor, n, to)
        if st is not None:
            return st, to, None
        if hits:
            return None, refuse(409, "reset", "ambiguous_bookmark",
                                f"{len(hits)} bookmarks of {n} are named {to!r}: "
                                + ", ".join(h["state"] for h in hits),
                                hint="reset to one by its state id"), None
    if to == bookmarks.ORIGINAL:
        return None, refuse(404, "reset", "no_original",
                            f"{base} has no original: only a tutorial (or a state "
                            "someone bookmarked as “original”) has one",
                            hint=f"state {{name: {base!r}}} lists the bookmarks to reset to"), None
    labels = sorted({m["label"] for n in names
                     for m in bookmarks.read(cfg.data_dir, actor, n) if m["label"]})
    return None, refuse(404, "reset", "unknown_bookmark",
                        f"no bookmark of {base} is named {to!r}"
                        + (f"; its bookmarks: {', '.join(repr(x) for x in labels)}" if labels
                           else "; it has none"),
                        hint="bookmark {name, state, label} names one; a state id "
                             "(v_...) resets to any state"), None


def _refused(code: int, out: dict) -> Tuple[int, dict]:
    out["nothing_changed"] = True
    return code, out


_WRITTEN = ("written_sha256", "written_ns", "written_by")


def _written(cfg, pid: str, tid: str) -> dict:
    """The target's write-back record (project2_store._save_pindex_written), copied."""
    from .project2_store import _load_pindex
    row = _load_pindex(cfg, pid)["targets"].get(tid) or {}
    return {k: dict(row[k]) if isinstance(row.get(k), dict) else {} for k in _WRITTEN}


def _put_written(cfg, pid: str, tid: str, snap: dict, rels) -> None:
    """Give ``rels`` back the write-back record they had before the reset, so whoever posts
    next is judged against the same base as before (a rollback that wrote with its own
    base cleared it)."""
    from .project2_store import PINDEX_SCHEMA, _locked_pindex, _write_pindex
    with _locked_pindex(cfg, pid) as (path, cur):
        cur = cur or {"schema": PINDEX_SCHEMA, "project": pid, "targets": {}}
        targets = dict(cur.get("targets") or {})
        row = dict(targets.get(tid) or {})
        for k in _WRITTEN:
            have = dict(row[k]) if isinstance(row.get(k), dict) else {}
            for rel in rels:
                if rel in snap[k]:
                    have[rel] = snap[k][rel]
                else:
                    have.pop(rel, None)
            row[k] = have
        targets[tid] = row
        _write_pindex(path, dict(cur, targets=targets))


def _reset_project(cfg, name: str, owner, to: str, expect, actor,
                   one: Optional[str] = None, *, mode: str = "reset",
                   via: Optional[str] = None) -> Tuple[int, dict]:
    """A project target: the files the bookmarked state's build read (or just ``one`` of them)
    go back into the project document and the target builds (project_build's write-back,
    docs/PROJECT_WRITE_BACK.md). Other files stay as they are. A refused build puts the
    document back.

    ``mode="checkout"`` is Work from here on a project target (checkout_ops._op_checkout):
    ``to`` is the state id, ``expect`` is required, the state left gets no "before reset"
    star (the page's Undo is the undo list's step back), and the reply is a checkout's, with
    ``via`` (an undo or redo arrow) and ``project_write`` naming the files written."""
    from ..versions import resolve_snapshot
    from . import bookmarks
    from .checkout_ops import _Fail, _missing, expect_guard, working_state
    from .history_ops import _target_versions
    from .project2 import _op_project_build, _write_back_files
    from .project2_store import _content_sha, _load_project2, _target_of
    checkout = mode == "checkout"
    stage = "checkout" if checkout else "reset"
    verb = "Work from here" if checkout else "a reset"
    pid, tid = owner
    state, label, _tdir = _resolve(cfg, name, name, to)
    if state is None:
        if isinstance(label, tuple):
            return _refused(*label)
        return _refused(*refuse(409, "reset", "no_original",
                                f"{name} is a project target, and it has no original"))
    if not any(v["id"] == state for v in _target_versions(cfg.data_dir, name)):
        return _refused(*refuse(409, stage, "not_this_target",
                                f"{_short(state)} is not a state of {name}"))
    desc, art = resolve_snapshot(cfg.data_dir, state, require_cubin=False, kernel=name)
    if not isinstance(art, dict):
        f = _missing(cfg, state, name)
        return _refused(409, {"ok": False, "stage": stage, "code": f.code, "name": name,
                              "error": "Nothing changed: " + f.why})
    if ((desc or {}).get("lineage") or {}).get("kind") not in (None, "source-build"):
        return _refused(*refuse(
            409, stage, "project_patch_state",
            (f"{_short(state)} is not a source build of project target {name} (a SASS edit, a "
             "CompileIQ build or a variant): Work from here puts back source, so pick the source "
             "build it was made on") if checkout else
            (f"{_short(state)} is a SASS-patch state of project target {name}: reset puts back "
             "source, so pick the source build it was made on"),
            hint="patch_history {op: \"activate\"} brings a patch back"))
    try:
        ws = working_state(cfg, name)
    except _Fail as f:
        return _refused(409, {"ok": False, "stage": stage, "code": f.code, "name": name,
                              "error": "Nothing changed: " + f.why})
    if expect is not None or checkout:
        # a checkout needs the state the page shows, as checkout_ops does
        bad = expect_guard(cfg, name, expect, ws, stage=stage)
        if bad is not None:
            return _refused(*bad)
    if ws.get("patch"):
        # the build drops the patch stack, and a patch state cannot come back by a reset
        return _refused(*refuse(
            409, stage, "project_patch_active",
            f"{name} stands on SASS patch p{ws['patch']}; {verb} builds source and would drop "
            + ("it" if checkout else "it, with no way back to it from a bookmark"),
            hint="patch_history {op: \"activate\", patch_id: 0} first, then "
                 + ("Work from here again" if checkout else "reset")))
    proj, err = _load_project2(cfg, pid)
    if err is not None:
        return _refused(*err)
    doc = {rel: (f or {}).get("content") for rel, f in (proj.get("files") or {}).items()}
    read = {f["path"]: f["orig_source"] for f in art.get("files") or []
            if isinstance(f, dict) and isinstance(f.get("path"), str)
            and isinstance(f.get("orig_source"), str)}
    if one is not None:
        if one not in read:
            return _refused(*refuse(
                409, "reset", "not_in_state",
                f"{_short(state)}'s build did not read {one}",
                hint=f"its files: {', '.join(sorted(read))}"[:300]))
        read = {one: read[one]}
    gone = sorted(p for p in read if p not in doc)
    if gone:
        return _refused(*refuse(
            409, stage, "project_file_gone",
            f"{_short(state)} was built from {', '.join(gone)}, which project {pid} no longer "
            f"has; {verb} never brings back a deleted file",
            hint="add the file back with project_save, or pick a newer state"))
    changed = {p: t for p, t in read.items() if doc[p] != t}
    here = ws.get("state")
    mode_moved = None
    if checkout and not changed and here and here != state:
        # the working copy's build read these very files: a build would land where it stands,
        # because the state differs only in how it was built, which a project build does not
        # take from it (the single-file checkout rebuilds with the state's own settings). Its
        # verify mode it does take (the build below asks for verify_of(art)), so a state of the
        # other mode builds in its own and comes back.
        _hd, hart = resolve_snapshot(cfg.data_dir, here, require_cubin=False, kernel=name)
        held = {f["path"]: f.get("orig_source") for f in (hart or {}).get("files") or []
                if isinstance(f, dict) and isinstance(f.get("path"), str)}
        mode, had = verify_of(art), verify_of(hart)
        same = all(held.get(p) == t for p, t in read.items())
        if same and had != mode:
            # the build below brings the state's mode back, and its reply says that is the difference
            mode_moved = (f"{_short(state)} has your working copy's source, built with verify "
                          f"\"{mode}\" where {_short(here)} was built with verify \"{had}\"")
        elif same:
            if via:
                # an arrow steps past it: the working copy stays, and the undo list folds the
                # state's entry into the one it stands on (serve/undo_list.py same_source_as)
                return 200, {"ok": True, "stage": "done", "op": "checkout", "name": name,
                             "state": state, "version_id": here, "via": via,
                             "same_source_as": state, "working": ws,
                             "project_write": {"project": pid, "target": tid, "files": []},
                             "note": f"{_short(state)} has the same source as your working copy "
                                     f"{_short(here)}, both built with verify \"{mode}\"; they "
                                     "differ only in how they were built otherwise"}
            return _refused(*refuse(
                409, stage, "same_source",
                f"{_short(state)} has the same source as your working copy "
                f"{_short(here)}, and both were built with verify \"{mode}\"; they differ only in "
                "how they were built otherwise (nvcc flags, defines or GPU), which Work from here "
                "does not bring back",
                hint="the launch settings (launch_spec build) choose how the next build runs"))
    if not changed and (here == state or one is not None):
        return 200, {"ok": True, "stage": "done", "op": stage, "name": name, "state": state,
                     "unchanged": True, "working": ws, "project": pid, "target": tid,
                     "note": (f"{one} already holds {label or _short(state)}'s text"
                              if one is not None else
                              f"{_short(state)} is already your working copy" if checkout else
                              f"{name} is already at {label or _short(state)}")}
    # text the document holds that no build of this target holds (a saved edit not yet built,
    # another target's write-back): saved as a draft on the state the person stands on, so the
    # page offers it back there, before anything is overwritten
    draft = None
    built = {}
    if here and changed:
        _hd, hart = resolve_snapshot(cfg.data_dir, here, require_cubin=False, kernel=name)
        built = {f["path"]: f.get("orig_source") for f in (hart or {}).get("files") or []
                 if isinstance(f, dict) and isinstance(f.get("path"), str)}
    unbuilt = {p: doc[p] for p in changed if doc[p] != built.get(p)}
    if unbuilt:
        from . import drafts
        dcode, dout = drafts.save(cfg.data_dir, actor or "unknown",
                                  {"name": name, "base_state": here, "editor": "source",
                                   # its own tab: never replaces an earlier reset's draft
                                   "files": unbuilt, "tab": f"reset.{time.time_ns()}"},
                                  cfg.workdir)
        if not (isinstance(dout, dict) and dout.get("ok")):
            return _refused(409, {"ok": False, "stage": stage, "code": "draft_failed",
                                  "name": name, "error": "Nothing changed: the project's unbuilt "
                                  f"text in {', '.join(sorted(unbuilt))} could not be kept as a "
                                  f"draft ({(dout or {}).get('error')})"})
        draft = {"id": dout["id"], "files": sorted(unbuilt), "base_state": here}
    snap = _written(cfg, pid, tid) if changed else None
    # the state's own verify mode: a verbatim state builds verbatim again, never the serve's default
    body = {"id": pid, "target": tid, "verify": verify_of(art)}
    if changed:
        body["files"] = changed
        body["base_sha256"] = {p: _content_sha(doc[p])
                               for p in changed}
    try:
        code, out = _op_project_build(cfg, body)
    except Exception as e:                       # noqa: BLE001 — rolled back below, as a refusal is
        # what the write-back put down before the raise: the changed files that now hold the
        # bookmarked text
        why = f"the build raised {type(e).__name__}: {e}"[:300]
        try:
            cur, cerr = _load_project2(cfg, pid) if changed else (None, None)
        except Exception as e2:                  # noqa: BLE001 — reported below
            cur, cerr = None, (500, {"error": f"{type(e2).__name__}: {e2}"})
        if cerr is not None:
            # what it wrote is unknown: say so, and keep the draft of the unbuilt text
            return 500, {"ok": False, "stage": stage, "code": "build_raised", "name": name,
                         "error": why, "nothing_changed": False,
                         "rollback_error": f"project {pid} could not be read back to see "
                         f"what the build wrote ({(cerr[1] or {}).get('error')}); "
                         f"{', '.join(sorted(changed))} may hold {label or _short(state)}'s text",
                         **({"draft": draft} if draft is not None else {})}
        wrote = [p for p, t in changed.items()
                 if ((cur.get("files") or {}).get(p) or {}).get("content") == t]
        code, out = 500, {"ok": False, "stage": stage, "code": "build_raised", "name": name,
                          "error": why, **({"write_back": {"wrote": wrote}} if wrote else {})}
    # ok without a version id: the build landed and only its History snapshot failed
    if not (isinstance(out, dict) and out.get("ok")):
        out = dict(out) if isinstance(out, dict) else {"ok": False, "stage": stage}
        wrote = ((out.get("write_back") or {}).get("wrote") or []) if changed else []
        if wrote:
            # the write-back landed before the build refused: the same write-back puts the old
            # text back, so the document and the target's base agree as they did
            why = None
            now, lerr = _load_project2(cfg, pid)
            tgt, terr = _target_of(now, tid) if lerr is None else (None, lerr)
            if terr is None:
                back = _write_back_files(
                    cfg, pid, now, tgt, {p: doc[p] for p in wrote},
                    base_sha256={p: _content_sha(changed[p]) for p in wrote})
                if back[3] is not None:
                    why = (back[3][1] or {}).get("error") if isinstance(back[3], tuple) else "?"
            else:
                why = (terr[1] or {}).get("error") if isinstance(terr, tuple) else str(terr)
            if not why:
                try:
                    _put_written(cfg, pid, tid, snap, wrote)
                except OSError as e:
                    why = f"the write-back record was not put back ({e})"
            if why:
                out["nothing_changed"] = False
                out["rollback_error"] = (f"the project's files {', '.join(wrote)} still hold "
                                         f"{label or _short(state)}'s text: {why}")
                return code, out
        if draft is not None:
            from . import drafts
            drafts.drop(cfg.data_dir, actor or "unknown", {"id": draft["id"]})
        out.setdefault("nothing_changed", True)
        return code, out
    out["name"] = name
    if checkout:
        out = _checkout_reply(cfg, out, name, state, via, {
            "project": pid, "target": tid, "files": sorted(changed),
            **({"draft": draft} if draft is not None else {})}, here=here)
        if mode_moved:
            out["mode_moved"] = mode_moved
            out["note"] = mode_moved + (f"; {out['note']}" if out.get("note") else "")
        return code, out
    out["op"] = "reset"
    out["via"] = "reset"
    before = None
    if here and here != out.get("version_id"):
        try:
            before = bookmarks.star_before_reset(cfg.data_dir, actor, name, here)
        except Exception as e:                     # noqa: BLE001 — the reset itself stands
            out["before_error"] = f"{type(e).__name__}: {e}"[:300]
        if before is bookmarks.FULL:
            before = None
            out["before_note"] = (f"your {bookmarks.MAX_MARKS} bookmarks on {name} are all your "
                                  "own, so where you were is not bookmarked")
    out["reset"] = {"to": to, "state": state, "label": label, "before": before,
                    "project": pid, "target": tid, "files": sorted(changed),
                    **({"file": one} if one is not None else {}),
                    **({"draft": draft} if draft is not None else {})}
    return code, out


def _checkout_reply(cfg, out: dict, name: str, state: str, via: Optional[str],
                    written: dict, here: Optional[str] = None) -> dict:
    """A project target's build of ``state``'s files as a checkout's reply: the dispatcher
    records a ``checkout`` (an arrow's ``via`` moves the undo cursor rather than pushing). A
    build under another id is ``same_cubin_as`` the state when the cubins match, and otherwise
    says it was built again from that source (an arrow's entry becomes it, serve/undo_list.py)."""
    from ..versions import descriptor_of
    out["op"] = "checkout"
    out["state"] = state
    out["project_write"] = written
    out.pop("via", None)
    if via:
        out["via"] = via
    now = out.get("version_id")
    if here and now == here and now != state:
        # the build landed where it stood (the state differs only in how it was built): no move
        # for Work from here, and an arrow steps past the state as the same_source case does
        out.update({"same_source_as": state,
                    "note": f"{_short(state)} built as your working copy {_short(here)}: they "
                            "differ only in how they were built"})
        if not via:
            out["unchanged"] = True
        return out
    if isinstance(now, str) and now and now != state:
        cubin = [((descriptor_of(cfg.data_dir, v, kernel=name) or {}).get("hashes")
                  or {}).get("cubin_sha256")
                 for v in (state, now)]
        if cubin[0] and cubin[0] == cubin[1]:
            out["same_cubin_as"] = state
            out["note"] = f"now working from {_short(now)} · same cubin as {_short(state)}"
            return out
        line = (f"Built again from {_short(state)}'s source; its machine code differs from "
                "that build, which stays viewable in look mode.")
        out.update({"rebuilt_from_source": True, "from_state": state, "line": line,
                    "note": line})
        from .checkout_ops import _note_rebuilt
        try:
            # durable: the state bar's "rebuilt from" chip reads this alias
            _note_rebuilt(cfg, name, now, state)
        except Exception as e:                     # noqa: BLE001 — the checkout itself stands
            out["rebuilt_alias_warning"] = f"{type(e).__name__}: {e}"
    elif isinstance(now, str) and now:
        out["note"] = f"now working from {_short(state)}"
    else:
        # the build landed, but its History snapshot failed: no version names what it made
        out["note"] = (f"built {_short(state)}'s source, but History did not record the build, "
                       "so it has no version to name")
    return out


def _op_reset(cfg, body: dict) -> Tuple[int, dict]:
    """Put a target back to a bookmarked state (to: "original", a bookmark's name or a state id); the state you leave is bookmarked "before reset", and undo goes back."""
    err = unknown_keys(body, RESET_KEYS, "reset")
    if err is not None:
        return err
    name, err = _req_name(body)
    if err is not None:
        return err
    raw = body.get("name")
    if not name or not (isinstance(raw, str) and raw.strip()):
        return refuse(400, "request", "bad_request", "'name' is required: the target")
    to = body.get("to")
    if not (isinstance(to, str) and to.strip()) or len(to) > MAX_TO:
        return refuse(400, "request", "bad_request",
                      "'to' is required: \"original\", a bookmark's name or a state id "
                      f"(at most {MAX_TO} characters)")
    to = to.strip()
    one = body.get("file")
    if one is not None and not (isinstance(one, str) and one.strip()):
        return refuse(400, "request", "bad_request",
                      "'file' is one project file's path, as the project names it")
    expect = body.get("expect")
    if expect is not None and not isinstance(expect, dict):
        return refuse(400, "request", "bad_request",
                      "'expect' is the working state you see, {version, patch_version}")
    from . import agent_copy, bookmarks
    from .checkout_ops import _Fail, _actor_refusal, _op_checkout, expect_guard, expect_now, working_state
    actor = getattr(cfg, "actor", None)
    agent = agent_copy.agent_id(actor) is not None
    if not agent:
        refusal = _actor_refusal(cfg, "Reset", name)
        if refusal is not None:
            return 403, refusal
    from .artifact_ops import _project_owner
    owner = _project_owner(cfg, name)
    if owner is not None:
        if agent:
            # it rewrites the project's shared files, which have no agent copy
            return _refused(*refuse(403, "trust", "project_person_only",
                                    f"{name} is target {owner[1]!r} of project {owner[0]!r}; "
                                    "resetting it rewrites the project's files, so only a "
                                    "person resets it"))
        return _reset_project(cfg, name, owner, to, expect, actor, one)
    if one is not None:
        return _refused(*refuse(400, "request", "bad_request",
                                f"'file' resets one file of a project target, and {name} is a "
                                "single-file kernel: leave it out"))
    land, _base, taken = agent_copy.landing(cfg.workdir, name, actor, cfg.data_dir)
    if taken is not None:
        return 409, {"ok": False, "stage": "reset", "code": "copy_name_taken",
                     "name": land, "nothing_changed": True, "error": "Nothing changed: " + taken}
    state, label, shipped = _resolve(cfg, name, land, to)
    if state is None and shipped is None:
        code, out = label
        out["nothing_changed"] = True
        return code, out
    from ..versions import has_artifact
    try:
        ws = working_state(cfg, land) if has_artifact(cfg.data_dir, land) else None
    except _Fail as f:
        return 409, {"ok": False, "stage": "reset", "code": f.code, "name": land,
                     "nothing_changed": True, "error": "Nothing changed: " + f.why}
    here = (ws or {}).get("state")
    if state is not None and here == state:
        out = {"ok": True, "stage": "done", "op": "reset", "name": land, "state": state,
               "unchanged": True, "working": ws,
               "note": f"{land} is already at {label or _short(state)}"}
        if shipped is not None:
            out["restored"] = _restore_shipped(cfg, land, shipped)
            bad = [r for r in out["restored"] if not r["ok"]]
            if bad:
                out["warnings"] = [f"{r['what']} was not put back: {r.get('why')}" for r in bad]
        return 200, out
    if state is None:
        # build the shipped tutorial again: a person's own target only
        if agent or land != name:
            return refuse(409, "reset", "original_needs_person",
                          f"{name} holds no build of its shipped source, so its original "
                          "must be built again, which only a person's reset does",
                          hint="reset it from the web page, or reset to a state id")
        if expect is not None and ws is not None:
            bad = expect_guard(cfg, name, expect, ws)
            if bad is not None:
                return bad
        code, out = _rebuild_shipped(cfg, name, shipped.dir, ws, actor=actor)
        if out.get("ok") and out.get("version_id"):
            try:
                bookmarks.set_original(cfg.data_dir, name, out["version_id"])
            except Exception as e:                 # noqa: BLE001 — the reset itself stands
                out["original_error"] = f"{type(e).__name__}: {e}"[:300]
            state = out["version_id"]
    else:
        if expect is None and ws is not None:
            # a reset goes there from wherever you stand; the star below keeps where that was
            expect = expect_now(cfg, name, ws)
        # a tutorial's original puts its shipped plans back below (_restore_shipped)
        code, out = _op_checkout(cfg, {"name": name, "version_id": state,
                                       **({"expect": expect} if expect is not None else {})},
                                 plans_back=shipped is None)
    if not (isinstance(out, dict) and out.get("ok")):
        if isinstance(out, dict):
            out.setdefault("nothing_changed", True)
        return code, out
    landed = out.get("name") or land
    # only now: a refused reset leaves no star behind, and never another reset's, except a rebuild of the original,
    # which stars where you were before its first step (_rebuild_shipped)
    before = None
    if here:
        try:
            before = bookmarks.star_before_reset(cfg.data_dir, actor, landed, here)
        except Exception as e:                     # noqa: BLE001 — the reset itself stands
            out["before_error"] = f"{type(e).__name__}: {e}"[:300]
        if before is bookmarks.FULL:
            before = None
            out["before_note"] = (f"your {bookmarks.MAX_MARKS} bookmarks on {landed} are all "
                                  "your own, so where you were is not bookmarked; Undo still "
                                  "goes back")
    out["op"] = "reset"
    out["via"] = "reset"
    out["reset"] = {"to": to, "state": state, "label": label, "before": before}
    if shipped is not None:
        restored = _restore_shipped(cfg, landed, shipped)
        if restored:
            out["reset"]["restored"] = restored
        bad = [r for r in restored if not r["ok"]]
        if bad:
            out["warnings"] = [f"{r['what']} was not put back: {r.get('why')}" for r in bad]
    return code, out
