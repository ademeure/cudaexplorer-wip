"""A resolved plan's wire form and state, and the fill-rule risk of its recorded evaluation."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import time
from typing import Optional

from rsi_core import digest as _dg

from .. import page_side as _page_side
# The wire form is the launch package's (plan_file builds the same layer), re-exported here.
from ..launch.wire import (  # noqa: F401
    plan_ident, RECIPE_WIRE_PATTERNS, resolved_recipe_options, RULES_2_FAST_TILE_BYTES,
    unknown_pattern, wire_digest, wire_from_resolved)
from ..plan_eval import (  # noqa: F401 (the wire's names, kept here)
    _FILL_TUNING_KEYS, _QUANT_FILL_KEYS, _QUANT_FILLS, _RANDN_FILL_KEYS, _RECIPE_FILLS,
    _SEEDED_FILLS, _VALUE_FILLS, infile_identity, plan_text_hash, row_fill_digest,
    SM_MAP_FILLS as _SM_MAP_FILLS)
from ..seed_policy import drawn_differently_before_rules_2, FILL_RULES, MIX_DEFAULT_FILLS
from . import providers
from .plan_names import _NO_EVALUATION, _NO_PLAN_FILE, _read_json, _sha256_text, MAIN_PLAN  # noqa: F401
from .plan_render import _data_h5_name
from .validate import _OpConfig


def _row_digest(a: dict) -> Optional[str]:
    """A row's recorded fill digest for information only: a malformed one reads as none."""
    try:
        return _dg.row_digest(a)
    except ValueError:
        return None


def _rules_at_risk(doc: dict) -> list:
    return [name for name, _ in rules_at_risk_rows(doc)]


def rules_at_risk_rows(doc: dict) -> list:
    """``[(name, parameter index)]`` of fills today's rules would draw differently, if made under rules 1.

    Only fills whose evaluation recorded something drawn from them count: the recipe's
    ``fill_digest``, or a python plan's host-computed reference. A packed member of a toml plan
    records nothing (its group is composed at dispatch). Rules 1 salted by parameter index, so
    ``salt = <index>`` draws the old bytes again.
    """
    args = doc.get("args") or []
    own_h5 = doc.get("h5")
    host_ref = doc.get("format") == "python" and bool(own_h5) and any(
        isinstance(a, dict) and isinstance(a.get("expected"), dict)
        and a["expected"].get("path") == own_h5 for a in args)
    out = []
    for a in args:
        if not isinstance(a, dict) or a.get("kind") != "buffer":
            continue
        fill = a.get("fill")
        if not isinstance(fill, dict) or fill.get("pattern") not in RECIPE_WIRE_PATTERNS:
            continue
        try:
            pi = int(a.get("param"))
        except (TypeError, ValueError):
            continue
        if not drawn_differently_before_rules_2(fill["pattern"], fill, pi):
            continue
        if _row_digest(a) or host_ref:
            out.append((str(a.get("name") or f"param {pi}"), pi))
    return out


RULES_2_DATE = "2026-09-10"


_REEVALUATE = ("or re-evaluate the plan under today's fill rules, and "
               "regenerate any expected values computed from the old bytes")


# An at-risk digest is checked by drawing the fill again, which must stay quick for the plan read
# and refusal words: fills over the byte cap are not drawn, and one call draws for at most the time
# cap (1 MiB of e4m3 scales at 8 blocks a row took 4.7 s). Unchecked fills get "may" words.
_RULE_CHECK_FILL_BYTES = 4 << 20
_RULE_CHECK_SECONDS = 0.5

# row JSON -> "old" | "new" | "neither" | None; a function of the row, so it never goes stale.
_RULES_SEEN: dict = {}
_RULES_SEEN_MAX = 1024


def _recorded_rule(key: str, deadline: float) -> Optional[str]:
    """Which rule drew a row's recorded digest; None when it cannot be drawn here before ``deadline``."""
    if key in _RULES_SEEN:
        return _RULES_SEEN[key]
    from ..plan_eval import FillHashTimeout
    row = json.loads(key)
    recorded = _row_digest(row)
    try:
        if row_fill_digest(row, salt=row["param"], deadline=deadline) == recorded:
            rule = "old"
        elif row_fill_digest(row, deadline=deadline) == recorded:
            rule = "new"
        else:
            rule = "neither"
    except FillHashTimeout:
        return None
    except Exception:                  # noqa: BLE001 — unchecked, said so
        return None                    # not kept: the next reading asks again
    if len(_RULES_SEEN) >= _RULES_SEEN_MAX:
        _RULES_SEEN.clear()
    _RULES_SEEN[key] = rule
    return rule


def _rule_checks(doc: dict, rows) -> list:
    """``[(bytes, parameter index, row)]`` of the at-risk rows :func:`_checked_rules` draws to
    check, smallest fill first."""
    from ..abi import ELEM_BYTES
    by_param = {}
    for a in doc.get("args") or []:
        if isinstance(a, dict):
            with contextlib.suppress(TypeError, ValueError):
                by_param[int(a.get("param"))] = a
    todo = []
    for _name, pi in rows:
        a = by_param.get(pi) or {}
        if not _row_digest(a):
            continue                    # a python host reference: no digest
        try:
            nbytes = int(a.get("count")) * ELEM_BYTES.get(a.get("elem"), 8)
        except (TypeError, ValueError):
            continue
        if nbytes <= _RULE_CHECK_FILL_BYTES:
            todo.append((nbytes, pi, a))
    return sorted(todo, key=lambda t: (t[0], t[1]))


def _checked_rules(doc: dict, rows) -> dict:
    """``{parameter index: rule}`` for the at-risk rows checked within budget, smallest fill first."""
    deadline = time.monotonic() + _RULE_CHECK_SECONDS
    out = {}
    for _nbytes, pi, a in _rule_checks(doc, rows):
        rule = _recorded_rule(json.dumps(
            {k: a.get(k) for k in ("name", "param", "elem", "count", "fill",
                                   "fill_sha256", "fill_digest") if k in a},
            sort_keys=True), deadline)
        if rule is not None:
            out[pi] = rule
    return out


def _was(rows) -> str:
    return "was" if len(rows) == 1 else "were"


def _names(rows) -> str:
    return ", ".join(name for name, _pi in rows)


def _salts(rows) -> str:
    return " and ".join(f"salt = {pi} on {name}" for name, pi in rows)


def salt_fixes(rows, checked=None) -> list:
    """The ways out for fills that may predate fill rules 2.

    The salt that keeps the old bytes is stated plainly only where the recorded digest proves it,
    with an "if" where unchecked; re-evaluating is always offered.
    """
    checked = checked or {}
    old = [r for r in rows if checked.get(r[1]) == "old"]
    maybe = [r for r in rows if checked.get(r[1]) is None]
    out = []
    if old:
        out.append(f"state {_salts(old)} in the plan, to keep the bytes the "
                   "evaluation recorded (and any expected values computed "
                   "from them), and fast = false on a randn, rand or "
                   "randbytes fill (fill rules 3 draw the mix fill when "
                   "fast is absent; a fill that said fast = true keeps its "
                   f"tile as fast = {RULES_2_FAST_TILE_BYTES})")
    if maybe:
        out.append(f"if the evaluation predates the fill rules of "
                   f"{RULES_2_DATE}, state {_salts(maybe)} in the plan to "
                   "keep " + ("its" if len(maybe) == 1 else "their")
                   + ' bytes. Disable fast random fills in the plan to use exact random generation.')
    out.append(_REEVALUATE if out else _REEVALUATE[len("or "):])
    return out


def _risk_fills(rows, checked) -> list:
    return [{"name": n, "param": pi, **({"salt": pi} if checked.get(pi) != "neither" else {}),
             "rule": checked.get(pi)} for n, pi in rows]


def rules_check_draws(doc: Optional[dict]) -> bool:
    """Whether :func:`rules_at_risk` draws fills to answer ``doc``: an evaluation with no fill-rules
    stamp and an at-risk fill small enough to check. Drawing regenerates the fill's bytes (eight
    small NVFP4 scale buffers took 1.4 s and 190 MB), and a warm process answers from its cache."""
    return isinstance(doc, dict) and doc.get("fill_rules") is None \
        and bool(_rule_checks(doc, rules_at_risk_rows(doc)))


def rules_at_risk(doc: Optional[dict]) -> Optional[dict]:
    """Fills an evaluation may have drawn under older fill rules, as information: None or
    ``{fills, why, fixes}``.

    Never a reason to evaluate again: a new evaluation moves the input bytes under whatever was
    computed from the old ones ([expected] literals, a run() reference, anything outside the plan).
    An unstamped evaluation may or may not predate the change, so small fills are checked by
    drawing them (:func:`_checked_rules`).
    """
    if not isinstance(doc, dict):
        return None
    rules = doc.get("fill_rules")
    if rules is None:
        rows = rules_at_risk_rows(doc)
        checked = _checked_rules(doc, rows)
        rows = [r for r in rows if checked.get(r[1]) != "new"]
        if not rows:
            return None
        old = [r for r in rows if checked.get(r[1]) == "old"]
        maybe = [r for r in rows if checked.get(r[1]) is None]
        bad = [r for r in rows if checked.get(r[1]) == "neither"]
        why = []
        if old:
            why.append(f"{_names(old)} {_was(old)} drawn under the fill "
                       f"rules before {RULES_2_DATE}: the recorded digest is "
                       "the one of salt = the parameter index, and the "
                       "worker draws other bytes today")
        if maybe:
            why.append(f"its evaluation has no fill-rules stamp, so it may "
                       f"predate the fill rules of {RULES_2_DATE}; if it "
                       f"does, {_names(maybe)} {_was(maybe)} drawn with the "
                       "old salt (the parameter index; an explicit seed now "
                       "salts 0), and the worker draws other bytes today")
        if bad:
            why.append(f"the recorded digest of {_names(bad)} is the one of "
                       "neither fill rule: no salt draws those bytes again")
        return {"fills": _risk_fills(rows, checked), "why": "; ".join(why),
                "fixes": salt_fixes(rows, checked)}
    if rules == 2 and FILL_RULES == 3:
        # Rules 3 moved only the default fast of randn/rand/randbytes, and only outside a task
        # plan: this evaluation's bytes stay, and the next one of a plan without a [task] table
        # draws the mix fill. A task plan keeps rules 2's fast (plan_resolve._with_fast_choice),
        # so its next evaluation draws the same bytes and nothing is at risk.
        if isinstance(doc.get("task"), dict):
            return None
        rows = [a for a in doc.get("args") or []
                if isinstance(a, dict) and isinstance(a.get("fill"), dict)
                and a["fill"].get("pattern") in MIX_DEFAULT_FILLS
                and a["fill"].get("fast", None) in (None, True)]
        if not rows:
            return None
        names = ", ".join(str(a.get("name")) for a in rows)
        keep = [False if a["fill"].get("fast") is None else RULES_2_FAST_TILE_BYTES for a in rows]
        return {"fills": [{"name": a.get("name"), "param": a.get("param"),
                           "fast": k,
                           "rule": "full_draw" if k is False else "tile"}
                          for a, k in zip(rows, keep)],
                "why": f"{names} {'was' if len(rows) == 1 else 'were'} drawn "
                       "in full under fill rules 2; this evaluation keeps "
                       "those bytes, but the next one (any edit of the plan) "
                       "draws the mix fill, fill rules 3's default",
                "fixes": ["state " + ", ".join(
                    f"fast = {'false' if k is False else k} on {a.get('name')}"
                    for a, k in zip(rows, keep))
                    + " to keep the bytes when the plan is evaluated again",
                    _REEVALUATE]}
    if rules != FILL_RULES:
        return {"fills": [],
                "why": f"it was evaluated under fill rules {rules!r}, and "
                       f"this serve applies fill rules {FILL_RULES}",
                "fixes": [_REEVALUATE[len("or "):]]}
    return None


def unbound_scalars(doc: dict) -> list:
    """The signature scalars a resolved plan gives no value: not a tag struct, not named like
    one of its dims (which binds by name), not a [param_bytes] replay."""
    if not isinstance(doc, dict) or doc.get("param_bytes") is not None:
        return []
    dims = doc.get("dims") if isinstance(doc.get("dims"), dict) else {}
    # an older evaluator bound a python plan's {scalar} entry without a value (or with an
    # 'expr') as 0: such a 0 is no evidence of a binding until evaluated again
    zero_unproven = not doc.get("scalars_bound")
    return [str(a.get("name")) for a in doc.get("args") or []
            if isinstance(a, dict) and a.get("kind") == "scalar" and not a.get("tag")
            and not a.get("hidden")
            and (a.get("value") is None or (zero_unproven and a.get("value") == 0))
            and (a.get("value") is not None or a.get("name") not in dims
                 or a.get("elem") in ("f32", "f64", "f16", "bf16"))]


def _own_inputs_gone(d: str, fmt: Optional[str], doc: dict) -> Optional[str]:
    """Why a TOML plan's evaluation is stale when the inputs file it names as its own (``h5``, beside it in plan
    directory ``d``) is gone, or a record of a removed one still waits beside it, else None. The workspace rules remove
    it from a kernel idle a while (serve/space_rules.py, "plan inputs"), and a Run evaluates the plan again and checks
    the bytes against the record (serve/plan_inputs_proof.py), under the plan's evaluation lock. While the record waits,
    an evaluation made any other way (a build's refresh of an in-file plan, a save) is not checked, so every Run goes
    through that check first and none measures unchecked bytes."""
    from . import plan_inputs_proof
    h5 = doc.get("h5")
    if fmt != "toml" or not isinstance(h5, str) or not h5.endswith(".inputs.h5") or os.sep in h5 \
            or (os.altsep and os.altsep in h5):
        return None
    path = os.path.join(d, h5)
    if not os.path.lexists(path):
        return f"its inputs file {h5} was removed to save space, and evaluating the plan again draws it again"
    if os.path.lexists(plan_inputs_proof.record_path(path)):
        return f"its inputs file {h5} was drawn again since the workspace rules removed it, and is not yet checked"
    return None


def stale_reasons(cfg: _OpConfig, d: str, fmt: Optional[str],
                  src: Optional[str], doc: Optional[dict], infile: Optional[dict] = None,
                  pdir: Optional[str] = None) -> list:
    """Why this plan's evaluation cannot be used as it is; [] = fresh. Hermetic.

    Stale: no evaluation, no plan file (an evaluation is never revived without its text), changed
    text, a TOML plan whose own inputs file the workspace rules removed (:func:`_own_inputs_gone`), or a python plan
    whose header module changed. Fill rules are not a reason
    (:func:`rules_at_risk`): re-evaluating would move the inputs under expected values computed
    from the old bytes. ``infile`` is the kernel's in-file layer (serve/plan_infile_layer.py): its
    text is part of the plan's identity, and with it a missing plan file is an empty explicit plan.
    """
    if doc is None:
        return [_NO_EVALUATION]
    if src is None and infile is None:
        return [_NO_PLAN_FILE]
    why = []
    if infile is not None and infile.get("pre_stack"):
        # a sidecar from before blocks stacked, whose verified source changes the kernel's plan
        from .plan_infile_layer import explicit_of, pre_stack_stale
        stale = pre_stack_stale(infile, explicit_of(fmt, src))
        if stale:
            why.append(stale)
    if doc.get("hash") != plan_text_hash(src or "", infile_identity(infile) if infile else None):
        why.append(_what_changed(doc, infile))
    # the resolved plan's own directory, which its bare h5 name is beside: d/<tid> for a project plan's <tid>/<fn>
    # stem, d for a kernel's own plan
    gone = _own_inputs_gone(d if pdir is None else pdir, fmt, doc)
    if gone:
        why.append(gone)
    loose = unbound_scalars(doc)
    if loose:
        # evaluated before the plan contract refused it (plan_resolve._require_scalars): a launch
        # would fill these with the thread count; evaluating again refuses them by name
        why.append(f"its evaluation left the scalar parameter(s) {loose} without a value")
    rec = doc.get("header")
    if fmt == "python" and isinstance(rec, dict) and rec.get("sha256"):
        from . import plan_header
        mat = providers.plan_trust_material(src, plan_header.eval_header_dirs(cfg, d))
        if mat.get("header") == rec.get("name") and mat.get("header_sha256") != rec.get("sha256"):
            why.append(f"its header module {rec.get('name')}.py "
                       + ("is gone" if mat.get("header_sha256") is None
                          else "changed")
                       + " since the evaluation")
    return why


def _what_changed(doc: dict, infile: Optional[dict]) -> str:
    """Which half of a plan's identity moved: the in-file block (``infile_sha256``, which an evaluation
    with a block records), else the plan file."""
    was = doc.get("infile_sha256")
    now = hashlib.sha256(infile_identity(infile).encode("utf-8")).hexdigest() if infile is not None else None
    if was != now:
        what = ("was removed or emptied" if now is None else "was added" if was is None else "changed")
        return f"the kernel's in-file #plan block {what} since its last evaluation"
    return "the plan file changed since its last evaluation"


def _note_subject(subject_out: Optional[dict], loc: Optional[dict]) -> None:
    # Set from the same lookup that supplied the resolved plan: a second lookup could race a
    # concurrent artifact override and drop an inherited plan's subject.
    if subject_out is None:
        return
    subject_out.clear()
    body = (loc or {}).get("body") or {}
    if body.get("project"):
        subject_out.update(project=body["project"], target=body.get("target"))


_SPEC_OF_ELEM = {"f32": "float32", "f64": "float64", "f16": "float16",
                 "bf16": "bfloat16", "i32": "int32", "u32": "uint32",
                 "i64": "int64", "u64": "uint64", "i16": "int16",
                 "u16": "uint16", "i8": "int8", "u8": "uint8"}


def bench_table_of(resolved: dict, fmt=None, source=None):
    """Recover the plan's settings without evaluating it or changing its frozen inputs."""
    if "bench_table" in resolved:
        return resolved["bench_table"]
    if fmt == "toml" and source is not None and resolved.get("hash") == _sha256_text(source):
        from ..plan_eval import load_toml_state
        state = load_toml_state(source)
        return state.get("bench", state.get("benchmark"))
    bench = resolved.get("bench")
    if not isinstance(bench, dict):
        return bench
    table = {k: v for k, v in bench.items() if k not in resolved.get("bench_implied", [])}
    if resolved.get("bench_phased") is not None:
        table["phased"] = resolved["bench_phased"]
    if resolved.get("bench_timed") is False:
        table["timed"] = False
    if "samples" in table:
        table["launch_times"] = table.pop("samples")
    return table


def state_from_resolved(resolved: dict, sub: dict, *, data_h5=None):
    """A python plan's last good evaluation -> ``(declarative state, needs_data)``.

    Recipes stay recipes; a materialized buffer references ``data_h5`` when supplied, else the
    conventional ``<stem>.data.h5``. The converting caller supplies its immutable snapshot name.
    """
    args, expected, buffers, needs_data = _state_args(resolved, sub, data_h5=data_h5)
    rows = [a for a in resolved.get("args") or [] if isinstance(a, dict)]
    state = {}
    if buffers:
        state["buffers"] = buffers
    state.update({k: resolved[k] for k in ("grid", "block") if resolved.get(k) is not None})
    if "multi_gpu" in resolved:
        state["multi_gpu"] = resolved["multi_gpu"]
    if resolved.get("gpu_count", 1) != 1 or resolved.get("gpu_count_explicit"):
        state["gpu_count"] = resolved["gpu_count"]
    if "h5_every_gpu" in resolved:
        state["h5_every_gpu"] = resolved["h5_every_gpu"]
    if isinstance(resolved.get("exec"), dict):
        state["exec"] = dict(resolved["exec"])
    if resolved.get("outputs"):
        state["outputs"] = list(resolved["outputs"])
    if resolved.get("shmem") is not None:
        state["smem"] = resolved["shmem"]
    if resolved.get("dims"):
        state["dims"] = resolved["dims"]
    if isinstance(resolved.get("packs"), dict) and resolved["packs"]:
        state["packs"] = {str(g): {"bytes": int((e or {}).get("bytes") or 0)}
                          for g, e in resolved["packs"].items()}
    places = {str(a.get("name")): a["place"] for a in rows
              if isinstance(a.get("place"), str) and a["place"] and a.get("name")}
    if places:
        state["places"] = places
    probes = [str(a["name"]) for a in rows if a.get("probe") is True and a.get("name")]
    if probes:
        state["probes"] = probes
    ktime_compare = {a["name"]: a["ktime_compare"] for a in rows if "ktime_compare" in a}
    if ktime_compare:
        state["ktime_compare"] = ktime_compare
    if resolved.get("gpu_type"):
        state["gpu"] = resolved["gpu_type"]
    if resolved.get("allowed_arches"):
        state["allowed_arches"] = list(resolved["allowed_arches"])
    state.update({k: resolved[k] for k in ("atol", "rtol") if resolved.get(k) is not None})
    bench = bench_table_of(resolved)
    state["bench"] = False if bench is None else bench
    tr = resolved.get("trace")
    if isinstance(tr, dict):
        # a set of warps (warp_select.py) as the plan wrote it, else the one warp
        state["trace"] = ({"warps": tr["warps"]} if tr.get("warps") is not None
                          else {"warp": tr.get("warp", 0)})
    state.update({k: resolved[k] for k in ("readback", "saved", "timeout", "capture")
                  if resolved.get(k) is not None})
    if resolved.get("save_h5") is False:
        state["save_h5"] = False
    if isinstance(resolved.get("cluster"), list):
        state["cluster"] = list(resolved["cluster"])
    for k, v in (resolved.get("launch_attrs") or {}).items():
        # the cluster and L2 launch keys as the plan states them; a window names its parameter
        state[k] = {w: x for w, x in v.items() if w != "index"} if k == "l2_window" else v
    pb = resolved.get("param_bytes")
    if isinstance(pb, dict):
        # each site's offset is stated: an omitted one means the captured offset, which a
        # re-bound pool member does not keep
        tab = {"launch": pb.get("launch"),
               "patches": [{"at": int(r["at"]), "buffer": r["buffer"],
                            "offset": int(r.get("offset") or 0)}
                           for r in pb.get("patches") or []]}
        if pb.get("not_pointer_tables"):
            tab["not_pointer_tables"] = list(pb["not_pointer_tables"])
        state["param_bytes"] = tab
    else:
        state["args"] = args
    state["expected"] = expected
    return state, needs_data


def _shape_of(a: dict) -> dict:
    return {"shape": [int(x) for x in a["shape"]]} if isinstance(a.get("shape"), list) \
        and a["shape"] else {}


def _state_args(resolved: dict, sub: dict, *, data_h5=None):
    """``(args, expected, buffers, needs_data)`` of a declarative state, by parameter name."""
    data_h5 = _data_h5_name(sub) if data_h5 is None else data_h5
    own_h5 = sub["stem"] + ".inputs.h5"
    needs_data = False

    def own_copy(path: str) -> str:
        """The evaluator's own inputs.h5 is the python plan's: the toml plan reads its copy."""
        nonlocal needs_data
        if os.path.basename(path) == own_h5 and os.sep not in path:
            needs_data = True
            return data_h5
        return path
    args, expected, buffers = {}, {}, {}
    for a in resolved.get("args") or []:
        nm = a.get("name")
        if a.get("kind") == "buffer":
            fill = a.get("fill") or {}
            cnt = a.get("count")
            pat = fill.get("pattern")
            if pat == "h5":
                args[nm] = {"h5": own_copy(fill.get("path") or ""), "dataset": fill.get("dataset"),
                            **({"n": int(cnt)} if cnt is not None else {}), **_shape_of(a)}
            elif pat in _SM_MAP_FILLS:
                args[nm] = {"fill": pat}
            elif pat in _page_side.FILLS:
                args[nm] = {"fill": pat,
                            **({"buffer": str(fill["buffer"])}
                               if "buffer" in fill else {})}
            elif pat in RECIPE_WIRE_PATTERNS:
                args[nm] = {"fill": pat, "n": int(cnt or 1),
                            **resolved_recipe_options(fill, seed_default=1), **_shape_of(a)}
                rd = wire_digest(a, a.get("param", nm))
                if rd:
                    # the toml plan cannot recompute the digest (no run()), so it keeps it
                    args[nm].update(_dg.recipe_wire(rd))
            elif pat is not None:
                raise unknown_pattern(pat, repr(nm))
            elif cnt is not None:
                args[nm] = {"fill": "zero", "n": int(cnt)}
            if a.get("elem_override") and not a.get("hidden") and isinstance(args.get(nm), dict):
                # without it the toml plan types the buffer from its pointer, under a digest
                # computed for the retyped bytes
                args[nm]["dtype"] = _SPEC_OF_ELEM.get(a.get("elem"), a.get("elem"))
            if isinstance(a.get("pack"), dict) and a["pack"].get("group") and nm in args:
                args[nm] = {"pack": str(a["pack"]["group"]),
                            "offset": int(a["pack"].get("offset") or 0),
                            **args[nm]}
            ex = a.get("expected")
            if isinstance(ex, dict) and ex.get("dataset"):
                expected[nm] = {"h5": own_copy(ex.get("path") or ""), "dataset": ex["dataset"],
                                # rows judged as sets keep their rule (plan_resolve._set_row)
                                **({"set_row": int(ex["set_row"])} if ex.get("set_row") else {})}
            if a.get("hidden") and nm in args:
                buffers[nm] = {"dtype": _SPEC_OF_ELEM.get(a.get("elem"), a.get("elem")),
                               **args.pop(nm)}
                if "declared_role" in a:
                    buffers[nm]["role"] = a["declared_role"]
        elif a.get("kind") == "tensor_map" and isinstance(a.get("tensor_map"), dict):
            tm = dict(a["tensor_map"])
            args[nm] = {"tensor_map": tm.pop("buffer"), **tm}
        elif a.get("gpu_id") or a.get("num_gpu"):
            args[nm] = {"gpu_id" if a.get("gpu_id") else "num_gpu": True}
        elif a.get("value") is not None:
            args[nm] = a["value"]
    return args, expected, buffers, needs_data


# The worker's refusal of a recipe whose bytes hash to another digest than the caller recorded
# (kerneltools.seed_patterns.expand); older workers quote 12 hex digits, newer 16.
_FILL_MISMATCH_RE = re.compile(
    r"expanded pattern .*?the caller expected ([0-9a-fA-F]{8,64})", re.S)


def _resolved_files(d: str, prefix: str, label: str) -> list:
    if not os.path.isdir(d) or os.path.islink(d):
        return []
    tail = len(".resolved.json")
    return [(os.path.join(d, f), label + f[len(prefix):-tail])
            for f in sorted(os.listdir(d))
            if f.startswith(prefix) and f.endswith(".resolved.json")]


def _plan_files_of_body(cfg: _OpConfig, body: dict) -> list:
    """``[(path, label)]`` of the resolved plans a GPU verb's request can have launched under."""
    plan = body.get("plan")
    if plan is False:
        return []
    refs = []
    if isinstance(body.get("id"), str):
        tid = body.get("target")
        refs.append((body["id"], tid if isinstance(tid, str) else None))
    if isinstance(plan, dict):
        refs.append((plan.get("project"), plan.get("target")))
    out = []
    name = body.get("name")
    if isinstance(name, str) and name and os.sep not in name and not name.startswith("."):
        from .plan_names import plan_owner
        name = plan_owner(cfg, name)          # a reference twin launches with its kernel's plans
        out += _resolved_files(os.path.join(cfg.workdir, name, "plans"), "", f"{name} · ")
        if not isinstance(plan, dict):
            from .project2_store import artifact_project_of
            prov = artifact_project_of(cfg, name)
            if prov is not None:
                refs.append((prov[0], prov[1]))
    from .project_ops import _ID_RE
    for pid, tid in refs:
        if not (isinstance(pid, str) and _ID_RE.match(pid)) or not (
                tid is None or (isinstance(tid, str) and _ID_RE.match(tid))):
            continue
        base = os.path.join(cfg.data_dir, "projects", pid + ".plans")
        if not os.path.isdir(base) or os.path.islink(base):
            continue
        if tid is None:
            # flat <tid>__<stem> files of every target; the label splits at the first "__"
            out += [(path, f"{pid} · " + " · ".join(label.split("__", 1)))
                    for path, label in _resolved_files(base, "", "")]
            tids = sorted(t for t in os.listdir(base) if os.path.isdir(os.path.join(base, t)))
        else:
            out += _resolved_files(base, tid + "__", f"{pid} · {tid} · ")
            tids = [tid]
        for t in tids:
            out += _resolved_files(os.path.join(base, t), "", f"{pid} · {t} · ")
    first: dict = {}             # a path found twice keeps its first label
    for path, label in out:
        first.setdefault(path, label)
    return list(first.items())


# builds whose reply carries tutorial_bundle.plan_note's warning, besides the GPU ops; the plan
# op adds it itself, for the subject it resolved
_PLAN_NOTE_OPS = frozenset({"recompile", "recompile_upgrade"})


def add_plan_note(cfg: _OpConfig, name: str, plan_path, payload, source=None) -> None:
    """Add tutorial_bundle.plan_note's warning about ``name``'s plan file ``plan_path`` to
    ``payload``'s ``warnings``, once. Advisory."""
    from ..tutorial_bundle import plan_note
    if not isinstance(payload, dict) or not isinstance(payload.get("warnings", []), list):
        return
    note = plan_note(cfg, name, plan_path, source)
    if note and note not in payload.get("warnings", []):
        payload.setdefault("warnings", []).append(note)


def annotate_plan_note(cfg: _OpConfig, op: str, body, payload) -> None:
    """Add tutorial_bundle.plan_note's warning to the reply of a build or a GPU op on a lesson's
    kernel or its twin, refusals included, about the plan file the op reads
    (plan_lookup.locate). Advisory."""
    from ..tutorial_bundle import shipped_plan_stems
    from .gpu_ops import gpu_use
    if not isinstance(payload, dict) or not isinstance(body, dict) \
            or (op not in _PLAN_NOTE_OPS and not gpu_use(op, body)):
        return
    name = body.get("name")
    if isinstance(name, str) and name.endswith(".json"):
        name = name[:-len(".json")]           # as the plan op reads an artifact's file name
    stems = shipped_plan_stems(name)
    if not stems or any(body.get(k) is not None for k in ("id", "project", "program")):
        return
    from .plan_lookup import locate
    from .run.resolve import normalize_plan_ref
    ref, refusal = normalize_plan_ref(body.get("plan"))
    if refusal is not None or ref is False:
        return
    from .plan_names import plan_owner
    # a reference twin launches with its kernel's plans (plan_owner), which locate finds
    own = os.path.normpath(os.path.join(cfg.workdir, plan_owner(cfg, name), "plans"))
    # a build's reply is about the source it posted: a phased build answers before it
    # rewrites the artifact
    src = body.get("source") if op == "recompile" and body.get("files") is None else None
    fn = body.get("function")
    for f in [fn.strip()] if isinstance(fn, str) and fn.strip() else stems:
        loc, _refusal = locate(cfg, name, f, ref)
        if loc and loc.get("path") and os.path.normpath(loc["dir"]) == own:
            add_plan_note(cfg, name, loc["path"], payload, src)


def annotate_fill_mismatch(cfg: _OpConfig, body: dict, payload) -> None:
    """Name the fill behind the worker's refusal of a plan fill's digest, and how to fix it.

    Called on every op reply. Only a fill the rules-1 change explains or may explain gets
    ``plan_fill_mismatch`` and a hint naming ``salt = <index>``; otherwise the worker's words stand.
    """
    if not isinstance(payload, dict) or payload.get("ok") is not False \
            or not isinstance(body, dict):
        return
    text = str(payload.get("error") or "")
    if isinstance(payload.get("detail"), (dict, list, str)):
        text += " " + json.dumps(payload["detail"], default=str)
    m = _FILL_MISMATCH_RE.search(text)
    if m is None:
        return
    prefix = m.group(1).lower()
    rows, rules, labels = [], {}, []
    for path, label in _plan_files_of_body(cfg, body):
        doc, _why = _read_json(path)
        if not isinstance(doc, dict) or doc.get("fill_rules") is not None:
            continue
        risky = {pi: name for name, pi in rules_at_risk_rows(doc)}
        hits = []
        for a in doc.get("args") or []:
            if not isinstance(a, dict):
                continue
            try:
                pi = int(a.get("param"))
            except (TypeError, ValueError):
                continue
            rd = _row_digest(a)
            sha = _dg.parse(rd)[1] if rd else ""
            if sha.startswith(prefix) and pi in risky and (risky[pi], pi) not in rows + hits:
                hits.append((risky[pi], pi))
        checked = _checked_rules(doc, hits)
        for row in hits:
            rule = checked.get(row[1])
            if rule in ("new", "neither"):
                continue                # the rule change does not explain it
            rows.append(row)
            # two plans' fills at one index that check apart: say "may"
            rules[row[1]] = rule if rules.get(row[1], rule) == rule else None
            labels.append(label)
    if not rows:
        return
    old = [r for r in rows if rules[r[1]] == "old"]
    maybe = [r for r in rows if rules[r[1]] is None]
    why = []
    if old:
        why.append(f"the plan's evaluation recorded the bytes of "
                   f"{_names(old)} under the fill rules before {RULES_2_DATE}"
                   " (salted by the parameter index); the worker draws them "
                   "with salt 0 today")
    if maybe:
        why.append(f"the worker draws other bytes for {_names(maybe)} than "
                   "the plan's evaluation recorded; the evaluation has no "
                   f"fill-rules stamp, so it may predate the fill rules of "
                   f"{RULES_2_DATE}, which salted "
                   + ("it" if len(maybe) == 1 else "them")
                   + " by the parameter index (the digest was not checked "
                     "here)")
    fixes = salt_fixes(rows, rules)
    payload["plan_fill_mismatch"] = {
        "plans": sorted(set(labels)),
        "fills": _risk_fills(rows, rules),
        "why": "; ".join(why),
        "fixes": fixes}
    # first: the boundary's own hint for a failed run does not describe this refusal
    words = "Fix: " + "; ".join(fixes)
    payload["hint"] = (words + " — " + str(payload["hint"]) if payload.get("hint") else words)
