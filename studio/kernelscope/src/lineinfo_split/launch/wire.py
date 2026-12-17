"""A resolved plan's wire form: the request-shaped layer (``args``, ``input``, ``tol``, the launch
and the rest) that the run's resolvers read, for the serve's ops and the plan reader alike."""
from __future__ import annotations

import contextlib
import os
from typing import Optional

from rsi_core import digest as _dg

from .. import page_side as _page_side
from ..plan_eval import (
    _FILL_TUNING_KEYS, _QUANT_FILL_KEYS, _QUANT_FILLS, _RANDN_FILL_KEYS, _RECIPE_FILLS,
    _SEEDED_FILLS, _VALUE_FILLS, SM_MAP_FILLS as _SM_MAP_FILLS, bench_wire, split_bench)
from ..seed_policy import MIX_DEFAULT_FILLS


# A bare <stem>.toml is the main plan (serve/plan_names.py names the others).
MAIN_PLAN = "main"


# Derived from the evaluator's table so the two cannot drift. A pattern outside this set raises:
# silently dropping it ran the buffer on zeros.
RECIPE_WIRE_PATTERNS = frozenset(_RECIPE_FILLS.values())


def unknown_pattern(pat, where: str) -> ValueError:
    return ValueError(f"resolved plan: unknown fill pattern {pat!r} on {where} — regenerate the "
                      f"plan (known: {sorted(RECIPE_WIRE_PATTERNS)}, 'h5', {list(_SM_MAP_FILLS)} and "
                      f"{list(_page_side.FILLS)})")


def wire_digest(a: dict, pi) -> Optional[str]:
    """A row's recorded fill digest for a path that sends it on: a malformed one refuses."""
    try:
        return _dg.row_digest(a)
    except ValueError as e:
        raise ValueError(f"resolved plan: arg {pi} "
                         f"({a.get('name', '?')}): its recorded fill digest is "
                         f"not usable ({e}) — re-evaluate the plan") from None


# What `fast = true` meant on randn/randbytes before fill rules 3 (tests pin it to
# seed_patterns.FAST_TILE_BYTES).
RULES_2_FAST_TILE_BYTES = 64 << 10


def _plan_h5_path(plan_dir: str, path: str) -> str:
    """The evaluator's own h5 (a bare name in the plan dir) or a pass-through path the run confines."""
    from .roots import CONVERSION_DATA, pinned_h5_path
    if (pinned := pinned_h5_path(plan_dir, path)) is not None:
        return pinned
    if not path or os.path.isabs(path):
        return path
    own = os.path.join(plan_dir, path)
    # lexists, not exists: the run's resolver confines a link before testing its target, so a link
    # out of the roots refuses the same way whether its target exists or not. A conversion's saved data file
    # is its plan's own even once the workspace rules removed it, so the run says so (roots.gone_words).
    if os.sep not in path and (os.path.lexists(own) or CONVERSION_DATA.fullmatch(path)):
        return own
    return path


def plan_ident(resolved: Optional[dict], plan_name: Optional[str] = None,
               subject: Optional[dict] = None) -> Optional[dict]:
    """``{name, hash8, shape[, project, target]}``: which plan ran; None without an evaluation hash."""
    if not isinstance(resolved, dict) or not resolved.get("hash"):
        return None
    out = {"name": plan_name or MAIN_PLAN,
           "hash8": str(resolved["hash"])[:8],
           "shape": resolved.get("shape_name") or None}
    if isinstance(subject, dict) and subject.get("project"):
        out["project"] = subject["project"]
        out["target"] = subject.get("target")
    return out


def resolved_recipe_options(fill, *, seed_default=None):
    """Ordered byte-affecting options of a resolved recipe; no H5 ownership."""
    pat = fill["pattern"]
    out = {}
    if pat in _SEEDED_FILLS and ("seed" in fill or seed_default is not None):
        out["seed"] = int(fill.get("seed", seed_default))
    if "salt" in fill:
        out["salt"] = fill["salt"]
    if pat in _VALUE_FILLS:
        out["value"] = fill.get("value", 0)
    if pat in _QUANT_FILLS:
        for key in _QUANT_FILL_KEYS:
            if key in fill:
                out[key] = fill[key]
    if pat == "randn":
        for key in _RANDN_FILL_KEYS:
            if fill.get(key) is not None:
                out[key] = fill[key]
    for key in _FILL_TUNING_KEYS:
        if fill.get(key) is not None:
            out[key] = fill[key]
    if pat in MIX_DEFAULT_FILLS:
        # Rules <=2 defaulted to full fill; true meant the 64 KiB tile.
        if "fast" not in out:
            out["fast"] = False
        elif out["fast"] is True:
            out["fast"] = RULES_2_FAST_TILE_BYTES
    return out


def declared_points(resolved: dict) -> int:
    """How many points one ``sweep`` call of this plan times: its ``[sweep]`` points, else every shape
    (serve/sweep_ops.py). A timed run of a plan with two or more says so (serve/run/prepare.py
    sweep_note, docs/SLOW_PLANS.md §4)."""
    sweep = resolved.get("sweep")
    if isinstance(sweep, dict) and isinstance(sweep.get("points"), list):
        return len(sweep["points"])
    return len(resolved.get("shapes") or [])


def wire_from_resolved(resolved: dict, plan_dir: str,
                       plan_name: Optional[str] = None,
                       subject: Optional[dict] = None) -> dict:
    """A resolved plan -> the request-shaped plan layer, absent keys omitted.

    ``args``/``input`` use the /api/sassrun index-keyed wire grammar so the run's resolvers need
    no new reader; ``tol``, ``shape`` and the rest are read off the plan layer directly.
    """
    out = {}
    if resolved.get("hash"):
        out["plan_id"] = {"hash": str(resolved["hash"])[:16],
                          "dir": plan_dir,
                          **plan_ident(resolved, plan_name, subject)}
    out.update(_wire_launch(resolved))
    if (points := declared_points(resolved)) >= 2:
        out["sweep_points"] = points
    args, per, expected, tol, shape = {}, {}, {}, {}, {}
    pack, place, ktime_compare = {}, {}, {}
    hidden, tmaps, probes = [], {}, []
    for a in resolved.get("args") or []:
        pi = str(a.get("param"))
        if a.get("kind") == "buffer" and a.get("hidden"):
            # a [buffers] row: the run appends it past the signature at exactly this index
            hidden.append({"param": int(a["param"]), "name": str(a["name"]),
                           "elem": a.get("elem"), "role": a.get("role"),
                           "count": a.get("count")})
            if "declared_role" in a:
                hidden[-1]["declared_role"] = a["declared_role"]
        if a.get("kind") == "tensor_map" and isinstance(a.get("tensor_map"), dict):
            # The name rides along: a kernel whose signature changed under a fresh-looking plan
            # must refuse rather than bind this map to another parameter.
            tmaps[pi] = {"name": str(a.get("name")),
                         "map": dict(a["tensor_map"])}
            continue
        if a.get("kind") == "buffer":
            if "ktime_compare" in a:
                ktime_compare[pi] = a["ktime_compare"]
            ent = {k: int(a[k]) for k in ("count", "read_back") if a.get(k) is not None}
            if a.get("elem_override") and not a.get("hidden"):
                ent["elem"] = str(a["elem"])
            if ent:
                args[pi] = ent
            fill = _wire_fill(a, pi, plan_dir)
            if fill is not None:
                per[pi] = fill
            if isinstance(a.get("tol"), dict):
                tol[pi] = {"atol": a["tol"].get("atol", resolved.get("atol")),
                           "rtol": a["tol"].get("rtol", resolved.get("rtol"))}
            elif (a.get("expected") is not None or a.get("role") == "output") \
                    and (resolved.get("atol") is not None
                         or resolved.get("rtol") is not None):
                # an older resolved plan has no per-row tol; without this the run falls back to 1e-5
                tol[pi] = {"atol": resolved.get("atol"),
                           "rtol": resolved.get("rtol")}
            if isinstance(a.get("shape"), list) and a["shape"]:
                shape[pi] = [int(x) for x in a["shape"]]
            if a.get("probe") is True and a.get("name"):
                # by name, so a rebuild that moves parameters cannot make another buffer the probe
                probes.append(str(a["name"]))
            if isinstance(a.get("place"), str) and a["place"]:
                place[pi] = a["place"]
            if isinstance(a.get("pack"), dict) and a["pack"].get("group"):
                # run.py re-validates it against the final counts (apply_plan_pack)
                pack[pi] = {"group": str(a["pack"]["group"]),
                            "offset": int(a["pack"].get("offset") or 0)}
            ex = a.get("expected")
            if isinstance(ex, dict) and ex.get("dataset"):
                path = _plan_h5_path(plan_dir, ex.get("path") or "")
                expected[pi] = {"path": path, "dataset": ex["dataset"],
                                "atol": ex.get("atol", resolved.get("atol")),
                                "rtol": ex.get("rtol", resolved.get("rtol")),
                                # rows judged as sets (launch/layers.py load_expected)
                                **({"set_row": ex["set_row"]} if ex.get("set_row") else {})}
        elif a.get("kind") == "scalar" and a.get("value") is not None:
            args[pi] = ({"gpu_id": True} if a.get("gpu_id") else
                        {"num_gpu": True} if a.get("num_gpu") else {"value": a["value"]})
    sig = _plan_signature(resolved)
    if sig is not None:
        out["signature"] = sig       # checked by run.plan_signature_check
    for key, val in (("args", args), ("input", per and {"per_buffer": per}),
                     ("expected", expected), ("tol", tol),
                     ("ktime_compare", ktime_compare), ("shape", shape),
                     ("pack", pack), ("place", place), ("probes", probes)):
        if val:
            out[key] = val
    if isinstance(resolved.get("outputs"), list) and resolved["outputs"]:
        # role override by name; both compare sides get these roles
        out["outputs"] = [str(n) for n in resolved["outputs"]]
    if hidden:
        out["buffers"] = sorted(hidden, key=lambda r: r["param"])
    if tmaps:
        out["tensor_maps"] = tmaps
    if isinstance(resolved.get("packs"), dict) and resolved["packs"]:
        out["packs"] = {str(g): {"bytes": int((e or {}).get("bytes") or 0)}
                        for g, e in resolved["packs"].items()}
    if resolved.get("bench"):
        out["bench"] = resolved["bench"]
        # what the plan check added to the plan's table, which phased_timing "off" takes out, and a
        # mixed table's Power phases (plan_eval.split_bench), which "plan" runs: wire_bench reads both
        # and the table's timed = false, which leaves the bench out of a plain run (serve/run/resolve.py)
        for key in ("bench_implied", "bench_phased", "bench_timed"):
            if resolved.get(key) is not None:
                out[key] = resolved[key]
        # Evaluations made before Power phases were separated carry them inside the wired bench.
        # Normalize only launch settings; the evaluation's inputs and reference bytes stay frozen.
        bench, phased = split_bench(out["bench"])
        if phased is not None:
            bench = {k: v for k, v in bench.items() if k not in out.get("bench_implied", [])}
            out["bench"] = bench_wire(bench)
            out["bench_phased"] = phased
            out.pop("bench_implied", None)
    tr = resolved.get("trace")
    if isinstance(tr, dict) and tr.get("warp") is not None:
        out["warp"] = tr["warp"]
    if isinstance(tr, dict) and tr.get("warps") is not None:
        out["warps"] = tr["warps"]             # a set of warps (warp_select.py), as the plan wrote it
    out.update({k: resolved[k] for k in ("readback", "saved", "capture", "timeout")
                if resolved.get(k) is not None})
    if "multi_gpu" in resolved:
        out["multi_gpu"] = resolved["multi_gpu"]
    if resolved.get("gpu_count", 1) != 1 or resolved.get("gpu_count_explicit"):
        out["gpu_count"] = resolved["gpu_count"]
    if resolved.get("h5_every_gpu_on"):
        # only when it acts: the run then saves every GPU's copy of each buffer
        out["h5_every_gpu"] = True
    if resolved.get("cooperative"):
        # only when true: a plan that says nothing must leave the run item without the key
        out["cooperative"] = True
    if isinstance(resolved.get("exec"), dict):
        # [exec]: the run item's exec_side, and the result must echo it (mcp_result.check_exec_echo)
        out["exec"] = dict(resolved["exec"])
    if isinstance(resolved.get("param_bytes"), dict):
        out["param_bytes"] = dict(resolved["param_bytes"])
    if isinstance(resolved.get("cluster"), list):
        out["cluster"] = [int(x) for x in resolved["cluster"]]
    if isinstance(resolved.get("launch_attrs"), dict) and resolved["launch_attrs"]:
        # the cluster and L2 launch keys (launch_attrs.py); only when the plan has them
        out["launch_attrs"] = dict(resolved["launch_attrs"])
    if isinstance(resolved.get("allowed_arches"), list) and resolved["allowed_arches"]:
        out["allowed_arches"] = [str(a) for a in resolved["allowed_arches"]]
    if isinstance(resolved.get("ref"), str):
        # the run's default ref, and its ref_launch with any dims expression evaluated as the plan's own
        out["ref"] = resolved["ref"]
        if isinstance(resolved.get("ref_launch"), dict):
            rl = _wire_launch(dict(resolved["ref_launch"], dims=resolved.get("dims")))
            out["ref_launch"] = {k: rl[k] for k in ("grid", "block", "shmem") if k in rl}
    return out


def _wire_launch(resolved: dict) -> dict:
    """``grid``, ``block``, ``dims``, ``gpu_type`` and ``shmem`` of the plan layer.

    Expressions resolve through the plan's dims so every op sees ints. A symbolic grid ("num_sms"
    in dim X) stays symbolic: the run resolves it against the target GPU. A value that does not
    resolve passes as written, and the op refuses it in words.
    """
    from .. import abi, gridsym
    try:
        dims_res = abi.resolve_dims(resolved.get("dims") or {})
    except abi.DimError:
        dims_res = {}

    def geom(v, key):
        if key == "grid":
            try:
                mult, rest = gridsym.split(v)
            except gridsym.GridSymbolError:
                return v
            if mult is not None:
                return [gridsym.wire(mult), int(rest[0]), int(rest[1])]
        if not isinstance(v, str):
            return v
        vals = abi.eval_dim_csv(v, dims_res)
        return vals + [1] * (3 - len(vals)) if 1 <= len(vals) <= 3 else v
    out = {}
    for k in ("grid", "block"):
        if resolved.get(k) is not None:
            try:
                out[k] = geom(resolved[k], k)
            except abi.DimError:
                out[k] = resolved[k]
    out.update({k: resolved[k] for k in ("dims", "gpu_type") if resolved.get(k) is not None})
    if resolved.get("shmem") is not None:
        sm = resolved["shmem"]
        if isinstance(sm, str):
            with contextlib.suppress(abi.DimError):
                sm = int(abi.eval_dim(sm, dims_res))
        out["shmem"] = sm
    return out


def _wire_fill(a: dict, pi: str, plan_dir: str) -> Optional[dict]:
    """A buffer row's fill as the run's ``input.per_buffer`` entry, or None for none."""
    fill = a.get("fill")
    pat = fill.get("pattern") if isinstance(fill, dict) else None
    if pat is None:
        return None
    if pat == "h5":
        # `exact`: the evaluation sized the buffer to this point, so the run refuses a dataset of
        # another size instead of zero-padding it (docs/PLAN_SWEEPS.md S4)
        return {"pattern": "h5", "path": _plan_h5_path(plan_dir, fill.get("path") or ""),
                "dataset": fill.get("dataset"), "exact": True}
    if pat in _SM_MAP_FILLS:
        return {"pattern": pat}      # chip-specific: resolved where the GPU is known
    if pat in _page_side.FILLS:
        # measured by the worker on the run's own buffers (docs/LAUNCH_PLAN.md §1.6b)
        return {"pattern": pat, **({"buffer": str(fill["buffer"])} if "buffer" in fill else {})}
    if pat not in RECIPE_WIRE_PATTERNS:
        raise unknown_pattern(pat, f"arg {pi}")
    f = {"pattern": pat, **resolved_recipe_options(fill)}
    rd = wire_digest(a, pi)
    if rd:
        # The eval-computed digest: the run dispatches the recipe with it and never re-expands
        # the fill. `count` and a stated `elem` bind it to the buffer it was computed for, so a
        # request that changes either drops the digest.
        f.update(_dg.recipe_wire(rd))
        if a.get("count") is not None:
            f["count"] = int(a["count"])
        if a.get("elem_override") and a.get("elem"):
            f["elem"] = str(a["elem"])
    return f


def _plan_signature(resolved: dict) -> Optional[list]:
    """``[{param, name, kind, elem}]`` the plan was evaluated against; None when there is nothing to check.

    A replayed parameter buffer has no signature to check.
    """
    if resolved.get("param_bytes") is not None or not isinstance(resolved.get("args"), list):
        return None
    rows = []
    for a in resolved["args"]:
        if not isinstance(a, dict) or a.get("hidden"):
            continue
        try:
            pi = int(a.get("param"))
        except (TypeError, ValueError):
            return None
        # a retyped buffer is checked by its pointer's own type
        rows.append({"param": pi, "name": a.get("name"),
                     "kind": a.get("kind"),
                     "elem": a.get("sig_elem") or a.get("elem")})
    rows.sort(key=lambda r: r["param"])
    return rows
