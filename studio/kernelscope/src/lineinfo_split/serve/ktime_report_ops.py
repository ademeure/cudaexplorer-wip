"""POST /api/ktime_report: an agent's digest of a stored ktime run, the report
``lineinfo-split ktime-report`` prints (ktime_digest.py). The run is found and
cached exactly as ``/api/ktime_get`` does, and the reply carries no warps, so it
stays a few KB. ``warp_table`` / ``by_sm`` answer per warp or SM instead
(ktime_warps.py): ``"all@OFFSET"`` pages, ``warp_cols: "wait"`` shows waits and
``warp_long`` adds one row per kept loop firing. ``group_by`` adds each top point's waits per
warp lane, SM, die side or cluster rank, or each mark's steps (ktime_groups.py).
"""
from __future__ import annotations

import sqlite3
import time
from typing import Optional, Tuple

from .. import captures, ktime_db, ktime_groups, ktime_sides, stages
from .. import ktime_digest as digest
from .. import ktime_warps
from ..ktime_activity import clock_ghz
from ..ktime_lens import with_schedule_label
from .validate import _OpConfig, _ms, refuse, unknown_keys
from .ktime_get_ops import _op_ktime_get
from .run import req400

__all__ = ["_op_ktime_report", "KTIME_REPORT_KEYS", "FORMATS"]

KTIME_REPORT_KEYS = frozenset({"run_id", "name", "function", "patch_id", "buckets", "top",
                               "by", "exit_block", "cap_warps", "format", "bytes",
                               "roof_gbs", "warp_table", "warp_cols", "warp_points",
                               "by_sm", "warp_long", "sm", "load_window", "load_warp",
                               "load_timing", "group_by"})
# the reply carries text, JSON, or both (the default)
FORMATS = ("both", "text", "json")
Reply = Tuple[int, dict]


def _group_expr(cfg: _OpConfig, got: dict, by: str) -> Tuple[Optional[str], Optional[Reply]]:
    """``(SQL of a warp's group value, refusal)`` for ``group_by`` ``by`` over the stored run
    ``got`` (ktime_get's in-process reply); ``mark`` groups steps, not warps, so it has none."""
    doc = got["ktime"]
    if by in ("warp_in_cta", "sm"):
        return f"w.{by}", None
    if by == "die":
        # the lens holds sides only when the chip's map was found and describes this capture
        raw = None
        why = got["summary"].get("sides_why") or "no side split is known for this run"
        if isinstance(got["summary"].get("sides"), dict):
            raw, _uuid, why = ktime_sides.side_map(cfg.data_dir, doc)
        if raw is None:
            return None, refuse(400, "ktime-report", "no_side_map",
                                f"group_by \"die\" needs the measured sm_side map of the chip "
                                f"this run ran on, and there is none: {why}",
                                hint="group_by \"sm\" groups the same waits by SM")
        return ktime_groups.die_sql(raw), None
    if by == "cluster_rank":
        grid, dims = ktime_groups.launch_grid(doc), ktime_groups.cluster_dims(doc)
        if grid is None or dims is None:
            missing = "launch grid" if grid is None else "cluster dims"
            return None, refuse(400, "ktime-report", "no_cluster_dims",
                                f"group_by \"cluster_rank\" needs the launch's grid and cluster "
                                f"dims, and this run records no {missing}: the cluster dims "
                                "are known only when the plan set them (launch.cluster) or the "
                                "serve wrote them into the cubin (cluster_injected), not when "
                                "the cubin declares its own",
                                hint="group_by \"sm\" or \"warp_in_cta\" needs no cluster dims")
        return ktime_groups.cluster_rank_sql(grid, dims), None
    return None, None


def _group_waits(cfg: _OpConfig, got: dict, by: str, top: int
                 ) -> Tuple[Optional[dict], Optional[Reply]]:
    """``(groups, refusal)``: ktime_groups over the run's database, built on first use as
    ktime_query builds it."""
    expr, refusal = _group_expr(cfg, got, by)
    if refusal is not None:
        return None, refusal
    doc = got["ktime"]
    try:
        path = captures.payload_path(cfg.data_dir, got["ktime_file"])
        with stages.span("ktime_db"):
            db, _built = ktime_db.ensure(path, lambda: doc, run_id=got.get("run_id"))
        with stages.span("ktime_groups"):
            return ktime_groups.group_waits(db, by, top, clock_ghz(doc), expr), None
    except (OSError, ValueError, sqlite3.Error) as e:
        return None, refuse(500, "ktime-report", "db_query",
                            f"cannot read the run's database for group_by {by!r}: {e}")


def _op_ktime_report(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """An agent's digest of a stored ktime run: the lens, the per-point table, the median warp timeline, warps alive and in each wait over time, and the occupancy accounting (kernelscope/ktime_report@1, as text and JSON). Hermetic."""
    err = unknown_keys(body, KTIME_REPORT_KEYS, "ktime_report")
    if err is not None:
        return err
    t_op = time.monotonic()
    fmt = body.get("format", "both")
    if fmt not in FORMATS:
        return req400(f"'format' must be one of {list(FORMATS)}: text (what "
                       "lineinfo-split ktime-report prints), json "
                       "(kernelscope/ktime_report@1) or both")
    exit_block = body.get("exit_block", False)
    if not isinstance(exit_block, bool):
        return req400("'exit_block' must be true or false (true keeps each warp alive "
                       "through its exit store block in the population)")
    group_by = body.get("group_by")
    if group_by is not None and group_by not in ktime_groups.GROUP_BY:
        return req400(f"'group_by' must be one of {list(ktime_groups.GROUP_BY)}: each top "
                       "point's waits per warp_in_cta, SM, die side or cluster rank, or each "
                       "mark's steps to the next mark")
    warps = None
    ignored: list = []
    try:
        wt = body.get("warp_table")
        by_sm = body.get("by_sm")
        by_sm = False if by_sm is None else by_sm
        if wt is not None and not isinstance(wt, (bool, str)):
            raise ValueError("'warp_table' must be true or a selector string: "
                             + ktime_warps._SEL_HELP)
        if wt not in (None, False) or by_sm is not False:
            warps = ktime_warps.validate_options(wt, body.get("warp_cols"),
                                                 body.get("warp_points"), by_sm,
                                                 long=body.get("warp_long"))
            # report-only knobs are ignored for the warp table and the
            # reply says so; view keys (sm, load_*) still refuse, since sm reads
            # like a warp selector
            ignored = [k for k in ktime_warps.REPORT_ONLY if body.get(k) is not None]
            extra = [k for k in (*digest.VIEW_KEYS, "group_by") if body.get(k) is not None]
            if extra:
                raise ValueError(f"{extra} shape the report, which warp_table / by_sm "
                                 "replace: send them without warp_table / by_sm (the "
                                 "table selects an SM by warp_table: \"sm:3\")")
        elif (body.get("warp_cols") is not None or body.get("warp_points") is not None
              or body.get("warp_long") not in (None, False)):
            raise ValueError("'warp_cols', 'warp_points' and 'warp_long' shape the warp table: "
                             "add 'warp_table'")
        opts = {} if warps is not None else digest.validate_options(
            body.get("buckets"), body.get("top"), body.get("by"),
            body.get("cap_warps"), body.get("bytes"),
            body.get("roof_gbs"), body.get("sm"),
            body.get("load_window"), body.get("load_warp"),
            body.get("load_timing"))
    except ValueError as e:
        return req400(str(e))
    # the stored run, found, refused and cached exactly as /api/ktime_get does
    code, got = _op_ktime_get(cfg, {k: body[k] for k in ("run_id", "name", "function",
                                                          "patch_id") if k in body},
                              in_process=True)
    # a refusal, or a failed run's record (rf_…), which has no document to digest: ktime_get's
    # answer is the reply
    if code != 200 or not isinstance(got, dict) or not got.get("ok") or "ktime" not in got:
        return code, got
    groups = None
    if group_by is not None:
        stages.progress("digest", f"the waits by {group_by}")
        groups, refusal = _group_waits(cfg, got, group_by, opts["top"])
        if refusal is not None:
            stages.phase_end()
            return refusal
    stages.progress("digest", "the warp table" if warps is not None else "the report")
    with stages.span("ktime_report"):
        if warps is not None:
            try:
                rep = ktime_warps.build(got["ktime"], **warps)
            except ValueError as e:
                stages.phase_end()
                return req400(str(e))
        else:
            try:
                from .. import ktime_pred
                lst, why = ktime_pred.listing_of(cfg, got["ktime"])
                rep = digest.build(got["ktime"], lens=got["summary"], include_exit=exit_block,
                                   pred_listing=lst if lst is not None else why, **opts)
            except ValueError as e:         # an SM the capture never timed
                stages.phase_end()
                return req400(str(e))
    stages.phase_end()
    # a run measured on a changed kernel or an unverified build leads with its label, ahead
    # of ok, as ktime_get's reply does; the text's first line and the report's first key say it too
    out = with_schedule_label(got["ktime"], {
        "ok": True, "stage": "ktime-report",
        **{k: got.get(k) for k in ("name", "function", "run_id", "patch_id",
                                   "stack_version", "gpu_type", "execution", "launch", "created_at")}})
    if ignored:
        out["note"] = (f"ignored {ignored}: they shape the report, which warp_table / "
                       "by_sm replaces")
    if groups is not None and not groups["clock_ghz"]:
        out["groups_why"] = ("this run records no measured SM clock (summary.clock_ghz), so its "
                             "groups are in cycles only")
    if fmt in ("both", "text"):
        out["text"] = ktime_warps.render(rep) if warps is not None else digest.render(rep)
        if groups is not None:
            out["text"] = out["text"].rstrip("\n") + "\n\n" + "\n".join(
                ktime_groups.render_groups(groups)) + "\n"
    if fmt in ("both", "json"):
        out["report"] = rep
        if groups is not None:
            out["groups"] = groups
    out["elapsed_ms"] = _ms(t_op)
    return 200, out
