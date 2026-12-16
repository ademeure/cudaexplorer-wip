"""A stored ``kernelscope/ktime@1`` capture as a SQLite database an agent queries
(``kernelscope/ktime_db@1``): every warp, point and kept firing in a few tables, so an agent
asks its own question in SQL and reads a few hundred bytes of TSV back.

The numbers are the report's: rows come from the warp table's extraction
(``ktime_warps._collect``, ``_gaps``, ``_by_sm``, ``_point_cols``) and ktime_activity.py's
Timeline rules (``tests/test_ktime_db.py`` pins each). A direct-log point gets
one ``stamps`` row per kept firing, mark ``log``, ``iter`` only where the log proves it; one
with no kept firing that may have fired is in ``meta.log_unread``, never ``meta.unfired``.

A CTA wave is measured: on its SM a CTA is wave 0 when no earlier CTA had ended by its first
entry, else one more than the latest wave that had.

Queries (:func:`connect`, :func:`query`) open the file read-only under an authorizer allowing
SELECT only, with a time limit and a row cap, plus ``median(x)``, ``pctl(x, q)`` (nearest rank,
the report's p95) and ``us(cycles)``.
"""
from __future__ import annotations

from kerneltools.gpu_catalog import result_gpu_name

import contextlib
import fcntl
import hashlib
import heapq
import json
import math
import os
import re
import signal
import sqlite3
import stat
import subprocess
import sys
import time
import urllib.parse
from array import array
from typing import Any, Dict, List, Optional, Tuple

from rsi_core import io as _rio

from . import ktime_activity as A
from . import ktime_digest as D
from . import ktime_edges as E
from . import ktime_warps as KW

__all__ = ["SCHEMA", "BUILDER", "TABLES", "VIEWS", "ROWS_DEFAULT", "ROWS_MAX",
           "TIMEOUT_DEFAULT_S", "TIMEOUT_MAX_S", "build", "db_path_for", "ensure",
           "is_fresh", "schedule_label_of", "not_rescheduled_of", "connect", "query", "schema_text",
           "render"]

SCHEMA = "kernelscope/ktime_db@1"
#: bump on any table, column or rule change so cached dbs rebuild (7: every point held;
#: 8: those rows and the counts view; 9: the producers' files)
BUILDER = 9
ROWS_DEFAULT, ROWS_MAX = 50, 2000
TIMEOUT_DEFAULT_S, TIMEOUT_MAX_S = 10.0, 120.0
from .ktime_sqlguard import (AGG_MAX_VALUES, CELL_MAX, COLUMNS_MAX,  # noqa: E402,F401
                             SQL_MAX_CHARS, TEXT_MAX_BYTES, VALUE_MAX_BYTES)
from . import ktime_sqlguard as G  # noqa: E402

# One place holds each table's columns, types and meanings; the DDL, `.schema` text and the
# docs table are generated from it.

TABLES: List[Tuple[str, str, str, List[Tuple[str, str, str]]]] = [
    ("meta", "the capture's facts, one per row (SELECT * FROM meta)", "key", [
        ("key", "TEXT", "the fact's name: kernel, capture_mode, grid, clock_ghz, frame, "
                        "exit_block, ..."),
        ("value", "", "its value"),
    ]),
    ("points", "one row per point: what was timed and the report's numbers", "id", [
        ("id", "INTEGER", "point id (the report's per-point table, the warp table's p<id>)"),
        ("kind", "TEXT", "entry, exit, sb_wait, mbar_wait, bar, region, sass_block, mark"),
        ("row", "INTEGER", "SASS row of the timed instruction"),
        ("pc", "TEXT", "its address, 0x..."),
        ("text", "TEXT", "its SASS text"),
        ("classes", "TEXT", "what a wait waits on, comma-joined (global-load, barsync, ...)"),
        ("loop", "TEXT", "loop mode as the capture names it (last, stats, stats-totals, "
                         "immediate, ring); NULL: none"),
        ("shard", "INTEGER", "the launch that measured it (0 = the main one)"),
        ("pair", "INTEGER", "1: two stamps (pre, post: a wait); 0: one stamp (an arrival)"),
        ("wait_const", "INTEGER", "clock cost taken off each wait; NULL: raw spans"),
        ("producer", "TEXT", "the first producer's SASS text (all: table producers)"),
        ("producer_row", "INTEGER", "its SASS row"),
        ("producers", "INTEGER", "how many producers feed the wait"),
        ("n", "INTEGER", "engine: warps with a measured wait (report's per-point table)"),
        ("med", "REAL", "engine: median wait, cycles"),
        ("p95", "INTEGER", "engine: p95 wait"),
        ("max", "INTEGER", "engine: max wait"),
        ("share", "REAL", "engine: median wait / median warp time"),
        ("fired", "INTEGER", "warps whose home stamp fired"),
        ("at", "REAL", "median first stamp from the warp's entry (the report's timeline)"),
        ("col", "INTEGER", "position in the gap chain (one chain per shard); NULL: entry, "
                           "unfired"),
        ("note", "TEXT", "the engine's note on the point"),
    ]),
    ("producers", "every producer of every wait point", "", [
        ("point", "INTEGER", "points.id"),
        ("row", "INTEGER", "producer SASS row"),
        ("pc", "TEXT", "its address"),
        ("line", "INTEGER", "its source line"),
        ("file", "TEXT", "the file of line (a header's when no line of yours calls it); NULL when "
                         "the serve did not place it"),
        ("inlined_file", "TEXT", "the CUDA header the row was inlined from, when line is the "
                                 "line of yours calling it"),
        ("inlined_line", "INTEGER", "that header's line"),
        ("class", "TEXT", "its latency class (vmem, smem, mma, sync, alu, ...)"),
        ("text", "TEXT", "its SASS text"),
    ]),
    ("point_classes", "one row per (wait point, class it waits on)", "", [
        ("point", "INTEGER", "points.id"),
        ("class", "TEXT", "global-load, shared-load, mbarrier, barsync, ..."),
    ]),
    ("loops", "one row per (loop, point inside it)", "", [
        ("loop", "INTEGER", "loop index in the capture"),
        ("header_row", "INTEGER", "SASS row of the loop header"),
        ("header_pc", "TEXT", "its address"),
        ("point", "INTEGER", "points.id of a point in the loop"),
    ]),
    ("warps", "one row per captured warp", "warp", [
        ("warp", "INTEGER", "warp id (global warp index)"),
        ("cta", "", "CTA id (x.y.z text for a 3-D id)"),
        ("warp_in_cta", "INTEGER", "warp index inside its CTA"),
        ("sm", "INTEGER", "SM id"),
        ("smsp", "INTEGER", "SM sub-partition, where recorded"),
        ("shard", "INTEGER", "the launch the warp record came from"),
        ("grp", "TEXT", "early / late / both: a warp group the run chose"),
        ("exit_id", "INTEGER", "which EXIT the warp left by"),
        ("t_entry", "INTEGER", "entry stamp, cycles from the grid's first entry stamp "
                               "(warp table t0)"),
        ("t_exit", "INTEGER", "exit stamp on the same axis (warp table end)"),
        ("cy", "INTEGER", "exit stamp - entry stamp: the warp's life"),
        ("base", "INTEGER", "add to a stamp's c0/c1 to place it on the axis"),
        ("wave", "INTEGER", "its CTA's wave on its SM (ctas.wave)"),
        ("xl", "INTEGER", "exit block lead-in: exit stamp to block start stamp"),
        ("xb", "INTEGER", "exit block slice: block start to end stamp (instrumentation)"),
    ]),
    ("stamps", "one row per kept firing of a point in a warp", "warp, point, fire", [
        ("warp", "INTEGER", "warps.warp"),
        ("point", "INTEGER", "points.id"),
        ("fire", "INTEGER", "kept firing ordinal, oldest first (0 when it fired once)"),
        ("iter", "INTEGER", "the point's firing number in the warp, 0 first (the loop trip if "
                            "it fires every trip)"),
        ("mark", "TEXT", "once | last (a loop's kept last firing) | first (stats: first full "
                         "iteration) | ring | log"),
        ("home", "INTEGER", "1: the firing the Timeline, report and warp table read"),
        ("c0", "INTEGER", "first stamp (pre), cycles from the warp's entry"),
        ("c1", "INTEGER", "last stamp (post; = c0 for one stamp)"),
        ("t", "INTEGER", "c1 on the axis (warps.base + c1)"),
        ("wait", "INTEGER", "post - pre - wait_const, >= 0; NULL: one stamp or wrapped"),
        ("gap", "INTEGER", "home only: the previous gap column's c1 OF ITS LAUNCH (entry "
                           "first) to this c1"),
    ]),
    ("warp_waits", "a warp's waits summed per class, its own launch's (warp table w_<class>)",
     "warp, class", [
        ("warp", "INTEGER", "warps.warp"),
        ("class", "TEXT", "the wait class"),
        ("wait", "INTEGER", "cycles; a point of several classes counts in each; NULL: unknown"),
    ]),
    ("loop_totals", "a loop point's firings and wait over every firing, per warp",
     "warp, point", [
        ("warp", "INTEGER", "warps.warp"),
        ("point", "INTEGER", "points.id"),
        ("n", "INTEGER", "firings the capture counts (warp table p<id>n)"),
        ("wait", "INTEGER", "wait over every firing; NULL unless all were kept (p<id>w)"),
    ]),
    ("ctas", "one row per captured CTA", "cta", [
        ("cta", "", "CTA id"),
        ("sm", "INTEGER", "its SM"),
        ("warps", "INTEGER", "its captured warps"),
        ("t_entry", "INTEGER", "first entry stamp of its warps, on the axis"),
        ("t_exit", "INTEGER", "last exit stamp of its warps"),
        ("cy", "INTEGER", "t_exit - t_entry"),
        ("wave", "INTEGER", "0 when no earlier CTA of its SM had ended by t_entry, else 1 + "
                            "the latest wave that had"),
    ]),
    ("sms", "one row per SM (ktime-report --by-sm)", "sm", [
        ("sm", "INTEGER", "SM id"),
        ("warps", "INTEGER", "warps with an entry and an exit stamp"),
        ("ctas", "INTEGER", "their CTAs"),
        ("t_entry", "INTEGER", "first entry stamp, on the axis"),
        ("t_exit", "INTEGER", "last exit stamp"),
        ("busy", "INTEGER", "% of the grid span with a warp of this SM alive"),
        ("live", "REAL", "mean warps alive over the grid span"),
        ("slow_warp", "INTEGER", "its slowest warp"),
        ("slow_cy", "INTEGER", "that warp's cy"),
    ]),
    ("marks", "every mark, bracket and SASS block the capture timed (the engine's summary)",
     "", [
        ("name", "TEXT", "its name (a SASS block: its label)"),
        ("kind", "TEXT", "mark (an arrival), bracket or sass_block (a span, first to last row)"),
        ("source", "TEXT", "cuda (__mark__), block (.mark/.begin/.end), sass (SASS pane)"),
        ("point", "INTEGER", "points.id that times it (ticks: view mark_ticks); NULL: untimed"),
        ("status", "TEXT", "placed, moved, check, orphan, ... (its anchoring)"),
        ("row", "INTEGER", "SASS row (a span: its first row)"),
        ("last_row", "INTEGER", "a span's last row"),
        ("n", "INTEGER", "warps measured"),
        ("med", "REAL", "median arrival from the warp's entry (mark) or span cycles"),
        ("p5", "INTEGER", "p5"), ("p95", "INTEGER", "p95"),
        ("min", "INTEGER", "min"), ("max", "INTEGER", "max"),
        ("mean", "REAL", "mean (spans)"),
        ("why", "TEXT", "why it is not timed, or the engine's note"),
    ]),
    ("mark_intervals", "cycles between consecutive marks, per warp, by the engine (per "
                       "firing: mark_steps)",
     "", [
        ("from_mark", "TEXT", "marks.name"), ("to_mark", "TEXT", "marks.name"),
        ("n", "INTEGER", "warps that fired both"),
        ("same_launch", "INTEGER", "1: both in one launch (exact); 0: across shards"),
        ("med", "REAL", "median cycles"), ("p5", "INTEGER", "p5"), ("p95", "INTEGER", "p95"),
        ("min", "INTEGER", "min"), ("max", "INTEGER", "max"),
    ]),
    ("mark_edges", "each dependency tag of a timed mark: 'x >edge' produces, 'x <edge' needs",
     "", [
        ("name", "TEXT", "marks.name"), ("edge", "TEXT", "the edge"),
        ("role", "TEXT", "producer (>edge) or consumer (<edge)"),
        ("label", "TEXT", "the name before its tags"),
    ]),
    ("edges", "one row per dependency edge: its marks and firings (iteration = stamps.fire)",
     "edge", [
        ("edge", "TEXT", "the edge"),
        ("producers", "TEXT", "its producer marks, comma-joined (mark_edges: one row each)"),
        ("consumers", "TEXT", "its consumer marks, comma-joined"),
        ("producer_firings", "INTEGER", "producer firings over the warps"),
        ("consumer_firings", "INTEGER", "consumer firings over the warps"),
        ("iters", "INTEGER", "iterations with a producer firing (edge_iters rows)"),
        ("note", "TEXT", "read with care: no producer or consumer, firings per warp differ, ..."),
    ]),
    ("critical_chain", "each iteration's critical chain, a row per segment, earliest first",
     "iter, seg", [
        ("iter", "INTEGER", "the iteration (firing ordinal)"),
        ("seg", "INTEGER", "segment, 0 = the earliest"),
        ("kind", "TEXT", "head (first tagged tick -> producer), stage (go -> producer), delay "
                         "(ready -> entered)"),
        ("edge", "TEXT", "the edge the segment leads to"),
        ("from_mark", "TEXT", "head: the first tagged mark; stage: the consumer; delay: the "
                              "edge's last producer"),
        ("to_mark", "TEXT", "head, stage: the producer; delay: the consumer"),
        ("warp", "INTEGER", "the warp the segment is charged to"),
        ("cta", "", "its CTA"), ("sm", "INTEGER", "its SM"),
        ("t0", "INTEGER", "start, on the axis"), ("t1", "INTEGER", "end, on the axis"),
        ("cycles", "INTEGER", "t1 - t0"),
        ("share", "REAL", "cycles / the chain's span (first tagged tick -> the last go)"),
        ("busy", "TEXT", "delay: the last mark the warp passed between ready and entered"),
    ]),
    ("hang_groups", "a hang capture's warps grouped by where they stopped (meta hang_verdict)",
     "", [
        ("state", "TEXT", "stuck, exited, ..."), ("point", "INTEGER", "points.id"),
        ("pc", "TEXT", "where they stopped"), ("kind", "TEXT", "the point's kind"),
        ("text", "TEXT", "its SASS text"), ("in_wait", "INTEGER", "1: inside the wait"),
        ("warps", "INTEGER", "warps in the group"),
        ("lanes_launched", "INTEGER", "their lanes"), ("lanes_left", "INTEGER", "lanes that exited"),
        ("left_exits", "TEXT", "the EXITs those lanes took, comma-joined"),
    ]),
    ("warnings", "the engine's coded warnings (warnings_coded)", "", [
        ("code", "TEXT", "the warning's code"), ("severity", "TEXT", "informational, ..."),
        ("title", "TEXT", "its one-line title"), ("text", "TEXT", "the full text"),
        ("action", "TEXT", "what to do"), ("rows", "TEXT", "SASS rows it names, comma-joined"),
        ("points", "TEXT", "points it names, comma-joined"),
    ]),
    ("shards", "one row per measurement launch (shard)", "id", [
        ("id", "INTEGER", "shard id (0 = the main launch; points.shard)"),
        ("points", "INTEGER", "points it measured"),
        ("residual", "INTEGER", "alignment residual into shard 0's frame, cycles"),
        ("drift", "INTEGER", "anchor drift, max cycles"),
        ("tolerance", "INTEGER", "the drift it may have"),
        ("drift_ok", "INTEGER", "1: within tolerance"),
        ("ratio", "REAL", "instrumented / base duration, median (overhead)"),
        ("warps", "INTEGER", "warps its overhead was measured on"),
    ]),
    ("docs", "this schema's meanings, one row per column", "", [
        ("tbl", "TEXT", "table or view"),
        ("col", "TEXT", "column; '' for the table itself"),
        ("meaning", "TEXT", "what it holds"),
    ]),
]

#: summary.counts (report.counts_of) as meta facts and view ``counts`` columns: NULL is
#: absent (nothing of that kind, or a run from an older build), never 0
COUNTS: List[Tuple[str, str]] = [
    ("points_planned", "points the plan placed (every one, not only the 512 in points)"),
    ("points_fired", "points some captured warp recorded"),
    ("points_unread", "direct-log points with no kept firing that may have fired"),
    ("points_unfired", "points no captured warp recorded (never fired)"),
    ("waits_planned", "wait points planned"),
    ("points_measured", "points with a measured wait"),
    ("marks_named", "marks and brackets the request named"),
    ("marks_timed", "those timed (NULL on a run made by an older build: not derivable)"),
    ("blocks_named", "SASS blocks the request named"),
    ("blocks_timed", "those timed"),
    ("points_left_out", "points the selection left out"),
    ("log_unattributed", "direct-log entries the decoder could give no point"),
]

VIEWS: List[Tuple[str, str, str, List[Tuple[str, str]]]] = [
    ("gaps", "per-warp segment gaps, one chain per launch (the warp table's gap cells)",
     "SELECT s.warp, s.point, p.col, p.kind, p.row, s.gap FROM stamps s "
     "JOIN points p ON p.id = s.point WHERE s.home = 1 AND s.gap IS NOT NULL", [
         ("warp", "warps.warp"), ("point", "points.id"), ("col", "gap chain position"),
         ("kind", "point kind"), ("row", "SASS row"),
         ("gap", "cycles from the previous column's last stamp to this one's")]),
    ("class_waits", "waits by class over the warps (from warp_waits)",
     "SELECT class, count(wait) AS warps, sum(wait) AS total, median(wait) AS med, "
     "pctl(wait, 95) AS p95, max(wait) AS max FROM warp_waits GROUP BY class", [
         ("class", "wait class"), ("warps", "warps with a known wait"),
         ("total", "cycles over all warps"), ("med", "median per warp"),
         ("p95", "p95 per warp"), ("max", "max per warp")]),
    ("sm_waits", "waits by SM and class (from warp_waits)",
     "SELECT w.sm, ww.class, count(ww.wait) AS warps, sum(ww.wait) AS total, "
     "median(ww.wait) AS med, max(ww.wait) AS max FROM warp_waits ww "
     "JOIN warps w ON w.warp = ww.warp GROUP BY w.sm, ww.class", [
         ("sm", "SM id"), ("class", "wait class"), ("warps", "warps with a known wait"),
         ("total", "cycles"), ("med", "median per warp"), ("max", "max per warp")]),
    ("mark_ticks", "each warp's tick of each timed mark or span (marks x stamps)",
     "SELECT m.name, m.kind, s.warp, s.fire, s.home, "
     "CASE WHEN m.kind = 'mark' THEN s.c0 END AS at, "
     "CASE WHEN m.kind = 'mark' THEN w.base + s.c0 END AS t, "
     "CASE WHEN m.kind != 'mark' THEN s.wait END AS cycles "
     "FROM marks m JOIN stamps s ON s.point = m.point JOIN warps w ON w.warp = s.warp", [
         ("name", "marks.name"), ("kind", "mark, bracket, sass_block"), ("warp", "warps.warp"),
         ("fire", "stamps.fire"), ("home", "stamps.home"),
         ("at", "a mark's arrival, cycles from the warp's entry"),
         ("t", "the same on the axis"), ("cycles", "a span's post - pre - const")]),
    ("mark_steps", "every firing's step from the mark tick before, per warp (time order)",
     "WITH k AS (SELECT m.name, s.warp, s.fire, s.c0, w.base + s.c0 AS t, p.shard, "
     "w.shard AS wsh FROM marks m "
     "JOIN stamps s ON s.point = m.point JOIN warps w ON w.warp = s.warp "
     "JOIN points p ON p.id = m.point WHERE m.kind = 'mark'), "
     "q AS (SELECT *, lag(name) OVER v AS a, lag(fire) OVER v AS af, lag(c0) OVER v AS ac, "
     "lag(shard) OVER v AS ash FROM k WINDOW v AS (PARTITION BY warp ORDER BY c0, name, fire)) "
     "SELECT warp, a AS from_mark, af AS from_fire, name AS to_mark, fire AS to_fire, t, "
     "c0 - ac AS cycles, CASE WHEN shard = wsh AND ash = wsh THEN 1 ELSE 0 END AS same_launch "
     "FROM q WHERE a IS NOT NULL", [
         ("warp", "warps.warp"), ("from_mark", "the tick before"), ("from_fire", "its fire"),
         ("to_mark", "this tick's mark"), ("to_fire", "its fire"), ("t", "on the axis"),
         ("cycles", "since the tick before"),
         ("same_launch", "1: both in the warp's own launch (exact); 0: aligned from another")]),
    ("edge_iters", "per (edge, iteration = stamps.fire): its producers' ticks and the last one",
     "WITH p AS (SELECT e.edge, k.fire AS iter, k.warp, k.name, k.t FROM mark_edges e "
     "JOIN mark_ticks k ON k.name = e.name WHERE e.role = 'producer' AND k.kind = 'mark' "
     "AND k.t IS NOT NULL), "
     "g AS (SELECT edge, iter, count(*) AS n, min(t) AS first_t, median(t) AS med_t, "
     "max(t) AS last_t FROM p GROUP BY edge, iter), "
     "lw AS (SELECT p.edge, p.iter, min(p.warp) AS warp FROM p JOIN g ON g.edge = p.edge "
     "AND g.iter = p.iter AND p.t = g.last_t GROUP BY p.edge, p.iter), "
     "lm AS (SELECT p.edge, p.iter, p.warp, min(p.name) AS name FROM p JOIN lw "
     "ON lw.edge = p.edge AND lw.iter = p.iter AND lw.warp = p.warp JOIN g "
     "ON g.edge = p.edge AND g.iter = p.iter AND p.t = g.last_t GROUP BY p.edge, p.iter) "
     "SELECT g.edge, g.iter, g.n, g.first_t, g.med_t, g.last_t, g.last_t - g.med_t AS lateness, "
     "lm.name AS last_mark, lm.warp AS last_warp, w.cta AS last_cta, w.sm AS last_sm "
     "FROM g JOIN lm ON lm.edge = g.edge AND lm.iter = g.iter JOIN warps w ON w.warp = lm.warp", [
         ("edge", "mark_edges.edge"), ("iter", "the iteration: each warp's iter-th kept firing"),
         ("n", "producer firings in it"), ("first_t", "the first producer tick, on the axis"),
         ("med_t", "the median producer tick"),
         ("last_t", "the last producer tick (ties: the smaller warp, then the name)"),
         ("lateness", "last_t - med_t"), ("last_mark", "the last producer's mark"),
         ("last_warp", "its warp"), ("last_cta", "its CTA"), ("last_sm", "its SM")]),
    ("consumer_slack", "per consumer firing: inputs ready, entered, slack, busy in between",
     "WITH c AS (SELECT e.name AS consumer, e.edge, k.fire AS iter, k.warp, k.t AS entered "
     "FROM mark_edges e JOIN mark_ticks k ON k.name = e.name WHERE e.role = 'consumer' "
     "AND k.kind = 'mark' AND k.t IS NOT NULL), "
     "ce AS (SELECT c.consumer, c.edge, c.iter, c.warp, c.entered, ei.last_t FROM c "
     "LEFT JOIN edge_iters ei ON ei.edge = c.edge AND ei.iter = c.iter), "
     "a AS (SELECT consumer, iter, warp, entered, count(*) AS needs, count(last_t) AS have, "
     "max(last_t) AS ready FROM ce GROUP BY consumer, iter, warp, entered), "
     "r AS (SELECT a.consumer, a.iter, a.warp, a.ready, (SELECT min(x.edge) FROM ce x "
     "WHERE x.consumer = a.consumer AND x.iter = a.iter AND x.warp = a.warp "
     "AND x.last_t = a.ready) AS edge FROM a WHERE a.have = a.needs) "
     "SELECT a.consumer, a.iter, a.warp, w.cta, w.sm, a.entered, r.ready AS inputs_ready, "
     "r.edge AS ready_edge, ei.last_mark AS ready_mark, ei.last_warp AS ready_warp, "
     "a.entered - r.ready AS slack, (SELECT k.name FROM mark_ticks k WHERE k.warp = a.warp "
     "AND k.kind = 'mark' AND k.t > r.ready AND k.t < a.entered ORDER BY k.t DESC, k.name "
     "LIMIT 1) AS busy, (SELECT group_concat(edge, ',') FROM (SELECT x.edge FROM ce x "
     "WHERE x.consumer = a.consumer AND x.iter = a.iter AND x.warp = a.warp "
     "AND x.last_t IS NULL ORDER BY x.edge)) AS missing "
     "FROM a JOIN warps w ON w.warp = a.warp LEFT JOIN r ON r.consumer = a.consumer "
     "AND r.iter = a.iter AND r.warp = a.warp LEFT JOIN edge_iters ei ON ei.edge = r.edge "
     "AND ei.iter = a.iter", [
         ("consumer", "the consumer mark (mark_edges role consumer)"),
         ("iter", "the iteration: the warp's iter-th kept firing of it"), ("warp", "warps.warp"),
         ("cta", "its CTA"), ("sm", "its SM"), ("entered", "the consumer's tick, on the axis"),
         ("inputs_ready", "the latest edge_iters.last_t of the edges it needs; NULL: one is "
                          "missing"),
         ("ready_edge", "the edge whose last producer that was (ties: the name)"),
         ("ready_mark", "that producer's mark"), ("ready_warp", "its warp"),
         ("slack", "entered - inputs_ready: > 0 entered late; < 0 entered earlier on the "
                   "reconstructed timeline"),
         ("busy", "the last mark the warp passed with inputs_ready < t < entered (ties: the "
                  "name); NULL: none"),
         ("missing", "the needed edges with no producer firing in the iteration, comma-joined")]),
    ("counts", "the run's counts, one row (meta: summary.counts)",
     "SELECT " + ", ".join(f"(SELECT value FROM meta WHERE key = '{k}') AS {k}"
                           for k, _m in COUNTS), list(COUNTS)),
    ("waves", "CTA waves over every SM (from ctas)",
     "SELECT wave, count(*) AS ctas, sum(warps) AS warps, count(DISTINCT sm) AS sms, "
     "min(t_entry) AS t_entry, max(t_exit) AS t_exit, median(cy) AS med_cy, "
     "max(cy) AS max_cy FROM ctas WHERE wave IS NOT NULL GROUP BY wave", [
         ("wave", "ctas.wave"), ("ctas", "CTAs"), ("warps", "their captured warps"),
         ("sms", "SMs running one"), ("t_entry", "first entry"), ("t_exit", "last exit"),
         ("med_cy", "median CTA cy"), ("max_cy", "max CTA cy")]),
]

META_KEYS: List[Tuple[str, str]] = [
    ("schema", SCHEMA), ("builder", "builder version: a mismatch rebuilds"),
    ("kernel", "kernel symbol"), ("arch", "SASS arch"), ("gpu_type", "the routing label for reruns"),
    ("device_name", "the board that ran"),
    ("run_id", "stored run id (rn_...)"), ("capture_mode", "lifetime or detailed"),
    ("grid", "launch grid"), ("block", "launch block"),
    ("warps_total", "warps in the grid"), ("warps_captured", "warps the capture recorded"),
    ("warps", "rows in warps"), ("timed", "warps with an entry and an exit stamp"),
    ("clock_ghz", "SM clock: us = cycles / clock_ghz / 1000 (us(x))"),
    ("clock_source", "where the clock rate comes from"),
    ("axis", "what t_entry, t_exit, t count from"), ("frame", "how the SMs' clocks align"),
    ("exit_block", "the exit store block rule (instrumentation, in no column)"),
    ("exit_block_rows", "its SASS rows"), ("exit_lead_in_med", "median xl"),
    ("exit_block_med", "median xb (the report's exit_block_cost)"),
    ("partial_loops", "loop points whose waits are held in part (last firing only)"),
    ("unfired", "points that never fired"),
    *COUNTS,
    ("log_unread", "logged points with no kept firing that may have fired (log overflow, "
                   "unpaired)"),
    ("unmeasured_waits", "selected wait points the plan did not measure (NULL: not recorded)"),
    ("unmeasured_rows", "their rows, region by region (#first–#last), largest first"),
    ("loop_uncaptured_pct", "% of warp life in loop iterations no number records"),
    ("hang_verdict", "a hang capture's verdict (deadlock, ...); NULL otherwise"),
    ("hang_outcome", "how the hang run ended (hang, completed, ...)"),
    ("source", "the ktime@1 file"), ("source_size", "its bytes"),
    ("source_mtime_ns", "its mtime"),
    ("source_sig", "size:mtime:ctime:inode of the document it was built from"),
    ("built_ms", "build time"),
]


#: the meta row (and its docs row) of a run measured on a changed kernel or an unverified build
#:, which SQL over the run leads with. Only a labelled run's database has it, so an
#: unlabelled run's is the one builder 9 wrote before the key, and every cache it made stays fresh.
_SCHEDULE_META = ("schedule_label", "the run's label: ktime changed your kernel or its build is "
                                    "unverified")


#: the columns each builder added since 8, by table: an older builder's ``.sqlite`` lacks them and
#: still opens and reads (``_expected_schema``); a capture's own database rebuilds (BUILDER)
_ADDED_SINCE = {9: {"producers": ("file", "inlined_file", "inlined_line")}}


def _ddl(without: Optional[Dict[str, Tuple[str, ...]]] = None) -> List[str]:
    """The tables' and views' CREATE SQL; ``without`` leaves those columns out of their tables."""
    out = []
    for name, _m, pk, cols in TABLES:
        cols = [c for c in cols if c[0] not in (without or {}).get(name, ())]
        defs = [f"{c} {t}".rstrip() for c, t, _x in cols]
        if pk:
            defs.append(f"PRIMARY KEY ({pk})")
        # a key that is not one INTEGER column is the table's own order (WITHOUT ROWID)
        rowid = pk and "," not in pk and dict((c, t) for c, t, _x in cols)[pk] == "INTEGER"
        tail = " WITHOUT ROWID" if pk and not rowid else ""
        out.append(f"CREATE TABLE {name} ({', '.join(defs)}){tail}")
    out += [f"CREATE VIEW {name} AS {sql}" for name, _m, sql, _c in VIEWS]
    return out


def _docs_rows() -> List[Tuple[str, str, str]]:
    rows = []
    for name, meaning, _pk, cols in TABLES:
        rows.append((name, "", meaning))
        rows += [(name, c, m) for c, _t, m in cols]
    for name, meaning, _sql, cols in VIEWS:
        rows.append((name, "", "VIEW: " + meaning))
        rows += [(name, c, m) for c, m in cols]
    rows += [("meta", k, m) for k, m in META_KEYS]
    return rows


def _int(x):
    if x is None or isinstance(x, bool):
        return x
    if isinstance(x, float):
        if not math.isfinite(x):
            return None
        return int(x) if x.is_integer() else x
    return x


def _cta_val(cta):
    if cta is None or isinstance(cta, (int, float)) and not isinstance(cta, bool):
        return _int(cta)
    if isinstance(cta, (list, tuple)):
        return ".".join(str(v) for v in cta)
    return str(cta)


def _waves(ctas: Dict[Any, dict]) -> None:
    """``wave`` of every CTA with an SM and interval: per SM by first entry, one more than the
    latest wave among CTAs that had ended (last exit <= its entry, half-open)."""
    by_sm: Dict[Any, list] = {}
    for key, c in ctas.items():
        if c["sm"] is not None and c["t_entry"] is not None and c["t_exit"] is not None:
            by_sm.setdefault(c["sm"], []).append((c["t_entry"], str(key), key))
    for lst in by_sm.values():
        lst.sort()
        heap: list = []
        done = -1
        for t_entry, _s, key in lst:
            while heap and heap[0][0] <= t_entry:
                _end, w = heapq.heappop(heap)
                done = max(done, w)
            wave = done + 1
            ctas[key]["wave"] = wave
            heapq.heappush(heap, (ctas[key]["t_exit"], wave))


def _ring_scan(w: dict, tags) -> Tuple[bool, bool]:
    ring_rec = w.get("ring") if isinstance(w.get("ring"), dict) else {}
    bad = any(A._truthy(x.get("error")) for x in (ring_rec.get("samples") or ())
              if isinstance(x, dict))
    return (not bad and len(tags) == 1), (not bad and not A._truthy(ring_rec.get("wrapped")))


def _marks(w: dict, sp, r, loops, tags=frozenset(), log_scan=None,
           ring_info: Optional[Tuple[bool, bool]] = None) -> List[tuple]:
    """Kept firings of loop point ``sp`` in warp ``w`` as stamps rows ``(fire, iter, mark, home,
    c0, c1, wait)``, oldest first, by the Timeline's rules; the home is the one ``_collect``
    read. A direct-log point gives one ``log`` row per kept firing, the last the home, with
    ``iter`` from ``ktime_warps.log_iters``."""
    if KW.log_of(sp.pt) is not None:
        ix, nm, first = log_scan if log_scan is not None else KW._log_scan(w)
        f = KW.log_firings(w, sp.pt, ix)
        its = KW.log_iters(w, sp.pt, f, nm, first)
        return [(k, it, "log", int(k == len(f) - 1), c0, c1, wt)
                for k, (it, (_seq, c0, c1, wt)) in enumerate(zip(its, f))]
    home = r.homes.get(sp.pid)
    n = (loops.get(sp.pid) or (None, None))[0]
    fs_row = None
    if sp.fs:
        m = A.mark_of(w, sp.pt, sp.fs)
        if m.get("fired"):
            wt = m.get("w")
            fs_row = [None, "first", 0, m["c0"], m["c1"],
                      wt["wait"] if wt and not wt["wrapped"] else None]
    ring: List[list] = []
    if sp.rg or sp.sr:
        entries = A.ring_entries(w, sp.pt)
        # a register ring holds the last min(count, size) of `count` firings; a smem sample
        # carries its batch number
        samples = A.smem_samples(w, sp.pt) if sp.sr else None
        if sp.rg:
            cnt = A.num(A._item(w.get("clocks"), sp.rg["count"])) or 0
            first_iter = int(cnt) - len(entries)
        else:
            # `seq` numbers batches of every tag (ktimeline.js): it is this point's firing
            # only with one tag; else sample t is firing t when nothing was dropped
            one_tag, whole = _ring_scan(w, tags) if ring_info is None else ring_info
        for e in entries:
            m = A.mark_of(w, sp.pt, e["pl"], e)
            if not m.get("fired"):
                continue
            wt = m.get("w")
            if samples is not None:
                seq = A.num(samples[e["t"]].get("seq"))
                it = (int(seq) if one_tag and seq is not None and float(seq).is_integer()
                      else e["t"] if whole else None)
            else:
                it = first_iter + e["t"]
            ring.append([it, "ring", 0, m["c0"], m["c1"],
                         wt["wait"] if wt and not wt["wrapped"] else None])
    out: List[list] = []
    if fs_row is not None and not (home is not None and not ring
                                   and (fs_row[3], fs_row[4]) == (home[0], home[1])):
        # one iteration: its first full iteration is its last firing
        out.append(fs_row)
    homed = False
    if ring and home is not None:
        last = ring[-1]
        if (last[3], last[4]) == (home[0], home[1]):
            last[2] = 1
            homed = True
    out += ring
    if home is not None and not homed:
        # the last firing's number needs the point's own count (ring count or stats fires),
        # not the loop's trips
        st = sp.pt.get("stats") if isinstance(sp.pt.get("stats"), dict) else {}
        own = sp.rg or st.get("fires") is not None
        out.append([n - 1 if n and own else None, "last", 1, home[0], home[1], home[2]])
    return [(k, *row) for k, row in enumerate(out)]


def _pid_key(x):
    return (isinstance(x, str), x)


def _point_sets(specs) -> tuple:
    """``(plain, other, own_fires, smem_tags, logged, ordered, has_sr)`` of a capture's points;
    a plain point has one firing, its home (a direct-log point never is). ``ordered`` is
    pre-sorted by ``_pid_key(pid)`` so per-warp firings stream in stamp-table order."""
    def plain_(sp):
        return sp.plain and KW.log_of(sp.pt) is None
    plain = sorted(((sp.pid, "last" if KW._loop_mode(sp.pt) else "once")
                    for sp in specs if plain_(sp)), key=lambda x: _pid_key(x[0]))
    other = sorted((sp for sp in specs if not plain_(sp)), key=lambda sp: _pid_key(sp.pid))
    ordered = sorted(
        ((True, sp.pid, "last" if KW._loop_mode(sp.pt) else "once") if plain_(sp)
         else (False, sp.pid, sp) for sp in specs),
        key=lambda item: _pid_key(item[1]))
    own_fires = {sp.pid for sp in specs if isinstance(sp.pt.get("stats"), dict)
                 and sp.pt["stats"].get("fires") is not None}
    smem_tags = frozenset(A.num((sp.pt.get("smem_ring") or {}).get("tag"))
                          for sp in specs if sp.sr)
    logged = any(KW.log_of(sp.pt) is not None for sp in specs)
    has_sr = any(sp.sr for sp in specs)
    return plain, other, own_fires, smem_tags, logged, ordered, has_sr


def _warp_firings(r, w: dict, sets: tuple, want=None):
    """Kept firings of warp ``r`` as ``(pid, fire, iter, mark, home, c0, c1, wait)``, before
    the axis and gap (``want``: only those point ids)."""
    own_fires, smem_tags, logged, ordered, has_sr = sets[2:7]
    homes = r.homes
    log_scan = KW._log_scan(w) if logged else None
    ring_info = _ring_scan(w, smem_tags) if has_sr else None
    for is_plain, pid, payload in ordered:
        if want is not None and pid not in want:
            continue
        if is_plain:
            h = homes.get(pid)
            if h is None:
                continue
            if payload == "once":
                it = 0
            elif pid in own_fires:
                n = r.loops.get(pid, (None, None))[0]
                it = n - 1 if n else None
            else:
                it = None       # only the loop's trips are known
            yield (pid, 0, it, payload, 1, h[0], h[1], h[2])
        else:
            for fire, it, mark, home, c0, c1, wait in _marks(w, payload, r, r.loops, smem_tags,
                                                             log_scan, ring_info):
                yield (pid, fire, it, mark, home, c0, c1, wait)


def _arrival_marks(doc: dict) -> List[Tuple[str, Any]]:
    """``(name, point)`` of every timed arrival mark: what ``mark_ticks`` holds."""
    s = doc.get("summary") if isinstance(doc.get("summary"), dict) else {}
    return [(m["name"], A.num(m.get("point"))) for m in s.get("marks") or []
            if isinstance(m, dict) and isinstance(m.get("name"), str)
            and m.get("kind") == "mark" and A.num(m.get("point")) is not None]


def _tagged_spans(doc: dict) -> Dict[str, Any]:
    s = doc.get("summary") if isinstance(doc.get("summary"), dict) else {}
    names = [m.get("name") for m in s.get("marks") or []
             if isinstance(m, dict) and m.get("kind") != "mark"]
    names += [b.get("label") for b in s.get("sass_blocks") or [] if isinstance(b, dict)]
    return E.tags_of(n for n in names if isinstance(n, str))


def has_edges(doc: dict) -> bool:
    """A timed arrival mark carries a dependency tag (names only, cheap)."""
    return bool(E.tags_of(n for n, _p in _arrival_marks(doc)))


def _edge_ticks(doc, specs, recs, g0, sets) -> List[tuple]:
    """``(name, warp, fire, iter, t)`` of every kept firing of every timed arrival mark."""
    names: Dict[Any, List[str]] = {}
    for n, pid in _arrival_marks(doc):
        names.setdefault(pid, []).append(n)
    warps_raw = A.warps_of(doc)
    out = []
    for r in recs:
        if r.shift is None or g0 is None:
            continue
        base = r.shift - g0
        for pid, fire, it, _m, _h, c0, _c1, _w in _warp_firings(r, warps_raw[r.i], sets,
                                                               want=names):
            for n in names[pid]:
                out.append((n, r.wid, fire, it, base + c0))
    return out


def edge_analysis(doc: dict) -> Optional[dict]:
    """``ktime_edges.analyze`` over :func:`_edge_ticks` with ``chains`` (iteration -> critical
    chain) and ``warps`` (warp -> (cta, sm)); None without a tagged mark."""
    if not has_edges(doc):
        return None
    specs = A.compile_points(doc, by="class")
    recs, _ctx = KW._collect(doc, specs)
    g0 = min((KW._t0(r) for r in recs if KW._t0(r) is not None), default=None)
    return _edge_rows(doc, specs, recs, g0)


def _edge_rows(doc, specs, recs, g0) -> Optional[dict]:
    tags = E.tags_of(n for n, _p in _arrival_marks(doc))
    if not tags:
        return None
    an = E.analyze(_edge_ticks(doc, specs, recs, g0, _point_sets(specs)), tags,
                   _tagged_spans(doc))
    iters = sorted({c["iter"] for c in an["consumers"] if c["inputs_ready"] is not None})
    an["chains"] = {k: E.chain(an, k) for k in iters}
    an["warps"] = {r.wid: (_cta_val(r.cta), r.sm) for r in recs}
    return an


def build(doc: dict, path: str, *, run_id: Optional[str] = None,
          source: Optional[str] = None, source_sig: Optional[str] = None) -> dict:
    """Write the database of one capture to ``path`` atomically -> ``{path, bytes, ms, rows}``;
    ValueError names what the document lacks."""
    t_start = time.monotonic()
    specs = A.compile_points(doc, by="class")
    by_id = {sp.pid: sp for sp in specs}
    if len(by_id) != len(specs):
        dup = sorted({sp.pid for sp in specs if sum(1 for x in specs if x.pid == sp.pid) > 1},
                     key=str)
        raise ValueError(f"point id(s) {dup[:8]} appear twice in this capture's points")
    recs, ctx = KW._collect(doc, specs)
    seen: Dict[Any, int] = {}
    for r in recs:
        if r.wid in seen:
            raise ValueError(f"warp id {r.wid} appears twice in this capture (records "
                             f"{seen[r.wid]} and {r.i}): its warps are not one per warp id")
        seen[r.wid] = r.i
    org = ctx["org"]
    g0 = min((KW._t0(r) for r in recs if KW._t0(r) is not None), default=None)
    if recs:
        order, at, _o, unfired, _how = KW._point_cols(doc, recs, specs, by_id, "all",
                                                      "gap", [])
    else:
        order, at, unfired = [], {}, [sp.pid for sp in specs]
    col_of = {pid: k for k, pid in enumerate(order)}
    shard_of = {sp.pid: sp.shard for sp in specs}
    table = {r["id"]: r for r in D.point_table(doc)}
    ghz = A.clock_ghz(doc)
    s = doc.get("summary") if isinstance(doc.get("summary"), dict) else {}
    warps_raw = A.warps_of(doc)
    loop_specs = sorted(
        (sp for sp in specs if not sp.plain or isinstance(sp.pt.get("stats"), dict)
         or KW.log_of(sp.pt) is not None),
        key=lambda sp: _pid_key(sp.pid))

    # Warps and CTAs stay in memory; stamps, waits and loop totals stream to the file warp by
    # warp, so millions of firings are never held. INTEGER affinity stores integral floats as
    # ints, so hot loops pass numbers through as they are.
    warp_rows: List[list] = []
    counts = {"stamps": 0, "warp_waits": 0, "loop_totals": 0}
    ctas: Dict[Any, dict] = {}
    fired: Dict[Any, int] = {sp.pid: 0 for sp in specs}
    sets = _point_sets(specs)
    by_wid = sorted(recs, key=lambda r: r.wid)
    for r in by_wid:
        w = warps_raw[r.i]
        t0 = KW._t0(r)
        end = KW._end(r)
        cy = KW._cy(r)
        t_entry = None if t0 is None or g0 is None else t0 - g0
        t_exit = None if end is None or g0 is None else end - g0
        base = None if r.shift is None or g0 is None else r.shift - g0
        xb = A.exit_block_of(w)
        key = KW._cta_key(r.cta) if r.cta is not None else None
        if key is not None:
            c = ctas.get(key)
            if c is None:
                c = ctas[key] = {"cta": _cta_val(r.cta), "sms": set(), "warps": 0,
                                 "t_entry": None, "t_exit": None, "wave": None,
                                 "members": []}
            c["warps"] += 1
            c["members"].append(len(warp_rows))
            if r.sm is not None:
                c["sms"].add(r.sm)
            if cy is not None and t_entry is not None and t_exit is not None:
                c["t_entry"] = t_entry if c["t_entry"] is None else min(c["t_entry"], t_entry)
                c["t_exit"] = t_exit if c["t_exit"] is None else max(c["t_exit"], t_exit)
        grp = w.get("group")
        warp_rows.append([r.wid, _cta_val(r.cta), A.num(w.get("warp_in_cta")), r.sm, r.smsp,
                          A.num(r.shard), grp if isinstance(grp, str) else None,
                          A.num(w.get("exit_id")), t_entry, t_exit, cy, base, None, r.xl,
                          xb["cy"] if xb else None])
        for pid in r.homes:
            fired[pid] += 1

    arrival_marks = _arrival_marks(doc)
    arrival_tags = E.tags_of(n for n, _p in arrival_marks)
    arrival_names: Dict[Any, List[str]] = {}
    if arrival_tags:
        for n, pid in arrival_marks:
            arrival_names.setdefault(pid, []).append(n)
    edge_ticks: List[tuple] = []

    def stamp_rows():
        for r in by_wid:
            wid = r.wid
            base = None if r.shift is None or g0 is None else r.shift - g0
            gaps = KW._gaps(r, order, shard_of)
            collect = bool(arrival_names and base is not None)
            rows = []
            for pid, fire, it, mark, home, c0, c1, wait in _warp_firings(r, warps_raw[r.i], sets):
                rows.append((wid, pid, fire, it, mark, home, c0, c1,
                             None if base is None else base + c1, wait,
                             gaps.get(pid) if home else None))
                if collect and pid in arrival_names:
                    t_tick = base + c0
                    for n in arrival_names[pid]:
                        edge_ticks.append((n, wid, fire, it, t_tick))
            counts["stamps"] += len(rows)
            yield from rows

    def wait_rows():
        for r in by_wid:
            for cls in sorted(r.cls, key=str):
                counts["warp_waits"] += 1
                yield (r.wid, cls, r.cls[cls])

    def loop_rows():
        for r in by_wid:
            for sp in loop_specs:
                n, tot = r.loops.get(sp.pid, (None, None))
                if n is not None or tot is not None:
                    counts["loop_totals"] += 1
                    yield (r.wid, sp.pid, n, tot)

    for c in ctas.values():
        c["sm"] = next(iter(c["sms"])) if len(c["sms"]) == 1 else None
    _waves(ctas)
    cta_rows = []
    for c in ctas.values():
        for k in c["members"]:
            warp_rows[k][12] = c["wave"]
        cta_rows.append((c["cta"], _int(c["sm"]), c["warps"], _int(c["t_entry"]),
                         _int(c["t_exit"]),
                         None if c["t_entry"] is None else _int(c["t_exit"] - c["t_entry"]),
                         c["wave"]))

    point_rows, prod_rows, class_rows = [], [], []
    for sp in specs:
        pt = sp.pt
        tr = table.get(sp.pid) or {}
        prods = [x for x in (pt.get("producers") or []) if isinstance(x, dict)]
        p0 = prods[0] if prods else {}
        classes = [t for t in sp.types if t != "all"] if sp.wait_kind else [
            str(c) for c in A.point_classes(pt)]
        point_rows.append((sp.pid, pt.get("kind"), _int(A.num(pt.get("row"))), pt.get("pc"),
                           pt.get("text"), ",".join(classes) or None, KW._loop_mode(pt),
                           _int(A.num(sp.shard)), 0 if sp.pl[0] is None else 1, _int(sp.k),
                           p0.get("text"), _int(A.num(p0.get("row"))), len(prods) or None,
                           tr.get("n"), _int(tr.get("med")), tr.get("p95"), tr.get("max"),
                           tr.get("share"), fired.get(sp.pid, 0), _int(at.get(sp.pid)),
                           col_of.get(sp.pid),
                           pt.get("note") if isinstance(pt.get("note"), str) else None))
        for x in prods:
            inl = x.get("inlined_from") if isinstance(x.get("inlined_from"), dict) else {}
            prod_rows.append((sp.pid, _int(A.num(x.get("row"))), x.get("pc"),
                              _int(A.num(x.get("line"))),
                              x.get("file") if isinstance(x.get("file"), str) else None,
                              inl.get("file") if isinstance(inl.get("file"), str) else None,
                              _int(A.num(inl.get("line"))),
                              x.get("class") or x.get("lat_class"), x.get("text")))
        for c in classes:
            class_rows.append((sp.pid, c))
    loop_pt_rows = []
    for k, lp in enumerate(doc.get("loops") or []):
        if not isinstance(lp, dict):
            continue
        for pid in lp.get("points") or []:
            loop_pt_rows.append((k, _int(A.num(lp.get("header_row"))), lp.get("header_pc"),
                                 _int(A.num(pid))))

    # marks, spans, intervals, hang groups, warnings, shards: the engine's own summaries
    def _d(x):
        return x if isinstance(x, dict) else {}

    def _join(xs):
        return ",".join(str(x) for x in xs) if isinstance(xs, list) and xs else None
    log_unread_ids = KW.log_unread(doc, specs, {pid for r in recs for pid in r.homes})
    log_unread = set(log_unread_ids)

    raw_marks = s.get("marks") or []
    log_buckets: Dict[Any, list] = {}
    need_log_pids = set()
    for m in raw_marks:
        if isinstance(m, dict):
            v = _d(m.get("arrival") if m.get("kind") == "mark" else m.get("cycles"))
            pid = A.num(m.get("point"))
            if v.get("n") is None and pid in by_id and KW.log_of(by_id[pid].pt) is not None:
                need_log_pids.add(pid)
                log_buckets[pid] = []
    if need_log_pids:
        for r in recs:
            homes = r.homes
            for pid in need_log_pids & homes.keys():
                log_buckets[pid].append(homes[pid])

    def _log_mark(m) -> Optional[Tuple[dict, str]]:
        """``(numbers, why)`` for a mark or bracket the direct log timed, which the engine's
        summary cannot give (its marks read the point's own word): each warp's last kept
        firing, as a ring's mark. None keeps the engine's row; a possibly fired
        ``log_unread`` point says so, never "it never fired"."""
        v = _d(m.get("arrival") if m.get("kind") == "mark" else m.get("cycles"))
        pid = A.num(m.get("point"))
        if v.get("n") is not None or pid not in by_id or KW.log_of(by_id[pid].pt) is None:
            return None
        k = 0 if m.get("kind") == "mark" else 2
        vals = [h[k] for h in log_buckets[pid] if h[k] is not None]
        if not vals:
            if pid in log_unread:
                return ({}, "the direct log kept none of its firings (a warp's log "
                            "overflowed or its entries did not pair): it may have fired")
            return None
        from .ktime import report as R
        return ((R.mark_stats if k == 0 else R.block_stats)(vals),
                f"timed by the direct log: each warp's last kept firing ({len(vals)} "
                "warps; every kept firing: mark_ticks, mark_steps)")
    mark_rows = []
    for m in raw_marks:
        if not isinstance(m, dict):
            continue
        v = _d(m.get("arrival") if m.get("kind") == "mark" else m.get("cycles"))
        why = m.get("why") or m.get("note")
        got = _log_mark(m)
        if got is not None:
            v, why = got
        mark_rows.append((m.get("name"), m.get("kind"), m.get("source"), A.num(m.get("point")),
                          m.get("status"), A.num(m.get("row", m.get("first_row"))),
                          A.num(m.get("last_row")), v.get("n"), v.get("med"), v.get("p5"),
                          v.get("p95"), v.get("min"), v.get("max"), v.get("mean"), why))
    for b in s.get("sass_blocks") or []:
        if not isinstance(b, dict):
            continue
        v = _d(b.get("cycles"))
        pid = A.num(b.get("point"))
        pt = by_id[pid].pt if pid in by_id else {}
        mark_rows.append((b.get("label"), "sass_block", "block", pid, None,
                          A.num(pt.get("row")), None, v.get("n"), v.get("med"), v.get("p5"),
                          v.get("p95"), v.get("min"), v.get("max"), v.get("mean"),
                          b.get("why")))
    interval_rows = []
    for iv in s.get("mark_intervals") or []:
        if not isinstance(iv, dict):
            continue
        v = _d(iv.get("cycles"))
        interval_rows.append((iv.get("from"), iv.get("to"), iv.get("n"),
                              None if iv.get("same_launch") is None
                              else int(bool(iv.get("same_launch"))),
                              v.get("med"), v.get("p5"), v.get("p95"), v.get("min"), v.get("max")))
    hang = _d(doc.get("hang"))
    hang_rows = []
    for g in hang.get("groups") or []:
        if isinstance(g, dict):
            hang_rows.append((g.get("state"), A.num(g.get("pid")), g.get("pc"), g.get("kind"),
                              g.get("text"), None if g.get("in_wait") is None
                              else int(bool(g.get("in_wait"))), A.num(g.get("warps")),
                              A.num(g.get("lanes_launched")), A.num(g.get("lanes_left")),
                              _join(g.get("left_exits"))))
    warn_rows = []
    for wc in doc.get("warnings_coded") or []:
        if isinstance(wc, dict):
            warn_rows.append((wc.get("code"), wc.get("severity"), wc.get("title"),
                              wc.get("text"), wc.get("action"), _join(wc.get("rows")),
                              _join(wc.get("points") or wc.get("pids"))))
    measured = {A.num(x.get("shard")): x for x in
                _d(_d(doc.get("overhead")).get("measured")).get("shards") or []
                if isinstance(x, dict)}
    shard_rows = []
    for sh in doc.get("shards") or []:
        if not isinstance(sh, dict) or A.num(sh.get("id")) is None:
            continue
        dr = _d(sh.get("anchor_drift"))
        ov = measured.get(A.num(sh.get("id"))) or {}
        shard_rows.append((A.num(sh.get("id")),
                           len(sh["points"]) if isinstance(sh.get("points"), list) else None,
                           A.num(sh.get("residual_cycles")), A.num(dr.get("max_cycles")),
                           A.num(dr.get("tolerance")),
                           None if dr.get("ok") is None else int(bool(dr.get("ok"))),
                           A.num(ov.get("ratio")), A.num(ov.get("warps"))))

    # dependency edges (ktime_edges) are built after stamp_rows() fills edge_ticks
    def _build_edge_rows():
        if not arrival_tags:
            return [], [], []
        an = E.analyze(edge_ticks, arrival_tags, _tagged_spans(doc))
        iters = sorted({c["iter"] for c in an["consumers"] if c["inputs_ready"] is not None})
        an["chains"] = {k: E.chain(an, k) for k in iters}
        an["warps"] = {r.wid: (_cta_val(r.cta), r.sm) for r in recs}
        me, er, cr = [], [], []
        for name, tg in sorted(arrival_tags.items()):
            me += [(name, e, "consumer", tg.label) for e in tg.consumes]
            me += [(name, e, "producer", tg.label) for e in tg.produces]
        for e in an["edges"]:
            er.append((e["edge"], ", ".join(e["producers"]) or None,
                       ", ".join(e["consumers"]) or None, e["producer_firings"],
                       e["consumer_firings"], e["iters"], e["note"]))
        for k, ch in sorted(an["chains"].items()):
            for j, sg in enumerate(ch["segments"] if ch else []):
                cta, sm = an["warps"].get(sg["warp"], (None, None))
                cr.append((k, j, sg["kind"], sg["edge"], sg["from"], sg["to"], sg["warp"],
                           cta, _int(sm), _int(sg["t0"]), _int(sg["t1"]),
                           _int(sg["cycles"]), sg["share"], sg.get("busy")))
        return me, er, cr

    bsm = KW._by_sm(recs, g0)
    sm_rows = [tuple(_int(v) if not isinstance(v, str) else v for v in row)
               for row in bsm["rows"]]

    xb_info = D._exit_block_info(doc, [r.xl for r in recs if r.xl is not None])
    launch = doc.get("launch") if isinstance(doc.get("launch"), dict) else {}
    partial = sorted({sp.pid for sp in specs if sp.wait_kind and KW._loop_mode(sp.pt)
                      and (sp.pl[0] is not None or sp.rg or sp.sr)
                      and any(r.loops.get(sp.pid, (None, None))[1] is None
                              for r in recs if sp.pid in r.homes)}, key=str)
    if xb_info.get("lifetime"):
        xb_text = ("not measured: a lifetime capture reads its end clock at the exit "
                   "block's first row; xl, xb are empty")
    elif (xb_info.get("cost") or {}).get("med") is not None:
        xb_text = ("after the exit stamp: lead-in xl (exit stamp to block start) and "
                   "slice xb (start to end stamp); instrumentation, in no t/cy")
    else:
        xb_text = "this capture measured no exit block"
    got = D.omitted_waits(doc)
    unm = None
    if got is not None:
        uv = D.unmeasured_view(doc)
        regs = (uv or {}).get("regions") or []
        unm = (len(got[1]), ", ".join(r["rows"] for r in regs[:8])
               + (f", ... ({len(regs) - 8} more)" if len(regs) > 8 else "") or None)
    lu = D.loop_uncaptured_view(doc)
    src = source or ""
    try:
        st = os.stat(src) if src else None
        if src and source_sig is None:
            source_sig = globals()["source_sig"](src)
    except OSError:
        st = None
    from .ktime import report as R
    from .ktime_lens import schedule_label
    run_counts = R.counts_of(doc)
    meta = {
        "schema": SCHEMA, "builder": BUILDER,
        "kernel": doc.get("kernel") or doc.get("symbol"), "arch": doc.get("arch"),
        "gpu_type": doc.get("gpu_type"), "run_id": run_id,
        "device_name": (D.gpu_identity(doc) or {}).get("device_name"),
        "capture_mode": doc.get("capture_mode") or "detailed",
        "grid": "x".join(str(v) for v in launch.get("grid") or []) or None,
        "block": "x".join(str(v) for v in launch.get("block") or []) or None,
        "warps_total": _int(A.num(doc.get("warps_total"))),
        "warps_captured": _int(A.num(doc.get("warps_captured"))),
        "warps": len(recs), "timed": sum(1 for r in recs if KW._cy(r) is not None),
        "clock_ghz": ghz,
        "clock_source": (s.get("clock_ghz") or {}).get("body_source")
        if isinstance(s.get("clock_ghz"), dict) else None,
        "axis": "cycles from the grid's first entry stamp (the Timeline's absolute axis)"
                if g0 is not None else "none: no time base (t_entry, t_exit, t, base empty)",
        "frame": KW._frame(doc, recs, org, ghz),
        "exit_block": xb_text, "exit_block_rows": xb_info.get("rows"),
        "exit_lead_in_med": _int(xb_info.get("lead_in_med")),
        "exit_block_med": _int((xb_info.get("cost") or {}).get("med")),
        "partial_loops": ",".join(str(p) for p in partial) or None,
        "unfired": ",".join(str(p) for p in unfired) or None,
        # the engine's summary.counts, or report.counts_of for older runs; unknown is NULL
        **{k: (run_counts.get(k) if isinstance(run_counts, dict) else None)
           for k, _m in COUNTS},
        "log_unread": ",".join(str(p) for p in log_unread_ids) or None,
        "unmeasured_waits": None if unm is None else unm[0],
        "unmeasured_rows": None if unm is None else unm[1],
        "loop_uncaptured_pct": (None if lu is None
                                else round(100 * lu["share"], 1)),
        "hang_verdict": hang.get("verdict"), "hang_outcome": hang.get("outcome"),
        "source": os.path.basename(src) if src else None,
        "source_size": st.st_size if st else None,
        "source_mtime_ns": st.st_mtime_ns if st else None,
        "source_sig": source_sig,
    }

    # the database copies the document's mode bits (else 0600, the bits it always had without
    # one); a derived file, rebuilt from the document, so unflushed
    bits = (stat.S_IMODE(st.st_mode) & 0o666) if st is not None else None
    with _rio.atomic_path(path, mode=bits, create_mode=0o600, fsync=False) as tmp:
        con = sqlite3.connect(tmp)
        try:
            con.execute("PRAGMA journal_mode=OFF")
            con.execute("PRAGMA synchronous=OFF")
            con.execute("PRAGMA temp_store=MEMORY")
            con.execute("PRAGMA locking_mode=EXCLUSIVE")
            con.execute("PRAGMA cache_size=-65536")
            for stmt in _ddl():
                con.execute(stmt)
            cols_of = {name: len(cols) for name, _m, _pk, cols in TABLES}

            def ins(name, rows):
                con.executemany(f"INSERT INTO {name} VALUES "
                                f"({','.join('?' * cols_of[name])})", rows)
            # key order fills pages (random order leaves a third of the file empty)
            ins("points", point_rows)
            ins("producers", prod_rows)
            ins("point_classes", class_rows)
            ins("loops", loop_pt_rows)
            ins("warps", [tuple(r) for r in warp_rows])
            try:
                ins("stamps", stamp_rows())
                ins("warp_waits", wait_rows())
                ins("loop_totals", loop_rows())
            except sqlite3.IntegrityError as e:
                raise ValueError(f"this capture repeats a firing: {e}") from None
            medge_rows, edge_rows, chain_rows = _build_edge_rows()
            ins("ctas", sorted(cta_rows, key=lambda r: _pid_key(r[0])))
            ins("sms", sm_rows)
            ins("marks", mark_rows)
            ins("mark_intervals", interval_rows)
            ins("mark_edges", medge_rows)
            ins("edges", edge_rows)
            ins("critical_chain", chain_rows)
            ins("hang_groups", hang_rows)
            ins("warnings", warn_rows)
            ins("shards", sorted(shard_rows))
            label = schedule_label(doc)
            ins("docs", _docs_rows() + ([("meta", *_SCHEDULE_META)] if label else []))
            meta["built_ms"] = int((time.monotonic() - t_start) * 1000)
            ins("meta", [(k, meta.get(k)) for k, _m in META_KEYS]
                + ([(_SCHEDULE_META[0], label)] if label else []))
            con.commit()
            con.execute("ANALYZE")
            con.commit()
        finally:
            con.close()
    rows = {"warps": len(warp_rows), "stamps": counts["stamps"], "points": len(point_rows),
            "ctas": len(cta_rows), "sms": len(sm_rows), "warp_waits": counts["warp_waits"],
            "loop_totals": counts["loop_totals"], "marks": len(mark_rows)}
    return {"path": path, "bytes": os.path.getsize(path),
            "ms": int((time.monotonic() - t_start) * 1000), "rows": rows}


def db_path_for(doc_path: str) -> str:
    """Where ``doc_path``'s database goes: ``x.ktime.json`` -> ``x.ktime.sqlite`` beside a plain
    document, and a capture item's document -> :func:`_item_db_path`, never inside the item."""
    if _in_an_item(doc_path):
        return _item_db_path(doc_path)
    base = doc_path[:-5] if doc_path.endswith(".json") else doc_path
    return base + ".sqlite"


def _in_an_item(doc_path: str) -> bool:
    """Whether ``doc_path`` is a file of a published item (``<D>/items/<kind>/<id>@<nonce>/...``)."""
    from . import items
    parts = os.path.abspath(doc_path).split(os.sep)
    return len(parts) >= 4 and parts[-4] == "items" and parts[-3] in items.KINDS \
        and "@" in parts[-2]


def _item_db_path(doc_path: str) -> str:
    """A capture's database, which is a cache derived from it: an item is immutable and is what a
    pack or a Volume save carries, so the database lives outside the item store, keyed by the
    publication's own directory (``<id>@<nonce>``) and its path, so a replaced capture never shares
    one."""
    pub = os.path.realpath(os.path.dirname(os.path.abspath(doc_path)))
    key = hashlib.sha256(pub.encode()).hexdigest()[:20]
    root = os.path.join(_cache_root(), "kernelscope", "ktime_db", "items")
    return os.path.join(root, f"{os.path.basename(pub)}.{key}.sqlite")


def _cache_root() -> str:
    from rsi_core import serve_mode
    if serve_mode.owned_memos():
        return serve_mode.session_memo_dir("capture-db")
    return os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")


def _cache_path(doc_path: str) -> str:
    """The user's cache path for an unwritable document directory, keyed by absolute path."""
    h = hashlib.sha256(os.path.abspath(doc_path).encode()).hexdigest()[:20]
    return os.path.join(cache_directory(), h + ".sqlite")


def cache_directory() -> str:
    """The producer's fallback database tree, without creating it."""
    return os.path.join(_cache_root(), "kernelscope", "ktime_db")


def source_sig(path: str) -> str:
    """Size, mtime, ctime and inode: ctime moves on every write and utime, so a restored
    mtime still changes it."""
    st = os.stat(path)
    return f"{st.st_size}:{st.st_mtime_ns}:{st.st_ctime_ns}:{st.st_ino}"


def _meta_of(path: str) -> Optional[dict]:
    """``meta`` of a database this builder made, else None (nothing in a foreign file runs)."""
    try:
        con = _open_ro(path)
    except (OSError, ValueError, sqlite3.Error):
        return None
    try:
        with _deadline(con, 2.0):
            return {k: v for k, v in con.execute("SELECT key, value FROM meta")}
    except (ValueError, sqlite3.Error):
        return None
    finally:
        con.close()


def is_fresh(db: str, doc_path: str) -> bool:
    if not os.path.isfile(db):
        return False
    m = _meta_of(db)
    if not m:
        return False
    try:
        sig = source_sig(doc_path)
    except OSError:
        return False
    return (m.get("schema") == SCHEMA and m.get("builder") == BUILDER
            and "device_name" in m and m.get("source_sig") == sig)


def schedule_label_of(db: str) -> Optional[str]:
    """The label SQL over a run leads with when ktime changed its kernel or its build is
    unverified: the database's meta row (_SCHEDULE_META). None for a run on your kernel,
    and for a labelled run's database built before the row."""
    label = (_meta_of(db) or {}).get(_SCHEDULE_META[0])
    return label if isinstance(label, str) and label else None


def not_rescheduled_of(db: str) -> List[str]:
    """The warning SQL over a run leads with when a dual copy built as proven although the request
    asked to reschedule (warning code schedule_not_rescheduled): that run has no label, so
    this stands where the label would. Read from the database's warnings table; [] for any other
    run, and for a file this builder did not make."""
    try:
        con = _open_ro(db)
    except (OSError, ValueError, sqlite3.Error):
        return []
    try:
        with _deadline(con, 2.0):
            return [t for (t,) in con.execute("SELECT text FROM warnings WHERE code = ?",
                                              ("schedule_not_rescheduled",))]
    except (ValueError, sqlite3.Error):
        return []
    finally:
        con.close()


def ensure(doc_path: str, load_doc, *, run_id: Optional[str] = None,
           db: Optional[str] = None) -> Tuple[str, Optional[dict]]:
    """The fresh database of ``doc_path``, built beside a plain document (or in the user's cache),
    and outside the item store for a capture's (:func:`db_path_for`), on first use or after a
    change -> ``(db path, build info or None)``. One builder at a time."""
    if db is None:
        db = db_path_for(doc_path)
        if not _in_an_item(doc_path) \
                and not os.access(os.path.dirname(os.path.abspath(db)) or ".", os.W_OK):
            db = _cache_path(doc_path)
    if is_fresh(db, doc_path):
        return db, None
    os.makedirs(os.path.dirname(os.path.abspath(db)) or ".", exist_ok=True)
    # lock the document itself, so no lock file is left beside the run
    with open(doc_path, "rb") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            if is_fresh(db, doc_path):
                return db, None
            # signature before the read: a change during the read leaves the db stale
            sig = source_sig(doc_path)
            info = build(load_doc(), db, run_id=run_id, source=doc_path, source_sig=sig)
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)
    return db, info


def _expected_schema() -> List[str]:
    """The ``sqlite_master`` SQL this builder writes (ANALYZE adds stat1/4), and each table as
    every builder since 8 wrote it (``_ADDED_SINCE``), so an older database still opens."""
    now = _ddl()
    older: List[str] = []
    for b in sorted(_ADDED_SINCE):
        dropped: Dict[str, set] = {}
        for later in (k for k in _ADDED_SINCE if k >= b):
            for table, cols in _ADDED_SINCE[later].items():
                dropped.setdefault(table, set()).update(cols)
        older += [sql for sql in _ddl({t: tuple(c) for t, c in dropped.items()})
                  if sql not in now and sql not in older]
    return now + older + ["CREATE TABLE sqlite_stat1(tbl,idx,stat)",
                          "CREATE TABLE sqlite_stat4(tbl,idx,neq,nlt,ndlt,sample)"]


def _names() -> List[str]:
    return [n for n, *_x in TABLES] + [n for n, *_x in VIEWS]


def _open_ro(path: str):
    return G.open_ro(path, _expected_schema(), _names(), SCHEMA)


def _deadline(con, seconds: float):
    return G.deadline(con, seconds)


def connect(path: str, *, ghz: Optional[float] = None):
    """Open read-only in this process (ktime_sqlguard: mode=ro, schema checked, limits,
    authorizer, functions) for ``.schema`` and the builder's own reads; agent SQL goes through
    :func:`query`. ValueError on another schema."""
    con = _open_ro(path)
    try:
        G.add_functions(con, ghz)
    except BaseException:
        con.close()
        raise
    return con


def _check_args(sql, limit, timeout_s) -> None:
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("give one SELECT statement (or .schema)")
    if len(sql) > SQL_MAX_CHARS:
        raise ValueError(f"the SQL is {len(sql)} characters; at most {SQL_MAX_CHARS}")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= ROWS_MAX:
        raise ValueError(f"the row cap must be an int 1..{ROWS_MAX}")
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) \
            or not 0 < timeout_s <= TIMEOUT_MAX_S:
        raise ValueError(f"the time limit must be a number of seconds, 0 < t <= {TIMEOUT_MAX_S:g}")


def query(db: str, sql: str, *, limit: int = ROWS_DEFAULT,
          timeout_s: float = TIMEOUT_DEFAULT_S) -> dict:
    """One read-only statement in a child process (memory, CPU and file limits; killed at the
    limit plus GRACE_S) -> ``{columns, rows, shown, more, more_exact, capped, ms}``.
    ValueError on a refused or failed statement or a bound."""
    _check_args(sql, limit, timeout_s)
    req = {"path": os.path.abspath(db), "sql": sql, "limit": limit,
           "timeout_s": float(timeout_s), "expected": _expected_schema(), "names": _names(),
           "schema": SCHEMA}
    t0 = time.monotonic()
    try:
        p = subprocess.run([sys.executable, "-I", "-S", "-B", G.__file__],
                           input=json.dumps(req).encode(), capture_output=True,
                           timeout=timeout_s + G.GRACE_S, env={"LC_ALL": "C.UTF-8"})
    except subprocess.TimeoutExpired:
        raise ValueError(f"the query ran past its time limit ({timeout_s:g} s) and was "
                         "stopped: narrow it (a WHERE on point, warp or sm; a LIMIT; no "
                         "long LIKE)") from None
    try:
        out = json.loads(p.stdout.decode() or "null")
    except ValueError:
        out = None
    if not isinstance(out, dict):
        if p.returncode in (-signal.SIGXCPU, -signal.SIGKILL):
            raise ValueError(f"the query ran past its time limit ({timeout_s:g} s) and was "
                             "stopped: narrow it")
        tail = p.stderr.decode(errors="replace").strip().splitlines()[-1:]
        if tail and "MemoryError" in tail[0]:
            raise ValueError(f"the query needs more than {G.MEM_MAX_BYTES >> 20} MB: narrow "
                             "it (a WHERE on point, warp or sm)")
        raise ValueError(f"the query process failed (exit {p.returncode}"
                         + (f": {tail[0][:200]}" if tail else "") + ")")
    if not out.get("ok"):
        raise ValueError(out.get("error") or "the query failed")
    out.pop("ok")
    out["rows"] = [tuple(r) for r in out["rows"]]
    out["own_limit"] = bool(re.search(r"\blimit\b", sql, re.IGNORECASE))
    out["ms"] = int((time.monotonic() - t0) * 1000)
    return out


def _cell(v) -> str:
    return G.cell(v)


def render(res: dict) -> str:
    """Compact TSV with a last ``#`` line naming how to page when rows were left out."""
    out = ["\t".join(_cell(c) for c in res["columns"])]
    out += ["\t".join(_cell(v) for v in row) for row in res["rows"]]
    if res["more"]:
        n = res["shown"]
        plus = "" if res["more_exact"] else "+"
        why = ("; the time limit stopped the count" if not res["more_exact"] else "")
        why += (f"; the answer reached {TEXT_MAX_BYTES // 1000} KB" if res.get("capped") else "")
        page = (f"SELECT * FROM (<the query>) LIMIT {n} OFFSET {n}" if res.get("own_limit")
                else f"add LIMIT {n} OFFSET {n}")
        out.append(f"# {res['more']}{plus} more row(s) not shown (rows 1-{n} of {n + res['more']}"
                   f"{plus}{why}): next page: {page}"
                   + ("" if res.get("capped") else f"; or raise the row cap (max {ROWS_MAX})"))
    return "\n".join(out) + "\n"


def schema_text(con, table: Optional[str] = None) -> str:
    """``.schema [TABLE]``: the capture in one line, then each table and view with one line per
    column meaning. ValueError on an unknown table."""
    known = [n for n, *_x in TABLES] + [n for n, *_x in VIEWS]
    if table is not None and table not in known:
        raise ValueError(f"no table or view {table!r}: {', '.join(known)}")
    with _deadline(con, 5.0):
        # file values are data: one line each, never a line of ours
        meta = {k: (" ".join(str(v).split())[:120] if isinstance(v, str) else v)
                for k, v in con.execute("SELECT key, value FROM meta")}
        counts = {n: con.execute(f"SELECT count(*) FROM {n}").fetchone()[0]
                  for n, *_x in TABLES if table is None or n == table}
        # an older builder's database lacks the columns added since (_ADDED_SINCE)
        held = {n: {d[0] for d in con.execute(f"SELECT * FROM {n} LIMIT 0").description}
                for n in {t for added in _ADDED_SINCE.values() for t in added}
                if table is None or n == table}
    L = []
    if table is None:
        L = [f"# {meta.get('schema')}: {meta.get('kernel')} {result_gpu_name(meta.get('gpu_type'), meta.get('device_name')) or '?'} "
             f"{meta.get('arch')} grid {meta.get('grid')} block {meta.get('block')}, "
             f"{meta.get('capture_mode')}: {meta.get('warps')} warps ({meta.get('timed')} "
             f"timed) of {meta.get('warps_total')}; clock {meta.get('clock_ghz')} GHz",
             "# cycles everywhere; t_entry, t_exit, t: " + str(meta.get("axis")),
             "# the report's and warp table's numbers per warp and point: stamps WHERE "
             "home = 1 (other rows are a loop's other kept firings)",
             "# functions: median(x), pctl(x, q) (q 0..100, the report's nearest rank), "
             "us(cycles) -> microseconds",
             "# read-only: one SELECT / WITH per query; page with LIMIT n OFFSET m; "
             ".schema TABLE for one table"]
    for name, own, _pk, cols in TABLES:
        if table is not None and name != table:
            continue
        if name == "meta":
            # a labelled run's database names its label row too (_SCHEDULE_META)
            keys = META_KEYS + ([_SCHEDULE_META] if _SCHEDULE_META[0] in meta else [])
            if table is None:
                L.append(f"meta(key, value) [{counts['meta']} rows]: {own}; keys: "
                         + ", ".join(k for k, _m in keys))
            else:
                L.append(f"meta(key, value) [{counts['meta']} rows]: {own}")
                L += [f"  {k}: {m}" for k, m in keys]
            continue
        L.append(f"{name} [{counts[name]} rows]: {own}")
        named: List[str] = []
        cols = [x for x in cols if name not in held or x[0] in held[name]]
        for c, _t, m in cols + [("", "", "")]:
            if c and m == c:
                named.append(c)
                continue
            if named:
                L.append(f"  {', '.join(named)}: as named")
                named = []
            if c:
                L.append(f"  {c}: {m}")
    for name, own, _sql, cols in VIEWS:
        if table is not None and name != table:
            continue
        if table is None:
            L.append(f"{name}({', '.join(c for c, _m in cols)}): VIEW: {own}")
        else:
            L.append(f"{name}: VIEW: {own}")
            L += [f"  {c}: {m}" for c, m in cols]
    return "\n".join(L) + "\n"


def answer(db: str, sql: str, *, limit: int = ROWS_DEFAULT,
           timeout_s: float = TIMEOUT_DEFAULT_S) -> Tuple[str, Optional[dict]]:
    """``ktime-sql`` / ``ktime_query``: ``.schema [TABLE]`` as text, else the query's TSV
    (in a child process) and its result. ValueError names the fix."""
    words = sql.split() if isinstance(sql, str) else []
    if words and words[0].startswith("."):
        if words[0] not in (".schema", ".tables") or len(words) > 2:
            raise ValueError(".schema lists every table and view, .schema TABLE one of them; "
                             "anything else is one SELECT")
        con = connect(db)
        try:
            return schema_text(con, words[1] if len(words) == 2 else None), None
        finally:
            con.close()
    res = query(db, sql, limit=limit, timeout_s=timeout_s)
    return render(res), res
