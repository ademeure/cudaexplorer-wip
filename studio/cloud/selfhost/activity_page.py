#!/usr/bin/env python3
"""Draw a studio's activity as a page on your own machine, fetched over ssh.

    python3 activity_page.py HOST[:USER] [NAME=HOST[:USER] ...] [--watch SECONDS] [--open]

It runs `cudaexplorer activity` on HOST, as USER through sudo when one is given, and writes one HTML file that only you can
read (~/studio-activity.html, or --out FILE). Name two studios to see both on one page:

    python3 activity_page.py beta=gpubox:cudaexplorer public=gpubox:publicstudio --watch 60 --open

When your machine reaches HOST only through another box, name that box with --via: its own ssh opens HOST.

Nothing is served: the box answers over your own ssh login, the page holds its data and loads nothing from the network
(its own policy refuses every request), and what `cudaexplorer activity` prints names nobody and no kernel. This file needs
only Python 3.9 and ssh, so you can copy it alone to the machine you look from."""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
import webbrowser
from pathlib import Path

SCHEMA = "kernelgod-activity@1"
FETCH_S = 60                # how long one studio may take to answer
WATCH_LEAST_S = 15
HOST_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.@-]*")
TARGET_RE = re.compile(r"(?:(?P<name>[A-Za-z0-9][A-Za-z0-9 ._-]{0,40})=)?"
                       rf"(?P<host>{HOST_RE.pattern})(?::(?P<user>[a-z_][a-z0-9_-]*))?")


def target(text: str) -> dict:
    m = TARGET_RE.fullmatch(text)
    if not m:
        raise argparse.ArgumentTypeError("[NAME=]HOST[:USER], such as beta=gpubox:cudaexplorer")
    return {"name": m["name"] or m["user"] or m["host"], "host": m["host"], "user": m["user"]}


def host(text: str) -> str:
    if not HOST_RE.fullmatch(text):
        raise argparse.ArgumentTypeError("a host your ssh knows, such as gateway or me@gateway")
    return text


def watch_seconds(text: str) -> int:
    if not text.isdigit() or int(text) < WATCH_LEAST_S:
        raise argparse.ArgumentTypeError(f"a whole number of seconds, at least {WATCH_LEAST_S}")
    return int(text)


def fetch(studio: dict, hours: int, via: "str | None" = None) -> dict:
    """One studio's document, or why there is none -> {"name", "activity"} or {"name", "error"}. What ssh itself said
    goes to this terminal alone, because it may hold an address or a login name, and the page holds neither."""
    command = f"cd && exec .local/bin/cudaexplorer activity --hours {hours}"
    if studio["user"]:
        command = f"sudo -n -u {studio['user']} -H sh -c '{command}'"
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
    if via:                                     # that box's shell reads this line, so its ssh gets the command whole
        command = shlex.join([*ssh, studio["host"], command])
    why, activity = None, None
    try:
        r = subprocess.run([*ssh, via or studio["host"], command],
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=FETCH_S)
        if r.returncode:
            print(r.stderr.strip()[-2000:], file=sys.stderr)
            why = "its release has no `cudaexplorer activity` yet, so update it first" if "invalid choice" in r.stderr \
                else f"the command failed (exit {r.returncode}), and the script's own output says why"
        else:
            activity = json.loads(r.stdout)
    except subprocess.TimeoutExpired:
        why = f"no answer within {FETCH_S} seconds"
    except (OSError, subprocess.SubprocessError) as exc:
        print(exc, file=sys.stderr)
        why = "ssh did not run, and the script's own output says why"
    except ValueError:
        pass                                    # not JSON: no document of ours
    if not why and not (isinstance(activity, dict) and activity.get("schema") == SCHEMA):
        why = f"it answered something other than {SCHEMA}"
    return {"name": studio["name"], "error": why} if why else {"name": studio["name"], "activity": activity}


def page(studios: list, watch: "int | None") -> str:
    """The whole page, with its data in it. `<` is escaped, so nothing a studio answered can end the data's element."""
    data = json.dumps({"fetched": time.time(), "studios": studios}).replace("<", "\\u003c")
    refresh = f'<meta http-equiv="refresh" content="{watch}">' if watch else ""
    return PAGE.replace("<!--REFRESH-->", refresh).replace("/*DATA*/", data)


def write(path: Path, text: str) -> None:
    """The file in one step, so a reload never reads half a page, and for this user's eyes alone (mode 600)."""
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".studio-activity-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("studios", nargs="+", type=target, metavar="[NAME=]HOST[:USER]")
    ap.add_argument("--via", type=host, metavar="HOST", help="reach each studio's box from this one, by its own ssh")
    ap.add_argument("--hours", type=int, default=24, choices=range(1, 721), metavar="1..720",
                    help="how far back the operations go (default 24)")
    ap.add_argument("--out", type=Path, default=Path.home() / "studio-activity.html", help="the file it writes")
    ap.add_argument("--watch", type=watch_seconds, metavar="SECONDS",
                    help="fetch again this often, until you stop it; the open page reloads itself")
    ap.add_argument("--open", action="store_true", help="open the page in your browser")
    a = ap.parse_args(argv)
    out = a.out.expanduser().resolve()
    opened = False
    while True:
        studios = [fetch(studio, a.hours, a.via) for studio in a.studios]
        write(out, page(studios, a.watch))
        for studio in studios:
            print(f"{studio['name']}: " + (studio.get("error") or f"{len(studio['activity']['operations'])} operations"))
        print(out, flush=True)
        if a.open and not opened:
            opened = webbrowser.open(out.as_uri())
        if not a.watch:
            return 1 if all("error" in studio for studio in studios) else 0
        time.sleep(a.watch)


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy"
      content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width, initial-scale=1">
<!--REFRESH-->
<title>Studio activity</title>
<style>
:root {
  color-scheme: light;
  --page: #f6f6f5; --surface: #ffffff; --line: #e4e4e2; --text: #191919; --muted: #666666;
  --gpu: #257de0; --queue: #f47230; --room: #00b894; --other: #b9b9b6; --good: #0aac23; --warn: #fbb315; --bad: #dc3c3d;
}
@media (prefers-color-scheme: dark) {
  :root {
    color-scheme: dark;
    --page: #111111; --surface: #191919; --line: #303030; --text: #efefef; --muted: #9c9c9c;
    --gpu: #338ced; --queue: #e76624; --room: #00a888; --other: #5c5c5c;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--text);
       font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1180px; margin: 0 auto; padding: 28px 20px 48px; }
header { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 20px; margin-bottom: 20px; }
h1 { font-size: 20px; margin: 0; }
h2 { font-size: 17px; margin: 36px 0 12px; }
h3 { font-size: 14px; margin: 0; }
.muted { color: var(--muted); }
.small { font-size: 13px; }
.ranges { margin-left: auto; display: flex; gap: 4px; }
button { font: inherit; font-size: 13px; color: var(--text); background: var(--surface); border: 1px solid var(--line);
         border-radius: 6px; padding: 4px 12px; cursor: pointer; }
button[aria-pressed="true"] { border-color: var(--gpu); box-shadow: inset 0 0 0 1px var(--gpu); }
.card { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 16px 18px; margin-bottom: 14px; }
.headline { display: flex; gap: 12px; align-items: flex-start; }
.headline p { margin: 0; }
.headline .first { font-size: 19px; line-height: 1.35; font-weight: 600; }
.state { flex: none; margin-top: 3px; width: 20px; height: 20px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 14px; margin-bottom: 14px; }
.tiles .card { margin: 0; }
.value { font-size: 26px; font-weight: 600; line-height: 1.25; }
.legend { display: flex; flex-wrap: wrap; gap: 4px 18px; margin: 6px 0 10px; font-size: 13px; color: var(--muted); }
.legend i { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 6px; }
.scroll { overflow-x: auto; }
svg text { fill: var(--muted); font-size: 12px; }
svg .name { fill: var(--text); font-size: 13px; }
svg .grid { stroke: var(--line); stroke-width: 1; }
svg g.op { outline: none; }
svg g.op:hover rect, svg g.op:focus rect { filter: brightness(1.15); }
table { border-collapse: collapse; width: 100%; font-size: 13.5px; }
th, td { text-align: right; padding: 6px 10px; border-bottom: 1px solid var(--line); white-space: nowrap;
         font-variant-numeric: tabular-nums; }
th { font-weight: 600; color: var(--muted); white-space: normal; vertical-align: bottom; line-height: 1.3; }
th:first-child, td:first-child { text-align: left; padding-left: 0; }
td.word, th.word { text-align: left; }
tr:last-child td { border-bottom: 0; }
th button { border: 0; background: none; padding: 0; color: inherit; font-weight: inherit; font-size: inherit;
            line-height: inherit; text-align: inherit; }
.flag { display: inline-flex; align-items: center; gap: 6px; }
.flag svg { width: 13px; height: 13px; margin: 0; }
#tip { position: fixed; pointer-events: none; display: none; background: var(--surface); border: 1px solid var(--line);
       border-radius: 8px; padding: 8px 12px; font-size: 13px; box-shadow: 0 4px 18px rgb(0 0 0 / .18); max-width: 320px; }
#tip b { display: block; }
footer { margin-top: 32px; max-width: 78ch; }
</style>
</head>
<body>
<main>
  <header>
    <h1>Studio activity</h1>
    <span class="muted small" id="when"></span>
    <div class="ranges" role="group" aria-label="How far back" id="ranges"></div>
  </header>
  <div id="studios"></div>
  <footer class="muted small">
    <p>This page names nobody and no kernel, but when only two or three people are online you may still guess who ran a
    row, and the studio's own door log on the box keeps account ids for 15 days.</p>
    <p>A person's number is drawn at random, and drawn again each day at midnight UTC and when the studio restarts, so
    it follows nobody to another day. A visitor without an account has none, and neither do they count as people or
    networks here.</p>
    <p>"Others" are the operations, anyone's, that were unfinished when one was submitted or came before it ended,
    whether or not they had to wait: GPU operations for a GPU operation, compiles and other work for the rest. The wait
    in the studio runs from an operation's arrival to its start, so it includes sending the source and starting a
    workspace that slept. A run that uses the GPU several times waits and computes in turns, so its bar can show only
    the waits before its first use, and the table has them all. A "–" is a time that was not measured.</p>
  </footer>
</main>
<div id="tip" role="status"></div>
<script type="application/json" id="data">/*DATA*/</script>
<script>
"use strict";
const DATA = JSON.parse(document.getElementById("data").textContent);
// the kinds of operation, and the ones that use no GPU
const KINDS = { run: "Run", time: "Perf timing", ncu: "NCU profile", ktime: "Warp timeline", trace: "CUDA trace",
  sass_trace: "SASS trace", compare: "Comparison", sweep: "Sweep", build_run: "Compile and run",
  patch_run: "SASS patch and run", climb: "Climb", compileiq: "CompileIQ", other: "Other GPU work", compile: "Compile",
  visitor_compile: "Visitor's compile", work: "Other work" };
const NO_GPU = ["compile", "visitor_compile", "work"];
// what an operation under way does or waits on, the waits that others' work can cause first
const STATES = { gpu_queue: "Waiting for the GPU", room: "Waiting for room in the studio", gpu: "On the GPU",
  gpu_call: "At the GPU, running or waiting", working: "Compiling or other work on the box",
  workspace: "Waiting for its person's earlier work" };
const ACTIONS = { start: "Opening a workspace", page: "Loading the page", install: "Installing a kernel",
  read: "Quick reads", build: "Compiles", action: "Runs and other actions", agent: "Agents' actions" };
// An operation is slow when it used the GPU, or the box, for USE_S with others under way, or waited WAIT_S for room in
// the studio and for the GPU; and very slow past the second number of each.
const USE_S = [60, 180], WAIT_S = [30, 120], QUIET_S = 300;

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter((child) => child != null));
  return node;
}
function svg(tag, attributes = {}, ...children) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  node.append(...children);
  return node;
}
const isNumber = (value) => typeof value === "number" && Number.isFinite(value);
function seconds(value) {
  if (!isNumber(value)) return "–";
  if (value < 9.95) return Math.round(value * 10) / 10 + " s";
  const whole = Math.round(value), minutes = Math.round(value / 60);
  if (whole < 100) return whole + " s";
  if (whole < 3600) return Math.floor(whole / 60) + " min " + whole % 60 + " s";
  return Math.floor(minutes / 60) + " h " + minutes % 60 + " min";
}
const plural = (n, one, many) => n + " " + (n === 1 ? one : many);
const span = (hours) => hours % 24 || hours < 48 ? plural(hours, "hour", "hours") : hours / 24 + " days";
const lately = (hours) => hours === 1 ? "the last hour" : "the last " + span(hours);
const clock = (t) => new Date(t).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
const day = (t) => new Date(t).toLocaleDateString([], { month: "short", day: "numeric" });
const moment = (t) => (new Date(t).toDateString() === new Date().toDateString() ? "" : day(t) + ", ") + clock(t);
function middle(values) {
  const sorted = values.filter(isNumber).sort((a, b) => a - b);
  return sorted.length ? sorted[Math.floor(sorted.length / 2)] : null;
}
const longest = (values) => values.filter(isNumber).reduce((a, b) => b > a ? b : a, 0);
const longestSeconds = (values) => values.some(isNumber) ? seconds(longest(values)) : "–";

// good, warn or bad as a shape and a color, always beside words that say it
const SHAPES = { good: ["circle", { cx: 10, cy: 10, r: 8 }], warn: ["path", { d: "M10 2 19 18H1Z" }],
                 bad: ["rect", { x: 2, y: 2, width: 16, height: 16, rx: 3 }] };
function icon(level, attributes = { class: "state" }) {
  const [tag, shape] = SHAPES[level];
  return svg("svg", { viewBox: "0 0 20 20", "aria-hidden": "true", ...attributes },
             svg(tag, { ...shape, fill: `var(--${level})` }));
}

const levelOf = (value, limits) => value >= limits[1] ? "bad" : value >= limits[0] ? "warn" : "good";
const RANK = ["bad", "warn", "good"];
const worst = (levels) => RANK.find((level) => levels.includes(level)) || "good";
const atOf = (record) => Date.parse(record.at.replace("Z", ":00Z"));
const kindOf = (record) => KINDS[record.kind] ? record.kind : "other";
const who = (record) => isNumber(record.person) ? "Person " + record.person : "–";
const operations = (n) => plural(n, "operation", "operations");

// one record of the log -> its time in milliseconds and its parts in seconds; an absent part is unknown, never 0
function operation(record) {
  const op = { at: atOf(record), kind: kindOf(record), who: who(record), outcome: record.outcome, room: record.room_s,
               start: record.start_s, queue: record.queue_s, gpu: record.gpu_s, gpuStart: record.gpu_start_s,
               gpuEnd: record.gpu_end_s, total: record.end_s };
  // how far its bar goes: one the studio's restart cut has no end
  op.drawn = [op.total, op.gpuEnd, op.gpuStart, op.start].find(isNumber);
  op.onGpu = !NO_GPU.includes(op.kind);
  // one the front turned away never started, so all its time was the wait in the studio
  if (!isNumber(op.start) && op.outcome !== "ok") op.start = op.room = op.total;
  if (isNumber(op.room) && isNumber(op.start)) op.workspace = Math.max(0, op.start - op.room);
  // a release that kept no wait for the GPU left it together with compiling
  op.unsplit = isNumber(op.gpu) && !isNumber(op.queue);
  if (isNumber(op.total) && isNumber(op.start) && !op.unsplit) {
    op.work = Math.max(0, op.total - op.start - (op.queue || 0) - (op.gpu || 0));
  }
  op.others = (record.others_ahead || 0) + (record.others_behind || 0);
  op.used = op.others ? (op.onGpu ? op.gpu : op.work) || 0 : 0;
  // the waits that others' work can cause, or all the time before the GPU when they were not told apart
  op.beforeGpu = op.unsplit && op.others > 0;
  op.waited = op.beforeGpu ? op.gpuStart || 0 : (op.room ?? op.start ?? 0) + (op.queue || 0);
  // only the day's newest lines tell the wait for room from the one for its person's earlier work, so another line's
  // long wait in the studio is flagged, but not as bad
  op.maybeOwn = !op.beforeGpu && !isNumber(op.room) && (op.start || 0) >= WAIT_S[0];
  const used = levelOf(op.used, USE_S);
  const waited = op.maybeOwn ? worst([levelOf(op.queue || 0, WAIT_S), "warn"]) : levelOf(op.waited, WAIT_S);
  op.level = worst([used, waited]);
  op.why = op.level === "good" ? "" : RANK.indexOf(waited) < RANK.indexOf(used)
    ? op.beforeGpu ? "Long before the GPU" : op.maybeOwn && waited === "warn" ? "Long wait or own work" : "Long wait"
    : op.onGpu ? "Long on the GPU" : "Long at work";
  return op;
}

// what worked longest and what waited longest among these -> a sentence each, none when nothing was slow
function trouble(ops) {
  const top = (key, list) => list.reduce((best, op) => !best || op[key] > best[key] ? op : best, null);
  // a wait that may be for its person's own work is named only when no other wait was long
  const sure = ops.filter((op) => !op.maybeOwn && op.waited >= WAIT_S[0]);
  const used = top("used", ops), waited = top("waited", sure.length ? sure : ops), out = [];
  const beside = (op) => op.others ? `, with ${plural(op.others, "other operation", "other operations")} under way.` : ".";
  if (used && used.used >= USE_S[0]) {
    out.push(`${KINDS[used.kind]} at ${moment(used.at)} ` + (used.onGpu ? "used the GPU for " : "worked for ") +
             seconds(used.used) + beside(used));
  }
  if (waited && waited.waited >= WAIT_S[0]) {
    const studio = "in the studio" + (waited.maybeOwn ? " (maybe for its person's own work)" : "");
    const waits = [[waited.room ?? waited.start, studio], [waited.queue, "for the GPU"]].filter(([s]) => s >= 1);
    out.push(`${KINDS[waited.kind]} at ${moment(waited.at)} ` + (waited.beforeGpu
      ? `took ${seconds(waited.waited)} to reach the GPU, compiling and its person's own earlier work included`
      : "waited " + waits.map(([s, what]) => `${seconds(s)} ${what}`).join(" and ")) + beside(waited));
  }
  return out;
}

// what runs now -> its rows, worst first, and the [level, sentence] pairs about who waits for what
function present(now) {
  const rows = now.operations.map((record) => ({ ...record, at: atOf(record), kind: kindOf(record), who: who(record) }));
  const inState = (...states) => rows.filter((row) => states.includes(row.state));
  const DOING = { gpu: "on the GPU", gpu_call: "at the GPU, running or waiting,", working: "at work on the box" };
  const found = [], forGpu = inState("gpu_queue"), forRoom = inState("room"), busy = inState(...Object.keys(DOING));
  const most = (list) => longest(list.map((row) => row.state_s));
  const top = (list) => list.reduce((best, row) => !best || (row.state_s || 0) > (best.state_s || 0) ? row : best, null);
  const people = (list) => {
    const numbers = new Set(list.map((row) => row.person).filter(isNumber));
    return list.every((row) => isNumber(row.person)) ? ` of ${plural(numbers.size, "person", "people")}` : "";
  };
  // a long one is a finding when anything else runs or waits beside it
  for (const row of busy) row.level = rows.length > 1 ? levelOf(row.state_s || 0, USE_S) : "good";
  for (const row of [...forGpu, ...forRoom]) row.level = levelOf(row.state_s || 0, WAIT_S);
  for (const row of rows) row.level ??= "good";
  const doing = (row) => `${KINDS[row.kind]} has been ${DOING[row.state]} for ${seconds(row.state_s)}`;
  const wait = (list, what, holder) => {
    if (!list.length) return;
    const waiting = `${operations(list.length)}${people(list)} ${list.length === 1 ? "waits" : "wait"} ${what}, the ` +
      `longest for ${seconds(most(list))}`;
    if (holder) Object.assign(holder, { behind: list.length, level: worst([holder.level, levelOf(most(list), WAIT_S)]) });
    found.push([worst([levelOf(most(list), WAIT_S), holder ? holder.level : "good"]),
                holder ? `${doing(holder)}, and ${waiting}.` : waiting + "."]);
  };
  wait(forGpu, "for the GPU", top(inState("gpu")));             // the box has one GPU, and only `gpu` says who is on it
  wait(forRoom, "for room in the studio", null);
  const slow = top(busy.filter((row) => row.level !== "good" && !row.behind));
  if (slow) found.push([slow.level, `${doing(slow)}, with ${plural(rows.length - 1, "other operation", "other operations")} under way.`]);
  found.sort(([a], [b]) => RANK.indexOf(a) - RANK.indexOf(b));
  rows.sort((a, b) => RANK.indexOf(a.level) - RANK.indexOf(b.level) || (b.behind || 0) - (a.behind || 0) ||
                      (b.for_s || 0) - (a.for_s || 0));
  const waiting = [...forGpu, ...forRoom, ...inState("workspace")];
  // `calls` may run or wait: their serve says no more than that the GPU has them
  return { rows, found, waiting, onGpu: inState("gpu").length, calls: inState("gpu_call").length, longest: most(waiting) };
}

function headline(ops, all, activity) {
  const { seats, front, now } = activity, past = trouble(ops), live = now && present(now);
  const found = live ? [...live.found] : [];
  if (!now) found.push(["warn", `What runs now is not known: ${activity.now_unread || "the studio's release does not say"}.`]);
  if (!front) found.push(["warn", "The studio gives no counts of its waits: " + activity.front_unread + "."]);
  else if (Date.parse(activity.at) / 1000 - front.current.until > QUIET_S) {
    found.unshift(["bad", `The studio last wrote its counts at ${moment(front.current.until * 1000)}, so it may be down.`]);
  }
  if (seats && seats.waiting > 0) {
    found.push(["warn", `${plural(seats.waiting, "person is", "people are")} in line for a seat.`]);
  }
  const lines = found.map(([, line]) => line);
  if (live && !live.found.length) {
    lines.unshift(!live.rows.length ? "Nothing runs now." : `${operations(live.rows.length)} under way now, ` + (live.calls
      ? `of which ${plural(live.calls, "is", "are")} at the GPU, running or waiting.`
      : "and none waits for room or the GPU."));
  }
  const earlier = past.length ? past : trouble(all);
  lines.push(...(earlier.length ? earlier.map((line) => "Earlier: " + line)
                                : [`Nothing finished slow in ${lately(activity.hours)}.`]));
  return el("div", { className: "card headline" }, icon(worst(found.map(([level]) => level))),
            el("div", {}, ...lines.map((line, i) => el("p", { className: i ? "muted" : "first", textContent: line }))));
}

// the operations under way, the worst first
function underWay({ rows }) {
  const flag = (row) => row.level === "good" ? STATES[row.state]
    : el("span", { className: "flag" }, icon(row.level), STATES[row.state]);
  return el("div", { className: "card" }, el("h3", { textContent: "Now" }), rows.length ? table([
    { head: "Who", cell: (row) => row.who },
    { head: "What", word: true, cell: (row) => KINDS[row.kind] },
    { head: "State", word: true, cell: flag },
    { head: "For", cell: (row) => seconds(row.state_s) },
    { head: "Waiting for it", cell: (row) => row.behind ? operations(row.behind) : "–" },
    { head: "Submitted", cell: (row) => moment(row.at) },
    { head: "Total so far", cell: (row) => seconds(row.for_s) },
    { head: "Others", cell: (row) => String((row.others_ahead || 0) + (row.others_behind || 0)) }], rows)
    : el("p", { className: "muted small", textContent: "Nothing runs." }));
}

function tile(label, value, note) {
  return el("div", { className: "card" }, el("div", { className: "muted small", textContent: label }),
            el("div", { className: "value", textContent: value }),
            el("div", { className: "muted small", textContent: note || "" }));
}

const tip = document.getElementById("tip");
function showTip(op, x, y) {
  const row = (label, value) => el("div", { textContent: label + ": " + value });
  tip.replaceChildren(...[el("b", { textContent: KINDS[op.kind] + ", " + moment(op.at) + (op.why ? ". " + op.why : "") }),
    row("Who", op.who), row("Waited in the studio", seconds(op.start)),
    isNumber(op.workspace) && row("Of that, for its person's earlier work", seconds(op.workspace)),
    op.onGpu && row("Waited for the GPU", seconds(op.queue)), row("Compiling and other work", seconds(op.work)),
    op.onGpu && row("On the GPU", seconds(op.gpu)),
    row("From submission to end", seconds(op.total)), row("Others under way", op.others), row("Ended", op.outcome)]
    .filter(Boolean));
  tip.style.display = "block";
  tip.style.left = Math.max(8, Math.min(x + 14, innerWidth - tip.offsetWidth - 8)) + "px";
  tip.style.top = Math.max(8, Math.min(y + 14, innerHeight - tip.offsetHeight - 8)) + "px";
}
const hideTip = () => { tip.style.display = "none"; };

// the parts of an operation as [from, to, color], in seconds after its submission
function parts(op) {
  const start = op.start ?? 0, gpu = op.gpuStart ?? op.drawn, end = op.gpuEnd ?? gpu;
  // the GPU's queue stands right before the first use, where a run that uses the GPU once waited
  const queue = Math.max(start, gpu - (op.queue || 0));
  return [[0, start, "room"], [start, queue, op.unsplit ? "line" : "other"], [queue, gpu, "queue"], [gpu, end, "gpu"],
          [end, op.drawn, "other"]]
    .filter(([from, to]) => to > from);
}

// the times on the axis: a round step of the viewer's own clock, from their own midnight
function ticks(from, to) {
  const MINUTE = 60000, DAY = 1440 * MINUTE;
  const step = [5, 10, 30, 60, 180, 360, 720, 1440, 2880, 7200].map((m) => m * MINUTE).find((s) => (to - from) / s <= 8);
  const at = new Date(from), out = [];
  at.setHours(0, 0, 0, 0);
  while (at < to) {
    if (at >= from) out.push([+at, step >= DAY ? day(at) : clock(at)]);
    if (step >= DAY) at.setDate(at.getDate() + step / DAY);
    else at.setTime(+at + step);
  }
  return out;
}

// one lane for each kind, its overlapping operations stacked in rows
function timeline(ops, from, to) {
  const LEFT = 150, WIDTH = 1140, ROW = 14, GAP = 14, TOP = 24, LEAST = 5;
  const x = (t) => LEFT + (Math.min(Math.max(t, from), to) - from) / (to - from) * (WIDTH - LEFT - 16);
  const marks = [], names = [];
  let y = TOP;
  for (const kind of Object.keys(KINDS)) {
    const rowEnds = [], lane = ops.filter((op) => op.kind === kind);
    if (!lane.length) continue;
    for (const op of lane) {
      const left = x(op.at), right = Math.max(left + LEAST - 1, x(op.at + (op.drawn || 0) * 1000));
      const flagged = op.level !== "good";
      let row = rowEnds.findIndex((end) => end <= left);
      if (row < 0) row = rowEnds.push(0) - 1;
      rowEnds[row] = right + (flagged ? 16 : 2);
      const top = y + row * ROW;
      const group = svg("g", { class: "op", tabindex: "0", role: "img", "aria-label":
        `${KINDS[kind]} at ${moment(op.at)}, ${seconds(op.total)}${op.why ? ", " + op.why : ""}` });
      const bar = (l, r, color) => group.append(svg("rect", { x: l, y: top, width: Math.max(1, r - l), height: ROW - 4,
                                                              rx: 2, fill: `var(--${color})` }));
      const own = parts(op);
      if (right - left <= LEAST) {              // too short to show its parts: the color of its longest
        bar(left, right, own.length ? own.reduce((a, b) => b[1] - b[0] > a[1] - a[0] ? b : a)[2] : "other");
      } else {
        for (const [a, b, color] of own) {
          const l = x(op.at + a * 1000), r = x(op.at + b * 1000);
          if (r - l >= 1) bar(l, r < right ? r - 1 : r, color);
        }
      }
      if (flagged) group.append(icon(op.level, { x: right + 3, y: top, width: 10, height: 10 }));
      // a target larger than the mark
      group.append(svg("rect", { x: left - 3, y: top - 2, width: right - left + (flagged ? 18 : 6), height: ROW,
                                 fill: "transparent" }));
      group.addEventListener("pointermove", (event) => showTip(op, event.clientX, event.clientY));
      group.addEventListener("pointerleave", hideTip);
      group.addEventListener("focus", () => { const box = group.getBoundingClientRect(); showTip(op, box.left, box.bottom); });
      group.addEventListener("blur", hideTip);
      marks.push(group);
    }
    const name = svg("text", { x: 0, y: y + ROW - 4, class: "name" });
    name.textContent = KINDS[kind];
    names.push(name);
    y += rowEnds.length * ROW + GAP;
  }
  const axis = ticks(from, to).flatMap(([t, text]) => {
    const label = svg("text", { x: x(t), y: 12, "text-anchor": x(t) > WIDTH - 46 ? "end" : "middle" });
    label.textContent = text;
    return [svg("line", { x1: x(t), x2: x(t), y1: 18, y2: y - GAP + 4, class: "grid" }), label];
  });
  return svg("svg", { viewBox: `0 0 ${WIDTH} ${y}`, width: "100%", style: `min-width:760px;max-height:${y}px`,
                      role: "group", "aria-label": "Operations over time" }, ...axis, ...names, ...marks);
}

function legend(ops) {
  const key = (color, text) => el("span", {}, Object.assign(el("i"), { style: `background:var(--${color})` }), text);
  return el("div", { className: "legend" }, key("room", "Waiting in the studio"),
            key("other", "Compiling, and other work on the box"), key("queue", "Waiting for the GPU"),
            key("gpu", "From its first use of the GPU to its last"),
            ops.some((op) => op.unsplit) ? key("line", "Compiling or waiting for the GPU, not told apart then") : null);
}

function table(columns, rows) {
  const head = el("tr", {}, ...columns.map((column) => el("th", { className: column.word ? "word" : "" }, column.head)));
  return el("div", { className: "scroll" }, el("table", {}, el("thead", {}, head),
    el("tbody", {}, ...rows.map((row) => el("tr", {}, ...columns.map((column) =>
      el("td", { className: column.word ? "word" : "" }, column.cell(row))))))));
}

// the range, the order of the table and whether it is whole, kept in the address so that a reload keeps them
const SHOWN = 15, ORDERS = ["total", "at", "start", "queue", "work", "gpu", "others"];
const [, keptHours, keptOrder, keptAll] = location.hash.match(/^#(\d+)-(\w+)-([01])$/) || [];
let hours = Number(keptHours) || 0, order = ORDERS.includes(keptOrder) ? keptOrder : "total", whole = keptAll === "1";
function choose(change) {
  change();
  location.replace(`#${hours}-${order}-${whole ? 1 : 0}`);
  draw();
}
function slowest(ops) {
  const sorter = (key, text) => {
    const button = el("button", { type: "button", textContent: text + (order === key ? " ↓" : "") });
    button.addEventListener("click", () => choose(() => { order = key; }));
    return button;
  };
  const sorted = [...ops].sort((a, b) => (b[order] ?? -1) - (a[order] ?? -1));
  const card = el("div", { className: "card" }, el("h3", { textContent: order === "total" ? "Finished, slowest first" : "Finished" }),
    table([
      { head: "Who", cell: (op) => op.who },
      { head: "What", word: true, cell: (op) => KINDS[op.kind] },
      { head: "", word: true, cell: (op) => op.why ? el("span", { className: "flag" }, icon(op.level), op.why) : "" },
      { head: sorter("at", "Submitted"), cell: (op) => moment(op.at) },
      { head: sorter("start", "Wait in the studio"), cell: (op) => op.workspace >= 1
        ? el("span", {}, seconds(op.start), el("span", { className: "muted small", textContent:
            ` (${seconds(op.workspace)} for own work)` })) : seconds(op.start) },
      { head: sorter("queue", "Wait for the GPU"), cell: (op) => op.onGpu ? seconds(op.queue) : "–" },
      { head: sorter("work", "Compile, other"), cell: (op) => seconds(op.work) },
      { head: sorter("gpu", "On the GPU"), cell: (op) => op.onGpu ? seconds(op.gpu) : "–" },
      { head: sorter("total", "Total"), cell: (op) => seconds(op.total) },
      { head: sorter("others", "Others"), cell: (op) => String(op.others) },
      { head: "Ended", word: true, cell: (op) => op.outcome }], whole ? sorted : sorted.slice(0, SHOWN)));
  if (sorted.length > SHOWN) {
    const more = el("button", { type: "button", textContent: whole ? "Show fewer" : `Show all ${sorted.length}` });
    more.addEventListener("click", () => choose(() => { whole = !whole; }));
    card.append(more);
  }
  return card;
}

function byKind(ops) {
  const kinds = Object.keys(KINDS).map((kind) => ops.filter((op) => op.kind === kind)).filter((group) => group.length);
  const pair = (group, key) => {
    const values = group.map((op) => op[key]);
    return values.some(isNumber) ? `${seconds(middle(values))} / ${seconds(longest(values))}` : "–";
  };
  kinds.sort((a, b) => longest(b.map((op) => op.total)) - longest(a.map((op) => op.total)));
  return el("div", { className: "card" }, el("h3", { textContent: "By kind (typical / longest)" }), table([
    { head: "What", cell: (group) => KINDS[group[0].kind] },
    { head: "How many", cell: (group) => String(group.length) },
    { head: "Wait in the studio", cell: (group) => pair(group, "start") },
    { head: "Wait for the GPU", cell: (group) => pair(group, "queue") },
    { head: "Compile, other", cell: (group) => pair(group, "work") },
    { head: "On the GPU", cell: (group) => pair(group, "gpu") },
    { head: "Total", cell: (group) => pair(group, "total") },
    { head: "Failed or refused", cell: (group) =>
        String(group.filter((op) => op.outcome === "failed" || op.outcome === "refused").length) }], kinds));
}

function waits(period) {
  const kinds = Object.keys(ACTIONS).filter((kind) => period.lets[kind] || period.refused[kind]);
  const names = { too_fast: "came too fast", person_hour_budget: "went past an hourly budget" };
  const refusals = Object.keys(names).filter((code) => period.requests_refused[code] > 0);
  return el("div", { className: "card" },
    el("h3", { textContent: "Waits for room in the studio, every action" }),
    el("p", { className: "muted small", textContent:
      `Counted from ${moment(period.since * 1000)}, when the studio last started, to ${moment(period.until * 1000)}` }),
    table([
      { head: "What", cell: (kind) => ACTIONS[kind] },
      { head: "Let through", cell: (kind) => String(period.lets[kind] || 0) },
      { head: "Waited over 0.5 s", cell: (kind) => String(period.waited[kind] || 0) },
      { head: "Refused for room", cell: (kind) => String(period.refused[kind] || 0) },
      { head: "Typical wait", cell: (kind) => seconds(period.wait_p50_s[kind]) },
      { head: "1 in 20 waited at least", cell: (kind) => seconds(period.wait_p95_s[kind]) }], kinds),
    refusals.length ? el("p", { className: "small", textContent: "Also refused: " + refusals.map((code) =>
      `${plural(period.requests_refused[code], "request", "requests")} that ${names[code]}`).join(", ") + "." }) : null);
}

function studioSection(studio) {
  const section = el("section");
  if (DATA.studios.length > 1) section.append(el("h2", { textContent: studio.name }));
  if (studio.error) {
    section.append(el("div", { className: "card headline" }, icon("bad"),
      el("p", { className: "first", textContent: "Not fetched: " + studio.error })));
    return section;
  }
  const { activity } = studio, to = Date.parse(activity.at), from = to - hours * 3600000;
  const all = activity.operations.map(operation);
  const ops = all.filter((op) => op.at + (op.drawn || 0) * 1000 >= from);       // it ended in the range
  const { seats, front, now } = activity, live = now && present(now), why = now ? "" : "not known";
  // the studio has counted for less than an hour after a restart
  const hour = now && to - Date.parse(now.since) < 3600000 ? `since ${moment(Date.parse(now.since))}` : "in the last hour";
  const active = (counts) => [now ? String(counts["5"] ?? "–") : "–", now ? `in 5 minutes, ${counts["60"] ?? "–"} ${hour}` : why];
  section.append(headline(ops, all, activity), el("div", { className: "tiles" },
    tile("People active", ...active(now && now.people)),
    tile("Networks active", ...active(now && now.networks)),
    tile("People in a seat", seats ? `${seats.seated} of ${seats.seats}` : "–",
         seats ? (seats.waiting ? `${seats.waiting} in line` : "nobody in line") : activity.no_seats),
    tile("Waiting now", live ? `${live.waiting.length} of ${live.rows.length}` : "–",
         live ? (live.waiting.length ? `the longest for ${seconds(live.longest)}` : `${live.onGpu} on the GPU`) +
                (live.calls ? `; ${live.calls} more running or waiting at the GPU` : "") : why),
    tile("Finished", ops.length.toLocaleString(), "in " + lately(hours)),
    tile("GPU time used", seconds(ops.reduce((sum, op) => sum + (op.gpu || 0), 0)), "by those"),
    tile("Longest wait", ops.length ? seconds(longest(ops.map((op) => op.waited))) : "–", "in the studio and for the GPU"),
    tile("Longest on the GPU", longestSeconds(ops.map((op) => op.gpu)), "in " + lately(hours))));
  if (live) section.append(underWay(live));
  if (ops.length) {
    section.append(el("div", { className: "card" }, el("h3", { textContent: "When each ran" }), legend(ops),
                      el("div", { className: "scroll" }, timeline(ops, from, to))), slowest(ops), byKind(ops));
  }
  if (activity.operations_incomplete) {
    section.append(el("p", { className: "small", textContent: "Some older operations are missing: there were more than " +
      "fit on this page, or a day's log was full or could not be read." }));
  }
  if (front) section.append(waits(front.current));
  return section;
}

function draw() {
  const fetched = Math.max(1, ...DATA.studios.map((studio) => studio.activity ? studio.activity.hours : 1));
  const choices = [1, 6, 24, 168, 720].filter((n) => n < fetched).concat(fetched);
  if (!choices.includes(hours)) {                               // the shortest range with an operation in it
    const busy = (n) => DATA.studios.some((studio) => studio.activity && studio.activity.operations.some((op) =>
      operation(op).at >= Date.parse(studio.activity.at) - n * 3600000));
    hours = choices.find(busy) || fetched;
  }
  document.getElementById("ranges").replaceChildren(...choices.map((n) => {
    const button = el("button", { type: "button", textContent: span(n) });
    button.setAttribute("aria-pressed", String(n === hours));
    button.addEventListener("click", () => choose(() => { hours = n; }));
    return button;
  }));
  hideTip();
  document.getElementById("studios").replaceChildren(...DATA.studios.map(studioSection));
}
function age() {
  const s = Math.max(0, Date.now() / 1000 - DATA.fetched);
  document.getElementById("when").textContent = `Fetched at ${clock(DATA.fetched * 1000)}, ${seconds(Math.floor(s))} ago`;
}
draw();
age();
setInterval(age, 5000);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
