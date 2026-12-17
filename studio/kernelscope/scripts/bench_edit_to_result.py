"""Edit-to-result samples from a live KernelScope page, driven the way a person drives it with auto on.

A headless Chromium opens the page (through a self-host door when given), creates a scratch
kernel from a catalog template with the page's own kernel_new, arms the build loop's "then" step, and makes
each edit with SrcView.setText, which is a real Monaco edit, so the page's own auto trigger, debounce, build,
inline-SASS patch and armed run do the work. Nothing calls an op the page would not call.

Scenarios (each sample is one edit or one press):
  a        only the text inside the __sass__ block changes (sass_playground)
  b        a CUDA line outside the block changes (sass_playground)
  b_plain  a CUDA edit on a kernel with no __sass__ block (empty), where a run may ride the build
  c        Build pressed with the source unchanged (sass_playground)
  c_plain  Build pressed with the source unchanged (empty)
Every edit (a, b, b_plain) puts a fresh random constant into the code, so each sample's machine code is bytes the
serve has not seen: a person's edit is new bytes nearly every time, and bytes seen before are answered from the
nvdisasm listing store, which skips the oracle gate's nvdisasm run. A press (c, c_plain) sends the bytes the last
edit already built, as a person's press of Build does.
The armed mode (--modes) is the build loop's "then": run, time, ktime, trace, sass_trace or profile.

Every sample keeps the page's own evidence: each settled BuildProfile record (kernelscope/build-profile@2),
the kscope:loop and kscope:result events, and for every /api/ reply the timing fields the serve wrote
(timings, timings.host, phase_a_stages, the inline-SASS timings_ms, serve_ms and verification, the run's
execution.worker_timings). The summary splits each sample into stages from those fields only.

Secrets are read by path and never printed: --door-token is a self-host studio.json (its "owner") or a file
holding the token alone.

Output is JSON Lines, one record per sample; --summary prints a stage table from such a file.
"""
from __future__ import annotations

import argparse
import json
import re
import secrets
import sys
import time
from pathlib import Path

TEMPLATES = {"a": "sass_playground", "b": "sass_playground", "c": "sass_playground",
             "b_plain": "empty", "c_plain": "empty"}
# a: one line the bench owns inside the block, after the shared load; it writes $u[3], which no template
# line writes, so the other slots keep their values. Its immediate is fresh in every sample.
SASS_ANCHOR = "LDS $u[2], [$s+0x4]"
SASS_LINE = re.compile(r"\n\s*IADD3 \$u\[3\], PT, PT, \$imax, 0x[0-9a-f]+, RZ +// bench: new bytes")
# b: the shared array's fill, before the block, with a fresh constant the compiler must keep and a half conversion
# from the toolkit's cuda_fp16.h, so the build's line rows reach a library header, which costs the build more
CUDA_LINE = re.compile(r"sm\[lane\] = 0x5000u \+ lane[^;\n]*;")
CUDA_HEADER = "#include <cuda_fp16.h>\n"
# b_plain: change the empty kernel's output constant.
PLAIN_LINE = re.compile(r"out\[i\] = [^;]+;")
MODES = ("none", "run", "time", "ktime", "trace", "sass_trace", "profile")
# kscope:result kinds per armed mode (sassedit.js announceResult, livearmed.js runTrace)
RESULT_KIND = {"run": ("run",), "time": ("time", "run"), "ktime": ("ktime",), "profile": ("ncu",),
               "sass_trace": ("sass_trace",), "trace": ("cuda_trace",)}

# Collects the page's own events on its monotonic clock; installed before any page script runs.
PROBE = """
(() => {
  const P = window.__bench = {events: [], settled: [], inflight: 0, lastNet: performance.now()};
  const ev = (type, detail) => P.events.push({type, t: performance.now(), detail});
  document.addEventListener("kscope:result", (e) => {
    const d = e.detail || {}, p = d.payload || {};
    ev("result", {kind: d.kind, ok: p.ok !== false, error: p.error || null, stage: p.stage || null});
    // the paint: two animation frames after the result is handed to the panes
    requestAnimationFrame(() => requestAnimationFrame(() => ev("result_painted", {kind: d.kind})));
  });
  document.addEventListener("kscope:loop", (e) => ev("loop", JSON.parse(JSON.stringify(e.detail || {}))));
  document.addEventListener("kscope:dispatch-settled", (e) => {
    const d = e.detail || {};
    P.settled.push({t: performance.now(), id: d.id, verb: d.verb, profile: d.result && d.result.profile});
  });
  for (const k of ["kscope:inline-sass", "kscope:inline-sass-patching"])
    document.addEventListener(k, (e) => ev(k.slice(7), {phase: (e.detail || {}).phase || null}));
})();
"""


def read_token(path):
    text = Path(path).read_text().strip()
    if text.startswith("{"):
        return json.loads(text)["owner"]
    return text


# The timing fields a reply carries, by the producer that writes them (docs: stages.py, dispatch.py,
# recompile_phased.py, inline_sass_ops.py, mcp_result.py). Everything else in the reply is dropped.
def reply_timings(op, body):
    if not isinstance(body, dict):
        return None
    keep = {"ok": body.get("ok"), "stage": body.get("stage"), "code": body.get("code"),
            "error": (str(body.get("error"))[:300] if body.get("error") else None)}
    for k in ("server_ms", "elapsed_ms", "phase_a_elapsed_ms", "upgrade_wait_ms", "eager", "memo",
              "memo_skip_why", "body_only", "body_only_why", "panes_unchanged", "verified", "identical",
              "phase_a_stages", "timings_ms", "serve_ms", "snapshot_ms", "verification", "run_ms"):
        if k in body:
            keep[k] = body[k]
    t = body.get("timings")
    if isinstance(t, dict):
        keep["timings"] = {k: t.get(k) for k in ("total_ms", "rollup", "bar", "other_ms", "path",
                                                 "counters", "host", "phases") if k in t}
    er = body.get("early_run")
    if isinstance(er, dict):
        keep["early_run"] = {"state": er.get("state"), "why": er.get("why")}
    ex = body.get("execution")
    if isinstance(ex, dict):
        # the KernelBox batch envelope's timings and the item's own
        keep["execution"] = {k: ex.get(k) for k in ("transport", "worker_timings", "duration_s",
                                                    "queue_wait_s", "handler_duration_s", "worker_s",
                                                    "server_s", "backend_s", "handoff_s", "clock_sample_s",
                                                    "seed_memo_s", "batch_glue_s") if k in ex}
    run = body.get("run")
    if isinstance(run, dict):
        keep["run"] = reply_timings("sassrun", run)
    for side in ("original", "patched"):
        s = body.get(side)
        if isinstance(s, dict) and "worker_timings" in s:
            keep.setdefault("sides", {})[side] = {"worker_timings": s.get("worker_timings")}
    return keep


def parse_reply(text):
    """A reply body as JSON, or None when it is not JSON."""
    try:
        return json.loads(text)
    except ValueError:
        return None


class Bench:
    def __init__(self, args, pw):
        self.args = args
        launch = []
        if args.resolve:
            host, ip = args.resolve.split("=", 1)
            launch.append(f"--host-resolver-rules=MAP {host} {ip}")
        self.browser = pw.chromium.launch(args=launch)
        self.base = args.base if args.base.endswith("/") else args.base + "/"
        self.ctx = self.browser.new_context(ignore_https_errors=args.insecure,
                                            viewport={"width": 1500, "height": 950})
        self.ctx.add_init_script(PROBE)
        self.replies = []
        self.page = None

    def sign_in(self):
        """The door's sign-in, as the owner (--door-token) or as a person with a one-use code (--door-code)."""
        if self.args.door_token:
            body = {"token": read_token(self.args.door_token)}
        elif getattr(self.args, "door_code", None):
            body = {"code": Path(self.args.door_code).read_text().strip()}
        else:
            return
        door = self.args.door_url or self.base.rsplit("/lineinfo/", 1)[0] + "/"
        origin = "/".join(door.split("/")[:3])
        r = self.ctx.request.post(door + "_kg/login", data=json.dumps(body),
                                  headers={"Content-Type": "application/json", "Origin": origin})
        if r.status != 200:
            raise SystemExit(f"door sign-in answered {r.status}")

    def open(self):
        page = self.page = self.ctx.new_page()
        page.set_default_timeout(120_000)
        page.on("response", self._on_response)
        page.goto(self.base + "index.html", wait_until="domcontentloaded")
        page.wait_for_function("window.KSettings && window.SrcView && window.LiveEdit && window.BuildProfile")

    def _on_response(self, resp):
        """Every /api/ reply but the status poll's: a POST under its op's name, a GET (the kernel list after a
        build, the page's polls) as get:<op>, with the reply's size."""
        url = resp.url
        if "/api/" not in url or url.split("?", 1)[0].endswith("/api/status"):
            return
        op = url.split("/api/", 1)[1].split("?", 1)[0]
        if resp.request.method != "POST":
            op = "get:" + op.split("/", 1)[0]      # a GET's name is its first path segment, never its arguments
        size = None
        try:
            text = resp.text()
            size = len(text.encode())
            body = parse_reply(text)
        except Exception as e:          # a body the page aborted (a superseded build)
            body = {"ok": None, "error": f"unread: {type(e).__name__}"}
        timing = resp.request.timing
        try:
            sent = json.loads(resp.request.post_data or "{}")
        except ValueError:
            sent = None
        self.replies.append({"op": op, "wall": time.time(), "status": resp.status,
                             "start_epoch": timing.get("startTime"),
                             "req_keys": sorted(sent) if isinstance(sent, dict) else None,
                             "browser_ms": round(timing.get("responseEnd", -1), 1), "bytes": size,
                             "reply": reply_timings(op, body)})

    def post(self, op, body):
        """An op through the page's own fetch, as the page sends it."""
        return self.page.evaluate("""async ([op, body]) => {
            const r = await fetch("api/" + op, {method: "POST", headers: {"Content-Type": "application/json"},
                                                body: JSON.stringify(body)});
            try { return await r.json(); } catch (e) { return {ok: false, status: r.status}; }
        }""", [op, body])

    def make_kernel(self, template, name):
        """The catalog's "+ New" dialog, clicked the way a person does: it creates the kernel with
        kernel_new, refreshes the picker and opens the kernel."""
        page = self.page
        page.wait_for_selector("#ksNewBtn:not([hidden])", state="visible")
        page.click("#ksNewBtn")
        page.click(f'#kcNew .kc-card[data-start="{template}"]')
        page.fill("#kcNewName", name)
        t = time.time()
        page.click("#kcNewCreate")
        # opened, or the dialog's status line says why not (catalog.js setNewBusy with an error)
        page.wait_for_function(
            """(n) => (window.LiveEdit && LiveEdit.subject && (LiveEdit.subject() || {}).name === n
                       && LiveEdit.editable() && SrcView.isReady() && !LiveEdit.isBusy())
                      || (document.getElementById('kcNew') || {}).open && !/Building/.test(
                         (document.getElementById('kcNewStatus') || {}).textContent || 'Building')""",
            arg=name, timeout=self.args.timeout * 1000)
        if (page.evaluate("() => (LiveEdit.subject() || {}).name") != name):
            why = page.evaluate("() => (document.getElementById('kcNewStatus') || {}).textContent || ''")
            page.click("#kcNewCancel")
            return {"ok": False, "create_s": round(time.time() - t, 2), "error": why[:600]}
        return {"ok": True, "create_s": round(time.time() - t, 2)}

    def arm(self, mode):
        self.page.evaluate("""([mode, idle]) => {
            if (idle !== null) KSettings.set('edit.idleSeconds', idle);
            KSettings.set('edit.then', mode === 'none' ? '' : mode);
            const cb = document.getElementById('edAuto');
            if (cb && !cb.checked) { cb.checked = true; cb.dispatchEvent(new Event('change')); }
        }""", [mode, self.args.idle])

    def quiet(self, ms=1500, cap_s=600):
        """Until the page is idle: no build, no busy launch panel, no dispatch open for `ms`."""
        self.page.wait_for_function("""(ms) => {
            const P = window.__bench, now = performance.now();
            const busy = (window.LiveEdit && LiveEdit.isBusy && LiveEdit.isBusy()) ||
                         (window.LaunchPanel && LaunchPanel.isBusy && LaunchPanel.isBusy()) ||
                         (window.BuildProfile && BuildProfile.clockId && BuildProfile.clockId() != null);
            if (busy) { P.idleSince = null; return false; }
            if (P.idleSince == null) P.idleSince = now;
            return now - P.idleSince >= ms;
        }""", arg=ms, timeout=cap_s * 1000, polling=100)

    def sample(self, scenario, mode):
        page = self.page
        self.quiet()
        page.evaluate("() => { const P = window.__bench; P.events.length = 0; P.settled.length = 0; }")
        self.replies = []
        if scenario in ("c", "c_plain"):
            t0 = page.evaluate("() => { const t = performance.now(); document.getElementById('edGo').click();"
                               " return t; }")
        else:
            edited = edit_source(scenario, page.evaluate("() => SrcView.getText()"), secrets.randbits(31))
            t0 = page.evaluate("(s) => { const t = performance.now(); SrcView.setText(s); return t; }", edited)
        want = RESULT_KIND.get(mode)
        deadline = time.time() + self.args.timeout
        while time.time() < deadline:
            page.wait_for_timeout(200)
            ev = page.evaluate("() => window.__bench.events.map(e => [e.type, (e.detail||{}).kind || null])")
            looped = any(t == "loop" for t, _ in ev)
            got = (not want) or any(t == "result_painted" and k in want for t, k in ev)
            if looped and got:
                break
            if looped and want:     # the loop ended without the armed result: refused, dropped or stale
                page.wait_for_timeout(2000)
                break
        else:
            looped = False
        self.quiet(ms=800)
        page.wait_for_timeout(500)   # the last dispatch's QUIET_MS settle
        probe = page.evaluate("() => JSON.parse(JSON.stringify(window.__bench))")
        return {"t0": t0, "timed_out": not looped, "events": probe["events"], "settled": probe["settled"],
                "replies": self.replies}

    def measure(self, scenario, mode, n):
        """One sample as a record on the epoch clock, with its stage summary."""
        epoch0 = time.time() * 1000
        raw = self.sample(scenario, mode)
        origin = self.page.evaluate("() => performance.timeOrigin")
        rec = {"schema": "kernelscope/bench-edit-to-result@1", "instance": self.args.instance, "scenario": scenario,
               "mode": mode, "rep": n, "wall": epoch0, "t0_epoch": origin + raw["t0"], **raw}
        rec["summary"] = summarize_sample(rec)
        return rec


def edit_source(scenario, text, fresh):
    """The source after one edit of `scenario`, with `fresh` (a random 31-bit number) as its new constant."""
    if scenario == "a":
        line = f"\n        IADD3 $u[3], PT, PT, $imax, {fresh:#x}, RZ    // bench: new bytes"
        if SASS_LINE.search(text):
            edited = SASS_LINE.sub(line, text, count=1)
        else:   # the first edit: the line goes after the whole anchor line, which keeps its own comment
            head, anchor, tail = text.partition(SASS_ANCHOR)
            rest_of_line, nl, rest = tail.partition("\n")
            edited = head + anchor + rest_of_line + line + nl + rest if anchor else text
    elif scenario == "b":
        line = f"sm[lane] = 0x5000u + lane + {fresh:#x}u + (unsigned)__half2float(__float2half((float)lane));"
        edited = CUDA_LINE.sub(line, text if CUDA_HEADER in text else CUDA_HEADER + text, count=1)
    else:   # b_plain
        edited = PLAIN_LINE.sub(f"out[i] = {fresh}.0f;", text, count=1)
    if edited == text:
        raise SystemExit(f"scenario {scenario}: the edit changed nothing")
    return edited


def summarize_sample(rec):
    """Stage split of one sample, in ms, from the page's events and the replies' own fields."""
    t0 = rec["t0"]
    evs = rec["events"]
    first = lambda typ, kinds=None: next((e["t"] - t0 for e in evs if e["type"] == typ and
                                          (kinds is None or (e.get("detail") or {}).get("kind") in kinds)), None)
    want = RESULT_KIND.get(rec["mode"])
    out = {"loop_end_ms": first("loop")}
    # each result is painted two frames after it lands, in order: pair them, then time the first good one
    # (a cancelled or refused result paints too, and the person is still waiting after it)
    if want:
        results = [e for e in evs if e["type"] == "result" and (e.get("detail") or {}).get("kind") in want]
        paints = [e for e in evs if e["type"] == "result_painted" and (e.get("detail") or {}).get("kind") in want]
        pairs = list(zip(results, paints + [None] * (len(results) - len(paints))))
        good = next((p for p in pairs if (p[0].get("detail") or {}).get("ok")), None)
        pick = good or (pairs[-1] if pairs else None)
        if pick:
            out["result_ms"] = pick[0]["t"] - t0
            out["painted_ms"] = (pick[1]["t"] - t0) if pick[1] else out["result_ms"]
            out["result_ok"] = good is not None
            out["results_seen"] = len(pairs)
            if not good:
                d = pick[0].get("detail") or {}
                out["result_error"] = (d.get("error") or d.get("stage") or "")[:200]
        else:
            out["result_ok"] = False
            out["result_error"] = "no result"
    prof = [s["profile"] for s in rec["settled"] if s.get("profile")]
    starts = [p["start_epoch_ms"] for p in prof if p.get("start_epoch_ms")]
    if starts and rec.get("t0_epoch"):
        out["debounce_ms"] = round(min(starts) - rec["t0_epoch"], 1)
    loop = next((e["detail"] for e in evs if e["type"] == "loop"), None)
    if loop:
        out["loop_stopped"] = loop.get("stopped")
        out["steps"] = [{k: s.get(k) for k in ("verb", "ok", "skipped", "why", "ms") if k in s}
                        for s in loop.get("steps") or []]
    ops = {}
    for r in rec["replies"]:
        rp = r.get("reply") or {}
        t = rp.get("timings") or {}
        row = {"status": r["status"], "ok": rp.get("ok"), "browser_ms": r["browser_ms"],
               "at_ms": (round(r["start_epoch"] - rec["t0_epoch"]) if r.get("start_epoch") else None),
               "server_ms": rp.get("server_ms"), "worker_ms": t.get("total_ms"),
               "host_ms": (t.get("host") or {}).get("total_ms")}
        for k in ("stage", "error", "memo", "body_only", "body_only_why", "upgrade_wait_ms", "elapsed_ms"):
            if rp.get(k) is not None:
                row[k] = rp[k]
        roll = t.get("rollup") or {}
        for k in ("nvcc", "nvrtc", "verify", "disasm", "assemble", "mcp", "queue", "gpu", "persist"):
            if k in roll:
                row["s_" + k] = roll[k].get("ms")
        if rp.get("phase_a_stages"):
            row["compile_ms"] = rp["phase_a_stages"].get("compile_ms")
        if rp.get("timings_ms"):
            tm = rp["timings_ms"]
            row["patch_total_ms"] = tm.get("total")
            row["patch_oracle_ms"] = (tm.get("patch") or {}).get("oracle")
        if rp.get("verification"):
            row["verify_ms"] = rp["verification"].get("verify_ms")
            row["verify_status"] = rp["verification"].get("status")
        ex = rp.get("execution") or (rp.get("run") or {}).get("execution") or {}
        wt = ex.get("worker_timings") or {}
        if wt:
            row["gpu_run_ms"] = round(1000 * (wt.get("run_s") or 0), 1)
            row["readback_ms"] = round(1000 * (wt.get("readback_s") or 0), 1)
            row["bench_ms"] = round(1000 * (wt.get("benchmark_s") or 0), 1)
            row["kbox_container_ms"] = round(1000 * (wt.get("container_total_s") or 0), 1)
        if ex.get("duration_s") is not None:
            row["kbox_dispatch_ms"] = round(1000 * ex["duration_s"], 1)
        ops.setdefault(r["op"], []).append(row)
    out["ops"] = ops
    return out


ENGINE_OPS = ("sassrun", "ktime", "trace", "sass_trace", "profile")


def stage_split(rec):
    """One sample's edit-to-result in ms, split by what the person waited on. Every number comes from the
    sample's own events and replies; `other` is the rest of the wall (page work, serial follow-up reads)."""
    s = rec["summary"]
    total = s.get("painted_ms") if s.get("painted_ms") is not None else s.get("loop_end_ms")
    # the page's GETs (the kernel list after a build, its polls) are no request of the edit's own
    posts = {op: rows for op, rows in s["ops"].items() if not op.startswith("get:")}
    rows = sorted((r for rows in posts.values() for r in rows), key=lambda r: r.get("at_ms") or 0)
    # only what ended before the result painted is on the path to it; later requests are follow-up work
    before = lambda r: total is None or r.get("at_ms") is None or r["at_ms"] + max(0, r["browser_ms"]) <= total + 5
    named = {op: [r for r in rows if before(r)] for op, rows in posts.items()}
    ok_ms = lambda op: sum(r["browser_ms"] for r in named.get(op, []) if r.get("ok") and r["browser_ms"] > 0)
    # a 503 busy is followed by the page's own retry of the same op after Retry-After: that gap is back-off
    waits = []
    for op, rs in named.items():
        rs = sorted(rs, key=lambda r: r.get("at_ms") or 0)
        for a, b in zip(rs, rs[1:]):
            if a["status"] == 503 and a.get("at_ms") is not None and b.get("at_ms") is not None:
                waits.append((a["at_ms"], b["at_ms"]))
    throttle, end = 0, None
    for a, b in sorted(waits):
        if end is None or a > end:
            throttle += b - a
            end = b
        elif b > end:
            throttle += b - end
            end = b
    engine = [r for op in ENGINE_OPS for r in named.get(op, []) if r.get("ok")]
    patch = named.get("inline_sass", [])
    ridden = [r for r in patch if r.get("gpu_run_ms") is not None]
    out = {"total": total, "ok": s.get("result_ok") if rec["mode"] != "none" else None,
           "debounce": s.get("debounce_ms"), "build": ok_ms("recompile") or None,
           "upgrade": ok_ms("recompile_upgrade") or None, "patch": ok_ms("inline_sass") or None,
           "engine": sum(r["browser_ms"] for r in engine) or None,
           "gpu": sum(r.get("gpu_run_ms") or 0 for r in engine + ridden) or None,
           "kbox": sum(r.get("kbox_dispatch_ms") or 0 for r in engine + ridden) or None,
           "throttle": throttle or None,
           "requests": len(rows), "refused": sum(1 for r in rows if r.get("ok") is False and r["status"] != 503)}
    if total is not None:
        # the build and upgrade overlap, so only the phase-A build counts toward the serial wall here
        known = sum(v or 0 for v in (out["debounce"], out["build"], out["patch"], out["engine"], out["throttle"]))
        out["other"] = round(total - known)
    out["error"] = s.get("result_error")
    return out


def print_summary(path):
    recs = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    for r in recs:
        if r.get("outcome") == "create_refused":
            print(f"{r['instance']}, {r['scenario']}: kernel creation refused: {r.get('error')}")
    recs = [r for r in recs if "events" in r]
    for r in recs:
        r["summary"] = summarize_sample(r)
    groups = {}
    for r in recs:
        groups.setdefault((r["instance"], r["scenario"], r["mode"]), []).append(stage_split(r))
    cols = ("total", "debounce", "build", "upgrade", "patch", "engine", "gpu", "kbox", "throttle", "other",
            "requests")
    print("| instance | scenario | mode | n | ok | " + " | ".join(cols) + " | note |")
    print("|---" * (len(cols) + 6) + "|")
    for (inst, scen, mode), ss in sorted(groups.items()):
        oks = [x["ok"] for x in ss if x["ok"] is not None]
        okn = f"{sum(oks)}/{len(oks)}" if oks else ""
        # the sample with the median total, so the row's stages add up to its total
        ranked = sorted((x for x in ss if isinstance(x.get("total"), (int, float))), key=lambda x: x["total"])
        mid = ranked[(len(ranked) - 1) // 2] if ranked else {}
        cells = [str(round(mid[c])) if isinstance(mid.get(c), (int, float)) else "" for c in cols]
        note = next((x["error"] for x in ss if x.get("error")), "") or ""
        print(f"| {inst} | {scen} | {mode} | {len(ss)} | {okn} | " + " | ".join(cells) + f" | {note[:90]} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", help="KernelScope's page URL")
    ap.add_argument("--instance", default="serve", help="a label for the records, e.g. beta or noret")
    ap.add_argument("--door-token", help="a self-host studio.json or owner-token file, for the door's sign-in")
    ap.add_argument("--door-code", help="a file holding a door's one-use sign-in code, for a fresh person")
    ap.add_argument("--door-url", help="the door's root URL (default: --base up to /lineinfo/)")
    ap.add_argument("--resolve", help="HOST=IP, so a public TLS name reaches a local address")
    ap.add_argument("--insecure", action="store_true", help="accept a certificate that does not match")
    ap.add_argument("--scenarios", default="a,b,b_plain,c")
    ap.add_argument("--modes", default="run", help=f"comma list of {','.join(MODES)}")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--idle", type=float, default=None,
                    help="edit.idleSeconds for the run (default: leave the page's own setting)")
    ap.add_argument("--timeout", type=float, default=300, help="seconds one sample may take")
    ap.add_argument("--out", type=Path, help="JSON Lines output (appended)")
    ap.add_argument("--summary", type=Path, help="print the stage table of a JSON Lines file and exit")
    args = ap.parse_args()
    if args.summary:
        print_summary(args.summary)
        return 0
    if not (args.base and args.out):
        ap.error("--base and --out are required unless --summary")
    modes = args.modes.split(",")
    scens = args.scenarios.split(",")
    for m in modes:
        if m not in MODES:
            ap.error(f"unknown mode {m}")
    for s in scens:
        if s not in TEMPLATES:
            ap.error(f"unknown scenario {s}")
    from playwright.sync_api import sync_playwright
    stamp = time.strftime("%m%d%H%M%S")
    with sync_playwright() as pw, args.out.open("a") as out:
        bench = Bench(args, pw)
        bench.sign_in()
        bench.open()
        kernels = {}
        for scen in scens:
            for mode in modes:
                tpl = TEMPLATES[scen]
                if tpl not in kernels:
                    name = f"bench_{tpl}_{stamp}"
                    t = time.time()
                    made = bench.make_kernel(tpl, name)
                    print(f"[{args.instance}] kernel_new {tpl}: {time.time() - t:.1f} s "
                          f"(dialog create {made['create_s']} s) ok={made['ok']} {made.get('error') or ''}",
                          flush=True)
                    if not made["ok"]:
                        out.write(json.dumps({"schema": "kernelscope/bench-edit-to-result@1",
                                              "instance": args.instance, "scenario": scen, "mode": mode,
                                              "outcome": "create_refused", **made}) + "\n")
                        kernels[tpl] = None
                        continue
                    kernels[tpl] = name
                elif kernels[tpl] is None:
                    continue
                else:
                    bench.page.evaluate("(n) => KSubject.navigate({project: 'scratch', target: n})", kernels[tpl])
                    bench.page.wait_for_function("(n) => LiveEdit.subject().name === n && SrcView.isReady()",
                                                 arg=kernels[tpl])
                bench.arm(mode)
                for n in range(args.repeats):
                    rec = bench.measure(scen, mode, n)
                    rec["kernel"] = kernels[tpl]
                    out.write(json.dumps(rec) + "\n")
                    out.flush()
                    s = rec["summary"]
                    print(f"[{args.instance}] {scen} {mode} #{n}: result {s.get('painted_ms')} ms, "
                          f"loop end {s.get('loop_end_ms')} ms, debounce {s.get('debounce_ms')} ms, "
                          f"timed_out={rec['timed_out']} ops={list(s['ops'])}", flush=True)
        bench.browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
