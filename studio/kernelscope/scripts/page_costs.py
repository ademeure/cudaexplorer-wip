"""The page half of op_costs.py: a headless Chromium on a round's scratch serve, and the actions a person makes on
the page, each timed on the page's own clock from the action to its painted result.

op_costs.py loads this file by its path when a round has "page": true, opens one Page after the serve answers,
and makes each op with a "page" key in two steps: Page.prepare, the action's untimed setup (opening a menu,
arming the build loop, waiting for the page to be quiet), outside any measurement, and then Page.act inside its
own measure(), so the action gets the serve's CPU, memory and worker figures that a request gets, and those
figures cover the action alone. Nothing here calls an op the page would not call: a click is the element's own
click(), a key is a keydown the page's own listener reads, and an edit is SrcView.setText or the plan editor's
setValue, which are real editor edits.

How a painted result is read: each action names its gates, page expressions that must hold in order, and its
marks, page expressions whose first time they hold is noted on the way. A predicate polled every animation frame
(Playwright's wait_for_function with polling "raf") notes each mark's first time and passes the gates in order;
two frames after the last gate holds it notes `painted`. `wall_ms` is `painted` less the page time just before
the action (`t0`), and a page load's t0 is its navigation start (performance.now() 0 of the new document). Once
painted, the action waits for the page's own settled signal (KSession.settled(), webui/kssession.js: no request
open and no body read open across one painted frame), for at most SETTLE_MAX_S; an action still waiting then is
not ok, because its work would run into the next action's.

Every /api/ reply the page reads during the action is kept with its op, status, the browser's timing (read once
its body is read) and the reply's own stages (op_costs.stages_of), except api/status and the long polls, whose
bodies stay open.

op_costs.py sets STAGES_OF, PASS (its Stop, which no handler here may swallow) and TERMINATED (whether a TERM
came) when it loads this file.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import time

#: how long a page action may take to paint, by action; others get PAINT_MAX_S
PAINT_MAX_S = 60.0
PAINT_MAX_BY_ACTION = {"first": 180.0, "reload": 180.0, "open": 120.0, "edit_build": 180.0,
                       "build_unchanged": 180.0, "new": 240.0, "plan_edit": 60.0}
SETTLE_MAX_S = 30.0
#: the replies whose bodies are not read: the status poll and the long polls kssession.js leaves uncounted
UNREAD = re.compile(r"/api/(status|watch|import_events|activity|build_watch)(\?|$)")
#: The empty kernel's output (bench_edit_to_result.py b_plain), or an older warp_sum kernel.
PLAIN_LINE = re.compile(r"(if \(i < n\) out\[i\] = |\(i < n\) \? in\[i\] : )\d+\.0f;")
#: the line plan_edit owns at the end of the plan, a TOML comment with a fresh number each time
PLAN_LINE = re.compile(r"\n# op_costs plan edit \d+\n?$")

#: set by op_costs.py when it loads this file
STAGES_OF = None
PASS: tuple = ()
TERMINATED = lambda: False      # noqa: E731

# The page's events on its own clock, installed before any page script runs.
PROBE = """
(() => {
  const P = window.__oc = {loops: [], results: []};
  document.addEventListener("kscope:loop", (e) =>
    P.loops.push({t: performance.now(), detail: JSON.parse(JSON.stringify(e.detail || {}))}));
  document.addEventListener("kscope:result", (e) =>
    P.results.push({t: performance.now(), kind: (e.detail || {}).kind || null}));
})();
"""

# The SASS pane painted and not held for its columns (app_sass.js: sass-held and sass-wait).
SASS_PAINTED = ("!!document.querySelector('#sass .row[data-i]')"
                " && !document.querySelector('#sassPane.sass-held, #sassPane.sass-wait')")
# The panes of an opened kernel (tests/test_ui_inspection.py and tests/kshelpers.py INITIAL_UI_READY): its source in
# the editor, its SASS rows painted and not held for columns, and the kernel load over.
PANES_READY = ("window.SrcView && SrcView.isReady() && !document.body.classList.contains('ks-loading-kernel')"
               " && " + SASS_PAINTED)
PANE_MARKS = {
    "booted": "document.body.classList.contains('ks-booted')",
    "kernel_listed": "document.querySelectorAll('#kernel option').length > 0",
    "source_ready": "window.SrcView && SrcView.isReady()",
    "sass_rows": "!!document.querySelector('#sass .row[data-i]')",
    "sass_unheld": SASS_PAINTED,
    "load_over": "!document.body.classList.contains('ks-loading-kernel')",
    "plan": "window.LaunchPanel && (LaunchPanel.plan() !== null || LaunchPanel.planError() !== null)",
}
FIRST_GATES = [PANES_READY + " && window.KSubject && (KSubject.current() || {}).file != null"
               " && " + PANE_MARKS["plan"]]
PICKER_OPEN = "document.getElementById('ksPickBtn').getAttribute('aria-expanded') === 'true'"

# Shows the open picker's kernel row labelled `label` (tests/test_kernel_delete_ui.py _SHOW_ROW, as it is there).
SHOW_ROW = """(label) => {
  const shown = () => [...document.querySelectorAll('#ksPickRows .ks-pick-row')].some((b) => b.textContent === label);
  if (shown()) return true;
  const g = (crumbChoices('tree', KSubject.current()) || []).find((x) => (x.rows || []).some((r) => r.label === label));
  if (!g) return false;
  const arch = document.getElementById('ksPickArch');
  if (g.archived && arch && arch.getAttribute('aria-expanded') === 'false') arch.click();
  const div = [...document.querySelectorAll('#ksPickRows .ks-pick-group')].find((d) =>
    d.classList.contains('ks-pick-arch') === !!g.archived && d.querySelector('.ks-pick-grow').textContent === g.label);
  const fold = div && div.querySelector('.ks-pick-fold');
  if (fold && !fold.disabled && fold.getAttribute('aria-expanded') === 'false') fold.click();
  return shown();
}"""

# null once settled; a list that says why not otherwise, never empty: the browser's blank first tab has nothing to
# settle, and a timeout says so even when no request is left open (a reply that ended in the last frame)
SETTLE = """async (ms) => {
  if (!(window.KSession && KSession.settled))
    return location.href === "about:blank" ? null : ["the page has no KSession.settled"];
  const timer = new Promise((resolve) => setTimeout(resolve, ms, "timeout"));
  if ((await Promise.race([KSession.settled(), timer])) !== "timeout") return null;
  return ["the page's settled signal did not come in " + ms + " ms", ...KSession.inFlight()];
}"""


def wait_source(gates: list, marks: dict) -> str:
    """The predicate for one action: polled each frame, it notes the page time each mark first holds and passes
    the gates in order (more than one in the same frame when they hold), and two frames after the last gate it
    notes `painted` and answers true. A mark or gate that throws counts as not holding."""
    mark_lines = "\n".join(
        f"  if (s.marks[{json.dumps(k)}] === undefined && holds(() => ({expr}))) s.marks[{json.dumps(k)}] = now;"
        for k, expr in marks.items())
    gate_fns = ", ".join(f"() => ({g})" for g in gates)
    return f"""(key) => {{
  const W = (window.__ocw = window.__ocw || {{}});
  const s = W[key] || (W[key] = {{marks: {{}}, gates: [], painted: null, armed: false}});
  if (s.painted !== null) return true;
  const now = performance.now();
  const holds = (f) => {{ try {{ return !!f(); }} catch (e) {{ return false; }} }};
{mark_lines}
  if (!s.armed) {{
    const g = [{gate_fns}];
    while (s.gates.length < g.length && holds(g[s.gates.length])) s.gates.push(now);
    if (s.gates.length === g.length) {{
      s.armed = true;
      requestAnimationFrame(() => requestAnimationFrame(() => {{ s.painted = performance.now(); }}));
    }}
  }}
  return false;
}}"""


def passing(e: BaseException) -> bool:
    """Whether a handler here must let `e` go on: op_costs' Stop, or anything at all once a TERM came (a TERM
    raised inside a Playwright call may come out as another exception)."""
    return isinstance(e, PASS) or TERMINATED()


class Page:
    """One browser, one context and one page on a round's scratch serve."""

    def __init__(self, pw, base: str, home: str):
        """`home` is a folder that must not exist yet, under the run's own folder: the browser's home, its profile
        (with its HTTP cache) and its caches and config go there, new for each round, so its first load is a first
        visit and nothing of it lands in the account's home (~/.pki, ~/.cache, ~/.config)."""
        os.makedirs(home, mode=0o700)
        env = dict(os.environ, HOME=home, XDG_CACHE_HOME=os.path.join(home, "cache"),
                   XDG_CONFIG_HOME=os.path.join(home, "config"))
        self.ctx = pw.chromium.launch_persistent_context(os.path.join(home, "profile"), env=env,
                                                         viewport={"width": 1500, "height": 950})
        self.ctx.add_init_script(PROBE)
        self.base = base if base.endswith("/") else base + "/"
        self.page = self.ctx.pages[0] if self.ctx.pages else self.ctx.new_page()
        self.page.set_default_timeout(60_000)
        self.page.on("response", self._on_response)
        self.replies = []
        self.seq = 0
        self.ready = {}             # what an action's prepare left for its timed part

    def close(self) -> None:
        self.ctx.close()                # a persistent context: closing it ends its browser

    def _on_response(self, resp) -> None:
        url = resp.url
        if "/api/" not in url:
            return
        method = resp.request.method
        op = url.split("/api/", 1)[1].split("?", 1)[0]
        rec = {"op": op if method == "POST" else "get:" + op.split("/", 1)[0], "status": resp.status}
        if not UNREAD.search(url):
            try:
                body = json.loads(resp.text())      # first, so the timing below holds the body's end
            except Exception as e:          # noqa: BLE001 - a body the page aborted, or no JSON
                body = None
                rec["unread"] = type(e).__name__
            if isinstance(body, dict):
                rec["ok"] = body.get("ok")
                if body.get("ok") is False:
                    rec["error"] = str(body.get("error") or body.get("code") or "")[:200]
                rec["stages"] = STAGES_OF(body)
        timing = resp.request.timing
        rec["start_epoch_ms"] = timing.get("startTime")
        end = timing.get("responseEnd", -1)
        rec["browser_ms"] = round(end, 1) if end is not None and end >= 0 else None
        self.replies.append(rec)

    def ev(self, fn: str, arg=None):
        return self.page.evaluate(fn, arg)

    def settle(self) -> list | None:
        """KSession.settled(), for at most SETTLE_MAX_S: None when settled, else what was still open."""
        return self.ev(SETTLE, int(SETTLE_MAX_S * 1000))

    # ------------------------------------------------------------ the two steps op_costs.py calls

    def prepare(self, action: str, args: dict) -> dict:
        """The action's untimed setup (p_<action>), then a settle: {"ok", "ms"} or {"ok": False, "error"}."""
        self.ready = {}
        t0 = time.monotonic()
        fn = getattr(self, "p_" + action, None)
        try:
            if fn is not None:
                fn(**(args or {}))
            left = self.settle()
        except Exception as e:              # noqa: BLE001 - said in the record, unless it must go on
            if passing(e):
                raise
            return {"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}",
                    "ms": round((time.monotonic() - t0) * 1000, 1)}
        out = {"ok": not left, "ms": round((time.monotonic() - t0) * 1000, 1)}
        if left:
            out["error"] = f"the page did not settle in {SETTLE_MAX_S:.0f} s after the setup: {left}"
        return out

    def act(self, action: str, args: dict) -> dict:
        """The action's timed part (a_<action>); its record part has `ok`, `wall_ms` (when painted) and the
        evidence."""
        fn = getattr(self, "a_" + action, None)
        if fn is None:
            return {"action": action, "ok": False, "error": f"no page action {action!r}"}
        try:
            return fn(**(args or {}))
        except Exception as e:              # noqa: BLE001 - said in the record, unless it must go on
            if passing(e):
                raise
            return {"action": action, "ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}

    # ------------------------------------------------------------ the timed part, shared by every action

    def timed(self, action: str, trigger, gates: list, marks: dict | None = None, arg=None) -> dict:
        """Runs `trigger` (a page function of `arg` that starts the action and returns performance.now() just
        before it, or None for a navigation, whose t0 is 0), waits for the painted result and then for the page to
        settle, and returns the action's part of the record."""
        self.seq += 1
        key = f"{action}-{self.seq}"
        self.replies = []
        out = {"action": action}
        epoch0 = time.time() * 1000
        t0 = trigger(arg)
        out["t0_ms"] = t0 = 0.0 if t0 is None else float(t0)
        limit = PAINT_MAX_BY_ACTION.get(action, PAINT_MAX_S)
        try:
            self.page.wait_for_function(wait_source(gates, marks or {}), arg=key, polling="raf",
                                        timeout=limit * 1000)
            out["painted"] = True
        except Exception as e:              # noqa: BLE001 - a timeout or a page that went away: said in the record
            if passing(e):
                raise
            out["painted"] = False
            out["error"] = f"not painted in {limit:.0f} s: {type(e).__name__}"
        st = self.ev("(key) => (window.__ocw || {})[key] || null", key) or {}
        out["gates_passed"] = len(st.get("gates") or [])
        out["gates"] = len(gates)
        out["marks_ms"] = {k: round(v - t0, 1) for k, v in (st.get("marks") or {}).items()}
        if st.get("painted") is not None:
            out["wall_ms"] = round(st["painted"] - t0, 1)
            out["gate_ms"] = [round(v - t0, 1) for v in st.get("gates") or []]
        t_paint = time.monotonic()
        out["unsettled"] = self.settle()
        out["settled_after_ms"] = round((time.monotonic() - t_paint) * 1000, 1)
        refused = [r for r in self.replies if r.get("ok") is False]
        out["ok"] = out["painted"] and not out["unsettled"] and not refused
        if out["painted"] and out["unsettled"]:
            out["error"] = f"painted, but the page did not settle in {SETTLE_MAX_S:.0f} s: {out['unsettled']}"
        elif out["painted"] and refused:
            out["error"] = f"a reply said ok false: {refused[0].get('op')}: {refused[0].get('error')}"
        origin = self.ev("() => performance.timeOrigin")
        # the first request the action sent, after t0 on the page clock (an edit's is its debounce)
        starts = [r["start_epoch_ms"] - (origin + t0) for r in self.replies
                  if r.get("start_epoch_ms") and not r["op"].startswith("get:")]
        out["first_post_ms"] = round(min(starts), 1) if starts else None
        out["replies"] = self.replies
        out["harness_ms"] = round(time.time() * 1000 - epoch0, 1)
        return out

    # ------------------------------------------------------------ setup helpers

    def _set_picker(self, open_: bool) -> None:
        self.ev("(want) => { const b = document.getElementById('ksPickBtn');"
                " if ((b.getAttribute('aria-expanded') === 'true') !== want) b.click(); }", open_)
        self.page.wait_for_function(f"() => ({PICKER_OPEN}) === {json.dumps(open_)}")

    def _clear_search(self) -> None:
        self.ev("() => { const s = document.getElementById('ksPickSearch'); if (s.value) { s.value = '';"
                " s.dispatchEvent(new Event('input', {bubbles: true})); } }")

    def _reset_picker(self) -> None:
        """The picker closed with an empty query, as an action that does not use it finds it."""
        if self.ev(f"() => {PICKER_OPEN}"):
            self._clear_search()
            self._set_picker(False)

    def _arm_auto(self) -> None:
        """The build loop on, with no step after the build (bench_edit_to_result.py arm with mode none)."""
        self.ev("""() => {
          KSettings.set('edit.then', '');
          const cb = document.getElementById('edAuto');
          if (cb && !cb.checked) { cb.checked = true; cb.dispatchEvent(new Event('change')); }
        }""")

    def _quiet(self, ms: int = 1500, cap_s: float = 300) -> None:
        """Until no build runs, the launch panel is not busy and no build is on the clock, for `ms`."""
        self.ev("() => { window.__oc.idleSince = null; }")      # each call waits its own full window
        self.page.wait_for_function("""(ms) => {
          const P = window.__oc, now = performance.now();
          const busy = (window.LiveEdit && LiveEdit.isBusy && LiveEdit.isBusy()) ||
                       (window.LaunchPanel && LaunchPanel.isBusy && LaunchPanel.isBusy()) ||
                       (window.BuildProfile && BuildProfile.clockId && BuildProfile.clockId() != null);
          if (busy) { P.idleSince = null; return false; }
          if (P.idleSince == null) P.idleSince = now;
          return now - P.idleSince >= ms;
        }""", arg=ms, timeout=cap_s * 1000, polling=100)

    def _loop_detail(self, out: dict, n0: int) -> None:
        """The build loop's own record (livearmed.js loopEnd: build, steps, stopped): a loop whose build or a step
        said ok false, or that stopped, is not ok."""
        loops = self.ev("(n) => window.__oc.loops.slice(n)", n0)
        if not loops:
            return
        d = loops[0].get("detail") or {}
        build = d.get("build") if isinstance(d.get("build"), dict) else {}
        out["loop_ms"] = round(loops[0]["t"] - out["t0_ms"], 1)
        out["loop_stopped"] = d.get("stopped")
        out["loop_build"] = {k: build.get(k) for k in ("ok", "stage", "error", "stale") if k in build}
        out["loop_steps"] = [{k: s.get(k) for k in ("verb", "ok", "skipped", "why", "ms") if k in s}
                             for s in d.get("steps") or []]
        bad = (build.get("ok") is False or d.get("stopped")
               or any(s.get("ok") is False for s in d.get("steps") or []))
        if bad:
            out["ok"] = False
            out["error"] = out.get("error") or (f"the build loop's build said ok {build.get('ok')}, stage "
                                                f"{build.get('stage')}: {str(build.get('error') or '')[:200]}; "
                                                f"stopped: {d.get('stopped')}")

    # ------------------------------------------------------------ the actions: p_ is the setup, a_ the timed part

    def a_first(self) -> dict:
        """The page's first load in this browser: index.html with the welcome off, until the kernel it opens by
        itself has its panes and plan painted."""
        def go(_):
            self.page.goto(self.base + "index.html?welcome=off", wait_until="commit")
        out = self.timed("first", go, FIRST_GATES, PANE_MARKS)
        out["file"] = self.ev("() => (window.KSubject && (KSubject.current() || {}).file) || null")
        return out

    def a_reload(self) -> dict:
        """A reload of the page, with the browser's cache and the serve warm: the same painted result as first."""
        def go(_):
            self.page.reload(wait_until="commit")
        out = self.timed("reload", go, FIRST_GATES, PANE_MARKS)
        out["file"] = self.ev("() => (window.KSubject && (KSubject.current() || {}).file) || null")
        return out

    def p_open(self, file: str) -> None:
        self._reset_picker()
        if self.ev("() => (KSubject.current() || {}).file") == file:
            # a navigation to the kernel on screen does nothing (app_nav.js), so its gate would never pass
            raise ValueError(f"{file} is the kernel already open, so opening it measures nothing")

    def a_open(self, file: str) -> dict:
        """Open another kernel through the page's one navigation funnel (KSubject.navigate, which the picker's
        row and the kernel select call), until its panes are painted with rows that are not the last kernel's."""
        trigger = """(f) => {
          window.__ocOldRow = document.querySelector('#sass .row[data-i]');
          window.__ocOldText = window.SrcView ? SrcView.getText() : null;
          const t = performance.now();
          KSubject.navigate({file: f});
          return t;
        }"""
        new_rows = ("document.querySelector('#sass .row[data-i]') !== window.__ocOldRow"
                    " && SrcView.getText() !== window.__ocOldText")
        gates = [f"(KSubject.current() || {{}}).file === {json.dumps(file)} && {PANES_READY} && {new_rows}"]
        marks = {"subject": f"(KSubject.current() || {{}}).file === {json.dumps(file)}",
                 "source_new": "window.SrcView && SrcView.isReady() && SrcView.getText() !== window.__ocOldText",
                 "sass_new": "!!document.querySelector('#sass .row[data-i]')"
                             " && document.querySelector('#sass .row[data-i]') !== window.__ocOldRow",
                 "load_over": PANE_MARKS["load_over"]}
        return self.timed("open", lambda a: self.ev(trigger, a), gates, marks, file)

    def p_picker(self) -> None:
        self._reset_picker()

    def a_picker(self) -> dict:
        """Open the kernel picker (#ksPickBtn), until its rows are painted. It stays open for the next setup."""
        trigger = "() => { const t = performance.now(); document.getElementById('ksPickBtn').click(); return t; }"
        gates = [PICKER_OPEN + " && document.querySelectorAll('#ksPickRows .ks-pick-row, #ksPickRows"
                 " .ks-pick-grow').length > 0"]
        return self.timed("picker", lambda a: self.ev(trigger), gates)

    def p_search_name(self, query: str) -> None:
        self._set_picker(True)
        self._clear_search()

    def a_search_name(self, query: str) -> dict:
        """Type `query` (under 3 characters, so only the name filter runs) into the open picker's search, until
        its rows are painted again."""
        trigger = """(q) => {
          window.__ocOldRows = document.getElementById('ksPickRows').innerHTML;
          const s = document.getElementById('ksPickSearch');
          const t = performance.now();
          s.value = q;
          s.dispatchEvent(new Event('input', {bubbles: true}));
          return t;
        }"""
        gates = ["document.getElementById('ksPickRows').innerHTML !== window.__ocOldRows"]
        return self.timed("search_name", lambda a: self.ev(trigger, a), gates, None, query)

    def p_search_contents(self, query: str) -> None:
        """The picker's "file contents" toggle on (picker.contents, off by default), as a person turns it on."""
        self.ev("() => KSettings.set('picker.contents', true)")
        self._set_picker(True)
        self._clear_search()

    def a_search_contents(self, query: str) -> dict:
        """Type `query` (3 characters or more) into the open picker's search, until the contents search's hits are
        painted and it waits for nothing (textsearch.js: kernel_text_search after its 300 ms debounce)."""
        trigger = """(q) => {
          const s = document.getElementById('ksPickSearch');
          const t = performance.now();
          s.value = q;
          s.dispatchEvent(new Event('input', {bubbles: true}));
          return t;
        }"""
        gates = ["!!document.querySelector('#ksPickText .ks-text-hit') && window.KTextSearch"
                 " && !KTextSearch.stats().waiting"]
        marks = {"name_rows": "document.querySelectorAll('#ksPickRows .ks-pick-row').length > 0"}
        out = self.timed("search_contents", lambda a: self.ev(trigger, a), gates, marks, query)
        out["hits"] = self.ev("() => window.KTextSearch ? KTextSearch.stats().hits : null")
        return out

    def p_edit_build(self) -> None:
        self._reset_picker()
        self._arm_auto()
        self._quiet()
        text = self.ev("() => SrcView.getText()")
        edited = PLAIN_LINE.sub(rf"\g<1>{secrets.randbits(31)}.0f;", text, count=1)
        if edited == text:
            raise ValueError("the edit changed nothing (no empty or warp_sum line in the open kernel)")
        self.ready = {"edited": edited, "loops": self.ev("() => window.__oc.loops.length")}

    def _loop_gates(self, n0: int) -> list:
        return [f"window.__oc.loops.length > {n0} && !(window.LiveEdit && LiveEdit.isBusy && LiveEdit.isBusy())"
                f" && {SASS_PAINTED}"]

    def a_edit_build(self) -> dict:
        """A CUDA edit with the build loop on: one output constant made new (bench_edit_to_result.py
        b_plain), until the loop's end and the SASS pane are painted. Its wait holds the page's own debounce
        (`first_post_ms`)."""
        n0 = self.ready["loops"]
        trigger = "(s) => { const t = performance.now(); SrcView.setText(s); return t; }"
        out = self.timed("edit_build", lambda a: self.ev(trigger, a), self._loop_gates(n0), None,
                         self.ready["edited"])
        self._loop_detail(out, n0)
        return out

    def p_build_unchanged(self) -> None:
        self._reset_picker()
        self._arm_auto()
        self._quiet()
        self.ready = {"loops": self.ev("() => window.__oc.loops.length")}

    def a_build_unchanged(self) -> dict:
        """Build pressed with the source unchanged (#edGo), until the loop's end and the SASS pane are painted."""
        n0 = self.ready["loops"]
        trigger = "() => { const t = performance.now(); document.getElementById('edGo').click(); return t; }"
        out = self.timed("build_unchanged", lambda a: self.ev(trigger), self._loop_gates(n0))
        self._loop_detail(out, n0)
        return out

    def _step_ready(self, direction: str) -> None:
        self._reset_picker()
        self._quiet()
        before = self.ev("() => ({vid: AppLive.workingVersion(), text: SrcView.getText()})")
        self.ev("(b) => { window.__ocVid = b.vid; window.__ocText = b.text; }", before)
        # the arrow's own title names the step it takes and how (statebar.js arrowTitle: "Undo to <name> · <how>"),
        # since History merges builds made close together, so which version an undo reaches depends on timing
        title = self.ev(f"() => (document.querySelector('[data-sb={direction}]') || {{}}).title || null")
        self.ready = {"from": before.get("vid"), "step_title": title}

    def _step(self, action: str, redo: bool) -> dict:
        trigger = """(redo) => {
          const t = performance.now();
          document.dispatchEvent(new KeyboardEvent('keydown', {key: redo ? 'Z' : 'z', code: 'KeyZ', ctrlKey: true,
                                                             altKey: true, shiftKey: redo, bubbles: true}));
          return t;
        }"""
        gates = ["AppLive.workingVersion() !== window.__ocVid && !AppLive.checkoutBusy()"
                 " && KSubject.looking() === null && SrcView.isReady() && SrcView.getText() !== window.__ocText"
                 " && " + SASS_PAINTED]
        marks = {"version_moved": "AppLive.workingVersion() !== window.__ocVid",
                 "text_moved": "SrcView.getText() !== window.__ocText"}
        out = self.timed(action, lambda a: self.ev(trigger, a), gates, marks, redo)
        out["from_version"] = self.ready.get("from")
        out["to_version"] = self.ev("() => AppLive.workingVersion()")
        out["step_title"] = self.ready.get("step_title")
        return out

    def p_undo(self) -> None:
        self._step_ready("undo")

    def a_undo(self) -> dict:
        """Ctrl+Alt+Z, the page's undo of the working copy to its previous version, until the editor shows it."""
        return self._step("undo", False)

    def p_redo(self) -> None:
        self._step_ready("redo")

    def a_redo(self) -> dict:
        """Ctrl+Alt+Shift+Z, the redo back, until the editor shows it."""
        return self._step("redo", True)

    def p_plan_edit(self) -> None:
        self._reset_picker()
        self.ev("() => OutputPane.selectTab('launch')")
        self.page.wait_for_function("() => window.__lxEditor && window.LaunchPanel && LaunchPanel.plan()")
        self._quiet()
        text = self.ev("() => window.__lxEditor.getValue()")
        line = f"\n# op_costs plan edit {secrets.randbits(31)}\n"
        self.ready = {"edited": PLAN_LINE.sub(line, text) if PLAN_LINE.search(text) else text.rstrip("\n") + line}

    def a_plan_edit(self) -> dict:
        """An edit of the launch plan in the Launch tab's editor: a comment line at its end made new, until the
        status line says the plan is saved and ok. Its wait holds the editor's 1 s save debounce."""
        trigger = "(s) => { const t = performance.now(); window.__lxEditor.setValue(s); return t; }"
        status = "(document.getElementById('lxStatus') || {}).textContent || ''"
        gates = [f"/unsaved/.test({status})",
                 f"({status}).startsWith('saved · plan ok') && LaunchPanel.plan() && LaunchPanel.plan().resolved"]
        out = self.timed("plan_edit", lambda a: self.ev(trigger, a), gates, None, self.ready["edited"])
        out["status"] = self.ev(f"() => {status}")
        return out

    def p_delete_ask(self, label: str) -> None:
        """The picker open on the kernel `label`'s row, with its ⋯ menu open (tests/test_kernel_delete_ui.py)."""
        self._set_picker(True)
        self._clear_search()
        self.page.wait_for_function(SHOW_ROW, arg=label)
        self.ev("""(label) => {
          const wrap = [...document.querySelectorAll('#ksPickRows .ks-pick-rowwrap')].find((w) =>
            [...w.querySelectorAll('.ks-pick-row')].some((b) => b.textContent.trim() === label));
          wrap.querySelector('.ks-pick-more').click();
        }""", label)
        self.page.wait_for_selector("#ksPickMenu [data-act='delete']", state="visible")

    def a_delete_ask(self, label: str) -> dict:
        """The menu's "Delete kernel…", until its confirm dialog is open: catalog.js deleteKernel opens it once the
        delete's dry run has answered."""
        trigger = ("() => { const t = performance.now();"
                   " document.querySelector(\"#ksPickMenu [data-act='delete']\").click(); return t; }")
        return self.timed("delete_ask", lambda a: self.ev(trigger), ["KCatalog.stats().dialogOpen"])

    def a_delete_ok(self, label: str) -> dict:
        """The confirm dialog's OK, until the "Deleted kernel" toast."""
        trigger = "() => { const t = performance.now(); document.getElementById('kcDlgOk').click(); return t; }"
        gates = [f"(KCatalog.stats().toast || '').includes({json.dumps('Deleted kernel ' + label)})"]
        return self.timed("delete_ok", lambda a: self.ev(trigger), gates)

    def p_new(self, template: str, name: str) -> None:
        """"+ New": the catalog's dialog with a template card and a name (bench_edit_to_result.py make_kernel)."""
        self._reset_picker()
        self.page.wait_for_selector("#ksNewBtn:not([hidden])", state="visible")
        self.page.click("#ksNewBtn")
        self.page.click(f'#kcNew .kc-card[data-start="{template}"]')
        self.page.fill("#kcNewName", name)

    def a_new(self, template: str, name: str) -> dict:
        """Create, until the new kernel is open and editable with its SASS painted, or the dialog says why not."""
        trigger = "() => { const t = performance.now(); document.getElementById('kcNewCreate').click(); return t; }"
        opened = (f"window.LiveEdit && LiveEdit.subject && (LiveEdit.subject() || {{}}).name === {json.dumps(name)}"
                  f" && LiveEdit.editable() && SrcView.isReady() && !LiveEdit.isBusy() && {SASS_PAINTED}")
        refused = ("(document.getElementById('kcNew') || {}).open && !/Building/.test("
                   "(document.getElementById('kcNewStatus') || {}).textContent || 'Building')")
        out = self.timed("new", lambda a: self.ev(trigger), [f"({opened}) || ({refused})"], {"opened": opened})
        if "opened" not in out["marks_ms"]:
            out["ok"] = False
            out["error"] = out.get("error") or "refused: " + self.ev(
                "() => (document.getElementById('kcNewStatus') || {}).textContent || ''")[:300]
            self.ev("() => { const b = document.getElementById('kcNewCancel'); if (b) b.click(); }")
        return out
