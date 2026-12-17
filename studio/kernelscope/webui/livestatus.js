"use strict";
// Live edit's status strip: the busy tick and its probe of what a build waits
// on, cancel links, op errors and the build summary (liveedit.js assembles the parts).
globalThis.LiveParts = globalThis.LiveParts || {};
LiveParts.status = function (S, T) {
  const { DIRTY_HTML, ERR_RE, IDLE_HTML, _statusChildren, conflictRecovery, esc, textNow } = T;
  // The line for a write the preview stopped (preview.js), its badge, and its words when the reply carries none: a
  // visitor's, and a signed-in person's who waits for a seat in the same demo (line.js KLine,
  // docs/design/DOOR_SEATS.md)
  const PREVIEW_BADGE = "preview", LINE_BADGE = "example";
  // The sign-in words are the owner's, in webui/first_words.md (first_words.js)
  const signIn = (k) => (globalThis.KFirstWords ? KFirstWords.get("sign-in", k) : "");
  const PREVIEW_STOPPED = signIn("stopped");
  // where sign-up needs an invite (preview.js byInvite), the refusal offers no registration
  const INVITE_STOPPED = signIn("stopped-invite");
  const LINE_STOPPED = "This opens in your own workspace once you have a seat.";

  function setStatusHead(html, cls) {
    const { el, head } = _statusChildren();
    const next = "ed-status" + (cls ? " ed-" + cls : "");
    if (el.className !== next) el.className = next;
    if (head.__html !== html) {
      const held = document.activeElement;
      const hadFocus = !!held && held !== head && !!el.contains && el.contains(held);
      head.__html = html; head.innerHTML = html;
      // which line is on screen, so a lifted compile error clears only the line it set (liveedit.liftOutdatedError)
      if (typeof S !== "undefined" && S.DOC) {
        S.DOC.statusSeq = (S.DOC.statusSeq || 0) + 1;
        if (S.DOC.compileErrorSettling) S.DOC.compileErrorStatusSeq = S.DOC.statusSeq;
      }
      // A new outcome retires the previous offer. Self-contained: the logic tests extract this function.
      if (el.querySelectorAll)
        el.querySelectorAll(".ed-conflict-act").forEach((n) => n.remove());
      // Cancel gets its own never-shrinking slot at the row's end, or a long tick pushed it past the cut.
      if (head.querySelectorAll && el.querySelector && document.createElement) {
        const cs = head.querySelectorAll(".ed-cancel");
        let slot = el.querySelector(":scope > .ed-cancel-slot");
        if (cs.length) {
          if (!slot) {
            slot = document.createElement("span");
            slot.className = "ed-cancel-slot";
            el.appendChild(slot);
          }
          slot.textContent = "";
          cs.forEach((c) => {
            const prev = c.previousSibling;
            if (prev && prev.nodeType === 3 && !prev.textContent.trim()) prev.remove();
            slot.appendChild(c);
          });
        } else if (slot) slot.remove();
      }
      // A repaint replaces the strip's links, and the focus of a replaced link falls to the page body. It stays on the
      // same cancel, or rests on the status line, which does nothing on the next key.
      if (hadFocus && !held.isConnected) {
        const same = held.dataset && held.dataset.n != null
          ? [...el.querySelectorAll("a.ed-cancel")].find((a) =>
            a.dataset.n === held.dataset.n && a.dataset.scope === held.dataset.scope) : null;
        if (same) same.focus({ preventScroll: true }); else KFocus.rest(head);
      }
    }
  }
  function setStatusBody(html) {
    const { body } = _statusChildren();
    if (body.__html !== html) { body.__html = html; body.innerHTML = html; }
    else if (body.__hint) body.__hint.hidden = false;      // an identical failure brings back the hint a build hid
    body.__hint = null;
  }
  function setStatus(html, cls) {
    setStatusHead(html, cls);
    setStatusBody("");
  }
  // One short line, details folded (studio/kernelscope/docs/LIVE_LOOP.md); the toggle names its action in the markup
  // (pageacts.js runs it), so it survives repaints.
  function foldHtml(inner) {
    if (!inner) return "";
    return ' <a href="#" class="ed-fold-toggle" data-ks-act="fold" aria-expanded="false">details</a>' +
      '<span class="ed-fold" style="display:none">' + inner + '</span>';
  }
  // `prefixHtml` stays in front of the live timer. The spinner asks the server what it
  // waits for: a queue paints after PROBE_AFTER_MS, the benign "running" after `noiseAfterMs`.
  const PROBE_AFTER_MS = 2000;
  const PROBE_EVERY_MS = 2000;
  // A request id: two requests about one artifact (an auto build racing a manual one) both match `name`.
  function newReqId() {
    return "r" + Date.now().toString(36) +
      Math.random().toString(36).slice(2, 8);
  }
  // The probe claims only what it knows: (A) the probe failed: a link fault, the one
  // place a network claim is earned; (B) the server names our request: repeat it;
  // (C) it does not: say exactly that. Absence from a list is not a network fault.
  // The waits are parameters, not constants, so test_stagebar_ui can lift this.
  async function probeWait(name, lane, op, gen, waitedMs = Infinity,
                           noiseAfterMs = 8000, reqId = null) {
    S.tickBlocker = null;          // re-decided by this probe, never inherited
    // The face stays a few words; the rest of the sentence rides the note's hover (polish 10-18). The tip
    // gives no seconds, because the spinner beside the note already counts the same wait.
    const say = (face, tip = "") => { S.tickNote = face; S.tickTip = tip; };
    const get = (url) => (typeof BuildProfile !== "undefined" ? BuildProfile.fetch : fetch)(url, { cache: "no-store" });
    let d = null;
    // GET /api/lanes answers from the serve's memory, where the whole status took its interpreter for about 24 ms
    //. A serve that lists no `pending` there, or fails the read, is asked for the whole status: the fallbacks
    // below read it, gpu_queue included, and the faults below are that read's.
    try {
      const l = await (await get("api/lanes")).json();
      if (Array.isArray(l?.lanes?.pending)) d = l;
    } catch (e) { /* asked again whole */ }
    if (!d) {
      let r = null;
      try {
        r = await get("api/status");
      } catch (e) {
        // (A) A plain GET to this origin did not complete. A reply that will not parse is a different fault.
        if (gen === S.tickGen)
          say("status probe failed", "no reply to a plain status request — the network, TLS, " +
            "or the server itself");
        return;
      }
      try {
        d = await r.json();
      } catch (e) {
        if (gen === S.tickGen)
          say("status probe unreadable", "the server replied to a status probe with something " +
            "this page could not read");
        return;
      }
    }
    // A probe that resolves after its tick ended describes a wait that is over.
    if (gen !== S.tickGen) return;
    const lanes = (d && d.lanes && typeof d.lanes === "object") ? d.lanes : {};
    const act = Array.isArray(lanes.active)
      ? lanes.active.filter((l) => l && l.op) : [];
    // A project build's lane is the project, so match either spelling.
    const isMine = (l) =>
      (name && l.name === name) || (lane && (l.lane === lane || l.name === lane));
    const mine = act.filter(isMine);
    // `<op>_upgrade` is this dispatch's phase B, not something we are queued behind.
    const ours = (o) => !op || o === op || o === op + "_upgrade";
    const same = mine.filter((l) => ours(l.op));
    const secs = (l) => Math.round((l.elapsed_ms || 0) / 1000);
    // (B) `pending` holds every request the server has, lane or not: its answer comes first.
    const pend = Array.isArray(lanes.pending)
      ? lanes.pending.filter((l) => l && l.stage) : [];
    // By request id when this dispatch minted one, else by subject.
    const mineP = reqId
      ? pend.filter((l) => l.req_id === reqId)
      : pend.filter((l) => isMine(l) && ours(l.op));
    if (mineP.length) {
      const p = mineP[0];
      // Its run waits in the KernelBox server's own GPU line: say what holds the GPU ahead of it, a stopping call
      // included. /api/lanes carries no queue, so it is read here, and only while the run waits in that line.
      if (p.batch_status === "queued") {
        let gq = "";
        try { gq = gpuQueueNote(await (await get("api/gpu_queue")).json()); } catch (e) { /* the stage says it */ }
        if (gen !== S.tickGen) return;
        if (gq) { say(gq); return; }
      }
      if (p.blocked_by && p.blocked_by.lane)
        S.tickBlocker = {lane: p.blocked_by.lane, op: p.blocked_by.op,
                       name: p.blocked_by.name || p.blocked_by.lane};
      // "running" restates the spinner on a normal build, so it waits for `noiseAfterMs`. No seconds: the
      // spinner's own count beside it is the same wait ("15.1 s · the server is running it (14 s in)").
      if (p.stage === "running") {
        // Suppressing still clears an earlier probe's sentence about a wait that ended.
        say((waitedMs >= noiseAfterMs) ? "the server is running it" : "");
        return;
      }
      say("the server has it: " + p.stage + " (" + secs(p) + " s in)");
      return;
    }
    // (C) Absence from `pending` is conclusive: reading `active` too could only find
    // someone else's op and call it ours. Below is the fallback for a server without it.
    if (Array.isArray(lanes.pending)) {
      // No probe time in the tip: a number that changed every probe repainted the head and moved an open tip.
      say("sent, no reply yet", "the server answers its status probes but does not list the request");
      return;
    }
    if (same.length) {
      say((waitedMs >= noiseAfterMs) ? "the server is running it" : "");
      return;
    }
    if (mine.length) {
      say("QUEUED behind " + (mine[0].op || "an op") + " on " +
        (mine[0].name || mine[0].lane) + " (" + secs(mine[0]) + " s in)");
      // The exact lane key: the server refuses a key it cannot match.
      S.tickBlocker = {lane: mine[0].lane, op: mine[0].op,
                     name: mine[0].name || mine[0].lane};
      return;
    }
    const cap = Number(lanes.max_parallel_ops);
    if (act.length && isFinite(cap) && cap > 0 && act.length >= cap) {
      say("QUEUED for capacity — " + act.length + " ops running, " +
        "limit " + cap);
      return;
    }
    // When this serve is idle, the wait is almost always the KernelBox server's one
    // shared GPU; /api/status gpu_queue says what is ahead of us.
    const gq = gpuQueueNote(d);
    if (gq) { say(gq); return; }
    say("sent, no reply yet", "this server does not report the " +
      "requests it is holding, so the wait cannot be named");
  }
  // Every field is optional: hidden rows still count in the totals, so counts are used when rows are absent.
  function gpuQueueNote(d) {
    const q = d && d.gpu_queue;
    if (!q || typeof q !== "object" || q.shown === false) return "";
    if (q.pending || q.error) return "";
    const t = (q.totals && typeof q.totals === "object") ? q.totals : null;
    const rows = Array.isArray(q.entries) ? q.entries : [];
    const running = rows.filter((e) => e && e.state === "running");
    const secsOf = (ms) => Math.round(Number(ms || 0) / 1000);
    const whose = (e) => e.mine ? "your own earlier run"
      : (e.actor === "human" ? "another person's run" : "background agent work");
    const what = (e) => e.tool ? (" (" + e.tool
      + (e.items ? " \u00d7 " + e.items + " items" : "") + ")") : "";
    const ahead = t && Number(t.waiting) > 1
      ? ", " + (Number(t.waiting) - 1) + " more waiting" : "";
    const holder = running.find((e) => !e.mine) || running[0];
    if (holder) {
      return "QUEUED for the shared GPU \u2014 " + whose(holder) + what(holder) + " has it ("
        + secsOf(holder.running_ms) + " s in)" + ahead
        + ". It is interrupted for you automatically.";
    }
    if (t && Number(t.running) > 0) {
      return "QUEUED for the shared GPU \u2014 " + t.running
        + " job(s) running, " + (Number(t.waiting) || 0) + " waiting.";
    }
    // A stopping call (KernelBox) ended before Modal placed it, but holds its GPU slot until Modal
    // confirms the end, so a run can wait behind it.
    const stopping = rows.filter((e) => e && e.state === "stopping");
    const stopper = stopping.find((e) => !e.mine) || stopping[0];
    if (stopper) {
      return "QUEUED for the shared GPU \u2014 " + whose(stopper) + what(stopper)
        + " ended but holds its GPU slot until Modal confirms it stopped" + ahead + ".";
    }
    if (t && Number(t.stopping) > 0) {
      return "QUEUED for the shared GPU \u2014 " + t.stopping + " ended job(s) still hold a GPU "
        + "slot until Modal confirms they stopped, " + (Number(t.waiting) || 0) + " waiting.";
    }
    return "";
  }
  function stopProbe() {
    if (S.tickProbe) { clearInterval(S.tickProbe); S.tickProbe = null; }
    S.tickGen += 1;                  // in-flight probes are now stale
    S.tickNote = "";
  }
  // A prefix's plain words (a note such as "the trace reads the BUILT source…") give way like its timings, so
  // each top-level run of words is wrapped in a span the strip can cut (chrome.css .ed-tick-txt); its badges and
  // separators stay as they are. A string pass, not a DOM one: the node harnesses lift startTick alone.
  function tickPre(html) {
    let out = "", text = "", depth = 0;
    const flush = () => {
      // its words are its hover too: while a tick runs the head has none (srcide.js fitFoot)
      out += /[\p{L}\p{N}]/u.test(text.replace(/&[a-z]+;|&#\d+;/g, ""))
        ? '<span class="ed-tick-txt" title="' + text.trim().replace(/"/g, "&quot;") + '">' + text + "</span>" : text;
      text = "";
    };
    for (let i = 0; i < html.length;) {
      if (html[i] !== "<") {
        if (depth) out += html[i]; else text += html[i];
        i++; continue;
      }
      let j = i + 1, q = "";                  // the tag's end, past any ">" inside a quoted attribute
      for (; j < html.length && (q || html[j] !== ">"); j++)
        if (q ? html[j] === q : (html[j] === '"' || html[j] === "'")) q = q ? "" : html[j];
      const tag = html.slice(i, j + 1);
      if (!depth) flush();
      depth += tag[1] === "/" ? -1 : (/\/>$|^<(br|img|wbr)\b/i.test(tag) ? 0 : 1);
      out += tag; i += tag.length;
    }
    flush();
    return out;
  }
  // Returns this tick's token: one live interval at a time and one painter at a
  // time (an op that lost the strip to a newer one goes silent). Ops that can
  // outlive another pass it to stopTick()/tickOwned().
  function startTick(label, prefixHtml, cancelName, laneHint, opName,
                     reqId, startedAt) {
    stopTick();                      // never leave a second interval painting
    const mine = ++S.tickSeq;          // ...this op owns the strip from here
    const pre = prefixHtml ? tickPre(prefixHtml) : "";
    const building = /build|compil|verif|split|saving|patch/i.test(String(label));
    // Internal compile, proof and save steps share one visible milestone and clock.
    const chain = S.DOC?.shot || S.firing > 0;
    const t0 = startedAt ?? ((building || chain) && S.DOC?.operation
      ? (S.DOC.operation.startedAt ?? performance.now()) : performance.now());
    S.tickStartedAt = t0;
    // The reply of a cancel that sent the edit again (liveedit.js cancelAnswered) stays with the build it sent,
    // through all that build's steps, which share t0: the build's line replaced the reply at once.
    const cn = S.cancelNote;
    if (cn && cn.t0 === undefined && cn.doc === S.DOC) cn.t0 = t0;
    const cancelled = building && cn && cn.t0 === t0 ? cn : null;     // with a building step only
    if (cn && !cancelled) {                                // a later op, or another document's: never with it
      S.cancelNote = null;
      if (/^<div class="ed-cancelnote">/.test(_statusChildren().body.__html || "")) setStatusBody("");
    }
    let tip = String(label);
    if (building && pre && typeof document !== "undefined" && document.createElement) {
      const plain = document.createElement("span");
      plain.innerHTML = pre;
      if (plain.textContent) tip += " · " + plain.textContent.trim();
    }
    S.tickSubject = cancelName || null;
    if (cancelName) {
      cancelSent.delete(String(cancelName));
      cancelSent.delete(String(cancelName) + "|blocking");
    }
    // Head only: a previous error's body stays still while the new attempt runs, but for its hint, which was advice
    // for that attempt and hides with its head. Hidden, not removed: the body's markup is unchanged, so an identical
    // later failure is a skipped write (setStatusBody shows the hint again) and an open stderr fold stays open.
    const { body } = _statusChildren();
    const oldHint = body && body.querySelector && body.querySelector(":scope > .ed-body-hint");
    if (oldHint) { oldHint.hidden = true; body.__hint = oldHint; }
    // A prefix (the build's summary in front of a patch) gives way first, so the running label and its seconds
    // stay readable on a narrow strip (chrome.css .ed-tick-pre).
    const paint = () => {
      if (mine !== S.tickSeq) return;
      // The cancel's words take a row of their own above the strip, where a build's details go: the strip is one
      // fixed line, and a narrow pane cut them from it to nothing. Each paint shows the row again, as it does the
      // line, so a write there mid-build (a refusal's) hides it for one paint at most; busySync ends it.
      if (cancelled) setStatusBody('<div class="ed-cancelnote">' + cancelled.html + "</div>");
      const elapsed = performance.now() - t0;
      const noteTip = S.tickNote + (S.tickTip ? " — " + S.tickTip : "");
      const ms = window.KElapsed?.format(elapsed) || "";
      const html = (pre ? '<span class="ed-tick-pre"' + (building ? ' hidden' : '') + '>' + pre + "</span> " : "") +
        KElapsed.wait((building ? "building" : label) + "&hellip;", t0, {
          className: "ed-tick-run", clockClass: "ed-ms", clockText: "\u0000",
          title: tip + (building && S.tickNote ? " · " + noteTip : "") }) +
        // the note's hover leads with its own words, which a narrow strip may have cut to "sent,…"
        (S.tickNote && !building ? ' <span class="ed-tick-note" title="' +
          esc(S.tickNote + (S.tickTip ? " — " + S.tickTip : "")) + '">&middot; ' + esc(S.tickNote) + "</span>" : "") +
        // Ours first, then the one ahead, labelled: two bare "cancel" links would be worse.
        cancelLink(cancelName,
                   S.tickBlocker ? {label: "cancel mine"} : undefined) +
        (S.tickBlocker
          ? cancelLink(S.tickBlocker.lane || S.tickBlocker.name, {
              label: "cancel the " + (S.tickBlocker.op || "op") + " ahead",
              title: "interrupt " + (S.tickBlocker.op || "the operation") +
                     " on " + (S.tickBlocker.name || S.tickBlocker.lane) +
                     " — it is holding the lane this request needs"})
          : "");   // re-read: a sent cancel says "cancelling…"
      // Only the seconds changed: update them in place, so the note's and cancel's hovers survive the 100 ms tick.
      const { head } = _statusChildren();
      const msEl = head.__tickHtml === html && head.__html === head.__tickLast && head.querySelector
        && head.querySelector(".ed-tick-run > .ed-ms");
      if (msEl) msEl.textContent = ms;
      else setStatusHead(html.replace("\u0000", ms));
      head.__tickHtml = html;
      head.__html = head.__tickLast = html.replace("\u0000", ms);
    };
    const gen = S.tickGen;
    paint();
    S.DOC.statusKind = "busy";
    S.tick = window.KElapsed?.subscribe(paint);
    S.tickLabel = label;
    if (typeof KBusy !== "undefined") busySync();
    S.tickProbe = setInterval(() => {
      const waited = performance.now() - t0;
      if (waited < PROBE_AFTER_MS) return;
      probeWait(cancelName, laneHint, opName, gen, waited, undefined, reqId);
    }, PROBE_EVERY_MS);
    return mine;
  }
  // Artifacts whose cancel was sent, so the 10 Hz repaint keeps saying so.
  const cancelSent = new Set();
  // Two targets: a user queued behind someone else's build needs more than "cancel mine".
  // Scope "blocking" clears every lane between this artifact and its next op.
  function cancelLink(name, opts) {
    if (!name) return "";
    const o = opts || {};
    const scope = o.scope || "mine";
    const label = o.label || "cancel";
    if (cancelSent.has(scope === "mine" ? String(name)
                                        : String(name) + "|" + scope))
      return ' <span class="ed-cancel ed-cancelling">' + KElapsed.wait("cancelling…", S.tickStartedAt, {spinner:false}) + '</span>';
    const title = o.title ||
      "interrupt this operation — the kernel keeps its last state";
    return ' <a href="#" class="ed-cancel" data-n="' + esc(String(name)) +
      '" data-scope="' + esc(scope) + '" title="' + esc(title) + '"' +
      (!o.title || o.help ? ' data-tip="help"' : "") +
      ' data-ks-act="op-cancel">' + esc(label) + '</a>';
  }
  // No token: stop whatever is live (within-op restarts). With one: only the op
  // that owns the strip may stop it, so a late op cannot freeze a newer timer.
  function stopTick(token) {
    if (token != null && token !== S.tickSeq) return false;
    if (S.tick) { S.tick(); S.tick = null; }
    stopProbe();
    if (typeof KBusy !== "undefined") busySync();
    return true;
  }
  // The page's busy chip (busy.js): this pane's ops are one entry, from the press (S.busy) or the tick
  // until both are over. Its op is the tick's ("tracing on the GPU" is a CUDA trace), else a build;
  // the hover is the strip's own words, the stop its [cancel]. paintButtons calls it on every flip.
  const TICK_OPS = [[/^tracing/, "CUDA trace"], [/^verifying/, "verify"], [/patch/, "inline SASS"]];
  const tickOp = (label) => (TICK_OPS.find(([re]) => re.test(String(label || ""))) || [0, "build"])[1];
  function busySync() {
    // A cancel's row ends with the build it was shown above, however that build ends: an outcome, a refusal, or a
    // build given up when its document went away. That document's place may be a kept one (selectDocument).
    const cn = S.cancelNote;
    if (cn && cn.t0 !== undefined && !S.busy && !S.tick) {
      S.cancelNote = null;
      const body = cn.doc === S.DOC ? _statusChildren().body : cn.doc.body;
      if (body && /^<div class="ed-cancelnote">/.test(body.__html || "")) { body.innerHTML = ""; body.__html = ""; }
    }
    if (typeof KBusy === "undefined") return;
    const work = () => !!((S.busy && !S.traceInFlight) || S.tick || S.inlineSassInFlight > 0);
    const on = () => work() || S.firing > 0;
    if (!on()) { KBusy.end("build"); return; }
    const o = { host: "#edStatus", pane: "orig", alive: on, quiet: !work(), title: () => {
      const h = S.tick && typeof document !== "undefined" && document.getElementById("edStatusHead");
      return S.tickLabel || (h ? h.textContent : "");
    } };
    if (S.tick) o.op = tickOp(S.tickLabel);
    if (S.tick && S.tickStartedAt != null)
      o.t0 = S.tickStartedAt;
    else if (S.busy && !S.traceInFlight && S.DOC.operation?.startedAt != null)
      o.t0 = S.DOC.operation.startedAt;
    // between a build and its armed run (or multi-perf's steps) the entry only bridges: the run's own leads
    else if (!work()) {
      const V = typeof LaunchRules !== "undefined" && LaunchRules.VERBS ? LaunchRules.VERBS : {};
      o.op = (V[S.firingMode] && V[S.firingMode].label) ||
        ((globalThis.LiveParts && LiveParts.CHAINS || {})[S.firingMode] || String(S.firingMode || "build"));
    }
    if (o.t0 != null) o.group = o.t0;
    if (!KBusy.update("build", o)) KBusy.begin("build", Object.assign({ op: "build" }, o));
  }
  function tickOwned(token) { return token == null || token === S.tickSeq; }
  // When a switched-away kernel's op finishes, its stale tick must not linger over the current one.
  function resetStatusToCurrent() {
    if (S.DOC.dirty) { setStatus(DIRTY_HTML, "warn"); S.DOC.statusKind = "dirty"; }
    else { setStatus(IDLE_HTML); S.DOC.statusKind = "idle"; }
  }
  // The serve compiles in a scratch directory, so nvcc names every file by a long absolute path that pushed the
  // diagnostic itself past the pane's right edge. The face shows the file's own name. The fold is the detail,
  // so it drops only the scratch root (proof_link.py PROOF_LINK_PREFIX) and keeps project paths such as
  // include/a/util.h, which two headers of one name need, and every path outside the scratch root.
  const shortPaths = (ln) => ln.replace(/(^|[\s"'(])\/\S*\/([^/\s"']+)/g, "$1$2");
  const scratchPaths = (ln) => ln.replace(/(^|[\s"'(])\/\S*?\/proofroot-[0-9a-f]+\//g, "$1");
  // "line 17: identifier ..." from nvcc's "file.cu(17): error: identifier ...", or the line as it was.
  function errWords(ln, line) {
    const m = /(?:\(\d+\)|:\d+(?::\d+)?):\s*(?:(?:catastrophic|fatal)\s+)?error\b[^:]*:\s*(\S.*)$/.exec(ln);
    return m ? "line " + line + ": " + m[1] : ln;
  }
  // The compiler choice NVRTC refuses with its own sentence, and nvcc is not to blame for that.
  const rejected = stderr => (/^NVRTC\b/.test(String(stderr || "")) ? "NVRTC" : "NVCC") + " rejected the source";
  function firstErrLine(stderr) {
    for (const ln of String(stderr).split("\n"))
      if (ERR_RE.test(ln))
        return shortPaths(ln.trim());
    return "";
  }
  function markErrLines(stderr) {
    let first = true;
    return String(stderr).trimEnd().split("\n").map(scratchPaths).map(ln => {
      if (ERR_RE.test(ln)) {
        const cls = first ? "ed-errhi" : "ed-errln"; first = false;
        return '<span class="' + cls + '">' + esc(ln) + "</span>";
      }
      return esc(ln);
    }).join("\n");
  }
  // Server-side stage breakdown (stagebar.js), silent when the response carries none.
  function stageBar(p, opts) {
    return (window.StageBar && p) ? StageBar.html(p.timings, opts) : "";
  }
  // A build's panel (stagebar.js buildHtml): the line of where its time went, up to `endLabel`, and the tables
  // behind it, on the build's dispatch clock. totalMs is from the build operation's start, which is that clock's zero
  // (null: up to now, for an outcome with no timed render). The line counts from the clock's start, as the face's milestones do: a Run press that
  // built first started the clock at the click, and the time to the build's "build dispatch" mark is the line's
  // first part. "" without a clock that still holds the build, and for a `bare` call, which only takes the snapshot
  // (for a source build, its paint on the clock).
  function buildPanel(p, totalMs, clkId, endLabel, failed, bare) {
    const BP = typeof BuildProfile !== "undefined" ? BuildProfile : null;
    if (!window.StageBar || !StageBar.buildHtml || !BP || !BP.e2e || clkId == null || !p) return "";
    if (!BP.e2e(clkId)) return "";
    const at0 = buildStartAt(clkId);
    let prof = null;
    if (totalMs != null) { const w = BP.finish(totalMs, clkId); prof = w && w.profile; }
    else if (BP.profileOf) prof = BP.profileOf(clkId);
    if (!prof || bare) return "";
    const first = p.edit_to_first_paint_ms;
    return StageBar.buildHtml(prof, {
      start_ms: 0, dispatch_ms: at0, end_ms: totalMs != null ? totalMs : prof.total_ms,
      paint_ms: typeof first === "number" ? at0 + first : null,
      end_label: endLabel, failed: !!failed, open: !!failed, timings: p.timings });
  }
  const num0 = (v) => (typeof v === "number" && isFinite(v)) ? v : 0;
  // Where the build started on its clock: after the click, for a Run press that built first (its "build dispatch"
  // mark), else 0, the clock's own start.
  function buildStartAt(clkId) {
    const BP = typeof BuildProfile !== "undefined" ? BuildProfile : null;
    const d = BP && BP.e2e && clkId != null ? BP.e2e(clkId) : null;
    return d ? num0(((d.marks || []).find(m => m && m.name === "build dispatch") || {}).at_ms) : 0;
  }
  function renderUnreachable() {
    setStatus('<span class="badge bad">server not running</span> reload the page once it is back', "bad");
    S.DOC.statusKind = "bad";
  }
  // The compiler said the build's arch lacks something (the serve's arch_refused, nvtools.arch_refusal). Name the arch
  // and what it lacks, and offer a GPU whose arch has it, never a guess: the one the serve says the same source,
  // files and flags last built for (built_for; a clean editor proves nothing, since a define in the build settings
  // changes what compiles), else the oldest open GPU at the compiler's floor, which the serve sends only when every
  // missing name came with one (an sm_90a-only source on an L4 install). The New dialog's
  // switchTarget prefers a B200 for its Blackwell examples; here the cheapest GPU that compiles it is the offer.
  const archNum = (a) => { const m = /^sm_(\d+)/.exec(String(a || "")); return m ? Number(m[1]) : 0; };
  function archLacks(r) {
    const B = window.Boundary;
    if (!r || !Array.isArray(r.missing) || !r.missing.length || !B || !B.canonArch) return null;
    const arch = B.canonArch(r.arch) || String(r.arch || "this arch");
    const nb = B.nextBuild ? B.nextBuild(S.DOC.arch) : null;
    const gt = nb && nb.gpu ? nb.gpu : (B.buildGpu ? B.buildGpu(S.DOC.arch) : null);
    // names as shown (a local server's board under its own name, boundary.js gpuName); `to` stays the label sent
    const nm = (x) => (x && B.gpuName ? B.gpuName(x) : x);
    const on = gt && B.canonArch(B.archOfGpu(gt)) === arch ? nm(gt) : null;
    // the launch plan or the project chose that GPU, and the header's pick ranks below both: a switch there would
    // build for the same GPU again, so the words say what to change instead
    if (nb && (nb.how === "plan" || nb.how === "project")) {
      const n0 = r.missing.length;
      return { arch, on, what: r.missing.slice(0, 3).join(", ") + (n0 > 3 ? " and " + (n0 - 3) + " more" : ""),
               to: null, why: nb.how === "plan"
                 ? "The launch plan pins the " + nm(nb.gpu) + ": give it another gpu to build for an arch that has it."
                 : "The project names the " + nm(nb.gpu) + " as its GPU: change its gpu_type to build for an arch that has it." };
    }
    const n = r.missing.length;
    const what = r.missing.slice(0, 3).join(", ") + (n > 3 ? " and " + (n - 3) + " more" : "");
    const co = B.compileOnly ? B.compileOnly() : null;
    const open = (B.gpus ? B.gpus() : []).filter(g => g && g.selectable !== false &&
                                                     B.canonArch(g.sm_arch) !== arch);
    let to = null, why = "";
    const last = B.canonArch(r.built_for);
    if (!co && last && last !== arch) {
      const g = open.find(x => B.archAccepts(x.sm_arch, last));
      if (g) { to = g.gpu_type; why = "This same source last built for " + last + ", which the " + nm(to) + " runs."; }
    }
    if (!co && !to && r.floor) {
      const fit = open.filter(g => archNum(g.sm_arch) >= archNum(r.floor))
        .sort((a, b) => archNum(a.sm_arch) - archNum(b.sm_arch));
      if (fit.length) {
        to = fit[0].gpu_type;
        why = "The compiler asks for " + r.floor + " or newer, and the " + nm(to) + " is " + fit[0].sm_arch + ".";
      }
    }
    // a server with one GPU has no menu to pick from (boundary.js onlyGpu)
    if (!to) why = co ? "Compile only builds for " + arch + ": pick an arch that has it."
      : B.onlyGpu && B.onlyGpu() ? "This server has no other GPU to build for."
      : "Pick a GPU whose arch has it in the header's GPU menu.";
    return { arch, on, what, to, toName: nm(to), why };
  }
  // The offer leads the details above the strip (#edStatusBody), never the strip itself: the strip is one line,
  // and a row appended there squeezed the head to nothing and pushed the button past the pane's edge. The next
  // outcome rewrites the body, which retires the offer.
  function archSwitchHtml(lacks) {
    return '<div class="ed-archswitch">The compiler refused ' + esc(lacks.what) + " for " + esc(lacks.arch) +
      (lacks.on ? ", the arch of the " + esc(lacks.on) + " this build targets" : "") + ". " + esc(lacks.why) +
      (lacks.to ? ' <button type="button" id="edArchSwitch" data-wait-label="Switching to ' + esc(lacks.toName) + '" data-gpu="' + esc(lacks.to) +
        '" data-name="' + esc(lacks.toName) + '" title="Make the ' + esc(lacks.toName) +
        ' the studio\'s GPU and build again" data-tip="help">Switch to ' + esc(lacks.toName) + "</button>" : "") + "</div>";
  }
  // onclick, not a listener: an identical body is a skipped write, so the same button can be wired twice.
  function wireArchSwitch() {
    const btn = document.getElementById("edArchSwitch");
    if (!btn) return;
    btn.onclick = async () => {
      const to = btn.dataset.gpu, doc = S.DOC, sel = S.DOC.selection, LE = window.LiveEdit;
      const name = btn.dataset.name || to;      // as shown; `to` is the label sent
      if (btn.disabled || !window.Boundary || !Boundary.setGpu) return;
      btn.disabled = true;
      KElapsed.show(btn, "Switching to " + esc(name) + "…", true, performance.now());
      const r = await Boundary.setGpu(to);
      if (!r || !r.ok) {
        btn.disabled = false;
        btn.textContent = "Switch to " + name;
        btn.title = "Could not switch to " + name + ": " + ((r && r.error) || "the serve said no");
        return;
      }
      // this click is the switch's rebuild: the auto-build chain's own one would build twice (launchrun.js runOn)
      if (LE && LE.cancelSassInput) LE.cancelSassInput();
      // another kernel opened meanwhile was not refused, so it builds only when someone asks
      if (S.DOC !== doc || S.DOC.selection !== sel) { btn.textContent = "Switched to " + name; return; }
      if (LE && LE.recompile) await LE.recompile();
      // a build that could not start (busy, read-only) writes no outcome, which would leave this row stuck
      if (btn.isConnected && S.DOC === doc) { btn.disabled = false; btn.textContent = "Build for " + name; }
    };
  }
  // serve/recompile.py `saved_during_build`: a save of this kernel's source landed while the build ran (the page's own
  // watched-file sync, or an agent's edit of the watched file). The build kept nothing of its own and the save stands,
  // so the one next step builds that save. Its button (buildSaved) first has the editor take each watched source's
  // text on disk (FileWatch.loadSaved), so it never builds older editor text, and it never replaces typing the disk
  // lacks without a second press whose label says so. Nothing builds on its own. The strip keeps one line: its
  // button travels to the strip's actions, which never shrink (chrome.js hoistActs, for a `source-` action), and the
  // whole sentence opens in the strip's details, which float above the footer, so the editor never moves.
  function renderSavedDuringBuild(p) {
    // The serve's last sentence tells an API caller to send the file's current text; the page's button does that.
    const said = String(p.error || "A save of this kernel's source landed while the build ran, so nothing was built.")
      .replace(/\s*To build the saved text\b[^.]*\.\s*$/, "");
    // (the serve's sentence says the file is kept; an older or shorter one gets it said here)
    const kept = /\bkept\b/i.test(said) ? said : said + " Your save was kept.";
    // Every file the refusal names (`files`, whose first is `file`), kept for the press, which checks them again.
    const files = (Array.isArray(p.files) && p.files.length ? p.files : p.file ? [p.file] : []).map(String);
    S.DOC.savedRefusal = { files, kept };
    const FW = window.FileWatch;
    // Only watched sources that feed every saved file can read them all again: with any of them unwatched, the button
    // would build the editor's older text of that one.
    if (FW && FW.loadSaved && FW.covers && FW.covers(files)) {
      savedLine("Build the saved text", false, kept, [kept, "Build the saved text reads the watched " +
        (files.length > 1 ? "files" : "file") + " again, puts their text in the editor where the editor lacks it, " +
        "and builds that."]);
      return;
    }
    watchLine();
  }
  // The page sees a save only through a watched file, so with one of the saved files unwatched its editor may hold
  // older text: a build from it would write that text over the save. The one step is to watch the file, which brings
  // the saved text in.
  function watchLine() {
    const { files, kept } = S.DOC.savedRefusal || { files: [], kept: "" };
    const FW = window.FileWatch;
    const missing = FW && FW.covers ? files.filter(f => !FW.covers([f])) : files;
    const what = (missing.length ? missing : files).join(", ") || "that file";
    savedLine(FW && FW.open ? /* not a wait: a button that opens the watch popover. */ "Watch the file…" : "", false, "This page does not watch " + what + ": watch it first",
      [kept, "This page does not watch " + what + ", so its editor may hold older text, and a build would write " +
        "that text over the save. Watch the file to bring the saved text in before you build."], "source-watch-file");
  }
  // serve/recompile.py `fallback_unverified`: a phase B failed, and the serve could not prove that the page's
  // automatic retry of the same text would write over no save, so it built nothing. The person's press decides: Build
  // builds the editor's text, as the header's Build does (pageacts.js source-rebuild).
  function renderFallbackUnverified(p) {
    // The serve's last sentence tells the caller to build again; the line's Build button does that.
    const said = String(p.error || "The background verify of this build was lost, and the serve can no longer tell " +
      "whether a file of the kernel was saved since, so nothing was built.").replace(/\s*Build again\b[^.]*\.\s*$/, "");
    savedLine("Build", false, said, [said, "Build builds the editor's text, as the header's Build does."],
      "source-rebuild");
  }
  // `full`: the details' paragraphs, open at first. `act`: the button's page action (pageacts.js).
  function savedLine(label, replace, short, full, act = "source-build-saved") {
    const id = { "source-build-saved": "edBuildSaved", "source-watch-file": "edWatchSaved" }[act] || "edBuildAgain";
    const button = !label ? "" : '<button type="button" id="' + id + '" data-ks-act="' + act + '"' +
      (replace ? ' data-replace="1"' : "") + ">" + esc(label) + "</button> ";
    // (no badge: the sentence says nothing was built, and a ~700 px Source pane's footer has room for the button and
    // the details toggle only)
    setStatusHead(button + '<span class="ed-clamp" title="' +
      esc(full.join(" ")) + '">' + esc(short) + "</span>" +
      ' <a href="#" class="ed-fold-toggle" data-ks-act="fold" aria-expanded="true">details</a>' +
      '<span class="ed-fold ed-saved">' + full.map(t => "<p>" + esc(t) + "</p>").join("") + "</span>", "warn");
    setStatusBody("");
    S.DOC.statusKind = "saved";       // (liveedit.js computeDirty keeps this line through the save landing)
  }
  // The press of "Build the saved text" (pageacts.js source-build-saved). A build that could not start (another one
  // running) leaves the line, and its button works again.
  async function buildSaved(btn) {
    const doc = S.DOC, sel = S.DOC.selection, FW = window.FileWatch;
    if (!btn || btn.disabled || doc.statusKind !== "saved" || !FW || !FW.loadSaved || !window.LiveEdit) return;
    btn.disabled = true;
    try {
      // (loadSaved checks the saved files' watch again: one removed since the line was drawn is read by nobody)
      const r = await FW.loadSaved(btn.dataset.replace === "1", (doc.savedRefusal || {}).files || []);
      if (S.DOC !== doc || S.DOC.selection !== sel || r.state === "switched") return;
      const names = (r.files || []).join(", ") || "the watched file";
      if (r.state === "ready") await LiveEdit.recompile({ trigger: "build the saved text" });
      else if (r.state === "unwatched") watchLine();
      else if (r.state === "unreachable") renderUnreachable();
      else if (r.state === "typed") {
        savedLine("Replace typing & build", true, "Your typing in " + names + " differs from the saved text",
          ["Your typing in " + names + " differs from the saved text.", "Replace typing & build puts the saved " +
            "text in the editor (Ctrl/⌘Z brings your typing back) and builds it. Build builds your typing " +
            "instead."]);
      } else if (r.state === "held") {
        const why = "The saved text of " + names + " waits for the agent's go, and it lands in the editor with that go.";
        savedLine("", false, why, [why]);
      } else {
        savedLine("Build the saved text", false, "The page could not read the saved text of " + names,
          ["The page could not read the saved text of " + names + (r.error ? " (" + r.error + ")" : "") +
            ", so nothing was built."]);
      }
    } finally { if (btn.isConnected) btn.disabled = false; }
  }
  function renderOpError(op, http, p, snapshot = S.DOC.operation?.snapshot) {
    const stage = (p && p.stage) || "error";
    if (p?.diagnostics?.length) {
      const by = {};
      let first = null;
      // each marker's hover links the refusal's entry on the inline SASS reference page
      const ref = window.OutputPaneInsass?.insassRefCode?.(p) || null;
      for (const d of p.diagnostics) {
        const path = diagnosticPath(d.file);
        if (path == null || !(d.line > 0)) continue;
        const k = S.DOC.key(path);
        // A header may not have a model until its tab has been opened.
        if (window.LiveEdit?.ensureModel) LiveEdit.ensureModel(path);
        (by[k] || (by[k] = [])).push({line: d.line, sev: "error", msg: d.message, ref});
        if (!first) first = {...d, path};
      }
      SrcView.setMarkers(by);
      setCompileErr({name: S.DOC.name, file: S.DOC.file, kind: "inline-sass",
        path: first?.path || "", line: first?.line || null, text: p.error}, snapshot);
      S.DOC.inlineError = p;
      S.DOC.statusKind = "bad";
      // The footer's problems chip opens the list and Build sits in the header, so the reason has the room to itself.
      // A one-file document's face starts at the line, as a compile error's does: "in kernel.cu on" took the room.
      const at = !S.DOC.multi && first ? /^Inline SASS in \S+ on line (\d+):\s*/i.exec(String(p.error || "")) : null;
      const face = at ? "line " + at[1] + ": " + String(p.error).slice(at[0].length) : p.error;
      const report = window.OutputPane?.inlineSassStatus?.({...p, ok: false, error: face});
      // its hover keeps the whole sentence, file included
      setStatusHead(report?.html?.replace('title="' + esc(face) + '"', 'title="' + esc(p.error) + '"') ||
        '<span class="badge bad">inline SASS error</span> ' +
        '<span class="ed-firsterr" title="' + esc(p.error) + '">' + esc(p.error) + '</span>', "bad");
      setStatusBody("");
      return;
    }
    S.DOC.statusKind = "bad";
    // The person pressed cancel, so the line says only that: what the cancel left depends on when it landed (a build
    // whose first step already landed, or a project build that saved its source first, changed the page).
    if (stage === "cancelled") {
      setStatus('<span class="badge warn">cancelled</span>', "warn");
      S.DOC.statusKind = "warn";
      return;
    }
    if (op === "recompile" && p && p.code === "kernel_gone") {
      // serve/recompile.py: the kernel was deleted after this page opened it, and a build never makes it again
      // on its own, because other tabs would see it come back. Recreating it is a separate press. The button comes
      // first because the line is cut at its end, and a narrow Source pane cut a trailing button off.
      const why = "This kernel was deleted, maybe in another tab, so nothing was built.";
      setStatus('<span class="badge warn">deleted</span> <button type="button" id="edRecreate">Recreate it</button> ' +
        '<span title="' + why + '">' + why + "</span>", "warn");
      S.DOC.statusKind = "warn";
      const btn = document.getElementById("edRecreate");
      // onclick, as wireArchSwitch: an identical line is a skipped write that keeps this button
      if (btn) btn.onclick = async () => {
        if (btn.disabled || !window.LiveEdit || !LiveEdit.recompile) return;
        btn.disabled = true;
        // a build that could not start (another is running) leaves this line, so the button works again
        try { await LiveEdit.recompile({ recreate: true, trigger: "recreate a deleted kernel" }); }
        finally { if (btn.isConnected) btn.disabled = false; }
      };
      return;
    }
    if (op === "recompile" && p && p.code === "saved_during_build") {
      renderSavedDuringBuild(p);
      return;
    }
    if (op === "recompile" && p && p.code === "fallback_unverified") {
      renderFallbackUnverified(p);
      return;
    }
    if (stage === "busy" && p && p.error && !p.busy_lane && !p.busy_name) {
      // A busy that names no lane is the whole serve's (its parallel-operation limit, or a person's serve that could
      // not start the op's worker, serve/dispatch.py), so no kernel is "running another operation": its own words.
      setStatus('<span class="badge warn">busy</span> <span title="' + esc(p.error) + '">' + esc(p.error) + "</span>",
        "warn");
      S.DOC.statusKind = "warn";
      return;
    }
    if (stage === "busy" || http === 409) {
      // Per-lane busy (docs/CONCURRENCY.md): only this kernel is occupied, and by what.
      const who = (p && p.busy_name) ? esc(p.busy_name) : "this kernel";
      const what = (p && p.busy_op) ? esc(p.busy_op) : "another operation";
      const secs = (p && p.busy_elapsed_ms)
        ? " (" + (p.busy_elapsed_ms / 1000).toFixed(0) + " s in)" : "";
      // The lane key is the reliable cancel target; busy_name is only a display spelling.
      const target = (p && (p.busy_lane || p.busy_name)) || null;
      setStatus('<span class="badge warn">busy</span> ' + who +
        " is running " + what + secs + " — retry in a moment" +
        ((p && p.cancellable && target)
          ? ", or" + cancelLink(target, {label: "cancel it"}) +
            (S.tickSubject
              ? cancelLink(S.tickSubject, {
                  scope: "blocking",
                  label: "cancel everything ahead",
                  title: "interrupt every operation holding a lane this " +
                         "kernel needs",
                  help: true})
              : "")
          : ""), "warn");
      S.DOC.statusKind = "warn";
      return;
    }
    const hint = !(p && p.hint) ? ""
      : window.Boundary ? Boundary.hintHtml(p.hint)
      : '<div class="bnd-hint">' + esc(p.hint) + "</div>";
    // The hint is a block: in the footer's one-line head it cut the refusal and the editor bar in half, so it sits
    // in the body, above the footer, with the stderr fold.
    let head, first = "", bodyHint = "";
    const hintBox = (h) => h ? '<div class="ed-body-hint">' + h + "</div>" : "";
    const lacks = stage === "compile" ? archLacks(p.arch_refused) : null;
    if (lacks) {
      const said = lacks.arch + (lacks.on ? " (" + lacks.on + ")" : "") + " has no " + lacks.what;
      head = '<span class="badge bad">compile error</span> <span class="ed-firsterr ed-arch" title="' +
        esc(said) + '">' + esc(said) + "</span>";
    } else if (stage === "compile") {
      first = firstErrLine(p.stderr || "");
      // Its file is one of this document's, so the problems list has its row (chrome.css .ed-inlist).
      const errLine = first ? compileErrOf(p.stderr).line : null;
      const inList = errLine != null;
      // A one-file document's face starts at the error's words, after its line: the footer's room went to nvcc's
      // "file.cu(17): error: " and showed only "inline_sass…". The hover keeps nvcc's whole line.
      const said = inList && !S.DOC.multi ? errWords(first, errLine) : first;
      // One ellipsized line: a wrapping head would bounce the strip's height.
      head = '<span class="badge bad">compile error</span>' +
        (first ? ' <span class="ed-firsterr' + (inList ? " ed-inlist" : "") + '" title="' + esc(first) +
                 '">' + esc(said) + "</span>"
               : " " + rejected(p.stderr));
    } else if (stage === "timeout" || http === 504) {
      head = '<span class="badge bad">timeout</span> ' +
        esc((p && p.error) || "the operation exceeded the server's hard op-timeout");
    } else if (Panes.preview() && KPreview.refused(p)) {
      // the preview refused it (preview.js): its own words, never "disabled"
      const inLine = !!(window.KLine && KLine.on());
      head = '<span class="badge">' + (inLine ? LINE_BADGE : PREVIEW_BADGE) + '</span> ' +
        esc(p.error || (inLine ? LINE_STOPPED : KPreview.byInvite() ? INVITE_STOPPED : PREVIEW_STOPPED));
    } else if (stage === "disabled" || http === 403) {
      head = '<span class="badge bad">disabled</span> ' + esc((p && p.error) || "");
    } else if (/^mcp-/.test(stage)) {
      head = '<span class="badge bad">' + esc(stage) + '</span> ' +
        esc((p && p.error) || "KernelBox MCP boundary failure");
      bodyHint = hintBox(hint);
    } else {
      // An exec-stage fault carries a hint too, not only the mcp-* stages. A build says Build, as its button does,
      // and "error" is the stage of a reply that named none, so it is not shown.
      head = '<span class="badge bad">' + esc(op === "recompile" ? "build" : op) + " failed</span> " +
        (stage === "error" ? "" : '<span class="ed-stage">stage: ' + esc(stage) + "</span> ") +
        ((p && p.error) ? esc(p.error) : "");
      bodyHint = hintBox(hint);
    }
    // A failed op's breakdown matters most, even partial: where the time went names the bug. A build's panel is
    // tall, so it opens from the strip's details, a popover that scrolls (chrome.js footFold), already open; any
    // other op keeps its one-line chip on the strip.
    if (op === "recompile") {
      const clk = p && p.e2e_clock != null ? p.e2e_clock
        : (typeof BuildProfile !== "undefined" && BuildProfile.clockId ? BuildProfile.clockId() : null);
      const panel = buildPanel(p, null, clk, "error", true) || stageBar(p, { open: true });
      if (panel) head += foldHtml(panel);
    } else {
      const sb = stageBar(p);
      if (sb) head += " " + sb;
    }
    let details = "";
    if (p && p.stderr) {
      const n = String(p.stderr).trimEnd().split("\n").length;
      // The face says the first error and the squiggles mark every line, so the raw stderr is a closed fold;
      // it opens on its own only when the face could name no error. An open fold or problems list takes over
      // the face's line (chrome.css), so one error line is never read twice.
      details = '<details class="ed-stderr"' + (stage === "compile" && !first && !lacks ? " open" : "") +
        "><summary>" + esc(stage) + " stderr (" + n + " line" + (n === 1 ? "" : "s") +
        // One line has no caret to keep beneath it, so it wraps and its end is on screen.
        ")</summary><pre" + (n === 1 ? ' class="ed-oneline"' : "") + ">" + markErrLines(p.stderr) + "</pre></details>";
    }
    // An identical stderr is a skipped write, so the details' open state and scroll never move.
    setStatusHead(head, "bad");
    setStatusBody((lacks ? archSwitchHtml(lacks) : "") + bodyHint + details);
    if (lacks) wireArchSwitch();
    if (stage === "conflict" && p && Array.isArray(p.conflicts)
        && p.conflicts.length)
      conflictRecovery(p.conflicts);      // one-click merge/keep/take
  }
  // The worse of two outcomes on one line: a refused patch cannot read green.
  function worstKind(a, b) {
    const RANK = { idle: 0, ok: 1, dirty: 2, busy: 2, warn: 2, bad: 3 };
    if (!b) return a;
    if (!a) return b;
    return (RANK[b] || 0) > (RANK[a] || 0) ? b : a;
  }
  // A build of the source as written (verify "off": Split mode off, an agent's own, or a busy box's shed; or verify
  // "quick", which also compiled the split once to place the rows, docs/VERIFY_MODES.md) proved nothing, so its line
  // never reads as a proof, though the reply's `identical` is true (app_load.js equivBadgeHtml says the same on the
  // proof badge).
  function builtAsWritten(p) { return !!p && (p.verify_mode === "off" || p.verify_mode === "quick"); }
  const AS_WRITTEN_TIP = "NVCC compiled the source as written, with its own line information: no sub-expression " +
    "split and no identity proof, so each SASS row links to its statement and line";
  const QUICK_TIP = "NVCC compiled the source as written, and one compile of its split placed each SASS row on its " +
    "sub-expression where the split made the same instructions, and on its statement line elsewhere; no identity proof";
  // The build's summary as a value: the inline-SASS leg re-prints it in front of
  // its own half so the build's verdict never disappears. `add` = {html, cls,
  // wall, fold}: the patch half; `wall` stays in the details alongside the dispatch clock.
  function buildSummary(p, totalMs, add) {
    const clkId = p.e2e_clock ?? BuildProfile.clockId();
    // One zero for the whole fold: a Run press that built first counts from the click, as the panel's line and the
    // milestones do; any other build from its own start (an auto build's idle wait is before it).
    const at0 = Math.round(buildStartAt(clkId));
    const from = at0 > 0 ? "from your click" : "from the build's start";
    const shift = (v) => v == null ? v : v + at0;
    // What each number is, on its hover.
    const FIRST_PAINT = from + " to the machine code on screen";
    const DONE = { verified: from + " to the verified panes on screen",
                   saved: from + " to the saved version's panes on screen",
                   panes: from + " to the panes on screen" };
    // the proof's verdict arrives ahead of the save, so the panes it proves refresh only at the saved version
    const VERDICT = from + " to the proof's verdict: the split is proven, the version is still being saved, " +
      "and the panes refresh once it is";
    // Machine code on screen, proven, saved. On the payload, so an away-result rendered later still reports its
    // own timing.
    const firstMs = shift(p.edit_to_first_paint_ms);
    // the proof's verdict, pushed ahead of the save (livebuild.js verdictIn): the total then ends at the saved version
    const verifiedMs = shift(p.edit_to_verified_ms);
    // totalMs already counts from the operation's start, as its footer clock does
    const endMs = totalMs;
    // The routing is adaptive, so the mode is shown. A build of the source as written has no split and no proof to
    // name: its fast path only saved after the paint.
    const asWritten = builtAsWritten(p);
    const mode = p.upgraded
      ? ' &middot; <span class="ed-mode" title="the machine code went on screen first, then ' +
        (asWritten ? "the build was saved (built as written: no split, no proof)" : "the proof checked the split") +
        '">fast path</span>'
      : ' &middot; <span class="ed-mode" title="' +
        (asWritten ? "the compile of the source as written and its save" : "compile, split and proof") +
        ' in one request, then one render of the panes">single pass</span>';
    // The tick prefix asks for a bare summary: a fold repainted every 100 ms would snap shut.
    const bare = !!(add && add.bare);
    const done = verifiedMs != null ? "saved" : firstMs != null && !asWritten ? "verified" : "panes";
    // built even when bare: its finish() is also the source build's paint on the dispatch clock
    const built = totalMs == null ? "" : buildPanel(p, totalMs, clkId, done, false, bare);
    const panel = bare ? "" : built;
    // no timed render (an away result) or no clock left: the server's own stages
    const sb = panel || bare ? "" : stageBar(p);
    // Body-only fast path: a fold note; the chips already show the tiny time.
    const bodyOnly = p.body_only === true
      ? ' &middot; <span class="ed-mode" title="Only __sass__ block bodies ' +
        'changed, so the ' + (asWritten ? "last" : "verified") + ' build was reused' +
        '">body-only: compiler skipped</span>'
      : (p.body_only_why
        ? ' &middot; <span class="ed-clamp" title="body-only fast path ' +
          'declined: ' + esc(String(p.body_only_why)) +
          '">body-only declined: ' + esc(String(p.body_only_why)) + '</span>'
        : "");
    const meta = " <b>" + esc(p.artifact || "") + "</b>" +
      (p.stmts_transformed != null ? " &middot; " + p.stmts_transformed + " stmts split" : "") +
      mode + bodyOnly +
      ' &middot; ' + (asWritten ? "compile" : "compile+verify") + ' <b>' + p.elapsed_ms + " ms</b>" +
      (firstMs != null ? ' &middot; <span class="ed-clientms" title="' + FIRST_PAINT +
        '" data-tip="help">edit&rarr;first paint <b>' + firstMs + " ms</b></span>" : "") +
      // null: the build finished while the user was away; nothing was rendered to time.
      (verifiedMs != null ? ' &middot; <span class="ed-clientms" title="' + VERDICT +
        '" data-tip="help">edit&rarr;verified <b>' + verifiedMs + " ms</b></span>" : "") +
      (sb ? " &middot; " + sb : "");
    // The face: the verdict badge and the key timings; the rest rides the title and the fold.
    // the clock's own format, so a finished build reads what its clock last read
    const secs = (n) => KElapsed.format(n);
    const chip = (label, msVal, title) =>
      ' &middot; <span class="ed-clientms" title="' + title + '">' +
      secs(msVal) + " " + label + "</span>";
    const faceMs = (done) =>
      (firstMs != null
        ? chip("paint", firstMs, "edit&rarr;first paint " + firstMs + " ms: " + FIRST_PAINT)
        : "") +
      (verifiedMs != null ? chip("verified", verifiedMs, "edit&rarr;verified " + verifiedMs + " ms: " + VERDICT) : "") +
      (endMs != null
        ? chip(done, endMs, "edit&rarr;" + done + " " + endMs + " ms: " + DONE[done])
        : (firstMs == null && p.elapsed_ms != null
          ? chip("compile", p.elapsed_ms, "the server's " + (asWritten ? "compile" : "compile and proof") +
                 "; the build finished while you were away")
          : ""));
    // Server evidence kept per clock, so phase B replacing phase A never drops the queued wait.
    const waits = BuildProfile.clockHtml(clkId, "queue");
    // The build has its own completed duration. The dispatch clock also includes the GPU work and belongs
    // in the details; waiting for it on the face kept saying "building" throughout an armed run.
    // A bare summary rides a tick whose clock already times this build, so it adds no second number.
    const ms = bare ? "" : (totalMs != null ? chip("build", totalMs, "Time from the build's start to its completed panes.")
      : faceMs(done)) + waits;
    const half = (add && add.html) ? " &middot; " + add.html : "";
    const mid = ms + half;
    const foldMore = (add && add.fold) ? add.fold : "";
    const fold = (inner) => bare ? "" : foldHtml(inner);
    const scoped = Array.isArray(p.verify_scope) && p.verify_scope.length;
    const scopeSfx = scoped ? " (this function)" : "";
    const scopeTitle = scoped
      ? " Verified only: " + p.verify_scope.join(", ") +
        ". Other functions unverified. Enable Verify all functions for full coverage."
      : "";
    // The build's badge is never optional, even under a patch's half.
    let badge, inner, tail = "", kind;
    if (builtAsWritten(p)) {
      kind = "ok";
      const quick = p.verify_mode === "quick";
      badge = '<span class="badge info" title="' + esc(quick ? QUICK_TIP : AS_WRITTEN_TIP) + '">' +
        (quick ? "quick split" : "statement lines") + "</span>";
      inner = (quick ? "compiled the source as written and its split once: no proof —"
        : "compiled the source as written: no sub-expression split and no proof —") + meta;
      tail = compileTimeLink(bare);
    } else if (p.identical === true) {
      kind = "ok";
      badge = '<span class="badge ok" title="SASS identical' + scopeSfx +
        ' — split and unsplit builds of the edited source match; ' +
        'not a comparison with the pre-edit kernel.' + esc(scopeTitle) +
        '">&#10003;</span>';
      inner = "split &equiv; unsplit for the EDITED source" +
        (scoped ? " (scoped to " + esc(p.verify_scope.join(", ")) + ")" : "") +
        " —" + meta;
      tail = compileTimeLink(bare);
    } else if (p.verified && p.identical === false) {
      kind = "bad";
      badge = '<span class="badge bad" title="' + esc(scopeTitle) +
        '">&#10007; SASS differs' + scopeSfx + '</span>';
      inner = "splitting the EDITED source changed its codegen — mappings " +
        "are suspect (panes still refreshed)." + meta;
    } else {
      kind = "warn";
      badge = '<span class="badge warn">unverified</span>';
      inner = "recompiled without an identity proof —" + meta;
    }
    // the panel leads the details: where the time went, then the verdict's words
    let html = badge + clusterDimsNote(p) + releaseNote(p) + mid + fold(panel + inner + foldMore) + tail;
    kind = worstKind(kind, add && add.cls);
    // On the payload so every re-print keeps it.
    const voided = p.voided_actions;
    if (Array.isArray(voided) && voided.length) {
      html = '<span class="badge bad">proof FAILED — ' + voided.length +
             ' pending-window result' + (voided.length > 1 ? "s" : "") +
             ' VOID</span> ' + html;
      kind = "bad";
    }
    return { html: html, cls: kind, kind: kind };
  }
  // A build whose first compile ran another CUDA release than the pinned one says which, beside its badge: its reply's
  // compiler record (nvrtc_path.build_record) then carries cuda, build and tools. A pinned build's record has no cuda,
  // so its line is as it was. A compile-only preview's guest build says it the same way (liveedit.js guestBuild).
  function releaseNote(p) {
    const c = p && p.compiler;
    if (!c || !c.cuda) return "";
    const name = (c.used || c.choice) === "nvrtc" ? "NVRTC" : "NVCC";
    const tools = String(c.tools || "");
    const title = "The first compile ran " + name + " " + (c.build || c.cuda) + ". Disassembly, parsing and " +
      "scheduling use CUDA " + tools + ".";
    return ' &middot; <span class="ed-release" title="' + esc(title) + '">Built with ' + esc(name + " " + c.cuda) +
      ", tools " + esc(tools.split(".").slice(0, 2).join(".")) + "</span>";
  }
  // A source that writes __cluster_dims__((x, y, z)) compiles as __cluster_dims__(z): the doubled brackets are one
  // argument, and nvcc says nothing. The build says so beside its badge, with the serve's words for each place on
  // hover (the reply's cluster_dims_warning, serve/plan_infile_layer.py cluster_dims_warnings).
  function clusterDimsNote(p) {
    const said = p && p.cluster_dims_warning;
    if (!said) return "";
    return ' &middot; <span class="ed-clamp" title="' + esc(String(said)) +
      /* not a wait: the warning's own words, (...) standing for the numbers. */
      '">&#9888; __cluster_dims__((&hellip;)): only the last number counts</span>';
  }
  // The strip cuts that note in a narrow pane, and a phone has no hover. The serve's words are lines in nvcc's
  // form, so each place is also marked as a compiler's warning is: a squiggle with the sentence on its line, and
  // a count in the problems chip, whose list opens on a tap. A build that names no place takes an earlier
  // build's marks away (a manual-verify build clears nothing else), and an error on screen keeps its own marks.
  // The serve writes each posted path whole, so the line is read here and not by diagOf, which keeps a
  // compiler's base name only: two posted files with one base name each keep their own marks.
  function markClusterDims(p) {
    if (S.DOC.compileError) return;
    const by = {};
    String((p && p.cluster_dims_warning) || "").split("\n").forEach(ln => {
      // the first "(N): warning: " ends the path: no posted path holds a bracket, and the words after it may
      const m = /^(.+?)\((\d+)\): (warning: .*)$/.exec(ln);
      const path = m && diagnosticPath(m[1]);
      if (path == null) return;
      const k = S.DOC.key(path);
      (by[k] || (by[k] = [])).push({ line: +m[2], sev: "warning", msg: m[3] });
    });
    SrcView.setMarkers(by);
  }
  // A success line's compile-time link: after its verdict, beside the Compiler card's own button.
  function compileTimeLink(bare) {
    return bare ? "" : ' &middot; <a href="#" class="ed-fold-toggle ed-ctadv" title="One ' +
      'extra compile shows where NVCC time goes; the current build is untouched" ' +
      'data-tip="help" data-ks-act="ct-adv">compile time analysis</a>';   // pageacts.js runs KScopeCtAdv
  }
  // The milestone a finished build earns: "verified" only for a proof that passed, so a proof that found the SASS
  // differs never reads verified beside its red line, and a build of the source as written, which has no proof, reads
  // built.
  function doneMark(p) {
    return p && p.verified === true && p.identical !== false && !builtAsWritten(p) ? "verified" : "built";
  }
  // GPU work may still be running, but a completed build is already a useful milestone.
  function setBuildStatus(p, totalMs, add) {
    const summary = buildSummary(p, totalMs, add);
    stopTick();
    if (S.DOC.dirty) { resetStatusToCurrent(); return; }
    setStatus(summary.html, summary.cls);
    S.DOC.statusKind = summary.kind;
    window.LaunchPanel?.buildLanded?.(S.DOC.shot?.pressId);
    const mode = S.DOC.shot?.mode;
    const step = {run: "running…", time: "timing…", ktime: "Warp timeline…", trace: "tracing…", profile: "profiling…"}[mode];
    if (step) window.OutputPane?.advanceBusy?.(step, S.DOC.shot?.busyToken);
  }
  function renderRecompiled(p, totalMs, opts) {
    if (typeof BuildProfile !== "undefined" && BuildProfile &&
        typeof BuildProfile.clockId === "function" && p && typeof p === "object") {
      const id = p.e2e_clock ?? BuildProfile.clockId();
      if (id != null && p.e2e_clock == null) p.e2e_clock = id;
      if (typeof BuildProfile.mark === "function")
        // a verdict pushed ahead of the save keeps its own time (livebuild.js verdictIn)
        BuildProfile.mark(doneMark(p), { replace: p.edit_to_verified_ms == null }, id);
    }
    // By reply identity: the inline-SASS leg can only re-print the build it patches.
    S.DOC.build = { p: p, totalMs: totalMs };
    markClusterDims(p);
    if (!(opts && opts.hold)) setBuildStatus(p, totalMs, null);
    // held for its inline SASS patch: the build's paint goes on the clock, and its line waits for the patched panes
    else { buildSummary(p, totalMs, { bare: true }); S.DOC.statusKind = "busy"; }
  }
  // The build succeeded but the pane re-render threw: the panes still show the previous artifact.
  function renderReloadFailed(p, err) {
    const clk = p && p.e2e_clock != null ? p.e2e_clock
      : (typeof BuildProfile !== "undefined" && BuildProfile.clockId ? BuildProfile.clockId() : null);
    const panel = buildPanel(p, null, clk, "result", false) || stageBar(p);
    const meta = " <b>" + esc(p.artifact || "") + "</b>" +
      (p.stmts_transformed != null ? " &middot; " + p.stmts_transformed + " stmts split" : "") +
      ' &middot; ' + (builtAsWritten(p) ? "compile" : "compile+verify") + ' <b>' + p.elapsed_ms + " ms</b>" +
      (panel ? foldHtml(panel) : "");
    setStatus('<span class="badge bad">view reload FAILED</span> recompiled &amp; ' +
      (builtAsWritten(p) ? "compiled as written"
        : p.identical === true ? "verified (edited split &equiv; edited unsplit)"
        : p.verified && p.identical === false ? "verified (SASS DIFFERS)" : "compiled") +
      ", but refreshing the panes threw — they still show the PREVIOUS artifact " +
      '(reload manually): <span class="ed-firsterr">' +
      esc(String((err && err.message) || err || "unknown error")) + "</span>" + meta, "bad");
    S.DOC.statusKind = "bad";
  }
  // The last build's diagnostic stays visible until the next result. Launch
  // state decides whether that build still describes the editor's source.
  function setCompileErr(v, snapshot = S.DOC.operation?.snapshot) {
    const was = S.DOC.compileError;
    S.DOC.compileError = v;
    S.DOC.compileErrorSource = v ? snapshot : null;
    // the status line it came with: the one on screen now, or one set later in the same task (setStatusHead), as a
    // build's result sets both, in either order; a later task's line (a newer failure) is not the error's
    S.DOC.compileErrorStatusSeq = v ? S.DOC.statusSeq : null;
    if (v) {
      const doc = S.DOC;
      doc.compileErrorSettling = true;
      queueMicrotask(() => { doc.compileErrorSettling = false; });
    }
    if (!v) S.DOC.inlineError = null;
    if (was || v) {
      try { document.dispatchEvent(new CustomEvent("kscope:compile-state")); }
      catch (e) { /* a listener threw; the build result still stands */ }
    }
  }
  function diagnosticPath(file) {
    if (!file) return S.DOC.paths.length === 1 ? S.DOC.paths[0] : null;
    if (!S.DOC.multi && S.DOC.paths.includes("")) {
      // a compile-only preview's guest build compiles the main file as KBrowserKernel.MAIN (serve/guest_build.py)
      const mainFiles = [S.DOC.name + ".cu", S.DOC.name.replace(/_live$/, "") + ".cu",
        S.DOC.source?.files?.[0]?.path, window.KPreview?.builds?.() ? window.KBrowserKernel?.MAIN : null];
      if (mainFiles.includes(file)) return "";
    }
    const main = S.DOC.multi ? S.DOC.paths[0] : S.DOC.name + ".cu";
    const exact = S.DOC.paths.find(p => (p || main) === file);
    if (exact !== undefined) return exact;
    if (file.includes("/") || file.includes("\\")) return null;
    const matches = S.DOC.paths.filter(p => (p || main).split("/").pop() === file.split("/").pop());
    return matches.length === 1 ? matches[0] : null;
  }
  function inlineFailure(r, doc = S.DOC) {
    if (r?.diagnostics?.some(d => d.line > 0)) return r;
    const stage = r?.stage || (r?.error ? "patch" : "response");
    const rawReason = typeof r?.error === "string" && !["cancelled", "unavailable", "response", "stale"].includes(stage)
      ? r.error.split("\n")[0].split(/\b(?:POST \/api\/|python3?\s|scripts\/|kbox\s)|--[a-z]/)[0]
        .replace(/\bcubin\b/g, "compiled program").replace(/pre-pass marker loops|marker loops/g, "placeholder code")
        .trim().replace(/[.;:\s]+$/, "") : "";
    const reason = r?.diagnostics?.[0]?.message?.replace(/^Inline SASS[^:]*:\s*/, "") ||
      (rawReason ? rawReason + ". Check the block and build again."
      : stage === "cancelled" ? "The inline SASS patch was cancelled. Build again to retry."
      : stage === "stale" ? "The build changed before inline SASS was ready. Build again to retry."
      : stage === "unavailable" ? "Inline SASS is unavailable on this server."
      : "The server did not return an inline SASS result. Build again to retry.");
    const diagnostics = [];
    const spans = doc.source?.inline_sass?.spans || {};
    for (const [file, blocks] of Object.entries(spans))
      for (const block of blocks) diagnostics.push({file, line: block[0],
        message: "Inline SASS in " + file + " on line " + block[0] + ": " + reason});
    if (!diagnostics.length) diagnostics.push({file: null, line: null, message: "Inline SASS: " + reason});
    return {...r, ok: false, stage, error: diagnostics[0].message, diagnostics};
  }
  // One compiler diagnostic line as {file, line, sev, says}, else null; `says` is the line from its severity on. nvcc
  // and NVRTC write "file(line): error", with "catastrophic error" for a header they cannot open; the host compiler
  // that preprocesses for nvcc writes "file:line:col: fatal error" (a missing header, #error, #warning).
  function diagOf(ln) {
    const m = /([A-Za-z0-9_.\-\\/]+?)(?:\((\d+)\)|:(\d+)(?::\d+)?):\s*((?:(?:catastrophic|fatal)\s+)?(error|warning)\b.*)/.exec(ln);
    return m ? { file: m[1].split(/[\\/]/).pop(), line: +(m[2] || m[3]), sev: m[5], says: m[4].trim() } : null;
  }
  // Its file and line only when they are one of this document's paths.
  function compileErrOf(stderr) {
    const text = firstErrLine(stderr || "");
    let path = null, line = null;
    for (const ln of String(stderr || "").split("\n")) {
      if (!ERR_RE.test(ln)) continue;
      const d = diagOf(ln);
      if (d && d.sev === "error") {
        // nvcc names the file where the build compiled it: a single-file project target's is its own main.cu
        const p = diagnosticPath(d.file);
        if (p != null) { path = p; line = d.line; }
      }
      break;                              // the first error only
    }
    return { name: S.DOC.name, file: S.DOC.file, path: S.DOC.multi ? (path || "") : "",
             line, text: text || rejected(stderr) };
  }
  function markersFromStderr(stderr) {
    const by = {};
    String(stderr || "").split("\n").forEach(ln => {
      const d = diagOf(ln);
      const p = d && diagnosticPath(d.file);
      if (p == null) return;
      const k = S.DOC.key(p);
      // The squiggle marks the file and line, so its hover, the F8 view and the problems list start at nvcc's words,
      // and drop the scratch root as the fold does.
      (by[k] || (by[k] = [])).push({ line: d.line, sev: d.sev, msg: scratchPaths(d.says) });
    });
    return by;
  }
  // Text equality is the ground truth: an edit undone back to the posted text is
  // not stale. The message says where the texts differ, so a false claim is checkable.
  function firstDiff(a, b) {
    a = String(a == null ? "" : a); b = String(b == null ? "" : b);
    let i = 0;
    const n = Math.min(a.length, b.length);
    while (i < n && a[i] === b[i]) i++;
    if (i === n && a.length === b.length) return "no visible difference";
    let line = 1;
    for (let j = 0; j < i; j++) if (a[j] === "\n") line++;
    const show = (t) => {
      if (i >= t.length) return "end of file";
      const j = t.indexOf("\n", i);
      const frag = t.slice(i, j < 0 ? Math.min(t.length, i + 24) : Math.min(j, i + 24));
      return JSON.stringify(frag);
    };
    return "line " + line + ": posted " + show(b) + ", on screen " + show(a);
  }
  // null = describes what is on screen; else exactly why not.
  function outcomeStaleWhy(spec, ignoreExtraFileSet = false) {
    if (!spec || !spec.paths || !spec.texts || !SrcView.isReady()) return null;
    if (spec.paths.length !== S.DOC.paths.length ||
        spec.paths.some((p, i) => p !== S.DOC.paths[i]))
      return "the file set changed (built " +
        JSON.stringify(spec.paths) + ", now " + JSON.stringify(S.DOC.paths) + ")";
    for (const p of spec.paths) {
      const now = textNow(p);
      if (now !== spec.texts[p])
        return (p || "the source") + " — " + firstDiff(now, spec.texts[p]);
    }
    // Project-only files count too: their edits rode the doc into this build.
    if (spec.xtexts) {
      const xp = Object.keys(spec.xtexts);
      const now = Object.keys(S.DOC.extras);
      if (!ignoreExtraFileSet && (xp.length !== now.length || xp.some(p => !(p in S.DOC.extras))))
        return "the project-only file set changed (built " +
          JSON.stringify(xp.slice().sort()) + ", now " +
          JSON.stringify(now.slice().sort()) + ")";
      for (const p of xp) {
        if (ignoreExtraFileSet && !(p in S.DOC.extras)) continue;
        const t = SrcView.textOf(S.DOC.key(p));
        const cur = (t != null) ? t : (S.DOC.extras[p] || "");
        if (cur !== spec.xtexts[p])
          return p + " (project file) — " + firstDiff(cur, spec.xtexts[p]);
      }
    }
    return null;
  }
  function outcomeStale(spec) { return outcomeStaleWhy(spec) != null; }
  // No green pill, no markers; statusKind "warn" so the next dirty transition repaints.
  function renderStaleOutcome(spec, onReturn, why) {
    const what = spec.kind === "ok"
      ? (spec.p && spec.p.identical === true && !builtAsWritten(spec.p)
          ? "succeeded (SASS identical — for THAT earlier text)" : "finished")
      : "failed";
    setStatus('<span class="badge warn">outcome for older text</span> ' +
      what + ' — recompile again for the current source' + foldHtml(
        'Its verdict and diagnostics do not describe the current text.' +
        (why ? ' <span class="ed-stale-why">' + esc(String(why)) + '</span>' : '')), "warn");
    S.DOC.statusKind = "warn";
    if (onReturn) appendAwayNote();
  }
  function appendAwayNote() {
    const { head } = _statusChildren();
    head.insertAdjacentHTML("beforeend",
      ' <span class="ed-away" title="Built while you viewed another kernel; ' +
      'nothing was drawn there. Shown now that you are back.">&mdash; finished while you were away</span>');
    head.__html = undefined;   // out-of-band append: next write repaints
  }
  // why: the server's reason the last verify could not start (a build still running), as a tooltip. p: the
  // build's reply, for what it says of the source (clusterDimsNote)
  function renderUnverified(why, p) {
    const link = '<a href="#" class="ed-verify" title="Check now that the split ' +
                 'view builds to the same SASS as your source (a patch, run, ' +
                 'trace or compare also checks it)" data-tip="help" data-ks-act="verify"' +
                 '>verify</a>';
    const note = clusterDimsNote(p);
    if (!why) markClusterDims(p);            // a verify that could not start brings no build reply
    setStatus('<span class="badge warn">UNVERIFIED</span>' + (note ? note + " &middot; " : " ") + (why
      ? '<span title="' + esc(String(why)) + '">a build is still running</span>; ' + link + ' again in a moment'
      : 'verify.mode is manual — parts are a view, nothing is proven; ' + link + ' to earn the identity proof'));
  }
  return { setStatusHead, setStatusBody, setStatus, foldHtml, PROBE_AFTER_MS, PROBE_EVERY_MS,
    newReqId, probeWait, gpuQueueNote, stopProbe, startTick, cancelSent, busySync,
    cancelLink, stopTick, tickOwned, resetStatusToCurrent, firstErrLine, renderUnreachable,
    renderOpError, buildSaved, renderSavedDuringBuild, diagnosticPath, inlineFailure,
    buildSummary, setBuildStatus, renderRecompiled, renderReloadFailed, setCompileErr,
    compileErrOf, markersFromStderr, outcomeStaleWhy, outcomeStale, renderStaleOutcome,
    appendAwayNote, renderUnverified, builtAsWritten, releaseNote, clusterDimsNote };
};
