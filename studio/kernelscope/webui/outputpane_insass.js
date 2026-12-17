"use strict";
// The run's H5 file and numscope, and the inline-SASS report on the details tab.
(function () {
  let captureCurrent, chip, CUR, detailsHtml, esc, fmtBytes, fmtNum, fmtStageMs, fnShort, ownerOf,
      paintResting, paintTabs, pickTab, post, reveal, selectedResults, selectTab, setVerdict, tabEl,
      withDefaultLaunchBadge, live;
  function bind(h) {
    ({ captureCurrent, chip, CUR, detailsHtml, esc, fmtBytes, fmtNum, fmtStageMs, fnShort, ownerOf,
        paintResting, paintTabs, pickTab, post, reveal, selectedResults, selectTab, setVerdict, tabEl,
        withDefaultLaunchBadge, live } = h);
  }
  // The file is the truth: the reply's lengths only bound what the .h5 holds (write_run_h5 cuts at the readback
  // cap). h5_meta {fetch: false} reads its counts without paging anything home.
  // a repaint paints the file's last read at once, or a capped output said "whole" until a new read came
  // back. A file still waiting on the GPU server is read again on every paint; an open only clears a buffer's
  // pending full copy (run_h5._fetch_full), so a read with more pending buffers than the kept one is older: dropped.
  // The last read of each file, failures included, so a repaint paints it at once and never hides anything again:
  // {meta, pending: count} | {gone: true} (h5_meta 404: the serve no longer has it) | {failed: true}. Bounded.
  const H5_FILE_META = new Map();
  const pendingOf = (meta) => meta.datasets.filter(d => d && d.full_pending).length;
  // `fresh`: the reply just came from the serve (not a stored view), so its `h5_read` is the file's first read
  async function confirmH5Store(el, r, opts) {
    const HS = window.H5Store;
    if (!HS || !r || !r.h5_path) return;
    const rb = HS.fromReply(r);
    if (!rb.length) return;
    let seen = H5_FILE_META.get(r.h5_path);
    // A run's reply carries its file read as h5_meta reads it (run/execute.py _own_file_read), taken after the file
    // was written and before the background fetch starts. A fresh run paints from it without waiting for a second
    // round trip, and the Overview's paint still reads the file once (unconfirmed below), so a reply collected late,
    // whose file was pruned meanwhile, then says "file deleted". A file still waiting on the GPU server is read before
    // the paint, as it always was.
    const own = !seen && opts && opts.fresh ? r.h5_read : null;
    if (own && own.ok === true && Array.isArray(own.datasets)) {
      seen = { meta: own, pending: pendingOf(own), unconfirmed: true };
      if (H5_FILE_META.size >= 32) H5_FILE_META.delete(H5_FILE_META.keys().next().value);
      H5_FILE_META.set(r.h5_path, seen);
      if (!el && !seen.pending) return;
    }
    if (seen) {
      if (el) paintRead(el, r, rb, seen);
      if (!seen.pending && !seen.unconfirmed) return;
      if (!seen.pending) {
        // one confirming read per file, however often the Overview repaints, and each paint waiting on it is painted
        // with its answer (a view switch makes a new Overview while the read is out)
        if (!seen.confirming) seen.confirming = readFile(r, true);
        // the file's entry, which is the read the confirm stored or a newer one (markH5Gone's), or the read the confirm
        // stored when another file's read evicted it by now
        const got = await seen.confirming;
        const now = H5_FILE_META.get(r.h5_path) || got;
        if (el && now && now !== seen) paintRead(el, r, rb, now);
        return;
      }
    }
    // as above: the file's newest entry, unless another file's read evicted this one
    const read = await readFile(r);
    if (el && read) paintRead(el, r, rb, H5_FILE_META.get(r.h5_path) || read);
  }
  // One h5_meta read of the run's file into H5_FILE_META: the read it keeps, or null when it keeps the one there is.
  // `confirm`: it confirms a reply's read.
  async function readFile(r, confirm) {
    const t = await Panes.httpPost("api/h5_meta", { path: r.h5_path, fetch: false });
    const p = t && t.json;
    const had = H5_FILE_META.get(r.h5_path);
    let read;
    if (t && t.sent && t.status === 404) read = { gone: true };
    else if (!p || p.ok !== true || !Array.isArray(p.datasets)) {
      // a failed re-read keeps the read there is, and the next paint confirms a reply's read again; a failed confirm
      // whose read was evicted meanwhile stores nothing, so the next paint reads the file afresh
      if (had || confirm) { if (had && had.unconfirmed) had.confirming = null; return null; }
      read = { failed: true };
    } else {
      read = { meta: p, pending: pendingOf(p) };
      // a file the serve said is gone stays gone, whatever an older read answers after that
      if (had && had.gone) return null;
      // the reply's own read is older than any h5_meta of the file, so this read replaces it whatever it says
      if (had && had.meta && !had.unconfirmed && read.pending > had.pending) return null;
    }
    if (!had && H5_FILE_META.size >= 32) H5_FILE_META.delete(H5_FILE_META.keys().next().value);
    H5_FILE_META.set(r.h5_path, read);
    return read;
  }
  // The toolbar is this run's while it names the file (a later run's paint supersedes it).
  function toolsOf(el, r) {
    const tools = el.querySelector("#opOpenH5")?.closest(".op-tools");
    return el.isConnected && tools && tools.dataset.h5 === String(r.h5_path) ? tools : null;
  }
  function paintRead(el, r, rb, read) {
    const tools = toolsOf(el, r);
    if (!tools) return;
    if (read.meta) return paintH5Store(el, r, rb, read.meta);
    if (read.gone) return paintGone(tools);
    // any other failure: no size, and the buttons stay as they are
  }
  // The file's own marks replace the reply's in each buffer's "in .h5" cell, only where they differ.
  function paintH5Store(el, r, rb, meta) {
    const HS = window.H5Store;
    if (!toolsOf(el, r)) return;                                                    // superseded
    // a run on Your Modal GPU fetches nothing on open (h5store.js OWN_REST)
    const bufs = HS.fromFile(meta, rb, { fetchTried: false, ownGpu: !!r.own_gpu }), t = HS.tally(bufs);
    const by = {};
    bufs.forEach((b) => { by[b.name] = b; });
    el.querySelectorAll(".ov-bstore[data-store-buf]").forEach((td) => {
      const b = by[td.dataset.storeBuf];
      const html = b ? HS.cellHtml(b, !(window.Panes && Panes.cpuOnlyNow && Panes.cpuOnlyNow())) : "";
      if (td.innerHTML !== html) { td.innerHTML = html; HS.wireFixes(td); }
    });
    const n = toolsOf(el, r).querySelector(".op-h5size");
    if (n && t.stored && typeof meta.bytes === "number") {
      const text = HS.fileSizeText(meta, bufs);
      if (n.textContent !== text) n.textContent = text;
      n.classList.remove("op-h5size-est");
    }
  }
  // The serve no longer has the file: say so where the size goes and in each buffer's "in .h5" cell, and neither
  // button can move it.
  function paintGone(tools) {
    const HS = window.H5Store;
    const n = tools.querySelector(".op-h5size");
    if (n) { n.textContent = "file deleted"; n.classList.remove("op-h5size-est"); n.classList.add("op-h5gone"); }
    tools.querySelectorAll("#opOpenH5, #opDownloadH5").forEach((b) => { b.disabled = true; b.title = HS.GONE; });
    const cell = `<span class="h5s-cell h5s-gone" title="${esc(HS.GONE)}">deleted</span>`;
    document.querySelectorAll("#ovBody .ov-bstore[data-store-buf]").forEach((td) => {
      if (td.innerHTML !== cell) td.innerHTML = cell;
    });
  }
  // Another read of the run's file (the Overview's "show 256 values") found it gone: this paint and every later one
  // of that run say so, as an h5_meta 404 makes them.
  function markH5Gone(path) {
    if (!path) return;
    H5_FILE_META.delete(path);
    H5_FILE_META.set(path, { gone: true });
    while (H5_FILE_META.size > 32) H5_FILE_META.delete(H5_FILE_META.keys().next().value);
    const tools = document.querySelector("#opOpenH5")?.closest(".op-tools");
    if (tools && tools.dataset.h5 === String(path)) paintGone(tools);
  }
  // A buffer's fix link shows the one control on the save line below (h5store.js).
  function wireH5Fixes(el) { if (window.H5Store) H5Store.wireFixes(el); }

  // What the next run saves: the serve's answer for the run settings on screen (POST /api/readback_preview), asked
  // again whenever they (the kernel and its patch among them) or the plan's content change, and drawn by h5store.js
  // saveView. One popover for the page (#h5SavePop), opened from the H5 Explorer's chip or from a buffer's "in .h5"
  // cell, built once and then updated in place, so an open dropdown stays open.
  const SAVE_SETTINGS = { outputs: "launch.readback.outputs", inputs: "launch.readback.inputs",
                          whole: "launch.readback.storage" };
  let SAVE_AT = null;            // the control the popover opened from, which gets focus back when it closes
  // the run body's keys the preview takes (serve/readback_preview.py READBACK_PREVIEW_KEYS). `expected` (false: the
  // expected box unticked, so the run keeps no expected_<p>) goes only to a serve whose schema lists it (askSave).
  const PREVIEW_KEYS = ["name", "function", "patch_id", "version_id", "compare", "ref", "plan", "shape", "dims", "args",
    "input", "grid", "block", "shmem", "gpu_type", "stored_launch", "capture", "readback", "readback_storage",
    "readback_elements", "expected"];
  // the last answer that landed (data: the serve's reply, a refusal too), the ask out now (key, seq), the ask already
  // asked again once (retried), and a retry waiting for one of the chip's panes to open (wait)
  // early: the last ask went out before the page's first read of the serve's settings had come back (askSave)
  const ANSWER = { key: null, data: null, seq: 0, timer: null, retried: null, wait: false, early: false };
  // The serve answers with its own Saved outputs, so an answer goes stale when that setting changes there: a save, or a
  // read that finds another session's change. Every change the page hears asks again. The first ask waits for the
  // page's first read of the serve's settings to come back, for at most 5 s (askSave, h5store.js prepareRetention), so
  // a first read that comes back within those 5 s with the serve's own value in place of the page's default lands
  // before any ask, and the page asks once (reviews lr3 and ls1). A read that outlives the 5 s asks again when it ends
  // (ANSWER.early), at worst for the same answer (review ls2). A first read that failed, or one a newer read overtook,
  // lands no value, so a later read can cost one ask more for the same answer, or, where the serve's value moved to
  // the page's default meanwhile, land without a change and leave the answer for the older value.
  let SAVED_CHANGES = 0;
  // The launch pane is still reading what a Run sends: the plan, or the reference pin an inline SASS build's compare
  // follows (LaunchPanel.pinRead, the plan line's own wait), so the chip asks nothing yet and draws once.
  const launchPending = () => { const LP = window.LaunchPanel;
    return !!(LP && ((LP.planPending && LP.planPending()) || (LP.pinRead && LP.pinRead()))); };
  // What a Run would send now (sassedit.js runRequestBody over LaunchPanel's run params): the body with only the keys
  // the preview reads, and the build the run names (expect_version, sassedit.js expectOnScreen). The preview does not
  // take the build, because the serve reads the kernel's own, but a build changes the answer while the body and the
  // plan stay the same (no_cubin before the first build, the save line after). Null while there is no kernel or its
  // plan is not read yet.
  function previewAsk() {
    const LP = window.LaunchPanel, SE = window.SassEdit;
    if (!LP || !LP.paramsOf || !SE || !SE.runRequestBody) return null;
    if (launchPending()) return null;
    let full;
    // before the kernel's patch state is read, the body is the original's run (runRequestBody top null)
    try { full = SE.runRequestBody({ launch: LP.paramsOf("run") }); } catch (e) {
      try { full = SE.runRequestBody({ launch: LP.paramsOf("run") }, { top: null }); } catch (e2) { return null; }
    }
    if (!full || !full.name || !full.function) return null;
    const body = {};
    PREVIEW_KEYS.forEach((k) => { if (full[k] !== undefined) body[k] = full[k]; });
    // a run on Your Modal GPU crosses Modal's web front, so its answer is under that budget (readback_preview.py)
    if (ownGpuOn()) body.own_gpu = true;
    return { body, build: full.expect_version || null };
  }
  // The plan the serve reads beside the body, by its content: a fresh read of the same plan (a reload, the read after
  // a run) is the same ask. Its read times are left out.
  const PLAN_TIMES = new Set(["elapsed_ms", "server_ms", "timings", "req_id"]);
  const planText = (plan) => plan ? JSON.stringify(plan, (k, v) => (PLAN_TIMES.has(k) ? undefined : v)) : "";
  // A reply that never came (Panes.op's unreachable or malformed) is no answer. The page asks once more, RETRY_MS
  // later: a serve that is restarting, or that dropped one request, answers by then, and a quiet page would otherwise
  // never ask again. Only once per ask, so a serve that stays down is not asked in a loop.
  const RETRY_MS = 2000;
  const lost = (r) => !r || r.stage === "unreachable" || r.stage === "malformed";
  // Whether one of the chip's panes is open, the Execution pane or the H5 pane (Panes.layout, as h5view.js paneShown
  // reads it). The retry waits for one: with both closed nobody sees the line, and the pane that opens paints it.
  const homeOpen = () => {
    const L = window.Panes && Panes.layout ? Panes.layout() : null;
    return !(L && Array.isArray(L.panes)) || L.panes.some((p) => (p.id === "output" || p.id === "h5") && p.visible);
  };
  // An inline SASS patch on the serve (LiveEdit.inlineSassPatchOut) changes what a Run sends, because its reply names
  // the patch the next run body carries. An ask sent now answers for the kernel without that patch, and it queues on
  // the kernel's lane, so it ran just ahead of the Run an armed press sends after the patch, which waited for it
  // (18 ms a press, ITER-SPEED-2 slice 14). So the ask waits until the patch is over, and then the paint asks for the
  // body on screen, as the retry below does. Only the asked kernel's own patch holds the ask, because another kernel's
  // ask queues on its own lane, and only a patch that began less than PATCH_WAIT_MS ago holds it, each by its own start
  // (liveinline.js patchOutFor), so a patch whose reply never comes holds the line that long in all, however many later
  // patches of the kernel come and go (rounds 1 to 4).
  const PATCH_WAIT_MS = 10000;
  function deferForPatch(seq, name) {
    const LE = window.LiveEdit;
    if (!(LE && LE.inlineSassPatchOut && LE.inlineSassPatchOut(name, PATCH_WAIT_MS))) return false;
    ANSWER.timer = setTimeout(() => {
      if (seq !== ANSWER.seq) return;
      ANSWER.key = null;
      if (homeOpen()) paintH5Save(); else ANSWER.wait = true;
    }, 50);
    return true;
  }
  // The kernel and function a run on screen is for: the run body's name and function, as the ask's key holds them.
  const subjectOf = (body) => (body && body.name && body.function ? JSON.stringify([body.name, body.function]) : null);
  // The same while the plan or the reference pin is still being read, when there is no ask yet: the body before any
  // launch setting, which names the same kernel and function.
  function subjectNow() {
    const SE = window.SassEdit;
    try { return SE && SE.runRequestBody ? subjectOf(SE.runRequestBody({ launch: {} }, { top: null })) : null; }
    catch (e) { return null; }
  }
  // The serve's boundary (boundary.js): the run body does not name it, and its GPU server says how long it keeps a
  // staged rest (the answer's staged_s). Your Modal GPU changes no answer (the preview is the serve's), only its words,
  // and its switch repaints the line through the launch panel's repaint (boundary.js syncOwn, launchpaint.js).
  const whereNow = () => (window.Boundary && Boundary.boundary ? Boundary.boundary() : null);
  const ownGpuOn = () => !!(window.Boundary && Boundary.ownKbox && Boundary.ownKbox());
  // Ask only when the body, the build, the plan or where runs go differs from the last ask, or the serve's Saved outputs
  // changed since (SAVED_CHANGES); the paint waits for the
  // answer, so it draws once. A retry that found both of the chip's panes closed (ANSWER.wait) asks nothing until one
  // is open, whatever paints. Returns the kernel and function the run on screen is for, or null.
  function askSave() {
    const LP = window.LaunchPanel, ask = previewAsk();
    if (!ask) return null;
    const subject = subjectOf(ask.body);
    if (ANSWER.wait) {
      if (!homeOpen()) return subject;
      ANSWER.wait = false;
    }
    const key = JSON.stringify([ask.body, ask.build, planText(LP && LP.plan ? LP.plan() : null), whereNow(),
                                SAVED_CHANGES]);
    if (key === ANSWER.key) return subject;
    ANSWER.key = key;
    const seq = ++ANSWER.seq;
    clearTimeout(ANSWER.timer);
    // a burst of settings writes (the fit button, back to the defaults) asks once
    ANSWER.timer = setTimeout(async () => {
      // after the page's first listing (app_sass.js SassFirst), so the patch check below sees a patch that went
      // out meanwhile: the fetch would otherwise hold this ask past the check
      if (window.SassFirst) await window.SassFirst.wait();
      if (seq !== ANSWER.seq) return;
      if (deferForPatch(seq, ask.body.name)) return;
      // the page's first read of the serve's settings (Saved outputs among them), at most 5 s: a change it brings asks
      // again under a new key, which drops this ask (SAVED_CHANGES)
      if (window.H5Store && H5Store.prepareRetention) await H5Store.prepareRetention();
      if (seq !== ANSWER.seq) return;
      // the kernel's own patch may have gone out during that wait (review ls2)
      if (deferForPatch(seq, ask.body.name)) return;
      const S = window.KSettings && KSettings.server;
      ANSWER.early = !!(S && S.read && window.H5Store && !S.read(H5Store.SAVED));
      let body = ask.body;
      if ("expected" in body && !(window.Panes && Panes.opTakes && await Panes.opTakes("readback_preview", "expected"))) {
        body = Object.assign({}, body); delete body.expected;
      }
      if (seq !== ANSWER.seq) return;
      const r = window.Panes && Panes.op ? await Panes.op("readback_preview", body) : null;
      if (seq !== ANSWER.seq) return;
      if (lost(r) && ANSWER.retried !== key) {
        ANSWER.retried = key;
        // through the paint, which asks nothing on a page that makes no runs
        ANSWER.timer = setTimeout(() => {
          if (seq !== ANSWER.seq) return;
          ANSWER.key = null;
          if (homeOpen()) paintH5Save(); else ANSWER.wait = true;
        }, RETRY_MS);
        return;
      }
      if (!lost(r)) ANSWER.retried = null;
      // a refusal is the answer for its key: the run saves nothing, so the line hides (paintH5Save)
      ANSWER.data = Object.assign({ key, subject }, r || { ok: false, stage: "unreachable" });
      paintH5Save();
      // Still no reply after the retry: the line hides too, and the next paint (a change on the page) asks again. This
      // paint does not, so nothing loops.
      if (lost(r)) ANSWER.key = null;
    }, 60);
    return subject;
  }
  function paintH5Save() {
    const HS = window.H5Store, pop = document.getElementById("h5SavePop");
    if (!HS || !window.KSettings) return;
    // a cpu-only server makes no runs, nor does a page whose status read came back null, nor a visitor's preview,
    // whose Run asks them to sign in, so the next run's .h5 is no setting of theirs
    const P = window.Panes;
    const noRuns = !!(P && ((P.cpuOnlyNow && P.cpuOnlyNow()) || (P.statusSync && P.statusSync() === null) ||
                            (P.preview && P.preview())));
    // two homes: the H5 Explorer's open run line (with Rerun) and the Overview's run file row
    const host = document.getElementById("h5Save"), bar = document.getElementById("ovSave");
    if (host) host.hidden = noRuns;
    if (bar) bar.hidden = noRuns;
    if (noRuns) { closeH5Save(); return; }
    // An open popover drawn for another kernel or function closes first, before this paint waits for a plan, a pin or
    // an open list: its choices and sizes are not this kernel's, and its selects would set this kernel's picks.
    if (pop && !pop.hidden && pop.dataset.subject !== subjectNow()) closeH5Save();
    // the subject's plan or its reference pin is not read yet: the chip keeps its place unseen until the answer lands
    if (launchPending()) {
      if (host) host.classList.add("h5s-pending");
      if (bar) bar.classList.add("h5s-pending");
      return;
    }
    const subject = askSave();
    // the answer renames the choices: an open list holds the repaint (selecthold.js)
    if (pop && window.KHold && KHold.defer(pop, "h5save", () => paintH5Save())) return;
    // the last answer, when it is for the kernel and function on screen; `a` when it is also this ask's
    const mine = ANSWER.data && subject && ANSWER.data.subject === subject ? ANSWER.data : null;
    const a = mine && mine.key === ANSWER.key ? mine : null;
    // Nothing is drawn before the first answer for this kernel and function: the line keeps its place unseen, also
    // after a switch from another kernel, whose words are not this one's. A later ask on the same kernel (a setting
    // changed) keeps the last answer's state until its own lands, so the chip does not blink. An answer with nothing
    // to draw hides the line, because the run it answers for saves nothing: the serve refuses it (a listing with no
    // cubin), or could not be reached even when asked again.
    const last = a || mine;
    // under Your Modal GPU a staged rest is the person's own KernelBox's, which this server cannot fetch (h5store.js
    // ownFloor)
    const view = last && last.ok === true ? HS.saveView(ownGpuOn() ? Object.assign({}, last, { own_gpu: true }) : last)
      : null;
    const none = !!last && !view;
    for (const h of [host, bar]) if (h) { h.hidden = none; h.classList.toggle("h5s-pending", !last); }
    if ((none || !last) && pop && !pop.hidden) closeH5Save();
    if (!a || none) return;
    const chipOf = (h, rerun) => {
      if (!h.querySelector(".h5s-chip")) {
        h.innerHTML = `<button type="button" class="h5s-chip" aria-haspopup="dialog" aria-controls="h5SavePop" ` +
          `aria-expanded="false"></button>` +
          // quiet: a grey Rebuild & Rerun says why in its title only, never in a note beside it (launchpaint.js); it
          // builds first only when the source on screen is ahead of the last build (launchrun.js)
          (rerun ? `<button type="button" data-launch-verb="run" data-launch-label="Rebuild &amp; Rerun" ` +
            `data-launch-quiet="1" class="h5-rerun">Rebuild &amp; Rerun</button>` : "");
        h.querySelector(".h5s-chip").onclick = (ev) => {
          ev.preventDefault();
          if (SAVE_AT === ev.currentTarget && pop && !pop.hidden) closeH5Save();
          // a press from the keyboard (no pointer, so no click count) takes the focus into the popover
          else openH5Save(ev.currentTarget, "", ev.detail === 0);
        };
        if (rerun && window.LaunchPanel && LaunchPanel.paintTabActions) LaunchPanel.paintTabActions();
      }
      const chip = h.querySelector(".h5s-chip");
      if (chip.textContent !== view.chip) chip.textContent = view.chip;
      if (chip.title !== view.effect) chip.title = view.effect;
      // the serve will refuse this run (a compare with its outputs off): the chip says so in the warning colour
      chip.classList.toggle("h5s-over", view.over);
    };
    if (bar) chipOf(bar, false);
    if (host) chipOf(host, true);
    if (!pop) return;
    if (!pop.querySelector(".h5s-picks")) {
      pop.innerHTML = HS.saveHtml(view);
      // a select may be replaced when its choices change (refreshSave), so its change is read here
      pop.onchange = (ev) => {
        const sel = ev.target.closest && ev.target.closest("select[data-setting]");
        if (sel) KSettings.set(sel.dataset.setting, sel.value);
      };
      const back = pop.querySelector(".h5s-defaults");
      if (back) back.onclick = () => Object.values(SAVE_SETTINGS).forEach((id) => KSettings.reset(id));
    } else HS.refreshSave(pop, view);
    // whose choices these are, so a switch to another kernel or function closes them (above) and never opens them
    pop.dataset.subject = a.subject;
    paintKeepRow(pop);
    if (!pop.hidden && SAVE_AT && SAVE_AT.isConnected && window.Panes && Panes.placePop)
      Panes.placePop(SAVE_AT, pop, { align: "start", gap: 6 });
  }
  // The rule for older .h5 files, Keep previous H5 and Saved outputs, in the popover only; both settings save on the
  // serve. The popover's own change handler sees these selects too, but they carry data-server-setting, not
  // data-setting, so it leaves them to this one.
  function paintKeepRow(pop) {
    const row = pop.querySelector(".h5s-keeprow");
    if (!row) return;
    const html = H5Store.keepRowHtml();
    if (row.dataset.html === html) return;
    row.dataset.html = html;
    row.innerHTML = html;
    row.hidden = !html;
    row.querySelectorAll("select[data-server-setting]").forEach((sel) => {
      sel.onchange = async () => {
        const id = sel.dataset.serverSetting;
        const r = await KSettings.server.save(id, sel.value);
        row.querySelector(".h5s-keeperr")?.remove();
        if (r.ok) return;
        sel.value = String(KSettings.get(id));
        // a refused save says so, in the serve's words where it sent some
        if (!r.stale) row.insertAdjacentHTML("beforeend", `<span class="h5s-keeperr" role="status">${esc((r.reply && r.reply.error) || "Couldn't save this setting.")}</span>`);
      };
    });
  }
  function openH5Save(anchor, focusId, byKey) {
    const pop = document.getElementById("h5SavePop");
    if (!pop || !anchor) return;
    paintH5Save();
    // nothing to set: a cpu-only serve makes no runs, a plan not read yet names no choice, and choices drawn for
    // another kernel or function are not this one's
    if (!pop.querySelector(".h5s-picks") || (window.Panes && Panes.cpuOnlyNow && Panes.cpuOnlyNow()) ||
        pop.dataset.subject !== subjectNow()) return;
    if (SAVE_AT && SAVE_AT !== anchor) SAVE_AT.setAttribute("aria-expanded", "false");
    SAVE_AT = anchor;
    pop.hidden = false;
    anchor.setAttribute("aria-expanded", "true");
    if (window.Panes && Panes.placePop) Panes.placePop(anchor, pop, { align: "start", gap: 6 });
    // The popover sits at the page's end, so Tab from its chip walked the whole page behind it while it stayed open.
    // It takes Tab as if it sat right after the chip (chrome.js menuKeys): past its last control to the control after
    // the chip, back past its first to the chip, and either closes it.
    if (!pop.dataset.keys && window.KChrome && KChrome.menuKeys) {
      pop.dataset.keys = "1";
      KChrome.menuKeys(pop, () => SAVE_AT, () => closeH5Save());
    }
    const c = focusId && document.getElementById(focusId);
    // the first select shown: a choice this kernel has no buffers for keeps its select hidden
    if (!c && byKey) [...pop.querySelectorAll("select:not(:disabled)")]
      .find((x) => x.getClientRects().length && (!x.checkVisibility || x.checkVisibility()))?.focus({ preventScroll: true });
    if (c) {
      c.focus({ preventScroll: true });
      const host = c.closest("label") || c;
      host.classList.add("h5s-flash");
      setTimeout(() => host.classList.remove("h5s-flash"), 1600);
    }
  }
  function closeH5Save(refocus) {
    const pop = document.getElementById("h5SavePop");
    if (!pop || pop.hidden) return;
    pop.hidden = true;
    const at = SAVE_AT;
    SAVE_AT = null;
    if (at) {
      at.setAttribute("aria-expanded", "false");
      // a relist parks the H5 Explorer's chip while the run line rebuilds: focus then stays in its pane (#h5Body)
      const seen = at.isConnected && (!at.checkVisibility || at.checkVisibility());
      const to = seen ? at : at.closest && at.closest("#h5Pane") ? document.getElementById("h5Body") : null;
      if (refocus && to) to.focus({ preventScroll: true });
    }
  }
  // a press anywhere else, or Escape, closes it; a repaint that took its control away closes it too
  document.addEventListener("pointerdown", (e) => {
    const pop = document.getElementById("h5SavePop");
    if (pop && !pop.hidden && !pop.contains(e.target) && !(SAVE_AT && SAVE_AT.contains(e.target))) closeH5Save();
  }, true);
  document.addEventListener("keydown", (e) => {
    const pop = document.getElementById("h5SavePop");
    if (e.key !== "Escape" || !pop || pop.hidden || e.defaultPrevented) return;
    e.preventDefault(); e.stopPropagation();
    closeH5Save(true);
  }, true);
  function keepH5SaveAnchored() {
    const pop = document.getElementById("h5SavePop");
    if (!pop || pop.hidden || (SAVE_AT && SAVE_AT.isConnected)) return;
    // the same buffer's cell in the repainted table, when it still offers the setting (the Overview's chip itself
    // outlives a repaint: outputpane.js paintOverview)
    const buf = SAVE_AT && SAVE_AT.closest && SAVE_AT.dataset.fix
      ? SAVE_AT.closest("[data-store-buf]")?.dataset.storeBuf : null;
    const again = buf != null && [...document.querySelectorAll("#ovBody td.ov-bstore[data-store-buf] a.h5s-fix")]
      .find(a => a.closest("[data-store-buf]").dataset.storeBuf === buf);
    if (!again) { closeH5Save(); return; }
    SAVE_AT = again;
    again.setAttribute("aria-expanded", "true");
    if (window.Panes && Panes.placePop) Panes.placePop(again, pop, { align: "start", gap: 6 });
  }
  if (window.KSettings && KSettings.on) {
    // before the repaint below, so its ask sees the count
    if (window.H5Store) KSettings.on(H5Store.SAVED, () => { SAVED_CHANGES++; });
    Object.values(SAVE_SETTINGS).forEach((id) => KSettings.on(id, () => paintH5Save()));
    if (window.H5Store) [H5Store.PREV, H5Store.SAVED].forEach((id) => KSettings.on(id, () => paintH5Save()));
  }
  document.addEventListener("kscope:subject", () => paintH5Save());
  // a pane that opens asks for a line with no answer: a retry that waited for it (ANSWER.wait), or one whose ask and
  // retry were both lost (no key), which nothing else repaints
  document.addEventListener("kscope:panes-applied", () => {
    if ((ANSWER.wait || !ANSWER.key) && homeOpen()) paintH5Save();
  });
  document.addEventListener("kscope:status", () => paintH5Save());
  document.addEventListener("kscope:server-settings", () => {
    // the first read of the serve's settings ended after the last ask went out: ask again, once
    const S = window.KSettings && KSettings.server;
    if (ANSWER.early && S && S.read && window.H5Store && S.read(H5Store.SAVED)) {
      ANSWER.early = false;
      SAVED_CHANGES++;
    }
    paintH5Save();
  });
  // a boundary another tab or session switched to is probed, and its GPU server may keep a staged rest another time
  document.addEventListener("kscope:boundary-probe", () => paintH5Save());

  // numscope over the run's .h5 (/api/numscope_diff): a compare diffs the other side, a plain run the plan's expected.
  async function runNumscope(r, fn, out) {
    if (!out) return;
    const compare = r.mode === "compare" || (r.original && r.patched);
    if (!(r.h5_path && (compare || hasExpected(r)))) {
      out.innerHTML = '<span class="se-note">nothing to diff against — a plain run needs an ' +
        '<b>expected</b> in the plan (or run a compare)</span>';
      return;
    }
    out.innerHTML = KElapsed.wait("numscope…");
    const p = await post("numscope_diff", { diff_h5: r.h5_path });
    if (!p || !p.ok) {
      out.innerHTML = `<span class="badge bad">numscope failed</span> <span class="se-reason">${esc((p && p.error) || "no reply")}</span>`;
      return;
    }
    const rep = p.report || {};
    const outs = rep.outputs || {};
    // The worker may have read back a prefix even if Saved outputs cut nothing.
    const coverage = [p.partial, p.saved_outputs].filter(Boolean)
      .map(note => `<div class="se-note op-ns-saved">${esc(note)}</div>`).join("");
    const rows = Object.keys(outs).map(k => {
      const o = outs[k] || {};
      // an exact (integer) output's summary counts its misses as `mismatch` and words them in `headline`
      const miss = o.n_mismatch != null ? o.n_mismatch : o.mismatch;
      return `<tr><td><code>${esc(k)}</code></td><td>${esc(String(o.verdict || (miss != null ? miss + "/" + o.n + " mismatch" : "")))}</td>` +
        `<td class="se-note">${esc(String(o.diagnosis || o.headline || ""))}</td></tr>`;
    }).join("");
    out.innerHTML = `<div class="op-ns"><b>numscope</b> ${esc(String(rep.headline || ""))}` +
      (rep.worst_output ? ` &middot; worst <code>${esc(String(rep.worst_output))}</code>` : "") +
      (p.html_file ? ` &middot; <a href="data/${esc(p.html_file)}" target="_blank">html report</a>` : "") +
      coverage +
      (rows ? `<table class="se-runtab op-nstab"><tr><th>output</th><th>verdict</th><th>diagnosis</th></tr>${rows}</table>` : "") +
      `</div>`;
  }
  function hasExpected(r) {
    return (r.outputs || []).some(o => o.expected_verdict) ||
      (r.params || []).some(p => p.expected);
  }

  // Inline SASS (docs/INLINE_SASS_CONTRACT.md §9-10) on the details tab: per instance its variable -> register map,
  // scheduling line, warnings and timing ledger; a refusal shows the engine's own words. Pure down to
  // inlineSassVerdict (tests/test_inline_sass_ui_wiring.py).

  function insassRegs(b) {                 // one binder -> "R4,R5"
    if (!b || typeof b !== "object") return "";
    const regs = Array.isArray(b.regs) ? b.regs : [];
    const main = regs.join(",");
    const entry = Array.isArray(b.entry_regs) ? b.entry_regs : null;
    return (entry && entry.length && entry.join(",") !== main)
      ? main + " (enters " + entry.join(",") + ")" : main;
  }
  // `binders` is the engine's per-instance table; `mapping`, the flat map the text was rewritten with, is the fallback.
  function insassMap(inst) {
    const out = [];
    const bs = (inst && inst.binders) || {};
    Object.keys(bs).forEach((n) => {
      const b = bs[n] || {};
      out.push({ name: n, regs: insassRegs(b), role: b.role || "",
                 width: b.width == null ? null : b.width });
    });
    if (!out.length) {
      const m = (inst && inst.mapping) || {};
      Object.keys(m).forEach((n) => {
        out.push({ name: n, regs: String(m[n]), role: "", width: null });
      });
    }
    return out;
  }
  // Counts in words, "1 row" and "2 rows", never "row(s)" (polish 10-18). A declaration, because node
  // harnesses lift the functions that call it (tests/test_sched_refusal_ui.py _LIFT).
  function plural(n, word) { return n + " " + word + (Number(n) === 1 ? "" : "s"); }
  function insassMapHtml(inst) {
    const items = insassMap(inst);
    if (!items.length) return `<span class="se-note">no binders</span>`;
    return items.map((it) => {
      const t = (it.role ? it.role + " " : "") +
        (it.width != null ? it.width + "-bit" : "");
      return `<code${t ? ` title="${esc(t)}"` : ""}>${esc(it.name)}</code> ` +
        `&rarr; <code>${esc(it.regs || "?")}</code>`;
    }).join("<br>");
  }
  function insassNotes(inst) {             // the per-instance right column
    const bits = [];
    const rows = Array.isArray(inst && inst.rows) ? inst.rows : [];
    if (rows.length) bits.push(plural(rows.length, "row"));
    const rel = Object.keys((inst && inst.released) || {}).length;
    if (rel) bits.push(plural(rel, "register") + " released");
    if (inst && inst.desc_ur != null)
      bits.push("desc UR" + inst.desc_ur +
                (inst.desc_materialized ? " (materialized)" : ""));
    if (inst && inst.regcount_after != null)
      bits.push("regcount " + inst.regcount_after);
    return bits.join(" · ");
  }
  function insassInstancesHtml(r) {
    const list = Array.isArray(r && r.instances) ? r.instances : [];
    if (!list.length)
      return `<div class="se-note">no matched instances — every block ` +
        `compiled out, or this build carried none</div>`;
    const rows = list.map((inst) =>
      `<tr><td><code title="${esc(String((inst && inst.function) || ""))}">` +
      `${esc(fnShort(inst && inst.function))}</code></td>` +
      `<td>${esc(String((inst && inst.block) != null ? inst.block : "?"))}</td>` +
      `<td>${esc(String((inst && inst.index) != null ? inst.index : "?"))}</td>` +
      `<td>${insassMapHtml(inst)}</td>` +
      `<td class="se-note">${esc(insassNotes(inst))}</td></tr>`).join("");
    return `<table class="se-runtab is-insttab"><thead><tr><th>function</th>` +
      `<th>block</th><th>instance</th><th>variable &rarr; registers</th>` +
      `<th>notes</th></tr></thead><tbody>${rows}</tbody></table>`;
  }
  // A build that went below NVIDIA's own spacing (sched(hardware), nvidia_mimicry+rows, or a text edit under one)
  // carries a chip, with this label on its slow-hover tip; the text edit (sasseditor.js) reads the same helpers. A
  // pair's own `note` is never shown, so this label is the one wording on screen.
  function insassAggrLabel() {
    return "Aggressive: schedules tighter than NVIDIA does. Faster, but can be wrong in rare cases.";
  }
  // The kernels of a [{kernel, pairs}] list that name at least one pair.
  function insassAggrPairs(list) {
    return (Array.isArray(list) ? list : []).filter((k) => k && Array.isArray(k.pairs) && k.pairs.length);
  }
  // Only evidence of a lowering counts, never the preset's name: a hardware block with nothing to lower ships the
  // default bytes, unlabelled and verified. `r` is an inline SASS reply (sched.aggressive, sched.below_contract,
  // unverified_schedule, schedule_verdict) or a text edit's (sched_aggressive, verdict).
  function insassAggressive(r) {
    if (!r || typeof r !== "object") return false;
    const s = (r.sched && typeof r.sched === "object") ? r.sched : {};
    if (insassAggrPairs(s.aggressive).length || insassAggrPairs(r.sched_aggressive).length) return true;
    if (Array.isArray(s.below_contract) && s.below_contract.some(Boolean)) return true;
    const u = r.unverified_schedule;
    if (u && typeof u === "object" && u.kind === "below_contract") return true;
    return [r.schedule_verdict, r.verdict].some((v) => !!(v && typeof v === "object" && v.state === "below_contract"));
  }
  function insassAggrChip(on) {
    return on ? `<span class="badge warn is-aggr-chip" title="${esc(insassAggrLabel())}">aggressive</span>` : "";
  }
  // The pairs spaced tighter than NVIDIA would, one compact table per kernel, "" when there are none. Rows count
  // from 0, and each spacing is issue cycles from producer to consumer, in decimal. The chip beside it says why.
  function insassAggrRowsHtml(list) {
    const kernels = insassAggrPairs(list);
    if (!kernels.length) return "";
    const n = (v) => (typeof v === "number" && Number.isFinite(v)) ? String(v) : "?";
    const head = [["producer", "The row that writes, counted from 0"],
                  ["consumer", "The row that reads what it wrote, counted from 0"],
                  ["reg", "The register between them"],
                  ["spacing", "Issue cycles from producer to consumer in this build"],
                  ["NVIDIA", "Issue cycles NVIDIA's compiler would keep between them"]]
      .map(([h, t]) => `<th title="${esc(t)}" data-tip="help">${esc(h)}</th>`).join("");
    return `<div class="is-aggr">` + kernels.map((k) => {
      const rows = k.pairs.map((p) => `<tr><td>${n(p && p.producer)}</td><td>${n(p && p.consumer)}</td>` +
        `<td>${p && p.reg ? `<code>${esc(String(p.reg))}</code>` : "&ndash;"}</td>` +
        `<td>${n(p && p.spacing)}</td><td>${n(p && p.nvidia)}</td></tr>`).join("");
      return `<table class="se-runtab is-aggrtab"><caption>` +
        `<code title="${esc(String(k.kernel || ""))}">${esc(fnShort(k.kernel) || "kernel")}</code> ` +
        `<span class="se-note">${esc(plural(k.pairs.length, "pair"))} tighter than NVIDIA</span></caption>` +
        `<thead><tr>${head}</tr></thead><tbody>${rows}</tbody></table>`;
    }).join("") + `</div>`;
  }
  // The other mode's cost (mode_diff, D3: report-only), on a line of its own, so its final words replace the wait in
  // place without reflowing the scheduling line above it.
  function insassModeDiffHtml(r) {
    let md = r?.sched?.mode_diff;
    if (md?.status === "computing") md = landedModeDiff(modeDiffKey(r)) || md;
    const o = md && typeof md === "object" ? md : {};
    let html;
    if (typeof o.stall_inflation === "number") {
      const n = o.stall_inflation;
      html = `<span title="Extra stall cycles the other scheduler would issue on the same pre-fill program" ` +
        `data-tip="help"><b>${esc(String(o.other || "other"))}</b> would cost ` +
        `<b>${n > 0 ? "+" : ""}${esc(fmtNum(n))}</b> stall cy</span>`;
      // a function whose partner fill failed is left out of that sum, so the line says so (mode_diff._diff)
      const failed = o.failed_functions && typeof o.failed_functions === "object" ? o.failed_functions : {};
      const names = Object.keys(failed);
      if (names.length) {
        html += ` <span class="se-note" title="${esc(names.map((fn) => `${fn}: ${failed[fn]}`).join("\n"))}">` +
          `(${esc(plural(names.length, "function"))} not diffed)</span>`;
      }
    } else if (o.status === "computing") {
      // deferred by the serve, which stores it with the patch; followModeDiff reads it back
      html = `<span class="se-note" title="The serve works out the other mode's cost in the background, after this ` +
        `patch's check. It never holds up the patch.">${KElapsed.wait("computing the diff…", KElapsed.start(md))}</span>`;
    } else if (o.status === "unsupported") {
      // sm_80/sm_89: no exact scheduler to diff against (docs/INLINE_SASS.md §22)
      html = `<span class="se-note" title="${esc(String(o.why || ""))}">no mode diff on this arch</span>`;
    } else if (o.status === "skipped" && o.why) {
      // a short reason; the engine's own words (o.detail) are the hover's, for whoever wants them
      html = `<span class="se-note"${o.detail ? ` title="${esc(String(o.detail))}"` : ""}>` +
        `mode diff not computed: ${esc(String(o.why))}</span>`;
    } else {
      html = `<span class="se-note" title="the other mode's scheduler bundle did not load, or no free rows were ` +
        `filled — the warnings say which">no mode diff</span>`;
    }
    // a wait names its patch, so syncModeDiffLines can follow it from the line alone
    const waits = o.status === "computing" && r?.patch_id != null && r?.name
      ? ` data-name="${esc(String(r.name))}" data-patch="${esc(String(r.patch_id))}"` +
        ` data-sha="${esc(String(r.cubin_sha256 ?? ""))}"` : "";
    return `<div class="is-modediff" data-md="${esc(modeDiffKey(r))}"${waits}>${html}</div>`;
  }
  // the bytes too: a kernel's patch ids start again after a rebuild resets its history
  function modeDiffKey(r) { return `${r?.name ?? ""}:${r?.patch_id ?? ""}:${r?.cubin_sha256 ?? ""}`; }
  // What followModeDiff read back, by patch. A painted report is frozen, so every later paint of it looks here.
  function landedModeDiff(key, md) {
    const seen = landedModeDiff.seen || (landedModeDiff.seen = new Map());
    if (md !== undefined) seen.set(key, md);
    return seen.get(key);
  }
  // A "computing" line re-reads its patch's mode diff (GET /api/patches?patch=, one field, not the whole history)
  // until the serve stores it, then every line of that patch is redrawn in place. A waiting line is all a follow
  // needs: outputpane.js's observer of #opBody runs syncModeDiffLines on every change there, which covers every
  // painter that draws the line and a held view (History) put back. One follow per patch, and it stops as soon as no
  // line of its patch is on screen. The 3-minute limit runs from the line's own start: each read is cut at 10 s,
  // the limit has its own timer, and a follow started after it reads once more before it gives up. Only a line on
  // screen ever takes the timeout, so a view put away comes back still asking.
  const MD_FOLLOWS = new Set();
  const MD_LIMIT_MS = 180000, MD_READ_MS = 10000;
  // Why the preview shows no comparison, for a visitor and for a signed-in person who waits for a seat in the same demo
  // (line.js KLine)
  const PREVIEW_MD_WHY = "it is not part of this preview";
  const LINE_MD_WHY = "it is not part of this example";
  function syncModeDiffLines() {
    document.querySelectorAll("#opBody .is-modediff[data-patch]").forEach((el) => {
      const r = { name: el.dataset.name, patch_id: el.dataset.patch, cubin_sha256: el.dataset.sha || undefined };
      const got = landedModeDiff(modeDiffKey(r));
      if (got) el.outerHTML = insassModeDiffHtml({ ...r, sched: { mode_diff: got } });
      else followModeDiff(r, Number(el.querySelector(".ks-wait")?.dataset.waitStart));
    });
  }
  function followModeDiff(r, since) {
    const key = modeDiffKey(r);
    if (MD_FOLLOWS.has(key) || landedModeDiff(key)) return;
    MD_FOLLOWS.add(key);
    const end = (Number.isFinite(since) ? since : KElapsed.now()) + MD_LIMIT_MS;
    let delay = 250, next = null, read = null;
    const shown = () => [...document.querySelectorAll("#opBody .is-modediff[data-patch]")]
      .some((el) => el.dataset.md === key);
    const stop = () => {
      if (!MD_FOLLOWS.delete(key)) return false;
      clearTimeout(next); clearTimeout(limit); read?.abort();
      return true;
    };
    const settle = (got) => {
      if (!stop()) return;
      landedModeDiff(key, got);
      syncModeDiffLines();
    };
    const timedOut = () => shown() ? settle({ status: "skipped", why: "the serve did not answer in 3 minutes" }) : stop();
    const limit = setTimeout(timedOut, Math.max(end - KElapsed.now(), MD_READ_MS));
    const GONE = { unknown_patch: "this patch is gone", patch_replaced: "a rebuild replaced this patch" };
    const tick = async () => {
      if (!shown()) { stop(); return; }                      // nothing on screen waits for it now
      let got = null;
      const ac = read = new AbortController();
      const cut = setTimeout(() => ac.abort(), MD_READ_MS);
      try {
        const j = await Panes.fetchModeDiff(r.name, r.patch_id, r.cubin_sha256, ac.signal);
        got = j?.ok ? j.mode_diff : GONE[j?.code] ? { status: "skipped", why: GONE[j.code] } : null;
      } catch (e) { /* a missed or cut read is tried again */ }
      clearTimeout(cut);
      if (!MD_FOLLOWS.has(key)) return;                       // stopped or settled while this read ran
      // the preview reads it once: its snapshot never finishes a comparison still computing when it was taken
      if (Panes.preview() && !(got && got.status !== "computing"))
        settle({ status: "skipped", why: window.KLine && KLine.on() ? LINE_MD_WHY : PREVIEW_MD_WHY });
      else if (got && got.status !== "computing") settle(got);
      else if (KElapsed.now() >= end) timedOut();
      else next = setTimeout(tick, delay = Math.min(delay * 2, 4000));
    };
    next = setTimeout(tick, delay);
  }
  // The mode that filled the free rows, the tier reached, and the other mode's cost (mode_diff, D3: report-only).
  function insassSchedHtml(r) {
    const s = (r && r.sched) || {};
    const bits = [];
    // where the preset came from (sched.source, serve/sched_setting.py), said on the mode's slow-hover tip
    const FROM = { block: /* not a wait: an abbreviated value or static text. */ "the block's own sched(...)", request: "this request's mode",
                   default: "the built-in default", force: "the forced exact rebuild of a floor refusal" };
    const from = s.source === "global"
      ? (s.via === "serve setting" ? "Stall & Scoreboard Scheduling in Settings" : String(s.via || ""))
      : (FROM[s.source] || "");
    const spelled = s.spelled ? ` (written as ${s.spelled})` : "";
    // the chip; style.css hides it while the output pane's verdict line carries one (one chip per surface)
    const aggr = insassAggressive(r);
    bits.push(`mode <b${from ? ` title="${esc("from " + from + spelled)}" data-tip="help"` : ""}>` +
              `${esc(String(s.preset || s.mode || (r && r.mode) || "?"))}</b>` +
              (aggr ? " " + insassAggrChip(true) : ""));
    if (s.tier) bits.push(`tier <b>${esc(String(s.tier))}</b>`);
    else if (s.max_tier) bits.push(`tier cap ${esc(String(s.max_tier))}`);
    if (s.filled_rows != null)
      bits.push(`${esc(plural(s.filled_rows, "row"))} filled`);
    // the chip already says a below_contract floor layer
    if (s.floor_layer && !(aggr && s.floor_layer === "below_contract"))
      bits.push(`floor layer ${esc(String(s.floor_layer))}`);
    return `<div class="is-sched">scheduling: ${bits.join(" &middot; ")}</div>` +
      insassModeDiffHtml(r) +
      (s.narration ? `<div class="se-note">${esc(String(s.narration))}</div>` : "") +
      // a block override's sentence names the preset the blocks asked for and the one it beat
      ((s.mode_note || s.mode_why) ? `<div class="se-note">${esc(String(s.mode_note || s.mode_why))}</div>` : "") +
      insassAggrRowsHtml(s.aggressive);
  }
  // Flattened: a nested stage reads as `patch.dump`, so no timing is dropped.
  function insassTimingRows(t, prefix, out) {
    out = out || [];
    if (!t || typeof t !== "object") return out;
    Object.keys(t).forEach((k) => {
      const v = t[k];
      const name = prefix ? prefix + "." + k : k;
      if (v && typeof v === "object") insassTimingRows(v, name, out);
      else if (typeof v === "number") out.push([name, v]);
    });
    return out;
  }
  function insassTimingsHtml(r) {
    const rows = insassTimingRows((r && r.timings_ms) || null);
    if (!rows.length) return "";
    const body = rows.map(([k, v]) =>
      `<tr><td><code>${esc(k)}</code></td>` +
      `<td>${esc(fmtNum(v))} ms</td></tr>`).join("");
    return `<details class="is-timings"><summary>Build stages ` +
      `(${rows.length})</summary><table class="se-runtab">` +
      `<thead><tr><th>stage</th><th>ms</th></tr></thead>` +
      `<tbody>${body}</tbody></table></details>`;
  }
  function insassWarningsHtml(r) {
    const w = Array.isArray(r && r.warnings) ? r.warnings : [];
    if (!w.length) return "";
    return `<div class="is-warn"><span class="badge warn">` +
      `${plural(w.length, "warning")}</span><ul>` +
      w.map((x) => `<li>${esc(String(x))}</li>`).join("") + `</ul></div>`;
  }

  // Build and patch are two ledgers, each with its own stages. They print no total: the Source footer's build time is
  // the edit's one number.
  // `c` is the build ledger {name, artifact, timings, elapsed_ms}; either half may be missing.
  function insassCompileMs(c) {
    if (!c || typeof c !== "object") return null;
    const t = (c.timings && typeof c.timings === "object") ? c.timings : null;
    if (t && typeof t.total_ms === "number") return t.total_ms;
    return (typeof c.elapsed_ms === "number") ? c.elapsed_ms : null;
  }
  function insassPatchMs(r) {
    if (!r || typeof r !== "object") return null;
    if (typeof r.elapsed_ms === "number") return r.elapsed_ms;
    const t = (r.timings_ms && typeof r.timings_ms === "object") ? r.timings_ms : null;
    return (t && typeof t.total === "number") ? t.total : null;
  }
  // The build's own stage bar (stagebar.js); a build with no stage block still names its wall.
  function insassCompileHtml(c) {
    // window.StageBar, not the bare global: tests lift this into node with a plain `window`.
    const SB = (typeof window !== "undefined" && window.StageBar) || null;
    // no label: the section tag already names it
    const bar = (SB && c && c.timings) ? SB.html(c.timings) : "";
    const ms = insassCompileMs(c);
    if (!bar && ms == null) return "";
    return `<div class="is-led-sec"><span class="is-led-tag">compile</span>` +
      (bar ? bar
           : `<span class="se-note">${esc(fmtStageMs(ms))} — this build ` +
             `reported no stage breakdown</span>`) + `</div>`;
  }
  // The patch's stage bar from the serve's table (r.timings), the way the build's is drawn; the engine's own timers
  // (timings_ms) split its patch step, so they are one group of that table. "" when the serve sent no table.
  function insassPatchBarHtml(r) {
    const SB = (typeof window !== "undefined" && window.StageBar) || null;
    if (!SB || !r || !r.timings || typeof r.timings !== "object") return "";
    const eng = (r.timings_ms && typeof r.timings_ms === "object") ? r.timings_ms : null;
    const rows = insassTimingRows(eng).filter(([k]) => k !== "total")
      .map(([name, ms]) => ({ name, ms, title: "timings_ms." + name }));
    return SB.html(r.timings, { extra: rows.length ? { rows, ms: eng.total,
      title: "inside the patch, engine timers",
      tip: "The inline SASS engine's own timers (timings_ms). They split the patch step above, so they overlap " +
           "its rows rather than add to the total." } : null });
  }
  function insassPatchLedgerHtml(r) {
    // a reply with no serve table (an older serve, a failure the page made) keeps the engine's table alone
    const t = insassPatchBarHtml(r) || insassTimingsHtml(r);
    if (!t) return "";
    return `<div class="is-led-sec"><span class="is-led-tag">inline SASS` +
      `</span>` + t + `</div>`;
  }
  function insassLedgerHtml(r, c) {
    const comp = insassCompileHtml(c);
    const patch = insassPatchLedgerHtml(r);
    if (!comp && !patch) return "";
    return `<div class="op-ledger">` +
      comp +
      patch +
      `</div>`;
  }
  // backtick `code` spans in the serve's sentences (sched_explain.py), after escaping
  function insassMd(t) {
    return esc(String(t == null ? "" : t)).replace(/`([^`]+)`/g, "<code>$1</code>");
  }
  // One dependency: lines and source first, the patched kernel's rows last and only when the pane shows it.
  function insassDepHtml(d, patched) {
    const p = (d && d.producer) || {}, c = (d && d.consumer) || {};
    const ln = (e) => (e.line != null
      ? `<a href="#" class="is-x-line" data-line="${esc(String(e.line))}" ` +
        `data-file="${esc(String(e.file || ""))}" ` +
        `title="Show line ${esc(String(e.line))} in the source">line ` +
        `${esc(String(e.line))}</a>`
      : esc(String(e.where || "compiler row")));
    // the serve spells the register the author's way (V1, UV3, $x)
    const reg = d.reg_label
      ? d.reg_label + (d.reg ? " (" + d.reg + ")" : "")
      : (d.reg || "");
    const bits = [];
    if (reg) bits.push(esc(reg));
    if (d.need != null)
      bits.push("needs " + esc(String(d.need)) + " cycles" +
                (d.pinned != null ? ", gets " + esc(String(d.pinned)) : ""));
    if (patched && p.sass_row != null && c.sass_row != null)
      bits.push(`<span class="se-note" title="rows of the patched kernel ` +
        `as the SASS pane numbers them">patched rows ` +
        `${esc(String(p.sass_row))}&rarr;${esc(String(c.sass_row))}</span>`);
    return `<li class="is-x-dep" title="${esc(String(d.sentence || ""))}">` +
      `<span class="is-x-lines">${ln(p)} &rarr; ${ln(c)}</span> ` +
      insassMd(d.pair || d.sentence || "") +
      (bits.length ? ` <span class="is-x-facts">${bits.join(" &middot; ")}</span>` : "") +
      `</li>`;
  }
  function insassDepsHtml(deps, label, patched) {
    if (!Array.isArray(deps) || !deps.length) return "";
    return `<div class="is-x-depshead">${esc(label || "Dependencies")} ` +
      `(${deps.length})</div><ul class="is-x-deps">` +
      deps.map((d) => insassDepHtml(d, patched)).join("") + `</ul>`;
  }
  // A refusal inline_sass/sched_explain.py explained: headline, cause, fix, dependencies, "build anyway", raw records.
  function insassForceHtml(r, ex) {
    if (!ex?.forceable || r.force?.note) return "";
    return `<div class="is-x-force"><button type="button" class="is-x-forcebtn" ` +
      `data-name="${esc(String(r.name || ""))}" data-base="${esc(String(r.base_sha256 || ""))}" ` +
      `title="Build this program with the pinned spacing and mark its results unverified. ` +
      `The next build checks the schedule again.">Build anyway (unsafe)</button>` +
      `<span class="is-x-forced se-note"> This build uses the spacing you pinned. ` +
      `Its results are unverified.</span></div>`;
  }
  function insassExplainedHtml(r, ex, offerForce = true) {
    const deps = Array.isArray(ex.deps) ? ex.deps : [];
    const raw = Array.isArray(ex.raw) ? ex.raw : [];
    const forceNote = r.force && r.force.note ? String(r.force.note) : "";
    // the serve leads `error` with the author's words and keeps the engine's in detail.error
    const engineWords = (r.detail && typeof r.detail.error === "string" && r.detail.error) ||
      r.error || "";
    const ref = insassSchedRefLink();
    return `<div class="is-refusal is-x"><span class="badge bad">inline SASS ` +
      `refused</span> <span class="se-note">scheduling${ref ? " &middot; " + ref : ""}</span>` +
      `<div class="is-x-head">${insassMd(ex.headline)}</div>` +
      (ex.cause ? `<div class="is-x-cause">${insassMd(ex.cause)}</div>` : "") +
      // the fix is a sentence: one-click apply is parked
      (ex.fix ? `<div class="is-x-fix"><b>Fix:</b> ${insassMd(ex.fix)}` +
        `</div>` : "") +
      (forceNote ? `<div class="is-x-forcenote se-note">${esc(forceNote)}</div>` : "") +
      insassDepsHtml(deps) +
      (offerForce ? insassForceHtml(r, ex) : "") +
      `<details class="op-raw is-x-detail"><summary>detail</summary>` +
      (ex.unforceable && !forceNote
        ? `<div class="se-note">Build anyway is not offered: ${insassMd(ex.unforceable)}.</div>` : "") +
      (ex.numbering ? `<div class="se-note">${esc(ex.numbering)}</div>` : "") +
      (raw.length ? `<ul class="is-x-raw">` +
        raw.map((x) => `<li>${esc(String(x))}</li>`).join("") + `</ul>` : "") +
      `<div class="se-note">The scheduler's own words (rows counted from 0):</div>` +
      `<pre>${esc(String(engineWords))}</pre></details></div>`;
  }
  // The banner of an unverified schedule (forced build, raw-word block), from `unverified_schedule` alone;
  // a pending deferred check reads "checking…". liveedit.js and app.js read it.
  function scheduleBadge(sv) {
    const pending = !!(sv && typeof sv === "object" && sv.pending === true);
    return pending ? { pending, text: "checking\u2026", cls: "warn" }
      : { pending, text: "UNVERIFIED schedule", cls: "bad" };
  }
  // `mode`: the build's scheduling mode (r.sched.mode). In an exact build, listed pairs of one class fold into one
  // line (classedDepsHtml below).
  function insassUnverifiedHtml(u, sv, mode) {
    if (!u || typeof u !== "object") return "";
    // In an exact build, listed pairs of one class (the same rule, producer and consumer, who placed their rows, need
    // and spacing) are one line that opens to every pair, and says only what the page knows. Nothing reads it
    // back: no verdict, refusal, force decision or floor. A class of one, or a pair without a need or a spacing,
    // stays a plain line. `audit`: the deps are the exact build's audit of what nvidia_mimicry would refuse
    // (patch.py _audit_report), so their floors are nvidia_mimicry's and their spacing is what the exact build ships.
    function classedDepsHtml(list, label, audit) {
      if (!list.length) return "";
      const op = (e) => String((e && e.sass) || "").replace(/^@!?U?P\w+\s+/, "").split(/[\s;,]/)[0] || "?";
      // who chose the spacing: for adjacent rows it is the producer's own stall, which the exact fill chose when both
      // rows are block rows without pinned control; a row outside every block is the compiler's only with a base row
      // (sched_explain._compilers: an unmapped audit's block rows look like no block's)
      const who = (d) => {
        const p = d.producer || {}, c = d.consumer || {};
        if (!p.in_block && !c.in_block) return p.base_row != null && c.base_row != null ? "compiler" : "other";
        if (typeof p.row !== "number" || c.row !== p.row + 1 || !p.in_block || !c.in_block) return "other";
        return p.span || c.span ? "pinned" : "fill";
      };
      const groups = new Map();
      list.forEach((d, i) => {
        const k = typeof d.need === "number" && typeof d.pinned === "number"
          ? JSON.stringify([d.rule, op(d.producer), op(d.consumer), who(d), d.need, d.pinned]) : i;
        if (!groups.has(k)) groups.set(k, []);
        groups.get(k).push(d);
      });
      const said = (d, n) => {
        const pair = `${n} pairs \`${op(d.producer)}\` → \`${op(d.consumer)}\``;
        const apart = `${d.pinned} cycles apart`;
        const floor = audit ? `nvidia_mimicry would want ${d.need}` : `the scheduling floor is ${d.need}`;
        return {
          // a refusal's spacing is the refusing mode's attempt, which exact's fill need not have chosen
          fill: audit ? `${pair} on rows of your blocks without {} control: the exact fill chose ${d.pinned} cycles ` +
                        `between them, and ${floor}.`
                      : `${pair} on rows of your blocks without {} control, ${apart}, and ${floor}.`,
          pinned: `${pair} on rows of your blocks, at least one pinned, ${apart}, and ${floor}.`,
          compiler: `${pair} on the compiler's rows, ${apart}, and ${floor}.`,
          other: `${pair} ${apart}, and ${floor}.`,
        }[who(d)];
      };
      const items = [...groups.values()].map((g) => (g.length === 1 ? insassDepHtml(g[0], true)
        : `<li class="is-x-depclass"><details><summary>${insassMd(said(g[0], g.length))}</summary>` +
          `<ul class="is-x-deps">${g.map((d) => insassDepHtml(d, true)).join("")}</ul></details></li>`));
      return `<div class="is-x-depshead">${esc(label)} (${list.length})</div><ul class="is-x-deps">` +
        items.join("") + `</ul>`;
    }
    // the compiled kernel's own pairs (an exact build's audit proves them: every row from producer to consumer
    // ships as the base kernel's own word) are one closed group below the other findings, whose line counts their
    // keys "<function>:<p>:<c>" (sched_refusal.own_pairs) and which opens to every
    // such finding. Two registers on one pair are one key and two entries, so the list can be longer than the count.
    const all = Array.isArray(u.deps) ? u.deps : [];
    const audit = !u.refused_mode &&
      (u.kind === "exact_pinned_audit" || (u.kind === "forced" && (u.also && u.also.kind) === "exact_pinned_audit"));
    const isOwn = (d) => !!d && typeof d.compiled_own === "string";
    const deps = all.filter((d) => !isOwn(d));
    const ownDeps = all.filter(isOwn);
    const own = new Set(ownDeps.map((d) => d.compiled_own)).size;
    // a forced SASS text edit (kind sched_forced) has no deps: it lists the HAZARD lines sched_force wrote, which its
    // note names (docs/SASS_EDIT.md "Forcing an apply")
    const findings = Array.isArray(u.findings) ? u.findings : [];
    const b = scheduleBadge(sv);
    return `<div class="is-unverified" role="alert"><div class="is-uv-title">` +
      `<span class="badge ${b.cls}"` + (b.pending && sv.why ? ` title="${esc(String(sv.why))}"` : "") +
      `>${b.pending ? KElapsed.wait(esc(b.text), KElapsed.start(sv), {spinner:false}) : esc(b.text)}</span> ` +
      `<b>${esc(String(u.reason || "the scheduler did not verify this schedule"))}</b>` +
      (u.shipped_mode ? ` <span class="se-note">shipped in ` +
        `${esc(String(u.shipped_mode))}` + (u.refused_mode
          ? `; ${esc(String(u.refused_mode))} refused it` : "") + `</span>` : "") +
      `</div>` +
      (mode === "exact" || (audit && mode == null) ? classedDepsHtml(deps, "Below the scheduling floor", audit)
        : insassDepsHtml(deps, "Below the scheduling floor", true)) +
      (own ? `<details class="se-note is-uv-own"><summary>the compiled kernel's own: ${esc(plural(own, "pair"))} ` +
        `below the scheduling floor at NVIDIA's own spacing, unedited from producer to consumer</summary>` +
        `<ul class="is-x-deps">${ownDeps.map((d) => insassDepHtml(d, true)).join("")}</ul></details>` : "") +
      // a forced build (docs/INLINE_SASS.md §20): every bypassed check
      (Array.isArray(u.forced) && u.forced.length
        ? `<div class="se-note">Bypassed: ` + u.forced.map((f) =>
            `<code title="${esc(String((f && f.message) || ""))}">` +
            `${esc(String((f && f.code) || ""))}</code>`).join(", ") + `</div>`
        : "") +
      (findings.length ? `<div class="is-x-depshead">findings (${findings.length})</div><ul class="is-x-raw">` +
        findings.map((f) => `<li>${esc(String(f))}</li>`).join("") + `</ul>` : "") +
      (u.note ? `<div class="se-note">${esc(String(u.note))}</div>` : "") +
      `<div class="is-uv-warn">` +
      (all.length || findings.length ? "These rows" : "Rows of this block") +
      ` may read stale values. No timing or output of this build is ` +
      `a verified result.</div></div>`;
  }
  // The whole relative path on a "/" boundary: two files sharing only a basename are not the same file.
  function insassSameFile(path, want) {
    const a = String(path || "").replace(/^\.\//, "");
    const b = String(want || "").replace(/^\.\//, "");
    if (!b) return false;
    if (!a) return true;                   // a single-file build's one doc
    return a === b || a.endsWith("/" + b) || b.endsWith("/" + a);
  }
  // Only the verdict store's "verified" is a pass; no verdict at all (an older serve) reads unverified.
  function insassNotVerified(r) {
    const v = r && r.schedule_verdict;
    return !(v && typeof v === "object" && v.state === "verified");
  }
  // The store's line for bytes its lookup gave no reason about: "unverified", or with the reason the serve
  // adds, "unverified, because ..." (serve/verdict.py:plain_unverified_line).
  function plainUnverifiedLine(line) {
    return line == null || line === "unverified" || String(line).startsWith("unverified, because ");
  }
  // A floor-checked build that nothing forced is the normal state of inline SASS, so it gets a neutral label,
  // not the red badge. The serve marks only that case (serve/cubin_ref.py:inline_floor_note), never raw words,
  // a forced or below-contract build, or exact. A store reason in the line or header (a full store, tools that
  // changed) keeps the red badge even under a mark an older serve wrote.
  function insassFloorChecked(r) {
    const v = r && r.schedule_verdict;
    return !!(v && typeof v === "object" && v.inline_sass === "floor-checked" && v.state === "unverified" &&
      !v.pending && !(r.unverified_schedule && typeof r.unverified_schedule === "object") &&
      plainUnverifiedLine(v.line) && !/; (kinds|why)=/.test(String(v.header || "")));
  }
  function insassUnverifiedBadge(r) {
    if (!insassNotVerified(r)) return "";
    if (insassFloorChecked(r))
      return `<span class="badge is-floor-checked" title="Every row of this build's SASS blocks meets the ` +
        `scheduling floor tables. This is the normal state of an inline SASS build.">floor-checked</span> &middot; `;
    const u = (r.unverified_schedule && typeof r.unverified_schedule === "object")
      ? r.unverified_schedule : {};
    const v = (r.schedule_verdict && typeof r.schedule_verdict === "object")
      ? r.schedule_verdict : {};
    const why = [u.reason, v.line, v.why].filter(Boolean).join("; ") ||
      "no schedule verdict";
    const b = scheduleBadge(v);
    // a record the tools running now do not vouch for (an update, a redeploy) was verified before
    const earlier = /^recorded-under-another-identity\(/.test(String(v.why || ""))
      || /verified under other tools/.test(String(v.line || ""));
    // a deferred check whose verdict never landed (its process exited first) is no missing record
    // ("the deferred check failed" or "passed, but" are finished checks and keep their own words)
    const unfinished = /has not finished|still running in the background|a deferred check \(verify-applied|killed before its check/
      .test(String(v.why || ""));
    const reason = u.kind === "raw_words" ? "raw controls"
      : u.kind === "below_contract" || v.state === "below_contract" ? "below the scheduling floor"
      : u.kind === "forced" || u.kind === "forced_floor" || u.kind === "sched_forced" ? "checks bypassed"
      : u.kind === "exact_pinned_audit" ? "controls below the scheduling floor"
      : earlier ? "tools changed"
      : unfinished ? "check did not finish"
      : /mode (exact|conservative)|outside .*fill/.test(why) ? "preset has no verification"
      : /store.*full/.test(why) ? "verification storage is full"
      : /input kernel is not verified here|neither verified nor judged/.test(why) ? "its base build is not recorded here"
      : /no verifier identity/.test(why) ? "the verifier could not identify its own inputs"
      : "no verification record";
    return `<span class="badge ${b.cls}" title="${esc(String(why))}: ` +
      (b.pending ? "the schedule check is still running; until it passes, rows may read stale values"
        : earlier ? "the schedule check passed under other tools or settings; re-apply the edit so the tools running now check it"
        : unfinished ? "the schedule check of these bytes did not finish, so nothing verified them; build again to check them"
        : "nothing verified this schedule; rows may read stale values") + `">${esc(b.text)}` +
      (b.pending ? "" : `: ${esc(reason)}`) + `</span> ` +
      (!b.pending && earlier && r.name
        ? `<button type="button" class="is-schedule-rebuild" data-name="${esc(String(r.name))}">Rebuild</button> ` : "") +
      `&middot; `;
  }
  // The refusal's entry on the inline SASS reference page (sassref.html): the engine's own code, which an op's reply
  // carries in detail.code beside its REFUSED_* stage, else the stage. Null for a reply that names neither.
  function insassRefCode(r) {
    const inner = r && r.detail && typeof r.detail === "object" ? r.detail.code : null;
    const code = typeof inner === "string" && /^[a-z][a-z0-9_]*$/.test(inner) ? inner : String((r && r.code) || "");
    if (/^REFUSED_[A-Z]+$/.test(code)) return { code, href: "sassref.html#stage-" + code };
    return /^[a-z][a-z0-9_]*$/.test(code) ? { code, href: "sassref.html#refusal-" + code } : null;
  }
  // The code as a link to its entry, which says what it means and how to fix it; "" with no code. `label`
  // words the link instead, where a card keeps the engine's codes out of its face.
  function insassRefLink(r, label) {
    const ref = insassRefCode(r);
    return ref ? `<a class="is-ref" href="${esc(ref.href)}" target="_blank" rel="noopener" data-tip="help" ` +
      `title="What this refusal means and how to fix it">${esc(label || ref.code)}</a>` : "";
  }
  // The explained scheduling refusal's link: plain words to the scheduling refusal's entry, because that card
  // keeps the engine's codes out of its face.
  function insassSchedRefLink() {
    return `<a class="is-ref" href="sassref.html#refusal-sched" target="_blank" rel="noopener" data-tip="help" ` +
      `title="What this refusal means and how to fix it">how to fix it</a>`;
  }
  // A refusal: the stage, the engine's code and its own words, never paraphrased.
  function insassRefusalHtml(r) {
    if (r?.diagnostics?.length) {
      const force = insassForceHtml(r, r.explain);
      const ref = insassRefLink(r, "how to fix it");
      return '<div class="is-refusal"><span class="badge bad">inline SASS error</span>' +
        (ref ? ' <span class="se-note">' + ref + '</span>' : '') +
        r.diagnostics.map(d => '<div class="se-reason">' + esc(d.message) +
          (d.line ? ' <button type="button" data-ks-act="source-line" data-file="' +
            esc(d.file || "") + '" data-line="' + Number(d.line) + '">Show line ' + Number(d.line) + '</button>' : '') +
          '</div>').join('') +
        '<button type="button" data-ks-act="source-problems">Show errors</button> ' +
        '<button type="button" data-ks-act="source-rebuild">Build again</button>' +
        (force ? '<div class="is-x">' + force + '</div>' : '') +
        (r.explain?.headline ? '<details><summary>Schedule details</summary>' +
          insassExplainedHtml(r, r.explain, false) + '</details>' : '') + '</div>';
    }
    const ex0 = (r && r.explain && typeof r.explain === "object" &&
                 r.explain.headline) ? r.explain : null;
    if (ex0) return insassExplainedHtml(r, ex0);
    const stage = String((r && r.stage) || "engine");
    const code = String((r && r.code) || "");
    const detail = (r && r.detail && typeof r.detail === "object") ? r.detail : null;
    const ref = insassRefLink(r);
    return `<div class="is-refusal"><span class="badge bad">inline SASS ` +
      `refused</span> <span class="se-note">stage <b>${esc(stage)}</b>` +
      (ref ? ` &middot; ${ref}` : code ? ` &middot; <code>${esc(code)}</code>` : "") + `</span>` +
      `<div class="se-reason">${esc(String((r && r.error) ||
        "the engine refused and said nothing — report this"))}</div>` +
      (detail ? `<details class="op-raw"><summary>detail</summary><pre>` +
        esc(JSON.stringify(detail, null, 1)) + `</pre></details>` : "") +
      `</div>`;
  }
  function insassHeadHtml(r) {
    const bits = [];
    if (r && r.blocks != null) bits.push(esc(plural(r.blocks, "block")));
    const n = Array.isArray(r && r.instances) ? r.instances.length : null;
    if (n != null) bits.push(plural(n, "instance"));
    if (r && r.arch) bits.push(esc(String(r.arch)));
    if (r && r.op === "dry_run") bits.push(`dry run — nothing was written`);
    // the ledger's stage bar above prints the patch's time when the serve sent its table (one duration)
    if (r && typeof r.elapsed_ms === "number" && !insassPatchBarHtml(r))
      bits.push(`${esc(fmtNum(r.elapsed_ms))} ms`);
    return `<div class="is-head"><b>inline SASS</b>` +
      (r && r.name ? ` <code>${esc(String(r.name))}</code>` : "") +
      (bits.length ? ` <span class="se-note">${bits.join(" · ")}</span>` : "") +
      `</div>`;
  }
  // A build whose __sass__ blocks are all compiled out answers ok with no patch (inline_sass_ops._without_store):
  // nothing was patched, verified or run, so no renderer may call it a patch.
  function insassCompiledOut(r) {
    return !!r && r.ok === true && r.patch_id === null && Number(r.compiled_out) > 0;
  }
  function insassCompiledOutHtml(r) {
    return '<span class="badge">inline SASS: nothing to patch</span> ' +
      `<span class="se-note">${esc(String(r.message || ""))}</span>`;
  }
  // A setting that would change what this report says, offered in one click: Settings opens at its
  // row (pageacts.js "setting"). Its face is the row's label; its tip says the value now.
  function insassSettingHtml(KS, id) {
    const spec = KS.spec ? KS.spec(id) : null;
    // a row this page does not show (a serve that keeps no shared settings) would open Settings at nothing
    if (!spec || (KS.visible && !KS.visible(spec))) return "";
    const v = KS.get(id);
    let opts = [];
    try { opts = (KS.optionsOf && spec.type === "select" && KS.optionsOf(spec)) || []; } catch (e) { opts = []; }
    const now = spec.type === "bool" ? (v ? "on" : "off") : ((opts.find((o) => o.v === v) || {}).l || String(v));
    return `<button type="button" class="is-setting" data-ks-act="setting" data-ks-setting="${esc(id)}" ` +
      `title="${esc("Now: " + now + ". Opens this setting.")}" data-tip="help">${esc(spec.label)}</button>`;
  }
  // The saved preset changes only a block that ran it, not one whose own sched(...) or request chose its preset
  // (sched.source, serve/sched_setting.py); with no source, a block whose scheduler ran another preset than the saved one
  // (explain.mode) chose its own too.
  function insassOwnPreset(KS, r) {
    const src = r.sched && r.sched.source;
    if (src) return src === "block" || src === "request";
    const last = (KS.server && KS.server.last && KS.server.last()) || {};
    const saved = String(KS.get("edit.schedPreset") || (last.sched_default_effective || {}).preset || "");
    const ran = String((r.explain && r.explain.mode) || "");
    return !!(ran && saved && ran !== saved);
  }
  // The settings that would change this report: a scheduling refusal's preset (unless the block chose its own) and force
  // (while off, and only where force can build past it); a register refusal under "refuse — never raise it" where
  // growth would fit (bind.py detail.grow) or the engine names on_pressure; a live predicate refused under "refuse";
  // registers grown, a predicate warning, and a build forced by its setting.
  function insassSettingOffers(r) {
    const KS = typeof window !== "undefined" ? window.KSettings : null;
    if (!KS || !KS.get || !r || typeof r !== "object") return "";
    const detail = r.detail && typeof r.detail === "object" ? r.detail : {};
    const words = String(r.error || "") + " " + String(detail.error || "");
    const code = String(detail.code || r.code || "");
    const ids = [];
    if (r.ok !== true) {
      if (r.explain && r.explain.headline) {
        if (!insassOwnPreset(KS, r)) ids.push("edit.schedPreset");
        if (!r.explain.unforceable && !KS.get("edit.inlineSassForce")) ids.push("edit.inlineSassForce");
      }
      if (KS.get("edit.inlineSassOnPressure") === "strict" && (detail.grow === "helps" || /on_pressure/.test(words)))
        ids.push("edit.inlineSassOnPressure");
      if (KS.get("edit.inlineSassPredLiveOut") === "refuse" && code === "live_out_def_in_region" &&
          /\bwrites U?P\d\b/.test(words)) ids.push("edit.inlineSassPredLiveOut");
    } else {
      if ((r.instances || []).some((i) => i && i.regcount_after != null)) ids.push("edit.inlineSassOnPressure");
      if (r.unverified_schedule && r.unverified_schedule.kind === "forced" && KS.get("edit.inlineSassForce"))
        ids.push("edit.inlineSassForce");
    }
    if ((r.warnings || []).some((w) => /'live-out predicates'/.test(String(w)))) ids.push("edit.inlineSassPredLiveOut");
    const offers = [...new Set(ids)].map((id) => insassSettingHtml(KS, id)).filter(Boolean);
    return offers.length ? `<div class="is-settings"><span class="se-note">Settings that change this:</span> ` +
      offers.join(" ") + `</div>` : "";
  }
  // "" for no report, so callers concatenate unconditionally.
  function inlineSassHtml(r, occurrence = r) {
    if (!r || typeof r !== "object") return "";
    const note = (key, html) => PanesBase.noteHtml(occurrence, key, html);
    const body = insassCompiledOut(r) ? `<div>${insassCompiledOutHtml(r)}</div>` : (r.ok === true)
      ? note("schedule", insassUnverifiedHtml(r.unverified_schedule, r.schedule_verdict, r.sched && r.sched.mode)) +
        insassInstancesHtml(r) + insassSchedHtml(r)
      : note("refusal", insassRefusalHtml(r));
    return `<div class="op-insass">` + insassHeadHtml(r) + body +
      note("warnings", insassWarningsHtml(r)) + insassSettingOffers(r) + `</div>`;
  }
  function inlineSassStatus(r, c = {}) {
    if (r.ok !== true) {
      if (r.diagnostics?.length) return {kind: "bad", html:
        '<span class="badge bad">inline SASS error</span> <span class="ed-firsterr" title="' +
        esc(r.error) + '">' + esc(String(r.error || '').replace(/^Inline SASS\s*(?=in\b|on\b|:)/i, '').replace(/^:\s*/, '').replace(/The inline SASS instruction/g, 'The instruction').replace(/The inline SASS block/g, 'The block')) + '</span>'};
      const ex = r.explain?.headline ? r.explain : null;
      const head = String(ex ? ex.headline : r.error || "");
      // An explained refusal marks code with backticks (sched_explain.py): the line and its details fold show it as
      // code, and the plain tooltip drops the marks, which it would otherwise show raw.
      const said = ex ? insassMd(head) : esc(head);
      const tip = ex ? (head + (ex.fix ? "\n" + ex.fix : "")).replace(/`([^`]+)`/g, "$1") : head;
      return {kind: "bad", html: '<span class="badge bad">inline SASS refused</span> ' +
        '<span class="se-note">' + (ex ? "scheduling" : "stage " + esc(String(r.stage || "engine")) +
          (r.code ? " &middot; " + esc(String(r.code)) : "")) + '</span> ' +
        `<span class="se-reason ed-clamp" title="${esc(tip)}">` + said + '</span>' +
        (r.force?.note ? ` <span class="se-note" title="${esc(String(r.force.note))}">(not forced)</span>` : ""),
        fold: " &mdash; inline SASS refusal: " + said};
    }
    if (insassCompiledOut(r)) return {kind: "ok", html: insassCompiledOutHtml(r),
                                      fold: " &middot; inline SASS: nothing to patch"};
    const grew = (r.instances || []).filter(i => i.regcount_after != null);
    const growth = grew.length ? ' &middot; <span class="badge warn" title="The block did not fit ' +
      'the declared register count, so it was raised: fewer warps per SM on every launch. Use fewer scratch ' +
      'registers (V*/D*/Q*) or release them earlier (!x).">registers grown &rarr; ' +
      esc(String(grew[0].regcount_after)) + (grew.length > 1 ? " (×" + grew.length + " blocks)" :
        grew[0].block != null ? " (block " + esc(String(grew[0].block)) + ")" : "") + "</span>" : "";
    // "1 block → 1 instance patched": the build strip's line counts in words, never "block(s)"
    const count = (n, word) => esc(String(n)) + " " + word + (Number(n) === 1 ? "" : "s");
    return {kind: c.paneError || (insassNotVerified(r) && !insassFloorChecked(r)) ? "warn" : "ok",
      html: (insassUnverifiedBadge(r) || '<span class="badge ok">inline SASS &#10003;</span> ') +
        count(r.blocks ?? c.blocks ?? "?", "block") + ' &rarr; ' +
        count((r.instances || []).length, "instance") + ' patched, sched <b>' +
        esc(String(r.sched?.mode || c.mode || "?")) + '</b>' +
        (insassAggressive(r) ? " " + insassAggrChip(true) : "") + growth +
        (c.paneError ? ` &middot; <span class="badge warn" title="${esc(c.paneError)}">patched panes unavailable</span>` : "") +
        (r.warnings?.length ? ` &middot; <span class="badge warn">${count(r.warnings.length, "warning")}</span>` : ""),
      fold: " &middot; inline SASS: the full report is on the Execution pane's Logs tab"};
  }
  function inlineSassVerdict(r, c) {
    if (!r || typeof r !== "object") return "";
    if (r.ok !== true) {
      if (r.diagnostics?.length) {
        const mode = c?.inline_mode;
        const label = window.LiveParts?.modeLabel?.(mode) || "Capture";
        const outcome = mode ? label + (r.run?.invalidated ? " result discarded" : " skipped") : "inline SASS error";
        return '<span class="badge bad">' + esc(outcome) + '</span> ' +
          '<span class="se-reason">' + esc(r.error) + '</span> ' +
          '<button type="button" data-ks-act="source-problems">Show errors</button> ' +
          '<button type="button" data-ks-act="source-rebuild">Build again</button>';
      }
      const ex = (r.explain && typeof r.explain === "object" && r.explain.headline)
        ? r.explain : null;
      return chip("details", `<span class="badge bad">inline SASS ` +
        `${esc(String(ex ? "refused" : (r.stage || "refused")))}</span>`) + " " +
        `<span class="se-reason">${ex ? insassMd(ex.headline)
                                       : esc(String(r.error || ""))}</span>`;
    }
    if (insassCompiledOut(r)) return insassCompiledOutHtml(r);
    const n = Array.isArray(r.instances) ? r.instances.length : 0;
    const s = r.sched || {};
    // a stamp mismatch made compileLive() withhold the build half: say so
    const stampNote = (!c && insassStampMismatch())
      ? ` &middot; <span class="se-note">patched a different build of this ` +
        `artifact (another client rebuilt it) &mdash; build timings ` +
        `withheld</span>` : "";
    // The aggressive chip leads the line, ahead of the schedule badge: the line clips at its right end in a narrow
    // pane, where the details tab's chip is hidden, so this one must be the last thing cut (whole at 220 px).
    const ub = insassUnverifiedBadge(r);
    const lead = insassAggressive(r) ? insassAggrChip(true) + " " + (ub || "") : ub;
    return lead +
      chip("details", `<span class="badge">inline SASS ` +
      `${r.op === "dry_run" ? "dry run" : "patched"}</span>`) +
      ` <span class="se-note">${esc(plural(r.blocks == null ? "?" : r.blocks, "block"))}` +
      ` &middot; ${plural(n, "instance")} &middot; sched ` +
      `${esc(String(s.mode || r.mode || "?"))}` + stampNote + `</span>`;
  }
  // The details tab keeps only the same subject's reply and ledger under a later result.
  function inlineSassLive() {
    const r = CUR.inlineSass;
    if (!r) return null;
    if (r.name && live.NAME && String(r.name) !== String(live.NAME)) return null;
    return r;
  }
  // The patch reply names the cubin it patched (base_sha256), the ledger the cubin its build persisted
  // (base_cubin_sha256): different stamps mean another client rebuilt in between. Unknown stamps claim nothing.
  function insassStampMismatch() {
    const c = CUR.compile, r = CUR.inlineSass;
    return !!(c && r && typeof c.base_cubin_sha256 === "string" &&
              typeof r.base_sha256 === "string" &&
              c.base_cubin_sha256 !== r.base_sha256);
  }
  function compileLive() {
    const c = CUR.compile;
    if (!c) return null;
    if (c.name && live.NAME && String(c.name) !== String(live.NAME)) return null;
    if (insassStampMismatch()) return null;   // a different build's ledger
    return c;
  }
  function inlineSassCardHtml() {
    const r = inlineSassLive();
    return r ? inlineSassHtml(r, CUR.inlineSassNotes) : "";
  }
  function ledgerCardHtml() {
    const c = compileLive(), r = inlineSassLive();
    return (c || r) ? insassLedgerHtml(r, c) : "";
  }
  // One renderer for every details paint: neither the patch nor a run can clear the build's ledger.
  function keptCardsHtml() {
    return ledgerCardHtml() + inlineSassCardHtml();
  }
  // A rebuild without __sass__ blocks retires this name's report and ledger; B never clears A's.
  function clearInlineSass(name, capture) {
    if (!captureCurrent(capture)) return false;
    const owner = ownerOf(capture) || selectedResults, slots = owner.slots;
    const same = (v) => !!(v && (!v.name || !name ||
                                 String(v.name) === String(name)));
    const report = same(slots.inlineSass), compile = same(slots.compile);
    if (report) slots.inlineSass = null;
    if (compile) slots.compile = null;
    const pending = owner.pending.get("inlineSass");
    if (same(pending?.terminal?.payload)) owner.pending.delete("inlineSass");
    if (!report && !compile) return true;
    const details = owner === selectedResults ? tabEl("details") : owner.dom?.get("details");
    if (report) details?.querySelectorAll(":scope > .op-insass").forEach(node => node.remove());
    details?.querySelectorAll(":scope > .op-ledger").forEach(node => node.remove());
    if (slots.inlineSass || slots.compile)
      details?.insertAdjacentHTML("afterbegin", insassLedgerHtml(slots.inlineSass, slots.compile));
    if (owner.verdict?.source === "inlineSass" || owner.verdict?.source === "inlineSassError") {
      owner.verdict = {html: "", kind: "idle"};
      if (owner === selectedResults) paintResting();
    }
    return true;
  }

  // ctx.compile is the patch's build ledger, else the last same-subject one stays. A refusal opens the details
  // tab; a pass never steals it, because the auto chain's run leg fires straight after.
  function paintInlineSass(r, ctx) {
    if (r?.diagnostics?.length) r = {...r, ok: false};
    const c = ctx || {};
    // Analysis can restore this patch's report from history before publishing the same capture again.
    const restored = c.keep == null && r?.restored && r.patch_id != null &&
      CUR.inlineSass?.patch_id === r.patch_id && CUR.inlineSass.name === r.name;
    if (!restored && (c.keep == null || CUR.inlineSassNotes?.keep !== c.keep)) CUR.inlineSassNotes = { keep: c.keep };
    CUR.inlineSass = (r && typeof r === "object") ? r : null;
    if (r && r.name) live.NAME = r.name;
    if (c.compile && typeof c.compile === "object") CUR.compile = c.compile;
    const det = tabEl("details");
    if (det) {
      // the run under the card must be this artifact's
      const keep = CUR.run && CUR.run.ok === true &&
        String(CUR.run.name || live.NAME) === String(live.NAME);
      det.innerHTML = keptCardsHtml() +
        (keep ? detailsHtml(CUR.run, CUR.runCtx || {}) : "");
    }
    // an apply whose run went on the built-in default launch: the badge leads this line too
    const ledger = compileLive();
    setVerdict(withDefaultLaunchBadge(r, inlineSassVerdict(r, r?.ok === true ? ledger :
      {...ledger, inline_mode: c.inline_mode || c.compile?.inline_mode})), "result",
      r?.ok === true ? "inlineSass" : "inlineSassError");
    reveal();
    if (!r || r.ok !== true) selectTab(pickTab("error"));
    else paintTabs();
  }

  // The explained refusal card's controls (Build anyway, line links that only reveal), one delegated listener.
  function wireExplainedRefusal() {
    document.addEventListener("click", (e) => {
      const close = e.target?.closest?.("#outputPane .pane-note > .pane-dismiss");
      if (close) {
        PanesBase.dismissNote(close.closest(".op-insass") ? CUR.inlineSassNotes : CUR.run, close.parentElement);
        return;
      }
      const rebuild = e.target?.closest?.(".is-schedule-rebuild");
      if (rebuild) {
        e.preventDefault();
        const LE = window.LiveEdit;
        const base = n => String(n || "").replace(/_live$/, "");
        if (LE?.recompile && base(LE.artifactName?.()) === base(rebuild.dataset.name) && !LE.isBusy?.())
          LE.recompile({ buildOnly: true });
        return;
      }
      const b = e.target && e.target.closest
        ? e.target.closest(".is-x-forcebtn, .is-x-line") : null;
      if (!b || !b.closest(".is-x, .is-unverified")) return;
      if (b.classList.contains("is-x-line")) {
        e.preventDefault();
        const ln = +b.getAttribute("data-line");
        const SV = window.SrcView;
        if (!(ln > 0 && SV && SV.revealLine)) return;
        // only in the file the line belongs to
        const key = SV.currentKey ? String(SV.currentKey() || "") : "";
        const want = b.getAttribute("data-file") || "";
        if (want && !insassSameFile(key.split("::").slice(1).join("::"), want)) {
          b.title = `Line ${ln} is in ${want}; open that file first.`;
          return;
        }
        SV.revealLine(ln);
        if (SV.setLineHl) SV.setLineHl(ln);
        return;
      }
      const card = b.closest(".is-x");
      const out = card.querySelector(".is-x-forced");
      if (!(window.LiveEdit && LiveEdit.forceInlineSass)) {
        if (out) out.textContent = " This page cannot force a build.";
        return;
      }
      b.disabled = true;
      if (out) KElapsed.show(out, "building past the floor, this build only…", true, performance.now());
      Promise.resolve(LiveEdit.forceInlineSass(b.getAttribute("data-name") || "",
                                               b.getAttribute("data-base") || ""))
        .then((v) => {
          if (v && v.ok === false && v.reason) {
            b.disabled = false;
            if (out && out.isConnected) out.textContent = " " + v.reason;
          }
        });
    });
  }

  window.OutputPaneInsass = { bind, syncModeDiffLines, confirmH5Store, markH5Gone, wireH5Fixes, paintH5Save, openH5Save, closeH5Save,
      keepH5SaveAnchored, runNumscope, insassCompileMs,
      insassPatchMs, insassLedgerHtml, scheduleBadge, insassUnverifiedHtml, insassUnverifiedBadge,
      insassAggrLabel, insassAggrPairs, insassAggressive, insassAggrChip, insassAggrRowsHtml,
      inlineSassHtml, inlineSassStatus, inlineSassVerdict, inlineSassCardHtml, ledgerCardHtml, keptCardsHtml,
      clearInlineSass, paintInlineSass, wireExplainedRefusal, insassRefCode };
})();
