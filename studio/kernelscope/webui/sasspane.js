"use strict";
// The SASS pane's analyses, computed by the serve (POST /api/sass_pane, serve/sass_pane_ops.py). The page keeps no
// copy of their rules (docs/WEBUI_MAP.md, "The serve's SASS analyses"): it posts the listing it draws and reads the
// answer. Asked once per listing: the "B in flight" column (`memory`, a row each, sassflow.js) and each row's share
// of the footer's range readout (`range`, summed by sassrange.js). Asked per click: a scoreboard chip's focus
// (sbfocus.js). A listing's answer is kept by its request text, so a redraw of the same rows asks nothing.
(function () {
  const MEMO = new Map(), MEMO_CAP = 8;
  // flow (or, for rows with no flow, the rows) -> {insns, text, body}: the request of the rows drawn with it
  const BODY = new WeakMap();
  const pick = (o, keys) => (o && typeof o === "object" && !Array.isArray(o)
    ? Object.fromEntries(keys.filter((k) => o[k] !== undefined).map((k) => [k, o[k]])) : undefined);
  // The rows in order and the flow's fields the serve's analyses read, nothing else. The flow's rows past a cut dead
  // tail are counted by its ctrl, one entry per row as its rw is (sassflow.py), so rw is not sent. Rows with no flow
  // (an artifact whose flow failed) post none: the serve reads their control words from their encodings.
  function bodyOf(flow, insns) {
    const c = BODY.get(flow || insns);
    if (c && c.insns === insns) return c;
    // the stored build's own listing is named, not posted (app_sass.js storedListing)
    const ref = window.AppLive && AppLive.storedListing ? AppLive.storedListing(flow, insns) : null;
    const rows = ref ? null : insns.map((ins) => (ins.label != null ? { label: String(ins.label) }
      : { idx: ins.idx, sass: ins.sass, ic: ins.ic }));
    const body = ref || { insns: rows, flow: !flow ? {} : {
      ctrl: flow.ctrl, blocks: flow.blocks, edges: flow.edges, calls: flow.calls, sb_deps: flow.sb_deps,
      cfg_notes: pick(flow.cfg_notes, ["bra_unresolved", "term_indirect"]),
      flags: pick(flow.flags, ["indirect_branch_unresolved"]) } };
    const out = { insns, body, text: JSON.stringify(body) };
    BODY.set(flow || insns, out);
    return out;
  }
  // An answer landed. A reader checks the listing it shows now, which may be another flow with the same request.
  const changed = () => document.dispatchEvent(new CustomEvent("kscope:sass-pane"));
  // The serve's reply, or a refusal in its shape when the body is over the serve's limit (PanesBase.overCap).
  const post = (text) => (window.PanesBase && PanesBase.overCap ? PanesBase.overCap(text) : Promise.resolve(null))
    .then((big) => (big ? { ok: false, code: "too_large", error: big } : Panes.op("sass_pane", {}, { body: text })));
  // The flow's listing the pane draws now, or null. SassFlow keeps none while the pane holds, shows a listing with no
  // flow or shows none, and AppLive.sassRows may then hold rows that are not drawn.
  function onScreen() {
    const cur = window.SassFlow && SassFlow.current ? SassFlow.current() : null;
    return cur && cur.flow && Array.isArray(cur.insns) ? cur : null;
  }
  // A listing's answer: {st: "wait" | "ok" | "err", res, err, code, at, p, timer, retried}. A failure that may pass (a
  // lost reply, a busy serve) arms one timer, and RETRY_MS later the timer asks again for the flow's listing on screen
  // then, never for one that is not, and with the bytes column off only for the listing that failed (the range readout
  // asked for it); that retry's own failure arms no timer. A reader's ask (a redraw, a function
  // switched back to) asks a failed entry again once RETRY_MS has passed since it failed, so a serve that restarted
  // for longer is asked again later. A failure the request itself causes (too big, malformed) is final.
  const RETRY_MS = 5000, LATER_MS = 60000, FINAL = new Set(["too_large", "bad_request", "unknown_key",
    // a visitor's listing too big for the door, the people front or the guest serve (door_preview, guests.py,
    // sass_pane_ops), the same body next time
    "visitor_build_refused", "visitor_body", "visitor_listing_too_big",
    "preview_sign_in"]);   // the last: a read a visitor's preview does not hold (preview.js), never asked again
  // the network's big pane reads used up at the door (429, Retry-After 60): asked again a minute later, not in 5 s
  const LATER = new Set(["visitor_pane_reads_used"]);
  function waitOf(e) { return LATER.has(e.code) ? LATER_MS : RETRY_MS; }
  // whether a failed answer is asked again now: never a final one, nor a used-up count within its minute (less
  // RETRY_MS, so its own timer never misses it by a clock tick), even by another listing's timer; else once by its
  // timer, or by a reader RETRY_MS after it failed
  function stale(e, retry) {
    if (e.st !== "err" || FINAL.has(e.code)) return false;
    if (LATER.has(e.code) && performance.now() - e.at < LATER_MS - RETRY_MS) return false;
    return retry ? !e.retried : performance.now() - e.at >= RETRY_MS;
  }
  function drop(e) { if (e && e.timer) { clearTimeout(e.timer); e.timer = 0; } }
  const fits = (a, insns) => !!(a && a.ok === true && a.n === insns.length && Array.isArray(a.memory) &&
    Array.isArray(a.range) && a.memory.length === a.n && a.range.length === a.n);
  function ask(flow, insns, retry) {
    if (window.Boundary?.cudaOnlyReason?.(window.AppLive?.arch?.())) return null;
    if (!Array.isArray(insns)) return null;
    const c = bodyOf(flow, insns);
    let e = MEMO.get(c.text);
    if (e && !stale(e, retry)) {
      MEMO.delete(c.text); MEMO.set(c.text, e);
      return e;
    }
    drop(e);
    e = { st: "wait", res: null, err: null, code: null, at: 0, p: null, timer: 0, retried: !!retry };
    MEMO.delete(c.text); MEMO.set(c.text, e);
    while (MEMO.size > MEMO_CAP) { const k = MEMO.keys().next().value; drop(MEMO.get(k)); MEMO.delete(k); }
    e.p = post(c.text).then((a) => {
      if (fits(a, insns)) { e.st = "ok"; e.res = a; }
      else {
        e.st = "err"; e.code = (a && a.code) || null;
        e.err = (a && a.error) || "the serve's answer could not be read";
      }
    }, () => { e.st = "err"; e.err = "the serve did not answer"; }).then(() => {
      e.at = performance.now();
      if (e.st === "err" && !FINAL.has(e.code) && !e.retried && MEMO.get(c.text) === e)
        e.timer = setTimeout(() => {
          e.timer = 0;
          const s = onScreen();
          if (s && (wanted() || bodyOf(s.flow, s.insns).text === c.text)) ask(s.flow, s.insns, true);
        }, waitOf(e));
      changed();
    });
    return e;
  }
  // A build's reply brought this listing's answer (app_sass.js takeSassSeed): kept as the answer to the request
  // this page would send, when it reads as one and nothing is kept for that request yet.
  function seed(flow, insns, a) {
    if (window.Boundary?.cudaOnlyReason?.(window.AppLive?.arch?.())) return false;      // ask() refuses it too
    if (!Array.isArray(insns) || !fits(a, insns)) return false;
    const c = bodyOf(flow, insns);
    if (MEMO.has(c.text)) return false;
    MEMO.set(c.text, { st: "ok", res: a, err: null, code: null, at: performance.now(), p: null, timer: 0,
                       retried: false });
    while (MEMO.size > MEMO_CAP) { const k = MEMO.keys().next().value; drop(MEMO.get(k)); MEMO.delete(k); }
    return true;
  }
  // The answer in hand, never an ask.
  function peek(flow, insns) {
    const c = Array.isArray(insns) ? BODY.get(flow || insns) : null;
    const e = c && c.insns === insns ? MEMO.get(c.text) : null;
    return e || null;
  }
  const answer = (flow, insns) => { const e = peek(flow, insns); return e && e.st === "ok" ? e.res : null; };
  // Whether the bytes column draws here (sassflow.js "memory": sass.memoryFlight, not stepped aside for the pane's width,
  // not in diff mode). Off, nothing is asked or waited for: the range readout asks for its sums when it first needs them
  // (sassrange.js), and turning the column on asks with the redraw.
  function wanted() {
    if (!window.SassCols) return true;
    if (window.SassDiff && SassDiff.enabled && SassDiff.enabled()) return false;
    return SassCols.isOn("memory") && !(SassCols.narrowHidden && SassCols.narrowHidden("memory"));
  }
  // While the listing's answer is out: its promise (the pane holds its first draw for it, app_sass.js holdSass).
  function pending(flow, insns) {
    if (!wanted()) return null;
    const e = ask(flow, insns);
    return e && e.st === "wait" ? e.p : null;
  }
  // One scoreboard chip's focus ({kind: "wait" | "set", at, sbs}): the serve's reply, or {ok: false, code, error}.
  function focus(flow, insns, arch, f) {
    const body = bodyOf(flow, insns).body;
    return post(JSON.stringify(Object.assign(body.name ? {} : { arch: arch || "" }, { focus: f }, body)));
  }
  window.SassPane = { ask, peek, answer, pending, wanted, focus, seed };
})();
