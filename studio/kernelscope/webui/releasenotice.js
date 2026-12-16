"use strict";
// releasenotice.js — window.KReleaseNotice: a release's countdown on every open page (docs/release/
// the host_RELEASE_WINDOW.md). The page's activity poll (agentactivity.js, about once a second) hands it each reply.
// While the serve announces a restart, a reply carries release: {in_s} (serve/release_notice.py), and one plain line
// counts down to it. Once the countdown ends, or the poll gets no answer, the line says KernelScope is restarting,
// and the poll asks again every RETRY_MS. The first answer with no notice after the restart turns the line into
// "KernelScope is back" for BACK_MS. A notice withdrawn before its time with no restart (a release called off) takes
// the line away without a word, and a restart that has not come GIVE_UP_MS after its time is no longer waited for.
// The serve sends a number and nothing else; the words are the page's own.
(function (root) {
  const BACK_MS = 10000, RETRY_MS = 2000, TICK_MS = 1000, GIVE_UP_MS = 600000, QUIET_MS = 10000;
  const COUNTING = (s) => `CUDA Explorer restarts in ${s} s for an update; a run in flight may be lost.`;
  const RESTARTING = "CUDA Explorer is restarting for an update; this page reconnects by itself.";
  const BACK = "CUDA Explorer is back.";

  function create(win) {
    const now = () => (win.now ? win.now() : Date.now());
    // phase: "none", "counting" (a notice stands, or its restart is under way) or "back"; gone: the last poll got
    // no answer; seq and boot: the activity feed's count and the serve's life token (release_notice.BOOT) in the
    // last reply that carried the notice; heard: when that came
    const S = { phase: "none", at: 0, heard: 0, gone: false, seq: null, boot: null, tick: null, hide: null };

    function line(text) {
      const doc = win.document;
      if (!doc || !doc.body || !doc.getElementById) return;
      let el = doc.getElementById("releaseNotice");
      if (text === null) { if (el && el.remove) el.remove(); return; }
      if (!el) {
        el = doc.createElement("div");
        el.id = "releaseNotice";
        el.className = "diffbanner";
        el.setAttribute("role", "status");
        doc.body.appendChild(el);
      }
      if (el.textContent !== text) el.textContent = text;
    }
    function stopTick() { if (S.tick !== null) { win.clearInterval(S.tick); S.tick = null; } }
    function stopHide() { if (S.hide !== null) { win.clearTimeout(S.hide); S.hide = null; } }
    // a restart still not come GIVE_UP_MS after its time (a refusal that is not the restart's, a page whose sign-in
    // ended): the page stops waiting for it, and the poll's own rules apply again
    const overdue = () => S.phase === "counting" && now() > S.at + GIVE_UP_MS;
    function textNow() {
      if (S.phase === "none") return null;
      if (S.phase === "back") return BACK;
      const left = Math.max(0, Math.ceil((S.at - now()) / 1000));
      return S.gone || left === 0 ? RESTARTING : COUNTING(left);
    }
    function render() {
      if (overdue()) { stopTick(); S.phase = "none"; }
      line(textNow());
    }

    // one reply of the activity poll: its parsed body, or null when it had none (no answer, or not a 2xx)
    function seen(reply) {
      const ok = !!reply && reply.ok === true;
      const r = ok ? reply.release : null;
      const notice = r && typeof r.in_s === "number" && isFinite(r.in_s) ? r : null;
      const seq = ok && typeof reply.seq === "number" ? reply.seq : null;
      const boot = ok && typeof reply.boot === "string" && reply.boot ? reply.boot : null;
      if (notice) {
        stopHide();
        const fresh = S.phase !== "counting";
        if (fresh) { S.phase = "counting"; S.seq = null; S.boot = null; }
        S.gone = false;             // the serve answered with its notice, so it has not restarted yet
        // a notice past its time says 0 until the restart comes, which must not move its time on, or the give-up
        // and the restart's reading below would count from the last poll
        const at = now() + Math.max(0, notice.in_s) * 1000;
        S.at = fresh || notice.in_s > 0 ? at : Math.min(S.at, at);
        S.heard = now();
        if (seq !== null) S.seq = seq;
        if (boot !== null) S.boot = boot;
        if (S.tick === null) S.tick = win.setInterval(render, TICK_MS);
        render();
        return;
      }
      if (S.phase !== "counting") return;
      if (!ok && !overdue()) { S.gone = true; render(); return; }    // no answer: the restart is under way
      if (!ok) { render(); return; }
      // an answer with no notice: the restarted serve, when its life token is not the one that announced
      // it, a poll found none between, the feed began again, or the page heard nothing for QUIET_MS across the
      // announced time (a tab hidden through the restart polled neither; a serve from before the token);
      // else a release called off, or a notice gone stale with no restart while the page kept polling, which takes
      // the line away without a word. A release stopped after its countdown (HOLD-HOT) seen across such a
      // silence also reads as back, which is near enough.
      const restarted = S.gone || (S.boot !== null && boot !== null && boot !== S.boot)
        || (S.seq !== null && seq !== null && seq < S.seq)
        || (now() >= S.at && now() - S.heard > QUIET_MS);
      stopTick();
      S.phase = restarted ? "back" : "none";
      render();
      if (restarted) S.hide = win.setTimeout(() => { S.hide = null; S.phase = "none"; render(); }, BACK_MS);
    }
    // how soon the poll asks again after a reply it could not use: quickly while a restart is announced or under
    // way, else null (its own back-off)
    const retryMs = () => (S.phase === "counting" && !overdue() ? RETRY_MS : null);
    // whether a refusal of the poll may be the restart's, to be asked again rather than read as "no feed here"
    const expecting = () => S.phase === "counting" && !overdue();
    return { seen, retryMs, expecting, phase: () => S.phase, text: textNow };
  }

  if (typeof module !== "undefined" && module.exports) module.exports = { create, BACK_MS, RETRY_MS, GIVE_UP_MS };
  if (root && root.document) root.KReleaseNotice = create(root);
})(typeof window !== "undefined" ? window : null);
