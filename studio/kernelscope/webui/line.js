"use strict";
// line.js — window.KLine: the page of a signed-in person who waits for a seat (docs/VISITOR_PREVIEW.md, "A person
// waiting for a seat"). The front door lets at most so many people work at once (studio/cloud door_room.py). A person
// without a seat gets the visitor preview's demo, its shell stamped <html data-kg-line="1"> beside data-kg-preview="1"
// (door_preview.py Snapshot.in_line). On that page this file:
//   * asks the door where they are, GET <doorRoot>/_kg/line, as often as each answer's again_s says, at most once a
//     minute while the tab is hidden and at once when it is shown again, and after a failed ask 5, 10 and 20 s later,
//     then every minute, as the door's own line page does (frontdoor.py LINE_HTML);
//   * shows the door's words in the line's box over the demo, at the first answer and whenever the state changes. Its
//     one button sends the door's press (POST {"take": true} or {"join": true});
//   * reloads the page once the door says seated, so the door serves the workspace;
//   * for a temporary account, tells the door the tab is open, as the studio's tabs do (keepPresence);
//   * keeps the last answer for preview.js, whose top-bar marker shows the place and whose dialog for an action shows
//     the door's sentence for it.
// Every sentence of the line itself is the door's (frontdoor.py LINE_*), the start of a turn's tab title too
// (LINE_TAB). The demo's own sentences keep a version for a person in line in their own scripts.
// On any other page it does two things. A reply that says its person has no seat, which a seated person's open page
// meets once their seat went to someone waiting, reloads the page once, so the door shows the demo with the box.
// That is a 503 {"code": "in_line"}, or any reply of the demo's, which the door marks X-KG-Line: 1
// (frontdoor.py LINE_HEADER). And a reply that says the person's seat is warned before it goes at its time limit
// (frontdoor.py SEAT_ENDS_HEADER) has the page ask the door for the warning's words, which the line's box shows over
// the workspace once at each warning, until the door no longer warns.
// index.html loads it after preview.js, so its net wraps the preview's, and before any module sends anything.
(function () {
  const ON = document.documentElement.getAttribute("data-kg-line") === "1";
  const RETRY_S = [5, 10, 20];     // the waits after the first failed asks in a row, then a minute each
  const HIDDEN_S = 60;             // a hidden tab asks at most this often, inside the two minutes a place is kept
  const ASK_MS = 15000;            // an ask with no answer this long has failed
  const WELCOME_MS = 4000;         // the box waits at most this long for the first-visit Welcome to decide
  const $ = (id) => document.getElementById(id);

  // ------------------------------------------------------------------ a seat lost under an open page
  // Only a 503's body is read, from a clone made before its caller has the reply (a caller may read the body at once),
  // and the caller gets the reply as it came. A demo's reply would otherwise turn the open page into the preview with no
  // line (round two). On the line's own page a 503 in_line is a read the demo does not hold, and stays
  // its caller's.
  let reloading = false;
  const reload = () => { if (!reloading) { reloading = true; location.reload(); } };
  function seatLost(res) {
    if (reloading || !res) return;
    if (res.headers && res.headers.get("X-KG-Line") === "1") return reload();
    if (res.status !== 503 || !res.clone) return;
    res.clone().json().then((j) => { if (j && j.code === "in_line") reload(); }, () => {});
  }
  (function installNet() {
    if (typeof window === "undefined" || ON || typeof window.fetch !== "function") return;
    const handle = (inner, input, init) =>
      inner(input, init).then((res) => { seatLost(res); seatWarned(res); return res; });
    if (window.KNet && typeof window.KNet.use === "function") {
      window.KNet.use("line", handle);
      return;
    }
    const inner = window.fetch.bind(window);
    window.fetch = (input, init) => handle(inner, input, init);
  })();

  // ------------------------------------------------------------------ a seat near its time limit
  // While someone waits, a seat held for the studio's limit goes to them, after a warning 10 minutes ahead and
  // another 1 minute ahead (studio/cloud door_room.py Room._limit). The door's private replies to a warned person's
  // workspace requests carry X-KG-Seat-Ends; the page then asks the door for the warning (heed), shows it in the
  // line's box, opened again when the warning changes or starts afresh (its end moved later: it cleared and came back
  // between two asks), and asks again as each answer says, until the door no longer warns (nobody needs that seat
  // now) or says the seat went (the page reloads, so the door shows where they are).
  const AFRESH_MS = 30000;         // an end this much later than the last one is a new warning, not the same one
  let heeding = false, warned = "", endsAt = 0, soon = false;
  function seatWarned(res) {
    if (heeding || reloading || !res || !res.headers || res.headers.get("X-KG-Seat-Ends") === null) return;
    heeding = true;
    soon = Number(res.headers.get("X-KG-Seat-Ends")) <= 120;   // the last warning is near before any ask answered
    heed();
  }
  async function heed() {
    let j = null;
    try {
      j = await askDoor();
    } catch (e) {
      setTimeout(heed, warned || soon ? 10000 : 60000);        // soon enough not to miss the last warning
      return;
    }
    if (!j) { heeding = false; return; }                       // the session ended
    if (j.state !== "seated") { heeding = false; reload(); return; }
    if (!j.warn) {
      heeding = false;
      warned = "";
      endsAt = 0;
      if (last && last.warn) { last = null; close(); }
      return;
    }
    // the next ask is set first, so a box that cannot open never stops the asks
    setTimeout(heed, 1000 * (Number(j.again_s) > 0 ? Number(j.again_s) : 60));
    const at = performance.now() + 1000 * (Number(j.ends_s) || 0), afresh = at > endsAt + AFRESH_MS;
    last = j;
    endsAt = at;
    if (j.warn !== warned || afresh) { warned = j.warn; open(); } else paint();
  }

  // ------------------------------------------------------------------ the door's answers
  let last = null;                 // the last good answer
  let lost = false;                // the newest ask failed
  let fails = 0, timer = 0, asks = 0;
  // whatever moves the state, by the door's words: a person away for another reason is another state
  const kind = (j) => j.state + (j.state === "away" ? ":" + j.why : "");
  // One ask of the door, around the preview's net (KSession.raw), which stops every POST: the answer, or null when the
  // session ended. A session that ended is the door's 401, or behind a gateway with its own login the
  // gateway's 403 that names it (X-Gw-Backend-Status), and a suspended account is the door's 403 that says so, which
  // comes back as the state "suspended" with the door's sentence (round two). Anything else but a good
  // answer throws.
  async function askDoor(press) {
    const send = window.KSession && KSession.raw ? KSession.raw : window.fetch.bind(window);
    const ctl = typeof AbortController === "function" ? new AbortController() : null;
    const stop = ctl ? setTimeout(() => ctl.abort(), ASK_MS) : 0;
    // a press's referrer policy is same-origin, so it keeps its Origin in any mode: under a no-referrer policy a POST
    // outside cors mode carries Origin: null, which the door refuses
    const init = press
      ? { method: "POST", headers: { "Content-Type": "application/json", Accept: "application/json" },
          referrerPolicy: "same-origin", body: JSON.stringify({ [press]: true }) }
      : { headers: { Accept: "application/json" } };
    try {
      const r = await send(KPreview.doorUrl("line"), Object.assign(init, { cache: "no-store" },
                                                                   ctl ? { signal: ctl.signal } : {}));
      if (r.status === 401 || (r.headers && r.headers.get("X-Gw-Backend-Status") === "401")) {
        // A seat warning can outlive the session while a delete is waiting for its answer or showing it.
        if (window.SignOut?.busy?.()) return null;
        location.href = r.headers && r.headers.get("X-KG-Preview") === "1" ? OwnerLink.doorRoot() + "/"
          : KPreview.doorUrl("login") + "?next=" + encodeURIComponent("/lineinfo/");
        return null;
      }
      const j = await r.json();
      if (r.status === 403 && j && j.code === "suspended") return { state: "suspended", text: String(j.error || "") };
      if (!r.ok || !j || !j.ok) throw new Error(String(r.status));
      return j;
    } finally {
      if (ctl) clearTimeout(stop);
    }
  }
  // One timer at most: each ask clears it, and only the newest ask's end sets the next, so a press, an ask on show
  // and a timed ask that overlap leave one chain. A hidden tab waits a minute at least, after a failed ask too.
  function next(s) {
    clearTimeout(timer);
    timer = setTimeout(poll, 1000 * (document.hidden ? Math.max(HIDDEN_S, s) : s));
  }
  async function poll(press) {
    clearTimeout(timer);
    const mine = ++asks;
    let j = null;
    try {
      j = await askDoor(press);
    } catch (e) {
      if (mine !== asks) return;
      fails++;
      lost = true;
      paint();
      next(RETRY_S[fails - 1] || 60);
      return;
    }
    if (mine !== asks || !j) return;
    fails = 0;
    lost = false;
    keepPresence(j);
    // seated: the page loads the workspace, but a hidden tab only once it is shown, because its load would count as
    // the person's doing and keep a seat they took by a poll from whoever comes next (round two)
    if (j.state === "seated") { if (document.hidden) next(HIDDEN_S); else reload(); return; }
    const changed = !last || kind(last) !== kind(j);
    last = j;
    paint();
    tabTitle();
    if (window.KPreview && KPreview.paintMarker) KPreview.paintMarker();
    if (changed && (j.title || j.text)) open();
    if (j.state === "suspended") return;            // nothing the line can change: the owner resumes them
    // Away too, once a minute: the asks keep the person away and never bring them back into line by themselves
    // (door_room.Room.ask), and the page shows it when their agent or another of their tabs has
    next(Number(j.again_s) > 0 ? Number(j.again_s) : 20);
  }
  // An open tab of a temporary account tells the door every presence_s seconds that it is open, visible or hidden, as
  // the studio's tabs do (signout.js keepPresence, frontdoor.py Door._presence), so the account lasts 2 hours after
  // its last action rather than 1. It pings for the person the demo's shell was stamped for (data-kg-line-person), and
  // only while the door's line answer (frontdoor.py Door._line) names that same person, so a tab left from an account
  // this browser has since left keeps nobody else's alive. The door's 401, 403, 404 or 409
  // says there is no temporary account here to keep, or no door that takes a ping (one rolled back to before it), and
  // the tab stops for good.
  let presence = 0, presenceStopped = false;
  function keepPresence(j) {
    const me = document.documentElement.getAttribute("data-kg-line-person") || "";
    if (!me || j.person !== me || !(Number(j.presence_s) > 0)) { clearInterval(presence); presence = 0; return; }
    if (presence || presenceStopped) return;
    const send = window.KSession && KSession.raw ? KSession.raw : window.fetch.bind(window);
    presence = setInterval(() => {
      send(KPreview.doorUrl("presence"), { method: "POST", headers: { "Content-Type": "application/json" },
                                          referrerPolicy: "same-origin", cache: "no-store",
                                          body: JSON.stringify({ person: me }) })
        .then((r) => {
          if (![401, 403, 404, 409].includes(r.status)) return;
          clearInterval(presence);
          presence = 0;
          presenceStopped = true;
        }, () => {});
    }, 1000 * Number(j.presence_s));
  }
  // A turn's tab title starts with the door's word for it (frontdoor.py LINE_TAB), and loses it after the turn.
  let tabbed = "";
  function tabTitle() {
    const t = document.title, base = tabbed && t.startsWith(tabbed) ? t.slice(tabbed.length) : t;
    tabbed = (last && last.state === "turn" && last.tab) || "";
    if (tabbed + base !== t) document.title = tabbed + base;
  }

  // ------------------------------------------------------------------ the box
  // In the What's new dialog's frame (chrome.css .ks-wn), as the visitor's dialog. `action`: opened for an action the
  // demo cannot do (preview.js ask), so while waiting it says the door's sentence for that in place of its text.
  let dlg = null, action = false, welcomeWait = 0, welcomeSince = 0;
  function build() {
    dlg = document.createElement("dialog");
    dlg.id = "ksLineBox";
    dlg.className = "ks-wn ks-visitor ks-line";
    dlg.setAttribute("aria-labelledby", "ksLineTitle");
    dlg.setAttribute("aria-describedby", "ksLineText");
    dlg.tabIndex = -1;
    dlg.innerHTML =
      '<div class="ks-wn-head"><h2 id="ksLineTitle"></h2>' +
      '<button type="button" class="ks-wn-x" id="ksLineX" aria-label="Close">×</button></div>' +
      '<div class="ks-visitor-body"><p id="ksLineText"></p><p class="ks-line-lost" id="ksLineLost" role="status"></p>' +
      '</div><div class="ks-wn-foot ks-visitor-foot ks-line-foot" id="ksLineFoot">' +
      '<button type="button" class="ks-wn-go" id="ksLineGo"></button></div>';
    document.body.appendChild(dlg);
    $("ksLineX").addEventListener("click", close);
    $("ksLineGo").addEventListener("click", press);
    dlg.addEventListener("click", (e) => { if (e.target === dlg) close(); });
  }
  function paint() {
    if (!dlg || !last) return;
    $("ksLineTitle").textContent = last.title || "";
    $("ksLineText").textContent = (action && last.state === "waiting" && last.action) || last.text || "";
    $("ksLineLost").textContent = lost ? last.lost || "" : "";
    $("ksLineGo").textContent = last.button || "";
    $("ksLineFoot").hidden = !(last.button && last.press);
  }
  async function press() {
    const go = $("ksLineGo"), what = last && last.press;
    if (!what || go.disabled) return;
    go.disabled = true;
    try { await poll(what); } finally { go.disabled = false; }
  }
  function show() {
    if (!last) return;
    // The first-visit Welcome decides up to 3 s after load whether to open (welcome.js): the box waits for that, so
    // it opens over the Welcome and never under it.
    const W = window.KWelcome;
    if (!welcomeSince) welcomeSince = performance.now();
    if (W && W.ready && !W.ready() && performance.now() - welcomeSince < WELCOME_MS) {
      if (!welcomeWait) welcomeWait = setTimeout(() => { welcomeWait = 0; show(); }, 100);
      return;
    }
    if (!dlg) build();
    paint();
    // A Welcome that opened after the box lies over it: the line's news comes first, so the box goes on top again
    // (round two).
    if (dlg.open && !(W && W.isOpen && W.isOpen())) return;
    if (dlg.open) dlg.close();
    if (window.KChrome && KChrome.closeAll) KChrome.closeAll(true);
    dlg.showModal();
    // A warning opens over work the person may be typing into, so it takes the focus itself: a key meant for the
    // workspace never presses the box's close button unread (clause check).
    (last.warn ? dlg : $("ksLineFoot").hidden ? $("ksLineX") : $("ksLineGo")).focus();
  }
  function open() { action = false; show(); }
  function showAction() { action = true; show(); }
  function close() { if (dlg && dlg.open) dlg.close(); }

  function start() {
    document.addEventListener("visibilitychange", () => { if (!document.hidden) poll(); });
    poll();
  }
  // the door's root comes from ownerlink.js, which loads later: the first ask waits for the parsed page
  if (ON) {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start, { once: true });
    else start();
  }

  window.KLine = { on: () => ON, last: () => last, open, action: showAction,
                   isOpen: () => !!(dlg && dlg.open), holds: (node) => !!(dlg && dlg.contains(node)) };
})();
