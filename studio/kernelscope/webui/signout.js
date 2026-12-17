// LOG OUT, DELETE EVERYTHING, AND A SIGNED-OUT TAB. Behind the front door (studio/cloud/frontdoor.py) a
// person's session lasts up to two weeks, so on a shared computer the next visitor would be the previous person.
// Three things here:
//
// 1. "Log out" in the account box (account.js), which the top bar's account button opens (index.html #ksAcct, the
//    person icon and the name this browser is signed in as, showWho). The button shows only once the door itself says
//    this browser is signed in, so a serve with no door in front never shows it. Log out opens a small dialog whose main
//    action logs out: it POSTs the door's /_kg/logout, which ends the session at the door, expires the cookies and
//    tells the browser to clear this site's storage and cache (Clear-Site-Data). The page then clears storage
//    itself as well, stops every later write (leaving the page saves unbuilt edits, which would put them back),
//    tells this browser's other tabs, and returns to the door's root as a visitor. "Log out and delete it"
//    also opens Welcome. Only the door's own yes to that request counts (doorLogout). On any other answer
//    the page clears nothing, stays, and says it could not confirm the log out.
//
// 2. The dialog's second, separate choice, "Log out and delete everything of mine" (the account box's Delete my
//    account opens the dialog there), for a person the door lets erase
//    their own data (GET /_kg/account?state). It first says what a delete removes (the door's own list,
//    studio/cloud/docs/PERSON_DATA.md), and deletes only once the person has typed their password and the word
//    "delete". It sends the account page's own request (POST /_kg/account {"erase": "delete", "password", "person"},
//    frontdoor.py:Door._erase_own), so the password check, the same-origin rule and the limits are the door's, as
//    they are there. "person" is the one the page was served for, and the door answers 409 when the browser is
//    signed in as someone else now (a tab left open after another person signed in here); the log out sends it too.
//    Once the door's own yes to that request (echoing its nonce) says it deleted, the page clears the browser as a
//    log out does and goes to the sign-in page, which says what happened. It says so only for a one-shot mark this
//    tab leaves in its session storage (GONE_KEY), so a link anyone can make never shows that line. The door marks
//    its own refusals; any other answer (none at all, a proxy's error, a 401, a replayed yes to an earlier delete)
//    says nothing either way, so the page then asks the door whether
//    anyone is still signed in here. When nobody is, it asks the door for a log out's clearing answer, and leaves
//    only on the door's own yes to that request, after which the sign-in page says the delete may have gone
//    through. Any other answer leaves the page where it is, saying it cannot tell, and clears nothing.
//
// 3. A tab that gets a 401 asks the door whether this browser is still signed in. Only when the door says no
//    does the tab leave. It goes to the guest IDE if the answer carries X-KG-Preview: 1, or to sign-in with
//    its way back otherwise. A serve with no door in front has no such answer, so
//    nothing happens there. A visitor's preview (preview.js) has no session to end: its 401s are the preview's own
//    refusals, so it never goes to the sign-in page by itself. A person whose two weeks ran out on a door that
//    shows a preview gets the preview at their next load, which takes this browser's storage over as a visitor's
//    (personstore.js VISITOR), so what they left here is gone when they sign in again.
//
// The door's root is OwnerLink.doorRoot(), which a gateway's prefix in front of the door is part of.
(function () {
  "use strict";
  const CHANNEL = "ks:signout";
  let LEAVING = false;      // on the way to the sign-in page or the door's root
  let LEFT = false;         // logged out here: the requests still in flight answer 401, which is no news
  let SIGNING_OUT = false;  // a log out's or a delete's request is out: it clears the browser before it leaves, so
                            // a session check must not take the page away first
  let TELLING = false;      // the delete's line says how it ended, and stays until the dialog closes, Back leaves
                            // the line, or TELL_MS pass: a session that ended meanwhile stops the page's writes but
                            // does not take the page away from it until then (endTelling)
  // How long the delete's line holds the page, the sign-in mark's own two minutes (frontdoor.py LOGIN_HTML): a
  // signed-out tab left with its dialog open then leaves at its next request, as any other one does.
  const TELL_MS = 120000;
  let tellTimer = null;
  /** The delete's line is no longer on screen, or has been for TELL_MS, so it no longer holds the page: a signed-out
   *  tab leaves at its next request, as any other one does (round seven: Back emptied the line and kept
   *  the hold, so the tab stayed without saying why). */
  function endTelling() {
    TELLING = false;
    clearTimeout(tellTimer);
  }
  // How long the log out and the door's "is this browser signed in?" may take. A door that takes a connection and
  // never answers would otherwise hold the button disabled, saying nothing, for as long as the gateway waits on it
  // (half an hour), while the person is still signed in. Past it the page says it could not log out.
  const ASK_MS = 10000;
  function inTime(ms = ASK_MS) {
    if (typeof AbortController === "undefined") return undefined;      // no signal for fetch to take either
    const limit = new AbortController();
    setTimeout(() => limit.abort(), ms);
    return limit.signal;
  }
  // How long a delete may take: the door answers once its erase pass has asked the serve to stop the person's serve
  // and remove their workspace, which took over 10 s on a loaded box. On a self-host studio that ask is the serve's
  // console call, whose own limit is 120 s (selfhost/kernelgod.py _console_call), so this waits a little longer.
  const DELETE_MS = 150000;
  // The word a delete asks the person to type, besides their password.
  const WORD = "delete";
  // The session storage key that tells the sign-in page how this tab's delete ended (frontdoor.py LOGIN_HTML reads it
  // once and removes it): "done", "later" when the door accepted it and finishes at a later pass, and "lost" when the
  // answer was lost, the door then said nobody is signed in here, and a log out's own answer cleared the browser.
  // The value is the word and the time it was written ("done:<ms>"), and the sign-in page
  // honours it for two minutes only, so a mark the sign-in page never read cannot speak up later.
  const GONE_KEY = "kg-account-deleted";
  // the browser's own setItem, which seal() replaces with one that writes nothing
  const RAW_SET_ITEM = typeof Storage !== "undefined" ? Storage.prototype.setItem : null;

  /** PURE: the sign-in page's address for a page at `pathname` + `rest` (its query and fragment) under the door
   *  at `root` + `doorPath`: the door sends the browser back to `next`, which is the door's own path. */
  function signInUrl(root, doorPath, pathname, rest) {
    const next = String(pathname).slice(String(doorPath).length) + (rest || "");
    return root + "/_kg/login" + (next && next !== "/" ? "?next=" + encodeURIComponent(next) : "");
  }

  /** PURE: whether a delete may be sent: a password, and the word typed (any case, spaces around it ignored). */
  function mayDelete(password, word) {
    return !!password && String(word || "").trim().toLowerCase() === WORD;
  }

  /** Refuse every later write to this browser's storage: the page's own leaving saves unbuilt edits, which
   *  would put them back after the browser was cleared, for the next person to find. */
  function stopWrites() {
    window.PersonStore?.dropGuestEdit?.();
    try { Storage.prototype.setItem = function () {}; } catch (e) { /* the clearing alone, then */ }
  }

  /** Drop what the page stored in this browser (Web Storage, IndexedDB and the Cache API's caches), and write
   *  nothing more. Resolves once the databases and caches are deleted, or after a second: a delete waits while a
   *  tab still holds its database open, and the browser's own clearing (the door's Clear-Site-Data) has done the
   *  same by then. The HTTP cache is the browser's alone: only the door's Clear-Site-Data clears it. */
  function seal() {
    stopWrites();
    for (const name of ["localStorage", "sessionStorage"]) {
      try { window[name].clear(); } catch (e) { /* no storage: nothing to drop */ }
    }
    let gone = Promise.resolve();
    try {
      if (window.indexedDB && indexedDB.deleteDatabase) {
        // never a refusal: a browser that will not delete (no storage) must not keep the page from leaving
        const drop = (name) => new Promise((done) => {
          try {
            const req = indexedDB.deleteDatabase(name);
            req.onsuccess = req.onerror = () => done();
          } catch (e) { done(); }
        });
        // the page's own databases by name, also in a browser that cannot list them, then whatever it lists
        const own = (window.PersonStore && PersonStore.DATABASES) || ["kscope-kbox", "ks-filewatch"];
        const rest = !indexedDB.databases ? Promise.resolve()
          : indexedDB.databases().then((dbs) => Promise.all(
              dbs.map((d) => (d.name && !own.includes(d.name) ? drop(d.name) : null))), () => {});
        gone = Promise.all([...own.map(drop), rest]);
      }
    } catch (e) { /* none */ }
    try {
      if (window.caches && caches.keys) {
        const cached = caches.keys().then((keys) => Promise.all(keys.map((k) => caches.delete(k))), () => {});
        gone = Promise.all([gone, cached]);
      }
    } catch (e) { /* no Cache API */ }
    return Promise.race([gone, new Promise((done) => setTimeout(done, 1000))]);
  }

  function toSignIn(back) {
    if (LEAVING) return;
    LEAVING = true;
    const root = OwnerLink.doorRoot();
    location.replace(back ? signInUrl(root, OwnerLink.doorPath(location.pathname), location.pathname,
                                      location.search + location.hash)
                          : root + "/_kg/login");
  }

  function toGuest(welcome = false) {
    if (LEAVING) return;
    LEAVING = true;
    location.replace(OwnerLink.doorRoot() + (welcome ? "/#welcome" : "/"));
  }

  /** Tell this door's other tabs and clear the browser. Only a permanent account's delete leaves a mark for
   *  the sign-in page. */
  async function leave(gone, returnToWelcome = false) {
    LEFT = true;
    // this door's tabs only: another door on the same host, under another prefix, shares the channel
    try { new BroadcastChannel(CHANNEL).postMessage(OwnerLink.doorRoot()); } catch (e) { /* they leave at their next request */ }
    await seal();
    if (!gone) return toGuest(returnToWelcome);
    // After a delete, the one key the sign-in page reads once and removes (frontdoor.py LOGIN_HTML): a link cannot
    // set it, so only this tab's own delete makes that page say the account is deleted. Written with the setItem
    // seal() stopped, after the clearing, and in this tab's session storage alone.
    try { RAW_SET_ITEM.call(sessionStorage, GONE_KEY, gone + ":" + Date.now()); }
    catch (e) { /* the page just signs in */ }
    toSignIn(false);
  }

  /** PURE: whether a reply's status (and a gateway's note of its backend's) says this browser has no session. */
  function noSession(status, backendStatus) {
    return status === 401 || (status === 403 && backendStatus === "401");
  }

  /** The header with the pairing value of a sign-up claim this browser holds, which the join page keeps in this
   *  origin's localStorage (frontdoor.py CLAIM_PAIR_HEADER), or none. Beside it the log out ends that claim too:
   *  without it the door ends a claim only while no sign-up has bound it. */
  function claimPair() {
    try {
      const v = localStorage.getItem("kg-signup-pair");
      return v ? { "X-KG-Claim-Pair": v } : {};
    } catch (e) { return {}; }   // no storage: no value
  }

  async function logOut(btn, said) {
    btn.disabled = true;
    SIGNING_OUT = true;
    said.textContent = "";
    // Use the action the person pressed, even if the account state changes while the door answers.
    const deleteTemporary = SAID_DELETES;
    let ok = false, why = "";
    try {
      // Only the door's own yes to this request counts (round six: a proxy's 200 page or a replayed
      // yes sent every tab away and cleared the drafts while the session lived on). Nor does the door's answer to
      // "is this browser signed in?": it carries no nonce, so a replayed "nobody" did the same (round
      // seven). Any other answer may or may not have reached the door, so the page clears nothing and says so.
      const { j, cleared } = await doorLogout(deleteTemporary);
      ok = cleared;
      if (!ok) why = typeof j.error === "string" ? j.error : "";
    } catch (e) {
      ok = false;
      // the door may have logged this browser out and only its answer was late, so this says no more than it knows
      if (e && e.name === "AbortError") why = "The studio did not answer in time, so you may still be signed in. Try again.";
    }
    if (!ok) {
      SIGNING_OUT = false;
      btn.disabled = false;
      said.textContent = why || "Could not confirm log out. You may still be signed in. Check the connection and try again.";
      return;
    }
    await leave("", deleteTemporary);
  }

  /** The person this page was served for (the serve's <html data-kg-person>), or "" on a page stamped for nobody.
   *  A delete and a log out name them, because a tab left open after another person signed in in this browser
   *  would otherwise delete or log out that person (frontdoor.py Door._erase_own and Door._logout answer 409). */
  function pagePerson() {
    return document.documentElement.getAttribute("data-kg-person") || "";
  }

  /** After an answer that was lost, once the door said nobody is signed in here: a log out's answer, which expires
   *  the cookies and tells the browser to clear what the site stored and cached, as a delete's own answer would
   *  have. It names this page's person like the Log out, because someone else may have signed in here since the
   *  door's word: the door then answers 409, marked as its own, and ends nothing. "cleared" only for the door's own
   *  yes to this request (doorLogout; it gives that yes for a session that already ended too), "someone else" for
   *  its 409, and "" for anything else, such as no answer, a proxy's page or a replayed yes, which shows nothing
   *  either way. */
  async function clearedByDoor() {
    try {
      const { r, j, cleared } = await doorLogout();
      if (cleared) return "cleared";
      return r.status === 409 && j.refused === "logout" ? "someone else" : "";
    } catch (e) { return ""; }
  }

  /** A fresh random value for one log out, 16 bytes as hex (frontdoor.py LOGOUT_NONCE), which the door's yes
   *  echoes. */
  function newNonce() {
    const b = new Uint8Array(16);
    if (typeof crypto !== "undefined" && crypto.getRandomValues) crypto.getRandomValues(b);
    else for (let i = 0; i < b.length; i++) b[i] = Math.floor(Math.random() * 256);
    return Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("");
  }

  /** The door's log out, naming this page's person and a fresh nonce, with the pairing value of a sign-up claim this
   *  browser holds (claimPair): {r, j: its JSON object or {}, cleared}. With `deleteTemporary` it asks the door to
   *  delete a temporary account as it logs it out, which the Log out dialog sends only once its words said so; a log
   *  out that does not ask leaves the account to the door's sweep at its time (frontdoor.py Door._logout).
   *  `cleared` only for the door's own yes to this very request: marked "cleared" (a fetch cannot count on showing
   *  the Clear-Site-Data header) and echoing this nonce, so a recorded yes to an earlier log out, replayed by a
   *  proxy or a cache, is never one. No cache and no redirect, so the answer is the door's to this request. Throws
   *  as fetch does when there is no answer. */
  async function doorLogout(deleteTemporary = false) {
    const nonce = newNonce();
    const r = await RAW_FETCH.call(window, OwnerLink.doorRoot() + "/_kg/logout", {
      method: "POST", credentials: "same-origin", cache: "no-store", redirect: "error",
      headers: Object.assign({ "Content-Type": "application/json" }, claimPair()),
      body: JSON.stringify(Object.assign({ person: pagePerson(), nonce }, deleteTemporary ? { delete: true } : {})),
      signal: inTime() });
    let j = null;
    try { j = await r.json(); } catch (e) { j = null; }
    if (!j || typeof j !== "object") j = {};      // a proxy may send null, a number or no JSON at all
    return { r, j, cleared: r.ok && !r.redirected && j.ok === true && j.cleared === true && j.nonce === nonce };
  }

  /** Bring `el`, a line under the dialog's buttons, into the dialog's view, which scrolls when it is taller than the
   *  window. */
  function seen(el) {
    try { el.scrollIntoView({ block: "nearest" }); } catch (e) { /* an old browser: the person scrolls */ }
  }

  // What the delete says when its answer shows nothing either way (frontdoor.py ACCOUNT_HTML says the same). The
  // account box reads the door's account state each time it opens, so it names whoever is signed in here now.
  const WHO_HERE = "Open the account button (the person icon in the top bar) to see who is signed in here.";
  const UNCLEAR = "The studio's answer did not say what happened, so your account may or may not be deleted. " +
    WHO_HERE;
  const UNCLEARED = "The studio's answer did not say what happened, so your account may or may not be deleted, and " +
    "the studio did not confirm that this browser was cleared. " + WHO_HERE;
  const SOMEONE_ELSE = "Someone else is signed in in this browser now, so this page cannot tell whether your account " +
    "was deleted.";

  /** The delete: the account page's own erase request, with the password typed here. Nothing is sent unless both
   *  the password and the word are given. On the door's yes the browser is cleared and goes to the sign-in page,
   *  which says the account is deleted. On the door's own refusal the page stays, says why, and the person is still
   *  here. An answer that is neither is settled by the door's word on whether anyone is still signed in here. */
  async function deleteAll() {
    const btn = $("ksLogoutDelGo"), password = $("ksLogoutPw"), word = $("ksLogoutWord");
    const said = $("ksLogoutDelSaid"), wait = $("ksLogoutDelWait");
    if (!mayDelete(password.value, word.value) || SIGNING_OUT) return;
    btn.disabled = true;
    SIGNING_OUT = true;
    said.textContent = "";
    if (window.KElapsed) KElapsed.show(wait, "Deleting everything of yours…", true, performance.now());
    // the step is taller than a short window, and the dialog scrolls: the line under the buttons comes into view
    seen(wait);
    let r = null, j = {};
    const nonce = newNonce();
    try {
      // referrerPolicy keeps the Origin in any mode: under a no-referrer policy a browser that follows the Fetch spec
      // sends Origin: null on a POST outside cors mode, which the door's same-origin rule refuses (frontdoor.py
      // JOIN_HTML says the same)
      r = await fetch(OwnerLink.doorRoot() + "/_kg/account", {
        method: "POST", credentials: "same-origin", referrerPolicy: "same-origin", cache: "no-store",
        redirect: "error", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ erase: "delete", password: password.value, person: pagePerson(), nonce }),
        signal: inTime(DELETE_MS) });
      try { j = await r.json(); } catch (e) { j = {}; }
      if (!j || typeof j !== "object") j = {};       // a proxy may send null, a number or no JSON at all
    } catch (e) { r = null; }
    // Only the door's own yes to this very request, echoing its nonce (frontdoor.py Door._erase_own), so a recorded
    // yes to an earlier delete that a proxy or a cache replays is read as a lost answer (round seven)
    if (r && r.ok && !r.redirected && j.ok === true && j.erase === "delete" && j.nonce === nonce) {
      await leave(j.done ? "done" : "later");
      return;
    }
    // The door marks its own refusal ("refused": "erase", with the reason in its words: a wrong password, its
    // limits), and nothing was deleted after one. Anything else (no answer, a proxy's 502 or 504 with or without a
    // JSON error, the door's 401 for a session that already ended) says nothing either way, so the door's word on
    // whether anyone is still signed in here decides: a delete signs its person out everywhere at once. That shows
    // the sign-out, not the delete, so the sign-in page says only that it may have gone through.
    // Only the clearing log out's own yes shows the browser was cleared. Its 409 says someone else signed in here
    // since the door's word, and any other answer shows nothing: either way nothing is cleared, no tab is told to
    // leave, and the page claims nothing about this browser.
    let told = r && j.refused === "erase" && typeof j.error === "string" && j.error ? j.error : "";
    if (!told) {
      told = UNCLEAR;
      const k = await askDoor();
      // a suspended person's cookie (frontdoor.py Door._login): the door erases nothing of theirs, so the page says why
      if (k && k.code === "suspended" && typeof k.error === "string") told = k.error;
      else if (k && k.signed_in === false) {
        const cleared = await clearedByDoor();
        if (cleared === "cleared") { await leave("lost"); return; }
        told = cleared === "someone else" ? SOMEONE_ELSE : UNCLEARED;
      }
    }
    if (window.KElapsed) KElapsed.show(wait, "", false);
    SIGNING_OUT = false;
    password.value = "";
    btn.disabled = !mayDelete(password.value, word.value);
    said.textContent = told;
    TELLING = true;
    clearTimeout(tellTimer);
    tellTimer = setTimeout(endTelling, TELL_MS);
    seen(said);
  }

  /** A 401 from this site: leave when the door says this browser is signed in as nobody. The tab writes nothing
   *  more on its way out: if the session was logged out in another tab, the browser was cleared since, and this
   *  tab's unbuilt edits must not go back into it. A guest shell takes over storage on arrival (personstore.js).
   *  On a private door the same person can sign in again and keep their edits. */
  let ASKING = false;
  async function sessionEnded() {
    if (ASKING || LEAVING || LEFT || SIGNING_OUT) return;
    ASKING = true;
    // not over a log out, which leaves itself once it has cleared the browser, nor while the delete's line is
    // shown (round five: its sentence went with the page at the next request)
    const state = await askDoor();
    ASKING = false;
    if (!state || state.signed_in !== false || LEAVING || LEFT || SIGNING_OUT) return;
    stopWrites();
    if (TELLING) return;
    if (state.publicPreview) return toGuest();
    toSignIn(true);
  }

  /** The door's own answer to "is this browser signed in?" ({signed_in}), or null when it cannot be asked. No cache
   *  and no redirect, so the answer is the door's to this request. It names no request, so a replayed one would
   *  read as this one's: its callers only choose words or navigate by it, and never clear the
   *  browser or say it is cleared on it (round seven). */
  async function askDoor() {
    try {
      const r = await RAW_FETCH.call(window, OwnerLink.doorRoot() + "/_kg/login?signed-in",
                                     { credentials: "same-origin", cache: "no-store", redirect: "error",
                                       headers: claimPair(), signal: inTime() });
      if (!r.ok || r.redirected) return null;
      const j = await r.json();
      if (j && j.signed_in === false) j.publicPreview = r.headers.get("X-KG-Preview") === "1";
      return j;
    } catch (e) { return null; }   // no door, no network, or a redirect
  }

  /** Whether this page is a visitor's preview, by its shell's mark alone, which every preview shell carries
   *  (preview_build.py stamp_shell) and no person's does. Not by the status's sign (panes_base.js preview): a
   *  person's tab whose session ran out on a door with a preview reads the preview's status, and must still
   *  leave at its next 401. */
  function inPreview() {
    try { return document.documentElement.getAttribute("data-kg-preview") === "1"; } catch (e) { return false; }
  }

  // ---- the top bar's account button, and the Log out dialog -------------------------------------------------------
  const $ = (id) => document.getElementById(id);
  // Shown once the door answers that this browser is signed in. Asked only on a studio with people (the status's
  // workspace says "personal" for a person and holds `people` for the owner), so a page with no door asks nothing.
  let SHOWN = false, ASKED = false;
  // the name on the account button: "unread" until the door's account answer is read, so a lost answer is asked again at
  // the next status read; "read" once it was, even when it named nobody (a person with no login yet)
  let WHO = "unread";
  // whether the account the top bar last read is temporary, so the log out dialog warns from its first paint
  let TEMPORARY = false;
  let SAID_DELETES = false;     // whether the Log out button now reads "Log out and delete it" (sayDeletes)
  async function showAccount() {
    if (SHOWN && WHO === "unread" && $("ksAcct") && !$("ksAcct").hidden) return showWho();
    if (SHOWN || ASKED || !$("ksAcct")) return;
    ASKED = true;
    const j = await askDoor();
    ASKED = false;
    if (!j) return;                                  // not asked this time: the next status read asks again
    SHOWN = true;
    if (j.signed_in !== true) return;
    $("ksAcct").hidden = false;
    // the header fits its words to its room at a resize (chrome.js sizeHeader), and these came after the first fit
    window.dispatchEvent(new Event("resize"));
    showWho();
  }

  // What the top bar names a temporary account (frontdoor.py Door._temporary), which has no username, and its tip.
  const TEMPORARY_NAME = "Temporary account";
  const TEMPORARY_TIP = "A temporary account: it is deleted with everything in it 1 hour after your last action, " +
    "or 2 hours while a tab of it stays open, unless you keep it with a username and a password here. Public share " +
    "links you made stay open until each expires, 7 days after you made it, unless you delete your account yourself.";

  // An open tab of a temporary account tells the door every `every` seconds, the account state's presence_s, that it
  // is open, visible or hidden, so the account goes 2 hours after its last action rather than 1 (frontdoor.py
  // Door._presence). It names the person the page was served for, so a tab left from an account this browser has
  // since left keeps nobody else's alive. The ping is no action and never reaches the serve. A 401 is read as any
  // other (sessionEnded), so a hidden tab whose account was deleted leaves too. A 409 says the
  // account here is no longer this tab's temporary one, a 403 that the door refuses this page's ping, and a 404 that
  // the door takes no ping (one rolled back to before it, which would count each ping as an action), and the tab stops
  // at any of them.
  let PRESENCE = null;
  function keepPresence(every) {
    if (!(every > 0)) { clearInterval(PRESENCE); PRESENCE = null; return; }
    if (PRESENCE) return;
    PRESENCE = setInterval(() => {
      // referrerPolicy keeps the Origin in any mode: under a no-referrer policy a POST outside cors mode carries
      // Origin: null, which the door refuses (deleteAll)
      RAW_FETCH.call(window, OwnerLink.doorRoot() + "/_kg/presence",
                     { method: "POST", headers: { "Content-Type": "application/json" }, credentials: "same-origin",
                       referrerPolicy: "same-origin", cache: "no-store", signal: inTime(),
                       body: JSON.stringify({ person: pagePerson() }) })
        .then((r) => {
          if (noSession(r.status, r.headers.get("X-Gw-Backend-Status")) && !inPreview()) sessionEnded();
          else if (r.status === 409 || r.status === 403 || r.status === 404) keepPresence(0);
        }, () => {});
    }, every * 1000);
  }

  /** The door's account state for this browser (GET /_kg/account?state): { status, st }, st the answer for a good
   *  one and null for any other, status the answer's (0 when none came, or it was no JSON). */
  async function readAccount() {
    try {
      const r = await RAW_FETCH.call(window, OwnerLink.doorRoot() + "/_kg/account?state",
                                     { headers: { Accept: "application/json" }, credentials: "same-origin",
                                       cache: "no-store", signal: inTime() });
      return { status: r.status, st: r.ok ? await r.json() : null };
    } catch (e) { return { status: 0, st: null }; }
  }

  // whether the page has read the account's state once (showWho or presenceWhileHidden), and so knows whether to ping
  let ACCOUNT_READ = false, PRESENCE_ASKING = false, PRESENCE_AGAIN = 0;
  // A hidden tab whose read of the account failed asks again this often: the door's ping interval
  // (door_temporary.PRESENCE_EVERY_S), which it has not read yet, so it never asks faster than it would ping. This is
  // a copy, needed only until the first read succeeds: door_temporary.py is the one source of the interval, and every
  // ping takes it from the account state's presence_s.
  const PRESENCE_ASK_AGAIN_MS = 60000;

  /** The ping of a hidden tab whose account the page has not read: such a tab may read no status until it is shown,
   *  and so ask nothing of the door through showAccount, so it asks for the account here,
   *  at its load or when it is hidden. After a lost answer, a 429 or a 5xx it asks again every minute while it stays
   *  hidden, until a read succeeds; any other answer (a 401, 403, 404 or 409) stops it for good, as it stops the
   *  ping. A tab in view reads it at its
   *  status reads (showWho). Only a person's page asks (the serve stamps its shell with the person, pagePerson),
   *  never a visitor's preview. */
  async function presenceWhileHidden() {
    if (ACCOUNT_READ || PRESENCE || PRESENCE_ASKING || document.visibilityState !== "hidden" || !pagePerson()
        || inPreview()) return;
    PRESENCE_ASKING = true;
    const { status, st } = await readAccount();
    PRESENCE_ASKING = false;
    if (st) {
      ACCOUNT_READ = true;
      if (st.temporary === true && !st.username) keepPresence(st.presence_s);
      return;
    }
    // Only a lost answer, a gateway's 429 (too many requests from this address) or a 5xx is asked again. Any other
    // answer says the door will not tell this tab, and asking again changes nothing, so the tab stops there, as its
    // ping does.
    if (status !== 0 && status !== 429 && status < 500) return;
    clearTimeout(PRESENCE_AGAIN);
    PRESENCE_AGAIN = setTimeout(presenceWhileHidden, PRESENCE_ASK_AGAIN_MS);
  }

  /** PURE: the name a browser is signed in as, from the door's account state `st` (or null): the login's username,
   *  "owner" for the owner who has set none, TEMPORARY_NAME for a temporary account, and "" for a person who has no
   *  login yet or an unread state. */
  function whoName(st) {
    if (!st || typeof st !== "object") return "";
    if (typeof st.username === "string" && st.username) return st.username;
    if (st.temporary === true) return TEMPORARY_NAME;
    return st.who === "owner" ? "owner" : "";
  }

  /** The signed-in name on the account button (index.html #ksWho), from the account page's own answer (GET
   *  /_kg/account?state), so the page says who it is signed in as on a desktop; a phone shows the
   *  icon alone, and the button's tip and label keep the name. The account box (account.js) calls it again after it
   *  set a login, since the name changes then. */
  async function showWho() {
    WHO = "asking";
    const { st } = await readAccount();
    WHO = st ? "read" : "unread";
    if (st) {
      ACCOUNT_READ = true;
      TEMPORARY = st.temporary === true && !st.username;
      keepPresence(TEMPORARY ? st.presence_s : 0);
      // The header's Welcome button follows this account state (welcome.js).
      document.dispatchEvent(new CustomEvent("kscope:account", { detail: st }));
    }
    const name = whoName(st), who = $("ksWho"), btn = $("ksAcctBtn");
    if (!name || !who) return;
    who.textContent = name;
    who.hidden = false;
    if (btn) {
      btn.title = TEMPORARY ? TEMPORARY_TIP : "Your account: signed in as " + name;
      btn.setAttribute("aria-label", "Your account, signed in as " + name);
    }
    window.dispatchEvent(new Event("resize"));
  }

  // "3 days" or "36 hours", and the upkeep's sentence, in the words of the workspace item and the Welcome
  // (wsdata.js), which this page loads
  const wsWords = () => (typeof KWsData !== "undefined" ? KWsData : require("./wsdata.js"));

  /** PURE: the log out step's two sentences after its first, from the door's account state `st` (or null) and the
   *  status's workspace `ws` (or null): what stays, and how this person comes back. Each says only what is known. A
   *  person's runs are not kept for the workspace's whole lifetime while the upkeep deletes them sooner. */
  function staysAndReturn(st, ws) {
    if (st && st.temporary === true)
      return ["", "This is a temporary account, so logging out deletes it and everything in it for good. To keep " +
                  "it, set a username and a password on Your account first."];
    const ttl = ws && ws.policy === "personal" && ws.ttl_hours > 0 ? ws.ttl_hours : 0;
    const upkeep = ttl ? wsWords().upkeepText(ws.results_hours) : "";
    const what = upkeep ? "kernels and files" : "kernels, runs and files";
    const keep = ttl ? "The studio keeps your " + what + " for " + wsWords().hoursText(ttl) + " after your last action." +
                       (upkeep ? " " + upkeep : "")
      : ws && ws.policy === "shared" ? "The studio's kernels, runs and files stay." : "";
    const back = !st ? ""
      : st.who === "owner" ? "You log in again as the studio's owner."
      : st.username ? "You log in again with your username and password."
      : st.who === "person" ? "You have no username and password, so once you log out nothing signs you in to this " +
                              "workspace again. Set them on Your account first if you want to come back."
      : "";
    return [keep, back];
  }

  const DIALOG = `
<div class="ks-wn-head"><h2 id="ksLogoutTitle">Log out</h2><button type="button" class="ks-wn-x" aria-label="Close">×</button></div>
<div class="ks-lo-body" id="ksLogoutAsk">
  <p>This ends your sign-in in this browser and clears what the page stored here.
    <span id="ksLogoutKeep"></span> <span id="ksLogoutReturn"></span></p>
  <div class="ks-lo-row"><button type="button" class="ks-lo-go" id="ksLogoutGo">Log out</button><button type="button"
    class="ks-lo-plain" id="ksLogoutCancel">Cancel</button></div>
  <p class="ks-lo-said" id="ksLogoutSaid" role="status"></p>
  <div class="ks-lo-erase" id="ksLogoutErase" hidden><button type="button" class="ks-lo-danger" id="ksLogoutDel">${
    /* not a wait: an action label for a second step. */ "Log out and delete everything of mine…"}</button></div>
  <p class="ks-lo-note" id="ksLogoutNoLogin" hidden>To delete everything of yours, first set a username and a password
    on <a id="ksLogoutAcct" href="#" target="_blank" rel="noopener">Your account</a>.</p>
</div>
<form class="ks-lo-body" id="ksLogoutDelete" hidden>
  <p><b>This deletes:</b></p>
  <ul>
    <li>your account, with its username and password, and the username is free for anyone to take;</li>
    <li>every kernel, version, run, build and file in your workspace, and the settings you keep on the studio;</li>
    <li>any agent token made for you, so no agent reaches the studio as you;</li>
    <li>what the page stored in this browser.</li>
  </ul>
  <p>You are logged out in every browser at once. <b>You cannot undo this</b>; only the studio's owner can bring your
    account back, as below. What the page stored in your other browsers stays in them until they are cleared.</p>
  <p>For a while, the studio still holds:</p>
  <ul>
    <li>copies of its account records, which hold your username and a hash of your password, for about 49 hours
      while the studio runs, and longer while it is stopped. If the studio's owner restores one of those copies,
      your account and your login come back with it;</li>
    <li>log lines that name you by a number, never by your username, for 15 days at most while the studio runs, and
      longer while it is stopped;</li>
    <li>where the studio keeps backups of its settings, an agent token of yours, revoked so it opens nothing, for 14
      days at most while the studio runs, and longer while it is stopped.</li>
  </ul>
  <p>Copies that the studio's owner makes by hand may still hold your account and your files until the owner removes
    them.</p>
  <label class="ks-lo-field"><span>Your password</span><input id="ksLogoutPw" type="password" autocomplete="current-password"
    maxlength="1024" data-not-setting="the password a delete asks for"></label>
  <label class="ks-lo-field"><span>Type <b>${WORD}</b> to confirm</span><input id="ksLogoutWord" type="text" autocomplete="off"
    autocapitalize="none" spellcheck="false" maxlength="32" data-not-setting="the word a delete asks for"></label>
  <div class="ks-lo-row"><button type="button" class="ks-lo-danger ks-lo-final" id="ksLogoutDelGo" disabled>Delete
    everything and log out</button><button type="button" class="ks-lo-plain" id="ksLogoutBack">Back</button></div>
  <p class="ks-lo-said" id="ksLogoutDelWait" role="status"></p>
  <p class="ks-lo-err" id="ksLogoutDelSaid" role="alert"></p>
</form>`;

  let dlg = null, OPENED_AT = 0;
  function build() {
    dlg = document.createElement("dialog");
    dlg.id = "ksLogout";
    dlg.className = "ks-wn ks-logout";
    dlg.setAttribute("aria-labelledby", "ksLogoutTitle");
    dlg.innerHTML = DIALOG;
    document.body.appendChild(dlg);
    const close = () => { if (!SIGNING_OUT) dlg.close(); };
    dlg.querySelector(".ks-wn-x").onclick = close;
    $("ksLogoutCancel").onclick = close;
    // Escape and a click on the backdrop close it, but never while a request is out. Chromium lets a page refuse
    // Escape only once per user activation, so a second Escape closes it anyway: then it opens again at once, so
    // the request's outcome is said where the person sees it.
    dlg.addEventListener("cancel", (e) => { if (SIGNING_OUT) e.preventDefault(); });
    // Once the dialog closes, the tab can leave at its next request if the session ended meanwhile.
    dlg.addEventListener("close", () => { if (SIGNING_OUT && !LEAVING) dlg.showModal(); else endTelling(); });
    // the second click of a double click on the account box's Log out lands on the backdrop: not a close
    dlg.addEventListener("click", (e) => { if (e.target === dlg && performance.now() - OPENED_AT > 500) close(); });
    $("ksLogoutGo").onclick = () => logOut($("ksLogoutGo"), $("ksLogoutSaid"));
    $("ksLogoutDel").onclick = () => { if (!SIGNING_OUT) step("delete"); };
    // Back empties the delete's line, so it ends the hold the line had on the page too (endTelling)
    $("ksLogoutBack").onclick = () => { if (!SIGNING_OUT) { endTelling(); step("ask"); } };
    const pw = $("ksLogoutPw"), word = $("ksLogoutWord"), go = $("ksLogoutDelGo");
    const ready = () => { if (!SIGNING_OUT) go.disabled = !mayDelete(pw.value, word.value); };
    pw.addEventListener("input", ready);
    word.addEventListener("input", ready);
    // only the final button deletes: Enter in a field submits the form, which does nothing, so a person who
    // pressed Enter after typing the word still has to choose the button
    go.onclick = () => deleteAll();
    $("ksLogoutDelete").onsubmit = (e) => e.preventDefault();
  }

  /** The dialog's first step ("ask": Log out, or the way to the delete) or its second ("delete"). */
  function step(which) {
    const del = which === "delete";
    $("ksLogoutTitle").textContent = del ? "Log out and delete everything of mine" : "Log out";
    $("ksLogoutAsk").hidden = del;
    $("ksLogoutDelete").hidden = !del;
    $("ksLogoutPw").value = $("ksLogoutWord").value = "";
    $("ksLogoutDelGo").disabled = true;
    $("ksLogoutDelSaid").textContent = $("ksLogoutSaid").textContent = "";
    (del ? $("ksLogoutPw") : $("ksLogoutGo")).focus();
  }

  // the workspace the status last described (wsdata.js): how long an unused one is kept
  const shownWorkspace = () => (window.KWsData ? KWsData.workspace() : null) || null;

  /** Open the dialog at its first step, or with `which` "delete" at the delete step (the account box's Delete my
   *  account) once the door's account state offers it. The delete is offered once the door says this person may erase
   *  their own data, as the account page asks (the owner keeps their account, and a door that cannot erase offers
   *  none); asked for where it is not, the dialog stays at its first step, which says why. */
  let OPENINGS = 0;
  async function open(which) {
    const opening = ++OPENINGS;
    if (window.KChrome && KChrome.closeAll) KChrome.closeAll(false);
    if (!dlg) build();
    $("ksLogoutErase").hidden = $("ksLogoutNoLogin").hidden = true;
    $("ksLogoutAcct").href = OwnerLink.doorRoot() + "/_kg/account";
    [$("ksLogoutKeep").textContent, $("ksLogoutReturn").textContent] =
      staysAndReturn(TEMPORARY ? { temporary: true } : null, shownWorkspace());
    sayDeletes(TEMPORARY);
    if (!dlg.open) { OPENED_AT = performance.now(); dlg.showModal(); }
    step("ask");
    let st = null;
    try {
      const r = await fetch(OwnerLink.doorRoot() + "/_kg/account?state",
                            { headers: { Accept: "application/json" }, cache: "no-store", signal: inTime() });
      st = r.ok ? await r.json() : null;
    } catch (e) { st = null; }
    [$("ksLogoutKeep").textContent, $("ksLogoutReturn").textContent] =
      staysAndReturn(st || (TEMPORARY ? { temporary: true } : null), shownWorkspace());
    const may = !!st && st.who === "person" && Array.isArray(st.erase) && st.erase.includes("delete");
    const temporary = st ? st.temporary === true && !st.username : TEMPORARY;
    if (st) TEMPORARY = temporary;
    $("ksLogoutErase").hidden = !(may && st.username);
    $("ksLogoutNoLogin").hidden = !(may && !st.username && !temporary);   // a temporary one's log out deletes it
    sayDeletes(temporary);
    // only for the latest opening, while the dialog still shows its first step: a Delete closed and followed by a Log
    // out, or a person who moved on in the meantime, keeps where they are
    if (which === "delete" && opening === OPENINGS && may && st.username && dlg.open && !$("ksLogoutAsk").hidden
        && !SIGNING_OUT) step("delete");
  }

  /** The Log out button's words, and whether its press asks the door to delete the account (logOut). */
  function sayDeletes(deletes) {
    $("ksLogoutGo").textContent = deletes ? "Log out and delete it" : "Log out";
    $("ksLogoutGo").classList.toggle("ks-lo-leave", deletes);      // faintly red (chrome_dialogs.css)
    SAID_DELETES = deletes;
  }

  // open, showWho, pagePerson and newNonce for the account box (account.js)
  const API = { signInUrl, noSession, mayDelete, logOut, staysAndReturn, whoName, open, showWho, pagePerson, newNonce,
                busy: () => SIGNING_OUT || TELLING };
  let RAW_FETCH = null;
  if (typeof window !== "undefined" && typeof document !== "undefined") {
    const watchReply = (p) => {
      p.then((r) => {
        // a gateway that knows the browser by its own login passes the door's 401 on as a 403 that names it
        if (noSession(r.status, r.headers.get("X-Gw-Backend-Status")) && r.url.startsWith(location.origin + "/")
            && !inPreview())
          sessionEnded();
      }, () => {});
      return p;
    };
    if (window.KNet && typeof window.KNet.use === "function") {
      window.KNet.use("signout", (next, input, init) => watchReply(next(input, init)));
      RAW_FETCH = window.KNet.below("signout");
    } else {
      RAW_FETCH = window.fetch;
      window.fetch = function () {
        return watchReply(RAW_FETCH.apply(this, arguments));
      };
    }
    try {
      // another tab of this door logged out. A browser also hands this tab's own message (leave) to this listener,
      // at any moment, so a tab that is leaving ignores it: clearing again could wipe the mark leave() just wrote.
      new BroadcastChannel(CHANNEL).onmessage = (e) => {
        if (e.data !== OwnerLink.doorRoot() || LEFT) return;
        LEFT = true;
        seal().then(() => toGuest());
      };
    } catch (e) { /* this tab leaves at its next request */ }
    // wsdata.js tells each status it paints; a studio with people is one a door is in front of
    if (document.addEventListener) {
      document.addEventListener("kscope:workspace", (e) => {
        const w = e.detail;
        if (w && typeof w === "object" && (w.policy === "personal" || w.people)) showAccount();
      });
      // back in this tab, perhaps from the account page's tab where a login was set or the owner's renamed: the
      // name on the account button is read again
      document.addEventListener("visibilitychange", () => {
        if (document.visibilityState === "visible" && SHOWN && WHO !== "asking" && $("ksAcct")
            && !$("ksAcct").hidden) showWho();
        presenceWhileHidden();
      });
    }
    presenceWhileHidden();
    // a delete's mark is for the sign-in page that follows at once: a studio page in this tab means it was never read
    try { sessionStorage.removeItem(GONE_KEY); } catch (e) { /* no storage, so no mark */ }
    window.SignOut = API;
  }
  if (typeof module === "object" && module.exports) module.exports = API;
})();
