// THE ACCOUNT BOX. Behind the front door (studio/cloud/frontdoor.py) the top bar has one account
// button, the person icon and the name this browser is signed in as (index.html #ksAcct, signout.js showWho). It
// opens this box under it, as the GPU and reference chips open theirs. The box holds, for whoever the door says is
// signed in here (GET /_kg/account?state):
//   * who is signed in, and for a temporary account when it goes;
//   * the workspace's storage, in the storage item's words (wsdata.js), which the top bar then no longer shows, with
//     Breakdown, which opens the storage item's own popover in this box's place;
//   * what the door's account page (/_kg/account, frontdoor.py ACCOUNT_HTML) offers, through that page's own
//     requests: setting a username and a password (keeping a temporary account with them), the owner's change of
//     theirs (with the password it replaces), a person's invites, and Reset my data;
//   * Delete my account and Log out, which open signout.js's dialog, unchanged;
//   * a plain link to the account page.
// It sends only the account page's requests, as JSON from this same-origin page, so the door's same-origin rule, its
// password check, its limits and its refusals all apply as they do there, and no door code knows the box exists. Each
// request that acts on the account names the person this page was served for: a tab left open after someone else
// signed in in this browser sends their cookie, and the door refuses a login set, an invite or an erase whose person is
// not the cookie's before it does anything (Door._account, Door._erase_own). A reset also sends a fresh nonce, as
// the account page's does, and counts as done only on the door's yes that echoes it.
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const root = () => OwnerLink.doorRoot();
  // the account page's wait for its reads (frontdoor.py ACCOUNT_HTML soon). A reset deletes the person's files before
  // the door answers, which signout.js's delete waits up to 150 s for (DELETE_MS), and a login set hashes a password;
  // the account page waits for neither without end, so the box waits long for both
  const inTime = (ms = 15000) => (window.AbortSignal && AbortSignal.timeout ? AbortSignal.timeout(ms) : undefined);
  const RESET_MS = 150000, LOGIN_MS = 60000;

  // The account page's words (frontdoor.py ACCOUNT_HTML), so the two say the same
  const TEMP_SAY = "This is a temporary account. It is deleted with everything in it 1 hour after your last action, " +
    "or 2 hours while a tab of it stays open.";
  const LOGIN_HINT = "A username is 3 to 32 letters, digits, - or _. There is no email and no way to recover a lost " +
    "password.";
  const PROOF_TIP = "Your first login asks for proof that you are the owner, which no page's script holds: run " +
    "uv run deploy.py open on the studio's machine and paste the new link it prints, or paste the owner token.";
  const RESET_SAY = "Every kernel, version, run and file of yours is deleted. Your username and password stay. You " +
    "cannot undo this.";
  const NO_ANSWER = "The studio did not answer. Try again in a minute.";
  const NOBODY = "The studio has no account to show for this browser now. Reload the page to log in.";
  const KEEP_WORDS = "Make my account permanent";
  const UNCLEAR_RESET = "The studio's answer did not say what happened, so your data may or may not be deleted. " +
    "Reload the page to see whether your kernels and files are still there.";

  const BOX = `
<div class="acct-head"><b id="ksAcctName"></b><span id="ksAcctRole"></span></div>
<p class="acct-say" id="ksAcctSay"></p>
<div class="acct-sec acct-store" id="ksAcctStore" hidden><span class="acct-k">Storage</span><span id="ksAcctStoreFace"
  ></span><button type="button" class="ks-lo-plain acct-sm" id="ksAcctStoreBtn" aria-haspopup="dialog"
  aria-controls="wsPop">Breakdown</button></div>
<div class="acct-sec" id="ksAcctLogin" hidden>
  <button type="button" class="ks-lo-plain" id="ksAcctLoginOpen"></button>
  <form id="ksAcctLoginForm" hidden>
    <label class="ks-lo-field" id="ksAcctNowRow"><span>Your password now</span><input id="ksAcctNow" type="password"
      autocomplete="current-password" maxlength="1024" data-not-setting="the password a change of login asks for"></label>
    <label class="ks-lo-field" id="ksAcctProofRow" title="${PROOF_TIP}"><span>Link from uv run deploy.py open</span><input
      id="ksAcctProof" type="password" autocomplete="off" maxlength="2048"
      data-not-setting="the owner sign-in link or token a first owner login asks for"></label>
    <label class="ks-lo-field"><span>Username</span><input id="ksAcctUser" type="text" autocomplete="username"
      autocapitalize="none" spellcheck="false" maxlength="32" data-not-setting="the username a login sets"></label>
    <label class="ks-lo-field"><span>Password, 10 characters or more</span><input id="ksAcctPw" type="password"
      autocomplete="new-password" maxlength="1024" data-not-setting="the password a login sets"></label>
    <label class="ks-lo-field"><span>The password again</span><input id="ksAcctPw2" type="password"
      autocomplete="new-password" maxlength="1024" data-not-setting="the password a login sets, again"></label>
    <p class="acct-hint">${LOGIN_HINT}</p>
    <div class="ks-lo-row"><button type="submit" class="ks-lo-go" id="ksAcctLoginGo"></button><button type="button"
      class="ks-lo-plain" id="ksAcctLoginCancel">Cancel</button></div>
  </form>
</div>
<div class="acct-sec" id="ksAcctInv" hidden>
  <div class="acct-k">Invite someone</div>
  <p class="acct-say" id="ksAcctInvSay"></p>
  <button type="button" class="ks-lo-plain" id="ksAcctInvMake">Make an invite link</button>
  <div class="ks-lo-row" id="ksAcctInvOut" hidden><input id="ksAcctInvLink" class="acct-link" readonly
    aria-label="Invite link" data-not-setting="an invite link"><button type="button" class="ks-lo-plain"
    id="ksAcctInvCopy">Copy</button></div>
  <p class="acct-hint" id="ksAcctInvHint"></p>
  <ul class="acct-wait" id="ksAcctInvWait"></ul>
</div>
<div class="acct-sec" id="ksAcctErase" hidden>
  <div class="ks-lo-row"><button type="button" class="ks-lo-danger" id="ksAcctResetOpen">Reset my data</button><button
    type="button" class="ks-lo-danger" id="ksAcctDelete" aria-haspopup="dialog">Delete my account</button></div>
  <form id="ksAcctResetForm" hidden>
    <p class="acct-say">${RESET_SAY}</p>
    <label class="ks-lo-field"><span>Your password</span><input id="ksAcctResetPw" type="password"
      autocomplete="current-password" maxlength="1024" data-not-setting="the password a reset asks for"></label>
    <div class="ks-lo-row"><button type="button" class="ks-lo-danger ks-lo-final" id="ksAcctResetGo" disabled>Reset my
      data</button><button type="button" class="ks-lo-plain" id="ksAcctResetCancel">Cancel</button></div>
  </form>
</div>
<p class="ks-lo-said" id="ksAcctSaid" role="status"></p>
<p class="ks-lo-err" id="ksAcctErr" role="alert"></p>
<div class="acct-foot"><button type="button" class="ks-lo-go" id="ksAcctLogout" aria-haspopup="dialog">Log out</button><a
  id="ksAcctPage" href="#" target="_blank" rel="noopener">Account page</a></div>`;

  let POP = null;
  let ST = null;            // the door's account state the box last read
  let BUSY = false;         // a request of the box's is out: its buttons wait for it
  let SHOWN_INVITE = "";    // the id of the invite whose link is on show, so withdrawing it takes the link away

  /** The door's account state for this browser: { st, refused }, st the state or null when the door did not answer
   *  with one, and refused the door's own words for a state it would not give (a suspended person's cookie,
   *  Door._account), else "". Each read keeps its own words, so two reads out at once never mix
   *  them. No cache and no redirect, so the answer is the door's own. */
  async function readState() {
    const none = { st: null, refused: "" };
    try {
      const r = await fetch(root() + "/_kg/account?state", { headers: { Accept: "application/json" },
        credentials: "same-origin", referrerPolicy: "same-origin", cache: "no-store", redirect: "error",
        signal: inTime() });
      let j = null;
      try { j = r.redirected ? null : await r.json(); } catch (e) { j = null; }
      if (!j || typeof j !== "object") return none;
      if (r.ok) return { st: j, refused: "" };
      return { st: null, refused: j.code === "suspended" && typeof j.error === "string" ? j.error : "" };
    } catch (e) { return none; }
  }

  /** The account page's POST, its answer and its JSON, which is an object whatever came (a proxy may send null, a
   *  number or no JSON at all). referrerPolicy keeps the Origin in any mode: under a no-referrer policy a POST
   *  outside cors mode carries Origin: null, which the door's same-origin rule refuses (signout.js deleteAll). No
   *  cache and no redirect, so the answer is the door's. */
  async function post(body, ms) {
    const r = await fetch(root() + "/_kg/account", { method: "POST", credentials: "same-origin",
      referrerPolicy: "same-origin", cache: "no-store", redirect: "error",
      headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal: inTime(ms) });
    let j = null;
    try { j = await r.json(); } catch (e) { j = null; }
    return [r, j && typeof j === "object" ? j : {}];
  }

  // Whom this page was served for, which a login set and an invite name: its person, or "owner" on a page stamped for
  // nobody, which only a serve without people gives, and only its owner signs in there (serve/handler.py
  // _storage_owner). A person the serve counts as an admin (KSCOPE_ADMINS) gets the owner's page, so the door refuses
  // their own login set, invite and erase from it.
  const mine = () => SignOut.pagePerson() || "owner";

  function say(text, bad) {
    $("ksAcctSaid").textContent = bad ? "" : text;
    $("ksAcctErr").textContent = bad ? text : "";
  }

  /** Every button of the box waits while one of its requests is out; the account page link stays. */
  function hold(on) {
    BUSY = on;
    if (on) HAD_FOCUS = inBox() ? document.activeElement : null;
    POP.el.querySelectorAll("button").forEach((b) => {
      if (on) { b.dataset.held = b.disabled ? "1" : ""; b.disabled = true; }
      else if (b.dataset.held !== undefined) { b.disabled = b.dataset.held === "1"; delete b.dataset.held; }
    });
  }

  // A focused control that a request disables, or that the box hides or draws again, drops the focus to the page, and
  // Escape then closes the box with the focus left there. So after each of its
  // requests, each Cancel and each state read that repaints it (a keyboard open focuses the first control of the
  // earlier state), the box gives a focus it held and lost to the control that had it
  // before the request (hold), when that still shows, or else to the first of `to` that shows. A focus the box did
  // not hold before the change stays where it is: a mouse open leaves it on the page in Safari, which does not focus a
  // pressed button, and one the person moved out of the box stays there too.
  let HAD_FOCUS = null;     // the box's control that had the focus when a request went out, else null
  const inBox = () => POP.el.contains(document.activeElement);
  const usable = (el) => !!el && el.isConnected && !el.disabled && el.getClientRects().length > 0;
  function keepFocus(held, ...to) {
    const f = document.activeElement;
    if (!held || !POP.isOpen() || (f && f !== document.body && !(POP.el.contains(f) && !usable(f)))) return;
    const el = to.find(usable);
    if (el) el.focus();
  }
  function refocus(...then) {
    const had = HAD_FOCUS;
    HAD_FOCUS = null;
    keepFocus(!!had, had, ...then);
  }

  function closeForms() {
    $("ksAcctLoginForm").hidden = $("ksAcctResetForm").hidden = true;
    $("ksAcctLoginOpen").hidden = false;
    $("ksAcctNow").value = $("ksAcctProof").value = $("ksAcctPw").value = $("ksAcctPw2").value = "";
    $("ksAcctResetPw").value = "";
    $("ksAcctResetGo").disabled = true;
  }

  const temporaryOf = (st) => st.temporary === true && !st.username;

  /** Paint the box from the door's account state `st`, as the account page's show() does. */
  function show(st) {
    ST = st;
    const owner = st.who === "owner", temp = temporaryOf(st), erase = Array.isArray(st.erase) ? st.erase : [];
    const signedIn = st.who === "owner" || st.who === "person";
    $("ksAcctName").textContent = !signedIn ? "Your account"
      : owner ? st.username || "owner" : SignOut.whoName(st) || "Logged in";
    $("ksAcctRole").textContent = owner ? "the studio's owner" : "";
    $("ksAcctSay").textContent = !signedIn ? NOBODY
      : temp ? TEMP_SAY + (st.can_set ? " To make it permanent, choose a username and a " +
                                        "password, and then log in with them in any browser." : " Accounts here are by invite, so it cannot be kept.")
      : st.username ? "You log in as " + st.username + " with your password, in any browser." +
                      (owner ? " To change them, type your password now and the new ones below." : "")
      : owner ? "You are logged in as the studio's owner. Set a username and a password to log in from any browser."
      : "You have no username and password yet, so nothing signs you in to this workspace from another browser. " +
        "Set them below.";
    $("ksAcctLogin").hidden = !(signedIn && st.can_set);
    // an owner who has a login changes it with the password it replaces (Door._account's password_now). The row's
    // class lays it out as flex, which the hidden attribute does not override, so its display is set here.
    $("ksAcctNowRow").style.display = owner && st.username ? "" : "none";
    // and sets the first one with a new owner sign-in link or the owner token (Door._account's owner_proof)
    $("ksAcctProofRow").style.display = owner && !st.username ? "" : "none";
    const setWord = temp ? KEEP_WORDS : owner && st.username ? "Change username and password"
      : "Set a username and password";
    $("ksAcctLoginOpen").textContent = setWord;
    $("ksAcctLoginGo").textContent = temp ? KEEP_WORDS : "Set my login";
    // a temporary account's two ways out: keeping it, faintly green, and deleting it, faintly red (chrome_dialogs.css)
    $("ksAcctLoginOpen").classList.toggle("ks-lo-keep", temp);
    $("ksAcctLoginGo").classList.toggle("ks-lo-keep", temp);
    $("ksAcctLogout").classList.toggle("ks-lo-leave", temp);
    // a person's own erase, as the account page offers it: a temporary account's delete is its Log out
    const person = st.who === "person" && !!st.username && !temp;
    $("ksAcctResetOpen").hidden = !(person && erase.includes("reset"));
    $("ksAcctDelete").hidden = !(person && erase.includes("delete"));
    $("ksAcctErase").hidden = $("ksAcctResetOpen").hidden && $("ksAcctDelete").hidden;
    if ($("ksAcctErase").hidden) $("ksAcctResetForm").hidden = true;
    // Log out stays whatever the state says: the door said this browser is signed in when the button showed
    // (signout.js showAccount), and a door that keeps no logins names nobody here (Door._account)
    $("ksAcctLogout").textContent = temp ? "Log out and delete it" : "Log out";
    showInvites(signedIn ? st.invites : null);
  }

  /** A person's own invites (Door._person_invite), as the account page shows them: how many more they may make, one
   *  button that makes a link, shown once to copy (the door keeps no copy of it), and the links still waiting, each
   *  with Withdraw, which gives its place back. */
  function showInvites(v) {
    $("ksAcctInv").hidden = !v;
    if (!v) return;
    $("ksAcctInvSay").textContent = (v.left ? "You can invite " + v.left + " more " + (v.left === 1 ? "person" : "people") +
      "." : "You have no invites left.") + (v.used ? " " + v.used + (v.used === 1 ? " person" : " people") +
      " signed up with your invites." : "");
    $("ksAcctInvMake").hidden = !v.left;
    const list = $("ksAcctInvWait");
    list.textContent = "";
    for (const o of v.open || []) {
      const li = document.createElement("li"), b = document.createElement("button");
      li.textContent = "A link waiting for its sign-up, until " + new Date(o.expires * 1000).toLocaleString();
      b.type = "button";
      b.className = "ks-lo-plain acct-sm";
      b.textContent = "Withdraw";
      // one drawn while a request is out waits for it too, and hold(false) lets it go
      if (BUSY) { b.disabled = true; b.dataset.held = ""; }
      b.onclick = () => inviteAct({ invite: "withdraw", id: o.id });
      li.append(" ", b);
      list.append(li);
    }
  }

  function paintStore() {
    const f = window.KWsData && KWsData.face ? KWsData.face() : null;
    $("ksAcctStore").hidden = !f;
    if (!f) return;
    $("ksAcctStoreFace").textContent = f.text + (f.full ? ", full" : "");
    // the owner's invite lives in the storage item's popover (wsdata.js invite)
    $("ksAcctStoreBtn").textContent = f.invites ? "Breakdown and invites" : "Breakdown";
  }

  /** The account button turns red as the storage item did while the workspace is full, since behind the door the
   *  item is folded into the box. */
  function markFull() {
    const f = window.KWsData && KWsData.face ? KWsData.face() : null;
    $("ksAcctBtn").classList.toggle("ws-isfull", !!(f && f.full));
  }

  async function refresh() {
    const { st, refused } = await readState();
    if (!POP.isOpen()) return;
    const held = inBox();
    if (st) show(st);
    else if (refused) {
      // The door refused the state (a suspended person's cookie): what the box showed from an earlier read is no
      // longer the person's to use, so it goes, and the box says the door's words; Log out
      // stays. show() keeps what it paints, so the next open paints nothing old.
      show({});
      ST = null;
      $("ksAcctSay").textContent = "";
      say(refused, true);
    } else if (!ST) {
      // nothing read yet: the box says why rather than showing an empty head. A lost read beside an earlier state says
      // nothing, so it never covers what a request of the box's said meanwhile.
      $("ksAcctName").textContent = "Your account";
      say(NO_ANSWER, true);
    }
    keepFocus(held, $("ksAcctLoginOpen"), $("ksAcctStoreBtn"), $("ksAcctLogout"));
  }

  // ---- what the box does -------------------------------------------------------------------------------------------
  async function setLogin(e) {
    e.preventDefault();
    if (BUSY) return;
    const u = $("ksAcctUser").value.trim(), p = $("ksAcctPw").value;
    if (p !== $("ksAcctPw2").value) { say("The two passwords differ.", true); return; }
    say("");
    hold(true);
    let r = null, j = {};
    const body = { username: u, password: p, person: mine() };
    if ($("ksAcctNowRow").style.display !== "none") body.password_now = $("ksAcctNow").value;
    if ($("ksAcctProofRow").style.display !== "none") {
      // a pasted owner link (http or https) sends only its code, the part after code=, as the account page does;
      // anything else goes as typed
      const v = $("ksAcctProof").value.trim(), m = /^https?:\/\/\S*[#?&]code=([^&#\s]+)$/.exec(v);
      body.owner_proof = m ? m[1] : v;
    }
    try { [r, j] = await post(body, LOGIN_MS); } catch (err) { r = null; }
    hold(false);
    $("ksAcctNow").value = $("ksAcctProof").value = $("ksAcctPw").value = $("ksAcctPw2").value = "";
    if (r && r.ok && j.ok === true) {
      const kept = temporaryOf(ST || {});
      closeForms();
      // the door's yes names the login it set, so the box shows it even when the read of the state after it fails,
      // and its form then asks for the current password. Keeping a temporary account also hides Welcome (welcome.js).
      const now = Object.assign({}, ST || {}, { username: j.username, can_set: j.can_set });
      show(now);
      document.dispatchEvent(new CustomEvent("kscope:account", { detail: now }));
      await refresh();
      SignOut.showWho();                     // the top bar's name is the new username now
      say((kept ? "Your account is permanent now. " : "Your login is set. ") + "You log in as " + j.username +
          " with your password, in any browser.");
      refocus($("ksAcctLoginOpen"), $("ksAcctLogout"));
      return;
    }
    say(r ? (typeof j.error === "string" && j.error) || "That did not work. Try again." : NO_ANSWER, true);
    refocus(j.code === "password_now" ? $("ksAcctNow") : j.code === "owner_proof" ? $("ksAcctProof") : $("ksAcctPw"));
  }

  async function reset() {
    const pw = $("ksAcctResetPw").value;
    if (BUSY || !pw) return;
    say("Deleting your data. This can take a minute or two.");
    hold(true);
    let r = null, j = {};
    const nonce = SignOut.newNonce();
    try { [r, j] = await post({ erase: "reset", password: pw, person: SignOut.pagePerson(), nonce }, RESET_MS); }
    catch (err) { r = null; }
    hold(false);
    $("ksAcctResetPw").value = "";
    $("ksAcctResetGo").disabled = true;
    // only the door's yes to this very reset, echoing its nonce: a replayed yes to an earlier one is no answer
    if (r && r.ok && !r.redirected && j.ok === true && j.erase === "reset" && j.nonce === nonce) {
      closeForms();
      say(j.done ? "Your data is deleted. Reload the page to start afresh."
        : "Your reset was accepted. The deletion is still under way, so some of your files may stay for a while.");
      refocus($("ksAcctResetOpen"), $("ksAcctLogout"));
      return;
    }
    // the door marks its own refusal, after which nothing was deleted; anything else says nothing either way
    say(r && j.refused === "erase" && typeof j.error === "string" && j.error ? j.error : UNCLEAR_RESET, true);
    refocus($("ksAcctResetPw"));
  }

  async function inviteAct(body) {
    if (BUSY) return;
    say("");
    hold(true);
    let r = null, j = {};
    try { [r, j] = await post(Object.assign({}, body, { person: mine() })); } catch (err) { r = null; }
    hold(false);
    if (!r || !r.ok) {
      say(r ? (typeof j.error === "string" && j.error) || "That did not work. Try again." : NO_ANSWER, true);
      refocus($("ksAcctInvMake"), $("ksAcctLogout"));
      return;
    }
    // the link on show goes with its withdrawal, so no withdrawn link is left to copy
    if (body.invite === "withdraw" && body.id === SHOWN_INVITE) hideLink();
    showInvites(j.invites);
    if (body.invite === "make" && typeof j.code === "string") {
      SHOWN_INVITE = j.id || "";
      $("ksAcctInvLink").value = root() + (j.join || "/_kg/join") + "#" + (j.share_code || j.code);
      $("ksAcctInvOut").hidden = false;
      $("ksAcctInvHint").textContent = "Send this link to one person: it makes one account, within 7 days. This box " +
        "shows it only now, so copy it before you close it.";
      $("ksAcctInvLink").select();
    }
    // a withdrawn link's button went with the list it was drawn in
    const next = body.invite === "make" ? [$("ksAcctInvLink"), $("ksAcctInvMake")] : [$("ksAcctInvMake")];
    refocus(...next, $("ksAcctLogout"));
  }

  function hideLink() {
    SHOWN_INVITE = "";
    $("ksAcctInvOut").hidden = true;
    $("ksAcctInvLink").value = $("ksAcctInvHint").textContent = "";
  }

  async function copyLink() {
    try {
      await navigator.clipboard.writeText($("ksAcctInvLink").value);
      say("Copied.");
    } catch (e) { $("ksAcctInvLink").select(); }
  }

  // ---- the button and its box --------------------------------------------------------------------------------------
  function start() {
    const btn = $("ksAcctBtn"), el = $("ksAcctPop");
    if (!btn || !el || !window.KChrome || !KChrome.pop || !window.SignOut) return;
    el.innerHTML = BOX;
    POP = KChrome.pop(btn, el, { align: "end", onOpen: () => {
      $("ksAcctPage").href = root() + "/_kg/account";
      paintStore();
      if (ST) show(ST);
      refresh();
    }, onClose: () => {
      // what the box said was seen; one said while a request was out shows at the next open
      if (!BUSY) { say(""); closeForms(); hideLink(); }
    } });
    // each closes the box with the focus back on the account button, where the popover or the dialog it opens gives
    // the focus back when it closes
    $("ksAcctStoreBtn").onclick = () => { POP.close(true); KWsData.openBreakdown(); };
    $("ksAcctLoginOpen").onclick = () => {
      $("ksAcctLoginForm").hidden = false;
      $("ksAcctLoginOpen").hidden = true;
      say("");
      // the form's first field: "Your password now" when an owner with a login changes it, and the owner link when
      // the owner sets the first one
      ($("ksAcctNowRow").style.display !== "none" ? $("ksAcctNow")
        : $("ksAcctProofRow").style.display !== "none" ? $("ksAcctProof") : $("ksAcctUser")).focus();
    };
    const cancel = (opener) => () => {
      if (BUSY) return;
      const held = inBox();
      closeForms();
      keepFocus(held, opener);
    };
    $("ksAcctLoginCancel").onclick = cancel($("ksAcctLoginOpen"));
    $("ksAcctLoginForm").addEventListener("submit", setLogin);
    $("ksAcctResetOpen").onclick = () => {
      $("ksAcctResetForm").hidden = false;
      say("");
      $("ksAcctResetPw").focus();
    };
    $("ksAcctResetPw").addEventListener("input", () => {
      if (!BUSY) $("ksAcctResetGo").disabled = !$("ksAcctResetPw").value;
    });
    $("ksAcctResetCancel").onclick = cancel($("ksAcctResetOpen"));
    // only the button resets: Enter in the password field submits the form, which does nothing
    $("ksAcctResetForm").addEventListener("submit", (e) => e.preventDefault());
    $("ksAcctResetGo").onclick = reset;
    $("ksAcctDelete").onclick = () => { POP.close(true); SignOut.open("delete"); };
    $("ksAcctLogout").onclick = () => { POP.close(true); SignOut.open(); };
    $("ksAcctInvMake").onclick = () => inviteAct({ invite: "make" });
    $("ksAcctInvCopy").onclick = copyLink;
    // the Welcome's two buttons for a temporary account (welcome.js accountEntry) are these same two buttons: Make my
    // account permanent opens this box at its login form, and Log out and delete my account opens the Log out dialog
    window.KAccount = {
      keep() { POP.open(); if (!$("ksAcctLoginOpen").hidden) $("ksAcctLoginOpen").click(); },
      logOut() { $("ksAcctLogout").click(); },
    };
    // the storage line follows the storage item's every status
    document.addEventListener("kscope:workspace", () => { markFull(); if (POP.isOpen()) paintStore(); });
  }

  if (typeof window !== "undefined" && typeof document !== "undefined") {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
    else start();
  }
})();
