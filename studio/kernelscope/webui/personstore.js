// WHOSE BROWSER STORAGE THIS IS. On a studio with people, everyone's page has the same address, so what
// one person's page stored in a browser (unbuilt source edits, the Your Modal GPU link, a Pair folder, the last
// kernel) would be read by the next person who signs in there. This file runs before every other script and wipes
// the browser's storage when the person changes, so nothing of the one before is left, not even for the
// developer tools.
//
// The serve stamps the page shell with the signed-in person (serve/handler.py: <html data-kg-person="...">, an
// opaque id, or "owner"). localStorage holds the name of the person it belongs to (OWNER). When the stamp names
// someone else, or no owner is recorded (which covers every key stored before this file existed), the page clears
// localStorage and sessionStorage at once, deletes every IndexedDB database, and only then records the new owner.
// A serve without people stamps nothing, and its page keeps what the browser stored, as before.
//
// Deleting a database takes time, and the page's scripts cannot wait for it. So the two databases the page uses
// (DATABASES) are deleted here, in the page's first task: IndexedDB handles the requests for one database in the
// order they were made, so a later open of either waits for its delete and finds it empty. Code that opens a
// database also waits for PersonStore.ready first (kssession.js, filewatch.js), which covers every other
// database too. tests/test_personstore.py holds both lists to the page's source.
//
// A tab of the person before, still open when someone else's page takes the storage over, stops writing and
// reloads, and so does a page of theirs that the browser brings back from its back-forward cache. Such a tab
// may still write in the moment before it hears of the take-over, so localStorage is cleared a second time just
// before the owner is recorded. (The front also refuses that tab's requests: serve/people.py PAGE_PERSON_HEADER.)
//
// The storage event is not instant, and a browser that clears the site's storage by itself (the door's
// Clear-Site-Data at a sign-in as someone else) sends none. So the code that stores a person's content, or signs
// with their stored Modal GPU key, asks PersonStore.mine() first: whether the storage still names this page's
// person. That is one localStorage read (app_state.js, filewatch.js, kssession.js, kboxlink.js).
//
// kssession.js and filewatch.js refuse storage on a stamped page where this file did not run.
//
// A visitor's preview (docs/VISITOR_PREVIEW.md) is a page at the same address with nobody signed in: the
// door serves a snapshot whose shell says data-kg-preview="1" and names no person. Its storage is taken over like
// a person's, by VISITOR, so the preview never shows what a person whose session ended stored in this browser,
// and a person's page wipes what the preview stored. VISITOR is no name a serve stamps (handler.py _storage_owner
// stamps only letters, digits, - and _), so it never matches a person. The tab's sign-up invite (KEPT_FOR_VISITOR,
// which the door's join page keeps in sessionStorage: frontdoor.py JOIN_HTML) is the door's and no person's, and
// the preview's Register needs it to get back to the sign-up form, so a visitor's take-over keeps it.
//
// The other way, two localStorage keys of the Welcome's cross too. Its film (welcome.js FILM_KEY, docs/WELCOME.md "The film") teaches
// registering, and the page of a person who just registered takes the storage over from the preview they watched it
// in. So a person's take-over of storage whose recorded owner is exactly VISITOR keeps the second the film was left
// at (KEPT_FROM_VISITOR), through both clears: it is the visitor's own place in a public film, the visitor is, as a
// rule, the person who just registered in this browser, and it holds a number and the film's names, nothing of a
// person. What is kept is rebuilt from those two fields alone (placeInFilm), never the stored string. The second
// clear keeps a newer place written meanwhile, by this person's own play while the deletes waited, over the one the
// first clear kept. The id of the Welcome text the visitor was shown (SEEN_KEY) is kept the same way, so a sign-in
// from the Welcome opens the studio, or the line's demo, and not the Welcome again (owner). It is the
// release's public id of its own text. Where the visitor's own tab signed in, its page session then counts as one
// that showed the Welcome (FIRST_KEY), which keeps the new person's first open quiet too (welcome.js firstOpen).
// Every other take-over wipes both: from a person, from no recorded owner, and by "?". The door's reply to a sign-in
// clears the storage itself when the browser still held the session of an account that is gone, such as an expired
// temporary one, so the page that starts a temporary account writes both back (holdVisitor).
//
// A person waiting for a seat (studio/cloud frontdoor.py Door._in_line) is signed in but
// shown that demo, whose shell is also marked data-kg-line="1" and names them as data-kg-line-person, the name
// their own workspace's shell carries. The storage is taken for them as for their own page, so what their workspace
// stored (unbuilt edits, the Your Modal GPU link, a Pair folder) stays, and anyone else's goes. It is never the
// demo's to use, though: mine() is false there and wait() refuses, so the demo stores and removes none of their
// content and opens none of their databases (round two).
(function () {
  "use strict";
  const OWNER = "ks:storage-owner";           // in localStorage and in sessionStorage: whose that area is
  const TAKING = "ks:storage-taking";         // in localStorage while the databases are being deleted for someone
  const DATABASES = ["kscope-kbox", "ks-filewatch"];
  const VISITOR = ":visitor";
  // the join page's invite (its code, the door's word on it, and whether the Welcome opened for it: welcome.js)
  const KEPT_FOR_VISITOR = ["kg_invite", "kg_invite_note", "kg_invite_shown"];
  // the tutorial's three names, as welcome.js keeps them (filmsOf: its own line, webm, mp4, vtt, even where the door's
  // line, studio/cloud door_film.py Film.line, lists Overview files after them)
  const FILM_LINE = /^welcome\.[0-9a-f]{16}\.webm welcome\.[0-9a-f]{16}\.mp4 welcome\.[0-9a-f]{16}\.vtt$/;
  // a stored place in the film, rebuilt from its two fields once each is checked (the door's names, a finite second
  // that is not negative), or null for anything else
  const placeInFilm = (v) => {
    let o = null;
    try { o = JSON.parse(v); } catch (e) { return null; }
    if (!o || typeof o.line !== "string" || !FILM_LINE.test(o.line)) return null;
    if (typeof o.at !== "number" || !Number.isFinite(o.at) || o.at < 0) return null;
    return JSON.stringify({ line: o.line, at: o.at });
  };
  // the id of a Welcome text (first_words.md `id:`, or welcome.js hash), which is one short word, or null
  const welcomeId = (v) => (typeof v === "string" && /^\S{1,64}$/.test(v) ? v : null);
  // what a person's page keeps of the visitor's localStorage (welcome.js FILM_KEY and SEEN_KEY), each with its check,
  // and the sessionStorage mark that this page session showed the Welcome (welcome.js FIRST_KEY)
  const WELCOME_SEEN = "ks:welcome:seen", WELCOME_SHOWN = "ks:welcome:first-open";
  const KEPT_FROM_VISITOR = { "ks:welcome:film": placeInFilm, [WELCOME_SEEN]: welcomeId };
  const stamp = (name) => document.documentElement.getAttribute(name) || "";
  const waiting = stamp("data-kg-preview") === "1" && stamp("data-kg-line") === "1"
    && /^[A-Za-z0-9_-]{1,64}$/.test(stamp("data-kg-line-person")) && stamp("data-kg-line-person") !== "owner";
  const who = stamp("data-kg-person") || (waiting ? stamp("data-kg-line-person") : "")
    || (stamp("data-kg-preview") === "1" ? VISITOR : "");
  const get = (area, key) => { try { return window[area].getItem(key); } catch (e) { return null; } };
  const set = (area, key, value) => { try { window[area].setItem(key, value); } catch (e) { /* no storage */ } };
  const clear = (area) => { try { window[area].clear(); } catch (e) { /* no storage: nothing to clear */ } };

  const keptFromVisitor = () => Object.entries(KEPT_FROM_VISITOR)
    .map(([key, check]) => [key, check(get("localStorage", key))])
    .filter(([, value]) => value !== null);

  /** What the visitor hands on, read before they ask for an account. The returned function writes it back once the
   *  door said yes, since that reply can clear the storage (above). It writes nothing once the storage is anyone
   *  else's, and it clears first, so a person whose page takes the storage over in another tab at that very moment
   *  leaves nothing under the visitor's name. */
  function holdVisitor() {
    const kept = who === VISITOR && mine() ? keptFromVisitor() : [];
    return () => {
      if (who !== VISITOR || ![null, VISITOR].includes(get("localStorage", TAKING) || get("localStorage", OWNER))) return;
      clear("localStorage");
      set("sessionStorage", OWNER, VISITOR);
      set("localStorage", OWNER, VISITOR);
      for (const [key, value] of kept) set("localStorage", key, value);
    };
  }

  // Only a successful Temporary account press hands an edit to the next page in this tab. The person comes
  // from that reply, since another tab can change the signed-in person before the workspace opens.
  const GUEST_EDIT = "ks:temporary-edit", EDIT_MS = 10 * 60 * 1000, EDIT_BYTES = 64 * 1024;
  // The guest and default rows of demos/starting/starting_kernels.toml are the same SAXPY example.
  const GUEST_SUBJECT = "guest_kernel", PERSON_START = "demo_saxpy_fma";
  const fitsGuestEdit = (subject, text) => subject === GUEST_SUBJECT && typeof text === "string" &&
    text.length <= EDIT_BYTES && new TextEncoder().encode(text).length <= EDIT_BYTES;
  function carryGuestEdit(person, { subject, text, line, column, top }) {
    if (who !== VISITOR || !mine() || !window.OwnerLink || typeof person !== "string" || !person
        || !fitsGuestEdit(subject, text)) return;
    set("sessionStorage", GUEST_EDIT, JSON.stringify({
      person, root: OwnerLink.doorRoot(), at: Date.now(), subject, text, line, column, top
    }));
  }
  function readGuestEdit() {
    try {
      const raw = get("sessionStorage", GUEST_EDIT);
      if (raw === null) return null;
      window.sessionStorage.removeItem(GUEST_EDIT);
      if (get("sessionStorage", OWNER) !== VISITOR || !who || who === "?" || who === "owner"
          || stamp("data-kg-preview") === "1") return null;
      const { person, root, at, subject, text, line, column, top } = JSON.parse(raw);
      // OwnerLink loads later. Check the exact workspace address the door sends us to, prefix included.
      const now = Date.now();
      if (person !== stamp("data-kg-person") || typeof root !== "string"
          || root + "/lineinfo/" !== location.origin + location.pathname
          || !Number.isFinite(at) || at > now || now - at >= EDIT_MS || !fitsGuestEdit(subject, text)) return null;
      return { at, subject, text, line, column, top };
    } catch (e) { return null; }
  }
  let guestEdit = readGuestEdit();
  function dropGuestEdit() {
    guestEdit = null;
    try { window.sessionStorage.removeItem(GUEST_EDIT); } catch (e) { /* no storage */ }
  }
  function hasGuestEdit() {
    if (guestEdit && Date.now() - guestEdit.at >= EDIT_MS) dropGuestEdit();
    return !!guestEdit;
  }
  function takeGuestEdit(start) {
    const edit = guestEdit;
    dropGuestEdit();
    if (!edit || start !== PERSON_START || !mine() || Date.now() - edit.at >= EDIT_MS) return null;
    const { subject, text, line, column, top } = edit;
    return { subject, text, line, column, top };
  }
  if (guestEdit) {
    window.addEventListener("pagehide", dropGuestEdit);
  }

  /** Delete every IndexedDB database of this origin: the page's own two at once, then whatever else is listed. */
  function dropDatabases() {
    let idb = null;
    try { idb = window.indexedDB; } catch (e) { idb = null; }
    if (!idb) return Promise.resolve();
    const drop = (name) => new Promise((done, fail) => {
      let req;
      try { req = idb.deleteDatabase(name); } catch (e) { fail(e); return; }
      req.onsuccess = () => done();
      req.onerror = () => fail(req.error || new Error("IndexedDB refused the delete"));
      // blocked: a tab of the person before still holds it open. That tab reloads (below), and the delete goes on.
    });
    const own = DATABASES.map(drop);
    const rest = !idb.databases ? Promise.resolve()
      : idb.databases().then((dbs) => Promise.all(
          dbs.map((d) => (d.name && !DATABASES.includes(d.name) ? drop(d.name) : null))));
    return Promise.all([...own, rest]);
  }

  let ready = Promise.resolve();
  if (who) {
    // "?" is a person the serve could not name: never anyone's, so every load clears
    const owns = (area) => who !== "?" && get(area, OWNER) === who;
    const visitorsTab = who !== VISITOR && get("sessionStorage", OWNER) === VISITOR;
    if (!owns("sessionStorage")) {              // a tab keeps its sessionStorage across a sign-in in it
      const kept = who === VISITOR ? KEPT_FOR_VISITOR.map((key) => [key, get("sessionStorage", key)]) : [];
      clear("sessionStorage");
      for (const [key, value] of kept) if (value !== null) set("sessionStorage", key, value);
      if (who !== "?") set("sessionStorage", OWNER, who);
    }
    if (!owns("localStorage")) {
      // a person's page, or their demo in line, taking the visitor's storage over: VISITOR owns it, not who
      let kept = who !== "?" && get("localStorage", OWNER) === VISITOR ? keptFromVisitor() : [];
      const keep = () => { for (const [key, value] of kept) set("localStorage", key, value); };
      clear("localStorage");
      keep();
      if (who !== "?") set("localStorage", TAKING, who);     // tells the other tabs who is taking it over
      ready = dropDatabases().then(() => {
        // again: a tab of the person before may have written since the first clear, and a database it held open
        // was deleted only once it let go. What this page stored in its first moments goes with it, but for a newer
        // value of what is kept: this person may have played the film while the deletes waited.
        kept = kept.map(([key, value]) => [key, KEPT_FROM_VISITOR[key](get("localStorage", key)) || value]);
        clear("localStorage");
        keep();
        if (who !== "?") set("localStorage", OWNER, who);
      });
      ready.catch(() => {});                   // a waiter gets the refusal; nobody else needs to hear it
    }
    // the visitor signed in from this tab, so the Welcome they were shown counts as shown in its page session
    if (visitorsTab && who !== "?" && get("localStorage", WELCOME_SEEN) !== null)
      set("sessionStorage", WELCOME_SHOWN, "1");
    // this page is someone's whose storage it no longer is: write nothing more, and load again as who is signed in
    const leaveIfTaken = () => {
      const now = get("localStorage", TAKING) || get("localStorage", OWNER);
      if (!now || now === who) return;
      dropGuestEdit();
      try { Storage.prototype.setItem = function () {}; } catch (err) { /* the reload alone, then */ }
      location.reload();
    };
    window.addEventListener("storage", (e) => {
      let local = null;
      try { local = localStorage; } catch (err) { return; }
      if (e.storageArea === local) leaveIfTaken();
    });
    window.addEventListener("pageshow", (e) => { if (e.persisted) leaveIfTaken(); });
  }
  if (waiting) {
    ready = ready.then(() => { throw new Error("this browser's storage is the workspace's, not the demo's"); });
    ready.catch(() => {});
  }

  /** Resolves once this browser's storage is this page's person's; rejects when the databases could not be
   *  deleted, or after `ms` when they are still being deleted (a blocked delete can wait for another tab). */
  function wait(ms) {
    return new Promise((done, fail) => {
      const timer = setTimeout(() => fail(new Error("this browser's storage is still being cleared")), ms);
      ready.then(() => { clearTimeout(timer); done(); }, (e) => { clearTimeout(timer); fail(e); });
    });
  }

  /** Whether this browser's storage is, right now, this page's person's: always on a serve without people, and
   *  never while it is being taken over, by this page or by anyone else's, nor on the demo of a person in line. */
  function mine() {
    return !who || (!waiting && who !== "?" && !get("localStorage", TAKING) && get("localStorage", OWNER) === who);
  }

  window.PersonStore = { ready, wait, mine, who, OWNER, DATABASES, VISITOR,
    KEPT_FROM_VISITOR: Object.keys(KEPT_FROM_VISITOR), holdVisitor,
    fitsGuestEdit, carryGuestEdit, hasGuestEdit, takeGuestEdit, dropGuestEdit };
})();
