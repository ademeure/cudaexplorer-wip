"use strict";
// window.FileWatch: the editor follows files on disk (docs/FILE_WATCH.md §4, the design of record). Two sources, one
// apply path: fs (a FileSystemFileHandle polled on watch.intervalMs, persisted in IndexedDB) and serve (a --watch-root
// watch long-polled through GET /api/watch). Both land in onDiskText() as an edit, so LiveEdit's dirty/idle chain runs
// unchanged. Whether a change builds is the edit loop's own rule, never a second one; a change during a build queues
// exactly one rebuild. The agent folder is attached here too, as a folder of watched files whose go triggers them. Its
// own files (the manifests, Pair in a folder, the agent workspace and Stop) live in webui/pairfolder.js, which index.html
// loads first and this file reaches through PairFolder.create(ctx). The pure parts live in `logic` and run in node
// (tests/js_filewatch_logic.mjs).
(function () {
  const FL = (typeof window === "object" && window.FileWatchLogic) ||
    (typeof module === "object" && module.exports ? require("./filewatch_logic.js") : null);
  const { logic, PF_LOGIC, basename, norm, utf8FileText } = FL;
  const { mapNames, mode, decide, drain, busyDelay, minimalEdit, hhmmss, face, summary,
          attention, askCount, ruleText, tip, loopDoc, savePaths, saveAskText } = logic;
  const API = { logic };
  if (typeof module === "object" && module.exports) module.exports = API;
  if (typeof window === "undefined") return;
  const FWSync = window.FileWatchSync;
  const FWPoll = window.FileWatchPoll;
  const { onDiskText, readWatched, covers, loadSaved, landKept, inBatch, landPerson, fire, drainNow,
          denied, refuseNotUtf8, utf8Again, writeBack, syncSources, setConflicts } = FWSync;
  const { sleep, nap, pollNow, tick, startTimer, stopTimer, markTabs, blink, snapshot, paint,
          boot } = FWPoll;

  const $ = (id) => document.getElementById(id);
  const SUPPORTED = typeof window.showOpenFilePicker === "function";
  const LSKEY = (name) => `ks:filewatch:serve:${location.pathname}:${name}`;
  // Scoped to the mount: two KernelScope mounts on one origin must never share handles by name.
  const IDBKEY = (name) => `${location.pathname}::${name}`;

  let entries = [];
  let docName = null;        // LiveEdit.artifactName() the entries belong to
  let paused = false;
  let pending = false;       // one queued rebuild (a change landed mid-build)
  let pendingSeq = null;     // LiveEdit.dispatchSeq() when it was (re)queued
  let lastChangeAt = null;   // Date.now() of the last applied change
  let warn = null;           // the last conflict / serve warning (one line)
  let timer = null;
  let ticking = false, tickGen = -1;   // tickGen: the document of the poll under way
  let readPick = null;                   // the pick (a PICKS ticket) whose folder setPair has read (servePoll, tick)
  let readLater = null;                  // the pick whose read ran while paused, so read nothing: Resume reads for it
  // an agent folder whose read after its pick is still to come, whatever its permission: a write refused during the
  // pick asks for Re-allow and the folder still waits for that read. A stored folder that waits for Re-allow after a
  // restore counts as read (loadForDoc), until Re-allow picks it again. (By pick, not by the pair's epoch: an attach
  // outside setPair never holds the folder watch.)
  // (also while a restore's own pick reads the folder's workspace binding, before its pair is there: setPair)
  let bindingRead = null;
  const folderUnread = () => (!!pair && readPick !== PICKS.now()) || bindingRead === PICKS.now();
  let pollNo = 0;                        // the serve poll's fetches: a kept text lands with one fetched after it
  let adoptedRows = 0;                   // rows adopt() has added: a read that releases triggers reads those too
  // setPair's first read of the agent folder waits for the serve poll's next batch, so a serve source the agent saved
  // while the pair attached (the poll waits out the attach) lands before the folder's go. A serve add under way (a
  // restore's, the person's) comes first, since its row is not watched yet. A serve that does not answer in 2 s lets
  // the read go on.
  // A restore's serve rows still to register come first too, until it ends (it may still wait for the serve's status,
  // so no add is queued yet), except for the restore's own read (`restore`), which comes before them when the folder
  // comes first. Both waits end within the same 2 s.
  let caughtUp = [];
  async function serveCaughtUp(restore) {
    const until = Date.now() + 2000;
    if (!restore && restoreAdds && restoreAdds.gen === docGen) await Promise.race([restoreAdds.p, sleep(2000)]);
    await Promise.race([mutations, sleep(Math.max(0, until - Date.now()))]);
    if (paused || !entries.some(e => e.src === "serve")) return;
    return new Promise(r => {
      const w = { after: pollNo, r };
      caughtUp.push(w);
      setTimeout(() => {
        if (caughtUp.indexOf(w) >= 0) serveQuiet = true;   // no batch in time: the go's wait after this one is skipped
        caughtUp = caughtUp.filter(x => x !== w); r();
      }, Math.max(0, until - Date.now()));
      if (pollAbort) pollAbort.abort();
    });
  }
  // A picked trigger's change (an agent folder's go) waits for one serve batch asked with sync=1, which the serve
  // answers after a check of its watched files that began after the ask (docs/FILE_WATCH.md §2). So a serve source the
  // agent saved before the go lands first, even when the serve's watch thread has not seen the save yet. The
  // wait ends after that batch, a failed ask, Pause, a document switch or 2 s, so a go never sits unfired. A document
  // with no serve sources does not wait.
  // An answer that says `synced: false` (a busy serve, or no check within its 1 s) is asked again within the 2 s. A serve
  // that has not answered since its last failure or timeout (serveQuiet) is not waited for, so the 2 s never adds to
  // a wait that just ran out (serveCaughtUp's, before a pick's or Resume's read).
  let syncs = [], serveQuiet = false;
  function serveSynced() {
    if (paused || serveQuiet || !entries.some(e => e.src === "serve" && !e.trigger))
      return Promise.resolve();
    return new Promise(r => {
      const w = { gen: docGen, r };
      syncs.push(w);
      setTimeout(() => { if (syncs.indexOf(w) >= 0) serveQuiet = true; endSyncs([w]); }, 2000);
      if (pollAbort) pollAbort.abort();  // the poll asks again at once, with sync=1
    });
  }
  function endSyncs(ws) {
    syncs = syncs.filter(x => ws.indexOf(x) < 0);
    ws.forEach(w => w.r());
  }
  // A serve trigger's change waits for the next serve batch, asked with sync=1. A pass checks the files one
  // after another, so it can see the go before the source the agent saved just ahead of it, while the next pass to
  // start after the ask sees both. The text is kept as servePoll keeps any (attachText, with `sync`), so Pause, a serve
  // restart's re-add, a removed row and a document switch treat it as they treat every kept text. A batch that did not
  // check (synced: false) leaves it kept. With no batch that checked within 2 s (a failed or hung ask, a dead serve), it
  // lands as it would have without the wait, so a go never sits unfired, unless a pick of the agent folder holds it:
  // then it lands with the poll's next reply, as any kept text does. A document with no serve source does not wait.
  // A re-add while it waits (a serve restart's, the person's) keeps its text in the same wait, and passes on `fb`, the
  // token of the 2 s fallback, so the newer text lands at the same time (serveAdd). So does a newer change of the go
  // while it waits, so a go saved again and again on a serve whose answers never check still lands within 2 s.
  function keepForSync(e, text, poll) {
    const fb = (e.attachText && e.attachText.fb) || {};
    e.attachText = { text, first: false, poll, sync: true, fb };
    setTimeout(() => {
      const w = e.attachText;
      if (!w || w.fb !== fb || entries.indexOf(e) < 0) return;
      if (pairAttaching() || folderUnread()) { w.sync = false; if (pollAbort) pollAbort.abort(); return; }
      e.attachText = null;
      onDiskText(e, w.text);              // (fire() makes its own batch)
      markTabs(); paint();
    }, 2000);
  }
  // A setting turned off while the agent folder's pair attaches (the trigger, keep my typing) lands its texts once the
  // pair is attached, so the pair's first picture does not take them as its own (the folder and serve polls run these).
  let afterAttach = [], afterGen = 0;
  function later(fn) {
    if (afterGen !== docGen) { afterAttach = []; afterGen = docGen; }
    if (afterAttach.indexOf(fn) < 0) afterAttach.push(fn);
    if (pollAbort) pollAbort.abort();    // the serve poll runs it, so it asks again at once
  }
  function runAfterAttach() {
    if (!afterAttach.length || pairAttaching()) return;
    const fns = afterGen === docGen ? afterAttach : [];
    afterAttach = [];
    fns.forEach(fn => fn());
  }
  let serveSeq = 0;
  // The boot of the serve's watch ids ("w3-<nonce>"): an add answered by a new boot means the serve restarted, and the
  // poll then asks from that boot's start, since each row's floor skips what came before its add.
  let serveBoot = null;
  const bootOf = (id) => { const m = /-([0-9a-z]+)$/i.exec(String(id || "")); return m ? m[1] : null; };
  let servePolling = false;
  // Resume's catch-ups under way in this document (one may outlive another, or its document): a serve trigger's change
  // waits for them as a kept text (servePoll), so it lands after the sources the catch-up reads
  let resumes = 0, resumesGen = -1;
  const resuming = () => resumesGen === docGen && resumes > 0;
  // Resumes still before their own read of the picked files: no other poll reads them until then (tick)
  let resumeReads = 0;
  const resumeHolds = () => resumesGen === docGen && resumeReads > 0;
  // A restore with a stored agent folder, until it ends: a poll takes only the first read of a picked file (its
  // baseline) and reads no change, so the folder's go never runs without its pair or ahead of the serve sources, and a
  // change made meanwhile is read at the restore's end (loadForDoc). Once the person picks another folder or drops it
  // (restoreSuperseded), the hold lasts only while the restore still has serve rows to register (restoreLeft, counted
  // once it knows them), so a restore that waits on the browser for ever never holds the newer folder's reads.
  let restorePending = -1;
  let restoreSuperseded = -1, restoreLeft = 0;
  const restoreHolds = () => restorePending === docGen && (restoreSuperseded !== docGen || restoreLeft > 0);
  let restoreGranted = false; // the stored folder answered "granted", so the restore attaches its pair
  // A restore that registers its serve sources before the agent folder: their texts wait as for a trigger until it
  // ends, so a source the agent saved lands with the folder's go even when no go row was stored (onDiskText). Only
  // the restore's own serve rows wait (e.restored). One with no tab waits too, so the go lands it once it is mapped,
  // and a newer text of the row replaces it (onDiskText clears `held`).
  let restoreSources = -1;
  let restoreAdds = null;    // {gen, p}: a restore with serve rows to register, until it ends (serveCaughtUp)
  // a pick or a drop of the agent folder from now on: the restore stops waiting for a folder it no longer uses
  let pickWaits = [];
  const nextPick = () => new Promise(r => pickWaits.push(r));
  const picked = () => { restoreSuperseded = docGen; const ws = pickWaits; pickWaits = []; ws.forEach(r => r()); };
  let pauseGen = 0;          // Pauses so far: a read from before one lands nothing after it (tick)
  // A restore with the agent folder: the serve triggers' texts, a request among them, wait until it has registered every
  // serve source and read the picked files at its end, and land with the serve poll's next reply (loadForDoc).
  let restoring = -1;
  let pollAbort = null;                  // the long poll under way (serveAdd cuts it short to land a kept text)
  let host = null, btn = null, lbl = null;
  let popover = null;        // the watch popover (filewatch_popover.js), made once the button mounts
  let API_STATUS;            // the memoized /api/status payload (or null)
  // boot()'s /api/status request, which a restore under way may wait for too. A failed answer (null) is not kept, so
  // the next document's restore asks again (loadForDoc), and a serve that answers then has its watch used. The panes
  // keep a failed answer too, so asking again goes through their refresh, which fetches anew.
  let statusAsk = null, statusFailed = false;
  function askStatus() {
    const P = window.Panes || {};
    if (statusFailed && P.refreshStatus) return P.refreshStatus();
    return P.probeStatus ? P.probeStatus() : null;
  }
  // An ask again is bounded by 2 s (the panes' refresh has no time limit), so a hung fetch counts as a failed answer
  // and never holds a restore.
  const probeStatus = () => statusAsk || (statusAsk = (statusFailed
    ? Promise.race([askStatus(), sleep(2000).then(() => null)]) : Promise.resolve(askStatus()))
    .catch(() => null).then(s => {
      if (API_STATUS == null) API_STATUS = s;
      if (s == null) { statusAsk = null; statusFailed = true; }
      return s;
    }));
  let docGen = 0;            // bumps on a document switch: whatever awaited
                             // under the old document must not land after. Until this document's lists are loaded, persist() must not write them.
  let serveReady = false;
  let fsReady = false;
  // Stored serve rows this serve refused (a moved root, a restart without --watch-root) stay the user's list.
  let serveUnloaded = [];
  let refusedWarn = null;    // {path, warn}: the serve's last refusal of an add and its warning line (serveAdd)
  // {gen, why}: the stored agent folder this load dropped because its binding refused (setPair). Its own alert says so
  // until a folder is picked or dropped (the one warning line gives way to the next text that lands).
  let folderRefused = null;
  let drainTimer = null;     // fires the queued rebuild once the build ends
  let pendingForce = false;  // the queued rebuild is a trigger's: at once, even on a clean editor (logic.drain)
  let pendingSteps = null;   // ...with the steps its text named
  // The result file: {name, handle, perm, at, error}, written after every loop of this document.
  let result = null;
  let resultSeq = 0, resultQueue = [], resultBusy = false;
  let lastFire = null;       // {file, text}: the trigger the next loop answers
  const SAVE_OK = typeof window.showSaveFilePicker === "function";
  // The agent folder (docs/PAIR_LOOP.md "The protocol"): {name, handle (a directory, readwrite), perm}. go is read
  // there, kscope-state.json, kscope-extra.json and kscope-history/ are written there (pairloop.js), and so are the
  // person's edits.
  let pair = null;
  // Each folder pick (setPair) and drop (dropPair) supersedes the pick before it, which stops at its next await.
  const PICKS = Panes.latest();
  const DIR_OK = typeof window.showDirectoryPicker === "function";
  let diskApplies = 0;       // disk texts applied to the editor: pairloop.js tells the agent's edits from the person's
  let wbConflicts = [];      // the person's edits that could not be written back, one line per file

  const setting = (id) => (window.KSettings ? KSettings.get(id) : undefined);
  // An agent folder polls every 50 ms: its go is a request the agent waits on, and a look is a stat per file (the
  // write-back of the person's typing keeps its own once-a-second pace, WRITEBACK_MS).
  // A hidden tab polls once a second at most, because browsers run a hidden tab's timers no more often than that
  // (Chromium only once a minute after five minutes). It polls at once when it is shown again (visibilitychange).
  const PAIR_MS = 50, WRITEBACK_MS = 1000, HIDDEN_MS = 1000, TICK_PUB_MS = 200;
  let writtenBackAt = 0;
  const intervalMs = () => Math.max(document.hidden ? HIDDEN_MS : 0, pair && pair.perm === "granted" ? PAIR_MS
    : Math.max(250, Number(setting("watch.intervalMs")) || 1000));
  function loop() {
    const t = triggerRow();
    return { autoBuild: !!setting("edit.autoRecompile"),
             immediate: setting("watch.immediate") !== false,
             idleSeconds: Number(setting("edit.idleSeconds")) || 0.2,
             then: String((LE() && LiveEdit.stepNow ? LiveEdit.stepNow() : setting("edit.then")) || ""),
             steps: LE() && LiveEdit.queue ? LiveEdit.queue.steps() : [],
             trigger: t ? t.name : null,
             pair: !!(pair && pair.perm === "granted" && setting("pair.agent") !== false) };
  }
  // The first trigger row: while one exists, nothing else moves the editor.
  const triggerRow = () => entries.find(x => x.trigger) || null;
  // One go trigger per document: while an agent folder is attached and its go row reads (whatever the folder's
  // write grant), the document's serve go stays registered and stored but does not fire, so a save of a go both of
  // them read never builds twice. It fires again once no folder go can (✕, a reload whose folder read is not granted,
  // another document). A deleted folder go still pauses it.
  const pausesServeGo = (x) => !!pair && x.src === "fs" && !!x.trigger && x.name === "go" && x.perm === "granted";
  const goPaused = (e) => e.src === "serve" && !!e.trigger && e.name === "go" && entries.some(pausesServeGo);
  // The folder's go's last fire: the same text at a paused serve go within a poll or two is the one save both read
  // (a serve path inside the folder), so nothing was missed. (Cleared when the folder or the document changes.)
  let folderGo = null;                   // {text, at, pair}
  const SAME_SAVE_MS = 2000;
  const GO_WAIT_MS = 5000;               // how long a pair go waits for a late editor after a reload (fire)
  // A folder file whose first read after a reload has not landed (no editor yet) while the person's typing is held for it
  const unreadHeld = (x) => x.landFirst && x.lastMod == null && x.diskText != null && !x.missing
    && !!window.PairLoop?.personText && PairLoop.personText(x.tab) != null;
  const sameSave = (text, at) => !!folderGo && folderGo.pair === pair && folderGo.text === text &&
    Math.abs(at - folderGo.at) < SAME_SAVE_MS;
  const reqId = (t) => { try { const j = JSON.parse(t); return j && j.id != null && j.id !== "" ? j.id : null; } catch (err) { return null; } };
  // A paused serve go: it holds nothing, and what it read is never run (a later first read of the same text is a
  // baseline). A change, or a request not answered yet, is noted, unless the folder's go already fired that text.
  function pausedRead(e, text, first) {
    e.held = null;
    e.goSkipped = norm(text);
    const PL = window.PairLoop;
    if (first && !(PL && PL.isRequest(text) && (reqId(text) == null || PL.isNew(text)))) return;
    const t = norm(text), now = Date.now();
    if (sameSave(t, now)) return;
    if (e.goChanged && e.goChanged.pair === pair && e.goChanged.text === t) return;   // a re-read keeps the first time
    e.goChanged = { at: now, pair, text: t };
    paint();
  }
  const LE = () => window.LiveEdit || null;
  // Before the page's first /api/status read answers, nothing can build: a build waits for it as for a running one,
  // and the drain sends it once the status lands.
  const busyNow = () => !!(LE() && ((LE().isBusy && LE().isBusy()) || (LE().statusPending && LE().statusPending())));
  const seqNow = () => (LE() && LE().dispatchSeq ? LE().dispatchSeq() : null);
  const dirtyNow = () => (LE() && LE().isDirty ? !!LE().isDirty() : undefined);

  async function idb() {
    // not before this browser's storage is this person's (personstore.js): the folders of the one before go first
    // and never on a stamped page (a person's, or a visitor's preview) where personstore.js did not run
    const shell = document.documentElement;
    if (window.PersonStore) await PersonStore.wait(3000);
    else if (shell.getAttribute("data-kg-person") || shell.getAttribute("data-kg-preview") === "1")
      throw new Error("this browser's storage was not cleared");
    return await new Promise((res, rej) => {
      let req;
      try { req = indexedDB.open("ks-filewatch", 1); } catch (e) { rej(e); return; }
      req.onupgradeneeded = () => { req.result.createObjectStore("handles"); };
      // it lets go when another tab deletes the database, so the next person's wipe never waits for this tab
      req.onsuccess = () => { const db = req.result; db.onversionchange = () => db.close(); res(db); };
      req.onerror = () => rej(req.error);
    });
  }
  async function idbGet(k) {
    try {
      const db = await idb();
      return await new Promise((res, rej) => {
        const r = db.transaction("handles").objectStore("handles").get(k);
        r.onsuccess = () => res(r.result || null); r.onerror = () => rej(r.error);
      });
    } catch (e) { return null; }
  }
  // Whether this browser's storage is someone else's now (personstore.js), or cannot be told to be this page's
  // person's: a stamped page where personstore.js did not run. Such a tab stores nothing more.
  const storageTaken = () => (window.PersonStore ? !PersonStore.mine()
                                                 : !!document.documentElement.getAttribute("data-kg-person"));
  async function idbPut(k, v) {
    try {
      if (storageTaken()) return;
      const db = await idb();
      // and again once the open has answered: someone else's sign-in may have deleted the database meanwhile,
      // and this open made it anew, which must stay empty
      if (storageTaken()) { db.close(); return; }
      await new Promise((res, rej) => {
        const tx = db.transaction("handles", "readwrite");
        tx.objectStore("handles").put(v, k);
        tx.oncomplete = res; tx.onerror = () => rej(tx.error);
      });
    } catch (e) { /* private mode / clone failure: the watch just does not persist */ }
  }

  // Both lists are captured before any await, so a document switch cannot send rows to the next one's keys.
  // A row that waits for a tab another row holds is stored as waiting, so a reload or a document switch never gives
  // it back the tab the person moved away from it.
  const storedWaits = (e) => (!e.tab && e.tabHeld ? { waits: true } : {});
  function persist() {
    if (!docName) return Promise.resolve();
    const name = docName;
    if (serveReady) {
      // `trigger` only when set: an older page reads the same rows.
      const sv = entries.filter(e => e.src === "serve")
        .map(e => Object.assign({ path: e.path, tab: e.tab }, e.trigger ? { trigger: true } : {}, storedWaits(e)));
      for (const u of serveUnloaded) if (!sv.some(x => x.path === u.path)) sv.push(u);
      try {
        if (storageTaken()) { /* someone else's browser now: store nothing */ }
        else if (sv.length) localStorage.setItem(LSKEY(name), JSON.stringify(sv));
        else localStorage.removeItem(LSKEY(name));
      } catch (e) { /* storage unavailable */ }
    }
    if (!fsReady) return Promise.resolve();
    const fs = entries.filter(e => e.src === "fs" && !e.ephemeral)
      .map(e => Object.assign({ name: e.name, tab: e.tab, handle: e.handle }, e.trigger ? { trigger: true } : {},
                              e.fromPair ? { fromPair: true } : {}, storedWaits(e)));
    return idbPut(IDBKEY(name), fs);
  }

  function tabs() {
    const els = Array.from(document.querySelectorAll("#origTabs .file-tab[data-file]"))
      .filter(b => !b.classList.contains("ft-lib"));
    if (els.length) return els.map(b => ({ path: b.dataset.file }));
    const art = window.AppLive && AppLive.artifact ? AppLive.artifact() : null;
    if (!art || !art.data) return [];
    const f = art.data.files && art.data.files[0];
    return [{ path: (f && f.path) || art.data.source_path || basename(art.file || "") || "main" }];
  }
  const tabPaths = () => tabs().map(t => t.path);

  const modelSynced = new WeakMap();
  function modelFor(tab) {
    if (!LE() || !LiveEdit.ensureModel || !window.SrcView || !SrcView.isReady()) return null;
    const ts = tabPaths();
    const path = ts.length === 1 ? ts[0] : tab;
    const k = LiveEdit.ensureModel(path);
    if (!k) return null;
    return { key: k, model: SrcView.ensure(k) };
  }
  function nameOfTab(tab) {
    const e = entries.find(x => x.tab === tab && !x.trigger);
    if (!e) return null;
    const duplicate = entries.some(x => x !== e && x.tab && !x.trigger && x.name === e.name);
    return tabPaths().length > 1 && (e.src === "serve" || duplicate) ? tab : e.name;
  }
  // One editor model, one source row: two rows whose text lands in one model would each take the other's text
  // for typing and write it into their own file. So rows are compared by the model their tab opens (modelFor's
  // choice, which LiveEdit.modelKey names without making it), never by the tab's name: in a one-file document every
  // name opens its one source. A trigger with a tab lands its own text there, so it holds its model too.
  function modelKey(tab) {
    if (!tab) return null;
    const ts = tabPaths();
    const path = ts.length === 1 ? ts[0] : tab;
    const k = LE() && LiveEdit.modelKey ? LiveEdit.modelKey(path) : null;
    return k != null ? k : path;
  }
  // The rows other than `self` that hold the model `tab` opens: one, unless the document's tabs collapsed since they
  // took them (FILE_WATCH.md). `over`: rows about to leave, which give it up.
  function holdersOf(tab, self, over) {
    const k = modelKey(tab);
    if (k == null) return [];
    return entries.filter(x => x !== self && !!x.tab && !(over && over(x)) && modelKey(x.tab) === k);
  }
  // A row takes `tab` unless another row holds its model. The holder gives it up to what the person does by hand (`take`:
  // a file picked, a serve path added, a tab chosen in the list) and, when its own tab was only guessed (assumed), to a
  // row that has the tab by name or as stored. Otherwise this row waits for the person to pick a tab, and `tabHeld` keeps
  // the tab it waits for (the row list's line names the row that holds it then). A folder picked by hand takes the tab as a file picked by hand does, and the
  // restore's serve row takes the tab of the folder files its cleanup removes (`over`). o: {take, guess (this row's tab
  // is a guess), over}.
  const heldBy = (h) => (h.src === "serve" ? "the serve's " : "the local ") + h.name;
  function takeTab(e, tab, o) {
    o = o || {};
    const hs = tab ? holdersOf(tab, e, o.over) : [];
    if (hs.length && !((o.take || hs.every(h => h.assumed)) && !o.guess)) {
      e.tab = null; e.tabHeld = { tab };
      return false;
    }
    hs.forEach((h) => { h.tabHeld = { tab: h.tab }; h.tab = null; h.assumed = false; });
    e.tab = tab || null; e.tabHeld = null;
    // What the tab held when the row took it, which the first read compares with: the pick answers for that text, and
    // anything typed after it is typing the conflict rule decides about.
    const mm = e.tab ? modelFor(e.tab) : null;
    e.took = mm ? { model: mm.model, text: norm(mm.model.getValue()) } : null;
    return true;
  }

  // `steps`: a trigger's text named them (a one-shot step list for this build only).
  function build(steps) {
    if (!LE() || !LiveEdit.recompile) return undefined;
    const bag = LiveEdit.autoBag ? LiveEdit.autoBag() : undefined;
    if (steps && steps.length) return LiveEdit.recompile({ fromAuto: true, launch: bag, then: "perf", steps });
    return LiveEdit.recompile({ fromAuto: true, launch: bag });
  }
  // A trigger's build: one that never starts answers the agent too, or it would wait for nothing.
  function triggerBuild(steps) {
    Promise.resolve(build(steps)).then((r) => {
      if (r === undefined) note("the build did not start: a build was running, or this page cannot build");
    }, (e) => note("the build failed to start: " + String((e && e.message) || e)));
  }

  // A save held for a build goes the moment that build ends: the drain looks each frame, and repaints when it lets
  // the save go, else at its old half-second pace.
  function armDrain() {
    if (drainTimer) return;
    let ticks = 0;
    drainTimer = setInterval(() => {
      drainNow();
      if (!pending) { clearInterval(drainTimer); drainTimer = null; }
      if (!pending || ++ticks % 31 === 0) paint();
    }, 16);
  }

  // false when there is no tab or model yet, so the caller retries later. opt.first: the row's first read (a pick, a
  // reload, a re-add); opt.quiet: apply only, the trigger decides the build.
  const pairAttaching = () => !!(window.PairLoop && PairLoop.attaching && PairLoop.attaching());
  const pairEpoch = () => (window.PairLoop && PairLoop.epoch ? PairLoop.epoch() : 0);
  // One poll that starts after the one under way, if any (tick returns at once while one runs).
  async function servePoll() {
    if (servePolling) return;
    servePolling = true;
    try {
      while (entries.some(e => e.src === "serve")) {
        if (paused) { await nap(500); FWPoll.clearWake(); continue; }
        let j = null;
        const gen = docGen;
        const epoch = pairEpoch();          // (a pick or a drop during the long poll: tick)
        // a text kept while the folder's pair attached (serveAdd) lands with the next reply, so that one comes at once,
        // unless it waits for setPair's read of the folder, which cuts this poll short when it ends
        const kept = () => entries.filter(e => e.src === "serve" && e.attachText);
        const unread = folderUnread;
        const ac = typeof AbortController === "function" ? new AbortController() : null;
        pollAbort = ac;
        const myPoll = ++pollNo, since = serveSeq;
        const asked = syncs.filter(w => w.gen === gen);   // the go reads this ask answers (serveSynced)
        const syncAsk = asked.length > 0 || kept().some(e => e.attachText.sync);   // (or a serve trigger's kept change)
        try {
          const quick = (kept().length && !unread() && !resuming() && restoring !== gen) || afterAttach.length || caughtUp.length ||
            asked.length;
          const r = await fetch(`api/watch?since=${since}&wait=${quick ? 0 : 20}${syncAsk ? "&sync=1" : ""}`,
                                { cache: "no-store", signal: ac ? ac.signal : undefined });
          j = await r.json();
        } catch (e) { j = null; }
        if (pollAbort === ac) pollAbort = null;
        // Pause or a document switch during the long poll makes the reply stale evidence.
        if (paused || gen !== docGen) continue;
        if (ac && ac.signal.aborted) continue;      // cut short for a kept text: ask again at once
        if (!j || !j.ok) { serveQuiet = true; endSyncs(asked); await sleep(3000); continue; }
        // a serve restart starts its sequence again (seen here for ids without a boot, by serveAdd for the rest): ask
        // from its start, since each row registers again with its current text and a floor
        if (typeof j.seq === "number" && j.seq < since) serveSeq = 0;
        // the agent folder's pair is reading its state back (tick): the same events come again on the next poll, and a
        // row a serve restart dropped registers again then, so its text (a go's request) is read once the pair is there.
        // (a trigger's text also waits for setPair's read of the agent folder after the attach, as `hold` below)
        const waits = () => pairAttaching() || pairEpoch() !== epoch;
        if (waits()) { await sleep(100); continue; }
        // A row is live only while the registry holds its id for its path; a serve restart drops the registry, so register
        // again (bringing the current text). Ids carry a per-boot nonce.
        const live = new Map((j.watches || []).map(w => [w.id, w.path]));
        let refused = false;
        const gone = entries.filter(e => e.src === "serve" && live.get(e.id) !== e.path);
        for (const e of gone.filter(x => !x.trigger).concat(gone.filter(x => x.trigger))) {   // the sources first
          if (entries.indexOf(e) < 0) continue;
          if (waits()) break;
          if (!(await serveAdd(e.path, e.tab, e, { readd: true })) && entries.indexOf(e) >= 0) refused = true;
        }
        if (waits()) { await sleep(100); continue; }
        if (paused || gen !== docGen) continue;
        if (serveSeq !== since) continue;   // the serve restarted: this reply came with the old boot's cursor
        runAfterAttach();
        if (typeof j.seq === "number") serveSeq = j.seq;
        // An event whose path is not the row's is not the row's, whatever its id says.
        const rowOf = (ev) => entries.find(x => x.src === "serve" && x.id === ev.id && x.path === ev.path);
        // A trigger lands after the files saved with it, as in a folder poll, whatever order the serve saw them in. A
        // kept text is its row's read before any of the row's events here (the add's floor skips the older ones).
        // A kept text lands with a reply fetched after it was kept, so the sources saved before it come first. A
        // trigger's change waits while Resume catches up or the folder's first read is to come.
        const evs = j.events || [], trig = (ev) => !!(rowOf(ev) || {}).trigger;
        // An event of the save the row's add read is not a change. Only the row's first event above the
        // add's floor can be that save, so the add's pair is spent there (landEv), and a later event in the same batch
        // that has the pair again is a save put back, never the add's.
        const firstAfter = (e) => evs.find(x => rowOf(x) === e && !(e.floor != null && x.seq <= e.floor));
        const sameSave = (e, ev) => !!e.addStamp && ev === firstAfter(e) &&
          ev.mtime_ns === e.addStamp.mtime_ns && ev.size === e.addStamp.size;
        // (a serve trigger's change waits for a batch that checked the files after it was kept: keepForSync)
        const checked = syncAsk && j.synced !== false;
        const ks = kept().filter(e => e.attachText.poll < myPoll && (!e.attachText.sync || checked)),
              hold = resuming() || unread() || restoring === gen;
        const syncOn = entries.some(x => x.src === "serve" && !x.trigger);
        const landEv = (ev) => {
          const e = rowOf(ev);
          if (!e || ev.kind === "removed") return;
          if (e.floor != null && ev.seq <= e.floor) return;   // older than the add's text
          const same = sameSave(e, ev);
          e.addStamp = null;
          if (same) return;
          if (ev.kind === "deleted") { e.missing = true; return; }
          if (ev.kind === "refused") {           // a symlink swap on the serve
            e.missing = true; warn = `${e.name}: ${ev.error || "refused by the serve"}`; return;
          }
          e.missing = false; e.tooLarge = !!ev.too_large;
          if (ev.code === "source_not_utf8") { refuseNotUtf8(e, ev.error); return; }   // a save that lands nothing
          utf8Again(e);
          if (ev.text == null) return;
          if (e.trigger && goPaused(e)) { pausedRead(e, ev.text, false); return; }        // never kept to land later
          if (hold && e.trigger) e.attachText = { text: ev.text, first: false, poll: myPoll };   // a change, kept
          else if (e.trigger && syncOn) keepForSync(e, ev.text, myPoll);
          else onDiskText(e, ev.text);
        };
        // a newer event of the row in this batch is a later save: it lands alone, so one save fires once. An event that the add's pair shows to be the add's own save (sameSave) is not newer, so
        // the kept text lands and that event does not.
        // (a save that is not UTF-8 is newer too, though it lands no text)
        const newer = (e) => evs.some(ev => rowOf(ev) === e && (ev.text != null || ev.code === "source_not_utf8") &&
          !(e.floor != null && ev.seq <= e.floor) && !sameSave(e, ev));
        const landKept = (e) => {
          const w = e.attachText;
          if (!w) return;                    // (a newer save that is not UTF-8 dropped it: refuseNotUtf8)
          e.attachText = null;
          if (!newer(e)) onDiskText(e, w.text, { first: w.first });
        };
        inBatch(() => {
          ks.filter(e => !e.trigger).forEach(landKept);
          evs.filter(ev => !trig(ev)).forEach(landEv);
          if (!hold) ks.filter(e => e.trigger).forEach(landKept);
          evs.filter(trig).forEach(landEv);
        });
        drainNow();
        markTabs(); paint();
        caughtUp = caughtUp.filter(w => (w.after < myPoll ? (w.r(), false) : true));
        // a reply that did not check the files for this ask (busy, or no check in time) is asked again, within the 2 s
        if (j.synced !== false) { serveQuiet = false; endSyncs(asked); }
        // A busy serve, or a refused re-add (a restart without --watch-root): wait instead of spinning.
        // An answer that did not check is asked again after 100 ms, so a serve whose watch thread died (it answers
        // synced: false at once) is not asked back to back while a go waits.
        const wait = busyDelay(j) || (refused ? 3000 : 0) || (j.synced === false ? 100 : 0);
        if (wait) await sleep(wait);
      }
    } finally { servePolling = false; }
  }

  // Registry mutations run one at a time in order; a switch releases the old watches before anything registers, so a
  // late remove can never drop a watch just registered (one watch per path).
  let mutations = Promise.resolve();
  function inOrder(fn) {
    const p = mutations.then(fn);
    mutations = p.then(() => null, () => null);
    return p;
  }
  // Never throws and gives up after 30 s, so one hung request cannot wedge the queue (an add ships up to 2 MiB).
  async function post(body) {
    let r = null, j = null;
    const signal = typeof AbortSignal === "function" && AbortSignal.timeout
      ? AbortSignal.timeout(30000) : undefined;
    try {
      r = await fetch("api/watch", { method: "POST", signal,
        headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      j = await r.json();
    } catch (err) {
      // no answer, or a proxy's 502 or 503: the serve itself is gone
      return { ok: false, error: r ? `HTTP ${r.status}` : String(err), unreachable: !r || r.status === 502 || r.status === 503 };
    }
    return j && typeof j === "object" ? j : { ok: false, error: `HTTP ${r.status}` };
  }

  // The add reply carries the current text: the editor follows from now, or from Resume while paused.
  async function serveAdd(path, tab, again, init) {
    const gen = docGen;
    const gone = () => gen !== docGen || (again && entries.indexOf(again) < 0) || !!(init && init.still && !init.still());
    const j = await inOrder(async () => {
      if (gone()) return null;
      const j = await post({ action: "add", path, name: docName || undefined });
      if (gone() && j.ok && j.watch && !j.existing) {
        // Registered for a document or row that is gone: release it before a later add of the same path runs.
        await post({ action: "remove", id: j.watch.id });
        return null;
      }
      return j;
    });
    if (!j || gone()) return null;
    if (!j.ok || !j.watch) {
      warn = `the serve refused ${basename(path) || "the path"}: ${j.error || "refused"}`;
      refusedWarn = { path, warn };
      // a passing refusal (the serve's open or read failed just now): a restore adds the row again later
      if (init) init.passing = /try again\s*$/.test(String(j.error || ""));
      paint();
      return null;
    }
    // (the warning of an earlier refusal of this path, while it is still the last word, is over once it registers)
    if (refusedWarn && refusedWarn.path === path && warn === refusedWarn.warn) warn = null;
    const w = j.watch;
    const boot = bootOf(w.id);
    if (boot && boot !== serveBoot) { if (serveBoot != null) serveSeq = 0; serveBoot = boot; }
    serveUnloaded = serveUnloaded.filter(u => u.path !== path && u.path !== w.path);
    let e = again || entries.find(x => x.src === "serve" && x.path === w.path);
    const created = !e;                  // (a row the person added before this add stays theirs)
    if (!e) {
      e = { src: "serve", id: w.id, path: w.path, name: w.basename, tab: null,
            perm: "granted", missing: !!w.missing, lastApplied: null, trigger: !!(init && init.trigger) };
      takeTab(e, tab, { over: init && init.over, take: !!(init && init.hand) });   // (one model, one source row)
      entries.push(e);
    }
    if (init && init.restore) e.restored = true;
    e.id = w.id; e.path = w.path; e.missing = !!w.missing;
    e.floor = typeof j.seq === "number" ? j.seq : null;
    // The (mtime, size) of the add's own read. A serve event that carries the same pair is the same save, which this
    // reply already brought. An add whose read saw the file change, or a re-add of an unreadable file,
    // sends no pair.
    e.addStamp = typeof j.mtime_ns === "number" ? { mtime_ns: j.mtime_ns, size: j.size } : null;
    // (a new row whose stored tab another row holds waits for the person's pick, and so does one stored while it
    // waited; a re-add maps again, so a model left free meanwhile has its source back)
    if (!e.tab && !e.trigger && !(created && e.tabHeld)) {
      const m = mapNames([e.name], tabs(), entries.filter(x => x !== e && x.tab).map(x => x.tab))[0];
      const guess = !!(m && m.assumed);
      if (created && init && init.waits) e.tabHeld = { tab: m ? m.tab : null };
      else e.assumed = takeTab(e, m ? m.tab : null, { over: init && init.over, take: !!(init && init.hand), guess }) && guess;
    }
    e.tooLarge = !!j.too_large && j.text == null;
    e.resync = false;
    // (a change kept before a Pause is `resyncKept` until Resume asks again)
    const was = e.attachText || e.resyncKept || null, waited = e.resyncFirst;
    e.attachText = null; e.resyncKept = null;
    if (j.text != null) {
      // Resume's catch-up is a change like any other; a pick, a restore or a re-add is a first read (and stays a change
      // when it replaces a kept change). A restore's first read that waited for Resume stays one while its text is
      // unchanged, also through another Pause, while the person's add made while paused is caught up as a change, also
      // when the restore adds the same path after it.
      const first = (!(init && init.resume) || waited === j.text) && !(was && !was.first);
      if (paused) {                      // registered; the text waits for Resume
        e.resync = true;
        e.resyncFirst = first && init && ((init.restore && created) || init.resume) ? j.text : null;
        // a change kept before the Pause stays kept, with this newer text, in case Resume's re-add cannot read the file
        if (was && !was.first) e.resyncKept = { text: j.text, first: false, poll: was.poll };
      }
      // the agent folder's pair is reading its state back: the text waits for it and lands with the poll's events
      // (servePoll), so a go's request reaches the pair after the files saved before it
      // so does a trigger's during Resume's catch-up, before the folder's first read, or in a restart's re-add: it
      // lands with the poll's next reply, after the sources saved before it
      // and so does a trigger's whose change waits for a sync batch (keepForSync): its text waits in the same wait
      else if (pairAttaching() ||
               (e.trigger && (resuming() || folderUnread() || restoring === docGen || (init && init.readd) || (was && was.fb)))) {
        e.attachText = { text: j.text, first, poll: pollNo, sync: !!(was && was.sync), fb: was && was.fb };
        if (pollAbort) pollAbort.abort();
      }
      else inBatch(() => onDiskText(e, j.text, { first }));
    }
    // A re-add that could not read the file (a watch the serve already holds answers with no text) keeps the change it
    // would have replaced: the change's event was spent, so no later event brings it again.
    else if (was) e.attachText = was;
    persist();
    servePoll();
    return e;
  }
  function serveRemove(e) {
    const id = e.id;                     // the id the row holds NOW
    // The registry drops it on restart anyway.
    return inOrder(() => post({ action: "remove", id }));
  }

  async function pickFiles() {
    if (!SUPPORTED) return;
    const gen = docGen;
    let handles;
    try { handles = await window.showOpenFilePicker({ multiple: true }); }
    catch (e) { return; }                                 // cancelled
    if (gen !== docGen) {                // picked for the document that was left
      warn = "the document changed while the picker was open: pick the files again";
      paint();
      return;
    }
    await adopt(handles.map(h => ({ name: h.name, handle: h })), { persist: true, gen, hand: true });
  }

  // Save to a folder (docs/FILE_WATCH.md "Save to a folder"), for a kernel whose files are only on the serve: the person
  // picks a folder, the page writes the document's files there (each tab's text as the editor holds it, at its relative
  // path), and the watch follows the written files as it follows picked ones. When the folder holds some of them with
  // other text, the person answers first (saveAsk). A browser that cannot write a folder downloads the files instead.
  const { folderOf, folderText, unreadableOf } = window.PairFolder.io;
  const FWS = (typeof window === "object" && window.FileWatchSave) ||
    (typeof module === "object" && module.exports ? require("./filewatch_save.js") : null);
  const FS = FWS.create({
    DIR_OK, LE,
    getPF: () => PF, getDocGen: () => docGen, getDocName: () => docName, getPair: () => pair,
    getEntries: () => entries, getWarn: () => warn, setWarn: (v) => { warn = v; },
    tabPaths, modelFor, sameEntry, sameFile, remove, adopt, paint,
  });
  // A restore with a stored agent folder stops waiting for the browser once the person picks or drops a folder
  // (`race`), so a permission that never answers cannot hold the newer folder's reads: the answer is then null. A
  // wait that starts after such a pick ends at once, since nextPick() waits for the pick after it.
  const raced = (q, race) => (!race ? q : restoreSuperseded === docGen ? Promise.resolve(null)
    : Promise.race([q, nextPick().then(() => null)]));
  // (a row or result file that has gone meanwhile takes the answer unseen)
  function waitAnswer(e, asked, gen) {
    e.perm = "prompt";
    Promise.resolve(asked).then((p) => {
      if (gen !== docGen || e.perm !== "prompt" || !p) return;
      e.perm = p;
      startTimer(); tick();
    }, () => {});
  }
  // queryPermission answers asynchronously: a document switch meanwhile drops the rest, so a handle never lands in another document.
  async function adopt(items, opts) {
    opts = opts || {};
    const gen = opts.gen != null ? opts.gen : docGen;
    // (opts.still: the caller's own check, such as a folder pick that a newer one replaced)
    const live = () => gen === docGen && (!opts.still || opts.still());
    if (!live()) return;
    const rows = mapNames(items.map(i => i.name), tabs(), entries.filter(e => e.tab).map(e => e.tab));
    for (const it of items) {
      const nm = it.rel || it.name;
      // A row it already has stays as it is, whoever's it is. A pick never takes over a row, because each way of
      // merging a pick into a row (its owner, its handle, its grant) opened a new race with the restore, the serve add
      // and Re-allow. So a pick of a file the restore adopted, made while the restore's serve add is in flight, gives
      // way to the document's serve row like the restore's own row does; picking it again afterwards adds it.
      if (entries.some(e => e.src === "fs" && e.name === nm)) continue;
      const m = rows.find(r => r.name === basename(nm));
      let perm = "granted", asked = null;
      try {
        if (it.handle.queryPermission) {
          asked = it.handle.queryPermission({ mode: "read" });
          perm = await raced(asked, opts.race);
        }
      } catch (e) { perm = "granted"; }
      if (!live()) return;
      if (entries.some(e => e.src === "fs" && e.name === nm)) continue;
      const trigger = !!it.trigger;
      // a stored row keeps the tab it was stored with, none included (only a stored row says null), unless a tab now
      // has its name: a trigger turned off is never assumed onto the only tab, where its text would land
      const tabless = trigger || (it.tab === null && !!(m && m.assumed));
      const row = { src: "fs", name: nm, handle: it.handle, tab: null, perm,
                    lastMod: null, lastSize: null, lastApplied: null, missing: false,
                    ephemeral: !opts.persist, trigger, fromPair: !!it.fromPair, byRestore: !!it.byRestore,
                    landFirst: !!it.landFirst };
      // (a file Save to a folder just wrote starts as an in-sync first read leaves it)
      if (it.seed) Object.assign(row, { lastApplied: it.seed.text, lastMod: it.seed.mod, lastSize: it.seed.size,
                                        crlf: it.seed.crlf, diskText: it.seed.disk });
      // (one model, one source row: a file picked by hand takes the tab, any other waits for it)
      const guess = !it.tab && !!(m && m.assumed);
      if (it.waits && !it.tab) row.tabHeld = { tab: m ? m.tab : null };    // stored while it waited for a tab
      else row.assumed = takeTab(row, it.tab || (tabless ? null : m ? m.tab : null), { take: !!opts.hand, guess }) && guess;
      entries.push(row);
      adoptedRows++;
      // a newer pick stopped the restore's wait for this answer: the row waits for Re-allow, or for the answer itself
      if (perm === null) waitAnswer(entries[entries.length - 1], asked, gen);
    }
    if (opts.restore) fsReady = true;    // the stored list is in memory now
    if (opts.persist) await persist();
    if (!live()) return;
    startTimer();
    // a poll under way read the rows before this pick's: the pick reads once it ends. A poll of a document
    // the page has left lands nothing, so it is not waited for: its read may never end.
    while (ticking && tickGen === gen) await sleep(20);
    await tick();
  }

  async function reallow() {
    const gen = docGen, pk = PICKS.now();   // a pick made while a prompt is open is the newer choice
    for (const e of entries.slice()) {
      if (e.src !== "fs" || e.perm === "granted") continue;
      let perm;
      try {
        perm = e.handle.requestPermission
          ? await e.handle.requestPermission({ mode: "read" }) : "granted";
      } catch (err) { perm = "denied"; }
      if (gen !== docGen) return;        // another document's list now
      e.perm = perm;
    }
    if (result && result.perm !== "granted") {
      const r = result;
      let perm;
      try {
        perm = r.handle.requestPermission ? await r.handle.requestPermission({ mode: "readwrite" }) : "granted";
      } catch (err) { perm = "denied"; }
      if (gen !== docGen) return;
      if (perm === "denied") { if (result === r) dropResult(); } else r.perm = perm;
    }
    if (pair && pair.perm !== "granted") {
      const pr = pair;
      let perm;
      try {
        perm = pr.handle.requestPermission ? await pr.handle.requestPermission({ mode: "readwrite" }) : "granted";
      } catch (err) { perm = "denied"; }
      if (gen !== docGen) return;
      if (perm === "denied") { if (pair === pr && pk.live()) dropPair(); }
      else {
        pr.perm = perm;
        // (Re-allow of the folder a restore left waiting completes that restore; any other is a pick)
        if (perm === "granted" && pair === pr && pk.live())
          await setPair(pr.handle, false, { reallow: !!pr.restored });
        if (gen !== docGen) return;
      }
    }
    entries = entries.filter(e => e.perm !== "denied");
    releaseHeld();                       // a trigger the browser refused: what waited for it lands
    await persist();
    if (gen !== docGen) return;
    startTimer();
    await tick();
  }

  async function remove(e) {
    entries = entries.filter(x => x !== e);
    if (e.trigger) releaseHeld();        // the last trigger gone: what waited lands
    if (e.src === "serve") serveRemove(e);   // in order: after an add in flight
    const saved = persist();                 // this document's lists, taken now
    if (!entries.some(x => x.src === "fs")) stopTimer();
    markTabs(); paint();
    await saved;
  }

  // A trigger row. An assumed mapping (a name no tab shares) becomes a signal file, never the
  // main source. With no trigger left, what waited lands as an ordinary change.
  async function setTrigger(e, on) {
    e.trigger = !!on;
    if (e.trigger && e.assumed) { e.tab = null; e.assumed = false; }
    // Its text now is the baseline: a tabless file was never marked read, and its next change must fire.
    if (e.trigger && e.src === "fs" && e.perm === "granted" && e.lastMod == null) {
      try { const f = await e.handle.getFile(); e.lastMod = f.lastModified; e.lastSize = f.size; }
      catch (err) { /* missing: its first read is the baseline */ }
    }
    releaseHeld();
    await persist();
    markTabs(); paint();
  }
  // Paused, it waits for Resume, which calls it again.
  function releaseHeld() {
    if (triggerRow() || paused) return;
    if (pairAttaching()) { later(releaseHeld); return; }
    inBatch(() => {
      for (const x of entries) {
        if (x.held == null) continue;
        const t = x.held;
        x.held = null;
        if (!onDiskText(x, x.diskText ?? t)) x.held = t;
      }
    });
    drainNow();
  }

  // The result file: written whole on each loop (createWritable swaps it in on close, so a reader never sees half).
  function writeResult(rec) {
    if (!result || result.perm !== "granted") return;
    // Another document's loop (it ended after a switch) is not this file's.
    if (rec && rec.kernel && docName && rec.kernel !== docName) return;
    // A trigger is answered by a build that started after it (rec.seq), or by its own note (no seq).
    const answers = !!lastFire && !!rec && (rec.note || (rec.seq != null && rec.seq > lastFire.after));
    const trig = answers ? { file: lastFire.file, text: lastFire.text } : null;
    if (answers) lastFire = null;
    // The handle is taken now: a write still queued at a document switch goes to its own document's file.
    // A newer record supersedes a queued one, except one that answers a trigger: the agent waits for that one.
    const next = { doc: loopDoc(rec, { seq: ++resultSeq, at: Date.now(), kernel: docName, trigger: trig }), r: result };
    resultQueue = resultQueue.filter(x => x.doc.trigger).concat(next);
    if (resultBusy) return;
    resultBusy = true;
    (async () => {
      try {
        while (resultQueue.length) {
          const { doc, r } = resultQueue.shift();
          try {
            const w = await r.handle.createWritable();
            await w.write(JSON.stringify(doc, null, 2) + "\n");
            await w.close();
            r.at = Date.now(); r.error = null;
          } catch (err) {
            r.error = String((err && err.message) || err);
            if (err && err.name === "NotAllowedError") r.perm = "prompt";
          }
          paint();
        }
      } finally { resultBusy = false; }
    })();
  }
  // Nothing built: the agent still gets an answer.
  function note(why) { writeResult({ why, kernel: docName, note: true }); }
  async function setResult(handle, save) {
    if (!handle) return;
    result = { name: handle.name || "result.json", handle, perm: "granted", at: null, error: null };
    if (save && docName) await idbPut(IDBKEY(docName) + "#result", { name: result.name, handle });
    writeResult({ why: "waiting for the first build", kernel: docName });
    paint();
  }
  function dropResult() {
    result = null;
    if (docName) idbPut(IDBKEY(docName) + "#result", null);
    paint();
  }
  async function pickResult() {
    if (!SAVE_OK) return;
    const gen = docGen;
    let h;
    try {
      h = await window.showSaveFilePicker({ suggestedName: "kscope-result.json",
        types: [{ description: "JSON", accept: { "application/json": [".json"] } }] });
    } catch (e) { return; }                               // cancelled
    if (gen !== docGen) {
      warn = "the document changed while the picker was open: pick the result file again";
      paint();
      return;
    }
    await setResult(h, true);
  }

  // The agent folder (docs/PAIR_LOOP.md "The protocol"): one readwrite pick. Its `go` becomes the trigger (created
  // empty when missing), the files its manifest names are watched, and pairloop.js writes the state and the history
  // there.
  async function setPair(handle, save, opts) {
    if (!handle) return;
    // A restore, or the Re-allow that completes one, takes its pick at once, as before the workspace read: the reads
    // that wait for a pick go on in their order (tests/js_filewatch_flows.mjs the reported case). A new pick reads the
    // folder's binding first, so a folder it refuses leaves the attached one and its reads as they were.
    const early = !!(opts && (opts.restore || opts.reallow));
    let gen = docGen, pick = early ? PICKS.begin() : null;
    const pick0 = PICKS.now();
    if (early) { picked(); bindingRead = pick; }
    // A stored folder (a restore, or its Re-allow) whose binding refuses is dropped for this load: its rows came back with
    // it, and its go would be a trigger nobody checked. They go while the binding read still holds the folder's reads, so
    // that go never fires meanwhile. The stored pair stays, because a refusal can be passing (a catalog that did not load,
    // a read that failed), so the next load tries it again. A new pick's refused folder was never adopted, so the
    // attached one stays. Its alert, or a new pick's warning, goes last and only while this pick is the newest.
    // (`lasting`: a folder that never pairs by itself again, so the stored pair goes too and the note shows this once)
    const refuse = async (why, lasting) => {
      let newest = gen === docGen && pick0.live() ? pick0 : null;
      if (newest && early && (!pair || pair.handle === handle)) {
        await dropPairRows();
        if (gen === docGen && pick0.live()) newest = await dropPair(!lasting);
      }
      if (bindingRead === pick) bindingRead = null;
      if (newest && newest.live() && gen === docGen) {
        if (early) folderRefused = { gen, why }; else warn = why;
        paint();
      }
    };
    // the folder's manifests: an agent workspace's binding, else Pair in a folder's project manifest
    let m;
    try { m = await PF.manifests(handle); }
    catch (e) { await refuse(e.message || String(e)); return false; }
    if (early && (gen !== docGen || !pick.live())) { if (bindingRead === pick) bindingRead = null; return; }
    const { binding, project } = m, no = PF.refusal(m, handle);
    if (no) { await refuse(no.why, no.lasting); return; }
    if (bindingRead === pick) bindingRead = null;
    if (!early) { gen = docGen; pick = PICKS.begin(); picked(); }
    // another folder: the old one's rows go with it. The same folder through a new handle (the picker hands out one
    // each time) keeps them, and with them what each last wrote back, so the person's typing still goes to disk.
    const was = pair, keep = !was || was.handle === handle || await sameEntry(was.handle, handle);
    if (gen !== docGen || !pick.live()) return;
    if (!keep) await dropPairRows();
    else if (was && was.handle !== handle) {
      // this pick grants the folder again: a kept row that waited for permission (a reload's) is read now
      for (const e of entries.filter(x => x.fromPair && x.perm !== "granted")) {
        let perm = null;
        try { if (e.handle.queryPermission) perm = await e.handle.queryPermission({ mode: "read" }); }
        catch (err) { /* it keeps waiting */ }
        if (gen !== docGen || !pick.live()) return;      // a newer pick's answer stands
        if (perm) e.perm = perm;
      }
    }
    if (gen !== docGen || !pick.live()) return;
    // the folder's pair starts reading its state back before adoptFolder first reads its go, so the pair the page
    // leaves never answers this folder's request (pairloop.js attach)
    if (window.PairLoop) PairLoop.attach(handle, binding);
    // (the restore's own pair: Re-allow of it, after a refused write, completes the restore rather than a new pick)
    pair = { name: handle.name || "folder", handle, perm: "granted", project };
    folderRefused = null;
    if (opts && opts.restore) pair.restored = true;
    entries.forEach((e) => { delete e.whandle; });
    if (save && docName) await idbPut(IDBKEY(docName) + "#pair", { name: pair.name, handle });
    if (gen !== docGen || !pick.live()) return;
    try {
      // a newer pick (Re-allow's of the same folder too) attaches and reads for itself: attaching again here would move
      // the pair's epoch past the read that newer pick recorded, and the serve poll would wait for a read never to come
      const mine = () => gen === docGen && pick.live() && !!pair && pair.handle === handle;
      // (a restore and Re-allow, which completes one, keep the document's own serve rows)
      await adoptFolder(handle, gen, pick, !!(opts && (opts.restore || opts.reallow)), opts && opts.seeds, binding);
      if (!mine()) return;
      if (window.PairLoop) await PairLoop.attach(handle, binding);
      if (!mine()) return;
      await serveCaughtUp(!!(opts && opts.restore));
      if (!mine()) return;
      if (timer) startTimer();            // the agent folder's interval (PAIR_MS)
      // The folder is read now that its pair is attached (the poll waited meanwhile, tick). go is read as a first read,
      // so a request written while nothing watched it is answered now, with the files written before it (a request
      // runs once per id).
      const t = entries.find(e => e.src === "fs" && e.trigger && e.name === "go");
      if (t && window.PairLoop) { t.lastMod = null; t.lastSize = null; }
      await pollNow(mine);
      if (!mine()) return;
      if (window.PairLoop && PairLoop.sample) PairLoop.sample();
      // Adoption changes readiness even when every source text is unchanged.
      if (window.PairLoop?.flush) await PairLoop.flush();
      if (!mine()) return;
      // the manifest says the kernel as it is now (a folder made in another store names this one from now on)
      if (pair.project) PF.refreshManifest(pair);
      paint();
    } finally {
      // the serve poll lands what it kept once this read is done (a newer pick reads for itself), and a failed adoption
      // lets it go too. A read that never ends holds it, as it holds the whole folder watch. (Both polls also wait
      // while the pair attaches.)
      if (gen === docGen && pick.live() && pair && pair.handle === handle) {
        if (paused) readLater = pick;    // Resume reads the folder for it, after the serve's catch-up
        else readPick = pick;
        if (pollAbort) pollAbort.abort();
      }
    }
  }
  // The folder's go (the trigger) and the files its manifest names. A row of one of those names that reads another file
  // (a separate pick, an earlier folder) gives way to the folder's: the folder is what the agent writes.
  async function sameFile(e, h) { return sameEntry(e.handle, h); }
  async function sameEntry(a, b) {
    try { return !!(a && b && (a === b || (b.isSameEntry && await b.isSameEntry(a)))); }
    catch (err) { return false; }
  }
  async function adoptFolder(dir, gen, pick, restore, seeds, binding) {
    // a newer pick, another document or the page leaving the folder stops this one between its awaits
    const mine = () => gen === docGen && pick.live() && !!pair && pair.handle === dir;
    const project = pair && pair.handle === dir ? pair.project : null;
    const items = [];
    let goH = null;
    try { goH = await dir.getFileHandle("go", { create: true }); }
    catch (err) { warn = "the agent folder has no go and the page could not create one"; }
    if (!mine()) return;
    // (the document's serve go stays: while the folder is attached it is paused)
    // A row this pick keeps is marked with it at once, so an older cleanup still removing rows leaves it (dropPairRows).
    let g = entries.find(e => e.src === "fs" && e.name === "go");
    if (g) g.pairPick = pick;
    if (g && goH && !(await sameFile(g, goH))) { await remove(g); g = null; }
    if (!mine()) return;
    // A row the person watched by hand of one of the folder's files joins the folder, and leaves with it at Stop.
    if (!g && goH) items.push({ name: "go", handle: goH, trigger: true, fromPair: true });
    else if (g) { g.fromPair = true; if (!g.trigger) await setTrigger(g, true); }
    if (binding) {
      for (const rel of binding.files) {
        const fh = await (await folderOf(dir, rel, false)).getFileHandle(basename(rel));
        if (!mine()) return;
        for (const existing of entries.filter(e => e.src === "fs" &&
            (e.name === rel || e.name === basename(rel)))) {
          const same = await sameFile(existing, fh);
          if (!mine()) return;
          if (same) { existing.name = rel; existing.fromPair = true; existing.pairPick = pick; }
        }
        items.push({ name: rel, rel, handle: fh, tab: rel, fromPair: true, byRestore: restore });
      }
      await adopt(items, { persist: true, gen, still: mine, hand: !restore });
      return;
    }
    // A project folder (Pair in a folder): the files its manifest names, each on the tab it was written from when this
    // document still has it, else on the tab of its path or name (a kernel made from the folder in another store). A
    // row of that name that reads another file gives way. A restore keeps the document's own serve rows.
    if (project) {
      const ts = tabPaths(), lost = [];
      for (let i = 0; i < project.files.length; i++) {
        const rel = project.files[i], was = (project.tabs || [])[i];
        let tab = ts.indexOf(was) >= 0 ? was : ts.indexOf(rel) >= 0 ? rel : null;
        if (!tab && ts.length === 1 && project.files.length === 1) tab = ts[0];
        if (!tab) { const mm = mapNames([basename(rel)], ts)[0]; tab = mm && mm.tab && !mm.assumed ? mm.tab : null; }
        let fh;
        try { fh = await (await folderOf(dir, rel, false)).getFileHandle(basename(rel)); }
        catch (err) { if (!mine()) return; lost.push(rel); continue; }
        if (!mine()) return;
        let kept = false;
        // this pick keeps or removes each row of the name, so it marks them before its first wait (dropPairRows)
        const rows = entries.filter(e => e.name === rel || (e.name === basename(rel) && tab && e.tab === tab));
        for (const x of rows) x.pairPick = pick;
        for (const x of rows) {
          const same = x.fromPair && x.src === "fs" && await sameFile(x, fh);
          if (!mine()) return;
          if (same) {
            // The folder's own row (a re-pick, a restore) keeps what it read, and its change that waits for go keeps
            // waiting, but a restored first read it held for go is read again as one, so it lands once the editor holds
            // the document. Any other row of the name gives way, a watch of the same file picked by hand included.
            if (x.lastApplied == null && x.held != null) x.held = x.lastMod = x.lastSize = null;
            x.name = rel; x.landFirst = true; if (!restore) x.byRestore = false; kept = true;
            // the pick's handle is the newest grant of the same file: a stored one may wait for permission
            if (x.handle !== fh && pair && pair.perm === "granted") { x.handle = fh; x.perm = "granted"; x.missing = false; }
            continue;
          }
          if (restore && x.src === "serve") { kept = true; continue; }   // the restored document's own serve row stays
          await remove(x);
          if (!mine()) return;
        }
        if (kept || (restore && tab && holdersOf(tab).some(h => h.src === "serve"))) continue;
        items.push({ name: rel, rel, handle: fh, tab, fromPair: true, byRestore: restore, landFirst: true,
                     seed: seeds && seeds[rel] ? seeds[rel] : undefined });
      }
      if (lost.length) warn = "the folder has no " + lost.join(", ") + " any more";
      await adopt(items, { persist: true, gen, still: mine, hand: !restore });
    }
  }
  // The rows the folder brought (its go and sources) leave with it; files picked by hand stay. The sources go first: an
  // agent edit that waited for go leaves with its row instead of landing when the trigger goes. A row that a newer pick
  // of the folder kept meanwhile (adoptFolder marks it with that pick) is the newer pick's now, so a cleanup that pick
  // overtook leaves it, and still removes the rest.
  async function dropPairRows() {
    const rows = entries.filter(x => x.fromPair), owner = new Map(rows.map(e => [e, e.pairPick]));
    for (const e of rows.filter(x => !x.trigger).concat(rows.filter(x => x.trigger)))
      if (e.pairPick === owner.get(e)) await remove(e);
  }
  // (keepStored: for this load only, so the next load tries the stored folder again). It answers with its own pick, the
  // cancel of any under way, which a newer pick then supersedes.
  async function dropPair(keepStored) {
    pair = null; picked();
    const own = PICKS.begin();
    if (!keepStored) folderRefused = null;
    if (pollAbort) pollAbort.abort();    // a text kept for the folder's read lands now
    entries.forEach((e) => { delete e.whandle; });
    setConflicts([]);
    if (docName && !keepStored) idbPut(IDBKEY(docName) + "#pair", null);
    if (window.PairLoop) PairLoop.attach(null);
    await dropPairRows();
    if (timer) startTimer();              // back to watch.intervalMs for the files picked by hand
    paint();
    return own;
  }
  // The agent folder's own files (webui/pairfolder.js): its manifests, Pair in a folder's pick and its pass, the agent
  // workspace, and Stop. ctx is all it reads of the watch and asks of it (pairfolder.js says what each one is).
  const PF = window.PairFolder.create({
    doc: () => ({ name: docName, gen: docGen }),
    pair: () => pair,
    attach: (dir, opts) => setPair(dir, true, opts),
    detach: () => dropPair(),
    loadDoc: () => loadForDoc(),
    docFiles: () => FS.docFiles(),
    newPass: () => FS.newPass(),
    passLive: (op) => FS.passLive(op),
    writeProject: (dir, gen, op) => FS.saveRun(dir, null, gen, op, "pair"),
    passWarn: (text) => FS.saveWarn(text),
    warn: (text) => { warn = text; paint(); },
    paint: () => paint(),
    unsaved: () => unsaved(),
    writeBack: () => writeBack(docGen),
  });
  // The folder's rows whose typing the folder does not hold (Stop asks before it leaves them only here).
  const unsaved = () => entries.filter((e) => {
    if (!e.fromPair || e.trigger || !e.tab || e.lastApplied == null) return false;
    const mm = modelFor(e.tab);
    return !!mm && norm(mm.model.getValue()) !== e.lastApplied;
  }).map(e => e.name);

  // Nothing lands and nothing builds until Resume, which catches up once and lets the edit loop decide the build.
  function setPaused(v) {
    v = !!v;
    if (v !== paused) {
      paused = v;
      // a text kept while the folder's pair attached waits for Resume like any other, which asks for the newest
      // (a kept first read stays one, unless its text changes before Resume asks again: serveAdd)
      if (paused) entries.forEach(e => {
        if (!e.attachText) return;
        e.resyncFirst = e.attachText.first ? e.attachText.text : null;
        // (kept for a re-add on Resume that cannot read the file; a plain kept text then, with no sync wait)
        e.resyncKept = { text: e.attachText.text, first: e.attachText.first, poll: e.attachText.poll };
        e.attachText = null; e.resync = true;
      });
      if (paused) { pauseGen++; endSyncs(syncs); }   // the go waiting for the serve lands nothing: Resume reads it
      if (!paused) { FWPoll.wake(); resume(); }
    }
    paint();
  }
  async function resume() {
    const gen = docGen;
    // Asking again brings the newest text and a floor that skips older events.
    // the serve sources, then the picked files, then the serve triggers: a trigger's catch-up lands them with it
    const rows = entries.filter(x => x.src === "serve" && x.resync);
    const readd = async (list) => {
      for (const e of list) {
        if (paused || gen !== docGen) return false;
        await serveAdd(e.path, e.tab, e, { resume: true });
      }
      return !paused && gen === docGen;
    };
    // (a go saved while paused comes as the poll's event, which waits until this ends)
    if (resumesGen !== gen) { resumesGen = gen; resumes = 0; resumeReads = 0; }
    resumes++; resumeReads++;
    let read = false;
    const readDone = () => { if (!read) { read = true; if (resumesGen === gen) resumeReads--; } };
    try {
      if (!(await readd(rows.filter(x => !x.trigger)))) return;
      releaseHeld();                     // a trigger removed while paused
      // the serve sources saved while paused come as the poll's events: one batch lands them before a folder's go is
      // read below (the triggers' wait for this Resume)
      await serveCaughtUp();
      if (paused || gen !== docGen) return;
      // picked files catch up (after a tick under way); a held rebuild drains. A pick whose read ran while paused is
      // read now, as setPair would have.
      const late = () => readLater === PICKS.now() && !!pair && !paused && gen === docGen;
      const wasLate = late();
      // (a restore under way reads the picked files itself when it ends)
      await pollNow(wasLate ? late : () => !folderUnread() && !paused && gen === docGen && !restoreHolds());
      readDone();
      if (wasLate && late()) readPick = PICKS.now();
      await readd(rows.filter(x => x.trigger));
    } finally {
      readDone();
      if (resumesGen === gen) resumes--;
      if (pollAbort) pollAbort.abort();  // a trigger's change it kept lands now
    }
  }

  // Every await re-checks the document: a restore outliving its document must not touch the next one.
  async function loadForDoc() {
    const name = (LE() && LiveEdit.artifactName) ? LiveEdit.artifactName() : null;
    const model = modelFor(tabs()[0]?.path)?.model;
    // The first build can rename the document while retaining its editor model. Conversely,
    // opening the original and its live artifact can replace the model under the same compile name.
    if (model) FWSync.resetSourceWrites(model, window.AppLive?.artifact()?.file);
    if (name === docName) { markTabs(); paint(); return; }
    // Its last record says the page moved on (a rename, another kernel), so an agent waiting on a trigger gets an answer.
    if (docName && result) note(`the page left ${docName}${name ? " for " + name : ""}: no more results here`);
    // Hidden watches would keep files polled and hold slots of the serve's cap (64); their list stays stored.
    const leaving = entries.filter(e => e.src === "serve");
    docName = name; docGen++; serveReady = false; fsReady = false; serveUnloaded = []; restoreLeft = 0;
    endSyncs(syncs);
    entries = []; pending = false; pendingSeq = null; warn = null; lastChangeAt = null; FS.clearAsk();
    pendingForce = false; pendingSteps = null; result = null; lastFire = null;
    // the agent folder is the document's too: its last picture says the page left (pairloop.js detach)
    pair = null; wbConflicts = [];
    if (window.PairLoop) PairLoop.attach(null);
    stopTimer();
    leaving.forEach((e) => { serveRemove(e); });
    if (!name) { paint(); return; }
    const gen = docGen;
    // Read both stores before anything persists, so restoring handles cannot wipe the serve list.
    let sv = [];
    try { sv = JSON.parse(localStorage.getItem(LSKEY(name)) || "[]"); } catch (e) { sv = []; }
    // The serve rows are counted before the first await, so a folder picked at any point of the restore finds them
    // still to register (restoreHolds, serveCaughtUp).
    const stored = Array.isArray(sv) && sv.length > 0;
    const rows = stored ? sv.filter(s => s) : [];
    restoreLeft = rows.length;
    let addsDone = () => {};
    if (rows.length) restoreAdds = { gen, p: new Promise(r => { addsDone = r; }) };
    const saved = await idbGet(IDBKEY(name));
    if (gen !== docGen) return;
    // The agent folder needs readwrite again after a reload too: `prompt` joins the same Re-allow.
    const pk = PICKS.now();               // (a pick made meanwhile is the newer choice: Re-allow)
    const ps = DIR_OK ? await idbGet(IDBKEY(name) + "#pair") : null;
    if (gen !== docGen) return;
    if (ps && ps.handle) {
      restorePending = gen; restoreGranted = false;
      // (a folder picked or dropped meanwhile is the newer choice, so the restore stops waiting for this answer)
      let granted = true;
      try {
        granted = !ps.handle.queryPermission ||
          (await Promise.race([ps.handle.queryPermission({ mode: "readwrite" }), nextPick().then(() => null)])) === "granted";
      } catch (e) { granted = true; }
      if (gen !== docGen) return;
      restoreGranted = granted;
    }
    const hasSaved = Array.isArray(saved) && saved.length > 0;
    // A stored list this browser cannot restore is never written.
    if (!hasSaved) fsReady = true;
    else if (SUPPORTED)
      await adopt(saved.map(s => ({ name: s.name, handle: s.handle, tab: s.tab, trigger: !!s.trigger,
                                    fromPair: !!s.fromPair, byRestore: true, waits: !!s.waits })),
                  { persist: true, gen, restore: true, race: restorePending === gen });
    if (gen !== docGen) return;
    // The result file needs readwrite again after a reload: `prompt` asks through Re-allow.
    const rs = SAVE_OK ? await idbGet(IDBKEY(name) + "#result") : null;
    if (gen !== docGen) return;
    if (rs && rs.handle) {
      let perm = "granted", asked = null;
      try {
        if (rs.handle.queryPermission) {
          asked = rs.handle.queryPermission({ mode: "readwrite" });
          perm = await raced(asked, restorePending === gen);
        }
      } catch (e) { perm = "granted"; }
      if (gen !== docGen) return;
      if (perm !== "denied") result = { name: rs.name, handle: rs.handle, perm: perm || "prompt", at: null, error: null };
      // an answer a newer pick cut short still lands when it comes, or Re-allow asks
      if (perm === null) waitAnswer(result, asked, gen);
    }
    const watchOn = () => !!(API_STATUS && API_STATUS.watch && API_STATUS.watch.enabled);
    // A stored row the serve refused for a passing reason ("try again") is added again after the restore, with a
    // backoff, until it registers or is refused for a lasting reason. It stays in serveUnloaded meanwhile,
    // so it stays stored.
    const again = [];
    // (a retry's add stands only while its row is still unloaded, since one the person added, or added and removed,
    // during the retry's wait has left it, and while no file the person picked since has its name or its tab: a retry
    // gives way to what the person chose after the restore, such as an agent folder's own copy of the file)
    const addStored = async (list, retrying) => {
      for (const s of list) {
        if (gen !== docGen) return false;
        let ok;
        const init = Object.assign({}, s, { restore: true }, retrying ? { still: () =>
          serveUnloaded.some(u => u.path === s.path) &&
          !entries.some(x => x.src === "fs" && !(s.trigger && basename(s.path) === "go" && pausesServeGo(x)) &&
            (x.name === basename(s.path) || (!!s.tab && !!x.tab && modelKey(x.tab) === modelKey(s.tab)))) } : {},
          // the folder's restored files the cleanup below removes give the serve row their tab: for a trigger,
          // only the one of its name
          { over: x => x.src === "fs" && x.fromPair && !x.trigger && x.byRestore && (!s.trigger || x.name === basename(s.path)) });
        try { ok = await serveAdd(s.path, s.tab, null, init); }
        finally { if (gen === docGen) restoreLeft--; }
        // the document's serve row stays, so the folder's file of that name, adopted by the restore's own read of the
        // folder when the folder came first, goes. So does a folder file on a serve source's tab (a one-file kernel's
        // source of another name): two rows on one tab would write the serve's text over that file. A folder the
        // person picked meanwhile is the newer choice: its file replaces the serve row, as after the restore.
        const want = ok && (ok.tab || (ok.tabHeld && ok.tabHeld.tab));
        // (a serve row stored while it waited leaves the folder's file the person gave its tab to)
        const same = !ok || gen !== docGen || (s.waits && !ok.tab) ? []
          : entries.filter(x => x.src === "fs" && x.fromPair && !x.trigger &&
              (x.name === ok.name || (!ok.trigger && !!want && !!x.tab && modelKey(x.tab) === modelKey(want))));
        if (same.some(x => !x.byRestore)) await remove(ok);
        else for (const x of same) await remove(x);
        if (!ok && gen === docGen && s.path) {
          if (!retrying)
            serveUnloaded.push(Object.assign({ path: s.path, tab: s.tab || null }, s.trigger ? { trigger: true } : {},
                                             s.waits ? { waits: true } : {}));
          if (init.passing) again.push(s);
        }
      }
      return gen === docGen;
    };
    // (a row the person added meanwhile has left serveUnloaded, and a document switch ends the retries in addStored)
    const retry = (ms) => setTimeout(async () => {
      const list = again.splice(0).filter(s => serveUnloaded.some(u => u.path === s.path));
      if (list.length && (await addStored(list, true)) && again.length) retry(Math.min(ms * 2, 30000));
    }, ms);
    const triggers = rows.filter(s => s.trigger), sources = rows.filter(s => !s.trigger);
    // The serve triggers come first, so the other rows' first reads already wait for them. With a stored agent folder,
    // the serve sources come before the folder instead, because its first read can run its go: a source the agent
    // saved while the page was away lands with that go. They wait for it as for a trigger, also when no go row was
    // stored, since the folder brings its go back (restoreSources). Its serve triggers come after it, so a request
    // written in one meanwhile is read once the folder's pair is there. This needs the serve's status: a probe still
    // under way, or an ask again after a failed one, holds the folder for at most 2 s when a go row came back with the
    // picked files, and otherwise the folder comes first.
    const folder = !!(ps && ps.handle && pk.live());
    let asked = false;                   // (a restore asks again once: a hung ask must not cost it twice)
    if (folder && triggerRow() && stored && API_STATUS == null) {
      asked = API_STATUS === null;
      await Promise.race([probeStatus(), sleep(2000)]);
      if (gen !== docGen) return;
    }
    const first = folder && pk.live() && API_STATUS !== undefined && watchOn();
    if (first) {
      restoreSources = gen;
      if (!(await addStored(sources))) return;
    }
    if (folder && pk.live()) {
      let perm = "granted";
      try {
        if (ps.handle.queryPermission) {
          perm = await Promise.race([ps.handle.queryPermission({ mode: "readwrite" }), nextPick().then(() => null)]);
        }
      } catch (e) { perm = "granted"; }
      if (gen !== docGen) return;
      // (the stored folder only: the rest of the restore, such as the serve triggers, goes on; a serve row restored
      // above is the document's, and a same-named file in the folder does not replace it as a new pick would)
      if (pk.live()) {
        if (perm === "granted") {
          // A folder the person picks or drops meanwhile is the newer choice: the restore goes on without waiting
          // for this one's state read, which may never end, and holds only while serve rows are left to register.
          await Promise.race([setPair(ps.handle, false, { restore: true }), nextPick()]);
        }
        else if (perm !== "denied") {
          pair = { name: ps.name, handle: ps.handle, perm, restored: true };   // (Re-allow completes this restore)
          readPick = PICKS.now();
        }
      }
      if (gen !== docGen) return;
    }
    // With the agent folder, the serve triggers' texts (a request among them) wait for the end of the restore, which
    // reads the picked files once and only then lets them land (`restoring`), so a request never runs ahead of a
    // source saved before it, in the folder or on the serve.
    try {
      if (pair || restorePending === gen) restoring = gen;   // (a stored folder at denied leaves no pair)
      if (first) { if (!(await addStored(triggers))) return; }
      else {
        // A subject can land before boot()'s probe: never read "no status" as "watch disabled". A probe that failed
        // is asked again.
        if (API_STATUS === undefined || (API_STATUS === null && !asked)) {
          await probeStatus();
          if (gen !== docGen) return;
        }
        if (stored && watchOn() && !(await addStored(triggers.concat(sources)))) return;
      }
      if (gen !== docGen) return;
      // What changed meanwhile lands now, and so does a file picked during this read, before the serve triggers it
      // releases: it reads again while a pick added a row since its last read began.
      if (restorePending === gen) {
        restorePending = -1;
        for (let n = -1; n !== adoptedRows && gen === docGen;) { n = adoptedRows; await pollNow(); }
      }
    } finally {
      if (restorePending === gen) restorePending = -1;
      if (restoring === gen) { restoring = -1; if (pollAbort) pollAbort.abort(); }
      if (restoreSources === gen) { restoreSources = -1; releaseHeld(); }   // with no trigger, what waited lands
      addsDone();
    }
    if (gen !== docGen) return;
    // A stored list this serve cannot watch stays stored untouched.
    serveReady = !stored || watchOn();
    persist();
    markTabs(); paint();
    if (again.length) retry(1000);
  }

  const rowAt = (i) => entries[i];
  const popoverActs = {
    pick: () => pickFiles(),
    save: () => FS.saveToFolder(),
    addServe: (path) => serveAdd(path, null, null, { hand: true }),
    refresh: () => { markTabs(); paint(); },
    togglePause: () => setPaused(!paused),
    reallow: () => reallow(),
    remove: (i) => { const e = rowAt(i); if (e) remove(e); },
    trigger: (i) => { const e = rowAt(i); if (e) setTrigger(e, !e.trigger); },
    respick: () => pickResult(),
    resdrop: () => dropResult(),
    pairfolder: () => PF.pairFolder(),
    pairdrop: () => PF.stopPair(),
    stopforce: () => PF.stopPair(true),
    stopcancel: () => { PF.stopCancel(); paint(); },
    saveover: () => FS.saveAnswer("overwrite"),
    savekeep: () => FS.saveAnswer("keep"),
    savecancel: () => FS.saveAnswer("cancel"),
    // a row's tab picked by hand: the row that held the tab's model waits for one
    setTab: async (i, tab) => {
      const e = rowAt(i);
      if (!e) return;
      takeTab(e, tab, { take: true });
      e.assumed = false; e.lastApplied = null; e.lastMod = null; e.lastSize = null;
      await persist();
      markTabs(); paint();
      tick();
    },
  };


  const fw = {
    get entries() { return entries; }, set entries(v) { entries = v; },
    get docName() { return docName; },
    get paused() { return paused; },
    get pauseGen() { return pauseGen; },
    get pending() { return pending; }, set pending(v) { pending = v; },
    get pendingSeq() { return pendingSeq; }, set pendingSeq(v) { pendingSeq = v; },
    get pendingForce() { return pendingForce; }, set pendingForce(v) { pendingForce = v; },
    get pendingSteps() { return pendingSteps; }, set pendingSteps(v) { pendingSteps = v; },
    get lastChangeAt() { return lastChangeAt; }, set lastChangeAt(v) { lastChangeAt = v; },
    get warn() { return warn; }, set warn(v) { warn = v; },
    get timer() { return timer; }, set timer(v) { timer = v; },
    get ticking() { return ticking; }, set ticking(v) { ticking = v; },
    get tickGen() { return tickGen; }, set tickGen(v) { tickGen = v; },
    get docGen() { return docGen; },
    get pair() { return pair; },
    get wbConflicts() { return wbConflicts; }, set wbConflicts(v) { wbConflicts = v; },
    get diskApplies() { return diskApplies; }, set diskApplies(v) { diskApplies = v; },
    get writtenBackAt() { return writtenBackAt; }, set writtenBackAt(v) { writtenBackAt = v; },
    get result() { return result; },
    get restoreGranted() { return restoreGranted; },
    get restoreSources() { return restoreSources; },
    get lastFire() { return lastFire; }, set lastFire(v) { lastFire = v; },
    get folderGo() { return folderGo; }, set folderGo(v) { folderGo = v; },
    get folderRefused() { return folderRefused; },
    get API_STATUS() { return API_STATUS; },
    get host() { return host; }, set host(v) { host = v; },
    get btn() { return btn; }, set btn(v) { btn = v; },
    get lbl() { return lbl; }, set lbl(v) { lbl = v; },
    get popover() { return popover; }, set popover(v) { popover = v; },
    SUPPORTED, DIR_OK, SAVE_OK, WRITEBACK_MS, TICK_PUB_MS, GO_WAIT_MS,
    logic, basename, norm, utf8FileText, decide, drain, minimalEdit, face, attention, tip, saveAskText,
    setting, loop, triggerRow, pausesServeGo, goPaused, unreadHeld, sameSave, pausedRead,
    LE, busyNow, seqNow, dirtyNow, modelFor, nameOfTab, tabs, tabPaths, modelSynced, holdersOf, heldBy,
    build, triggerBuild, armDrain, post, folderOf, sameEntry, later, runAfterAttach,
    folderUnread, resumeHolds, restoreHolds, pairAttaching, pairEpoch, intervalMs, serveSynced,
    note, unsaved, probeStatus, loadForDoc, writeResult, PF, FS,
    markTabs: () => markTabs(), paint: () => paint(), blink: () => blink(),
    writeBack: (g, o, t) => writeBack(g, o, t), onDiskText: (e, t, o) => onDiskText(e, t, o),
    inBatch: (fn) => inBatch(fn), drainNow: () => drainNow(), landPerson: () => landPerson(),
    landKept: () => landKept(), refuseNotUtf8: (e, w, f) => refuseNotUtf8(e, w, f),
    utf8Again: (e) => utf8Again(e),
  };
  FWSync.bind(fw);
  FWPoll.bind(fw);
  window.FileWatch = {
    logic,
    createWorkspace: () => PF.createWorkspace(),
    supported: SUPPORTED,
    pick: pickFiles,
    save: FS.saveToFolder,
    downloadTexts: FS.downloadTexts,
    pause: () => setPaused(true),
    resume: () => setPaused(false),
    open: () => { if (popover) popover.open(); },
    close: () => { if (popover) popover.close(false); },
    // A handle needs getFile() -> {lastModified, size, text()}; not persisted (a fake handle does not structured-clone).
    _adopt: (items) => adopt(items, { persist: false }),
    _tick: tick,
    // A test's fake handles: mark a row the trigger; set the result file (a handle with createWritable()).
    _trigger: (name, on) => { const e = entries.find(x => x.name === name); return e ? setTrigger(e, on) : null; },
    _result: (handle) => setResult(handle, false),
    pickResult,
    // The agent folder (pairloop.js): a stored folder's restore with a test's fake directory handle (its binding check);
    // Pair in a folder, the one pick (the test rigs' __pairIn picks a folder a person paired before); the folder; the
    // watch facts the protocol reads.
    _restorePair: (dir) => setPair(dir, false, { restore: true }),
    pairFolder: () => PF.pairFolder(),
    stopPair: (force) => PF.stopPair(force),
    pollMs: intervalMs,
    pairDir: () => (pair && pair.perm === "granted" ? pair.handle : null),
    pairFilesAdded: (rels) => PF.filesAdded(rels),
    pairDenied: denied,
    diskApplies: () => diskApplies,
    sourceWrites: file => FWSync.sourceWritesOf(file),
    // every watched tab holds what its file last gave it (no typing since)
    inSync: () => entries.every((e) => {
      if (!e.tab || e.lastApplied == null) return true;
      const mm = modelFor(e.tab);
      return !mm || norm(mm.model.getValue()) === e.lastApplied;
    }),
    nameOfTab,
    tabOfName: (name) => { const e = entries.find(x => x.tab && nameOfTab(x.tab) === name); return e ? e.tab : null; },
    mainTab: () => (tabs()[0] || {}).path || null,
    // a rebuild waits for the build in flight to end (not paused): it carries the editor's text and a trigger's steps
    queued: () => pending && !paused,
    syncSources,
    loadSaved,
    covers,
    landPerson,
    paint: () => paint(),
    state: () => {
      const L = loop(), s = snapshot();
      return {
        supported: SUPPORTED, paused, pending, lastChangeAt, warn, doc: docName, savesEnded: FS.getEnded(),
        // (plans: the launch plan files the folder's manifest names, which go's add refuses)
        pair: pair ? { name: pair.name, perm: pair.perm, plans: Object.values(pair.project?.plans || {}).map(x => x.file) }
          : null,
        conflicts: wbConflicts.slice(),
        folder: folderRefused && folderRefused.gen === docGen ? folderRefused.why : null,
        result: result ? { name: result.name, perm: result.perm, at: result.at, error: result.error, seq: resultSeq } : null,
        mode: mode(L.autoBuild, L.immediate), face: s.f, alerts: s.al.map(a => a.kind),
        entries: entries.map(e => Object.assign(
          { src: e.src, name: e.name, tab: e.tab, perm: e.perm,
            missing: !!e.missing, lastApplied: e.lastApplied, trigger: !!e.trigger, waits: e.held != null, kept: e.keptOut != null,
            fromPair: !!e.fromPair, landFirst: !!e.landFirst, restored: !!e.byRestore },
          e.src === "serve" ? { id: e.id, path: e.path, held: !!(e.resync || e.attachText), goPaused: goPaused(e) } : {})),
      };
    },
  };

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", () => boot(popoverActs));
  else boot(popoverActs);
})();
