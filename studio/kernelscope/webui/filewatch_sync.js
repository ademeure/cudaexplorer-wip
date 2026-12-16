// Copyright (c) 2026 Aroun Demeure
"use strict";
// FileWatch disk-to-editor synchronization, undo batching, write-back CAS, and conflict rules.
(function () {
  let fw;
  function bind(h) { fw = h; }

  let batch = null;
  let sourceWrites = [], sourceWriteSeq = 0, sourceWriteModel = null, sourceWriteFile = null;
  let backWriting = Promise.resolve();

  function resetSourceWrites(model, file) {
    if (model !== sourceWriteModel) sourceWrites = [];
    sourceWriteModel = model;
    sourceWriteFile = file;
  }

  function sourceWritesOf(file) {
    return !file || file === sourceWriteFile ? sourceWrites.slice() : [];
  }

  function onDiskText(e, text, opt) {
    opt = opt || {};
    let landNow = false, waits = null, refusedLanded = false, viewMod = null;
    if (!e.trigger) {
      if (!opt.quiet && fw.norm(text) === e.lastWritten) {
        e.diskText = String(text); e.held = null; e.keptOut = null;
        if (e.restore && e.diskText !== e.restore.expected) delete e.restore;
        return true;
      }
      if (fw.norm(text) !== e.lastWritten) delete e.lastWritten;
      if (!opt.quiet) e.crlf = (text.match(/\r\n/g) || []).length * 2 > (text.match(/\n/g) || []).length;
      if (e.restore && String(text) !== e.restore.expected) delete e.restore;
    }
    if (!opt.quiet && !e.trigger) e.diskText = String(text);
    if (!opt.quiet) {
      if (e.trigger && fw.goPaused(e)) { fw.pausedRead(e, text, !!opt.first); return true; }
      if (e.trigger) return fire(e, text, !!opt.first);
      landNow = !!(opt.first && e.landFirst);
      if (e.refusedFirst && fw.norm(text) !== e.refusedFirst.text) e.refusedFirst = null;
      const refused = landNow ? e.refusedFirst : null;
      const PL = window.PairLoop;
      const person = refused ? refused.person : landNow && PL?.personText ? PL.personText(e.tab) : null;
      const own = landNow && opt.mod != null && !!PL?.ownBack?.(e.tab, fw.norm(text), opt.mod);
      const mOn = landNow && person == null && e.tab ? fw.modelFor(e.tab) : null;
      const typed = !!mOn && (PL?.unseen?.() || (own && PL?.sampled?.(e.tab) != null &&
        fw.norm(mOn.model.getValue()) !== PL.sampled(e.tab)));
      const shown = person != null ? person : typed ? fw.norm(mOn.model.getValue()) : null;
      if (landNow && opt.mod != null && (shown == null || shown === fw.norm(text))) viewMod = opt.mod;
      if (shown != null && shown !== fw.norm(text)) {
        if (refused || own) refusedLanded = true; else waits = fw.norm(text);
        text = shown;
      }
      if (!landNow && (fw.triggerRow() || (fw.restoreSources === fw.docGen && e.restored))) {
        const m0 = e.tab ? fw.modelFor(e.tab) : null;
        if (m0 && fw.norm(m0.model.getValue()) === fw.norm(text)) {
          e.lastApplied = fw.norm(text); fw.modelSynced.set(m0.model, e.lastApplied);
          e.held = null; e.keptOut = null; return true;
        }
        e.held = fw.norm(text); e.keptOut = null; return true;
      }
    }
    if (!opt.quiet && e.held != null) e.held = fw.norm(text);
    if (!e.tab) return false;
    const mm = fw.modelFor(e.tab);
    if (!mm) { fw.warn = `${e.name}: no editable document for tab ${e.tab}`; return false; }
    e.held = null;
    delete e.restore;
    text = fw.norm(text);
    const read = mm.model.getValue(), editorText = fw.norm(read);
    const L = fw.loop();
    const took = e.took && e.took.model === mm.model ? e.took.text : null;
    const d = opt.agent ? { apply: editorText !== text, pending: fw.pending, build: null, warn: null } : fw.decide({
      diskText: text, editorText, lastApplied: e.lastApplied ?? took,
      autoBuild: L.autoBuild, immediate: L.immediate,
      conflict: String(fw.setting("watch.conflict") || "disk"),
      busy: fw.busyNow(), pending: fw.pending,
    });
    if (landNow) { d.build = null; d.pending = fw.pending; }
    if (!(opt.reoffer && d.kept)) fw.warn = d.warn;
    e.keptOut = d.kept && text !== e.lastApplied ? text : null;
    if (d.apply) {
      if (!writeDisk(e, mm, editorText, text)) return false;
    } else if (editorText === text) {
      e.lastApplied = editorText;
      fw.modelSynced.set(mm.model, editorText);
    }
    if (waits != null) e.held = waits;
    if (viewMod != null && (d.apply || editorText === text)) window.PairLoop?.wroteBack?.(e.tab, text, viewMod);
    if (landNow) e.refusedFirst = null;
    if (refusedLanded) { e.restore = { expected: e.diskText }; writeBack(fw.docGen); }
    if (opt.quiet) return true;
    if (d.apply && d.pending) fw.pendingSeq = fw.seqNow();
    fw.pending = d.pending;
    if (!fw.pending) { fw.pendingSeq = null; fw.pendingForce = false; fw.pendingSteps = null; }
    if (fw.pending) fw.armDrain();
    if (d.build === "now" && fw.dirtyNow() !== false) fw.build();
    return true;
  }

  function writeDisk(e, mm, editorText, text) {
    const before = fw.LE()?.workingTexts?.()?.files;
    sourceWriteModel = fw.modelFor(fw.tabs()[0]?.path)?.model;
    sourceWriteFile = window.AppLive?.artifact()?.file;
    const ed = fw.minimalEdit(editorText, text);
    if (!batch || !batch.sampled) {
      if (window.KPair && KPair.beforeWrite) KPair.beforeWrite(fw.LE()?.workingTexts?.()?.files);
      if (window.PairLoop && PairLoop.sample) PairLoop.sample();
      if (batch) batch.sampled = true;
    }
    const a = mm.model.getPositionAt(ed.start), b = mm.model.getPositionAt(ed.end);
    const range = {
      startLineNumber: a.lineNumber, startColumn: a.column,
      endLineNumber: b.lineNumber, endColumn: b.column,
    };
    if (!SrcView.writeIf(mm.key, { now: true }, ed.text, { range, step: true }).ok) return false;
    e.lastApplied = fw.norm(mm.model.getValue());
    fw.modelSynced.set(mm.model, e.lastApplied);
    const after = fw.LE()?.workingTexts?.()?.files;
    if (before && after) {
      sourceWrites.push({ id: "watch-" + (++sourceWriteSeq), at: Date.now(), before, after });
      if (sourceWrites.length > 50) sourceWrites.shift();
      document.dispatchEvent(new CustomEvent("kscope:watched-source"));
    }
    fw.diskApplies += 1;
    if (batch) batch.applied = true;
    fw.lastChangeAt = Date.now();
    fw.blink();
    return true;
  }

  const sourceRows = () => fw.entries.filter(e => !e.trigger && e.tab && e.perm === "granted");

  async function readWatched() {
    const gen = fw.docGen;
    const rows = sourceRows();
    if (!rows.length) return { state: "unwatched" };
    const read = [];
    for (const e of rows) {
      let raw;
      try {
        if (e.src === "fs") raw = await fw.utf8FileText(await e.handle.getFile(), e.name);
        else {
          const got = await fw.post({ action: "sync", id: e.id });
          if (got.unreachable) return { state: "unreachable" };
          if (!got.ok || typeof got.text !== "string") return { state: "unread", files: [e.name], error: got.error || "" };
          raw = got.text;
        }
      } catch (err) { return { state: "unread", files: [e.name], error: String((err && err.message) || err) }; }
      if (gen !== fw.docGen) return { state: "switched" };
      const mm = fw.modelFor(e.tab);
      if (!mm) return { state: "unread", files: [e.name], error: "its tab has no editor" };
      read.push({ e, mm, raw });
    }
    return { read };
  }

  function covers(files) {
    const rows = sourceRows();
    if (!rows.length) return false;
    const ts = fw.tabPaths();
    if (ts.length === 1) return true;
    const tabOf = (f) => {
      if (ts.indexOf(f) >= 0 || f.indexOf("/") >= 0) return f;
      const same = ts.filter(t => fw.basename(t) === f);
      return same.length === 1 ? same[0] : f;
    };
    const fs = (Array.isArray(files) ? files : [files]).filter(Boolean).map(String);
    return fs.length > 0 && fs.every(f => rows.some(e => e.tab === f || e.tab === tabOf(f)));
  }

  async function loadSaved(replace, files) {
    if (files && !covers(files)) return { state: "unwatched" };
    const got = await readWatched();
    if (got.state) return got;
    const read = got.read;
    const typed = [], held = [];
    for (const r of read) {
      r.now = fw.norm(r.mm.model.getValue()); r.disk = fw.norm(r.raw);
      if (r.now === r.disk) continue;
      if (r.e.held != null) held.push(r.e.name);
      else if (r.e.lastApplied == null || r.now !== r.e.lastApplied) typed.push(r.e.name);
    }
    if (held.length) return { state: "held", files: held };
    if (typed.length && !replace) return { state: "typed", files: typed };
    const landed = [];
    const ok = inBatch(() => read.every((r) => {
      const { e, mm, raw, now, disk } = r;
      e.diskText = raw; e.keptOut = null; e.attachText = null;
      e.crlf = (raw.match(/\r\n/g) || []).length * 2 > (raw.match(/\n/g) || []).length;
      if (disk !== e.lastWritten) delete e.lastWritten;
      if (now === disk) { e.lastApplied = disk; fw.modelSynced.set(mm.model, disk); return true; }
      landed.push(e.name);
      return writeDisk(e, mm, now, disk);
    }));
    if (typed.length) fw.warn = "the saved text replaced your typing · Ctrl/⌘Z restores it";
    fw.markTabs(); fw.paint();
    return ok ? { state: "ready", files: landed, replaced: typed }
      : { state: "unread", files: landed, error: "the editor refused the text" };
  }

  function landKept() {
    if (String(fw.setting("watch.conflict") || "disk") === "keep") return;
    if (fw.pairAttaching()) { fw.later(landKept); return; }
    inBatch(() => fw.entries.forEach(e => {
      if (!e.tab || (e.keptOut == null && e.held == null)) return;
      if (!fw.paused && e.keptOut != null && e.held == null) onDiskText(e, e.keptOut, { quiet: true });
    }));
  }

  function settleBatch() {
    if (!batch || !batch.applied) return;
    batch.applied = false;
    if (window.PairLoop && PairLoop.sample) PairLoop.sample("agent");
  }

  function inBatch(fn) {
    const own = !batch;
    if (own) batch = { sampled: false, applied: false };
    try { return fn(); } finally { if (own) { settleBatch(); batch = null; } }
  }

  function landPerson() {
    const PL = window.PairLoop;
    if (fw.paused || !PL?.personText || !PL.attached?.()) return;
    for (const t of fw.tabPaths()) {
      const want = PL.personText(t), mm = want != null ? fw.modelFor(t) : null;
      if (!mm) continue;
      PL.personDone(t);
      fw.modelSynced.set(mm.model, want);
      const now = fw.norm(mm.model.getValue());
      if (now === want) continue;
      const ed = fw.minimalEdit(now, want);
      const a = mm.model.getPositionAt(ed.start), b = mm.model.getPositionAt(ed.end);
      SrcView.writeIf(mm.key, { now: true }, ed.text, {
        range: { startLineNumber: a.lineNumber, startColumn: a.column, endLineNumber: b.lineNumber, endColumn: b.column },
        step: true,
      });
    }
  }

  function checkRequest(PL, text, e) {
    if (!PL) return true;
    const unsynced = fw.entries.filter(x => {
      if (x.held == null || !x.tab) return false;
      const model = fw.modelFor(x.tab)?.model;
      const previous = fw.modelSynced.get(model) ?? x.lastApplied ?? PL.lastSynced?.(x.tab);
      return !!model && (previous == null ? model.getAlternativeVersionId?.() !== 1
        : fw.norm(model.getValue()) !== previous);
    }).map(x => x.name);
    const lost = (x) => {
      if (x.held == null) return fw.unreadHeld(x) && fw.norm(x.diskText) !== PairLoop.personText(x.tab);
      const m = x.tab ? fw.modelFor(x.tab)?.model : null;
      return !!x.tab && (!m || fw.norm(m.getValue()) !== x.held);
    };
    const verdict = PL.admit(text, unsynced, fw.entries.some(lost));
    if (verdict !== true) {
      if (verdict === "refused") {
        for (const x of fw.entries) if (x !== e && x.held != null) {
          x.restore = { expected: x.diskText }; x.held = null; x.keptOut = null;
        }
        for (const x of fw.entries) if (x !== e && x.held == null && fw.unreadHeld(x))
          x.refusedFirst = { text: fw.norm(x.diskText), person: PairLoop.personText(x.tab) };
        writeBack(fw.docGen);
      }
      return false;
    }
    return true;
  }

  function fire(e, text, first) {
    if (first && e.goSkipped != null && fw.norm(text) === e.goSkipped) return true;
    e.goSkipped = null;
    const PL = !e.tab && window.PairLoop && PairLoop.isRequest(text) ? window.PairLoop : null;
    if (first && !(PL && PL.isNew(text))) { if (PL) PL.request(text); return true; }
    if (PL && e.src === "fs" && fw.entries.some(fw.unreadHeld)) {
      if (e.goWait?.text !== text) e.goWait = { text, at: Date.now() };
      if (Date.now() - e.goWait.at < fw.GO_WAIT_MS) return false;
    }
    e.goWait = null;
    if (fw.pausesServeGo(e)) {
      fw.folderGo = { text: fw.norm(text), at: Date.now(), pair: fw.pair };
      fw.entries.forEach((x) => { if (x.goChanged && fw.sameSave(x.goChanged.text, x.goChanged.at)) x.goChanged = null; });
    }
    if (!checkRequest(PL, text, e)) return true;
    const checkedPair = !!PL?.attached();
    const beforeGo = e.name === "go" ? fw.LE()?.workingTexts?.()?.files : null;
    inBatch(() => {
      for (const x of fw.entries) {
        const incoming = x.held;
        if (x === e || incoming == null || fw.goPaused(x)) continue;
        if (onDiskText(x, incoming, { quiet: true, agent: checkedPair })) {
          x.held = null;
          const on = x.tab ? fw.modelFor(x.tab)?.model : null;
          if (x.src === "fs" && x.lastMod != null && fw.norm(x.diskText) === incoming && on && fw.norm(on.getValue()) === incoming)
            window.PairLoop?.wroteBack?.(x.tab, incoming, x.lastMod);
        }
      }
      if (e.tab) onDiskText(e, text, { quiet: true });
    });
    fw.lastChangeAt = Date.now();
    fw.blink();
    const after = fw.seqNow();
    fw.lastFire = { file: e.name, text: String(text == null ? "" : text).slice(0, 400), after: after == null ? -1 : after };
    settleBatch();
    if (beforeGo && window.PairLoop?.noteSourceChange)
      PairLoop.noteSourceChange(beforeGo, fw.LE()?.workingTexts?.()?.files);
    if (PL && PL.request(text, true) !== "off") return true;
    const steps = !PL && !e.tab && fw.LE() && LiveEdit.queue ? LiveEdit.queue.steps(String(text == null ? "" : text)) : [];
    if (!fw.loop().autoBuild) { fw.note("Auto-build is off: the files landed and nothing built"); return true; }
    if (fw.busyNow()) {
      fw.pending = true; fw.pendingForce = true; fw.pendingSteps = steps; fw.pendingSeq = fw.seqNow();
      fw.armDrain();
      return true;
    }
    fw.pending = false; fw.pendingForce = false; fw.pendingSteps = null; fw.pendingSeq = null;
    fw.triggerBuild(steps);
    return true;
  }

  function drainNow() {
    const L = fw.loop();
    const seq = fw.seqNow();
    const force = fw.pendingForce, steps = fw.pendingSteps;
    const d = fw.drain({
      pending: fw.pending, busy: fw.busyNow(), paused: fw.paused,
      autoBuild: L.autoBuild, immediate: L.immediate, force,
      answered: fw.pendingSeq != null && seq != null && seq !== fw.pendingSeq,
      dirty: fw.dirtyNow(),
    });
    fw.pending = d.pending;
    if (!fw.pending) { fw.pendingSeq = null; fw.pendingForce = false; fw.pendingSteps = null; }
    if (d.build === "now") { if (force) fw.triggerBuild(steps); else fw.build(); }
  }

  async function writableOf(e) {
    if (e.whandle !== undefined) return e.whandle;
    const p = fw.pair;
    let h = null;
    try {
      if (p && p.handle && p.perm === "granted") {
        const c = await (await fw.folderOf(p.handle, e.name, false)).getFileHandle(fw.basename(e.name));
        if (c && (c === e.handle || (c.isSameEntry && await c.isSameEntry(e.handle)))) h = c;
      }
    } catch (err) { h = null; }
    if (fw.pair !== p) return null;
    e.whandle = h; e.wdir = p && p.handle;
    return h;
  }

  async function denied(dir) {
    const p = fw.pair;
    if (p && (p.handle === dir || await fw.sameEntry(p.handle, dir)) && fw.pair === p) { p.perm = "prompt"; fw.paint(); }
  }

  function refuseNotUtf8(e, why, file) {
    e.notUtf8 = { warn: why, mod: file ? file.lastModified : null, size: file ? file.size : null };
    e.attachText = null;
    if (fw.warn !== why) { fw.warn = why; fw.paint(); }
  }

  function utf8Again(e) {
    if (!e.notUtf8) return;
    if (fw.warn === e.notUtf8.warn) fw.warn = null;
    e.notUtf8 = null;
  }

  const notUtf8Reply = (j) => Object.assign(new Error(String(j.error || "the file is not UTF-8")), { name: "SourceNotUtf8" });

  async function replaceDisk(e, text, expected, gen) {
    if (typeof expected !== "string") return false;
    const output = e.crlf ? text.replace(/\n/g, "\r\n") : text;
    if (e.src === "serve") {
      const j = await fw.post({ action: "sync", id: e.id, expected, text: output });
      if (gen === fw.docGen && !j.ok && j.code === "kernel_busy") return "busy";
      if (gen === fw.docGen && !j.ok && j.code === "source_not_utf8") throw notUtf8Reply(j);
      return gen === fw.docGen && !!j.ok;
    }
    const h = await writableOf(e);
    if (!h || gen !== fw.docGen) return null;
    if (await fw.utf8FileText(await e.handle.getFile(), e.name) !== expected || gen !== fw.docGen) return false;
    const w = await h.createWritable();
    try {
      await w.write(output);
      if (gen !== fw.docGen || await fw.utf8FileText(await e.handle.getFile(), e.name) !== expected) { await w.abort(); return false; }
      await w.close();
      return true;
    } catch (err) { try { await w.abort(); } catch (_) { /* closed */ } throw err; }
  }

  async function writeBack(gen, own, tick) {
    const PL = window.PairLoop;
    if (tick && PL?.writing?.()) return;
    if (!own && PL?.attached?.() && fw.entries.some(e => {
      if (e.trigger || !e.tab || e.perm !== "granted") return false;
      const mm = fw.modelFor(e.tab), pub = PL.published(e.tab);
      return !!mm && pub != null && fw.norm(mm.model.getValue()) !== fw.norm(pub);
    })) {
      PL.sample?.();
      if (tick) { await Promise.race([PL.flush(), new Promise(r => setTimeout(r, fw.TICK_PUB_MS))]); return; }
      await PL.flush();
    }
    if (gen !== fw.docGen) return;
    const job = backWriting.then(() => writeBackNow(gen, own));
    backWriting = job.catch(() => {});
    return job;
  }

  async function writeBackNow(gen) {
    if (gen !== fw.docGen) return;
    if (!fw.pair || fw.pair.perm !== "granted") { setConflicts([]); return; }
    const PL = window.PairLoop;
    const out = [];
    for (const e of fw.entries.slice()) {
      if (e.trigger || !e.tab || e.perm !== "granted" || (e.lastApplied == null && !e.restore)) continue;
      const mm = fw.modelFor(e.tab);
      if (!mm) continue;
      const text = fw.norm(mm.model.getValue()), restore = e.restore;
      if (!restore && text === e.lastApplied) continue;
      if (e.keptOut != null && text === e.keptOut) { e.lastApplied = text; e.keptOut = null; }
      if (e.held != null || e.keptOut != null) { out.push(`${e.name}: your edit is not written, a watched change waits`); continue; }
      const pub = PL?.attached?.() ? PL.published(e.tab) : text;
      if (pub == null || fw.norm(pub) !== text) continue;
      try {
        const expected = restore ? restore.expected : e.diskText;
        let replaced;
        e.writing = text;
        try { replaced = await replaceDisk(e, text, expected, gen); } finally { delete e.writing; }
        if (replaced == null) continue;
        if (replaced === "busy") {
          out.push(`${e.name}: your edit is not written yet, its kernel is busy; it is tried again in a moment`);
          continue;
        }
        if (!replaced) {
          if (restore === e.restore) delete e.restore;
          out.push(`${e.name}: your edit is not written, the file changed on disk`);
          continue;
        }
        e.backN = (e.backN || 0) + 1;
        if (gen !== fw.docGen) return;
        if (window.PairLoop?.sample) PairLoop.sample();
        e.lastApplied = text;
        e.lastWritten = text;
        fw.modelSynced.set(mm.model, text);
        e.diskText = e.crlf ? text.replace(/\n/g, "\r\n") : text;
        if (restore === e.restore) delete e.restore;
        if (e.src === "fs") {
          const f = await e.handle.getFile();
          if (await fw.utf8FileText(f, e.name) === e.diskText) {
            e.lastMod = f.lastModified; e.lastSize = f.size; PL?.wroteBack?.(e.tab, text, f.lastModified);
          }
        }
      } catch (err) {
        out.push(`${e.name}: your edit is not written (${String((err && err.message) || err)})`);
        if (err?.name === "NotAllowedError") denied(e.wdir);
      }
    }
    if (gen === fw.docGen) setConflicts(out);
  }

  async function syncSources() {
    const gen = fw.docGen, disk = {}, p0 = fw.pair;
    if (fw.paused) return disk;
    await writeBack(gen, true);
    for (const e of fw.entries.slice()) {
      if (e.trigger || !e.tab || e.perm !== "granted") continue;
      try {
        const file = e.src === "fs" ? await e.handle.getFile() : null;
        const got = file ? null : await fw.post({ action: "sync", id: e.id });
        if (got && got.code === "source_not_utf8") throw notUtf8Reply(got);
        const raw = file ? await fw.utf8FileText(file, e.name) : got.text;
        if (gen !== fw.docGen) return {};
        if (typeof raw !== "string" || fw.entries.indexOf(e) < 0) continue;
        if (file && e.landFirst && e.lastMod == null && e.held == null) {
          if (fw.paused || !fw.pair || fw.pair !== p0 || !inBatch(() => onDiskText(e, raw, { first: true, mod: file.lastModified }))) continue;
          e.lastMod = file.lastModified; e.lastSize = file.size;
        }
        const text = fw.norm(raw), model = fw.modelFor(e.tab)?.model;
        if (text !== e.lastWritten) delete e.lastWritten;
        e.crlf = (raw.match(/\r\n/g) || []).length * 2 > (raw.match(/\n/g) || []).length;
        if (e.restore && raw !== e.restore.expected) delete e.restore;
        disk[fw.nameOfTab(e.tab) || e.name] = text;
        if (model && text === fw.norm(model.getValue())) {
          if (e.lastApplied !== text && window.PairLoop?.sample) PairLoop.sample();
          e.lastApplied = text; e.diskText = raw; e.held = null; e.keptOut = null;
          fw.modelSynced.set(model, text);
          if (file) { e.lastMod = file.lastModified; e.lastSize = file.size; }
        } else if (e.keptOut != null) { e.keptOut = text; e.diskText = raw; }
        else if (text !== e.lastWritten && (e.held != null || (fw.triggerRow() && raw !== e.diskText))) {
          e.held = text; e.diskText = raw;
          if (file) { e.lastMod = file.lastModified; e.lastSize = file.size; }
        }
      } catch (err) {
        if (err?.name === "NotFoundError") e.refusedFirst = null;
        if (err?.name === "SourceNotUtf8" && gen === fw.docGen) refuseNotUtf8(e, err.message);
      }
    }
    return disk;
  }

  function setConflicts(list) {
    if (list.join("\n") !== fw.wbConflicts.join("\n")) { fw.wbConflicts = list; fw.paint(); }
    if (window.PairLoop && PairLoop.setConflicts) PairLoop.setConflicts(list);
  }

  window.FileWatchSync = {
    bind, onDiskText, writeDisk, sourceRows, readWatched, covers, loadSaved,
    landKept, settleBatch, inBatch, landPerson, checkRequest, fire, drainNow,
    writableOf, denied, refuseNotUtf8, utf8Again, notUtf8Reply, replaceDisk,
    writeBack, writeBackNow, syncSources, setConflicts,
    resetSourceWrites, sourceWritesOf,
  };
})();
