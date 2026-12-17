"use strict";
// window.FileWatchSave: save-to-folder, save-for-pair project writes, conflict prompts,
// and single/zip download flows extracted from webui/filewatch.js.
(function () {
  function create(ctx) {
    const FL = (typeof window === "object" && window.FileWatchLogic) ||
      (typeof module === "object" && module.exports ? require("./filewatch_logic.js") : null);
    const PF_LOGIC = FL.PF_LOGIC;
    const { basename, norm, utf8FileText } = FL;
    const { savePaths, zipStore } = FL.logic;
    const { folderOf, folderText, unreadableOf } = window.PairFolder.io;
    const {
      DIR_OK, LE, getPF, getDocGen, getDocName, getPair, getEntries,
      tabPaths, modelFor, sameEntry, sameFile, remove, adopt, paint,
    } = ctx;
    let saveAsk = null;        // {gen, op, dir, differ, texts, kind}: the files the folder holds with other text, those texts,
                               // and whether the pass saves ("save") or makes the folder's project for a pair ("pair")
    let saveOp = 0;            // each save moves it on: an older one stops at its next await
    let savesEnded = 0;        // passes that have ended, written, asked or refused (state().savesEnded), so a check reads after one
    // The warning line a save set: the next save takes it down (other warnings stay), and so does a save that worked.
    let saveWarned = null;
    function saveWarn(text) {
      if (ctx.getWarn() != null && ctx.getWarn() === saveWarned) ctx.setWarn(null);
      if (text) ctx.setWarn(text);
      saveWarned = text || null;
      paint();
    }
    // The writes of the passes under way: a newer pass reads the folder only once they have ended, so an older pass's last
    // write never lands after it. (An older pass that is still reading stops at its next step instead.)
    let saveWrites = Promise.resolve();
    // The document's files ({tab, rel, text}), and the tabs with no path in the folder (`lost`: their path is taken).
    function docFiles() {
      const ts = tabPaths(), rels = savePaths(ts), keys = new Set(), out = [], lost = [];
      ts.forEach((tab, i) => {
        const mm = modelFor(tab);
        // (in a one-file document every tab may open its one model)
        if (!mm || keys.has(mm.key)) return;
        if (!rels[i]) { lost.push(tab); return; }
        keys.add(mm.key);
        // an artifact that names no source file has its own name as its one tab (tabs()): its source is saved as a .cu
        const rel = ts.length === 1 ? rels[i].replace(/\.json$/i, ".cu") : rels[i];
        out.push({ tab, rel, text: norm(mm.model.getValue()) });
      });
      return { files: out, lost };
    }
    // A tab's text as the editor holds it right now.
    function textNow(f) {
      if (!f.tab) return f.text;                            // a launch plan the pass writes beside the sources
      const mm = modelFor(f.tab);
      return mm ? norm(mm.model.getValue()) : f.text;
    }
    // How many files a save writes, for the popover's words (LE()?.modelKey names a model without making it).
    function saveCount() {
      if (!window.SrcView || !SrcView.isReady()) return 0;
      const ts = tabPaths(), rels = savePaths(ts), keys = new Set();
      ts.forEach((t, i) => {
        // (a tab LiveEdit opens no model for is not saved, as docFiles finds)
        const k = LE() && LE()?.modelKey ? LE()?.modelKey(ts.length === 1 ? ts[0] : t) : t;
        if (rels[i] && k != null) keys.add(k);
      });
      return keys.size;
    }
    // (a file the folder holds but the page cannot read reads as unreadable, other text, so it is never written over
    // unasked; one that is not UTF-8 reads as its own bytes, so a later version of it is other text again)
    // A row the attached agent folder holds: one it brought, or a file in it that was watched before it was attached. A
    // reload brings the folder's file back, so a save never replaces it. While the folder waits for Re-allow the page
    // cannot look inside it, so every file row counts as the folder's.
    async function ofPair(x) {
      if (x.fromPair) return true;
      const p = getPair();
      if (!p || x.src !== "fs") return false;
      if (p.perm !== "granted") return true;
      try { return await sameEntry(await (await folderOf(p.handle, x.name, false)).getFileHandle(basename(x.name)), x.handle); }
      catch (e) { return false; }
    }
    function saveToFolder() { return savePass().finally(() => { savesEnded++; }); }
    async function savePass() {
      const gen = getDocGen(), op = ++saveOp;
      saveAsk = null;                      // a new save replaces a question still open
      paint();
      const docs = docFiles();
      saveWarn(null);
      if (!docs.files.length) { saveWarn("this document has no source to save yet"); return; }
      if (!DIR_OK) { download(docs); return; }
      let dir;
      try { dir = await window.showDirectoryPicker({ id: "kscope-save", mode: "readwrite" }); }
      catch (e) { return; }                                 // cancelled
      if (gen !== getDocGen()) {
        saveWarn("the document changed while the picker was open: save again");
        return;
      }
      await saveRun(dir, null, gen, op, "save");
    }
    // "overwrite" writes the files the question named, "keep" leaves them as they are (the watch's first read then brings
    // their text into the editor), "cancel" writes nothing.
    function saveAnswer(how) { return answerPass(how).finally(() => { savesEnded++; }); }
    async function answerPass(how) {
      const a = saveAsk;
      saveAsk = null;
      paint();
      if (!a || a.gen !== getDocGen() || a.op !== saveOp || how === "cancel") return;
      if (a.kind === "pair") getPF().busy(a.op, a.dir, "writing the project");
      try { await saveRun(a.dir, { how, texts: a.texts }, a.gen, a.op, a.kind); }
      finally { if (getPF().pickUnderWay()?.op === a.op) getPF().busy(a.op, null, null); }
    }
    // One pass, at the click and again at the answer: the editor's texts and the folder's texts as they are now. A file the
    // folder holds with text of its own that the answer `ans` did not cover (a question still to ask, or a file changed or
    // created since it was asked) stops the pass and asks. An empty file holds nothing to lose, so it counts as missing.
    // Otherwise each file is written (with the editor's text at that moment) or left as it is (it holds that text
    // already, or the answer was Load), and then watched.
    async function saveRun(dir, ans, gen, op, kind) {
      const live = () => gen === getDocGen() && op === saveOp;
      if (!live()) return;
      // (a write that never ends, on a hung disk, holds a later save 10 s at most, and then says so)
      let timer;
      const late = new Promise((r) => { timer = setTimeout(() => r(true), 10000); });
      const hung = await Promise.race([saveWrites.then(() => false), late]);
      clearTimeout(timer);
      if (hung) {
        if (live()) saveWarn("an earlier save is still writing to its folder: save again");
        return;
      }
      if (!live()) return;
      // a pair's folder holds the kernel's saved launch plans too, asked about as its sources are
      const plans = kind === "pair" ? await getPF().planFiles(getDocName()) : null;
      if (!live()) return;
      const { files: srcs, lost } = docFiles();
      if (plans) {
        const taken = srcs.filter(f => PF_LOGIC.PAIR_NAMES.has(f.rel.split("/")[0]) || plans.files.some(p => p.rel === f.rel));
        if (taken.length) {
          saveWarn("cannot pair in a folder: " + taken.map(f => f.rel).join(", ") + " has the name of a file the pair writes");
          return;
        }
      }
      const want = plans ? srcs.concat(plans.files) : srcs;
      const disk = {};
      for (const f of want) {
        disk[f.rel] = await folderText(dir, f.rel);
        if (!live()) return;
      }
      const own = (f) => disk[f.rel] !== null && disk[f.rel] !== "" && disk[f.rel] !== f.text;
      const differ = want.filter(own);
      const covered = (f) => !!ans && Object.prototype.hasOwnProperty.call(ans.texts, f.rel) &&
        ans.texts[f.rel] === disk[f.rel];
      if (differ.some(f => !covered(f))) {
        const texts = {};
        differ.forEach(f => { texts[f.rel] = disk[f.rel]; });
        saveAsk = { gen, op, dir, differ: differ.map(f => f.rel), texts, kind };
        paint();
        return;
      }
      const items = [], failed = [];
      let release;
      const writing = new Promise((r) => { release = r; });
      saveWrites = saveWrites.then(() => writing);
      try {
        for (const f of want) {
          const was = disk[f.rel] == null ? "" : disk[f.rel];
          try {
            const fh = await (await folderOf(dir, f.rel, true)).getFileHandle(basename(f.rel), { create: true });
            if (!live()) return;
            if (own(f) && ans.how !== "overwrite") {             // Load the folder's: its first read lands its text
              items.push({ name: f.rel, rel: f.rel, handle: fh, tab: f.tab, plan: !!f.plan });
              continue;
            }
            const text = textNow(f);                              // typing during the scan included
            if (text !== was) {
              const w = await fh.createWritable();
              try {
                await w.write(text);
                // the last look before the swap: a document switch or a newer save writes nothing, and a file that changed
                // since the pass read it keeps its text
                let now;
                try { now = norm(await utf8FileText(await fh.getFile(), f.rel)); }
                catch (err) { if (err?.name !== "SourceNotUtf8") throw err; now = unreadableOf(err); }   // as folderText reads
                if (!live() || now !== was) {
                  try { await w.abort(); } catch (e) { /* nothing was swapped in */ }
                  if (!live()) return;
                  failed.push(`${f.rel} (it changed on disk meanwhile; save again)`);
                  continue;
                }
                await w.close();
              } catch (err) {
                try { await w.abort(); } catch (e) { /* nothing was swapped in */ }
                throw err;
              }
            }
            // The row starts from the file as written, as an in-sync first read leaves it, so typing done since then
            // stays in the editor. A save that landed after the write is read at once, as a change to that text, so the
            // conflict rule weighs it against the typing.
            const g = await fh.getFile(), raw = await utf8FileText(g, f.rel), same = norm(raw) === text;
            // (a file that kept its CRLF ends keeps them when the person's typing is written back: tick's rule)
            const crlf = (raw.match(/\r\n/g) || []).length * 2 > (raw.match(/\n/g) || []).length;
            const seed = { text, mod: same ? g.lastModified : null, size: same ? g.size : null, crlf, disk: same ? raw : undefined };
            items.push({ name: f.rel, rel: f.rel, handle: fh, tab: f.tab, seed, plan: !!f.plan });
          } catch (err) {
            if (!live()) return;
            failed.push(`${f.rel} (${String((err && err.message) || err)})`);
          }
        }
      } finally { release(); }
      if (!live()) return;
      const why = [];
      if (failed.length) why.push("could not write " + failed.join(", "));
      if (lost.length) why.push("not saved: " + lost.join(", ") + " (its path in the folder is another file's)");
      if (kind === "pair") {
        if (await getPF().written(dir, items, plans.index, gen, op)) saveWarn(why.join("; "));
        return;
      }
      // Rows use complete relative paths. A path that reads another file gives way to the new folder, except when
      // the agent folder holds it.
      const unwatched = [];
      const seen = new Set(), watched = [];
      for (const it of items) {
        if (seen.has(it.name)) { unwatched.push(`${it.rel} (another file has its name)`); continue; }
        seen.add(it.name);
        const rows = getEntries().filter(e => e.name === it.name ||
          (e.name === basename(it.name) && e.tab === it.tab));
        const mine = [], held = [];
        for (const x of rows) {
          mine.push(x.src === "fs" && await sameFile(x, it.handle));
          held.push(await ofPair(x));
        }
        if (!live()) return;
        if (rows.some((x, i) => held[i] && !mine[i])) {
          unwatched.push(getPair() && getPair().perm !== "granted" ? `${it.rel} (the agent folder waits for Re-allow)`
            : `${it.rel} (the agent folder's ${it.name} is watched)`);
          continue;
        }
        // a row that already reads this file starts from it as written too (adopt keeps that row as it is)
        rows.forEach((x, i) => {
          if (mine[i]) x.name = it.name;
          if (mine[i] && it.seed && !x.trigger && x.tab === it.tab)
            Object.assign(x, { lastApplied: it.seed.text, lastMod: it.seed.mod, lastSize: it.seed.size, crlf: it.seed.crlf,
                               diskText: it.seed.disk, keptOut: null, held: null });
        });
        for (const x of rows.filter((x, i) => !mine[i])) await remove(x);
        if (!live()) return;
        watched.push(it);
      }
      await adopt(watched, { persist: true, gen, hand: true, still: () => op === saveOp });
      if (!live()) return;
      if (unwatched.length) why.push("saved but not watched: " + unwatched.join(", "));
      saveWarn(why.join("; "));
    }
    // One file as itself, several as a .zip that keeps their paths.
    function download(docs) {
      const list = docs.files, one = list.length === 1;
      if (docs.lost.length) saveWarn("not saved: " + docs.lost.join(", ") + " (its path is another file's)");
      const blob = one ? new Blob([list[0].text], { type: "text/plain" })
        : new Blob([zipStore(list.map(f => ({ path: f.rel, text: f.text })), new Date())], { type: "application/zip" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      // (named for the kernel, not its working copy)
      const art = window.AppLive && AppLive.artifact ? AppLive.artifact() : null;
      const kernel = (art && art.data && art.data.kernel) || getDocName() || "kernel";
      a.download = one ? basename(list[0].rel) : String(kernel).replace(/[^\w.-]+/g, "_") + ".zip";
      document.body.appendChild(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    }

    // Saved drafts can hold another source layout than the current build. Keep their files available as a download.
    function downloadTexts(files) {
      const entries = Object.entries(files || {}).filter(([, text]) => typeof text === "string");
      const names = entries.map(([path]) => path || (getDocName() || "kernel") + ".cu");
      const paths = savePaths(names);
      const docs = { files: [], lost: [] };
      entries.forEach(([, text], i) => paths[i] ? docs.files.push({rel: paths[i], text}) : docs.lost.push(names[i]));
      if (!entries.length) return false;
      // A JSON map keeps every path and byte when ZIP paths would merge files on a case-insensitive disk.
      if (docs.lost.length) {
        download({ files: [{ rel: "saved-edits.json", text: JSON.stringify(files, null, 2) }], lost: [] });
        return true;
      }
      download(docs);
      return true;
    }
    return {
      saveWarn, docFiles, saveCount, saveToFolder, saveAnswer, saveRun, downloadTexts,
      getAsk: () => saveAsk,
      clearAsk: () => { saveAsk = null; },
      newPass: () => { saveAsk = null; return ++saveOp; },
      passLive: (op) => op === saveOp,
      getEnded: () => savesEnded,
    };
  }
  const API = { create };
  if (typeof window === "object") window.FileWatchSave = API;
  if (typeof module === "object" && module.exports) module.exports = API;
})();
