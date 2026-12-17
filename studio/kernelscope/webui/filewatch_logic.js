"use strict";
// window.FileWatchLogic: pure parts of webui/filewatch.js (name mapping, conflict decide/drain,
// status formatting, save paths, and ZIP store), loaded before filewatch.js and run in Node too.
(function () {
  const PF_LOGIC = typeof module === "object" && module.exports ? require("./pairfolder.js").logic : window.PairFolder.logic;
  // (utf8FileText: every read of a watched file, never File.text(), which replaces a byte UTF-8 cannot read)
  const { basename, norm, utf8FileText } = PF_LOGIC;

  // One row per distinct name: one tab sharing the base name maps; a document with one tab maps an unmatched name to
  // it as assumed, unless another file (picked with it, or `taken`: already watched) feeds that tab, or two names would
  // share it: then the caller asks.
  function mapNames(names, tabs, taken) {
    const seen = new Set();
    const rows = [];
    const paths = (tabs || []).map(t => (typeof t === "string" ? t : t.path));
    const fed = new Set(taken || []);
    (names || []).forEach((raw) => {
      const name = basename(raw);
      if (!name || seen.has(name)) return;
      seen.add(name);
      const exact = paths.filter(p => p === raw);
      const cands = exact.length ? exact : paths.filter(p => basename(p) === name);
      if (cands.length === 1) fed.add(cands[0]);
      rows.push({ name, cands });
    });
    const loose = rows.filter(r => r.cands.length === 0).length;
    return rows.map(({ name, cands }) => {
      if (cands.length === 1) return { name, tab: cands[0], candidates: cands, assumed: false };
      if (cands.length === 0 && paths.length === 1 && loose === 1 && !fed.has(paths[0]))
        return { name, tab: paths[0], candidates: paths.slice(), assumed: true };
      return { name, tab: null, candidates: cands.length ? cands : paths.slice(), assumed: false };
    });
  }

  // off: nothing builds (like typing). idle: the edit armed LiveEdit's idle timer. now (default): build at once.
  function mode(autoBuild, immediate) {
    if (!autoBuild) return "off";
    return immediate === false ? "idle" : "now";
  }

  // docs/FILE_WATCH.md §4. s = {diskText, editorText, lastApplied, autoBuild, immediate, conflict, busy, pending}.
  function decide(s) {
    const out = { apply: false, warn: null, build: null, pending: !!s.pending };
    if (s.diskText == null) return out;                 // missing / too large
    if (s.editorText === s.diskText) return out;        // in sync
    const typed = s.lastApplied != null && s.editorText != null &&
      s.editorText !== s.lastApplied;
    if (typed && s.conflict === "keep") {
      out.warn = "skipped a disk change: you typed here (keep my typing is on)";
      out.kept = true;
      return out;
    }
    out.apply = true;
    if (typed) out.warn = "the disk replaced your typing · Ctrl/⌘Z restores it";
    if (mode(s.autoBuild, s.immediate) === "now") {
      if (s.busy) out.pending = true; else { out.build = "now"; out.pending = false; }
    } else {
      out.pending = false;
    }
    return out;
  }

  // Fire the one queued rebuild, or drop it. answered: a build started after the change landed (it carries the text).
  // Pause holds the queue as a running build does. force: a trigger queued it, so it builds at once (watch.immediate
  // does not delay a "go") and even when the editor is clean (the agent asked to measure again).
  function drain(s) {
    if (!s.pending) return { build: null, pending: false };
    if (mode(s.autoBuild, s.force || s.immediate) !== "now") return { build: null, pending: false };
    if (s.answered) return { build: null, pending: false };
    if (s.busy || s.paused) return { build: null, pending: true };
    if (s.dirty === false && !s.force) return { build: null, pending: false };
    return { build: "now", pending: false };
  }

  // The serve answered busy at once: back off instead of spinning. 0 = poll again now.
  function busyDelay(j) {
    if (!j || !j.busy) return 0;
    const ms = Number(j.retry_ms);
    return Number.isFinite(ms) && ms > 0 ? ms : 1000;
  }

  // Common prefix and suffix are kept, so the cursor and scroll stay put and the undo entry is small.
  function minimalEdit(from, to) {
    from = String(from == null ? "" : from); to = String(to == null ? "" : to);
    let a = 0;
    const max = Math.min(from.length, to.length);
    while (a < max && from.charCodeAt(a) === to.charCodeAt(a)) a++;
    // Never cut between surrogates, or between \r and \n.
    const hi = (c) => c >= 0xD800 && c <= 0xDBFF;
    const lo = (c) => c >= 0xDC00 && c <= 0xDFFF;
    if (a > 0 && (hi(from.charCodeAt(a - 1)) || from.charCodeAt(a - 1) === 13)) a--;
    let b = 0;
    while (b < max - a && from.charCodeAt(from.length - 1 - b) === to.charCodeAt(to.length - 1 - b)) b++;
    if (b > 0 && (lo(from.charCodeAt(from.length - b)) || from.charCodeAt(from.length - b) === 10)) b--;
    return { start: a, end: from.length - b, text: to.slice(a, to.length - b) };
  }
  function hhmmss(t) {
    const d = new Date(t);
    return [d.getHours(), d.getMinutes(), d.getSeconds()].map(n => String(n).padStart(2, "0")).join(":");
  }
  const files = (n) => (n === 1 ? "1 file" : n + " files");

  function face(s) {
    const n = Math.max(0, Number(s && s.n) || 0);
    if (!n) return { state: "idle", label: "watch" };
    const label = files(n);
    if (s.paused) return { state: "paused", label };
    return { state: s.attention ? "warn" : "ok", label };
  }

  function summary(s) {
    const n = Math.max(0, Number(s && s.n) || 0);
    if (!n) return "nothing watched yet";
    if (s.paused) return "paused · " + files(n);
    const bits = [files(n)];
    if (s.held) bits.push(s.held + " waiting");
    if (s.lastChangeAt) bits.push("last change " + hhmmss(s.lastChangeAt));
    if (s.pending) bits.push("rebuild queued");
    return bits.join(" · ");
  }

  // `pair`: the agent folder ({perm}); `conflicts`: the person's edits that could not be written back (one line each).
  function attention(entries, warn, result, pair, conflicts) {
    const out = [];
    const list = entries || [];
    const ask = askCount(list, result, pair);
    const write = !!((result && result.perm !== "granted") || (pair && pair.perm !== "granted"));
    if (ask) out.push({ kind: "reallow", n: ask,
      text: `After a reload the browser needs your OK to ${write && ask === 1
        ? (pair && pair.perm !== "granted" ? "use the agent folder" : "write the result file")
        : (write ? "use " : "read ") + (ask === 1 ? "the file" : files(ask))} again.` });
    list.forEach(e => {
      if (e.src === "fs" && e.perm !== "granted") return;
      if (e.pausedGo && e.goChangedAt != null)
        out.push({ kind: "gopaused", text: `The serve's go changed at ${hhmmss(e.goChangedAt)} but is paused while the agent folder is attached.` });
      else if (e.missing) out.push({ kind: "missing", text: `${e.name} is missing on disk; it is followed again once it is back.` });
      else if (!e.tab && !e.trigger && e.tabHeld && e.tabHeld.by)
        out.push({ kind: "notab", text: `The ${e.src === "serve" ? "serve's" : "local"} ${e.name} waits for a tab: ` +
          `${e.tabHeld.by} feeds tab ${e.tabHeld.tab}. Picking ${e.tabHeld.tab} in its list moves it here.` });
      else if (!e.tab && !e.trigger) out.push({ kind: "notab", text: `${e.name} needs a tab: pick one in the list.` });
      else if (e.tooLarge) out.push({ kind: "big", text: `${e.name} is over the serve's text cap; its changes are not applied.` });
    });
    (conflicts || []).forEach(c => out.push({ kind: "conflict", text: c }));
    if (warn) out.push({ kind: "warn", text: warn });
    return out;
  }
  // The result file's and the agent folder's re-allow join the files' (one click asks for all).
  function askCount(entries, result, pair) {
    return (entries || []).filter(e => e.src === "fs" && e.perm !== "granted").length +
      (result && result.perm !== "granted" ? 1 : 0) + (pair && pair.perm !== "granted" ? 1 : 0);
  }

  const THEN = { run: "run", time: "time", trace: "CUDA trace", sass_trace: "SASS trace",
                 profile: "NCU profile", ktime: "Warp timeline", last: "rerun last", perf: "multi-perf",
                 all: "everything" };
  const secs = (v) => {
    const n = Number(v);
    return (Number.isFinite(n) && n > 0 ? String(Math.round(n * 10) / 10) : "0.5") + " s";
  };
  function ruleText(s) {
    const then = s && s.then ? (s.then === "perf" && s.steps && s.steps.length
      ? s.steps.map(m => THEN[m] || m).join(" → ") : (THEN[s.then] || String(s.then))) : "";
    // A trigger: the other files wait for it, then one build. With an agent folder, the
    // agent's request builds what it asks, Auto-build or not ("The protocol").
    if (s && s.trigger) {
      const head = `${s.trigger} triggers: the other files wait for it, then land together`;
      if (s.pair) return `${head}; the agent's request builds and runs what it asks.`;
      return s.autoBuild ? `${head} and build at once${then ? ` (then ${then})` : ""}.`
        : `${head}. Auto-build is off, so nothing builds.`;
    }
    if (!s || !s.autoBuild)
      return "Auto-build is off: a change only updates the editor. Press Ctrl/⌘⏎ to build.";
    const head = "Auto-build is on" + (then ? ` (then ${then})` : "");
    if (s.immediate !== false) return head + ": each save builds at once.";
    return head + `: a save builds once the editor has been idle for ${secs(s.idleSeconds)}, as typing does.`;
  }

  function tip(s) {
    const names = (s && s.names) || [];
    if (!names.length) return "Follow files on disk: edit them in your favorite IDE and this pane updates";
    let t = (s.paused ? "Paused: " : "Watching ") + names.join(", ");
    if (s.trigger) t += " · " + s.trigger + " triggers";
    if (s.lastChangeAt) t += " · last change " + hhmmss(s.lastChangeAt);
    if (s.alerts && s.alerts.length) t += " · " + s.alerts[0].text;
    return t;
  }

  // kernelscope-loop@1, the result file an agent reads. rec: LiveEdit's `kscope:loop` detail,
  // or {why} when nothing built; ctx: {seq, at, kernel, trigger}.
  function loopDoc(rec, ctx) {
    rec = rec || {}; ctx = ctx || {};
    return { schema: "kernelscope-loop@1", seq: ctx.seq || 0, at: new Date(ctx.at || 0).toISOString(),
             kernel: rec.kernel || ctx.kernel || null, trigger: ctx.trigger || null,
             built: !!rec.build, build: rec.build || null, steps: Array.isArray(rec.steps) ? rec.steps : [],
             stopped: rec.stopped || null, why: rec.why || null, status: rec.status || "" };
  }

  // Save to a folder (docs/FILE_WATCH.md "Save to a folder"): where each of the document's files goes in the folder.
  // Each path is resolved first ("a/../b" is "b"). A relative path then stays as it is. When one is absolute or climbs
  // out with "..", every path loses the directories they all share, so a one-file document's absolute path becomes its
  // name and absolute paths keep their places beside each other (an include of "../inc/u.h" between them still finds
  // it). A ".." left over becomes a directory named "_up", so nothing lands outside the folder. A path that another file already took
  // (letter case aside, as on macOS and Windows disks) is null.
  function savePaths(paths) {
    const parts = (paths || []).map((p) => {
      let s = String(p == null ? "" : p).replace(/\\/g, "/");
      const drive = /^[A-Za-z]:/.test(s);
      if (drive) s = s.slice(2);
      const abs = drive || s.startsWith("/");
      const segs = [];
      for (const x of s.split("/")) {
        if (!x || x === ".") continue;
        if (x !== "..") segs.push(x);
        else if (segs.length && segs[segs.length - 1] !== "..") segs.pop();
        else if (!abs) segs.push("..");                  // (nothing is above a root)
      }
      return { abs, segs };
    });
    const loose = parts.some(p => p.abs || p.segs[0] === "..");
    let cut = 0;
    if (loose && parts.length) {
      const dirs = parts.map(p => p.segs.slice(0, -1));
      while (dirs.every(d => d.length > cut && d[cut] === dirs[0][cut])) cut++;
    }
    const taken = new Set();
    return parts.map(({ segs }) => {
      const rel = segs.slice(cut).map(x => (x === ".." ? "_up" : x)).join("/");
      if (!rel || taken.has(rel.toLowerCase())) return null;
      taken.add(rel.toLowerCase());
      return rel;
    });
  }
  // The question when the folder already holds some of the files with other text. folder: its name, or none.
  function saveAskText(folder, differ) {
    const n = (differ || []).length, where = folder ? folder + "/" : "the folder";
    return n === 1 ? `${differ[0]} in ${where} holds other text.`
      : `${n} files in ${where} hold other text: ${differ.join(", ")}.`;
  }
  // A .zip that keeps the files' paths (stored, not compressed): the download for a browser that cannot write a
  // folder. files: [{path, text}]; date: the time the entries carry.
  const CRC_TABLE = (() => {
    const t = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
      let c = n;
      for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
      t[n] = c >>> 0;
    }
    return t;
  })();
  function crc32(bytes) {
    let c = 0xffffffff;
    for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
  }
  function zipStore(files, date) {
    const enc = new TextEncoder();
    const d = date || new Date(1980, 0, 1);
    const time = (d.getHours() << 11) | (d.getMinutes() << 5) | (d.getSeconds() >> 1);
    const day = ((Math.max(1980, d.getFullYear()) - 1980) << 9) | ((d.getMonth() + 1) << 5) | d.getDate();
    const ents = (files || []).map(f => {
      const data = enc.encode(f.text == null ? "" : String(f.text));
      return { name: enc.encode(String(f.path)), data, crc: crc32(data) };
    });
    let size = 22;
    ents.forEach(e => { size += 30 + e.name.length + e.data.length + 46 + e.name.length; });
    const out = new Uint8Array(size), v = new DataView(out.buffer);
    let at = 0;
    const u16 = (x) => { v.setUint16(at, x, true); at += 2; };
    const u32 = (x) => { v.setUint32(at, x >>> 0, true); at += 4; };
    const put = (b) => { out.set(b, at); at += b.length; };
    // (version 2.0, bit 11: the names are UTF-8, method 0: stored)
    const common = (e) => { u16(20); u16(0x0800); u16(0); u16(time); u16(day); u32(e.crc); u32(e.data.length);
                            u32(e.data.length); u16(e.name.length); u16(0); };
    ents.forEach(e => { e.at = at; u32(0x04034b50); common(e); put(e.name); put(e.data); });
    const cd = at;
    ents.forEach(e => { u32(0x02014b50); u16(20); common(e); u16(0); u16(0); u16(0); u32(0); u32(e.at); put(e.name); });
    const cdSize = at - cd;
    u32(0x06054b50); u16(0); u16(0); u16(ents.length); u16(ents.length); u32(cdSize); u32(cd); u16(0);
    return out;
  }

  const logic = { basename, mapNames, mode, decide, drain, busyDelay, minimalEdit, norm,
                  hhmmss, face, summary, attention, askCount, ruleText, tip, loopDoc, savePaths, saveAskText, zipStore };
  const EXPORTED = { logic, PF_LOGIC, basename, norm, utf8FileText };
  if (typeof window === "object") window.FileWatchLogic = EXPORTED;
  if (typeof module === "object" && module.exports) module.exports = EXPORTED;
})();
