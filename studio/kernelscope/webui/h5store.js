"use strict";
// What a run's H5 holds, buffer by buffer, and how long it is kept (docs/OUTPUT_PANE.md "What the run's H5 holds").
// Pure helpers shared by the Overview's H5 toolbar (from the run reply) and the H5 explorer's card (from h5_meta). A
// buffer is whole, summary (first N elements), capped (past the server's per-buffer limit) or none, read from what the
// run recorded (serve/run.py reply fields, or serve/run_h5.py file attrs). Nothing here guesses.
(function (root) {
  // bf16 arrives widened to f32 (run_h5 _NP_DTYPE).
  const ESIZE = { f64: 8, i64: 8, u64: 8, f32: 4, i32: 4, u32: 4, bf16: 4,
                  f16: 2, i16: 2, u16: 2, i8: 1, u8: 1 };
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  // one formatter: toLocaleString builds one per call
  const NUM_FMT = new Intl.NumberFormat("en-US");
  const num = (n) => NUM_FMT.format(Number(n));
  // binary units, as the H5 pane's file sizes (fmt.js fmtBytes)
  function fmtSize(n, up = false) {
    if (!(n > 0)) return "0 B";
    const u = ["B", "KiB", "MiB", "GiB", "TiB"];
    let i = 0, v = n;
    while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
    // a bound (`up`: "at most") rounds up, so it is never below the size it bounds
    if (up && i > 0) v = v >= 10 ? Math.ceil(v) : Math.ceil(v * 10) / 10;
    // "8 MiB", never "8.0 MiB", as the serve says its sizes (launch/base.py size_text)
    return (i === 0 ? String(v) : v >= 10 ? v.toFixed(0) : v.toFixed(1).replace(/\.0$/, "")) + " " + u[i];
  }
  // A run file's size is always said plainly in KiB: "7.5 KiB", "1,536 KiB".
  function fmtKiB(n) {
    const k = (Number(n) || 0) / 1024;
    // rounded first, so 10,230 B reads "10 KiB", never "10.0 KiB"
    const tenth = Math.round(k * 10) / 10;
    return (tenth < 10 ? tenth.toFixed(1) : num(Math.round(k))) + " KiB";
  }
  const isInt = (n) => typeof n === "number" && Number.isInteger(n) && n >= 0;

  // A run on Your Modal GPU (the reply's own_gpu, serve/handler.py) staged its rest on the person's own KernelBox,
  // which this server's open cannot reach (fetch_blob is not relayed): its file holds what came back, no more.
  const OWN_REST = "Your Modal GPU keeps the rest, which this server cannot fetch";
  // The side under test: run_h5 writes a compare's last side. A fresh reply carries its file's own read (h5_read,
  // serve/run/execute.py _own_file_read), whose marks say what the reply cannot, such as a cap Saved outputs put on
  // a buffer (fromFile); any other reply is said from its rows until outputpane_insass.js paints the file's marks.
  function fromReply(r) {
    const own = r && r.h5_read;
    if (own && own.ok === true && Array.isArray(own.datasets))
      return fromFile(own, replyRows(r), { fetchTried: false, ownGpu: !!r.own_gpu });
    return replyRows(r);
  }
  function replyRows(r) {
    if (!r) return [];
    const own = !!r.own_gpu;
    const compare = r.mode === "compare" || (r.original && r.patched);
    const outs = compare ? ((r.patched || {}).outputs || []) : (r.outputs || []);
    const roles = {};
    (r.params || []).forEach((p, i) => { if (p && p.kind === "buffer" && p.role) roles[i] = p.role; });
    return outs.filter(Boolean).map((o) => {
      const role = o.role || roles[o.param] || "output";
      const count = isInt(o.count) ? o.count : null;
      // run_h5 skips a buffer with no values, and stores all read_back of them when a compare reply ships a head.
      const shipped = Array.isArray(o.values) ? o.values.length : 0;
      const n = isInt(o.read_back) && shipped ? Math.max(shipped, o.read_back) : shipped;
      const blob = !!(o.full && typeof o.full === "object" && o.full.file);
      let state, kept, reason = "";
      if (!n) { state = "none"; kept = 0; }
      else if (o.full_truncated) { state = "capped"; kept = isInt(o.full_elements) ? o.full_elements : n; }
      else if (blob && (count == null || n < count) && own) { state = "summary"; kept = n; reason = OWN_REST; }
      // A HEAD run holds a glimpse until the full copy comes home on open or download, which can fail: never "whole" before.
      else if (blob && (count == null || n < count)) { state = "fetch"; kept = n; }
      // The reply's length is only a ceiling (write_run_h5 cuts an output with a plan reference to the readback cap);
      // outputpane.js replaces these with the file's own marks (fromFile).
      else if (count != null && n >= count) { state = "whole"; kept = count; }
      else { state = "summary"; kept = n; }
      const es = ESIZE[String(o.elem || "f32")] || 4;
      return { name: String(o.name || "p" + o.param), role: role === "input" ? "input" : "output",
               param: isInt(o.param) ? o.param : null, state, kept, count, reason,
               bytes: (state === "fetch" && count != null ? count : kept) * es };
    });
  }

  // A file older than the count/read_back attrs says "unknown". fetchTried: false for a read that paged nothing home;
  // ownGpu: the run went to Your Modal GPU, so nothing pending comes home.
  function fromMeta(meta, opts) {
    const m = meta || {};
    const tried = !(opts && opts.fetchTried === false), own = !!(opts && opts.ownGpu);
    const ds = m.datasets || [];
    const failed = m.full_fetch_failed || {}, deferred = m.full_fetch_deferred || [];
    // The writer's own record first: a key can lie (input out_y beside output y makes the output out_y__p1).
    const roleOf = (d) => d.buffer_role ? (d.buffer_role === "output" ? "out" : d.buffer_role) : d.role;
    // a per-GPU copy (h5_every_gpu: out_1 of buffer out) shares its buffer's param; the buffers here are GPU zero's
    return ds.filter((d) => d && d.gpu == null && (roleOf(d) === "out" || roleOf(d) === "input")).map((d) => {
      const r = roleOf(d);
      let name = String(d.key);
      if (d.buffer_role) name = name.replace(/__p\d+$/, "");
      if (r === "out") name = name.replace(/^out_/, "");
      let state, reason = "", kept = isInt(d.read_back) ? d.read_back : null;
      const count = isInt(d.count) ? d.count : null;
      // "Saved outputs" left out values the run read back or would fetch: the server's own sentence says so
      // (serve/run_h5.py _saved_attrs, saved_note and saved_by), and an open fetches only up to its cap (`to`)
      const note = typeof d.saved_note === "string" ? d.saved_note : "", by = String(d.saved_by || "");
      const willFetch = d.full_pending && !d.full_error && !failed[d.key] && !own && !tried;
      let to = null;
      if (note && willFetch) { state = "fetch"; to = count != null ? Math.min(d.saved, count) : d.saved; }
      else if (note && !d.full_pending && !d.full_error) state = "saved";
      else if (d.truncated === true) { state = "capped"; kept = isInt(d.stored_elements) ? d.stored_elements : kept; }
      else if (d.full_pending && !d.full_error && !failed[d.key] && own) { state = "summary"; reason = OWN_REST; }
      else if (d.full_pending && !d.full_error && !failed[d.key] && !tried) { state = "fetch"; }
      else if (d.full_pending || d.full_error) {
        // h5_meta already tried to bring the full copy home and did not.
        state = "summary";
        reason = String(failed[d.key] || d.full_error ||
          (deferred.indexOf(d.key) >= 0 ? "out of this open's fetch budget; reopen the file to finish" : "not fetched"));
      }
      else if (count == null || kept == null) state = "unknown";
      else state = kept >= count ? "whole" : "summary";
      const row = { name, role: r === "out" ? "output" : "input", param: isInt(d.param) ? d.param : null,
                    state, kept, count, reason,
                    bytes: isInt(d.nbytes) ? d.nbytes : 0 };
      if (to != null) row.to = to;
      return note && (state === "saved" || state === "fetch") ? Object.assign(row, { note, by }) : row;
    });
  }
  // Plus "not stored" for each buffer the file does not hold, in the reply's order.
  function fromFile(meta, replyBufs, opts) {
    const got = fromMeta(meta, opts), by = {};
    // matched by the buffer's parameter index when both sides know it
    const keyOf = (b) => b.param != null ? "p" + b.param : b.role + ":" + b.name;
    got.forEach((b) => { by[keyOf(b)] = b; });
    const out = [];
    (replyBufs || []).forEach((r) => {
      const k = r.param != null && by["p" + r.param] ? "p" + r.param : r.role + ":" + r.name;
      const b = by[k];
      if (b) { out.push(Object.assign({}, b, { name: r.name, role: r.role })); delete by[k]; }
      else out.push(Object.assign({}, r, { state: "none", kept: 0, bytes: 0, reason: "" }));
    });
    return out.concat(Object.keys(by).map((k) => by[k]));
  }

  // Every buffer the run had, with what its file holds of each: the file's buffer manifest (serve/run_h5.py) names the
  // ones it does not hold, which come back "none". A file older than the manifest lists only what it holds.
  function heldOf(meta) {
    let manifest = ((meta || {}).attrs || {}).buffer_manifest;
    try { if (typeof manifest === "string") manifest = JSON.parse(manifest); } catch (_) { manifest = null; }
    if (!Array.isArray(manifest) || !manifest.length) return fromMeta(meta);
    return fromFile(meta, manifest.filter((b) => b && typeof b === "object").map((b) => ({
      name: String(b.name), role: b.role === "input" ? "input" : "output", param: isInt(b.param) ? b.param : null,
      state: "none", kept: 0, count: null, bytes: 0 })));
  }

  function tally(bufs) {
    const t = { whole: 0, fetch: 0, summary: 0, capped: 0, none: 0, unknown: 0, bytes: 0, stored: 0 };
    (bufs || []).forEach((b) => {
      t[b.state] = (t[b.state] || 0) + 1;
      t.bytes += b.bytes || 0;
      if (b.state !== "none") t.stored++;
    });
    return t;
  }
  // Whether a run reply's .h5 can be downloaded, and why not: the one rule for the Overview's download button.
  function downloadOf(r) {
    if (!r || !r.h5_path) return { ok: false, why: "this run wrote no .h5 (older serve, or the write failed)" };
    const bufs = fromReply(r);
    if (bufs.length > 0 && tally(bufs).stored === 0)
      return { ok: false, why: "nothing to download: no buffer was stored (every readback was off)" };
    return { ok: true, why: "" };
  }
  // What View in page and Download transfer: the file, plus each buffer the GPU server still holds, which comes home
  // first (its missing elements at the stored element size). est: some part is reckoned, not the file's own size.
  function fileSize(bytes, bufs) {
    let n = bytes, est = false;
    (bufs || []).forEach((b) => {
      if (b.state !== "fetch") return;
      est = true;
      // up to the buffer's count, or the cap Saved outputs puts on the fetch
      const to = b.to != null ? b.to : b.count;
      if (to != null && b.kept > 0) n += Math.max(0, to - b.kept) * b.bytes / b.kept;
    });
    return { bytes: n, est };
  }
  const sizeText = (s) => (s.est ? "≈" : "") + fmtKiB(s.bytes);
  // The one size string the run's toolbar and the H5 pane print for a read of the file (h5_meta).
  const fileSizeText = (meta, bufs) => sizeText(fileSize(meta.bytes, bufs));
  // A run whose file the serve no longer has (h5_meta answers 404), the one sentence every view says. It names the
  // setting without claiming it was the cause, since a workspace limit or a delete removes files too.
  const GONE = "This run's file is no longer on the server (Keep previous H5 sets how many earlier runs' files " +
    "are kept). Run it again to see it.";
  /** What a buffer's "in .h5" cell says on hover: the numbers behind it. */
  function markTitle(b) {
    if (b.state === "whole")
      return "every element" + (b.count != null ? " (" + num(b.count) + ")" : "") + ", stored here";
    if (b.state === "fetch" && b.note)
      return "First " + num(b.kept) + " stored here; viewing or downloading the file fetches the first " + num(b.to) +
        " from the GPU server first. A failed fetch keeps this prefix. " + b.note;
    if (b.state === "fetch")
      return "First " + num(b.kept) + " stored here; viewing or downloading the file fetches the full copy from the GPU server first. A failed fetch keeps this prefix.";
    if (b.state === "summary")
      return "the first " + num(b.kept) + (b.count != null ? " of " + num(b.count) : "") + " elements" +
        (b.reason ? "; the full copy was not fetched: " + b.reason : "");
    if (b.state === "capped")
      return "the first " + num(b.kept) + (b.count != null ? " of " + num(b.count) : "") +
        " elements: the server keeps at most this much of one buffer";
    if (b.state === "saved") return b.note;
    if (b.state === "none") return "this buffer is not in the file";
    return "this file does not say how much of the buffer it holds";
  }
  // The one setting that would store this buffer more fully next time; "" when none. id: the Execution pane's control.
  function fixOf(b) {
    if (b.state === "summary" && b.reason) return null;      // whole was asked: the fetch failed
    if (b.state === "summary")
      return { id: "opRetainFull", text: "whole: On next run" };
    // at the most this server saves no choice keeps more, and a plan's own count is the plan's to raise
    if (b.state === "saved") return b.by ? null : { id: "h5sSavedOutputs", text: "Saved outputs" };
    if (b.state === "none")
      return b.role === "input"
        ? { id: "opRbInputs", text: "set input readback" }
        : { id: "opRbOutputs", text: "set output readback" };
    return null;
  }
  // One cell a buffer (the Overview's "in .h5" column): what the run's file holds of it in a few words, and where a
  // setting would keep more of it next time, a link that opens the save settings at that setting.
  function cellText(b) {
    // "all" names its count: alone, it read as a cap when every buffer was 4,096 long
    const all = "all" + (b.count != null ? " " + num(b.count) : "");
    if (b.state === "whole") return all;
    // a fetch Saved outputs stops short of the buffer brings only its first `to` values
    if (b.state === "fetch" && b.to != null && (b.count == null || b.to < b.count))
      return "first " + num(b.to) + (b.count != null ? " of " + num(b.count) : "") + ", fetched on open";
    if (b.state === "fetch") return all + ", fetched on open";
    if (b.state === "summary" || b.state === "capped" || b.state === "saved")
      return "first " + num(b.kept) + (b.count != null ? " of " + num(b.count) : "");
    if (b.state === "none") return "not saved";
    return "saved";
  }
  function cellHtml(b, fix = true) {
    if (!b) return "";
    const fx = fix ? fixOf(b) : null, mark = markTitle(b);
    const title = mark + (fx ? (mark.endsWith(".") ? " " : ". ") + "Click to change what the next run saves." : "");
    return fx ? `<a href="#" class="h5s-cell h5s-fix h5s-${esc(b.state)}" data-fix="${esc(fx.id)}" title="${esc(title)}">${esc(cellText(b))}</a>`
      : `<span class="h5s-cell h5s-${esc(b.state)}" title="${esc(title)}">${esc(cellText(b))}</span>`;
  }
  // The status (Panes.statusSync): undefined until its first read lands.
  function statusNow() {
    const P = root.Panes;
    return P && P.statusSync ? P.statusSync() : undefined;
  }
  // the page's retention identity (serve/handler.py stamps html[data-kg-retention] before the first request)
  const pageRetention = () => (root.document && root.document.documentElement &&
    root.document.documentElement.getAttribute("data-kg-retention")) || "";
  const personalPage = () => pageRetention() === "personal";
  // the workspace limit is set in MiB: GiB where that is whole
  const fmtLimit = (mib) => (mib % 1024 === 0 ? num(mib / 1024) + " GiB" : num(mib) + " MiB");
  // Keep previous H5 (settings.js h5.keepPrevious, the serve's keep_previous_h5): {known, offered, count}. The value
  // comes from the settings' one read, which the first line or checkbox that needs it asks for.
  const PREV = "h5.keepPrevious", SAVED = "h5.savedOutputs";
  let asked = false;
  let retentionRead = null;
  // whether a read of the serve's settings that asked for this one has come back (a read of another one says nothing)
  const prevRead = (S) => (S.read ? S.read(PREV) : S.known());
  // Prepare the policy before a complete run is painted, and before the save line asks what a run saves, so that it
  // asks once the first read of the serve's settings has ended (and, on a personal page, its status probe), or 5 s
  // have passed (outputpane_insass.js askSave, which asks again for a read that outlives this wait). A read that
  // failed ends it too, with no value read. A shared read may outlive this wait; a stalled optional settings/status
  // read must not hold the run's results indefinitely.
  function prepareRetention() {
    const K = root.KSettings, P = root.Panes;
    if (!retentionRead) {
      const reads = [];
      if (K && K.server && !prevRead(K.server)) {
        asked = true;
        reads.push(Promise.resolve().then(() => K.server.load({ only: [PREV, SAVED] })));
      }
      if (!statusNow() && personalPage() && P && P.probeStatus)
        reads.push(Promise.resolve().then(() => P.probeStatus()));
      if (!reads.length) return Promise.resolve();
      const read = Promise.allSettled(reads);
      retentionRead = read;
      read.finally(() => { if (retentionRead === read) retentionRead = null; });
    }
    let timer;
    const deadline = new Promise(resolve => { timer = setTimeout(resolve, 5000); });
    return Promise.race([retentionRead, deadline]).finally(() => clearTimeout(timer));
  }
  // {known, offered, count}: count is how many previous runs' .h5 each kernel keeps (null for every one), the setting
  // as the serve applies it, under this server's ceiling (serve/run_h5.py keep_count).
  function prevState() {
    const K = root.KSettings;
    if (!K || !K.server) return { known: true, offered: false, count: null };
    if (!prevRead(K.server)) {
      if (!asked) { asked = true; K.server.load({ only: [PREV, SAVED] }); }
      return { known: false, offered: false, count: null };
    }
    const v = String(K.get(PREV)), cap = K.server.ceiling(PREV);
    const most = cap && typeof cap.value === "number" ? cap.value : null;
    const mine = v === "true" ? null : Number(v);
    return { known: true, offered: K.server.offered(),
             count: most == null ? mine : mine == null ? most : Math.min(mine, most) };
  }
  // "except the previous run's", "except the previous 3 runs'", "" for none.
  const exceptPrev = (n) => (n === 0 ? "" : n === 1 ? ", except the previous run's" : ", except the previous " + num(n) + " runs'");
  // What happens to a run's files, in the rule that really applies. Each new run deletes its kernel's older .h5 files
  // but the previous runs' Keep previous H5 keeps (serve/run_h5.py _prune). Where it keeps every run's, a person's own
  // workspace keeps files within its one data limit (the status's `workspace`, serve/server.py workspace_report),
  // and the shared root keeps them until they are deleted. null while what decides it is still unknown.
  function retentionText(st) {
    // a personal page whose status is not in (or failed) does not know its rule yet
    if (!st && personalPage()) return null;
    const prev = prevState();
    if (!prev.known) return null;
    const w = st && st.workspace;
    const personal = !!(w && !w.shared && w.max_mib > 0);
    const summary = prev.offered && prev.count != null ? "Each new run deletes its kernel's older .h5 files" + exceptPrev(prev.count)
      : personal ? "Kept within your " + fmtLimit(w.max_mib) + " workspace limit" : "Kept until you delete them";
    const detail = (personal
      ? "Everything in your workspace counts: runs with their .h5 files, timelines and NCU reports, captures, " +
        "builds and projects. Over the limit, the oldest runs and captures go first, then old builds nothing " +
        "points to. The open kernel's newest run, each kernel's current version and your bookmarked (★) states " +
        "are never removed to make room. The studio's owner sets the limit."
      : "This workspace has no data limit.") +
      (prev.offered ? " Change this with Keep previous H5, here or in Settings." : "");
    return { summary, detail };
  }
  // ---- What the NEXT run saves, said plainly, because a choice named "plan" did not say what it meant, and "as the
  // plan says (all)" really kept the first 4,096 elements (hence the default of 65,536). The
  // serve answers it from the run's own readback steps, for the run settings on screen (POST /api/readback_preview,
  // serve/readback_preview.py): what each buffer keeps and its size, the result leg against the budget, what was cut to
  // fit it (a run is never refused for its size), and the same for every choice of the save settings. Everything below
  // only words that answer: no rule of the serve's is repeated here, so the page cannot promise what the run won't do.
  // settings.js launch.readback.{outputs,inputs,storage}: fixed counts, the same on every serve, and
  // whole buffers Off
  const SAVE_DEFAULTS = { outputs: "65536", inputs: "10", whole: "selected" };
  const DEFAULTS_TITLE = "Back to the defaults: the first 65,536 values of each output, the first 10 of each input, " +
    "and no whole buffers. A pick here is kept in this browser until you change it.";
  const SAVE_IDS = { outputs: "opRbOutputs", inputs: "opRbInputs", whole: "opRetainFull" };
  // the KSettings row each select holds (outputpane_insass.js writes them)
  const SAVE_SETTINGS = { outputs: "launch.readback.outputs", inputs: "launch.readback.inputs",
                          whole: "launch.readback.storage" };
  const SAVE_ARIA = { outputs: "output readback elements", inputs: "input readback elements",
                      whole: "keep whole buffers in the H5" };
  const SAVE_WORD = { outputs: "Outputs", inputs: "Inputs", whole: "Whole buffers" };
  const ONE = { outputs: "output", inputs: "input" };
  // What a list of buffers keeps, in a few words, from each one's saved and whole counts, over the buffers it keeps any
  // of (exceptWords names the others): "first 65,536", "first 16–65,536", "all 4,096" (every one whole, one length),
  // "all", "nothing". A buffer kept whole and no longer than the others' window reads as that window ("first 65,536"
  // holds a 5,000-value buffer whole). `most` says only the top count, "first 65,536", for counts that are each
  // buffer's most over the ways an undecided storage may go, which no one run keeps together.
  function countWords(saved, counts, most = false) {
    const on = saved.map((s, i) => ({ s, c: counts[i] })).filter((b) => b.s > 0);
    if (!on.length) return "nothing";
    if (most) return "first " + num(Math.max(...on.map((b) => b.s)));
    const part = on.filter((b) => b.s < b.c);
    if (!part.length) return new Set(on.map((b) => b.c)).size === 1 ? "all " + num(on[0].c) : "all";
    const top = Math.max(...part.map((b) => b.s));
    const vals = part.concat(on.filter((b) => b.s > top && b.s >= b.c)).map((b) => b.s);
    const lo = Math.min(...vals), hi = Math.max(...vals);
    return "first " + num(lo) + (hi > lo ? "–" + num(hi) : "");
  }
  // A few buffer names: "x", "x, y, z", "x, y and 5 more".
  const namesText = (names) => names.length <= 3 ? names.join(", ")
    : names.slice(0, 2).join(", ") + " and " + num(names.length - 2) + " more";
  // " except off": the buffers of a list that keep nothing, beside others that keep some; "" otherwise.
  function exceptWords(rows, saved) {
    const off = rows.filter((r, i) => !(saved[i] > 0)).map((r) => r.name);
    return off.length && off.length < rows.length ? " except " + namesText(off) : "";
  }
  const sideRows = (a, side) => (a.buffers || []).filter((r) => r.side === side);
  // One side as the answer keeps it: its buffers, what they keep (countWords) and the ones that keep nothing. `field`:
  // "saved", what the .h5 holds once the rest is copied in, or "kept", what it holds when the run ends. `most`: as
  // countWords'.
  function sideOf(a, side, field = "saved", most = false) {
    const rows = sideRows(a, side), saved = rows.map((r) => r[field]);
    return { side, rows, w: rows.length ? countWords(saved, rows.map((r) => r.count), most) : "",
             ex: exceptWords(rows, saved) };
  }
  // Some buffers come back as a glimpse while the GPU server stages the rest: the .h5 holds less when the run ends
  // (bytes_now) than once this server copies the rest in (bytes), which its fetch thread does right after the run
  // (serve/h5_fetch.py).
  const stagedOf = (a) => typeof a.bytes_now === "number" && a.bytes_now < a.bytes &&
    (a.buffers || []).some((r) => r.saved > r.kept);
  // The answer as the line draws it. Under Your Modal GPU (own_gpu, set by the page: outputpane_insass.js) the answer
  // is the serve's, and an open fetches a staged rest from the serve's KernelBox only (h5_ops.py maybe_fetch_full),
  // never from the person's own, which only their tab reaches (fetch_blob is not relayed). So every count and size on
  // the line, each choice's too, is what comes back when the run ends (kept and bytes_now), and a staged answer says
  // it as a floor (floor: "at least", and why) with no window. An older serve's choices without kept keep theirs.
  function floorOf(a) {
    if (!a || !a.own_gpu || a.floored) return a;
    const now = (o) => Object.assign({}, o, { saved: o.kept || o.saved,
                                             bytes: typeof o.bytes_now === "number" ? o.bytes_now : o.bytes });
    const options = {};
    Object.keys(a.options || {}).forEach((k) => { options[k] = (a.options[k] || []).map(now); });
    return Object.assign({}, now(a), { floored: true, floor: stagedOf(a), options,
                                       buffers: (a.buffers || []).map((r) => Object.assign({}, r, { saved: r.kept })),
                                       // it saves what it keeps, so its ways save differently where they keep so
                                       saved_differ: a.kept_differ });
  }
  // A size in a sentence keeps its unit on its line, so "(120" never wraps from "B)".
  const sizeWords = (n, up = false) => fmtSize(n, up).replace(" ", "\u00A0");
  // A refusal that is not the readback's size (a compare with an output's readback off): the serve's own words.
  function refusalWords(rf) {
    return rf.code === "compare_capture_off" ? "a compare checks every output, so Outputs cannot be nothing"
      : String(rf.error || rf.code || "the serve refused it");
  }
  /** The chip that opens the save settings: the size first, so a cut never loses it, then what each buffer keeps. */
  function chipText(a) {
    a = floorOf(a);
    if (a.refusal) return "Next run is refused: " + refusalWords(a.refusal);
    const all = a.buffers || [], allEx = exceptWords(all, all.map((r) => r.saved));
    const sides = [sideOf(a, "outputs"), sideOf(a, "inputs")].filter((s) => s.w && s.w !== "nothing");
    if (!sides.length) return "Next run saves nothing";
    // an undecided Auto's sizes are its most (the run decides it), so the chip says "up to", and so are Off's where the
    // ways it reads as Auto may go save different counts (saved_differ), though Off has no storage left to decide
    const saves = "Next run saves " + (a.undecided || a.saved_differ ? "up to " : "");
    const whatOf = (ss) => ss.length === 1 ? ss[0].w + " of each " + ONE[ss[0].side] + ss[0].ex
      : ss[0].w === ss[1].w ? ss[0].w + " of each buffer" + allEx
      // each side's own counts, which a range over both would blur (the reported case 3)
      : ss.map((s) => s.side + " " + s.w + s.ex).join(", ");
    // A staged rest is copied into the .h5 right after the run, so the chip says what the file then holds, and an
    // undecided Auto says it as "up to" (the effect says what comes back when the run ends).
    return (a.floor && !a.undecided ? "Next run saves at least " : saves) + fmtSize(a.bytes) + ": " + whatOf(sides);
  }
  // Counts (countWords) of some buffers in a sentence: "all 4,096 values of y", "the first 65,536 values of each
  // output", "all of each input" (whole buffers of different lengths).
  function valuesOf(w, whose) {
    if (w === "all") return "all of " + whose;
    const all = /^all (.+)$/.exec(w);
    return all ? "all " + all[1] + " values of " + whose : "the " + w + " values of " + whose;
  }
  // One side in a sentence: "the first 65,536 values of each output", "all 4,096 values of each input", "no inputs".
  const sideSentence = (s) => (s.w === "nothing" ? "no " + s.side : valuesOf(s.w, "each " + ONE[s.side]) + s.ex);
  // What the copy after the run adds: each side's buffers the GPU server stages beyond their glimpse, their counts and
  // whose they are (the side's when all of its buffers gain, else their names).
  function gainsOf(a) {
    return ["outputs", "inputs"].map((side) => {
      const rows = sideRows(a, side), g = rows.filter((r) => r.saved > r.kept);
      return g.length ? { side, each: g.length === rows.length, names: namesText(g.map((r) => r.name)),
                          w: countWords(g.map((r) => r.saved), g.map((r) => r.count)) } : null;
    }).filter(Boolean);
  }
  // in a sentence: "all 4,096 values of each input", "all 4,096 values of y"
  const gainWords = (a) => gainsOf(a).map((g) => valuesOf(g.w, g.each ? "each " + ONE[g.side] : g.names)).join(" and ");
  // The effect in one sentence, under the picks, and for an undecided Auto (the serve's readback_answer) that its sizes
  // are its most, since the run decides it.
  function effectText(a) {
    const t = effectFacts(a);
    if (!a || !a.undecided || a.refusal) return t;
    return t + ' Whole buffers under "Auto" are decided when the run starts, so these sizes are its most.';
  }
  // The sizes once: what comes back is what the limit counts, and the .h5 keeps more beside a compare's outputs (their
  // reference and differences), so either can be the larger (the reported case 2).
  function effectFacts(a) {
    a = floorOf(a);
    if (a.refusal) return "This run cannot start: " + refusalWords(a.refusal) + ".";
    // A cut leads with the serve's own sentence (serve/run/readback.py cut_of), the one the run's badge holds, so the
    // save line and the run say it the same way.
    const lead = a.cut && a.cut.words ? a.cut.words + " " : "";
    // Where the ways an undecided storage may go keep different counts or sizes when the run ends (the serve's
    // kept_differ) or once the rest is copied in (saved_differ), those counts and sizes are said as the most, never as
    // one file's.
    const most = { kept: !!a.kept_differ, saved: !!a.saved_differ };
    const parts = (field) => [sideOf(a, "outputs", field, most[field]), sideOf(a, "inputs", field, most[field])]
      .filter((s) => s.rows.length).map(sideSentence).join(" and ") || "nothing";
    const size = (n) => (n > 0 ? " (" + sizeWords(n) + ")" : "");
    // what the .h5 keeps of each side (`field`) and its size n, each as the most where the ways differ in it
    const keeps = (field, n) => (most[field] ? "at most " + parts(field) + ", and holds at most " + sizeWords(n, true)
      : parts(field) + size(n));
    // The size the words state is past the limit, which counts what comes back (it may be exactly the limit, which the
    // run still makes). Under the floor that size is what comes back, so this never repeats it.
    // A cut's sentence already says the run fits its budget, so the leg is said only without one.
    const leg = !lead && a.bytes > a.budget && a.leg_bytes > 0
      ? " The run brings back " + sizeWords(a.leg_bytes) + ", within the " + sizeWords(a.budget) + " limit." : "";
    // an undecided Auto's sizes are its most, so its floor is no floor: effectText says they are the most
    if (a.floor && !a.undecided)
      return lead + "When the run ends, the .h5 keeps at least " + parts("saved") + size(a.bytes) +
        ". With Your Modal GPU on, this server cannot fetch more later." + leg;
    // A staged rest: what the file holds when the run ends, then the rest this server copies in right after the run
    // (serve/h5_fetch.py), each size once (the reported case 4). Where only some ways an undecided Auto may go stage it
    // (saved_differ), the run may stage nothing, so the line promises no copy and gives only the most.
    // The fetch thread copies only each kernel's two newest runs (h5_fetch.FETCH_RUNS), so two newer runs of the
    // kernel before it gets there leave the rest to an open.
    if (stagedOf(a)) {
      const now = lead + "When the run ends, the .h5 keeps " + keeps("kept", a.bytes_now) + ".";
      const unless = ", unless two newer runs of this kernel come first.";
      if (most.saved)
        return now + " If the run keeps whole buffers, this server copies the rest into it right after the run, " +
          "at most " + sizeWords(a.bytes, true) + " in all" + unless + leg;
      return now + " Right after the run, this server copies the rest from the GPU server into it: " + gainWords(a) +
        (fmtSize(a.bytes) !== fmtSize(a.bytes_now) ? " (" + sizeWords(a.bytes) + " in all)" : "") + unless + leg;
    }
    // The ways' most shows no staged rest from here on, but where the ways keep different counts when the run ends
    // (kept_differ), one of them keeps fewer then, so the counts and size said below are the most there too.
    if (most.kept) most.saved = true;
    // after a cut's sentence, which says what each side keeps, only the file's size is new (each fact once)
    if (lead) return lead + "The .h5 holds " + (most.saved ? "at most " : "") + sizeWords(a.bytes, most.saved) + ".";
    return "The .h5 keeps " + keeps("saved", a.bytes) + "." + leg;
  }
  /** What a run's reply says it cut to fit (serve/run/readback.py cut_of), for the run's line: a short badge whose
   *  hover holds the serve's sentence. "" for a run that kept what it asked. */
  function cutHtml(r) {
    const cut = r && r.ok === true && r.readback_cut;
    return cut && cut.words ? `<span class="badge warn h5s-cut" title="${esc(cut.words)}">readback cut</span>` : "";
  }
  // A list's choices to show: every choice, smallest .h5 first, even when two keep the same, so a person can always pick
  // any of them. A choice the serve refuses (a compare needs its outputs) never runs, so it shows only while it is the
  // pick.
  function shownOf(opts, cur) {
    const values = (o) => o.saved.reduce((x, s) => x + s, 0);
    return opts.filter((o) => o.pick === cur || !o.refused).sort((x, y) => x.bytes - y.bytes || values(x) - values(y));
  }
  // After a choice's size: a choice the serve cuts to fit says so, except on the pick's own face, whose cut the effect
  // already leads with (each fact once).
  // A cut only some ways an undecided Auto may go make (the serve's cut_may) is one the run may make.
  const sizeTail = (o, cur) => (o.bytes > 0 ? " · " + fmtSize(o.bytes) : "") +
    (o.cut && !cur ? (o.cut_may ? " · may be cut to fit" : " · cut to fit") : "");
  // A side's choice in a few words, as the select names it before what it keeps: "first 65,536", "25%", "all".
  const pickWords = (p) => (p === "plan" ? "plan's readback" : p === "0" ? "nothing" : p === "100%" ? "all"
    : /%$/.test(p) ? p : /^\d+$/.test(p) ? "first " + num(Number(p)) : p);
  // A choice's label: what it keeps, after the choice's own words when they differ ("first 65,536: all 4,096").
  const pickLabel = (p, keeps) => (keeps.startsWith(pickWords(p)) ? keeps : pickWords(p) + ": " + keeps);
  // ", reference first 10": the reference and differences an output keeps are shorter than its values (a small pick of
  // a compare whose output the GPU server stages whole), from the answer's refs; ", reference of b first 10" when only
  // some outputs' are; "" when none is. rows: the list's buffers, in the answer's order.
  function refTail(o, rows) {
    const refs = o.refs || [];
    const judged = refs.map((k, i) => (k == null ? -1 : i)).filter((i) => i >= 0);
    const short = judged.filter((i) => refs[i] < o.saved[i]);
    if (!short.length) return "";
    const ks = short.map((i) => refs[i]), lo = Math.min(...ks), hi = Math.max(...ks);
    const span = "first " + num(lo) + (hi > lo ? "–" + num(hi) : "");
    return short.length === judged.length ? ", reference " + span
      : ", reference of " + namesText(short.map((i) => rows[i].name)) + " " + span;
  }
  // One side's select: its choices, labelled by what they keep and the .h5's size; null for a side with no buffers.
  function sideView(a, side) {
    const opts = (a.options || {})[side], s = sideOf(a, side);
    if (!opts || !opts.length || !s.rows.length) return null;
    const cur = a.picks[side], counts = s.rows.map((r) => r.count);
    const shown = shownOf(opts, cur);
    const each = s.rows.map((r) => r.name + ": " + (r.saved === 0 ? "nothing"
      : r.saved >= r.count ? "all " + num(r.count) : "first " + num(r.saved) + " of " + num(r.count))).join(" · ");
    return { value: cur,
             options: shown.map((o) => ({ v: o.pick, l: pickLabel(o.pick, countWords(o.saved, counts)) +
               exceptWords(s.rows, o.saved) + refTail(o, s.rows) + sizeTail(o, o.pick === cur) })),
             title: "Values of each " + ONE[side] + " buffer the next run keeps in its .h5: " + each +
               (cur === "plan" ? ". The plan's readback where it sets one, else the first 65,536 values" : "") };
  }
  // The whole-buffers select, as a side's: every choice, named as settings.js names it, then the buffers the .h5 keeps
  // whole under it ("x", "all", "none"), packed ones as they come back, and the .h5's size.
  const STORE_WORD = { auto: "Auto (<1 MiB)", full: "On", selected: "Off" };
  function storeView(a) {
    const opts = (a.options || {}).storage || [], rows = a.buffers || [];
    const wholeOf = (o) => rows.filter((r, i) => r.count > 0 && o.saved[i] >= r.count).map((r) => r.name);
    const words = (names) => !names.length ? "none" : names.length === rows.length ? "all"
      : names.length <= 3 ? names.join(", ") : num(names.length) + " of " + num(rows.length);
    const shown = shownOf(opts, a.picks.storage);
    const now = wholeOf(opts.find((o) => o.pick === a.picks.storage) || { saved: rows.map((r) => r.saved) });
    // an undecided Auto (the serve's readback_answer) is priced at its most, every buffer whole
    const open = (o) => (o.undecided ? "decided when the run starts, up to " : "");
    return { value: a.picks.storage,
             options: shown.map((o) => ({ v: o.pick, l: (STORE_WORD[o.pick] || o.pick) + ": " + open(o) +
               words(wholeOf(o)) + sizeTail(o, o.pick === a.picks.storage) })),
             title: "The buffers the next run's .h5 keeps whole under each choice, and its size" +
               (now.length > 3 && now.length < rows.length ? ". Now: " + namesText(now) : "") };
  }
  /** The save settings drawn from the serve's answer: per select its value, choices and hover, the chip, the effect,
   *  whether the run cannot start, and whether a pick differs from the defaults. Pure. */
  function saveView(a) {
    a = floorOf(a);
    return { outputs: sideView(a, "outputs"), inputs: sideView(a, "inputs"), whole: storeView(a),
             chip: chipText(a), effect: effectText(a), over: !!a.refusal,
             custom: a.picks.outputs !== SAVE_DEFAULTS.outputs || a.picks.inputs !== SAVE_DEFAULTS.inputs ||
               a.picks.storage !== SAVE_DEFAULTS.whole };
  }
  const selectHtml = (k, m) => `<select id="${SAVE_IDS[k]}" data-setting="${SAVE_SETTINGS[k]}" ` +
    `aria-label="${esc(SAVE_ARIA[k])}">` +
    m.options.map((o) => `<option value="${esc(o.v)}"${o.v === m.value ? " selected" : ""}>${esc(o.l)}</option>`).join("") +
    `</select>`;
  /** The save settings' markup (its selects carry SAVE_IDS); updates go through refreshSave, in place. */
  function saveHtml(v) {
    return `<div class="h5s-pophead">What the next run saves in its .h5</div><div class="h5s-picks">` +
      ["outputs", "inputs", "whole"].map((k) =>
        // a value tip (what the pick resolves to for this plan), not control help: it shows with help tips off too
        `<label data-side="${k}" title="${esc(v[k] ? v[k].title : "")}"${v[k] ? "" : " hidden"}><span>${SAVE_WORD[k]}</span>` +
        (v[k] ? selectHtml(k, v[k]) : "") + `</label>`).join("") +
      `</div><p class="h5s-effect">${esc(v.effect)}</p>` +
      `<div class="h5s-keeprow"></div>` +
      `<button type="button" class="h5s-defaults" title="${esc(DEFAULTS_TITLE)}"${v.custom ? "" : " hidden"}>` +
      `↺ back to the defaults</button>`;
  }
  // Not pure: brings mounted save settings up to date without replacing a select whose choices are the same (an open
  // dropdown stays open: paintH5Save holds its repaint while a list is open).
  function refreshSave(el, v) {
    ["outputs", "inputs", "whole"].forEach((k) => {
      const lab = el.querySelector(`label[data-side="${k}"]`), m = v[k];
      if (!lab) return;
      lab.hidden = !m;
      if (!m) return;
      let sel = lab.querySelector("select");
      if (!sel || [...sel.options].map((o) => o.value).join("\n") !== m.options.map((o) => o.v).join("\n")) {
        if (sel) sel.remove();
        lab.insertAdjacentHTML("beforeend", selectHtml(k, m));
        sel = lab.querySelector("select");
        sel.dataset.fresh = "1";
      } else m.options.forEach((o, i) => { if (sel.options[i].text !== o.l) sel.options[i].text = o.l; });
      if (sel.value !== m.value && root.document.activeElement !== sel) sel.value = m.value;
      if (lab.title !== m.title) lab.title = m.title;
    });
    const eff = el.querySelector(".h5s-effect");
    if (eff && eff.textContent !== v.effect) eff.textContent = v.effect;
    const back = el.querySelector(".h5s-defaults");
    if (back && back.hidden === !!v.custom) back.hidden = !v.custom;
  }
  // The two serve settings of what a run's file keeps, side by side in the save popover: Keep previous H5 and Saved
  // outputs (settings.js h5.keepPrevious, h5.savedOutputs). data-server-setting, not data-setting: the popover's own
  // change handler sets browser-kept rows, and these save on the serve (outputpane_insass.js paintKeepRow).
  const KEEP_ROWS = [{ id: PREV, sel: "h5sKeepPrev", label: "Keep previous H5" },
                     { id: SAVED, sel: "h5sSavedOutputs", label: "Saved outputs" }];
  function keepSelectHtml(K, row) {
    const spec = K.spec ? K.spec(row.id) : null, editable = K.server.editable(row.id), cur = String(K.get(row.id));
    // the row's own choices (settings.js countOptions: a count off the list is listed as itself)
    const all = spec && (typeof spec.options === "function" ? spec.options() : spec.options);
    const opts = (all || []).filter((o) => o.v === cur || K.server.allows(row.id, o.v));
    const why = editable ? K.server.ceilingWords(row.id) : (K.server.fixedWhy(row.id) || "Fixed on this server");
    return `<label class="h5s-keepbox"${why ? ` title="${esc(why)}"` : ""}>${esc(row.label)} ` +
      `<select id="${row.sel}" data-server-setting="${esc(row.id)}" aria-label="${esc(row.label)}"${editable ? "" : " disabled"}>` +
      opts.map((o) => `<option value="${esc(o.v)}"${o.v === cur ? " selected" : ""}>${esc(o.l)}</option>`).join("") +
      `</select></label>`;
  }
  // The rule for older .h5 files, once, beside Keep previous H5 and Saved outputs (the H5 pane's and the Overview's
  // lines are gone).
  function keepRowHtml(st = statusNow()) {
    const m = retentionText(st);
    if (!m) return "";
    const K = root.KSettings, prev = prevState();
    const boxes = prev.offered && K && K.server ? KEEP_ROWS.map((r) => keepSelectHtml(K, r)).join("") : "";
    return `<span class="h5s-keeprule" title="${esc(m.detail)}">${esc(m.summary)}.</span>${boxes}`;
  }

  // Not pure: a fix link shows its one control (opRetainFull, opRbInputs, opRbOutputs: the Overview's save line).
  function wireFixes(el) {
    if (!el || !el.querySelectorAll) return;
    el.querySelectorAll("a.h5s-fix").forEach((a) => {
      a.onclick = (ev) => {
        ev.preventDefault();
        const O = root.OutputPane;
        if (O && O.openH5Save) O.openH5Save(a, a.dataset.fix || "");
      };
    });
  }
  root.H5Store = { wireFixes, fromFile, fromReply, fromMeta, heldOf, tally, downloadOf, markTitle,
                   fixOf, prepareRetention, PREV, SAVED, prevState, GONE, fmtSize, fmtKiB, fileSize, sizeText, fileSizeText,
                   countWords, saveView, saveHtml, refreshSave, cutHtml, SAVE_IDS, SAVE_DEFAULTS,
                   SAVE_SETTINGS, cellHtml, cellText, chipText, effectText, keepRowHtml };
})(typeof window !== "undefined" ? window : globalThis);
