"use strict";
// window.KImport: the imported mode (docs/IMPORT_BINARY.md §7). An imported artifact is a cubin a Python DSL built;
// KernelScope views it and never rebuilds the Python. This module owns the header badge, the IR ladder pane (#irPane:
// Python, each IR stage, PTX, then SASS), the ladder's line keys for app.js's one hover/pin pipeline (with exact
// SASS -> PTX and Tile IR joins), and following rebuilds via a long poll. The pure half runs under node
// (tests/js_import_logic.mjs).
(function () {
  const DSL_LABEL = { triton: "Triton", cutedsl: "CuTe DSL", cutile: "cuTile", other: "cubin" };

  function isImported(d) { return !!d && typeof d === "object" && d.origin === "import"; }
  function importOf(d) { return (d && d.import && typeof d.import === "object") ? d.import : {}; }
  // Whether this page's serve is public (serve/status.py's `public`, which panes_base.js hands UICaps); false under node.
  function serveStatus() {
    return typeof window !== "undefined" && window.UICaps && UICaps.status ? UICaps.status() : null;
  }
  function publicServe() { const st = serveStatus(); return !!(st && st.public); }
  // Whether this public serve runs imports, as its own ptxas build of their PTX (serve/status.py's import_run).
  function publicRunsImports() { const st = serveStatus(); return !!(st && st.public && st.import_run); }

  function dslLabel(d) {
    const imp = importOf(d);
    const dsl = String(imp.dsl || "");
    const name = DSL_LABEL[dsl] || dsl || "DSL";
    return imp.dsl_version ? name + " " + imp.dsl_version : name;
  }

  function clockOf(iso) {
    if (!iso) return "";
    const t = new Date(iso);
    if (isNaN(t.getTime())) return "";
    const p = (n) => String(n).padStart(2, "0");
    return p(t.getHours()) + ":" + p(t.getMinutes()) + ":" + p(t.getSeconds());
  }

  function badgeText(d) {
    const imp = importOf(d);
    const parts = ["imported", dslLabel(d)];
    if (d && d.arch) parts.push(String(d.arch));
    const when = clockOf(imp.captured_at);
    if (when || imp.host) parts.push([when, imp.host ? "from " + imp.host : ""].filter(Boolean).join(" "));
    return parts.join(" · ");
  }

  function badgeTitle(d) {
    const imp = importOf(d);
    // 'other' is a cubin pushed by hand (often nvcc's): no DSL, and its sources need not be Python
    const lines = imp.dsl === "other" ? [
      oursOf(d) ? "Imported " + dslLabel(d) + ", pushed by hand: our ptxas build of its PTX, shown and run here in place of the cubin its toolchain built."
        : "Imported " + dslLabel(d) + ", pushed by hand: the cubin as its toolchain built it, shown as it is.",
      "Its sources and every IR are read-only here: rebuild the cubin and import it again, and this view follows.",
      "SASS editing works on this cubin (the SASS pane's edit mode).",
    ] : [
      // a public serve that runs imports shows and runs our build when its code differs (import.ours)
      oursOf(d) ? "Imported from " + dslLabel(d) + ": our ptxas build of its PTX, shown and run here in place of the cubin the DSL built."
        : "Imported from " + dslLabel(d) + ": the cubin the DSL built, shown as it is.",
      "The Python and every IR are read-only here: rebuild with the DSL and import it again, and this view follows.",
      "SASS editing works on this cubin (the SASS pane's edit mode).",
    ];
    if (verdictWhy(d)) lines.push(verdictLabel(d) + (sameWords(d) ? "" : ": " + verdictWhy(d)));
    if (oursOf(d)) lines.push(oursTip(d));
    if (imp.subject) lines.push("subject: " + imp.subject);
    if (imp.captured_at) lines.push("captured: " + imp.captured_at + (imp.host ? " on " + imp.host : ""));
    if (imp.bundle_sha) lines.push("bundle: " + String(imp.bundle_sha).slice(0, 16));
    return lines.join("\n");
  }

  // Whether the import's base cubin is this server's ptxas output (import.verdict, which the serve overlays for this
  // artifact's own cubin). Verified reads like a native build, so it shows nothing; otherwise the source pane's note
  // says why, and its title what that means for SASS edits. A page from an older serve gets no verdict and shows
  // nothing either.
  function verdictWhy(d) {
    const v = importOf(d).verdict;
    if (!v || typeof v !== "object" || v.state === "verified") return "";
    return String(v.why || "not verified here");
  }
  // The serve's plain words for it ("Rebuilds differently" when our ptxas builds other code from its PTX), and an older
  // serve's word. A public serve that runs imports runs only our build of an import's PTX, so there an import with
  // none says it cannot run.
  const NO_PTX_PUBLIC = "No PTX, so it cannot run here.";
  // "Not checked yet" and the public no-PTX words say their why themselves
  function sameWords(d) {
    const label = verdictLabel(d);
    return label === NO_PTX_PUBLIC || label.toLowerCase() === verdictWhy(d).toLowerCase();
  }
  function verdictLabel(d) {
    const v = importOf(d).verdict;
    const label = v && typeof v === "object" && v.label ? String(v.label) : "unverified";
    return label === "No PTX to rebuild" && !importOf(d).ours && publicServe() ? NO_PTX_PUBLIC : label;
  }
  function verdictTip(d) {
    const v = importOf(d).verdict;
    const next = v && typeof v === "object" && v.next ? String(v.next) : "Its SASS edits read unverified.";
    return v && typeof v === "object" && v.tip ? String(v.tip) + " " + next : next;
  }
  // On a public serve with KSCOPE_IMPORT_RUN on, the working cubin is our own ptxas build of the import's PTX, never
  // the uploaded bytes (import.ours, serve/import_launches.py:overlay_launches). When its code differs from the
  // upload's, the source note and the header badge's title say what runs; the same code reads like a native build.
  function oursOf(d) {
    const o = importOf(d).ours;
    return o && typeof o === "object" && o.same_code === false ? o : null;
  }
  function oursLabel(d) {
    const o = oursOf(d);
    if (!o) return "";
    return o.ptxas ? "Runs as our ptxas " + o.ptxas + " build" : "Runs as our ptxas build";
  }
  function oursTip(d) {
    const o = oursOf(d);
    if (!o) return "";
    // a build whose instructions all match differs in its register count or another attribute
    const what = Number.isInteger(o.differ) && Number.isInteger(o.of) && o.differ > 0
      ? " builds " + o.differ + " of " + o.of + " instructions differently from this PTX"
      : " builds this PTX differently";
    return (o.ptxas ? "Our ptxas " + o.ptxas : "Our ptxas") + what +
      (o.cubin_ptxas ? ", which was built with ptxas " + o.cubin_ptxas : "") + ". Runs here use our build.";
  }
  function verdictNoteHtml(d) {
    if (oursOf(d))
      return `<span class="imp-verdict" id="impVerdict" title="${hesc(oursTip(d))}">` +
        `<span class="badge info">${hesc(oursLabel(d))}</span></span>`;
    const why = verdictWhy(d);
    return why ? `<span class="imp-verdict" id="impVerdict" title="${hesc(verdictTip(d))}">` +
      `<span class="badge warn">${hesc(verdictLabel(d))}</span>${sameWords(d) ? "" : " " + hesc(why)}</span>` : "";
  }

  // The cycles a row holds issue in the single-warp replay (its stall) plus its scoreboard wait. idx -> cycles.
  function rowCycles(lat) {
    const out = new Map();
    const blocks = (lat && Array.isArray(lat.blocks)) ? lat.blocks : [];
    blocks.forEach((b) => (b && Array.isArray(b.insns) ? b.insns : []).forEach((t) => {
      if (!t || t.idx == null) return;
      const c = (Number(t.stall) || 0) + (Number(t.wait_cycles) || 0);
      out.set(t.idx, (out.get(t.idx) || 0) + c);
    }));
    return out;
  }

  // rows: the rows whose deepest line it is; runs: separate stretches they form; spread: the listing fraction between
  // first and last. Positions are instruction-row ordinals.
  function lineStats(insns, lat) {
    const cyc = rowCycles(lat);
    const by = new Map();
    let n = 0, total = 0;
    (insns || []).forEach((ins) => {
      if (!ins || ins.label != null) return;
      const pos = n++;
      const c = cyc.has(ins.idx) ? cyc.get(ins.idx) : 0;
      total += c;
      if (ins.file == null || ins.line == null) return;
      const key = ins.file + ":" + ins.line;
      let e = by.get(key);
      if (!e) { e = { key, file: String(ins.file), line: +ins.line, rows: 0, runs: 0,
                      first: pos, last: pos, cycles: 0, positions: [], _prev: -2 }; by.set(key, e); }
      e.rows++;
      e.cycles += c;
      if (pos !== e._prev + 1) e.runs++;
      e._prev = pos;
      e.last = pos;
      e.positions.push(pos);
    });
    const out = [...by.values()].map((e) => {
      delete e._prev;
      e.share = total > 0 ? e.cycles / total : 0;
      e.spread = n > 0 ? (e.last - e.first + 1) / n : 0;
      return e;
    });
    out.sort((a, b) => (a.file < b.file ? -1 : a.file > b.file ? 1 : a.line - b.line));
    return { lines: out, rows: n, cycles: total, modeled: cyc.size > 0 };
  }

  // Per PTX line, [display file, line, col] of its Python line, or null. A file `origins` does not know stays
  // unjoined, never guessed from a basename.
  function ptxLineSrc(text, origins) {
    const files = new Map();
    const out = [];
    let cur = null;
    const lines = String(text || "").split("\n");
    // LLVM emits the .file table after the code, so read it first.
    lines.forEach((raw) => {
      const m = raw.trim().match(/^\.file\s+(\d+)\s+"([^"]*)"/);
      if (m) files.set(+m[1], m[2]);
    });
    lines.forEach((raw) => {
      const s = raw.trim();
      let m = s.match(/^\.file\s+(\d+)\s+"([^"]*)"/);
      if (m) { out.push(null); return; }
      m = s.match(/^\.loc\s+(\d+)\s+(\d+)\s+(\d+)/);
      if (m) {
        const path = files.get(+m[1]);
        const disp = path != null && origins ? origins[path] : undefined;
        cur = (disp != null && +m[2] > 0) ? [disp, +m[2], +m[3]] : null;
        out.push(null);
        return;
      }
      const instr = s && !s.startsWith(".") && !s.startsWith("//") && !s.startsWith("$") &&
        !/^[{}]/.test(s) && !/^[\w$.]+:$/.test(s) && !s.startsWith(")") && !s.startsWith("(");
      out.push(instr && cur ? cur.slice() : null);
      if (s.startsWith("}")) cur = null;
    });
    return out;
  }

  function locIndex(lineSrc) {
    const idx = {};
    (lineSrc || []).forEach((s, i) => {
      if (!s) return;
      const k = s[0] + ":" + s[1];
      (idx[k] || (idx[k] = [])).push(i + 1);
    });
    return idx;
  }

  function originMap(d) {
    const out = Object.create(null);
    const sp = importOf(d).source_paths || {};
    Object.keys(sp).forEach((disp) => { out[sp[disp]] = disp; });
    const lp = importOf(d).library_paths || {};
    Object.keys(lp).forEach((disp) => { out[lp[disp]] = disp; });
    (d && Array.isArray(d.library_files) ? d.library_files : []).forEach((l) => {
      if (l && l.full_path && l.path) out[l.full_path] = l.path;
    });
    return out;
  }

  // Rows compare as a multiset of instruction text, so a moved row is neither added nor removed.
  function regsOf(rows) {
    let hi = -1;
    (rows || []).forEach((r) => {
      if (!r || r.label != null) return;
      [...(r.dests || []), ...(r.srcs || [])].forEach((x) => {
        const m = /^R(\d+)$/.exec(String(x));
        if (m) hi = Math.max(hi, +m[1] + (/\.64|\.128/.test(r.sass || "") ? 1 : 0));
      });
    });
    return hi + 1;
  }
  function diffSummary(oldRows, newRows) {
    const bag = new Map();
    const txt = (r) => String(r.sass || "");
    const a = (oldRows || []).filter((r) => r && r.label == null);
    const b = (newRows || []).filter((r) => r && r.label == null);
    a.forEach((r) => bag.set(txt(r), (bag.get(txt(r)) || 0) + 1));
    let added = 0;
    b.forEach((r) => {
      const k = txt(r), c = bag.get(k) || 0;
      if (c > 0) bag.set(k, c - 1); else added++;
    });
    let removed = 0;
    bag.forEach((c) => { removed += c; });
    return { rowsBefore: a.length, rowsAfter: b.length, added, removed,
             regsBefore: regsOf(a), regsAfter: regsOf(b) };
  }

  function summaryText(s) {
    if (!s) return "";
    const bits = [];
    if (s.added || s.removed) bits.push("+" + s.added + " / −" + s.removed + " SASS rows");
    else bits.push("same SASS rows");
    bits.push(s.rowsBefore + " → " + s.rowsAfter + " rows");
    if (s.regsBefore !== s.regsAfter) bits.push("registers " + s.regsBefore + " → " + s.regsAfter);
    return bits.join(" · ");
  }

  // What the first rung is: Python for a Python DSL, else the language of a hand push's main file.
  function sourceLang(d) {
    const imp = importOf(d), f = d && Array.isArray(d.files) ? d.files[0] : null;
    if (imp.dsl !== "other") return "Python";
    return f && f.lang === "cuda" ? "CUDA" : f && f.lang === "python" ? "Python" : "Source";
  }

  function rungs(d) {
    const out = [{ id: "python", label: sourceLang(d), kind: "python" }];
    const stages = (d && Array.isArray(d.ir_stages)) ? d.ir_stages : [];
    let ptx = null;
    stages.forEach((s, i) => {
      if (!s || typeof s.stage !== "string") return;
      if (s.stage === "ptx" || s.dialect === "ptx") { ptx = { s, i }; return; }
      out.push({ id: "stage:" + s.stage, label: s.stage, kind: "stage", stage: s.stage, index: i });
    });
    if (ptx) out.push({ id: "ptx", label: "PTX", kind: "ptx", stage: ptx.s.stage, index: ptx.i });
    else if (d && typeof d.ptx_source === "string" && d.ptx_source) out.push({ id: "ptx", label: "PTX", kind: "ptx" });
    out.push({ id: "sass", label: "SASS", kind: "sass" });
    return out;
  }

  // An imported kernel runs by replaying a captured launch (§8.8); only a launch of the current build can drive a plan.
  function launchesOf(d) {
    const l = importOf(d).launches;
    return Array.isArray(l) ? l.filter((x) => x && typeof x.id === "string") : [];
  }
  function symbolOf(d, fn) {
    const ks = (Array.isArray(importOf(d).kernels) ? importOf(d).kernels : [])
      .filter((k) => k && typeof k.symbol === "string");
    if (fn == null || fn === "") return ks.length === 1 ? ks[0].symbol : null;
    if (ks.some((k) => k.symbol === fn)) return fn;
    const named = ks.filter((k) => k.name === fn);
    return named.length === 1 ? named[0].symbol : String(fn);
  }
  function runnableLaunches(d, fn) {
    if (!isImported(d)) return [];
    const base = importOf(d).cubin_sha256, sym = symbolOf(d, fn);
    return launchesOf(d).filter((l) => (!base || l.cubin_sha256 === base) &&
                                       (!sym || !l.symbol || l.symbol === sym));
  }
  function canRunFor(d, fn) { return runnableLaunches(d, fn).length > 0; }
  // no period: a refusal is a phrase, and each sentence built on one ends it (launchpaint.js, outputpane_traces.js)
  // A public site that does not run imports keeps no launch with one (serve/import_launches.py), so there the advice to
  // bring one would only lead to a refusal: it says what is so instead.
  const captureHow = () => (publicServe() && !publicRunsImports() ? "this site does not run the kernels you import yet"
                                                                   : "Import a capture with a recorded launch");
  const captureSentence = () => captureHow().replace(/^./, (c) => c.toUpperCase());
  function launchNeed(d, fn) {
    if (!isImported(d) || canRunFor(d, fn)) return "";
    const all = launchesOf(d);
    const base = importOf(d).cubin_sha256;
    const cur = all.filter((l) => !base || l.cubin_sha256 === base);
    if (!all.length) return "a captured launch — " + captureHow();
    if (!cur.length)
      return "a launch of this build — the " + all.length + " stored launch" +
        (all.length === 1 ? " was" : "es were") + " captured on an earlier build; " + captureHow();
    return "a launch of " + (symbolOf(d, fn) || "this kernel") +
      " — this build's launches are of other kernels; " + captureHow();
  }
  const dims = (v) => (Array.isArray(v) ? v.join("×") : String(v == null ? "?" : v));
  const one = (v) => Array.isArray(v) && v.every((x) => +x === 1);
  function launchLine(l) {
    if (!l) return "";
    const cap = l.captured || {};
    const at = clockOf(cap.at || l.captured_at || l.stored_at);
    const host = cap.host || l.host;
    const gpu = cap.gpu || l.gpu, sm = cap.sm || l.sm;
    const bits = [];
    const where = [at, host ? "on " + host : ""].filter(Boolean).join(" ");
    if (where) bits.push(where);
    if (gpu || sm) bits.push((gpu || "") + (sm ? (gpu ? " (" + sm + ")" : sm) : ""));
    if (l.grid) bits.push("grid " + dims(l.grid));
    if (l.block) bits.push("block " + dims(l.block));
    if (l.smem_dynamic) bits.push("smem " + l.smem_dynamic);
    if (l.cluster && !one(l.cluster)) bits.push("cluster " + dims(l.cluster));
    return bits.join(" · ");
  }
  function paramLabel(d, sym, site) {
    if (!site || site.param == null) return "";
    const k = (Array.isArray(importOf(d).kernels) ? importOf(d).kernels : [])
      .find((x) => x && x.symbol === sym);
    const ps = k && Array.isArray(k.params) ? k.params : [];
    const byOff = ps.find((p) => p && typeof p.name === "string" && p.name &&
                               site.at >= +p.offset && site.at < +p.offset + +p.bytes);
    const off = site.param_offset ? " +" + site.param_offset : "";
    return byOff ? byOff.name + off : "param " + site.param + off;
  }
  function siteKind(site) {
    return site.kind === "tensor_map" ? "CUtensorMap " + site.map + " address" : "pointer";
  }
  // The [param_bytes] not_pointer_tables line replaced, added or removed; null when the text has no such table.
  function ackPointerTables(text, names) {
    const L = String(text == null ? "" : text).split("\n");
    const head = L.findIndex((ln) => /^\s*\[\s*param_bytes\s*\]/.test(ln));
    if (head < 0) return null;
    let end = L.length;
    for (let i = head + 1; i < L.length; i++)
      if (/^\s*\[\s*[A-Za-z_"']/.test(L[i])) { end = i; break; }
    const val = "not_pointer_tables = [" +
      (names || []).map((n) => JSON.stringify(String(n))).join(", ") + "]";
    const at = L.slice(head + 1, end).findIndex((ln) => /^\s*not_pointer_tables\s*=/.test(ln));
    if (at >= 0) {
      const i = head + 1 + at;
      let j = i;                                   // a value over several lines
      let depth = 0;
      for (let k = i; k < end; k++) {
        const t = L[k].replace(/#.*$/, "");
        depth += (t.match(/\[/g) || []).length - (t.match(/\]/g) || []).length;
        j = k;
        if (depth <= 0) break;
      }
      L.splice(i, j - i + 1, ...(names && names.length ? [val] : []));
      return L.join("\n");
    }
    if (!names || !names.length) return L.join("\n");
    let last = end - 1;
    while (last > head && !L[last].trim()) last--;
    L.splice(last + 1, 0, val);
    return L.join("\n");
  }

  // Read-only view of a [param_bytes] plan (serve/import_plan_view.py); the plan text stays the one thing to edit.
  const hesc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  function planPanelHtml(b, d, opts) {
    if (!b || typeof b !== "object") return "";
    opts = opts || {};
    const out = [];
    const l = b.launch;
    const st = b.stale;
    if (st && st.code) {
      out.push(`<div class="imp-plan-stale" role="alert" data-code="${hesc(st.code)}">` +
        `<b>stale plan</b> (${hesc(st.code)}): ${hesc(st.why)}<br><span class="imp-plan-fix">` +
        `what to do: ${hesc(st.fix)}</span>` +
        (st.action === "regenerate"
          ? ` <button type="button" class="ed-btn" data-imp-act="regen" title="Replace the plan with the default for launch ${hesc(b.newest)} of this build">reset plan</button>`
          : "") + `</div>`);
    }
    if (!l) {
      const n = +b.launches || 0;
      out.push(`<div class="imp-plan-head">No captured launch of this build` +
        (n ? ` (${n} stored launch${n === 1 ? " is" : "es are"} of an earlier build or another kernel)` : "") +
        `. ${hesc(captureSentence())}.</div>`);
      return out.join("");
    }
    const cap = l.captured || {};
    const replays = b.plan_launch ? "Replays launch" : "The newest launch of this build,";
    out.push(`<div class="imp-plan-head"><b>${replays} <code>${hesc(l.id)}</code></b>` +
      (l.current === false ? ` <span class="imp-plan-old">(an earlier build)</span>` : "") +
      ` · captured ${hesc(launchLine(l))}` +
      (cap.via ? ` · ${hesc(cap.via)}` : "") + `</div>`);
    const nsites = (b.sites || []).length;
    out.push(`<div class="imp-plan-sub">its ${hesc(l.size)}-byte parameter buffer as captured` +
      ` (${hesc(l.params)} parameter${l.params === 1 ? "" : "s"}), ${nsites} address field` +
      `${nsites === 1 ? "" : "s"} re-pointed at the plan's buffers` +
      `; the reference is this cubin's own output, bit-exact</div>`);
    const cl = b.cluster || {};
    const capCl = cl.captured, planCl = cl.plan;
    if ((capCl && !one(capCl)) || (planCl && !one(planCl))) {
      const differs = planCl && capCl && dims(planCl) !== dims(capCl);
      out.push(`<div class="imp-plan-cluster" data-cluster="${hesc(dims(planCl || capCl))}">cluster ` +
        `<b>${hesc(dims(planCl || capCl))}</b>` +
        (differs ? ` — the plan's own (captured ${hesc(dims(capCl))})`
                 : ` — captured; the run gives the cubin these cluster dims (cuda-edit cluster-dims)`) +
        `</div>`);
    }
    if (nsites) {
      const sym = b.symbol || l.symbol;
      const rows = b.sites.map((s) => {
        const bound = s.bound ? hesc(s.bound.buffer) + (s.bound.offset ? " +" + hesc(s.bound.offset) : "")
                              : `<span class="imp-plan-unbound">unbound</span>`;
        const what = [s.arg, s.dtype, s.role].filter(Boolean).map(hesc).join(" · ");
        return `<tr data-at="${hesc(s.at)}"><td class="imp-num">${hesc(s.at)}</td>` +
          `<td>${hesc(siteKind(s))}</td><td>${hesc(paramLabel(d, sym, s))}</td>` +
          `<td>${hesc(s.buffer)}${s.offset ? " +" + hesc(s.offset) : ""}` +
          (what ? ` <small>${what}</small>` : "") + `</td><td>${bound}</td>` +
          `<td class="imp-num">${hesc(s.align)}</td></tr>`;
      }).join("");
      out.push(`<table class="imp-plan-sites"><thead><tr><th title="byte offset in the parameter buffer">at</th>` +
        `<th>site</th><th>parameter</th><th>captured allocation</th><th>replayed as</th>` +
        `<th title="the captured address's alignment, kept by the replay">align</th></tr></thead>` +
        `<tbody>${rows}</tbody></table>`);
    }
    const pts = b.pointer_tables || [];
    if (pts.length) {
      const acked = new Set(b.acked || []);
      const open = pts.filter((t) => !acked.has(t.buffer)).length;
      const toml = opts.format == null || opts.format === "toml";
      out.push(`<div class="imp-plan-ptrs" data-open="${open}"><b>pointer tables</b>: the capture saw ` +
        `live device addresses inside ${pts.length === 1 ? "this buffer" : "these buffers"}. ` +
        `A table of pointers would replay stale addresses, so the plan refuses to run ` +
        `(pointer_table) until each one is checked and acknowledged as a coincidence.` +
        pts.map((t) => `<label class="imp-plan-ptr"><input type="checkbox" data-imp-ptr="${hesc(t.buffer)}"` +
          `${acked.has(t.buffer) ? " checked" : ""}${toml ? "" : " disabled"}> <b>${hesc(t.buffer)}</b>: ` +
          `${hesc(t.hits)} hit${t.hits === 1 ? "" : "s"}, first at byte ${hesc((t.first || []).join(", "))}` +
          ` — a coincidence, not a table</label>`).join("") +
        (toml ? `<button type="button" class="ed-btn" data-imp-act="ack" title="Write the checked buffers into [param_bytes] not_pointer_tables and save the plan">save acknowledgement</button>`
              : `<div class="imp-plan-sub">a Python plan: list them in its param_bytes not_pointer_tables by hand</div>`) +
        `</div>`);
    }
    const un = b.unresolved || [];
    if (un.length)
      out.push(`<div class="imp-plan-stale" role="alert" data-code="unmapped_pointer"><b>unmapped pointers</b>: ` +
        `the capture could not size the allocation behind ${un.map((u) => "byte " + hesc(u.at)).join(", ")}; ` +
        `no plan can re-point ${un.length === 1 ? "it" : "them"}</div>`);
    const notes = (l.notes || []).concat(l.refused ? ["REFUSED: " + l.refused.why] : []);
    if (notes.length)
      out.push(`<div class="imp-plan-sub">${notes.map(hesc).join("<br>")}</div>`);
    return out.join("");
  }

  const PURE = { isImported, dslLabel, clockOf, badgeText, badgeTitle, verdictWhy, verdictLabel, verdictTip, verdictNoteHtml,
                 oursLabel, oursTip, rowCycles,
                 lineStats, ptxLineSrc, locIndex, originMap, regsOf, diffSummary,
                 summaryText, rungs, sourceLang,
                 launchesOf, symbolOf, runnableLaunches, canRunFor, launchNeed,
                 launchLine, paramLabel, siteKind, ackPointerTables, planPanelHtml };
  if (typeof window === "undefined") {           // node: the pure half only
    if (typeof module !== "undefined") module.exports = PURE;
    return;
  }

  const $ = (id) => document.getElementById(id);
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const setting = (id) => (window.KSettings ? KSettings.get(id) : true);
  const doFetch = (u, o) => (window.BuildProfile && BuildProfile.fetch ? BuildProfile.fetch : fetch)(u, o);

  let DATA = null, FILE = null;       // the imported artifact on screen, or null
  let RUNG = "python";                 // the ladder tab
  let curKey = null, curExact = null;  // the line key app.js lit; exact joins
  let pinnedKey = null;                // the key of the current pin, if a line
  const TEXT = new Map();              // `${file}::${stage}` -> {text} | {error} | Promise
  let ptxDerived = null;               // {data, lineSrc, index} for DATA's PTX
  let perfMemo = null;                 // {data, fn, stats}
  let registered = false;

  function active() { return !!DATA; }
  function nameOf(file) { return String(file || "").replace(/\.json$/, ""); }
  // cuTile's direct SASS -> Tile IR table (docs/IMPORT_BINARY.md §6).
  function tileStage() {
    const s = importOf(DATA).tileir_stage;
    return typeof s === "string" && s ? s : "tileir";
  }
  function tileOf(ins) {
    const v = ins && ins.ir ? ins.ir[tileStage()] : null;
    return v == null ? null : +v;
  }

  function badgeHtml(d) {
    return `<span class="badge info imp-badge" id="impBadge" title="${esc(badgeTitle(d))}">` +
      `${esc(badgeText(d))}</span>` + followHtml();
  }
  function followHtml() {
    const on = !!setting("import.follow");
    const st = FOLLOW.state;
    const why = on ? "Following rebuilds: a new build of this kernel reloads here" : "Not following rebuilds";
    return ` <button type="button" class="imp-follow" id="impFollow" aria-pressed="${on}"` +
      ` data-state="${esc(st)}" title="${esc(why)} (setting import.follow)">` +
      `<span class="imp-dot"></span>follow</button>`;
  }
  function paintFollow() {
    const b = $("impFollow");
    if (!b) return;
    const tmp = document.createElement("span");
    tmp.innerHTML = followHtml();
    b.replaceWith(tmp.firstElementChild || tmp);
  }
  document.addEventListener("click", (e) => {
    const b = e.target.closest ? e.target.closest("#impFollow") : null;
    if (!b || !window.KSettings) return;
    KSettings.set("import.follow", !KSettings.get("import.follow"));
  });

  const ABOUT_TIP = "An imported DSL kernel at each compiler stage: Python, its IRs, PTX, SASS";
  const ABOUT = "The IR Ladder shows an imported DSL kernel (Triton, CuTe DSL, cuTile) at " +
    "every compiler stage: its Python with per-line cost, the DSL's own IRs, the PTX, then " +
    "the SASS. Hover or click a line and the same line lights in every stage, the source and " +
    "the SASS pane. A CUDA kernel has no stages in between: its PTX is the PTX pane.";
  // Registers on the first imported artifact, so a CUDA-only session never shows an IR ladder pill.
  function register() {
    if (registered || !window.Panes || !$("irPane")) return;
    registered = true;
    Panes.registerPane("ir", { title: "IR Ladder", el: $("irPane"), weight: 1.1, order: 5,
                               zone: "main", defaultVisible: false });
    const title = document.querySelector("#irPane .pane-title");
    if (title) { title.title = ABOUT_TIP; title.dataset.tip = "help"; }
    clearPane();                       // the description, until a rung paints
    const body = $("irBody");
    body.classList.add("lp-follow");
    body.tabIndex = 0;
    body.addEventListener("keydown", onBodyKey);
    $("irTabs").addEventListener("click", (e) => {
      const t = e.target.closest("[data-rung]");
      if (t) setRung(t.dataset.rung);
    });
    if (window.RowWin) RowWin.onPaint((host) => { if (host === body) paintMarks(false); });
  }

  let autoShown = false;               // show the pane on the first import, once
  function onArtifact() {
    const a = window.AppLive && AppLive.artifact ? AppLive.artifact() : null;
    const d = a && a.data;
    if (!isImported(d)) {
      if (DATA) {
        DATA = null; FILE = null; clearPane();
        hideBanner(); hideLaunchNote();
        // Stage text can be large.
        TEXT.clear(); VIEW = null; ptxDerived = null; tileDerived = null; perfMemo = null;
        clearSassExact(); marked = []; curKey = null; curExact = null; pinnedKey = null;
      }
      document.body.classList.remove("ks-imported");
      FOLLOW.sync();
      return;
    }
    const same = FILE === a.file;
    // A re-announce of the same body (a function switch) keeps the cache.
    if (d !== DATA) TEXT.clear();
    if (!same) {
      curKey = null; curExact = null;
      hideBanner(); hideLaunchNote();  // they described another kernel
    }
    DATA = d; FILE = a.file;
    document.body.classList.add("ks-imported");
    ptxDerived = null; perfMemo = null;
    register();
    // An explicit open/close in the layout wins.
    if (!autoShown && registered && window.Panes && Panes.setPaneVisible) {
      autoShown = true;
      let saved = {};
      try { saved = Panes.lsGet(Panes.lsKey("panes"), {}) || {}; } catch (e) { saved = {}; }
      if (!Object.prototype.hasOwnProperty.call(saved, "ir")) {
        try { Panes.setPaneVisible("ir", true); } catch (e) { }
      }
    }
    const ids = rungs(DATA).map((r) => r.id);
    if (ids.indexOf(RUNG) < 0) RUNG = "python";
    paintTabs();
    renderRung();
    FOLLOW.sync();
    fetchDeferred(d);
  }
  // A big artifact arrives sliced (app.js SECTION_LIMIT): ask for its PTX and latency model, then redraw.
  function fetchDeferred(d) {
    const A = window.AppLive;
    if (!A || !A.sectionDeferred || !A.ensureSections) return;
    const want = ["ptx_source", "latency"].filter((n) => A.sectionDeferred(n));
    if (!want.length) return;
    const failed = () => {
      if (DATA !== d) return;          // another artifact (or build) took over
      const note = $("irNote");
      if (note) {
        note.textContent = "the PTX text and latency model of this large artifact did not load; reload the page to retry";
        note.removeAttribute("title"); note.removeAttribute("data-kstip");   // the text says it
      }
    };
    A.ensureSections(want).then((ok) => {
      if (DATA !== d) return;
      if (!ok) { failed(); return; }
      // The sections landed on the app's records; d is the projection AppLive.artifact() made before them.
      const a = A.artifact();
      if (a && a.file === FILE) DATA = a.data;
      ptxDerived = null; perfMemo = null;
      const ids = rungs(DATA).map((r) => r.id);
      if (ids.indexOf(RUNG) < 0) RUNG = "python";
      paintTabs();
      renderRung();
    }).catch(failed);
  }
  document.addEventListener("kscope:subject", (e) => {
    if (e.detail && e.detail.phase === "prepare") return;
    onArtifact();
  });

  function clearPane() {
    const body = $("irBody"), tabs = $("irTabs");
    if (window.RowWin && body) RowWin.release(body);
    if (body) body.innerHTML = '<div class="ir-empty">' + esc(ABOUT) + " The kernel on screen " +
      "is not an imported one. Open one from the picker, or " +
      '<a href="dsl.html" target="_blank" rel="noopener">bring your own</a>.</div>';
    if (tabs) tabs.innerHTML = "";
    const note = $("irNote"); if (note) note.textContent = "";
    // the ladder's languages are an import's; a source build has none to name
    const sub = document.querySelector("#irPane .pane-title .pane-sub");
    if (sub) sub.textContent = "imported kernels";
  }

  function paintTabs() {
    const host = $("irTabs");
    if (!host) return;
    const counts = keyCounts();
    const sub = document.querySelector("#irPane .pane-title .pane-sub");
    const stages = DATA && Array.isArray(DATA.ir_stages) && DATA.ir_stages.some((s) => s && s.dialect !== "ptx");
    if (sub) sub.textContent = sourceLang(DATA) + (stages ? " → IRs" : "") + " → PTX → SASS";
    host.innerHTML = rungs(DATA).map((r) => {
      const n = counts[r.id];
      return `<button type="button" class="ir-tab${r.id === RUNG ? " on" : ""}" data-rung="${esc(r.id)}"` +
        ` role="tab" aria-selected="${r.id === RUNG}"${rungTitle(r) ? ` title="${esc(rungTitle(r))}"` : ""}>${esc(r.label)}` +
        (n ? `<span class="ir-n">${esc(n)}</span>` : "") + "</button>";
    }).join('<span class="ir-arrow">→</span>');
  }
  function rungTitle(r) {
    if (r.kind === "python") return "Per " + sourceLang(DATA) + " line: SASS rows, how they spread, and the latency model's cycles";
    if (r.kind === "sass") return "";
    if (r.kind === "ptx") return "The PTX the DSL handed ptxas; SASS rows map to it exactly";
    const s = stageOf(r);
    return (s ? s.dialect + " · " + s.lines + " lines" : r.label) + " · read-only";
  }
  function stageOf(r) {
    return (r && r.index != null && DATA && DATA.ir_stages) ? DATA.ir_stages[r.index] : null;
  }
  function rungById(id) { return rungs(DATA).find((r) => r.id === id) || null; }

  function keyCounts() {
    const out = {};
    if (!DATA || !curKey) return out;
    rungs(DATA).forEach((r) => {
      const idx = indexOf(r);
      if (idx && idx[curKey]) out[r.id] = idx[curKey].length;
    });
    return out;
  }
  function indexOf(r) {
    if (!r) return null;
    if (r.kind === "stage") {
      const s = stageOf(r);
      const own = s && s.loc_index ? s.loc_index : null;
      if (r.stage === tileStage() && !(own && Object.keys(own).length)) return tileJoin().index;
      return own;
    }
    if (r.kind === "ptx") return ptxJoin().index;
    return null;
  }
  function lineSrcOf(r) {
    if (r.kind === "stage") {
      const s = stageOf(r);
      const own = s && Array.isArray(s.line_src) ? s.line_src : [];
      if (r.stage === tileStage() && !own.some(Boolean)) return tileJoin().lineSrc;
      return own;
    }
    if (r.kind === "ptx") return ptxJoin().lineSrc;
    return [];
  }
  // Tile IR has no loc(): a line takes the Python line most of its SASS rows name (ties: the first).
  let tileDerived = null;
  function tileJoin() {
    const rows = window.AppLive && AppLive.sassRows ? AppLive.sassRows() : [];
    if (tileDerived && tileDerived.data === DATA && tileDerived.rows === rows) return tileDerived;
    const votes = new Map();
    rows.forEach((ins) => {
      if (!ins || ins.label != null || tileOf(ins) == null ||
          ins.file == null || ins.line == null) return;
      const n = tileOf(ins), k = ins.file + ":" + ins.line;
      let v = votes.get(n);
      if (!v) { v = new Map(); votes.set(n, v); }
      v.set(k, (v.get(k) || 0) + 1);
    });
    const lineSrc = [];
    votes.forEach((v, n) => {
      let best = null, bn = 0;
      v.forEach((c, k) => { if (c > bn) { best = k; bn = c; } });
      const ci = best.lastIndexOf(":");
      lineSrc[n - 1] = [best.slice(0, ci), +best.slice(ci + 1), 0];
    });
    for (let i = 0; i < lineSrc.length; i++) if (!lineSrc[i]) lineSrc[i] = null;
    tileDerived = { data: DATA, rows, lineSrc, index: locIndex(lineSrc) };
    return tileDerived;
  }
  function ptxJoin() {
    if (ptxDerived && ptxDerived.data === DATA) return ptxDerived;
    const r = rungs(DATA).find((x) => x.kind === "ptx");
    const s = r && stageOf(r);
    let lineSrc, index;
    const pl = DATA.ptx_loc;
    if (s && Array.isArray(s.line_src)) { lineSrc = s.line_src; index = s.loc_index || locIndex(lineSrc); }
    // The serve's own PTX join (import_loc).
    else if (pl && Array.isArray(pl.line_src)) { lineSrc = pl.line_src; index = pl.loc_index || locIndex(lineSrc); }
    else { lineSrc = ptxLineSrc(DATA.ptx_source || "", originMap(DATA)); index = locIndex(lineSrc); }
    ptxDerived = { data: DATA, lineSrc, index };
    return ptxDerived;
  }

  function setRung(id) {
    const r = rungById(id);
    if (!r) return;
    if (r.kind === "sass") {           // the last rung is the SASS pane itself
      if (window.Panes) {
        if (document.body.classList.contains("ks-mobile")) Panes.focusPane("sass");
        else Panes.setPaneVisible("sass", true);
      }
      const sp = $("sassPane"); if (sp && sp.scrollIntoView) sp.scrollIntoView({ block: "nearest" });
      return;
    }
    RUNG = id;
    paintTabs();
    renderRung();
  }

  // A hidden pane paints nothing, and paints once shown: a composed kernel's CUDA rung was 47,000
  // elements in a pane no one had open.
  let rungPending = false;
  function renderRung() {
    const body = $("irBody"), pane = $("irPane");
    if (!body || !DATA) return;
    if (pane && pane.style.display === "none") {
      if (!rungPending) {
        rungPending = true;
        new MutationObserver((_m, seen) => {
          if (pane.style.display === "none") return;
          seen.disconnect();
          rungPending = false;
          renderRung();
        }).observe(pane, { attributes: true, attributeFilter: ["style"] });
      }
      return;
    }
    const r = rungById(RUNG) || rungById("python");
    if (r.kind === "python") return renderPerf(body);
    const data = DATA, file = FILE;
    textOf(r).then((t) => {
      // A late answer for another artifact, build or rung paints nothing.
      if (!DATA || DATA !== data || FILE !== file || RUNG !== r.id) return;
      if (t.error) { renderError(body, r, t.error); return; }
      renderText(body, r, t.text);
    });
  }

  function renderError(body, r, why) {
    if (window.RowWin) RowWin.release(body);
    body.innerHTML = `<div class="ir-empty">${esc(r.label)}: ${esc(why)}</div>`;
    const note = $("irNote"); if (note) note.textContent = "";
  }

  function textOf(r) {
    if (r.kind === "ptx" && r.index == null)
      return Promise.resolve({ text: DATA.ptx_source || "" });
    const s = stageOf(r);
    const k = FILE + "::" + r.stage;
    const have = TEXT.get(k);
    if (have) return have instanceof Promise ? have : Promise.resolve(have);
    const url = "api/import_ir?name=" + encodeURIComponent(nameOf(FILE)) +
      "&stage=" + encodeURIComponent(r.stage);
    const p = (async () => {
      let out;
      try {
        const resp = await doFetch(url, { cache: "no-cache" });
        const j = await resp.json().catch(() => null);
        if (j && j.ok !== false && typeof j.text === "string") out = { text: j.text };
        else out = { error: (j && (j.error || j.code)) || ("HTTP " + resp.status) };
      } catch (e) {
        out = { error: "could not load the stage: " + ((e && e.message) || e) };
      }
      if (s && typeof s.lines === "number" && out.text != null) {
        // Counted as the serve counts: a final newline ends the last line.
        const n = out.text.split("\n").length - (out.text.endsWith("\n") ? 1 : 0);
        if (n !== s.lines) out.warn = `the stage has ${n} lines, the artifact says ${s.lines}`;
      }
      TEXT.set(k, out);
      return out;
    })();
    TEXT.set(k, p);
    return p;
  }

  let VIEW = null;                     // {rung, lines, lineSrc, ctl} of the body
  let pendingIrScroll = null;          // a follow reload's ladder scroll, for the next render
  function takeIrScroll(body) {
    if (pendingIrScroll == null) return;
    const box = window.RowWin && RowWin.scrollBoxOf ? (RowWin.scrollBoxOf(body) || body) : body;
    box.scrollTop = pendingIrScroll;
    pendingIrScroll = null;
    if (VIEW && VIEW.ctl) VIEW.ctl.refresh();
  }
  function renderText(body, r, text) {
    const lines = String(text).replace(/\n$/, "").split("\n");
    const ls = lineSrcOf(r);
    const isPtx = r.kind === "ptx";
    const html = (i) => {
      const s = ls[i];
      const lk = s ? ` data-lk="${esc(s[0] + ":" + s[1])}"` : "";
      const tip = s ? ` title="${esc(s[0] + ":" + s[1] + (s[2] ? ":" + s[2] : ""))}"` : "";
      return `<div class="row ir-row${s ? " ir-src" : ""}" data-irl="${i + 1}"${lk}${tip}` +
        (isPtx ? ` data-ptx="${i + 1}"` : "") + (r.stage === tileStage() ? ` data-tileir="${i + 1}"` : "") +
        `><span class="ir-ln">${i + 1}</span><span class="ir-tx">${esc(lines[i]) || " "}</span></div>`;
    };
    body.classList.remove("ir-perfbody");
    const ctl = window.RowWin ? RowWin.mount(body, { count: lines.length, html, keep: false }) : null;
    if (!ctl) body.innerHTML = lines.map((_, i) => html(i)).join("");
    VIEW = { rung: r.id, lines, lineSrc: ls, ctl };
    takeIrScroll(body);
    const note = $("irNote");
    if (note) {
      const t = TEXT.get(FILE + "::" + r.stage);
      const joined = ls.filter(Boolean).length;
      note.textContent = `${lines.length} lines · ${joined} joined` +
        (t && t.warn ? " · " + t.warn : "");
      note.title = `${joined} of the ${lines.length} lines carry a Python location` +
        (r.stage === tileStage() && ls === tileJoin().lineSrc
          ? " (through the SASS rows: cuTile's direct Tile IR table)" : "");
    }
    paintMarks(true);
  }

  function renderPerf(body) {
    if (window.RowWin) RowWin.release(body);
    body.classList.add("ir-perfbody");
    const st = perf();
    VIEW = { rung: "python", lines: [], lineSrc: [], ctl: null };
    const note = $("irNote");
    if (!st) { body.innerHTML = '<div class="ir-empty">No function selected.</div>'; if (note) note.textContent = ""; return; }
    const fmtPct = (x) => (x * 100 >= 10 ? Math.round(x * 100) : (x * 100).toFixed(1)) + "%";
    const text = (file, line) => {
      const f = (DATA.files || []).concat(DATA.library_files || []).find((x) => x && x.path === file);
      const src = f ? (f.orig_source != null ? f.orig_source : f.source) : null;
      return src ? (String(src).split("\n")[line - 1] || "").trim() : "";
    };
    const head = `<div class="ir-perfhead"><span>line</span><span>code</span>` +
      `<span title="SASS rows whose own line this is">rows</span>` +
      `<span title="separate stretches of the listing those rows form">runs</span>` +
      `<span title="${esc(st.modeled ? "cycles the rows hold the issue stage (stall) plus their scoreboard waits, single-warp latency model" : "no latency model for this function")}">cycles</span>` +
      `<span title="this line's share of the kernel's modelled cycles">share</span>` +
      `<span title="where the rows sit in the SASS listing (top = first row)">where</span></div>`;
    const rows = st.lines.map((e) => {
      // one path a row, not an element a tick: a megakernel's 190,000 rows made as many elements here
      const ticks = e.positions.slice(0, 400).map((p) =>
        `M${(1000 * p / Math.max(1, st.rows)).toFixed(1)} 1v8`).join("");
      const spreadTip = e.runs > 1
        ? `${e.rows} rows in ${e.runs} separate runs, spread over ${fmtPct(e.spread)} of the listing (rows ${e.first + 1}–${e.last + 1})`
        : `${e.rows} rows in one run (rows ${e.first + 1}–${e.last + 1})`;
      return `<div class="row ir-perf${e.runs > 1 ? " ir-spread" : ""}" data-lk="${esc(e.key)}">` +
        // a long path gives way at its start, so the file's name and the line number stay in view
        `<span class="ir-ploc" title="${esc(e.key)}"><bdi>${esc(e.file)}:${e.line}</bdi></span>` +
        `<span class="ir-pcode">${esc(text(e.file, e.line))}</span>` +
        `<span class="ir-pnum">${e.rows}</span>` +
        `<span class="ir-pnum" title="${esc(spreadTip)}">${e.runs}</span>` +
        `<span class="ir-pnum">${st.modeled ? e.cycles : "–"}</span>` +
        `<span class="ir-pnum ir-share"><b style="width:${(100 * e.share).toFixed(1)}%"></b>${st.modeled ? fmtPct(e.share) : "–"}</span>` +
        `<span class="ir-where" title="${esc(spreadTip)}"><svg viewBox="0 0 1000 10" preserveAspectRatio="none">` +
        `<path d="${ticks}"/></svg></span></div>`;
    }).join("");
    body.innerHTML = head + (rows || '<div class="ir-empty">No SASS row of this function has a Python line.</div>');
    takeIrScroll(body);
    if (note) {
      note.textContent = `${st.lines.length} lines · ${st.rows} rows` +
        (st.modeled ? ` · ${st.cycles} cy` : "");
      note.title = `${st.lines.length} Python lines own ${st.rows} SASS rows (the listing the SASS pane shows)` +
        (st.modeled ? `; ${st.cycles} cycles in the single-warp latency model, an estimate that ignores other warps`
          : "; this function has no latency model");
    }
    paintMarks(true);
  }

  // Over the rows the SASS pane lists (its dead NOP tail cut).
  function perf() {
    const fn = ($("func") || {}).value;
    // Read now: a render can paint before the subject announce hands DATA over.
    const A = DATA && window.AppLive && AppLive.artifact ? AppLive.artifact() : null;
    const data = A && A.file === FILE ? A.data : DATA;
    const F = data && fn && data.functions ? data.functions[fn] : null;
    if (!F) return null;
    const rows = window.AppLive && AppLive.sassRows ? AppLive.sassRows() : (F.split_insns || []);
    if (perfMemo && perfMemo.data === data && perfMemo.fn === fn && perfMemo.rows === rows)
      return perfMemo.stats;
    const stats = lineStats(rows, F.latency);
    perfMemo = { data, fn, rows, stats };
    return stats;
  }

  // `from`: the pane that lit the line (app_sass.js applyLineHl), whose jump choice decides whether the SASS rows move;
  // `still`: a re-run of a line already lit (a pin's re-apply or restore), which moves nothing
  function onLineKey(key, srcEl, from, still) {
    if (!DATA) return;
    curKey = key || null;
    curExact = null;
    clearSassExact();
    if (key && srcEl && srcEl.closest) {
      const sassRow = srcEl.closest("#sass .row[data-i]");
      if (sassRow && window.AppLive && AppLive.sassRow) {
        const ins = AppLive.sassRow(+sassRow.dataset.i);
        if (ins) curExact = { ptx: ins.ptx_line != null ? +ins.ptx_line : null,
                              tileir: tileOf(ins) };
      }
      const ptx = srcEl.closest("#irBody [data-ptx]");
      if (ptx) markSassExact((ins) => ins.ptx_line != null && +ins.ptx_line === +ptx.dataset.ptx);
      const tl = srcEl.closest("#irBody [data-tileir]");
      if (tl) markSassExact((ins) => tileOf(ins) === +tl.dataset.tileir);
    }
    paintTabs();
    const fromLadder = !!(srcEl && srcEl.closest && srcEl.closest("#irBody"));
    // no jump: the ladder's rows light where they are
    const follows = !still && !(window.Panes && Panes.jumpFollows && !Panes.jumpFollows(from));
    paintMarks(!fromLadder && follows);
  }

  let sassExact = [];
  function clearSassExact() {
    sassExact.forEach((el) => el.classList.remove("ir-exact"));
    sassExact = [];
  }
  function markSassExact(pred) {
    const rows = window.AppLive && AppLive.sassRows ? AppLive.sassRows() : [];
    const host = $("sass");
    rows.forEach((ins, i) => {
      if (!ins || ins.label != null || !pred(ins)) return;
      const el = window.Panes && Panes.rowFor ? Panes.rowFor(host, i, false) : null;
      if (el) { el.classList.add("ir-exact"); sassExact.push(el); }
    });
  }

  let marked = [];
  function paintMarks(scroll) {
    marked.forEach((el) => el.classList.remove("ir-hi", "ir-exact"));
    marked = [];
    const body = $("irBody");
    if (!body || !DATA || !VIEW) return;
    const want = new Set(), exact = new Set();
    const r = rungById(VIEW.rung);
    if (curKey) {
      if (VIEW.rung === "python") {
        body.querySelectorAll(`[data-lk="${CSS.escape(curKey)}"]`).forEach((el) => {
          el.classList.add("ir-hi"); marked.push(el);
        });
        if (scroll && marked.length && window.Panes) Panes.scrollIntoBand(body, marked);
        return;
      }
      const idx = indexOf(r);
      ((idx && idx[curKey]) || []).forEach((n) => want.add(n));
    }
    if (curExact && r) {
      if (r.kind === "ptx" && curExact.ptx != null) exact.add(curExact.ptx);
      if (r.stage === tileStage() && curExact.tileir != null) exact.add(curExact.tileir);
    }
    if (!want.size && !exact.size) return;
    let first = Infinity;   // a loop, not a spread: a header line can map to more IR lines than the stack holds
    for (const n of exact) if (n < first) first = n;
    for (const n of want) if (n < first) first = n;
    if (scroll && VIEW.ctl && VIEW.ctl.windowed) VIEW.ctl.at(first - 1, true);
    body.querySelectorAll(".ir-row[data-irl]").forEach((el) => {
      const n = +el.dataset.irl;
      if (want.has(n)) { el.classList.add("ir-hi"); marked.push(el); }
      if (exact.has(n)) { el.classList.add("ir-exact"); if (!want.has(n)) marked.push(el); }
    });
    if (scroll && marked.length && window.Panes) {
      const ex = marked.filter((el) => el.classList.contains("ir-exact"));
      Panes.scrollIntoBand(body, ex.length ? ex : marked);
    }
  }

  // Keyboard parity with the SASS pane.
  function onBodyKey(e) {
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    const body = $("irBody");
    const rows = [...body.querySelectorAll("[data-lk]")];
    if (!rows.length) return;
    e.preventDefault();
    const pinned = window.Panes && Panes.pinnedElement ? Panes.pinnedElement() : null;
    let at = pinned ? rows.indexOf(pinned.closest("[data-lk]")) : -1;
    if (at < 0 && curKey) at = rows.findIndex((el) => el.dataset.lk === curKey);
    const next = at < 0 ? 0 : Math.max(0, Math.min(rows.length - 1, at + (e.key === "ArrowDown" ? 1 : -1)));
    const el = rows[next];
    if (!el) return;
    el.scrollIntoView({ block: "nearest" });
    if (pinned === el) return;
    el.click();                         // the page's click-to-pin path
  }

  document.addEventListener("kscope:pin-changed", () => {
    if (!DATA) return;
    pinnedKey = (window.Panes && Panes.pinActive && Panes.pinActive()) ? curKey : null;
  });

  // GET /api/import_events?since=&wait= (docs/IMPORT_BINARY.md §7); no since returns the current cursor at once.
  const FOLLOW = {
    state: "idle",                     // idle | on | off | error
    seq: null, errors: 0, polls: Panes.latest(), poll: null,   // the latest poll loop wins; poll: the one running
    sync() {
      const want = !!DATA && !!setting("import.follow") && !Panes.preview();   // a visitor's preview follows nothing
      if (!DATA) { this.stop("idle"); return; }
      if (!want) { this.stop("off"); return; }
      if (!this.poll) this.start();
      paintFollow();
    },
    stop(state) {
      this.polls.cancel();
      this.poll = null;
      this.state = state;
      // Leaving the imported mode drops the cursor; turning follow off keeps it so it catches up later.
      if (state === "idle") this.seq = null;
      paintFollow();
    },
    async start() {
      const poll = this.poll = this.polls.begin();
      this.state = "on";
      this.errors = 0;
      while (poll.live()) {
        // a loop that began before the status said this is a visitor's preview ends at its next turn
        if (Panes.preview()) { this.stop("off"); return; }
        // A hidden tab follows nothing, and catches up from its cursor once shown. The follow is the page's own poll
        // (POLL_HEADER), so it never keeps its person's serve from its idle stop, nor starts a stopped one: the front
        // answers it then, with no events and the wait it asks (serve/people_http.py page_poll, resting_answer).
        if (document.hidden) { await shown(); continue; }
        const q = this.seq == null ? "" : "since=" + encodeURIComponent(this.seq) + "&wait=25";
        let j = null;
        try {
          const r = await fetch("api/import_events" + (q ? "?" + q : ""),
                                { cache: "no-store", signal: poll.signal, headers: { "X-KScope-Poll": "1" } });
          if (r.ok) j = await r.json();
        } catch (e) {
          if (!poll.live()) return;
        }
        if (!poll.live()) return;
        if (!j || j.ok === false) {
          this.errors++;
          this.state = "error";
          paintFollow();
          await sleep(Math.min(30000, 1000 * 2 ** Math.min(this.errors, 5)));
          continue;
        }
        if (this.state !== "on") { this.state = "on"; paintFollow(); }
        this.errors = 0;
        const first = this.seq == null;
        const evs = Array.isArray(j.events) ? j.events : [];
        // A reply with neither cursor must not replay the same events forever.
        const top = evs.reduce((m, e) => (e && typeof e.seq === "number" && e.seq > m ? e.seq : m),
                               typeof this.seq === "number" ? this.seq : -1);
        if (typeof j.seq === "number") this.seq = j.seq;
        else if (top >= 0) this.seq = top;
        if (!first && evs.length) {
          // A failed reload must not end the poll.
          try { await onEvents(evs, poll); } catch (e) { console.error("import follow", e); }
        }
        // The serve holds its limit of long polls, or the front answered for a stopped serve, at once: wait as asked.
        if (j.busy || j.resting) await sleep(Math.max(250, Math.min(30000, +j.retry_ms || 1000)));
      }
    },
  };
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const shown = () => new Promise((r) => {
    const on = () => { if (!document.hidden) { document.removeEventListener("visibilitychange", on); r(); } };
    document.addEventListener("visibilitychange", on);
  });
  if (window.KSettings) KSettings.on("import.follow", () => FOLLOW.sync());

  async function onEvents(evs, poll) {
    const imports = evs.filter((e) => e && (e.kind == null || e.kind === "import") && e.name);
    const launches = evs.filter((e) => e && e.kind === "launch" && e.name && e.launch_id);
    // Launches first, before any await: the cursor is already past them.
    if (launches.length && setting("import.follow")) onLaunches(launches);
    if (!imports.length) return;
    await onImports(imports, poll);
  }
  const WAITING = new Map();
  function announceWaiting() {
    if (!DATA || !WAITING.size) return;
    const cur = importOf(DATA).cubin_sha256;
    let hit = null;
    WAITING.forEach((w, id) => {
      if (w.name !== nameOf(FILE)) { WAITING.delete(id); return; }
      if (cur && w.row.cubin_sha256 === cur) { hit = w.row; WAITING.delete(id); }
    });
    if (hit) showLaunchNote(launchesOf(DATA).find((l) => l.id === hit.id) || hit);
  }
  async function onImports(imports, poll) {
    try { if (window.AppLive && AppLive.refreshIndex) await AppLive.refreshIndex(); } catch (e) { /* offline */ }
    if (poll != null && !poll.live()) return;
    if (!setting("import.follow")) return;
    // a kernel the person opens, before the event or while the index is read, keeps the screen; a function picked
    // within the one on screen does not stop the reload
    if (window.AppLive && AppLive.loadTarget && AppLive.loadTarget() !== FILE) return;
    const mine = imports.filter((e) => DATA && nameOf(FILE) === e.name);
    if (!mine.length) return;
    await followTo(mine[mine.length - 1]);
  }

  // A launch (docs/IMPORT_BINARY.md §8.4) is not a new version, so nothing reloads; listeners follow kscope:import-changed.
  function onLaunches(evs) {
    const mine = evs.filter((e) => DATA && nameOf(FILE) === e.name);
    if (!mine.length || !DATA.import || typeof DATA.import !== "object") return;
    const have = new Set(launchesOf(DATA).map((l) => l.id));
    const rows = Array.isArray(DATA.import.launches) ? DATA.import.launches.slice() : [];
    const fresh = [];
    mine.forEach((e) => {
      if (have.has(e.launch_id)) return;
      have.add(e.launch_id);
      const row = { id: e.launch_id, symbol: e.symbol || null, cubin_sha256: e.cubin_sha256 || null,
                    gpu: e.gpu || null, sm: e.sm || null, stored_at: e.at || null };
      rows.unshift(row);                   // newest first, as the serve lists them
      fresh.push(row);
    });
    // Announced even when the artifact already lists it (its rebuild reloaded first).
    const base = importOf(DATA).cubin_sha256;
    const now = mine.filter((e) => base && e.cubin_sha256 === base);
    if (now.length) {
      const e = now[now.length - 1];
      showLaunchNote(launchesOf(DATA).find((l) => l.id === e.launch_id) ||
                     fresh.find((l) => l.id === e.launch_id));
    }
    if (!fresh.length) return;
    DATA.import.launches = rows;
    fresh.filter((l) => l.cubin_sha256 !== base).forEach((l) => {
      if (WAITING.size >= 16) WAITING.delete(WAITING.keys().next().value);
      WAITING.set(l.id, { name: nameOf(FILE), row: l });
    });
    changed("launch", fresh);
  }
  function changed(kind, launches) {
    try {
      window.dispatchEvent(new CustomEvent("kscope:import-changed",
        { detail: { kind, file: FILE, launches: launches || [] } }));
    } catch (e) { /* no listeners */ }
  }
  function launchNoteEl() {
    const host = $("ksNotices") || document.body;
    let b = $("impLaunchNote");
    if (!b) {
      b = document.createElement("span");
      b.id = "impLaunchNote";
      b.className = "ks-note imp-banner imp-launch-note";
      b.setAttribute("role", "status");
      host.appendChild(b);
    }
    return b;
  }
  function hideLaunchNote() { const b = $("impLaunchNote"); if (b) b.hidden = true; }
  function showLaunchNote(l) {
    const b = launchNoteEl();
    b.hidden = false;
    b.dataset.launch = l.id;
    b.title = "A launch of this build was captured: run and time replay it through the plan's " +
      "[param_bytes] table.\nlaunch " + l.id;
    // A multi-kernel artifact names the other kernel.
    const fn = ($("func") || {}).value || null;
    const sym = symbolOf(DATA, fn);
    const other = l.symbol && sym && l.symbol !== sym;
    b.innerHTML = `<b>launch captured</b> ${esc(launchLine(l))} · ` +
      (other ? `of ${esc(l.symbol)}; this kernel ${canRunFor(DATA, fn) ? "can run" : "still needs its own"} `
             : canRunFor(DATA, fn) ? "this kernel can run now " : "") +
      `<button type="button" class="ed-btn" id="impLaunchPlan" title="Show the plan that replays it">plan</button>` +
      ` <button type="button" class="ed-btn imp-x" id="impLaunchX" title="Dismiss">×</button>`;
    $("impLaunchPlan").onclick = () => {
      if (window.Panes && Panes.setPaneVisible) Panes.setPaneVisible("output", true);
      if (window.OutputPane && OutputPane.selectTab) OutputPane.selectTab("launch");
    };
    $("impLaunchX").onclick = hideLaunchNote;
  }

  // Reload in place, keeping the reader's place; an unapplied SASS draft is never thrown away by a rebuild.
  async function followTo(ev, opts) {
    if (!DATA || !window.AppLive) return false;
    const draft = window.SassEditor && SassEditor.current ? SassEditor.current() : null;
    if (draft && draft.dirty && !(opts && opts.force)) {
      showPending(ev);
      return false;
    }
    const file = FILE, old = DATA;
    const fn = ($("func") || {}).value;
    const keep = {
      key: pinnedKey || null, rung: RUNG,
      sass: scrollOf($("sass")), ir: scrollOf($("irBody")),
      src: srcScroll(),
    };
    const oldRows = (AppLive.sassRows ? AppLive.sassRows() : []).slice();
    // The patch-stack refresh after the load re-renders SASS and releases any pin: put the selected line back then too.
    const repin = afterActiveSass(() => {
      if (FILE === file && keep.key && AppLive.selectLineKey &&
          !(window.Panes && Panes.pinActive && Panes.pinActive()))
        AppLive.selectLineKey(keep.key);
    });
    try {
      await AppLive.reloadKernel(file);
    } catch (e) {
      repin.cancel();
      showPending(ev, "the new build could not be loaded: " + ((e && e.message) || e));
      return false;
    }
    repin.arm();
    if (FILE !== file || DATA === old) return false;
    const same = importOf(DATA).bundle_sha && importOf(DATA).bundle_sha === importOf(old).bundle_sha;
    if (keep.rung && rungById(keep.rung) && keep.rung !== RUNG) setRung(keep.rung);
    restoreScroll($("sass"), keep.sass);
    pendingIrScroll = keep.ir ? keep.ir.top : null;
    restoreScroll($("irBody"), keep.ir);
    restoreSrc(keep.src);
    if (keep.key && AppLive.selectLineKey) AppLive.selectLineKey(keep.key);
    // A launch stored before its build's import event is announced now that the build it was captured on is on screen.
    changed("import");
    announceWaiting();
    if (same) return true;
    // Registers from EIATTR_REGCOUNT when both builds carry it, else the highest R used.
    const summary = diffSummary(oldRows, AppLive.sassRows ? AppLive.sassRows() : []);
    const cur = ($("func") || {}).value || fn;
    const rb = (importOf(old).registers || {})[fn], ra = (importOf(DATA).registers || {})[cur];
    if (typeof rb === "number" && typeof ra === "number") { summary.regsBefore = rb; summary.regsAfter = ra; }
    showBanner(ev, summary, { data: old, fn, file });
    return true;
  }
  // After arm(), within 8 s.
  function afterActiveSass(fn) {
    let armed = false, done = false, timer = null;
    const stop = () => { done = true; window.removeEventListener("kernelscope:active-sass", on); clearTimeout(timer); };
    const on = () => { if (armed && !done) { stop(); fn(); } };
    window.addEventListener("kernelscope:active-sass", on);
    timer = setTimeout(stop, 8000);
    return { arm() { armed = true; }, cancel: stop };
  }
  function scrollOf(el) {
    const box = el && (window.RowWin && RowWin.scrollBoxOf ? RowWin.scrollBoxOf(el) : el);
    return box ? { box, top: box.scrollTop } : null;
  }
  function restoreScroll(el, s) {
    if (!s) return;
    const box = el && (window.RowWin && RowWin.scrollBoxOf ? RowWin.scrollBoxOf(el) : el) || s.box;
    if (box) box.scrollTop = s.top;
  }
  function srcScroll() {
    const ed = window.SrcView && SrcView._editor ? SrcView._editor() : null;
    return ed ? ed.getScrollTop() : null;
  }
  function restoreSrc(top) {
    const ed = window.SrcView && SrcView._editor ? SrcView._editor() : null;
    if (ed && top != null) ed.setScrollTop(top);
  }

  let PREV = null;                     // {data, fn, file, vid} the banner diffs against
  function bannerEl() {
    const host = $("ksNotices") || document.body;
    let b = $("impBanner");
    if (!b) {
      b = document.createElement("span");
      b.id = "impBanner";
      b.className = "ks-note imp-banner";
      b.setAttribute("role", "status");
      host.appendChild(b);
    }
    return b;
  }
  // An unapplied SASS draft held the build, or the load failed (why).
  function showPending(ev, why) {
    const b = bannerEl();
    const file = FILE;
    b.hidden = false;
    b.dataset.kind = why ? "failed" : "pending";
    b.removeAttribute("title"); b.removeAttribute("data-kstip");
    b.innerHTML = `<b>new build</b>${ev && ev.at ? " " + esc(clockOf(ev.at)) : ""}` +
      (why ? ` · ${esc(why)} ` : ` · your SASS draft is not applied yet `) +
      `<button type="button" class="ed-btn" id="impLoadBtn"${why ? ""
        : ' title="Load the new build (the SASS draft is discarded)"'}>${why ? "retry" : "load it"}</button>` +
      ` <button type="button" class="ed-btn imp-x" id="impBannerX" title="Dismiss">×</button>`;
    $("impLoadBtn").onclick = () => { if (FILE === file) followTo(ev, { force: true }); };
    $("impBannerX").onclick = () => { b.hidden = true; };
  }
  function hideBanner() {
    const b = $("impBanner");
    if (b) b.hidden = true;
    PREV = null;
  }
  function showBanner(ev, s, prev) {
    const b = bannerEl();
    b.dataset.kind = "rebuilt";
    PREV = Object.assign({ vid: (ev && ev.previous_version_id) || null }, prev);
    const when = clockOf(ev && ev.at) || clockOf(importOf(DATA).captured_at);
    const from = (ev && ev.host) || importOf(DATA).host;
    b.hidden = false;
    b.title = "A new build of this kernel arrived and replaced the view in place. " +
      "Your selected line and scroll were kept." +
      (ev && ev.version_id ? "\nversion " + ev.version_id : "") +
      (PREV.vid ? "\nprevious " + PREV.vid : "");
    b.innerHTML = `<b>rebuilt</b>${when ? " " + esc(when) : ""}${from ? " from " + esc(from) : ""}` +
      ` · <span class="imp-sum">${esc(summaryText(s))}</span> ` +
      `<button type="button" class="ed-btn" id="impDiffBtn" title="Opens in the SASS pane's diff mode">SASS diff vs previous</button>` +
      ` <button type="button" class="ed-btn imp-x" id="impBannerX" title="Dismiss">×</button>`;
    $("impDiffBtn").onclick = () => diffVsPrevious();
    $("impBannerX").onclick = hideBanner;
  }
  function diffVsPrevious() {
    if (!PREV || !window.SassDiff || !SassDiff.useReference) return false;
    const fns = new Map();
    Object.keys(PREV.data.functions || {}).forEach((f) => fns.set(f, PREV.data.functions[f]));
    SassDiff.useReference(nameOf(PREV.file), { vid: PREV.vid || "previous-import",
      label: "the previous import" + (PREV.vid ? " (" + PREV.vid + ")" : ""), fns });
    if (window.Panes && Panes.setPaneVisible) Panes.setPaneVisible("sass", true);
    return true;
  }

  window.KImport = Object.assign({}, PURE, {
    active, register,
    is: isImported,
    badgeHtml,
    onLineKey,
    followTo, diffVsPrevious,
    state: () => ({ file: FILE, rung: RUNG, key: curKey, pinnedKey, follow: FOLLOW.state, seq: FOLLOW.seq }),
    setRung,
    canRun: (fn) => canRunFor(DATA, fn === undefined ? (($("func") || {}).value || null) : fn),
    need: (fn) => launchNeed(DATA, fn === undefined ? (($("func") || {}).value || null) : fn),
    verbs: () => ((window.UICaps && UICaps.caps && UICaps.caps.import_verbs) || []).slice(),
    data: () => DATA,
    onLaunches,
  });
  // The pane registers with the first imported artifact; the markup stays in index.html, hidden until then.
})();
