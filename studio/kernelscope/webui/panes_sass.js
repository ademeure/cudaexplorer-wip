"use strict";
// The SASS row's markup for every listing: exact ISA deep-links, register roles, the pipe column and opcode selection.
(function () {
  const { esc, hex, probeStatus, statusSync } = window.PanesBase;
  let notifySettings;
  function bind(h) {
    ({ notifySettings } = h);
  }
  // An ISA deep-link is pinned to the artifact's SM, the opcode and its exact 128-bit word, landing on that
  // instruction in the viewer's browse view. KSettings "links.isaBase" owns the base ("off" disables).
  function configuredIsaBase() { return String(KSettings.get("links.isaBase") || "").trim(); }
  // setting, then the gateway sibling, then the serve's `isa_viewer_url`, then a viewer found on this computer
  // (IsaLinks.resolveSource)
  let foundIsaBase = "";
  function isaSource() {
    if (!window.IsaLinks) return { base: "", source: "" };
    const st = window.UICaps && UICaps.status ? UICaps.status() : null;
    return IsaLinks.resolveSource({ setting: configuredIsaBase(), loc: location,
                                    advertised: st && st.isa_viewer_url, found: foundIsaBase });
  }
  function sassIsaBase() { return isaSource().base; }
  // A page on this computer with no viewer set, sibling or advertised asks IsaLinks.LOCAL_VIEWER whether a viewer
  // answers there (sass-isa/viewer/run.sh's address), and connects to it if one does; the Atlas pane shows the
  // address and Change (atlaspane.js), so the connection is never a hidden one. Only a viewer's own list of SMs
  // counts: the viewer names a page on this computer in Access-Control-Allow-Origin (sass-isa/viewer/server/http.py,
  // _send_cors), so the page reads it,
  // and anything else on that port is no viewer. Resolves to whether one answered. Until the first look ends the
  // pane says it is looking (isLookingForIsa), not that none answers.
  // isaLookStart: when the pane began to say it is looking (performance.now()), for the clock its "Looking" shows:
  // from this script's start until the first look ends, then from each later look that starts with none out
  let isaLooks = 0, isaLooked = false, isaLookGen = 0, isaLookStart = performance.now();
  async function lookForIsaViewer() {
    const src = isaSource().source;
    if (src && src !== "found") return false;
    if (!window.IsaLinks || !IsaLinks.loopbackPage(location)) return false;
    let answered = false;
    const gen = ++isaLookGen;                   // only the newest look sets what was found
    if (!isaLooks++ && isaLooked) isaLookStart = performance.now();
    try {
      const ask = new AbortController(), timer = setTimeout(() => ask.abort(), 2000);
      try {
        const r = await fetch(IsaLinks.LOCAL_VIEWER + "api/archs", { cache: "no-store", signal: ask.signal });
        const said = r.ok ? await r.json() : null;
        answered = !!said && Array.isArray(said.archs);
      } finally { clearTimeout(timer); }
    } catch (e) { answered = false; }
    isaLooks--;
    isaLooked = true;
    if (gen !== isaLookGen) {                   // a newer look, still out or done, has the last word
      // but if this one ended last, the pane's "Looking" ends with it
      if (!isaLooks) { try { document.dispatchEvent(new CustomEvent("kscope:isa-look")); } catch (e) { /* a listener threw */ } }
      return answered;
    }
    const now = answered ? IsaLinks.LOCAL_VIEWER : "";
    if (now !== foundIsaBase) { foundIsaBase = now; isaBaseChanged(); }
    else { try { document.dispatchEvent(new CustomEvent("kscope:isa-look")); } catch (e) { /* a listener threw */ } }
    return answered;
  }
  const isLookingForIsa = () => isaLooks > 0 || !isaLooked;
  const isaLookStartedAt = () => (isLookingForIsa() ? isaLookStart : null);
  // The base the listeners last heard, or were drawn with at load (a saved setting, the gateway's viewer). A status
  // re-read announces the base only when it differs from this one. Announcing it again dropped the atlas pane's
  // default frame, after a setting change and on a page's first status read.
  var lastIsaBase = sassIsaBase();
  function announceIsaBase() {
    lastIsaBase = sassIsaBase();
    try { document.dispatchEvent(new CustomEvent("kscope:isa-base")); } catch (e) { /* a listener threw */ }
  }
  // a status re-read can change the advertised viewer: say so as a setting change does
  function noteIsaBase() {
    if (sassIsaBase() !== lastIsaBase) announceIsaBase();
  }
  const isaBaseChanged = () => {
    if (window.AppLive && AppLive.rerenderSass) { try { AppLive.rerenderSass(); } catch (e) { /* no data yet */ } }
    announceIsaBase();
  };
  KSettings.on("links.isaBase", () => { isaBaseChanged(); notifySettings(); lookForIsaViewer(); });
  probeStatus().then(st => {
    if (st && st.isa_viewer_url && !configuredIsaBase()) isaBaseChanged();
    else lookForIsaViewer();
  }, () => lookForIsaViewer());
  const attrEsc = (typeof escAttr === "function") ? escAttr : esc;
  const opcodeIds = new WeakMap();
  let opcodeSerial = 0, selectedOpcode = null;
  function opcodeId(ins) {
    if (!opcodeIds.has(ins)) opcodeIds.set(ins, String(++opcodeSerial));
    return opcodeIds.get(ins);
  }
  function sassCodeHtml(ins, wrap) {
    const m = String(ins.sass || "").match(/^(\s*(?:@!?U?P\w+\s+)?)([A-Z_][A-Z0-9_]*)([\s\S]*)$/);
    const part = text => wrap ? wrap(esc(text), ins) : esc(text);
    return m ? part(m[1]) + esc(m[2]) + part(m[3]) : part(ins.sass || "");
  }
  const instructionOrdinals = new WeakMap();
  function instructionNumber(insns, i) {
    if (!insns) return i + 1;
    let ordinals = instructionOrdinals.get(insns);
    if (!ordinals) {
      let n = 0;
      ordinals = insns.map(ins => ins.label == null ? ++n : null);
      instructionOrdinals.set(insns, ordinals);
    }
    return ordinals[i];
  }
  function addressCellHtml(ins, ordinal, title) {
    const addr = hex(ins.addr || 0);
    const shown = KSettings.get("sass.instructionNumbers") && ordinal != null ? ordinal : addr;
    return `<span class="gutter g-addr" data-address="${addr}" data-ordinal="${ordinal ?? ""}" title="${attrEsc(title || "address " + addr)}"${title ? "" : ' data-tip="row"'}>${shown}</span>`;
  }
  KSettings.on("sass.instructionNumbers", v => {
    document.querySelectorAll(".g-addr[data-address]").forEach(el => {
      el.textContent = v && el.dataset.ordinal ? el.dataset.ordinal : el.dataset.address;
    });
    // the rows on screen are updated in place (here, and the marks' tips in sassmarks.js); a long listing's
    // off-screen rows are cached HTML in the old unit, so they are drawn afresh when scrolled in
    const win = window.RowWin && RowWin.of(document.getElementById("sass"));
    if (win && win.forget) win.forget();
  });
  // Roles belong to occurrences, not register names. A predicate guard reads before the opcode; a repeated
  // destination in the operands reads the old value.
  function registerRolesHtml(html, ins, writes, reads) {
    const dests = new Set(writes || ins.dests || []), srcs = new Set(reads || ins.srcs || []);
    const opAt = html.indexOf('class="op-isa');
    const source = String(ins.sass || "");
    const sourceTokens = [...source.matchAll(/\b(?:UR|UP|R|P)\d+\b/g)];
    const head = source.match(/^\s*(?:@!?U?P\w+\s+)?([A-Z_][A-Z0-9_.]*)/);
    const opcode = head ? head[1] : "";
    const root = opcode.split(".")[0], bits = Number(opcode.match(/\.(64|128|256)(?:\.|$)/)?.[1] || 32);
    // [start, end) of each operand after the opcode, split at commas outside brackets
    const operands = [];
    if (head) {
      let s = head[0].length, depth = 0;
      for (let k = s; k <= source.length; k++) {
        const c = source[k];
        if (c === "[") depth++;
        else if (c === "]") depth--;
        else if (k === source.length || (c === "," && depth === 0)) { operands.push([s, k]); s = k + 1; }
      }
    }
    const operandAt = (i) => operands.findIndex(([s, e]) => s <= i && i < e);
    const isPred = ([s, e]) => /^\s*!?U?P(?:\d+|T)\s*$/.test(source.slice(s, e));
    // IMAD.WIDE: the result and the addend (the last non-predicate operand) are 64-bit pairs
    let addend = -1;
    if (/^U?IMAD$/.test(root) && /\.WIDE\b/.test(opcode))
      for (let k = operands.length - 1; k > 0; k--) if (!isPred(operands[k])) { addend = k; break; }
    // pass 1: every occurrence's width; the oracle R/W sets decide its words, never adding a dependency flow lacks.
    const toks = [...html.matchAll(/<span class="reg" data-reg="([^"]+)"[^>]*>/g)].map((m, k) => {
      const reg = m[1], guard = opAt >= 0 && m.index < opAt, src = sourceTokens[k];
      const before = src ? source.slice(0, src.index) : "";
      const after = src ? source.slice(src.index + reg.length) : "";
      const inAddress = before.lastIndexOf("[") > before.lastIndexOf("]");
      const descriptor = /desc\[$/.test(before);
      const operand = src ? operandAt(src.index) : -1;
      const bank = reg.match(/^(U?R)(\d+)$/);
      let width = 1;
      if (bank && !guard) {
        if (/^\.64\b/.test(after) || descriptor) width = 2;
        else if (!inAddress && /^(LDG|LDC|LDCU|ULDC|LDL|LDS|STG|STL|STS)$/.test(root))
          width = bits === 256 ? 4 : bits / 32; // .256 spells two separate quads
        else if (addend >= 0 && (operand === 0 || operand === addend)) width = 2;
      }
      const words = bank ? Array.from({length: width}, (_, j) => bank[1] + (+bank[2] + j)) : [reg];
      return { reg, guard, words, operand };
    });
    // Widths the text does not spell come from the oracle's R/W sets, by sass-isa's rule (tools/stall/sass_rw.py
    // operand_roles): an unnamed word of a role is the next unit of the register below it (CS2R, DFMA, HMMA, ...).
    // GPRs only. The destination run: operand 0 when all its registers are written, then each following bare operand
    // written and not read, and ptxas's placeholders (PT; RZ after a predicate).
    const destOps = new Set();
    for (let k = 0, lastPred = false; k < operands.length; k++) {
      const text = source.slice(operands[k][0], operands[k][1]).trim();
      const names = [...text.matchAll(/\b(UR|UP|R|P)(\d+|Z|T)\b/g)];
      if (!names.length || text.includes("[")) break;
      const real = names.filter((m) => /\d/.test(m[2])).map((m) => m[1] + m[2]);
      const isDest = k === 0 ? real.every((r) => dests.has(r))
        : real.length ? real.every((r) => dests.has(r)) && !real.some((r) => srcs.has(r))
        : text === "PT" || (text === "RZ" && lastPred);
      if (!isDest) break;
      destOps.add(k);
      lastPred = names[0][1] === "P" || names[0][1] === "UP";
    }
    const destTok = new Map();          // a word a destination names -> its token
    toks.forEach((t) => { if (!t.guard && destOps.has(t.operand)) destTok.set(t.reg, t); });
    // pass 2, in text order: a written register's first occurrence writes and claims every word it spans
    // (`IMAD.WIDE R4, R4, R5`: R5 is a source) and the written words above it up to another destination.
    const seen = new Set();
    toks.forEach((t) => {
      t.write = !t.guard && dests.has(t.reg) && !seen.has(t.reg);
      if (t.write) {
        const b = t.reg.match(/^(U?R)(\d+)$/);
        if (b) for (let j = +b[2] + t.words.length; t.words.length < 256; j++) {
          const w = b[1] + j, named = destTok.get(w);
          if (!dests.has(w) || seen.has(w) || (named && named !== t)) break;
          t.words.push(w);
        }
        t.words.forEach((w) => seen.add(w));
      } else if (!t.guard) seen.add(t.reg);
    });
    // pass 3: a read word no token names is the next unit of the reading tokens ending just below it
    // (`DFMA R14, R14, R14, R14` reads R15); ascending, so vectors grow a unit at a time.
    const reading = toks.filter((t) => !t.write && !t.guard && /^U?R\d+$/.test(t.reg));
    const unit = (w) => { const m = w.match(/^(U?R)(\d+)$/); return m ? [m[1], +m[2]] : null; };
    [...srcs].map((w) => [w, unit(w)]).filter(([, u]) => u)
      .sort((a, b) => (a[1][0] < b[1][0] ? -1 : a[1][0] > b[1][0] ? 1 : a[1][1] - b[1][1]))
      .forEach(([w, [kind, num]]) => {
        if (reading.some((t) => t.words.includes(w))) return;
        const below = kind + (num - 1);
        reading.forEach((t) => {
          if (t.words[t.words.length - 1] === below && t.words.length < 256) t.words.push(w);
        });
      });
    // a write is also a read only when no other occurrence spans it (`LDG.E R7, desc[UR4][R6.64]`)
    let n = 0;
    return html.replace(/<span class="reg" data-reg="([^"]+)"[^>]*>/g, (tag) => {
      const t = toks[n++];
      const other = toks.some((o) => o !== t && o.words.includes(t.reg));
      const role = t.write ? (srcs.has(t.reg) && !other ? "readwrite" : "write") : "read";
      const rd = role === "write" ? [] : t.words.filter((r) => srcs.has(r));
      const wr = role === "read" ? [] : t.words.filter((r) => dests.has(r));
      return tag.slice(0, -1) + ` data-role="${role}" data-read-regs="${rd.join(" ")}" data-write-regs="${wr.join(" ")}">`;
    });
  }
  function opcodeIsaWrap(html, ins, writes) {
    if (!ins || ins.sass == null) return html;
    const m = String(ins.sass).match(/^\s*(?:@!?U?P\w+\s+)?([A-Z_][A-Z0-9_]*)/);
    if (!m) return html;
    const op = m[1], id = opcodeId(ins);
    const regs = writes || ins.dests || [];
    const outputs = regs.length > 1 ? `writes ${regs.join(", ")}` : "";
    const arch = ins.arch || (window.AppLive && AppLive.arch ? AppLive.arch() : null);
    const href = window.IsaLinks && IsaLinks.exactHref(sassIsaBase(), arch, ins.ic, {opcode: op});
    const attrs = `class="op-isa${selectedOpcode?.op === op ? " op-selected" + (selectedOpcode.id === id ? " op-origin" : "") : ""}" data-opcode="${op}" data-opid="${id}"`
      + (href ? ` href="${attrEsc(href)}" target="_blank" rel="noopener noreferrer"` : ` role="button"`)
      // one Tab stop for the whole listing: the arrows walk the opcodes
      + ` tabindex="-1" data-tip="row"`
      + (outputs ? ` data-outputs="${attrEsc(outputs)}" title="${attrEsc(outputs)}"` : "");
    // the mnemonic first, before register wrapping can mistake R2P for R2
    const re = new RegExp("(^|[>\\s@])(" + op + ")(?![A-Za-z0-9_])");
    if (re.test(html)) return html.replace(re, `$1<a ${attrs}>$2</a>`);
    return html;
  }
  // The pipe column comes from the arch's pipe catalog (sass-isa schemas/<arch>/pipes.json) via POST /api/sass_pipes
  // (docs/PIPELINE_VIEW.md), and the column stays hidden until a row has one. One ask per
  // listing goes out by name when the fetch starts (primePipesFor) and primePipes asks what it missed. A refusal in
  // words is final; a lost ask retries after PIPE_RETRY_MS[n], then says "unreachable".
  // arch + " " + form -> entry, or null (no pipe data). Every change bumps PIPES_GEN, so a reader may keep what it
  // worked out from the catalog while the generation stands (sassstats.js's counts).
  let PIPES_GEN = 0;
  const PIPES = new (class extends Map {
    set(k, v) { PIPES_GEN++; return super.set(k, v); }
    delete(k) { PIPES_GEN++; return super.delete(k); }
    clear() { PIPES_GEN++; return super.clear(); }
  })();
  const pipesGen = () => PIPES_GEN;
  const PIPE_WANT = new Map();          // arch -> forms the next ask carries
  const PIPE_INFLIGHT = new Map();      // arch + " " + form -> the ask carrying it
  const PIPE_TRIES = new Map();         // arch -> lost asks in a row
  const PIPE_HOLD = new Map();          // arch -> no ask before this time
  const PIPE_REASK = new Map();         // arch -> forms the scheduled retry carries
  const PIPE_RETRY_MS = [1000, 4000, 15000], PIPE_MAX_OPS = 4096, PIPE_MAX_OP = 128;
  const PIPE_FORMS_OF = new WeakMap();  // a rows array -> its [own arch or "", form] pairs
  const PIPE_ART = new Map();           // arch -> the by-name ask in flight
  const PIPE_UNITS = new Map();         // arch -> the timing law's unit labels (sass_pipes unit_labels), where it has one
  let pipeTimer = null;
  const pipeForm = (ins) => String(ins.sass || "").replace(/^\s*@!?U?P\w+\s+/, "").trim().split(/\s+/)[0].replace(/;$/, "");
  const pipeArch = (ins) => ins.arch || (window.AppLive && AppLive.arch ? AppLive.arch() : null);
  // The compiler can supply a listing even when no local ISA tables are installed.
  const compilerOnly = (arch) => window.Boundary?.cudaOnlyReason?.(arch);
  const pipeLookup = (st) => !!(st && st.sass_pipe && st.sass_pipe.pipes);
  // The column shows once a row's pipe is answered, and stays: a listing is drawn only with its answers in
  // (pipesPending), so a new subject has nothing pending to hide.
  function pipelineKnown() { document.body.classList.add("pipe-known"); }
  // The shown name of a catalog pipe label: the FMA sub-pipes read short. The catalog's strings stay data.
  const PIPE_SHOWN = { "fma(heavy|lite)": "fma", "fma(heavy)": "fma-heavy", "fma(lite)": "fma-lite",
                       "fma(heavy+lite)": "fma-dual" };
  const pipeLabel = (label) => (Object.prototype.hasOwnProperty.call(PIPE_SHOWN, label) ? PIPE_SHOWN[label] : label);
  // `fma` alone is also the catalog's bare pipe, so the hover says which sub-pipe
  const PIPE_WORDS = { "fma(heavy|lite)": "heavy or lite, one per instruction", "fma(heavy)": "the heavy sub-pipe",
                       "fma(lite)": "the lite sub-pipe", "fma(heavy+lite)": "heavy and lite at once" };
  const pipeLabelTip = (label) => pipeLabel(label) +
    (Object.prototype.hasOwnProperty.call(PIPE_WORDS, label) ? ": " + PIPE_WORDS[label] : "");
  // "control": NCU attributed the form to no pipe (pipemodel.ncu_no_pipe). The hover names the pipe only, and a
  // refusal (e.code) keeps its words.
  function pipeTip(e, form) {
    if (e === null) return `${form}: no pipe data`;
    if (e.ncu_no_pipe) return "pipe control: no execution pipe of its own";
    if (e.code) return `${form}: no pipe data (${e.code})` + ((e.provenance || {}).text ? `: ${e.provenance.text}` : "");
    if (e.pipe === "nodata") return `${form}: no pipe data`;
    return e.pipe === "nopipe" ? "no execution pipe" : "pipe " + pipeLabelTip(e.label);
  }
  // undefined = not answered yet (blank), null = no pipe data
  function pipeCellHtml(e, arch, form, id, mode) {
    const a = `class="sass-pipeline" data-opid="${id}" data-arch="${attrEsc(arch || "")}" data-form="${attrEsc(form)}" data-mode="${mode}"`;
    if (e === undefined) return `<span ${a} data-pipeline="pending"><span></span></span>`;
    if (e === null || e.pipe === "nodata")
      return `<span ${a} data-pipeline="none"${e && e.code ? ` data-code="${attrEsc(e.code)}"` : ""} data-kstip="${attrEsc(pipeTip(e, form))}">` +
        `<span>no pipe data</span></span>`;
    const pv = e.provenance || {};
    const ncu = !!e.ncu_no_pipe;
    const name = pipeLabel(e.label);
    // data-label: the shown name, so a label can have its own colour (style.css)
    return `<span ${a} data-pipeline="${attrEsc(e.pipe)}" data-label="${attrEsc(name)}" data-basis="${attrEsc(pv.basis || "")}"` +
      (ncu ? ` data-ncu="nopipe"` : "") +
      ` aria-label="pipeline ${attrEsc(name)}" data-tip="row" data-kstip="${attrEsc(pipeTip(e, form))}">` +
      `<span>${esc(name)}</span></span>`;
  }
  function rowForms(rows) {
    let out = PIPE_FORMS_OF.get(rows);
    if (!out) {
      const seen = new Set();
      out = [];
      for (const ins of rows) {
        if (!ins || !ins.sass) continue;
        const f = pipeForm(ins);
        const k = (ins.arch || "") + " " + f;
        if (f && !seen.has(k)) { seen.add(k); out.push([ins.arch || "", f]); }
      }
      PIPE_FORMS_OF.set(rows, out);
    }
    return out;
  }
  function artifactForms(data, arch, into) {
    const fns = data && data.functions;
    if (!fns || typeof fns !== "object") return into;
    const own = data.arch || "";
    for (const F of Object.values(fns)) {
      if (!F) continue;
      for (const rows of [F.split_insns, F.orig_insns, F.insns]) {
        if (!Array.isArray(rows)) continue;
        for (const [a, f] of rowForms(rows)) if ((a || own) === arch) into.add(f);
      }
    }
    return into;
  }
  // A pipe cell drawn while the column is off asks nothing; `force` is a reader opened anyway (askShownPipes).
  function askPipe(arch, form, force) {
    if (PIPE_INFLIGHT.has(arch + " " + form) || !(force || pipesWanted())) return;
    if (!PIPE_WANT.has(arch)) PIPE_WANT.set(arch, new Set());
    PIPE_WANT.get(arch).add(form);
    if (!pipeTimer) pipeTimer = setTimeout(askPipes, 0);
  }
  async function askPipes() {
    pipeTimer = null;
    if (statusSync() === undefined) await probeStatus();
    const data = typeof DATA !== "undefined" ? DATA : null;
    const all = typeof sassInsns !== "undefined" && Array.isArray(sassInsns) ? sassInsns : [];
    const want = [...PIPE_WANT];
    PIPE_WANT.clear();
    for (const [arch, set] of want) {
      for (const [a, f] of rowForms(all)) if ((a || (data && data.arch) || "") === arch) set.add(f);
      askArch(arch, artifactForms(data, arch, set));
    }
  }
  // Ask for `forms` of `arch`; the POST starts synchronously once the status is known.
  function askArch(arch, forms) {
    if (statusSync() === undefined) return probeStatus().then(() => askArch(arch, forms));
    // a serve without the lookup is never asked
    if (!pipeLookup(statusSync()) || !arch || compilerOnly(arch)) return Promise.resolve(false);
    // the artifact's by-name ask answers nearly everything: ask the rest after it
    if (PIPE_ART.has(arch)) return PIPE_ART.get(arch).then(() => askArch(arch, forms));
    const waits = new Set(), fresh = [];
    for (const f of forms) {
      const k = arch + " " + f;
      if (PIPES.has(k)) continue;
      if (PIPE_INFLIGHT.has(k)) { waits.add(PIPE_INFLIGHT.get(k)); continue; }
      if (f.length > PIPE_MAX_OP) { PIPES.set(k, null); continue; }  // no form is that long
      fresh.push(f);
    }
    // a lost ask is being retried: the retry carries these forms too
    if (fresh.length && (PIPE_HOLD.get(arch) || 0) > Date.now()) {
      if (!PIPE_REASK.has(arch)) PIPE_REASK.set(arch, new Set());
      fresh.forEach((f) => PIPE_REASK.get(arch).add(f));
      fresh.length = 0;
    }
    for (let k = 0; k < fresh.length; k += PIPE_MAX_OPS) waits.add(askChunk(arch, fresh.slice(k, k + PIPE_MAX_OPS)));
    if (!waits.size) fillPipes(arch);    // a cell painted pending takes it now
    return Promise.all([...waits]).then(() => true);
  }
  function askChunk(arch, ops) {
    const f = (typeof BuildProfile !== "undefined" && BuildProfile && BuildProfile.fetch) ? BuildProfile.fetch : fetch;
    const p = (async () => {
      let r = null;
      try {
        const res = await f("api/sass_pipes", { method: "POST", headers: { "Content-Type": "application/json" },
                                                body: JSON.stringify({ arch, ops }) });
        r = await res.json();
      } catch (_) { r = null; }
      ops.forEach((o) => PIPE_INFLIGHT.delete(arch + " " + o));
      if (r && r.ok === true && Array.isArray(r.pipes) && r.pipes.length === ops.length) {
        PIPE_TRIES.delete(arch);
        keepUnits(arch, r);
        ops.forEach((o, i) => PIPES.set(arch + " " + o, r.pipes[i] || null));
      } else if (r && r.ok === false && typeof r.code === "string" && r.code) {
        // a refusal in words is final for these forms
        const e = { pipe: "nodata", label: "no pipe data", code: r.code,
                    provenance: { text: String(r.error || "") } };
        ops.forEach((o) => PIPES.set(arch + " " + o, e));
      } else {
        pipeRetry(arch, ops);
      }
      fillPipes(arch);
    })();
    ops.forEach((o) => PIPE_INFLIGHT.set(arch + " " + o, p));
    return p;
  }
  // a lost ask: again after PIPE_RETRY_MS[n], then give up in words (no endless polling)
  function pipeRetry(arch, ops) {
    if (!PIPE_REASK.has(arch)) PIPE_REASK.set(arch, new Set());
    ops.forEach((o) => PIPE_REASK.get(arch).add(o));
    if ((PIPE_HOLD.get(arch) || 0) > Date.now()) return;     // one retry per arch at a time
    const n = (PIPE_TRIES.get(arch) || 0) + 1;
    PIPE_TRIES.set(arch, n);
    if (n > PIPE_RETRY_MS.length) {
      const e = { pipe: "nodata", label: "no pipe data", code: "unreachable",
                  provenance: { text: `the serve did not answer /api/sass_pipes (${n} asks); the next kernel load asks again` } };
      PIPE_REASK.get(arch).forEach((o) => PIPES.set(arch + " " + o, e));
      PIPE_REASK.delete(arch);
      return;
    }
    PIPE_HOLD.set(arch, Date.now() + PIPE_RETRY_MS[n - 1]);
    setTimeout(() => {
      PIPE_HOLD.delete(arch);
      const set = PIPE_REASK.get(arch) || new Set();
      PIPE_REASK.delete(arch);
      askArch(arch, set);      // a retry carries only forms a reader asked for, so an open hover card gets them too
    }, PIPE_RETRY_MS[n - 1]);
  }
  // A windowed pane paints memoized HTML that may predate the answer; its paint callbacks run before the draw.
  if (window.RowWin && RowWin.onPaint)
    RowWin.onPaint((host) => { if (host && PIPES.size) fillPipes(null, host); });
  // The pipe answers have a reader on screen: the pipe column (sass.pipeline not "off") or the pipe stats panel
  // (sass.pipeStats). With neither, nothing is asked; turning the column on asks for the forms its cells draw
  // (pipelineCellHtml), and opening the panel asks for the artifact's (below).
  function pipesWanted() {
    return (KSettings.get("sass.pipeline") || "text") !== "off" || !!KSettings.get("sass.pipeStats");
  }
  // The page is about to fetch `file`: ask by name so the answer lands during the download; best effort.
  function primePipesFor(file, arch) {
    const name = String(file || "").replace(/\.json$/, "");
    if (!arch || !name || name.includes("/") || PIPE_ART.has(arch) || !pipesWanted()) return Promise.resolve(false);
    if (statusSync() === undefined) {
      // hold the listing's asks until the status probe is in
      const p = probeStatus().then(() => { PIPE_ART.delete(arch); return primePipesFor(file, arch); });
      PIPE_ART.set(arch, p);
      return p;
    }
    if (!pipeLookup(statusSync()) || compilerOnly(arch)) return Promise.resolve(false);
    for (const [k, e] of PIPES) if (e && e.code === "unreachable") PIPES.delete(k);
    PIPE_TRIES.delete(arch);
    const f = (typeof BuildProfile !== "undefined" && BuildProfile && BuildProfile.fetch) ? BuildProfile.fetch : fetch;
    const p = (async () => {
      let r = null;
      try {
        const res = await f("api/sass_pipes", { method: "POST", headers: { "Content-Type": "application/json" },
                                                body: JSON.stringify({ arch, name }) });
        r = await res.json();
      } catch (_) { r = null; }
      if (PIPE_ART.get(arch) === p) PIPE_ART.delete(arch);
      if (r && r.ok === true && Array.isArray(r.ops) && Array.isArray(r.pipes) && r.ops.length === r.pipes.length) {
        keepUnits(arch, r);
        r.ops.forEach((o, i) => PIPES.set(arch + " " + o, r.pipes[i] || null));
        fillPipes(arch);
        return true;
      }
      return false;
    })();
    PIPE_ART.set(arch, p);
    return p;
  }
  // A reader of the pipe answers opened (the column or the stats panel turned on, a block's hover card): ask for the
  // forms of the rows drawn now, patched rows and a diff's removed reference rows too; askPipes adds the artifact's own.
  function askShownPipes() {
    const data = typeof DATA !== "undefined" ? DATA : null;
    const all = typeof sassInsns !== "undefined" && Array.isArray(sassInsns) ? sassInsns : [];
    const ref = window.SassDiff && SassDiff.enabled && SassDiff.enabled() && SassDiff.refInsns ? SassDiff.refInsns() : null;
    for (const rows of [all, Array.isArray(ref) ? ref : []])
      for (const [a, f] of rowForms(rows)) askPipe(a || (data && data.arch) || "", f, true);
  }
  // The page adopted an artifact (or {arch, functions, listing: true}): ask for its forms' pipes. A held paint waits
  // for these asks through pipesPending, which finds them in flight.
  function primePipes(data) {
    const arch = data && data.arch;
    if (!arch || !pipesWanted()) return Promise.resolve(false);
    // a new artifact load retries what the serve could not answer before
    if (!data.listing) {
      for (const [k, e] of PIPES) if (e && e.code === "unreachable") PIPES.delete(k);
      PIPE_TRIES.delete(arch);
    }
    return askArch(arch, artifactForms(data, arch, new Set()));
  }
  function fillPipes(arch, root) {
    let known = false;
    (root || document).querySelectorAll('.sass-pipeline[data-pipeline="pending"]').forEach((c) => {
      const a = c.dataset.arch;
      if (arch && a !== arch) return;
      const key = a + " " + c.dataset.form;
      if (!PIPES.has(key)) return;
      const e = PIPES.get(key);
      known = true;                     // answered: a pipe, or the words "no pipe data"
      c.outerHTML = pipeCellHtml(e, a, c.dataset.form, c.dataset.opid, c.dataset.mode);
    });
    if (known) pipelineKnown();
    // an answer (not a scroll's repaint): the column fits the names, and the pipe stats (sassstats.js) count every
    // row, painted or not
    if (!root) {
      fitPipeColumn();
      document.dispatchEvent(new CustomEvent("kscope:pipes", { detail: { arch } }));
    }
  }
  // The pipe column is as wide as the listing's longest pipe name (at most "no pipe data"; a longer face ellipsizes,
  // its words in the hover). Set when an answer lands, which is when the column first shows (body.pipe-known), and
  // for each new listing (sassflow.js fitColumns), so it moves nothing a reader has seen.
  function fitPipeColumn(rows) {
    const el = document.getElementById("sass");
    rows = rows || (typeof sassInsns !== "undefined" && Array.isArray(sassInsns) ? sassInsns : null);
    if (!el || !rows) return;
    let w = 0;
    for (const [a, f] of rowForms(rows)) {
      const k = (a || pipeArch({})) + " " + f;
      if (!PIPES.has(k)) continue;
      const e = PIPES.get(k);
      const face = e === null || e.pipe === "nodata" ? "no pipe data"
        : pipeLabel(e.label);
      w = Math.max(w, Math.min(12, face.length));
    }
    if (w) el.style.setProperty("--sc-pipe-ch", String(w));
  }
  // The SASS pane draws a listing once its pipe cells are known (app_sass.js renderSass): null when every form of
  // `rows` has its answer, the column is off, the serve has no lookup, or an ask for the arch was lost (the cells then
  // fill on the retry or say "no pipe data" in place); else a promise that settles when the asks it starts are in.
  function pipesPending(rows) {
    if ((KSettings.get("sass.pipeline") || "text") === "off" || !Array.isArray(rows)) return null;
    const st = statusSync();
    if (st === undefined) return Promise.resolve(probeStatus()).then(() => {}, () => {});
    if (!pipeLookup(st)) return null;
    const missing = new Map();
    let known = false;
    for (const ins of rows) {
      if (!ins || !ins.sass) continue;
      const arch = pipeArch(ins), form = pipeForm(ins);
      if (!arch || !form || compilerOnly(arch)) continue;
      if (PIPES.has(arch + " " + form)) { known = true; continue; }
      if (PIPE_TRIES.get(arch) || (PIPE_HOLD.get(arch) || 0) > Date.now() ||
          PIPE_REASK.get(arch)?.has(form)) continue;
      if (!missing.has(arch)) missing.set(arch, new Set());
      missing.get(arch).add(form);
    }
    // the draw plans the column with its answers in
    if (!missing.size && known) pipelineKnown();
    if (!missing.size) return null;
    return Promise.all([...missing].map(([arch, forms]) => askArch(arch, forms))).then(() => {}, () => {});
  }
  function pipelineCellHtml(ins, writes) {
    if (!ins?.sass) return "";
    const id = opcodeId(ins);
    const mode = KSettings.get("sass.pipeline") || "text";
    const arch = pipeArch(ins), form = pipeForm(ins), key = arch + " " + form;
    if (!arch || !form) return pipeCellHtml(undefined, arch, form, id, mode);
    const reason = compilerOnly(arch);
    if (reason) return pipeCellHtml({ pipe: "nodata", code: "cuda_only_arch", provenance: { text: reason } },
                                    arch, form, id, mode);
    if (!PIPES.has(key)) askPipe(arch, form);
    else pipelineKnown();
    return pipeCellHtml(PIPES.has(key) ? PIPES.get(key) : undefined, arch, form, id, mode);
  }
  // each answer says whether the timing law covers the arch: the latest one stands
  function keepUnits(arch, r) {
    if (r.unit_labels && typeof r.unit_labels === "object") PIPE_UNITS.set(arch, r.unit_labels);
    else PIPE_UNITS.delete(arch);
  }
  /** The timing law's unit labels for an arch ({fmaheavy: "FMA heavy (sub-pipe A)", ...}), or null: no law. */
  const unitLabels = (arch) => PIPE_UNITS.get(arch) || null;
  // undefined until answered
  function pipeOfRow(ins) { const k = pipeArch(ins) + " " + pipeForm(ins); return PIPES.has(k) ? PIPES.get(k) : undefined; }
  let isaDialog = null;
  function askOpenIsa(el) {
    if (isaDialog?.open) return;
    const href = el.getAttribute("href");
    if (!href) return;
    const dialog = document.createElement("dialog");
    isaDialog = dialog;
    dialog.className = "sass-isa-dialog";
    dialog.setAttribute("aria-labelledby", "sassIsaQuestion");
    dialog.innerHTML = `<form method="dialog"><h3 id="sassIsaQuestion">Open ${esc(el.dataset.opcode)} in the SASS ISA Viewer?</h3>`
      + `<p>Inspect this instruction’s exact encoding in a new tab.</p>`
      + `<div class="sass-isa-actions"><button value="cancel">Cancel</button>`
      + `<button value="open" autofocus>Open SASS ISA Viewer</button></div></form>`;
    dialog.addEventListener("close", () => {
      if (isaDialog === dialog) isaDialog = null;
      dialog.remove();
      if (el.isConnected) el.focus({preventScroll: true});
    });
    // open inside the explicit click, preserving popup permission
    dialog.querySelector('[value="open"]').onclick = () => window.open(href, "_blank", "noopener,noreferrer");
    dialog.addEventListener("keydown", e => {
      if (e.key === "Escape") e.stopPropagation();
    });
    dialog.addEventListener("click", e => {
      if (e.target !== dialog) return;
      const r = dialog.getBoundingClientRect();
      if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) {
        clearOpcodeSelection(); dialog.close();
      }
    });
    document.body.appendChild(dialog);
    dialog.showModal();
  }
  function selectOpcode(el, e) {
    // Ctrl/⌘-click and the middle button keep the link (the Encoding lab, in a new tab)
    if ((e.ctrlKey || e.metaKey || e.button === 1) && el.hasAttribute("href")) return;
    e.preventDefault();
    const selection = window.getSelection();
    if (selection && !selection.isCollapsed && e.detail !== 2) return;
    // The first click selects; an open Atlas follows. The second click also opens a closed Atlas.
    const atlas = window.AtlasPane && AtlasPane.available && AtlasPane.available();
    if (selectedOpcode?.id === el.dataset.opid && (el.hasAttribute("href") || atlas)) {
      if (e.detail === 2) selection?.removeAllRanges();
      // a double click's second half is still the one click
      if (atlas) AtlasPane.openFromOpcode(el, {click: true, reveal: true});
      else askOpenIsa(el);
      return;
    }
    selectedOpcode = {id: el.dataset.opid, op: el.dataset.opcode};
    document.querySelectorAll(".op-isa").forEach(a => {
      a.classList.toggle("op-selected", a.dataset.opcode === selectedOpcode.op);
      a.classList.toggle("op-origin", a.dataset.opid === selectedOpcode.id);
    });
    // a pointer's first click names its place so the second finds the opcode after the atlas shows (deferShow)
    if (atlas && AtlasPane.isVisible && AtlasPane.isVisible()) AtlasPane.openFromOpcode(el, {click: true});
    opClickAt = e.detail === 1 ? {t: e.timeStamp, x: e.clientX, y: e.clientY, id: el.dataset.opid} : null;
  }
  // The second half of a double click begun on an opcode belongs to it even if the layout moved: it selects no text
  // and pins no row. Browsers count double clicks by place and time, so pointerdown only holds off clearing nearby.
  let opClickAt = null, swallowClick = false;
  function nearOpClick(e) {
    const c = opClickAt;
    return !!c && e.button === 0 && e.timeStamp - c.t < 1500 &&
      Math.abs(e.clientX - c.x) <= 8 && Math.abs(e.clientY - c.y) <= 8;
  }
  function sameOpcode(e) {
    const t = e.target && e.target.closest ? e.target.closest(".op-isa") : null;
    return !!t && !!opClickAt && t.dataset.opid === opClickAt.id;
  }
  document.addEventListener("mousedown", e => {
    swallowClick = false;              // only the click of this press
    if (!opClickAt || e.button !== 0) return;
    if (e.detail >= 2 && nearOpClick(e) && !sameOpcode(e)) {
      e.preventDefault(); e.stopPropagation();
      swallowClick = true;
      return;
    }
    if (e.detail < 2 && !e.target.closest(".op-isa, .sass-isa-dialog")) clearOpcodeSelection();
    opClickAt = null;
  }, true);
  function clearOpcodeSelection() {
    selectedOpcode = null;
    document.querySelectorAll(".op-selected, .op-origin").forEach(a => a.classList.remove("op-selected", "op-origin"));
  }
  document.addEventListener("pointerdown", e => {
    if (e.pointerType === "mouse" && nearOpClick(e)) return;   // maybe a double click: mousedown decides
    if (!e.target.closest(".op-isa, .sass-isa-dialog")) clearOpcodeSelection();
  }, true);
  document.addEventListener("click", e => {
    if (swallowClick) {
      swallowClick = false;
      if (e.detail >= 2) { e.preventDefault(); e.stopPropagation(); return; }
    }
    if (e.target.closest(".sass-isa-dialog")) return;
    const el = e.target.closest(".op-isa");
    if (el) selectOpcode(el, e);
    else clearOpcodeSelection();
  }, true);
  document.addEventListener("auxclick", e => {
    const el = e.target.closest(".op-isa");
    if (el && e.button === 1) selectOpcode(el, e);
  }, true);
  document.addEventListener("keydown", e => {
    if (isaDialog?.open) return;
    if (e.key === "Escape") { clearOpcodeSelection(); return; }
    const el = e.target.closest(".op-isa");
    if (el && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); el.click(); return; }
    opcodeKeys(e);
  });
  // The SASS listing is one Tab stop: arrows move between opcodes, PageDown/PageUp turn a page, Home/End go to the
  // ends, Enter clicks.
  const OP_KEYS = { ArrowDown: 1, ArrowUp: -1, Home: "home", End: "end", PageDown: "page", PageUp: "page" };
  function opcodeKeys(e) {
    const how = OP_KEYS[e.key];
    if (how == null || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
    const host = e.target.closest && e.target.closest("#sass");
    if (!host) return;
    let from = e.target.closest(".op-isa");
    if (!from && e.target !== host) return;          // a control inside a row keeps its keys
    if (how === "page") {
      e.preventDefault();
      turnPage(host, from, e.key === "PageDown" ? 1 : -1);
      return;
    }
    // the listing itself has the focus (after a click on a row): step from the clicked row while a person sees it
    if (!from && typeof how === "number") from = pinnedOp(host);
    const to = opcodeStep(host, from, how);
    if (!to) return;
    e.preventDefault();
    focusOpcode(to);
  }
  function rowOps(host) {
    return [...host.querySelectorAll(".row[data-i] .op-isa")]
      .filter(o => o.getClientRects().length > 0);
  }
  // Which rows a person sees any of: inside the scroll box and clear of the sticky stack above the rows (title,
  // view strip, column heads) and the sticky footer below them (the SM Latency Model, REGS), which sit over the rows. The
  // windowed listing renders rows past the box, and a row behind the footer is in the box but hidden.
  function bandOf(host) {
    const box = (window.RowWin && RowWin.scrollBoxOf(host)) || host;
    const b = box.getBoundingClientRect();
    let top = b.top, bot = b.bottom;
    for (const c of box.children) {
      if (c === host) continue;
      const cs = getComputedStyle(c);
      if (cs.position !== "sticky" || cs.display === "none") continue;
      const r = c.getBoundingClientRect();
      if (!r.height) continue;
      if (cs.top !== "auto") top = Math.max(top, r.bottom);
      else if (cs.bottom !== "auto") bot = Math.min(bot, r.top);
    }
    return { box, top, bot };
  }
  function seenBand(host) {
    const { top, bot } = bandOf(host);
    return (op) => {
      const r = (op.closest(".row") || op).getBoundingClientRect();
      return r.height > 0 && r.bottom > top && r.top < bot;
    };
  }
  function opInView(host, dir) {
    const ops = rowOps(host).filter(seenBand(host));
    return dir > 0 ? ops[0] : ops[ops.length - 1];
  }
  // The browser's page scrolls the whole box, but the sticky header and the SM Latency Model leave the rows a narrower band,
  // so a press skipped the rows between and left the focus on a row off screen. A page is the band less a row, and
  // the focus keeps its place on screen, on the row that scrolled there.
  function turnPage(host, from, dir) {
    const { box, top, bot } = bandOf(host);
    const row = from && seenBand(host)(from) ? from.closest(".row") : null;
    const r = row && row.getBoundingClientRect();
    const rh = r ? r.height : parseFloat(getComputedStyle(host).lineHeight) || 18;
    const y = r ? r.top : dir > 0 ? top : bot - rh;
    const was = box.scrollTop;
    box.scrollTop = was + dir * Math.max(rh, bot - top - rh);
    const moved = box.scrollTop !== was;
    // the windowed listing and the blocks view draw the rows they scrolled to in a later frame
    requestAnimationFrame(() => requestAnimationFrame(() => {
      // a focus the person moved out of the listing in between stays where they put it; a redrawn
      // row keeps it in the listing, and a row the scroll took away left it on the page body
      const now = document.activeElement;
      if (now && now !== document.body && !host.contains(now)) return;
      const ops = rowOps(host).filter(seenBand(host));
      if (!ops.length) return;
      // at an end of the listing, a page goes to its first or last row in view
      let to = dir > 0 ? ops[ops.length - 1] : ops[0];
      if (moved) {
        let best = Infinity;
        for (const op of ops) {
          const d = Math.abs(op.closest(".row").getBoundingClientRect().top - y);
          if (d < best) { best = d; to = op; }
        }
      }
      focusOpcode(to);
    }));
  }
  function pinnedOp(host) {
    const pin = Panes.pinnedElement(), row = pin && pin.closest && pin.closest(".row[data-i]");
    const op = row && host.contains(row) ? row.querySelector(".op-isa") : null;
    return op && seenBand(host)(op) ? op : null;
  }
  function opcodeStep(host, from, how) {
    const W = window.RowWin && RowWin.of(host);
    if (!from && typeof how === "number") return opInView(host, how) || null;
    if (!W || !W.windowed) {
      if ((how === "home" || how === "end") && window.SassFlow && SassFlow.fillBlocksEnd)
        SassFlow.fillBlocksEnd(host, how);
      let ops = rowOps(host);
      if (how === "home") return ops[0] || null;
      if (how === "end") return ops[ops.length - 1] || null;
      const card = from.closest(".sbcard"), to = ops[ops.indexOf(from) + how];
      if (card && window.SassFlow && SassFlow.fillBlocksNext && (!to || to.closest(".sbcard") !== card)) {
        SassFlow.fillBlocksNext(host, from, how);
        ops = rowOps(host);
      }
      return ops[ops.indexOf(from) + how] || null;
    }
    const opAt = (i) => {
      const r = W.at(i, true), op = r ? r.querySelector(".op-isa") : null;
      return op && op.getClientRects().length ? op : null;
    };
    let i, dir;
    if (how === "home") { i = 0; dir = 1; }
    else if (how === "end") { i = W.count - 1; dir = -1; }
    else {
      const row = from.closest(".row");
      const [lo] = W.rendered();
      let k = lo;
      for (let n = host.firstElementChild; n; n = n.nextElementSibling) {
        if (n.classList.contains("rw-pad")) continue;
        if (n === row) break;
        k++;
      }
      i = k + how; dir = how;
    }
    // no step limit: a diff's run of removed rows (no opcode) can be long
    for (; i >= 0 && i < W.count; i += dir) {
      const op = opAt(i);
      if (op) return op;
    }
    return null;
  }
  function focusOpcode(op) {
    op.focus({ preventScroll: true });
    const row = op.closest(".row");
    if (row) row.scrollIntoView({ block: "nearest" });
  }
  // A repaint of either view (the windowed list's window, the blocks view's refill) removes the focused opcode, and the
  // focus goes to the same row's new opcode, found by the row because a patched row's opcode gets a new id on every
  // paint. Only the opcode that has the focus is remembered, however it got there (an arrow, a click). One the focus
  // left while it stayed on the page (a click elsewhere, blur()) is forgotten, so the focus never comes back to it.
  if (window.RowWin) RowWin.onPaint((host) => {
    const was = host && host._opFocus, row = was && !was.isConnected && was.closest(".row[data-i]");
    if (!row || document.activeElement !== document.body) return;
    const op = host.querySelector(`.row[data-i="${row.dataset.i}"] .op-isa`);
    if (op) op.focus({ preventScroll: true });
  });
  document.addEventListener("focusin", (e) => {
    const host = document.getElementById("sass");
    if (host) host._opFocus = (e.target.closest && e.target.closest("#sass .op-isa")) || null;
  });
  // Chromium tells an opcode it lost the focus while removing it, so the check waits until the removal is done. The
  // window losing the focus to another app tells it too, and the opcode keeps the focus for the person's return.
  document.addEventListener("focusout", (e) => {
    const host = document.getElementById("sass"), op = e.target;
    if (host && host._opFocus === op) queueMicrotask(() => {
      if (op.isConnected && host._opFocus === op && document.hasFocus()) host._opFocus = null;
    });
  });
  document.addEventListener("kscope:subject", () => {
    if (isaDialog?.open) isaDialog.close();
    clearOpcodeSelection();
  });
  KSettings.on("sass.pipeline", () => {
    document.querySelectorAll(".sass-pipeline").forEach(e => e.dataset.mode = KSettings.get("sass.pipeline"));
    // rows scrolled in later draw afresh in the new mode, not from HTML a windowed listing cached in the old one
    const win = window.RowWin && RowWin.of(document.getElementById("sass"));
    if (win) win.forget();
  });
  // The columns' looks, grey or in colour (the columns menu's rows; style.css): the pipe names (body.pipe-colours,
  // grey by default), and the bytes in flight, the ctrl sub-fields and the S/Y tiers (body.memory-grey,
  // body.ctrl-grey, body.stall-grey, in colour by default).
  const LOOKS = [["pipe-colours", "sass.pipeColours", true], ["memory-grey", "sass.memoryBlue", false],
                 ["ctrl-grey", "sass.ctrlColours", false], ["stall-grey", "sass.stallColours", false]];
  const paintColumnLooks = () => LOOKS.forEach(([cls, id, onWhenSet]) =>
    document.body?.classList.toggle(cls, onWhenSet ? !!KSettings.get(id) : KSettings.get(id) === false));
  LOOKS.forEach(([, id]) => KSettings.on(id, paintColumnLooks));
  // the pipe stats panel opened, or the pipe column turned on, while nothing asked for the pipes: ask now
  ["sass.pipeStats", "sass.pipeline"].forEach((id) => KSettings.on(id, () => {
    if (!pipesWanted()) return;
    if (typeof DATA !== "undefined" && DATA) primePipes(DATA);
    askShownPipes();
  }));
  if (document.body) paintColumnLooks(); else document.addEventListener("DOMContentLoaded", paintColumnLooks);

  window.PanesSass = { bind, sassIsaBase, isaSource, lookForIsaViewer, isLookingForIsa, isaLookStartedAt, noteIsaBase, sassCodeHtml, instructionNumber, addressCellHtml,
      registerRolesHtml, opcodeIsaWrap, PIPE_RETRY_MS, pipelineKnown, pipeLabel, pipeLabelTip, primePipesFor,
      primePipes, askShownPipes, pipelineCellHtml, pipeOfRow, pipeArch, unitLabels, fitPipeColumn, pipesGen, pipesPending };
})();
