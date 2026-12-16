"use strict";
// The SASS editor's pure helpers: draft rows and their control spans, VSASS
// hints and ghosts, and the words of the dry run, lint, check and bench chips.
// sasseditor.js draws with them; node requires this file directly.
const SassDraft = (function () {
  const CTRL_MODES = ["auto", "pins", "manual"];
  // No `trace`: a value trace instruments the stored source and would report the original compile.
  const AFTER_MODES = ["", "run", "time", "profile", "ktime"];
  // The draft's base: node 0 (the compile) or an inline SASS apply; the serve decides (serve/edit_base.py).
  const inlineBase = rec => !!(rec && Number.isInteger(rec.basePatch) && rec.basePatch > 0);
  // An inline base is named by the status line's base chip (sasseditor.js paintBase), so the words do not name it again.
  function baseWords(rec) {
    return inlineBase(rec) ? "its base" : "the original compile";
  }
  // Only says when to ask the serve again; null when the stack is unknown.
  function chainBase(stack) {
    if (!Array.isArray(stack)) return null;
    for (let i = stack.length - 1; i >= 0; i--) {
      const e = stack[i];
      if (e && e.kind === "inline-sass" && Number.isInteger(e.id)) return e.id;
    }
    return 0;
  }
  function lineNumberTexts(lines, mode) {
    const out = new Array(lines.length);
    let n = 0;
    for (let i = 0; i < lines.length; i++) {
      const m = /^\s*\[(0x[0-9a-fA-F]+|NEW|new|\d+)\]/.exec(lines[i]);
      if (!m) { out[i] = ""; continue; }
      n++;
      if (mode === "int") { out[i] = String(n); continue; }
      const tok = m[1];
      out[i] = /^new$/i.test(tok) ? "new" : "0x" + parseInt(tok, tok.startsWith("0x") ? 16 : 10).toString(16);
    }
    return out;
  }
  // One draft line in the gutter's own words (lineNumberTexts). A new row, or a line with no number (a label, or text
  // that is not a row), is named from the numbered row above it. Null for a line the gutter does not have.
  function gutterWords(texts, i) {
    if (!(i >= 0 && i < texts.length)) return null;
    const own = texts[i];
    if (own && own !== "new") return `row ${own}`;
    const what = own ? "new row" : "line";
    for (let j = i - 1; j >= 0; j--)
      if (texts[j] && texts[j] !== "new") return `${what} after row ${texts[j]}`;
    return `${what} before the first row`;
  }
  const rowLinesOf = (gutter) => gutter.flatMap((t, i) => (t ? [i] : []));
  // Same document, kernel and epoch, and its token is still the latest. Pure.
  function sameLoad(inflight, want) {
    return !!(inflight && want && inflight.docKey === want.docKey &&
      inflight.name === want.name && inflight.epoch === want.epoch &&
      inflight.tok === want.tok);
  }
  // `ctrl.spans` only on a serve that advertises it: an older serve refuses the key.
  // `base: true`: the editor's buffer is base-relative, and a plain dump reads the active patch.
  function dumpBody(name, fn, spans) {
    return spans
      ? { name, function: fn, dump_only: true, base: true, ctrl: { spans: true } }
      : { name, function: fn, dump_only: true, base: true };
  }
  function prefetchMatches(p, want) {
    return !!(p && want && p.docKey === want.docKey && p.name === want.name &&
      p.epoch === want.epoch);
  }
  // The compiler's own pairs an apply kept on ptxas's authority (reply sched.accepted, one record per kernel: a text
  // edit of the kernel's own compile under conservative_edits, core/README.md "A text edit of the serve's own
  // compile"), one phrase each: the two rows' addresses, the registers, and ptxas's spacing under the floor.
  function acceptedPairs(out) {
    const recs = out && out.sched && Array.isArray(out.sched.accepted) ? out.sched.accepted : [];
    const hex = pc => (typeof pc === "number" ? "0x" + pc.toString(16) : String(pc));
    return recs.flatMap(r => (r && Array.isArray(r.pairs) ? r.pairs : []).map(p =>
      (p.producer_pc == null ? "" : `${hex(p.producer_pc)} → `) + hex(p.consumer_pc) +
      (Array.isArray(p.regs) && p.regs.length ? ` ${p.regs.join(",")}` : "") +
      (p.spacing != null && p.floor != null ? ` at ${p.spacing} under floor ${p.floor}` : "")));
  }
  // The apply line's part for them: the count and the first three, and "" when none was accepted.
  function acceptedSummary(out) {
    const pairs = acceptedPairs(out);
    if (!pairs.length) return "";
    return ` · accepted, ${pairs.length} compiled (${pairs.slice(0, 3).join("; ")}` +
      (pairs.length > 3 ? `; +${pairs.length - 3} more` : "") + ")";
  }
  function scheduleSummary(out) {
    const rows = Array.isArray(out.scheduled_rows)
      ? out.scheduled_rows.length : Number(out.scheduled_rows);
    const count = Number.isFinite(rows) ? rows : null;
    const tier = out.sched_tier ? ` · tier ${out.sched_tier}` : "";
    const mode = out.scheduling || "sass_sched";
    // The preset the reply says ran (kerneltools sched.edit_report), so the line and the Edit strip's scheduling
    // preset agree, and an edit whose changed rows were all pinned says it ran exact and why.
    const ran = out.sched && typeof out.sched.preset === "string" ? out.sched : null;
    const preset = ran ? ` · preset ${ran.preset}` + (ran.note ? ` (${ran.note})` : "") : "";
    // A one-row edit landing on full-refill rewrites much of the control words: say how many.
    const rw = Number(out.ctrl_words_rewritten);
    const rewritten = Number.isFinite(rw) && rw > 0
      ? ` · ${rw} control word${rw === 1 ? "" : "s"} rewritten` : "";
    let s = `stall/barrier repair: ${mode}` + preset +
      (count != null ? ` · ${count} row${count === 1 ? "" : "s"}` : "") + tier + rewritten + acceptedSummary(out);
    const vs = out.vsass;
    if (vs && vs.mapping && Object.keys(vs.mapping).length) {
      s += " · vsass " + Object.entries(vs.mapping)
        .map(([k, v]) => `${k}→${v}`).join(" ");
      const chip = preciseChip(vs);
      if (chip) s += " · " + chip;
      else if (vs.mode && vs.mode.startsWith("precise")) s += " · precise";
      const rc = vs.regcount || {};
      if (rc.after != null && rc.after !== rc.before) {
        s += ` · regcount ${rc.before}→${rc.after}`;
        const occ = occupancyText(vs.occupancy);
        if (occ) s += " · " + occ;
      }
    }
    return s;
  }
  // vsass ghost preview shows the serve's allocation; a second allocator here could
  // disagree. Capability-gated and fail-closed: on a serve without the dry_run lane
  // a dry-run body is an apply, so with no fresh advertisement in PATCHES there is
  // no preview, and a serve that applies anyway disables it (unexpectedApply).
  const DRY_DEBOUNCE_MS = 600;
  const CAPS_MAX_AGE_MS = 120000;      // 2 min; a re-read costs one caps GET
  const GHOST_CLS = "vsass-ghost";
  const GHOST_LIMIT = 4000;            // pathological drafts stay interactive
  // An unknown name means no preview, never a wrong one.
  const DRY_CAP_KEYS = ["sass_textedit_vsass_dry_run", "vsass_dry_run_available",
                        "vsass_dry_run", "sass_textedit_dry_run"];
  // "No dry_run here": go quiet for the session instead of re-asking.
  const DRY_UNSUPPORTED = /unknown|unsupported|unrecognized|not supported|no such/i;
  // Mirrors serve vsass.has_vsass_syntax: may over-trigger, never under-trigger, except
  // that it reads no named register (mayNameRegister and the dry run's verdict do). An
  // interpolated V{3} triggers but gets no ghost (matching it locally would be a
  // second allocator). VREG_CLASSES is vsass.VREG_CLASSES
  // (tests/test_vsass_classes.py holds the copy to it).
  const Names = globalThis.VregNames || require("./vreg_names.js");
  const {VREG_CLASSES, VPRED_CLASSES, TOKEN_START} = Names;
  const VSASS_HINT = new RegExp([
    TOKEN_START + "(?:" + Names.VIRTUAL_ALT + ")\\d+\\b",
    TOKEN_START + "(?:" + Names.alt(VREG_CLASSES.flatMap(c => Names.spellings(c[0])).concat(VPRED_CLASSES, ["UR", "UP", "R", "P"])) + ")\\{[^{}]*\\}",
    "\\bR[a-z]\\b",
    "^\\s*\\.(?:set|repeat|endrepeat|vreg|pressure|precise)\\b",
    ";\\s*\\{[^{}]*\\}\\s*$",
  ].join("|"), "m");
  function hasVsassSyntax(text) {
    return VSASS_HINT.test(String(text == null ? "" : text));
  }
  // Whether a text may name a register (docs/VSASS.md "Names"): a class at a token start, then a lowercase letter, `_`
  // or a `-` that no digit follows. It says yes to words such as `Done` and `Dot` too, which costs only a preview: the
  // page then sends its dry run, and the serve answers with Python's own verdict (vsass.syntax).
  const NAME_HINT = new RegExp(TOKEN_START + "(?:" + Names.VIRTUAL_ALT + ")(?:[a-z_]|-(?![0-9]))");
  function mayNameRegister(text) {
    return NAME_HINT.test(String(text == null ? "" : text));
  }
  // Only the per-switch PATCHES payload: the long-lived /api/status must not enable it.
  function dryCapable(patches) {
    if (!patches || typeof patches !== "object") return false;
    for (const k of DRY_CAP_KEYS) if (patches[k] === true) return true;
    return false;
  }
  function capsFresh(stamp, now) {
    if (typeof stamp !== "number" || !(stamp > 0)) return false;
    const age = now - stamp;
    return age >= 0 && age < CAPS_MAX_AGE_MS;
  }
  // Built from the mapping's own names: a ghost appears only on a register the
  // server allocated. `Q1.y` keys escape the dot, a bare name never matches inside
  // a member, and `.64` after a name is an address width.
  function vregScanner(mapping) {
    const names = Object.keys(mapping || {})
      .filter(k => /^[A-Za-z_][A-Za-z0-9_]*(?:\.(?:[xyzw]|[0-7]))?$/.test(k))
      .sort((a, b) => b.length - a.length || (a < b ? -1 : 1));
    if (!names.length) return null;
    return new RegExp(TOKEN_START + "(?:" + names.map(n => n.replace(".", "\\.")).join("|") +
                      ")\\b(?!\\.(?:lo|hi|d[0-3xyzw]|q[01]|[xyzw]|[0-7])(?!\\w))", "g");
  }
  // Comments blanked column-for-column; SASS has no strings, so this is exact.
  function stripComments(line, state) {
    const text = String(line == null ? "" : line);
    let block = !!(state && state.block), out = "", i = 0;
    while (i < text.length) {
      if (block) {
        if (text[i] === "*" && text[i + 1] === "/") { out += "  "; i += 2; block = false; }
        else { out += " "; i++; }
      } else if (text[i] === "/" && text[i + 1] === "/") {
        while (i++ < text.length) out += " ";        // // runs to end of line
      } else if (text[i] === "/" && text[i + 1] === "*") {
        out += "  "; i += 2; block = true;
      } else {
        out += text[i++];
      }
    }
    if (state) state.block = block;
    return out;
  }
  function scanLineVregs(line, re, state) {
    if (!re) return [];
    const text = stripComments(line, state);
    const hits = [];
    re.lastIndex = 0;
    let m;
    while ((m = re.exec(text)) !== null) {
      hits.push({ name: m[0], index: m.index, end: m.index + m[0].length });
      if (m.index === re.lastIndex) re.lastIndex++;      // zero-width guard
    }
    return hits;
  }
  // Named vregs arrive as `aliases`; `mapping` wins a collision (its key is the placed token).
  function ghostMapping(vs) {
    const out = {};
    const al = (vs && typeof vs.aliases === "object" && vs.aliases) || {};
    for (const name of Object.keys(al)) {
      const info = al[name];
      const reg = info && typeof info === "object" ? info.reg : info;
      if (typeof reg === "string" && reg) out[name] = reg;
    }
    const map = (vs && typeof vs.mapping === "object" && vs.mapping) || {};
    for (const k of Object.keys(map))
      if (typeof map[k] === "string" && map[k]) out[k] = map[k];
    // Match the server's canonical class namespace, then add all written member forms.
    // A register's number or its name (vsass.REG_NAME: `Dacc.y` also gives DVacc.1).
    const member = new RegExp("^(" + Names.VIRTUAL_ALT + ")(\\d+|" + Names.REG_NAME + ")" +
                              "(?:\\.([xyzw0-7]))?$");
    for (const k of Object.keys(out)) {
      // canonicalToken reads numbered tokens, so a name (which may hold one, as `Efoo-DV1` does) is read as written,
      // and its class's old spelling (DVacc) is mapped here
      const m = member.exec(mayNameRegister(k) ? k : Names.canonicalToken(k));
      if (!m) continue;
      const cls0 = Names.VREG_ALIASES[m[1]] || m[1];
      const size = VREG_CLASSES.find(c => c[0] === cls0)?.[2] || 1;
      const idx = m[3] === undefined ? 0 : ("xyzw".includes(m[3]) ? "xyzw".indexOf(m[3]) : +m[3]);
      for (const cls of Names.spellings(cls0)) {
        const base = cls + m[2], spell = size > 1 ? [base + "." + idx] : [base];
        if (size > 1 && idx < 4) spell.push(base + "." + "xyzw"[idx]);
        if (idx === 0) spell.push(base);
        for (const name of spell) if (!(name in out)) out[name] = out[k];
      }
    }
    return out;
  }
  // Python counts a column in code points, and JavaScript and Monaco in UTF-16 units, which differ after a character
  // outside the BMP, such as an emoji in a comment.
  function utf16Col(text, col) {
    if (!/[\uD800-\uDBFF]/.test(text)) return col;
    let u = 0;
    for (let c = 0; c < col && u < text.length; c++) u += text.codePointAt(u) > 0xffff ? 2 : 1;
    return u;
  }
  // `after` text attaches reliably only to a collapsed range; mkRange is injected for testing. `spans`, the dry run's
  // vsass.named_spans ([line, start, end] of each named register Python reads: a 1-based line, 0-based columns), puts
  // each name's ghost exactly there, and the scanner then reads the other keys only, as main does, except inside a
  // span (the DV1 of the name Efoo-DV1). Without spans (an Apply's report), every key is scanned as main scans it.
  // Each line's ghosts go in column order, so GHOST_LIMIT cuts in reading order, as main's scan does.
  function ghostDecorations(lines, mapping, mkRange, cls, spans) {
    const out = [];
    if (!Array.isArray(lines) || !mapping) return out;
    const byLine = new Map();
    for (const s of Array.isArray(spans) ? spans : []) {
      if (!Array.isArray(s) || s.length !== 3 || !s.every(Number.isInteger)) continue;
      if (!byLine.has(s[0])) byLine.set(s[0], []);
      byLine.get(s[0]).push(s);
    }
    const scanned = spans ? Object.fromEntries(Object.entries(mapping).filter(([k]) => !mayNameRegister(k))) : mapping;
    const re = vregScanner(scanned);
    if (!re && !byLine.size) return out;
    const state = { block: false };    // a /* */ comment open across lines
    for (let i = 0; i < lines.length && out.length < GHOST_LIMIT; i++) {
      const text = String(lines[i] == null ? "" : lines[i]);
      const named = (byLine.get(i + 1) || []).map((s) => [utf16Col(text, s[1]), utf16Col(text, s[2])]);
      const row = [];                  // [end column, physical register]
      for (const hit of scanLineVregs(text, re, state))
        if (!named.some(([a, b]) => a < hit.end && hit.index < b)) row.push([hit.end, mapping[hit.name]]);
      for (const [a, b] of named) row.push([b, mapping[text.slice(a, b)]]);   // the token as written: DVacc.y
      row.sort((x, y) => x[0] - y[0]);
      for (const [end, phys] of row) {
        if (typeof phys !== "string" || !phys) continue;
        if (out.length >= GHOST_LIMIT) break;
        out.push({
          range: mkRange(i + 1, end + 1),               // Monaco cols are 1-based
          options: {
            description: "vsass-ghost",
            showIfCollapsed: true,
            after: { content: " →" + phys, inlineClassName: cls || GHOST_CLS },
          },
        });
      }
    }
    return out;
  }
  // The scheduler's refusal ends with kbox's --allow-hazard opt-out, a flag this
  // editor cannot pass; here that clause becomes one true sentence. No override
  // button: it would be an unsafe feature.
  const FORCE_TAIL = "This edit is refused because it may produce wrong results.";
  const OPT_OUT = /[;,]?\s*--allow-hazard(?:\s*\(MCP: allow_hazard=true\))?\s+writes\s+(?:it|them)(?:\s+(?:anyway|unchecked))?\.?\s*$/;
  // A failed edit-tool step names itself and its temporary file. The person edits the draft, so its line says where.
  const toolWords = (s) => s
    .replace(/^workflow step '[^']*' failed:\s*/, "")
    .replace(/^workflow step '[^']*' failed\b/, "the edit tool failed")
    .replace(/^error:\s*/gm, "")
    .replace(/\S*\.hsass:(\d+):/g, "line $1:");
  // The serve's numbers in the gutter's words, in one pass. `line 5` counts the text's lines from 1, labels too (a map
  // file's or an expanded text's line is another document's, and a line this gutter lacks loses its number). `instr 5`,
  // `row 5 @0x50` and `[5]` count the rows from 0 (`input row [5]` counts the input's, and `c[5]` is no row).
  const SERVE_NUMBER = /(?<!map )\bline (\d+)\b(?! of\b)(:\s*)?|\b(?:instr|row) (\d+)\b(?: @0x[0-9a-f]+)?|(?<![\w\]])(?<!input row )\[(\d+)\]/g;
  function gutterNumbers(text, gutter) {
    const rowLines = rowLinesOf(gutter);
    return String(text).replace(SERVE_NUMBER, (all, line, sep, row, bracket) => {
      if (line == null) return gutterWords(gutter, rowLines[Number(row ?? bracket)]) || all;
      const words = gutterWords(gutter, Number(line) - 1);
      return words ? words + (sep || "") : sep ? "" : "a line";
    });
  }
  function refusalWords(text, gutter) {
    let s = toolWords(text == null ? "" : String(text));
    if (gutter) s = gutterNumbers(s, gutter);
    if (!OPT_OUT.test(s)) return s;
    const cut = s.replace(OPT_OUT, "").replace(/\s+$/, "");
    if (!cut) return FORCE_TAIL;
    return cut + (/[.!?]$/.test(cut) ? "" : ".") + "\n" + FORCE_TAIL;
  }
  // occupancy.advise()'s dict. A refusal carries `unknown` (serve) or `unknown_arch`/`invalid` (model).
  function occupancyText(occ) {
    if (occ == null) return "";
    if (typeof occ === "number") return `occupancy ${occ}`;
    if (typeof occ === "string") return occ;      // an older/unknown spelling
    if (typeof occ !== "object") return "";
    if (typeof occ.verdict === "string" && occ.verdict) return occ.verdict;
    if (occ.unknown != null) return `occupancy unknown: ${occ.unknown}`;
    if (occ.unknown_arch != null)
      return `occupancy unknown: ${occ.unknown_arch} is not modelled`;
    if (occ.invalid != null) return `occupancy unknown: ${occ.invalid}`;
    return "";
  }
  function occupancyTitle(occ) {
    if (!occ || typeof occ !== "object") return "";
    const bits = [];
    if (typeof occ.note === "string" && occ.note) bits.push(occ.note);
    if (occ.block_threads != null)
      bits.push(`at ${occ.block_threads} threads/block`);
    return bits.join(" ");
  }
  // `precise` is the rung's own report; without the fallback reason a grow-mode apply reads as if the pool had room.
  function preciseChip(vs) {
    const p = vs && vs.precise;
    if (p === true) return "precise";             // a serve that sent a bool
    if (!p || typeof p !== "object") return "";
    if (p.used === true) return "precise" + (p.arch ? " " + p.arch : "");
    return p.fallback ? `precise skipped: ${p.fallback}` : "precise not used";
  }
  // Optional fields are dropped, never faked.
  function formatDryRun(vs) {
    if (!vs || typeof vs !== "object") return "";
    const n = vs.mapping && typeof vs.mapping === "object"
      ? Object.keys(vs.mapping).length : 0;
    const bits = [`${n} vreg${n === 1 ? "" : "s"}`];
    const rc = (vs.regcount && typeof vs.regcount === "object") ? vs.regcount : {};
    if (rc.before != null || rc.after != null)
      bits.push(`regcount ${rc.before != null ? rc.before : "?"}` +
                `→${rc.after != null ? rc.after : "?"}`);
    const mode = vs.mode ? String(vs.mode) : "";
    const chip = preciseChip(vs);
    const tags = [mode, (chip === "precise" && /precise/.test(mode)) ? "" : chip]
      .filter(Boolean);
    const occ = occupancyText(vs.occupancy);
    return `vsass dry-run: ${bits.join(", ")}${occ ? ", " + occ : ""}` +
      (tags.length ? ` [${tags.join(" ")}]` : "");
  }
  // docs/VSASS.md: the caller must surface `renamed_rows` because this mode rewrites
  // the user's kernel. `index` indexes the expanded (.repeat/.set unrolled) lines.
  function renamedRows(out) {
    const vs = (out && typeof out === "object" && out.vsass) || null;
    const rows = (vs && Array.isArray(vs.renamed_rows)) ? vs.renamed_rows : [];
    const list = [];
    for (const r of rows) {
      if (!r || typeof r !== "object") continue;
      const i = Number(r.index);
      list.push({
        line: Number.isFinite(i) ? i + 1 : null,   // 0-based index → 1-based
        old: String(r.old == null ? "" : r.old).trim(),
        new: String(r.new == null ? "" : r.new).trim(),
      });
    }
    return list;
  }
  function renamedCount(out) {
    const rows = renamedRows(out);
    if (rows.length) return rows.length;
    const vs = (out && typeof out === "object" && out.vsass) || null;
    for (const raw of [out && out.vsass_renamed_rows, vs && vs.renamed_row_count]) {
      const n = Number(raw);
      if (Number.isFinite(n) && n > 0) return n;
    }
    return 0;
  }
  function renamedListRows(out) {
    return renamedRows(out).map(r => Object.assign({}, r, {
      text: `${r.line == null ? "row ?" : "line " + r.line}: ${r.old} → ${r.new}`,
    }));
  }
  function renamedSummaryLine(out, opts) {
    const n = renamedCount(out);
    if (!n) return "";
    const verb = opts && opts.applied === false ? "would rewrite" : "rewrote";
    return `vsass rename ${verb} ${n} existing row${n === 1 ? "" : "s"}`;
  }
  function renamedNote(out, opts) {
    const s = renamedSummaryLine(out, opts);
    return s ? " · " + s : "";
  }
  // A newer dry-run, a moved draft, or a kernel, function, record or recompile switch.
  function dryRunAccepts(sent, now) {
    if (!sent || !now) return false;
    return sent.gen === now.gen && sent.name === now.name && sent.fn === now.fn &&
           sent.epoch === now.epoch && sent.key === now.key && sent.text === now.text;
  }
  // Only positive evidence of a write raises the alarm.
  function looksApplied(out) {
    if (!out || typeof out !== "object") return false;
    return out.op === "apply" || out.active_patch != null || out.patch_id != null ||
           typeof out.new_cubin_b64 === "string";
  }
  function dryRunSuccess(out) {
    if (!out || out.ok !== true || looksApplied(out)) return false;
    return out.op === "dry_run" || out.dry_run === true || out.stage === "dry-run";
  }
  function dryUnsupportedRefusal(out, status) {
    if (status === 404 || status === 501 || status === 400) {
      if (!out || DRY_UNSUPPORTED.test(String((out && out.error) || ""))) return true;
    }
    if (!out) return false;
    const err = String(out.error || "");
    if (!DRY_UNSUPPORTED.test(err)) return false;
    return /dry.?run|vsass|option|field|key/i.test(err);
  }
  // A missing median is null, never 0: zero would render as a −100% "win".
  function ledgerMs(x) {
    if (typeof x === "number") return isFinite(x) ? x : null;
    if (!x || typeof x !== "object") return null;
    for (const k of ["median_ms", "median", "med_ms", "p50_ms", "ms"])
      if (typeof x[k] === "number" && isFinite(x[k])) return x[k];
    for (const k of ["median_us", "med_us", "p50_us"])
      if (typeof x[k] === "number" && isFinite(x[k])) return x[k] / 1000;
    if (x.bench && x.bench !== x) return ledgerMs(x.bench);
    return null;
  }
  // Older ledger rows carry no side: the patch id is the fallback.
  function isPatchedEntry(e) {
    if (!e || typeof e !== "object") return false;
    if (typeof e.side === "string") return e.side === "patched";
    if (e.baseline === true) return false;
    return e.patch_id == null || Number(e.patch_id) > 0;
  }
  // Only when it can state a real comparison.
  function formatLedgerDelta(out) {
    if (!out || out.ok !== true) return "";
    const base = ledgerMs(out.baseline);
    if (base == null || !(base > 0)) return "";
    // The baseline's own GPU only (ledger_ops.py _gpu_key), and only rows whose time counts.
    const gpuKey = (e) => e.gpu_uuid ? "uuid:" + e.gpu_uuid : e.device_name ? "name:" + e.device_name
      : e.gpu_type ? "type:" + e.gpu_type : "unknown";
    const counts = (e) => !e.unverified && (e.outcome == null || ["pass", "identical", "ran"].includes(e.outcome));
    const entries = (Array.isArray(out.entries) ? out.entries : [])
      .filter(e => (!out.gpu || gpuKey(e) === out.gpu) && counts(e));
    const patched = entries.filter(e => isPatchedEntry(e) && ledgerMs(e) != null);
    if (!patched.length) return "";
    // The most recently recorded row: re-benching p1 after p4 is how a human re-checks a number.
    let latest = patched[patched.length - 1], lt = Number(latest.t);
    for (const e of patched) {
      const t = Number(e.t);
      if (isFinite(t) && (!isFinite(lt) || t >= lt)) { latest = e; lt = t; }
    }
    const cur = ledgerMs(latest);
    const pct = (cur - base) / base * 100;
    const best = ledgerMs(out.best);
    return ` | bench: ${cur.toFixed(3)} ms (${pct >= 0 ? "+" : ""}` +
      `${pct.toFixed(1)}% vs baseline` +
      (best != null ? `, best ${best.toFixed(3)} ms` : "") + ")";
  }
  function benchAccepts(sent, now) {
    if (!sent || !now) return false;
    return sent.gen === now.gen && sent.name === now.name &&
           sent.epoch === now.epoch && sent.rec === now.rec;
  }
  function changedPinLines(out) {
    if (!Array.isArray(out?.pinned_rows_changed)) return [];
    const verb = out.op === "check" ? "would become" : "became";
    return out.pinned_rows_changed.map(({ row, written, shipped, shipped_row }) => {
      const moved = Number.isInteger(shipped_row) ? `row ${shipped_row} ` : "";
      return `row ${row} ${written} ${verb} ${moved}${shipped}`;
    });
  }
  function ctrlSummary(out, changes = changedPinLines(out)) {
    if (!out || typeof out !== "object") return "";
    const mode = out.ctrl_mode || "auto";
    const pinned = Array.isArray(out.pinned_rows) ? out.pinned_rows.length : 0;
    const ignored = Number(out.spans_ignored) || 0;
    const bits = [];
    if (pinned) bits.push(`${pinned} row${pinned === 1 ? "" : "s"} pinned`);
    if (changes.length) {
      const verb = out.op === "check" ? "would change" : "changed";
      bits.push(`${changes.length} pin${changes.length === 1 ? "" : "s"} ${verb}`, changes[0]);
    }
    if (ignored) bits.push(`${ignored} span${ignored === 1 ? "" : "s"} ignored (auto — pick pins/manual)`);
    const sv = out.sched_verify;
    if (sv && sv.ok === true && sv.summary) {
      const sm = sv.summary;
      const fresh = Number.isInteger(sv.new_findings) ? `, ${sv.new_findings} new` : "";
      // the preset whose floors judged the words. A short row proven the input's very pair (ownShortRows)
      // counts apart from the short ones, in one phrase; every other row counts as the check gave it. That proof needs
      // the input to have had the same finding, so the new findings are all among the rows still counted.
      const under = typeof sv.preset === "string" ? ` under ${sv.preset}` : "";
      const own = ownShortRows(sv.rows), n = own.length, s = n === 1 ? "" : "s";
      const kept = n ? ` · the ${own[0].whose} kernel's own: ${n} short row${s}, unedited from producer to consumer`
        : "";
      bits.push(sm.verdict === "ok" ? "floor check ok"
        : `floor check${under}: ${Math.max((sm.short || 0) - n, 0)} short, ${sm.illegal || 0} illegal${fresh} ` +
          `(advisory)${kept}`);
    } else if (sv && sv.ok === false && sv.error) {
      bits.push("floor check unavailable");
    }
    if (mode === "auto" && !bits.length) return "";
    return ` · ctrl ${mode}` + (bits.length ? " · " + bits.join(" · ") : "");
  }
  // vsass syntax is expanded only on Apply, so such rows are not lintable here.
  function lintableRow(line) {
    const t = String(line == null ? "" : line).trim();
    if (!t || t.startsWith("#") || t.startsWith("//") || t.startsWith(".")) return false;
    if (/^[\w.$]+:$/.test(t)) return false;
    if (hasVsassSyntax(t)) return false;
    return true;
  }
  // A row identical to the original compile's dump is never sent: it assembles by
  // construction, and a checker's blind spot must not mark it. `named` is the Set of
  // 1-based rows that the dry run says hold a named register (sasseditchecks.js
  // namedRows): they are vsass rows too, so they are never sent.
  function lintRowsToSend(lines, cache, original, named) {
    const out = [];
    for (let i = 0; i < lines.length; i++) {
      const t = lines[i];
      if (!lintableRow(t) || cache.has(t) || (named && named.has(i + 1))) continue;
      if (original && original.has(t)) { cache.set(t, { ok: true, origin: true }); continue; }
      out.push({ n: i + 1, text: t });
    }
    return out;
  }
  function originalRows(rec) {
    if (!rec.originalRows) rec.originalRows = new Set(rec.original.getLinesContent());
    return rec.originalRows;
  }
  // `col` is the serve's 0-based offset; Monaco columns are 1-based. `named` as in lintRowsToSend.
  function lintMarkers(lines, cache, severity, named) {
    const out = [];
    for (let i = 0; i < lines.length; i++) {
      const r = cache.get(lines[i]);
      if (!r || r.ok !== false || !lintableRow(lines[i]) || (named && named.has(i + 1))) continue;
      const col = Number.isInteger(r.col) && r.col >= 0 && r.col < lines[i].length ? r.col : 0;
      const reasons = Array.isArray(r.reasons) && r.reasons.length ? "\n" + r.reasons.join("\n") : "";
      out.push({
        startLineNumber: i + 1, startColumn: col + 1,
        endLineNumber: i + 1, endColumn: Math.max(col + 2, lines[i].length + 1),
        message: String(r.error || "does not assemble") + reasons,
        severity, source: "sass",
      });
    }
    return out;
  }
  function lintSummaryLine(st, busy, unavailable) {
    if (unavailable) return ` · lint unavailable: ${unavailable}`;
    if (st.errors) return ` · lint: ${st.errors} row${st.errors === 1 ? "" : "s"} do${st.errors === 1 ? "es" : ""} not assemble`;
    if (busy || st.unchecked) return " · lint: checking…";
    if (st.checked) return " · lint: ok";
    return "";
  }
  // `{S5 Y W2 R- B0,3}` after the origin token. Mirrors kernelbox
  // sass_workflow._parse_ctrl_span (Y = may yield = raw bit 109 == 0); display only.
  const CTRL_LINE_RE = /^(\s*\[(?:0x[0-9a-fA-F]+|NEW|new|\d+)\])(\s*)(\{[^{}]*\})/;
  const CTRL_TOKEN_RE = /^(?:(!)|([SsYyWwRrBb])([-0-9,]*))$/;
  function ctrlSpanAt(line, col) {
    const m = CTRL_LINE_RE.exec(String(line == null ? "" : line));
    if (!m) return null;
    const start = m[1].length + m[2].length, end = start + m[3].length;
    if (col != null && (col < start || col > end)) return null;
    return { start, end, text: m[3] };
  }
  // {S, Y, W, R, B, pinned, error?}; W/R null = none.
  function parseCtrlSpan(text) {
    let body = String(text == null ? "" : text).trim();
    if (body.startsWith("{") && body.endsWith("}")) body = body.slice(1, -1).trim();
    const out = { pinned: false };
    if (body.startsWith("!")) { out.pinned = true; body = body.slice(1).trim(); }
    const seen = new Set();
    for (const tok of body.split(/\s+/).filter(Boolean)) {
      const m = CTRL_TOKEN_RE.exec(tok);
      if (!m) { out.error = `bad token ${tok}`; return out; }
      if (m[1]) { out.pinned = true; continue; }
      const key = m[2].toUpperCase(), val = m[3];
      if (seen.has(key)) { out.error = `duplicate ${key}`; return out; }
      seen.add(key);
      if (key === "Y") { if (val) { out.error = "Y takes no value"; return out; } out.Y = true; continue; }
      if (key === "S") {
        if (!/^\d+$/.test(val)) { out.error = "S needs 0-15"; return out; }
        out.S = Number(val);
        if (out.S > 15) out.error = `S${val} out of range 0-15`;
        continue;
      }
      if (key === "W" || key === "R") {
        if (val === "-") out[key] = null;
        else if (/^\d$/.test(val) && Number(val) <= 5) out[key] = Number(val);
        else { out.error = `${key}${val}: scoreboard 0-5 or -`; return out; }
        continue;
      }
      if (val === "-" || val === "") { out.B = []; continue; }
      const parts = val.split(","), list = [];
      for (const p of parts) {
        if (!/^\d$/.test(p) || Number(p) > 5) { out.error = `B${val}: waits 0-5 or -`; return out; }
        list.push(Number(p));
      }
      out.B = list;
    }
    if (seen.has("S") && !seen.has("Y")) out.Y = false;
    return out;
  }
  function describeCtrlSpan(text) {
    const c = parseCtrlSpan(text);
    const bits = [];
    if (c.error) return `not a valid control span: ${c.error}`;
    if (c.pinned) bits.push("**!** pinned (pins mode: this row's word is written as spelled)");
    if (c.S != null) bits.push(`**S${c.S}** stall ${c.S} cycle${c.S === 1 ? "" : "s"} before the next issue`);
    if (c.Y != null) bits.push(c.Y ? "**Y** the warp may yield here (raw bit 109 = 0)"
                                   : "no Y: keep issuing this warp (raw bit 109 = 1)");
    if (c.W !== undefined) bits.push(c.W == null ? "**W-** sets no write scoreboard"
                                                 : `**W${c.W}** sets write scoreboard SB${c.W}`);
    if (c.R !== undefined) bits.push(c.R == null ? "**R-** sets no read scoreboard"
                                                 : `**R${c.R}** sets read scoreboard SB${c.R}`);
    if (c.B !== undefined) bits.push(!c.B.length ? "**B-** waits on no scoreboard"
                                                 : `**B${c.B.join(",")}** waits on SB${c.B.join(", SB")}`);
    if (!bits.length) return "empty span: every field keeps the compiler's value";
    return bits.join("  \n") +
      "  \n_edited spans count in `pins`/`manual` ctrl mode; `auto` ignores them_";
  }
  function rowLineNumbers(lines) {
    const out = [];
    for (let i = 0; i < lines.length; i++)
      if (/^\s*\[(?:0x[0-9a-fA-F]+|NEW|new|\d+)\]/.test(lines[i])) out.push(i + 1);
    return out;
  }
  const VERDICT_RANK = { illegal: 4, short: 3, over: 2, unset: 1, ok: 0 };
  function checkDecorations(rows, lineNos, mkRange, gutter = []) {
    const decos = [];
    for (const r of rows || []) {
      if (!r || r.verdict === "ok" ||
          !Object.prototype.hasOwnProperty.call(VERDICT_RANK, r.verdict)) continue;
      const ln = lineNos[r.idx];
      if (!ln) continue;
      decos.push({
        range: mkRange(ln),
        options: {
          isWholeLine: true, description: "sme-check",
          className: "sme-line-" + r.verdict,
          glyphMarginClassName: "sme-glyph-" + r.verdict,
          hoverMessage: { value: "**" + r.verdict + "**" +
            (Array.isArray(r.why) && r.why.length ? " — " + gutterNumbers(r.why.join("; "), gutter) : "") },
        },
      });
    }
    return decos;
  }
  // Why an Apply (or the idle timer's auto-apply) was not sent: the strip's last pick of the scheduling preset, named as
  // the select names it, was not confirmed by the server, so which preset it holds is unknown until a read lands.
  function schedUnsentLine(pick, error, auto) {
    return `${auto ? "Auto-apply" : "Apply"} not sent, because the server did not confirm your pick of ${pick}: ${error}. ` +
      "The strip reads the stored one again" + (auto ? " · nothing written; edit to retry" : ".");
  }
  // who wrote a flagged row's control word (sched_verify.rows[i].placed_by)
  const PLACED_BY = { compiler: "placed by the compiler", import: "placed by the import",
    "inline SASS build": "placed by the inline SASS build", you: "pinned by you", scheduler: "placed by the scheduler" };
  // The presets the strip's select offers that a hint may name. exact is never one: it has no floor layer, so its
  // check flagging nothing says nothing about the spacing.
  const HINT_PRESETS = ["nvidia_mimicry", "conservative"];
  // An apply's short rows that kerneltools proved the input's very pair (input_pair: the input had the same
  // finding on the same row, and every row from its producer to it is the input's, unedited), which the serve gives as
  // `whose` "compiled" or "imported". A short row the proof does not cover is not one of them.
  function ownShortRows(rows) {
    return (Array.isArray(rows) ? rows : []).filter(r => r && r.verdict === "short" &&
      (r.whose === "compiled" || r.whose === "imported"));
  }
  // A verify reason with its " < floor N (short by M)" tail left out: the input_pair proof reads a reason's rule,
  // spacing and rows, never that floor, which differs from preset to preset. The rest of it must match whole, and any
  // other reason (a dependency's, a scoreboard record's, the pin audit's "needs spacing >= F") matches whole, its
  // floor and all.
  const pairOf = w => String(w).replace(/ < floor \d+ \(short by \d+\)$/, "");
  // A row's reasons as the proof reads them, each through pairOf, so only a verify reason loses its floor tail: an
  // advisory reason proves nothing and is left out, as _input_pair leaves it out.
  const pairsOf = why => (Array.isArray(why) ? why : []).map(String).filter(w => !w.startsWith("advisory")).map(pairOf);
  // Whether preset `p`'s short flag of row `r` in the other-presets answer is one the apply's proof covers: the apply
  // proved that row (`own`: proven row idx -> its pairs), and every reason other than an advisory one that `p` gives
  // for it (`r.short_why[p]`, which an older serve leaves out) is one of those same pairs, and there is one.
  function ownFlag(own, r, p) {
    const mine = own.get(r.idx), why = r.short_why && r.short_why[p];
    if (!mine || !Array.isArray(why)) return false;
    const pairs = pairsOf(why);
    return pairs.length > 0 && pairs.every(w => mine.has(w));
  }
  // Whether an Apply of kernel `name` came back from the serve's wait for that kernel's lane, which a sass_textedit of
  // the same kernel held, while this page's other-presets check of it (one of `asks`, the checks in flight, each
  // {name, fn}) had not answered. Only the lane wait's refusal names the op and kernel holding the lane
  // (serve/dispatch.py _lane_busy_payload): the serve's parallel-operation limit, its brief exclusive gate and a lane
  // another kernel held answer busy without them, and keep their own words.
  function busyBehindPresets(out, name, asks) {
    return !!out && out.ok === false && out.stage === "busy" && out.busy_op === "sass_textedit" &&
      out.busy_name === name && Array.from(asks || []).some(a => a && a.name === name);
  }
  // The status line of an Apply (or the idle timer's auto-apply) that busyBehindPresets says waited behind the
  // kernel's other-presets check. The page sends nothing again by itself, and a refused apply
  // leaves the draft as it was. `pressed`: the Apply was a press of Apply anyway, whose offer may come back beside the
  // line or may not (a preset change withdraws it), so the line names no button for it.
  function presetsBusyLine(auto, pressed) {
    const retry = pressed ? "try again" : auto ? "press Apply" : "press Apply again";
    return `${auto ? "Auto-apply" : "Apply"} refused: this kernel was still busy, and the other-presets check you ` +
      `asked for has not answered yet. Nothing was written and your draft stays; ${retry} when the check has answered.`;
  }
  // One line from the other-presets ask (sched_presets) of an applied patch whose floor check ran under `ran`:
  // for each preset the strip's select offers other than that one, how many rows it flags too, that it flags no row,
  // or that it could not be checked. The reply's rows hold every row some preset flags, so a preset no row lists
  // flags no row. A preset that was not checked is never called clean, and the strip's select is named only when it
  // can change the preset (`pickable`: it has read the stored preset, and this server lets this person change it).
  // `applied`: the apply's own flagged rows (sched_verify.rows); a preset's short flag the apply's input_pair proof
  // covers (ownFlag) counts apart, as the kernel's own, and every other flag counts as the answer gives it.
  function presetHint(reply, ran, pickable, applied) {
    if (!reply || reply.ok !== true) {
      return `Other presets not checked: ${reply ? reply.error || "the server gave no reason" : "no answer"}`;
    }
    const rows = reply.rows, unchecked = reply.presets_unchecked;
    if (reply.op !== "sched_presets" || !Array.isArray(rows) || !rows.every(r => r && Array.isArray(r.presets))
        || !unchecked || typeof unchecked !== "object") {
      return "Other presets not checked: the server's answer was not a presets answer";
    }
    const proven = ownShortRows(applied);
    const own = new Map(proven.map(r => [r.idx, new Set(pairsOf(r.why))]));
    const whose = proven.length ? `the ${proven[0].whose} kernel's own` : "";
    const parts = [];
    for (const p of HINT_PRESETS.filter(q => q !== ran)) {
      const flags = rows.filter(r => r.presets.includes(p));
      const k = flags.filter(r => ownFlag(own, r, p)).length, n = flags.length - k;
      const ks = `${k} short row${k === 1 ? "" : "s"}`;
      if (Object.prototype.hasOwnProperty.call(unchecked, p)) parts.push(`${p} was not checked: ${unchecked[p]}`);
      else if (n) parts.push(`${p} flags ${n} row${n === 1 ? "" : "s"} too` + (k ? `, and ${whose}: ${ks}` : ""));
      else if (k) parts.push(`${p} flags only ${whose}: ${ks}`);
      else parts.push(`${p} flags no row` + (pickable ? ": pick it under Stall & Scoreboard Scheduling" : ""));
    }
    return parts.join(" · ");
  }
  // "Apply anyway", offered beside an Apply the hazard gate refused only with findings sched_force writes:
  // the reply's forceable, which kerneltools edit_gate sets where it judges them. It does not promise the forced
  // apply passes, since the serve can still refuse it (sched_force_held, sched_force_unrecorded, any later step). The
  // request names no preset, so the serve runs its stored one, which another tab may have changed unseen: the tip
  // says what the gate finds under the stored preset, not what it refused. `withdrawn` stands in the button's place when
  // a change of the stored preset the page sees ends the offer, or stops one being drawn (sasseditor.js withdrawForce).
  const FORCE_OFFER = {
    label: "Apply anyway: write the findings, marked unverified",
    note: "The kernel may then compute wrong values.",
    title: "Sends this Apply once more with sched_force: the floor and scoreboard findings the hazard gate finds " +
      "under the saved preset are written anyway, and a patch with any of them is marked unverified. " +
      "The serve may still refuse it.",
    withdrawn: "Apply anyway withdrawn: the saved preset changed, so press Apply to check the draft again.",
  };
  // Whether Apply anyway shows beside this refusal. After an Apply: where forceable says sched_force writes its
  // findings. After a press of Apply anyway (`pressed`): only where the serve was busy (its wait for the kernel's
  // lane, its parallel-operation limit or its brief exclusive gate), which passes, so the press can be tried again;
  // any other refusal of a press ends the offer.
  function forceOffered(out, pressed) {
    if (!out || out.ok !== false) return false;
    return pressed ? out.stage === "busy" : out.code === "sched_refused" && out.forceable === true;
  }
  // An ordinary apply can reproduce bytes already marked unverified in the verdict store.
  function forcedLabel(out) {
    if (out?.ok !== true || (out.sched_forced !== true && out.verdict?.state === "verified")) return null;
    const reason = out.unverified_schedule?.reason || out.verdict?.why;
    return { text: "UNVERIFIED", title: "UNVERIFIED schedule" + (reason ? `: ${reason}` : "") };
  }
  // An apply reply's edit counts as its line shows them: "+added ~changed -deleted", then "ctrl~n" when control words
  // changed and "reordered~n" when rows moved. A same_as_base refusal carries them too.
  function editCounts(out) {
    return `+${out.added || 0} ~${out.changed || 0} -${out.deleted || 0}` +
      (out.ctrl_changed ? ` ctrl~${out.ctrl_changed}` : "") +
      (out.reordered_rows ? ` reordered~${out.reordered_rows}` : "");
  }
  // What an apply refusal's line adds after its error: a same_as_base refusal's counts, which its error
  // speaks of, and its hint, which says which ctrl mode keeps the change. Other refusals' hints are written for an
  // agent's next call (a retry_after_s, a help topic), so the line leaves them out.
  function refusalDetail(out) {
    if (!out || out.code !== "same_as_base") return "";
    return " · " + [editCounts(out), ...changedPinLines(out), out.hint].filter(Boolean).join(" · ");
  }
  // The button beside a same_as_base refusal that goes back to its base, offered only when the page's next
  // Undo (app_state.js undoInfo().undo) is an instant one to that base, so a press of it is that Undo; else null.
  function baseOffer(out, undo) {
    if (!out || out.code !== "same_as_base" || !Number.isInteger(out.base_patch_id)) return null;
    if (!undo || undo.how !== "instant" || undo.activate !== out.base_patch_id) return null;
    const base = out.base_patch_id ? `p${out.base_patch_id}` : "the original";
    return { label: `Go back to the base (${base})`,
             title: `Undo to ${base}, whose bytes this draft builds: it is the active patch again, as after ↶.` };
  }
  // `gutter` is the draft's lineNumberTexts: a row reads as the gutter shows it, or counts from 1 with no gutter.
  function checkListRows(rep, gutter = []) {
    const rowLines = rowLinesOf(gutter);
    const name = (i) => gutterWords(gutter, rowLines[i]) || `row ${i + 1}`;
    const out = [];
    for (const r of (rep && rep.rows) || []) {
      if (!r || r.verdict === "ok") continue;
      const y = r.yours || {}, s = r.scheduler || {};
      const cell = c => c && c.S != null
        ? `S${c.S}${c.Y ? " Y" : ""}${c.W != null ? " W" + c.W : ""}${c.R != null ? " R" + c.R : ""}` +
          `${Array.isArray(c.B) && c.B.length ? " B" + c.B.join(",") : ""}` : "?";
      // an apply's floor check solves no word of its own; the reported case's rows say who wrote the word instead, and whether
      // the kernel before the edit had the same finding (proven, so "yours" adds nothing here)
      const by = s.S == null && typeof r.placed_by === "string"
        ? (PLACED_BY[r.placed_by] || `placed by ${r.placed_by}`) : `scheduler ${cell(s)}`;
      const had = r.whose === "compiled" || r.whose === "imported"
        ? ` · the ${r.whose} kernel has it too` : "";
      // `untouched`: kerneltools proved the input has this very pair with every row from its producer to it
      // unedited (input_pair), so the finding lies between rows this edit did not touch and the list folds it into
      // one line. That is a fact about rows whoever wrote the input, so an inline SASS build's own pair folds too.
      out.push({
        idx: r.idx, verdict: r.verdict, untouched: r.input_pair === true,
        text: `[${r.verdict}] ${name(r.idx)} yours ${cell(y)} · ${by}${had}` +
          (Array.isArray(r.why) && r.why.length ? " — " + gutterNumbers(r.why[0], gutter) : "") +
          (r.text ? " · " + String(r.text).slice(0, 60) : ""),
      });
    }
    for (const b of (rep && rep.barriers) || [])
      out.push({ idx: null, verdict: "advisory", text: gutterNumbers(b, gutter) });
    return out;
  }
  function checkSummaryLine(rep, opts) {
    const sm = (rep && rep.summary) || {};
    const parts = [`${sm.ok || 0} ok`];
    if (sm.short) parts.push(`${sm.short} short`);
    if (sm.over) parts.push(`${sm.over} over`);
    if (sm.illegal) parts.push(`${sm.illegal} illegal`);
    if (sm.unset) parts.push(`${sm.unset} unset`);
    const adv = Array.isArray(rep && rep.barriers) ? rep.barriers.length : 0;
    if (adv) parts.push(`${adv} barrier advisor${adv === 1 ? "y" : "ies"}`);
    let cyc = "";
    if (sm.cycles_yours != null)
      cyc = ` · stalls: yours ${sm.cycles_yours} cyc` +
        (sm.cycles_scheduler != null ? ` vs scheduler ${sm.cycles_scheduler}` : "");
    return `${opts && opts.advisory ? "floor check (advisory)" : "check"}: ` +
      parts.join(", ") + (opts?.controls || "") + cyc + " · nothing written";
  }
  // One row from outside the editor (the ISA atlas pane). A draft row is
  // `[origin] {span} INSTRUCTION; // note`; span and tail are optional.
  const DRAFT_ROW_RE = /^(\s*\[(0x[0-9a-fA-F]+|NEW|new|\d+)\]\s*)(\{[^{}]*\}\s*)?(.*)$/;
  function splitDraftRow(line) {
    const m = DRAFT_ROW_RE.exec(String(line == null ? "" : line));
    if (!m) return null;
    const rest = m[4];
    let cut = rest.length;
    const semi = rest.indexOf(";"), note = rest.indexOf("//");
    if (semi >= 0) cut = Math.min(cut, semi);
    if (note >= 0) cut = Math.min(cut, note);
    const instr = rest.slice(0, cut);
    const addr = /^0x/i.test(m[2]) ? parseInt(m[2], 16) : /^\d+$/.test(m[2]) ? +m[2] : null;
    return { lead: m[1], span: m[3] || "", instr: instr.trimEnd(),
             pad: instr.slice(instr.trimEnd().length), tail: rest.slice(cut), addr };
  }
  function findDraftRow(lines, addr) {
    for (let i = 0; i < lines.length; i++) {
      const r = splitDraftRow(lines[i]);
      if (r && r.addr === addr) return i;
    }
    return -1;
  }
  function spliceDraftRow(line, text) {
    const r = splitDraftRow(line);
    const t = String(text == null ? "" : text).trim().replace(/\s*;\s*$/, "");
    if (!r || !t || /[\r\n;]/.test(t) || t.indexOf("//") >= 0) return null;
    return r.lead + r.span + t + (r.tail ? r.pad + r.tail : "");
  }
  // Spacing, `;` and reuse flags are not part of an instruction.
  const normRow = (s) => String(s == null ? "" : s).replace(/\.reuse\b/g, "")
    .replace(/\s*;\s*$/, "").replace(/\s+/g, " ").replace(/\s*,\s*/g, ", ").trim();

  return { CTRL_MODES, AFTER_MODES, inlineBase, ctrlSpanAt, describeCtrlSpan,
           lineNumberTexts, sameLoad, dumpBody, baseWords, prefetchMatches,
           ghostDecorations, GHOST_CLS, renamedCount, renamedNote, renamedSummaryLine,
           renamedListRows, dryCapable, hasVsassSyntax, mayNameRegister, gutterNumbers, DRY_DEBOUNCE_MS, capsFresh,
           dryRunAccepts, dryRunSuccess, ghostMapping, formatDryRun, occupancyTitle,
           looksApplied, dryUnsupportedRefusal, benchAccepts, formatLedgerDelta,
           refusalWords, scheduleSummary, acceptedPairs, changedPinLines, ctrlSummary, originalRows, lintableRow,
           lintRowsToSend, lintMarkers, lintSummaryLine, rowLineNumbers, checkDecorations,
           checkListRows, checkSummaryLine, schedUnsentLine, findDraftRow, splitDraftRow, normRow,
           presetHint, presetsBusyLine, busyBehindPresets, FORCE_OFFER, forceOffered, forcedLabel,
           editCounts, refusalDetail, baseOffer, spliceDraftRow, vregScanner, stripComments, scanLineVregs, occupancyText,
           preciseChip, renamedRows, ledgerMs, isPatchedEntry, GHOST_LIMIT,
           CAPS_MAX_AGE_MS, parseCtrlSpan, VERDICT_RANK, chainBase };
})();
if (typeof module === "object" && module.exports) module.exports = SassDraft;
if (typeof window !== "undefined") window.SassDraft = SassDraft;
