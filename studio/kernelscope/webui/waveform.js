"use strict";
// Shared value-waveform renderer (one warp, lanes × time) behind the Execution pane's CUDA trace tab. Rows are
// dynamic instances in execution order, columns the 32 lanes; a lane missing from an instance was inactive there.
// It fetches nothing and holds no page state: data-part is the only contract it emits.
// The pure half (trace joins, instances, row, legend and banner HTML) sits above create(),
// which owns one grid.

window.Waveform = (function () {
  // fmt.js escHtml, not Panes.esc: this module loads without panes.js.
  const esc = escHtml;
  const isBad = isBadValue;

  // parse a human interval list "0-7, 16, 24-31" -> Set, or null for empty/all
  function parseIntervals(str) {
    str = (str || "").trim();
    if (!str) return null;
    const set = new Set();
    for (const part of str.split(",")) {
      const p = part.trim();
      let m;
      if ((m = p.match(/^(\d+)\s*-\s*(\d+)$/))) for (let i = +m[1]; i <= +m[2]; i++) set.add(i);
      else if (/^\d+$/.test(p)) set.add(+p);
    }
    return set.size ? set : null;
  }

  function coerceTdiff(td) {
    const ov = td && td.overlay;
    if (ov && Array.isArray(ov.diverged))
      for (const c of ov.diverged) if (c && "b" in c) c.b = coerceNum(c.b);
    const fd = td && td.summary && td.summary.first_diff;
    if (fd) {
      if ("a_value" in fd) fd.a_value = coerceNum(fd.a_value);
      if ("b_value" in fd) fd.b_value = coerceNum(fd.b_value);
    }
    return td;   // a_trace.records are coerced by setData -> coerceTrace
  }

  const fmt = vFmt;
  // A and B of a divergence print apart. Two numbers that differ but print alike under fmt ("13.5712" twice, "2.0"
  // beside "2", "1.00e-3" beside "0.001") print at the fewest significant digits that tell them apart, each a
  // rounding of its own value; a signed zero keeps its sign. Equal numbers, and pairs fmt already tells apart, print
  // as fmt prints them. Lists go element by element.
  function fmtApart(a, b, kind) {
    if (Array.isArray(a) && Array.isArray(b) && a.length === b.length) {
      const p = a.map((x, i) => fmtApart(x, b[i], kind));
      return ["[" + p.map((q) => q[0]).join(", ") + "]", "[" + p.map((q) => q[1]).join(", ") + "]"];
    }
    const fa = fmt(a, kind), fb = fmt(b, kind);
    if (typeof a !== "number" || typeof b !== "number" || Number.isNaN(a) || Number.isNaN(b) || Object.is(a, b))
      return [fa, fb];
    if (fa !== fb && !(Number(fa) === Number(fb))) return [fa, fb];
    if (a === b) return [Object.is(a, -0) ? "-0.0" : "0.0", Object.is(b, -0) ? "-0.0" : "0.0"];   // -0 and 0
    for (let p = 1; p <= 17; p++) {
      const x = a.toPrecision(p), y = b.toPrecision(p);
      if (x !== y) return [x, y];
    }
    return [fa, fb];
  }
  // Two recorded values that are the same number (NaN alike), element by element for lists.
  function sameNum(a, b) {
    if (Array.isArray(a) && Array.isArray(b))
      return a.length === b.length && a.every((x, i) => sameNum(x, b[i]));
    return Object.is(a, b) || (Number.isNaN(a) && Number.isNaN(b));
  }
  // An actual-row cell keeps its recorded number in data-raw, so a diverged cell's card can print A and B apart.
  // Numbers and lists of numbers only: an exact decimal string prints as it is anyway.
  function rawAttr(v) {
    const one = (x) => (Object.is(x, -0) ? "-0" : String(x));
    if (typeof v === "number") return one(v);
    if (Array.isArray(v) && v.length && v.every((x) => typeof x === "number")) return "[" + v.map(one).join(",");
    return null;
  }
  function rawOf(td) {
    const r = td.dataset.raw;
    if (r == null) return undefined;
    return r.startsWith("[") ? r.slice(1).split(",").map(Number) : Number(r);
  }
  // An outlined cell whose two values print alike at four decimals: a second, smaller line under the value carries the
  // digits that tell the two apart, so the cell keeps its width and its height.
  // `mine` and `other` are fmtApart's two prints; nothing for lists, or when the printed values already differ.
  function tailLine(td, mine, other) {
    if (!td.textContent || td.querySelector(".dvtail") || mine === td.dataset.v || mine.startsWith("[")
        || mine === other) return;
    const t = document.createElement("span");
    t.className = "dvtail";
    t.textContent = tailDigits(mine, other);
    td.dataset.full = mine;          // the card prints the whole value the line is part of
    td.classList.add("dvtwo");
    // a value in exponent form already takes two lines in a narrow lane: smaller, so the third still fits the cell
    if (/e/i.test(td.dataset.v || "")) td.classList.add("dvexp");
    td.appendChild(t);
  }
  // The part of `mine` that tells it from `other`, at most TAIL_MAX characters: from two places before the first digit
  // that differs, that digit always in it. The exponent goes, because the value above the line shows the magnitude;
  // only when the two differ in the exponent alone is the exponent the line. A "…" marks a cut at either end.
  const TAIL_MAX = 4;
  function tailDigits(mine, other) {
    const split = (x) => { const i = x.search(/e/i); return i < 0 ? [x, ""] : [x.slice(0, i), x.slice(i)]; };
    const [m, me] = split(mine), [o] = split(other);
    if (m === o) return me;
    let k = 0;
    while (k < m.length && m[k] === o[k]) k++;
    const from = Math.max(0, k - 2), to = Math.min(m.length, from + TAIL_MAX);
    return (from > 0 ? /* not a wait: an abbreviated value. */ "\u2026" : "") + m.slice(from, to) +
      (to < m.length ? /* not a wait: an abbreviated value. */ "\u2026" : "");
  }
  // A − B as a short number for a cell's card ("6.0e-8"), or null for anything but two finite numbers that differ
  // (a divergence of type alone is the same number).
  function deltaText(a, b) {
    if (typeof a !== "number" || typeof b !== "number" || !Number.isFinite(a - b) || a === b) return null;
    const d = a - b;
    return (d > 0 ? "+" : "") + (Math.abs(d) >= 1e-3 && Math.abs(d) < 1e4 ? String(+d.toPrecision(3)) : d.toExponential(1));
  }

  // Not shared with app.js's viridis: tests/test_trace_fetch_ui.py lifts heat out of this file by name and runs it
  // bare in node. Raw channels, because lum() picks the label colour from them.
  const VIRIDIS = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
  function heat(t) {
    t = Math.max(0, Math.min(1, t));
    const x = t * (VIRIDIS.length - 1), i = Math.floor(x), f = x - i;
    const a = VIRIDIS[i], b = VIRIDIS[Math.min(i + 1, VIRIDIS.length - 1)];
    return a.map((v, k) => Math.round(v + (b[k] - v) * f));
  }
  const lum = (c) => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];

  const dkey = (tid, sub, iter) => tid + ":" + sub + ":" + iter;
  const isNum = (v) => typeof v === "number" && Number.isFinite(v);

  // One row renderer for the [actual] row and its [reference] twin so they cannot drift; the diff overlay decorates
  // A only, because "diverges vs B" is a claim about A.
  // `gone` ({warp, cells}, exitCells): a missing cell whose value the diff set aside past an EXIT is drawn
  // exited, not inactive, on the [reference] row too (that value was not compared).
  function cellsHtml(map, inst, lanes, lo, hi, span, isF, showVal, isRef, gone) {
    const own = [...map.values()].filter(isNum);
    const uniform = own.length > 1 && Math.min(...own) === Math.max(...own);
    const mark = own.length > 1 && !uniform && hi !== lo;
    const ref = isRef ? ` data-ref="1"` : "";
    // a second firing in one iteration names its occurrence, so a mark of one firing never lands on another
    const occ = inst.occ ? ` data-occ="${inst.occ}"` : "";
    let hiDone = false, loDone = false, out = "";
    for (const l of lanes) {
      if (!map.has(l)) {
        const e = gone && gone.cells.get(gone.warp + ":" + l + ":" + inst.sub_id + ":" + inst.iter);
        const ex = e ? ` exited" data-exit-block="${esc(String(e.block))}" data-exit-line="${esc(String(e.line))}"`
          + ` data-exit-why="${esc(e.why)}` : "";
        out += `<td class="cell off${ex}" data-sub="${esc(inst.sub_id)}" data-iter="${esc(inst.iter)}" data-lane="${esc(l)}"${occ}${ref}></td>`;
        continue;
      }
      const v = map.get(l);
      const bad = isBad(v), num = isNum(v);
      let cls = "cell", style = "", ext = "";
      if (bad) cls += " bad";
      else if (uniform || !num) cls += " uni";
      else {
        const c = heat((v - lo) / span);
        style = ` style="background:rgb(${c[0]},${c[1]},${c[2]});color:${lum(c) > 140 ? "#10141c" : "#e8eef8"}"`;
        if (mark && v === hi && !hiDone) { cls += " mx"; ext = "row max"; hiDone = true; }
        else if (mark && v === lo && !loDone) { cls += " mn"; ext = "row min"; loDone = true; }
      }
      // a value the diff held back (kept from different firings on the two sides): shown, marked, not compared
      const held = gone && gone.cells.get(gone.warp + ":" + l + ":" + inst.sub_id + ":" + inst.iter);
      if (held) cls += " held";
      out += `<td class="${cls}"${style} data-sub="${esc(inst.sub_id)}" data-iter="${esc(inst.iter)}"`
        + ` data-lane="${esc(l)}" data-v="${esc(fmt(v, isF))}"${occ}${ref}`
        + (!isRef && rawAttr(v) != null ? ` data-raw="${esc(rawAttr(v))}"` : "")
        + (ext ? ` data-ext="${ext}"` : "")
        + `>${showVal ? esc(fmt(v, isF)) : ""}</td>`;
    }
    return out;
  }

  // On by default: one row with the answer only on hover makes 32 lanes unreadable.
  const SPLIT_KEY = "lps2:wv-refrows";
  function splitPref() {
    try { const v = localStorage.getItem(SPLIT_KEY); return v == null ? true : v === "1"; }
    catch (e) { return true; }              // private mode: the default rules
  }
  function setSplitPref(on) {
    try { localStorage.setItem(SPLIT_KEY, on ? "1" : "0"); } catch (e) { /* private */ }
  }
  // The split checkbox as a pane row of the settings table: the key above stays its store, and the table's set does
  // what the checkbox does in every open waveform (each one registers its own apply here while it lives).
  const SPLIT_SETTING = "trace.refRows";
  const SPLIT_APPLIERS = new Set();
  function applySplit(on) {
    setSplitPref(on);
    SPLIT_APPLIERS.forEach(fn => fn(on));
  }
  if (typeof window !== "undefined" && window.KSettings && KSettings.define) {
    KSettings.define({ id: SPLIT_SETTING, cat: "trace", group: "CUDA trace", label: "Reference and actual rows",
      type: "bool", default: true, page: "index",
      help: "Split a row whose lanes differ: reference above, actual below",
      pane: { get: () => splitPref(), set: (v) => { applySplit(!!v); return undefined; } } });
  }

  // At depth 0, so a[(i = j)] = v splits at the outer =; bare = is guarded against ==, <=, >=, != and compound forms.
  function topLevelOp(text, op) {
    let d = 0, q = null;
    for (let i = 0; i < text.length; i++) {
      const c = text[i];
      if (q) { if (c === "\\") i++; else if (c === q) q = null; continue; }
      if (c === '"' || c === "'") { q = c; continue; }
      if ("([{".includes(c)) { d++; continue; }
      if (")]}".includes(c)) { d--; continue; }
      if (d !== 0) continue;
      if (op === "=") {
        if (c === "=" && text[i + 1] !== "=" && !"=!<>+-*/%&|^".includes(text[i - 1] || "")) return i;
      } else if (text.startsWith(op, i)) return i;
    }
    return -1;
  }

  // The first field a clean sub-expression and its part disagree on: [field, trace's, split's], or null.
  function joinMismatch(s, p) {
    const role = (x) => x.cond ? "condition" : x.assign ? "assignment" : "value";
    // A `synthetic` part is glue the inline-SASS pre-pass wrote, which the build places on its block's own lines
    // in the authored text (inline_sass_build._place_glue), while a trace compiles the marked text, where it sits
    // on the line the rewrite gave it: its line says nothing either way, and its text and role still join.
    return p.temp !== s.temp ? ["temp", s.temp, p.temp]
      : p.text !== s.text ? ["text", s.text, p.text]
      : p.start_line !== s.line && !p.synthetic ? ["line", s.line, p.start_line]
      : (!p.cond !== !s.cond || !p.assign !== !s.assign) ? ["role", role(s), role(p)]
      : null;
  }

  // The probe-stripping positional join (DESIGN.md "Correspondence rule"): clean subexprs map field by
  // field onto parts[]. Fail-closed: a stale trace earns no partial trust (traceJoinWhy says why).
  function traceJoin(trace, parts) {
    const subs = (trace && Array.isArray(trace.subexprs)) ? trace.subexprs : [];
    if (!Array.isArray(parts) || !subs.length) return null;
    const core = subs.filter(s => s && !s.probe);
    // Only the parts the split made count. A restored inline-SASS build appends one owner Part per binder
    // after them (op "binder", inline_sass_build.OWNER_OP): the binder's text in the block's header, which no
    // compiled text holds, so no trace describes it. traceJoinWhy and the Python twin match.exact_join count
    // the same way; each stays whole, because tests lift these functions one by one.
    let split = parts.length;
    while (split && parts[split - 1] && parts[split - 1].op === "binder") split--;
    if (!core.length || core.length !== split) return null;
    if (core.some((s, i) => !parts[i] || joinMismatch(s, parts[i]))) return null;
    const subToPart = subs.map(() => null), partToSub = parts.map(() => null);
    core.forEach((s, i) => { subToPart[s.id] = i; partToSub[i] = s.id; });
    return { subToPart, partToSub, probes: subs.length - core.length };
  }

  // A block trace (docs/INLINE_SASS.md §15) is all probes and maps to no part; null for anything else.
  function blockTraceJoin(trace, parts) {
    if (!trace || !trace.block_trace) return null;
    const subs = Array.isArray(trace.subexprs) ? trace.subexprs : [];
    if (!subs.length || subs.some(s => s && !s.probe)) return null;
    return { subToPart: subs.map(() => null),
             partToSub: (Array.isArray(parts) ? parts : []).map(() => null),
             probes: subs.length, block: true };
  }

  // A block-trace row leads with the variable, the origin in the dim tag: r (out) [sass 0 out].
  function rowLabel(s) {
    if (s.probe === "block" && s.name) {
      const kw = s.block_kind === "diff" ? "__trace_diff__" : "__sass__";
      const when = s.phase === "out" ? "after" : s.phase === "in" ? "before" : (s.phase || "at");
      const role = s.role && s.role !== s.phase ? " (" + s.role + ")" : "";
      return { lbl: String(s.name), srcTxt: when + " " + kw + " block " + s.block + role };
    }
    if (s.probe === "trace" && s.name)
      return { lbl: String(s.name), srcTxt: "[__trace__]" };
    let lbl = s.alias || s.temp || s.text || "?", srcTxt = s.text;
    if (!s.alias && !s.temp && s.assign && s.op && s.text) {
      const at = topLevelOp(s.text, s.op);
      if (at > 0) {
        lbl = s.text.slice(0, at).trim();
        srcTxt = s.op === "=" ? s.text.slice(at + 1).trim() : s.text;
      }
    }
    return { lbl, srcTxt };
  }

  // A block trace's probes are not condition operands.
  function probeTitle(s) {
    if (s.probe === "block") {
      const kw = s.block_kind === "diff" ? "__trace_diff__" : "__sass__";
      return "block " + s.block + " " + (s.role || "") + " binder: the value of '"
        + s.name + "' " + (s.phase === "out" ? "after" : "before")
        + " your " + kw + " block ran; no artifact part.";
    }
    if (s.probe === "trace")
      return "__trace__ point: the value of '" + s.name
        + "' where you asked for it; no artifact part.";
    return "instrument-only probe (" + s.probe + "): captured at every "
      + "evaluation; no artifact part.";
  }

  // A verbatim build (verify "off") keeps every statement whole, one part each, and a trace of it says `verbatim` and
  // records the plain split's sub-expressions: each clean one joins the part of `file` whose source range holds it, the
  // innermost when ranges nest. The CUDA trace tab shows each recorded sub-expression as a row of its statement.
  // `recorded[part]` lists those rows and `partToSub` picks the last outermost sub-expression.
  // match.statement_join is the Python twin. Null when nothing joins.
  function traceJoinStatements(trace, parts, file) {
    const subs = subsOf(trace);
    if (!Array.isArray(parts) || !subs.length) return null;
    // a source range is [[line, col], [line, col]]; one that records no end is its start point
    const cmp = (a, b) => a[0] - b[0] || a[1] - b[1];
    const span = (x, part) => {
      const s = part ? [x.start_line, x.start_col] : [x.line, x.col], e = [x.end_line, x.end_col];
      return [s, Number.isInteger(e[0]) && Number.isInteger(e[1]) ? e : s];
    };
    const placed = (sp) => Number.isInteger(sp[0][0]) && Number.isInteger(sp[0][1]);
    const holds = (o, i) => cmp(o[0], i[0]) <= 0 && cmp(i[1], o[1]) <= 0;
    // by start, the widest first at one start, so a scan back from a sub-expression's start meets the innermost
    // statement holding it first; `reach` (the furthest end so far) ends the scan
    const order = ownFile(parts, file).map((p, i) => (p ? { i, s: span(p, true) } : null))
      .filter(o => o && placed(o.s)).sort((a, b) => cmp(a.s[0], b.s[0]) || cmp(b.s[1], a.s[1]));
    const reach = [];
    order.forEach((o, k) => reach.push(k && cmp(reach[k - 1], o.s[1]) > 0 ? reach[k - 1] : o.s[1]));
    const subToPart = subs.map(() => null), partToSub = parts.map(() => null), held = {}, subSpan = {};
    for (const s of subs) {
      if (!s || s.probe || s.id == null || !placed(span(s, false))) continue;
      const sp = span(s, false);
      let k = order.length - 1;
      while (k >= 0 && cmp(order[k].s[0], sp[0]) > 0) k--;
      for (; k >= 0 && cmp(reach[k], sp[1]) >= 0; k--) {
        if (!holds(order[k].s, sp)) continue;
        subToPart[s.id] = order[k].i;
        (held[order[k].i] || (held[order[k].i] = [])).push(s.id);
        subSpan[s.id] = sp;
        break;
      }
    }
    const fired = new Set((trace.records || []).map(r => r && r.sub_id)), recorded = {};
    const inside = (o, sid) => o !== sid && holds(subSpan[o], subSpan[sid])
      && (cmp(subSpan[o][0], subSpan[sid][0]) || cmp(subSpan[o][1], subSpan[sid][1]));
    for (const p of Object.keys(held)) {
      const rec = held[p].filter(sid => fired.has(sid)), pool = rec.length ? rec : held[p];
      partToSub[p] = Math.max(...pool.filter(sid => !pool.some(o => inside(o, sid))));
      recorded[p] = rec;
    }
    if (!Object.keys(held).length) return null;
    return { subToPart, partToSub, recorded, statements: true, probes: subs.filter(s => s && s.probe).length };
  }

  // Was this artifact (or a version's build record) built with verify "off", the source as written with no split? Its
  // `verbatim` says so, which a SASS patch keeps from its build, and one built before that field has an equivalence
  // note that begins verify "off". look_measure.is_verbatim is the Python twin; the page reads a build's mode only
  // through this one and splitMode: the proof badge, the Split Source note, the trace mode rule, History's and the steps
  // menu's chips (app_state.js builtMode), the setting's follow and the variant banner.
  function isVerbatim(art) {
    if (!art || typeof art !== "object") return false;
    if (art.verbatim) return true;
    const eq = art.equivalence, note = eq && typeof eq === "object" ? eq.note : null;
    return typeof note === "string" && note.startsWith('verify "off"');
  }
  // The Split mode an artifact or a build record was built in: "quick" (its `quick`: one split compile placing nvcc's
  // own rows, docs/VERIFY_MODES.md), "off" (isVerbatim) or "full" (a split, proven or still proving).
  function splitMode(art) {
    return art && typeof art === "object" && art.quick ? "quick" : isVerbatim(art) ? "off" : "full";
  }

  // Why a trace and the build on screen (`art`: its parts and its mode, isVerbatim) are of two build modes, or null: the
  // one rule every join of a trace to the build on screen follows. A trace says `verbatim`, true or false, for the build
  // it ran on (verify "off" or a line-split build), and joins only a build of that mode. A trace that says neither ran
  // before traces said their mode: on a line-split build, or on a verbatim build, whose every statement it kept whole,
  // so it joins a verbatim build only when its sub-expressions are that build's statements exactly (traceJoin).
  // match.mode_switch is the Python twin.
  function traceModeSwitch(trace, art) {
    const said = trace ? trace.verbatim : undefined, av = isVerbatim(art);
    const onScreenVerbatim = "the build on screen is verbatim (verify \"off\", every statement whole), and this trace ";
    const never = "a trace of one mode is never joined to a build of the other. Trace this build again";
    if (said == null)
      return !av || traceJoin(trace, art && art.parts) ? null
        : onScreenVerbatim + "is from before traces said their build mode and did not keep those statements whole, so " +
          "it ran on a build that split lines into sub-expressions: " + never;
    if (!!said === av) return null;
    return said
      ? "this trace ran on a verbatim build (verify \"off\", every statement whole), and the build on screen splits " +
        "lines into sub-expressions: " + never + ", or open the build the trace ran on"
      : onScreenVerbatim + "ran on a build that split lines into sub-expressions: " + never;
  }

  // Failure path only; null when the join would succeed, not for control flow. `art`, the build on screen, names a
  // mode switch first: it is why the counts differ.
  function traceJoinWhy(trace, parts, art) {
    const subs = (trace && Array.isArray(trace.subexprs)) ? trace.subexprs : [];
    if (!Array.isArray(parts)) return "this artifact carries no parts[] to join against";
    const switched = art ? traceModeSwitch(trace, art) : null;
    if (switched) return switched;
    if (art && isVerbatim(art) && trace && trace.verbatim) {
      const main = Array.isArray(art.files) && art.files[0] ? art.files[0].path || null : null;
      return traceJoinStatements(trace, parts, trace.source_file || main) ? null
        : "no sub-expression of this trace lies inside a statement of the build on screen, so it traced " +
          "another source: trace this build again";
    }
    if (!subs.length) return "the trace recorded no sub-expressions";
    const core = subs.filter(s => s && !s.probe);
    if (!core.length)
      return "the trace recorded only instrument probes — no clean sub-expressions";
    let split = parts.length;    // the split's own parts, without a restored build's owner Parts (traceJoin)
    while (split && parts[split - 1] && parts[split - 1].op === "binder") split--;
    if (core.length !== split)
      return "the trace describes " + core.length + " sub-expression" +
             (core.length === 1 ? "" : "s") + " but the current split has " +
             split + ", so the source was re-split after this capture";
    const clip = (v) => {
      const s = String(v == null ? "" : v);
      return s.length > 40 ? s.slice(0, 39) + /* not a wait: truncated text. */ "…" : s;
    };
    for (let i = 0; i < core.length; i++) {
      const s = core[i], p = parts[i];
      if (!p) return "the current split has nothing at position " + (i + 1);
      const f = joinMismatch(s, p);
      if (f)
        return "sub-expression " + (i + 1) + " of " + core.length +
               " differs in " + f[0] + " — the trace says " + clip(f[1]) +
               ", the current split says " + clip(f[2]);
    }
    return null;
  }

  // Links each clean sub-expression to the first part left with its key, in document order. `exact`:
  // only a key the trace and the parts hold equally often links. Null when nothing links.
  function joinByKey(subs, parts, key, exact, tag) {
    const clean = subs.filter(s => s && !s.probe), pool = new Map(), want = new Map();
    parts.forEach((p, i) => {
      if (!p) return;
      const k = key(p, true);
      if (!pool.has(k)) pool.set(k, []);
      pool.get(k).push(i);
    });
    const held = new Map([...pool].map(([k, c]) => [k, c.length]));
    for (const s of clean) want.set(key(s, false), (want.get(key(s, false)) || 0) + 1);
    const subToPart = subs.map(() => null);
    let linked = 0;
    for (const s of clean) {
      const k = key(s, false), cands = pool.get(k);
      if (!cands || !cands.length || (exact && held.get(k) !== want.get(k))) continue;
      subToPart[s.id] = cands.shift();
      linked++;
    }
    if (!linked) return null;
    const partToSub = parts.map(() => null);
    subToPart.forEach((pi, sid) => { if (pi != null) partToSub[pi] = sid; });
    return Object.assign({ subToPart, partToSub, probes: subs.length - clean.length, loose: true }, tag,
                         { linked, total: clean.length });
  }
  // A part of another file is never linked.
  function ownFile(parts, file) {
    return parts.map(p => (p && file && p.file && p.file !== file ? null : p));
  }
  function subsOf(trace) {
    return trace && Array.isArray(trace.subexprs) ? trace.subexprs : [];
  }

  // The artifact's split can be coarser than a target-scoped trace's: link only exact (file, operator,
  // text) matches.
  function traceJoinLoose(trace, parts, file) {
    if (!Array.isArray(parts) || !subsOf(trace).length) return null;
    const key = (x) => (x.op || "") + "|" + (x.cond ? "c" : "") + "|" + x.text;
    return joinByKey(subsOf(trace), ownFile(parts, file), key, false, {});
  }

  // The artifact leaves a statement whole when splitting would change the machine code, so a fresh trace
  // of the same source can carry more subexprs than parts[]. Link only exact (line, column, operator,
  // role, text) matches; an ambiguous key links nothing, and a part of another file never links.
  function traceJoinSameSource(trace, parts, file) {
    const subs = subsOf(trace);
    if (!Array.isArray(parts) || !subs.length) return null;
    if (!file && new Set(parts.filter(p => p && p.file).map(p => p.file)).size > 1) return null;
    parts = ownFile(parts, file);
    const useCol = subs.every(s => !s || s.probe || Number.isInteger(s.col))
      && parts.every(p => !p || Number.isInteger(p.start_col));
    const col = (x, part) => (useCol ? (part ? x.start_col : x.col) : "");
    const key = (x, part) => (part ? x.start_line : x.line) + "|" + col(x, part)
      + "|" + (x.op || "") + "|" + (x.cond ? "c" : "") + (x.assign ? "a" : "") + "|" + x.text;
    return joinByKey(subs, parts, key, true, { sameSource: true });
  }

  // One warp's instances in completion order, and the lanes it used. An instance is one (sub_id, iter,
  // occurrence): the occurrence keeps repeated firings at one iteration apart. trace_view.instances is the
  // Python port (tests/test_trace_view.py runs both).
  function instances(records, warp) {
    const m = new Map();   // "sub:iter:occ" -> {sub_id, iter, occ, seq, lanes:Map, count?, elided?, ckind?}
    const multiOcc = new Set();      // "sub:iter" groups with >1 occurrence (get #k tags)
    let lanes = new Set();
    // A firing's occurrence is its rank by seq among its lane's firings of one point and iteration, as the diff
    // numbers it (trace.py:_diff_index), so a diff's marks land on the firing they name whatever the record order.
    const groups = new Map();
    for (const r of records) {
      if (r.warp !== warp) continue;
      const lkey = r.sub_id + ":" + r.iter + ":" + r.lane;
      (groups.get(lkey) || groups.set(lkey, []).get(lkey)).push(r);
    }
    const occOf = new Map();
    for (const g of groups.values()) {
      if (g.length > 1) g.sort((a, b) => (a.seq ?? 0) - (b.seq ?? 0));   // stable: equal seqs keep record order
      g.forEach((r, i) => occOf.set(r, i));
    }
    for (const r of records) {
      if (r.warp !== warp) continue;
      lanes.add(r.lane);
      const occ = occOf.get(r);
      if (occ > 0) multiOcc.add(r.sub_id + ":" + r.iter);
      const key = r.sub_id + ":" + r.iter + ":" + occ;
      let inst = m.get(key);
      if (!inst) { inst = { sub_id: r.sub_id, iter: r.iter, occ, seq: r.seq, seqEnd: r.seq, lanes: new Map(), waves: new Set() }; m.set(key, inst); }
      inst.seq = Math.min(inst.seq, r.seq);
      inst.seqEnd = Math.max(inst.seqEnd, r.seq);
      // Annotates the row; it adds no iterations.
      inst.waves.add(r.wave != null ? r.wave : r.iter);
      inst.lanes.set(r.lane, r.value);
      if (typeof r.count === "number" && r.count > 1) inst.count = Math.max(inst.count || 1, r.count);
      if (r.elided) inst.elided = r.elided;
      if (r.kind === "run" || r.kind === "head" || r.kind === "tail") inst.ckind = r.kind;
    }
    // By completion, so a statement whose lanes arrive in several waves lands after the loop.
    const list = [...m.values()].sort((a, b) =>
      (a.seqEnd - b.seqEnd) || (a.seq - b.seq));
    for (const inst of list)
      if (multiOcc.has(inst.sub_id + ":" + inst.iter)) inst.occTag = inst.occ + 1;
    return { list, lanes: [...lanes].sort((a, b) => a - b) };
  }

  // The table body in order: the instances, an iteration band where a looped statement's iteration changes
  // (with an "omitted" row before an elided run), and `last` (the deadlock band) at the end. Only statements
  // that loop are banded: a straight-line row records iter 0 too.
  function tableItems(list, ncols, last) {
    const multiIter = list.length > 0 && list.some(i => i.iter !== list[0].iter);
    const annotated = list.some(i => i.count || i.elided || i.ckind);
    const grouped = multiIter || annotated;
    const looped = new Set(list.filter(i => i.iter > 0).map(i => i.sub_id));
    const items = [];
    let prevKey = null;
    for (const inst of list) {
      const banded = looped.has(inst.sub_id) || inst.count || inst.elided || inst.ckind;
      const gkey = banded ? inst.iter + "/" + (inst.ckind || "") : null;
      if (!banded) prevKey = null;
      if (grouped && banded && gkey !== prevKey) {
        if (inst.elided)
          items.push(`<tr class="elide"><td colspan="${ncols}"><span class="slabel">&#8943; ${esc(inst.elided)} iteration${inst.elided > 1 ? "s" : ""} omitted &#8943;</span></td></tr>`);
        items.push(`<tr class="iterband"><td colspan="${ncols}"><span class="slabel">`
          + `<span class="itno">iter ${esc(inst.iter)}</span>`
          + (inst.ckind ? `<span class="kb kb-${inst.ckind}">${inst.ckind}</span>` : "")
          + (inst.count > 1 ? `<span class="xn">&times;${inst.count}</span>` : "")
          + `</span></td></tr>`);
        prevKey = gkey;
      }
      items.push(inst);
    }
    if (last) items.push(last);
    return { items, grouped };
  }

  // The block trace's exited lanes, each with its physical warp and lane (a block of 48 threads pads its
  // second warp, so tid >> 5 would name the wrong one). An entry that names only its thread takes them from
  // that thread's own records, and one with no record is left out.
  const exitedMemo = new WeakMap();
  function exitedOf(data) {
    if (exitedMemo.has(data)) return exitedMemo.get(data);
    let list = (data.exited || []).filter(e => e && e.tid != null);
    if (!list.every(e => e.warp != null && e.lane != null)) {
      const at = new Map();
      for (const r of data.records || []) if (r.warp != null && r.lane != null && !at.has(r.tid)) at.set(r.tid, r);
      list = list.map(e => e.warp != null && e.lane != null ? e
        : at.has(e.tid) ? Object.assign({}, e, { warp: at.get(e.tid).warp, lane: at.get(e.tid).lane }) : null)
        .filter(Boolean);
    }
    exitedMemo.set(data, list);
    return list;
  }
  // The cells the diff set aside at an EXIT (overlay.after_exit; a block trace's two sides share sub_ids):
  // "warp:lane:sub:iter" -> the lane's exited entry with the diff's `why` ("past" the EXIT, "unplaced"
  // or kept from different "firing"s); null without a diff or an exit.
  function exitCells(data, tdiff) {
    const ex = new Map(exitedOf(data).map(e => [e.tid, e]));
    const held = tdiff && tdiff.overlay && tdiff.overlay.after_exit;
    if (!ex.size || !Array.isArray(held)) return null;
    const out = new Map();
    for (const c of held) {
      const e = ex.get(c.tid);
      if (e) out.set(e.warp + ":" + e.lane + ":" + c.sub + ":" + c.iter, Object.assign({}, e, { why: c.why || "past" }));
    }
    return out.size ? out : null;
  }
  // Lane numbers as ranges: [0,1,2,3,7] -> "0-3, 7".
  function laneRanges(ls) {
    const out = [];
    for (let i = 0; i < ls.length; i++) {
      let j = i;
      while (j + 1 < ls.length && ls[j + 1] === ls[j] + 1) j++;
      out.push(j > i ? ls[i] + "-" + ls[j] : String(ls[i]));
      i = j;
    }
    return out.join(", ");
  }
  // The lanes of this warp that EXITed (the block trace's `exited`), by block, as rows after the table's last
  // instance; null when none did.
  function exitBand(data, warp, ncols) {
    const by = new Map();
    for (const e of exitedOf(data)) {
      if (e.warp !== warp) continue;
      const k = e.block + ":" + e.line;
      if (!by.has(k)) by.set(k, { e, lanes: [] });
      by.get(k).lanes.push(e.lane);
    }
    if (!by.size) return null;
    return [...by.values()].map(({ e, lanes }) => {
      lanes.sort((a, b) => a - b);
      const n = lanes.length;
      return `<tr class="exband"><td colspan="${ncols}"><span class="slabel">&#9167; ${n === 32 ? "every lane" : `lane${n > 1 ? "s" : ""} ${esc(laneRanges(lanes))}`}`
        + ` exited in __sass__ block ${esc(String(e.block))} (EXIT at line ${esc(String(e.line))}): nothing after the EXIT ran`
        + ` in ${n > 1 ? "them" : "it"}, so the reference's values there are not compared</span></td></tr>`;
    }).join("");
  }

  // Where a deadlocked or livelocked warp's trace stops, as the table's last row; null otherwise.
  function deadlockBand(data, sub, warp, ncols) {
    if (!data.deadlock) return null;
    const spin = data.hang && data.hang.verdict === "livelock";
    // a spinning warp ends where its latest record is, which the lanes waiting on it never reach
    const mine = (data.frontier || []).filter(x => x.warp === warp);
    const f = spin && mine.some(x => x.seq != null)
      ? mine.reduce((a, b) => ((b.seq ?? -1) > (a.seq ?? -1) ? b : a)) : mine[0];
    const at = f && sub[f.sub_id] ? ` at <b>${esc(sub[f.sub_id].text)}</b> (line ${esc(sub[f.sub_id].line)})` : "";
    const label = `⊘ trace ends here — warp ${spin ? "spinning" : "stuck"}${at}`;
    return `<tr class="dlband"><td colspan="${ncols}"><span class="slabel">${label}</span></td></tr>`;
  }

  // The diff overlay as lookups keyed by dkey(tid, sub, iter) and the firing's occurrence; tid = warp*32 + lane.
  // An entry from an older diff carries no occurrence ("*"), so it marks every occurrence of its (sub, iter, lane):
  // honest over-marking, never a silent miss. The split rows and the cell classes both read these, through at().
  function overlayMaps(ov) {
    const div = new Map(), first = new Set(), absent = new Set();
    const unm = new Set(ov.unmatched_subs);
    const ok = (c) => dkey(c.tid, c.sub, c.iter) + ":" + (c.occ == null ? "*" : c.occ);
    ov.diverged.forEach(c => div.set(ok(c), c));   // the entry: c.b, and c.b_type when it differs
    ov.absent.forEach(c => absent.add(ok(c)));
    ov.first.forEach(c => first.add(ok(c)));
    return { div, first, absent, unm };
  }
  // A firing's entry in one of overlayMaps' lookups: its own occurrence's, else an occurrence-less one.
  const at = (m, key, occ) => {
    const own = key + ":" + (occ || 0), any = key + ":*";
    return m instanceof Map ? (m.has(own) ? m.get(own) : m.get(any)) : (m.has(own) || m.has(any));
  };

  // Mark the actual-row cells of `root` against the overlay: diverged (B's value in data-bval), first
  // divergence, absent in B, or a changed sub-expression (never compared).
  function applyDiffOverlay(root, ov, warp, sub) {
    const { div, first, absent, unm } = ov;
    root.querySelectorAll("td[data-sub]:not([data-ref])").forEach(td => {
      const id = +td.dataset.sub, iter = +td.dataset.iter, lane = +td.dataset.lane, occ = +(td.dataset.occ || 0);
      const key = dkey(warp * 32 + lane, id, iter);
      if (unm.has(id)) { td.classList.add("dvchg"); return; }
      const e = at(div, key, occ);
      if (e) {
        td.classList.add("dv");
        const kind = valKind(sub[id] && sub[id].dtype), a = rawOf(td);
        if (a === undefined) td.dataset.bval = fmt(e.b, kind);
        else {
          const [fa, fb] = fmtApart(a, e.b, kind);
          td.dataset.bval = fb;
          if (fa !== td.dataset.v) td.dataset.aval = fa;
          if (sameNum(a, e.b)) td.dataset.same = "1";
          const dt = deltaText(a, coerceNum(e.b));
          if (dt) td.dataset.delta = dt;
          tailLine(td, fa, fb);
          const twin = td.parentNode && td.parentNode.previousElementSibling;
          const rc = twin && twin.classList.contains("refrow")
            && twin.querySelector(`td[data-ref][data-sub="${id}"][data-iter="${iter}"][data-lane="${lane}"]`
                                  + (occ ? `[data-occ="${occ}"]` : ":not([data-occ])"));
          if (rc) tailLine(rc, fb, fa);
        }
        if (e.b_type != null) td.dataset.btype = e.b_type;
        if (at(first, key, occ)) td.classList.add("dvfirst");
      } else if (at(absent, key, occ)) {
        td.classList.add("dvabsent");
      }
    });
    root.querySelectorAll("tr.winst:not(.refrow)").forEach(tr => {
      const c = tr.querySelector("td[data-sub]");
      if (c && unm.has(+c.dataset.sub)) tr.classList.add("dvrow-chg");
    });
  }

  // The reference row of a diverging instance, or null. A sub never compared has none; a lane with no
  // counterpart in B is a hole, never A's number; an equal lane is A's value.
  function refTwin(inst, lanes, ov, warp) {
    if (ov.unm.has(inst.sub_id)) return null;
    const m = new Map();
    let differs = false;
    for (const l of lanes) {
      if (!inst.lanes.has(l)) continue;
      const k = dkey(warp * 32 + l, inst.sub_id, inst.iter), e = at(ov.div, k, inst.occ);
      if (at(ov.absent, k, inst.occ)) { differs = true; continue; }
      if (e) { m.set(l, e.b); differs = true; }
      else m.set(l, inst.lanes.get(l));
    }
    return differs ? m : null;
  }

  // One instance's rows: in split mode its reference twin first (top to bottom reads "expected, got"), on one
  // colour scale with the actual row, or the same heat would paint different numbers.
  // t: {sub, lanes, warp, split (overlayMaps or null), partMap, grouped, showVal, paged}.
  function instRowsHtml(inst, t) {
    const s = t.sub[inst.sub_id];
    const refLanes = t.split ? refTwin(inst, t.lanes, t.split, t.warp) : null;
    const nums = [...inst.lanes.values()].filter(isNum)
      .concat(refLanes ? [...refLanes.values()].filter(isNum) : []);
    const lo = Math.min(...nums), hi = Math.max(...nums), span = (hi - lo) || 1;
    const pi = t.partMap ? t.partMap(inst.sub_id) : null;      // parts idx for cross-pane link
    const isF = valKind(s.dtype);
    const probe = s.probe
      ? `<span class="pmark" title="${esc(probeTitle(s))}">&#9702;</span>`
      : "";
    const { lbl, srcTxt } = rowLabel(s);
    const lbl2 = s.alias && s.temp ? `<span class="temp2">${esc(s.temp)}</span>` : "";
    const srct = (srcTxt && srcTxt !== lbl) ? `<span class="srctext">${esc(srcTxt)}</span>` : "";
    const occt = inst.occTag
      ? `<span class="xn occn" title="occurrence ${inst.occTag} — this sub-expression fired more than once at iteration ${esc(inst.iter)}">#${inst.occTag}</span>`
      : "";
    const wavet = (inst.waves && inst.waves.size > 1)
      ? `<span class="xn wvn" title="${inst.waves.size} divergent waves in one execution; one firing per lane.">${inst.waves.size} waves</span>`
      : "";
    const rowTip = esc(lbl + (srcTxt && srcTxt !== lbl ? "  " + srcTxt : ""));
    const rowHdr = (chip) => `<td class="rowhdr" title="${rowTip}">${probe}`
      + `<span class="temp">${esc(lbl)}</span>${lbl2}${chip}`
      + occt + wavet
      + (!t.grouped && inst.count > 1 ? `<span class="xn">&times;${inst.count}</span>` : "")
      + srct + `</td>`;
    let h = "";
    if (refLanes)
      h += `<tr class="winst refrow${s.probe ? " probe" : ""}" data-line="${esc(s.line)}">`
        + rowHdr(`<span class="xn abchip bchip" title="Side B of the diff" data-tip="help">${esc(t.names.b)}</span>`)
        + cellsHtml(refLanes, inst, t.lanes, lo, hi, span, isF, t.showVal, true, t.gone)
        + `</tr>`;
    // A paged row is painted again on scroll: data-pin-key lets a pin find the new element.
    const pk = t.paged ? ` data-pin-key="${esc(instKey(inst))}"` : "";
    h += `<tr class="winst${s.probe ? " probe" : ""}" data-line="${esc(s.line)}"${pi != null ? ` data-part="${pi}"` : ""}${pk}>`
      + rowHdr(refLanes ? `<span class="xn abchip achip" title="Side A of the diff" data-tip="help">${esc(t.names.a)}</span>` : "")
      + cellsHtml(inst.lanes, inst, t.lanes, lo, hi, span, isF, t.showVal, false, t.gone)
      + `</tr>`;
    return h;
  }
  const instKey = (inst) => inst.sub_id + ":" + inst.iter + ":" + inst.occ;

  // A block trace's diff carries both of its captures (docs/INLINE_SASS.md §15), so the pane can show the diff or either
  // side alone without capturing again: [side, button label, its tip].
  const SIDE_VIEWS = [
    ["diff", "diff", "Your SASS's values, with the else reference's row above each row whose lanes differ"],
    ["sass", "your SASS", "The values of the build with your __sass__ blocks, alone; lanes that differ are outlined"],
    ["ref", "else", "Values from the build that runs each block's else alone; lanes that differ are outlined"],
  ];
  const SIDE_META = { sass: "your SASS side alone · ", ref: "the else side alone · " };
  // The diff's two rows, named: a block trace's by the switch's words, any other diff's as A and B always were.
  // A and B are the sides as the cell card and the legend name them in a sentence.
  const PAIR_NAMES = { plain: { b: "[reference]", a: "[actual]", A: "A", B: "B" },
                       sides: { b: "else", a: "your SASS", A: "your SASS", B: "the else" } };
  const SIDE_WORD = { sass: "the else", ref: "your SASS" };   // the other side, as a mark's tip names it
  // Only a block trace's own diff (A its SASS build, B its else build): a compare of two captures of one side is not.
  function sidedDiff(td) {
    return !!(td && td.a_trace && td.b_trace && Array.isArray(td.a_trace.records) && Array.isArray(td.b_trace.records)
              && (td.a_trace.block_trace || {}).side === "sass" && (td.b_trace.block_trace || {}).side === "ref");
  }
  // A firing's key: a point that fires more than once in one iteration is told apart by its occurrence, as the diff
  // pairs it (tid, sub, iter, occ).
  const fkey = (a, b, sub, iter, occ) => a + ":" + b + ":" + sub + ":" + iter + ":" + (occ || 0);
  // The lanes that differ, for one side shown alone: fkey(warp, lane, sub, iter, occ) in the shown side's sub ids ->
  // {other: the other side's value} or {absent: true}, `first` on each thread's first divergence (as the diff marks
  // it); null when none differ.
  function sideMarks(td, side) {
    const ov = td.overlay || {};
    const shown = side === "ref" ? td.b_trace : td.a_trace;
    const at = new Map();                   // tid -> [warp, lane], as the shown side recorded it
    for (const r of shown.records) if (r && r.tid != null && !at.has(r.tid)) at.set(r.tid, [r.warp, r.lane]);
    const firsts = new Set((ov.first || []).map(c => fkey(c.tid, "", c.sub, c.iter, c.occ)));
    const out = new Map();
    const put = (c, sub, m, aSub) => {
      const w = at.get(c.tid);
      if (!w) return;
      if (aSub != null && firsts.has(fkey(c.tid, "", aSub, c.iter, c.occ))) m.first = true;
      out.set(fkey(w[0], w[1], sub, c.iter, c.occ), m);
    };
    if (side === "sass") {
      for (const c of ov.diverged || []) put(c, c.sub, { other: coerceNum(c.b) }, c.sub);
      for (const c of ov.absent || []) put(c, c.sub, { absent: true }, c.sub);
    } else {
      const aToB = new Map(((td.subexpr_map || {}).matched || []).map(([a, b]) => [a, b]));
      // A's value of each firing, its occurrence counted in record order as the diff counts it
      const aVal = new Map(), seen = new Map();
      for (const r of td.a_trace.records) {
        const k = r.tid + ":" + r.sub_id + ":" + r.iter, occ = seen.get(k) || 0;
        seen.set(k, occ + 1);
        aVal.set(k + ":" + occ, coerceNum(r.value));
      }
      for (const c of ov.diverged || [])
        if (aToB.has(c.sub))
          put(c, aToB.get(c.sub), { other: aVal.get(c.tid + ":" + c.sub + ":" + c.iter + ":" + (c.occ || 0)) }, c.sub);
      for (const c of ov.b_absent || []) put(c, c.sub, { absent: true }, null);
    }
    // the sub-expressions the diff never compared (edited between the sides), in the shown side's ids
    const sm = td.subexpr_map || {};
    const unm = new Set(side === "ref" ? sm.unmatched_b || [] : ov.unmatched_subs || []);
    return out.size || unm.size ? { cells: out, unm } : null;
  }
  // Outline the cells sideMarks found; each keeps the other side's value for its card.
  function applySideMarks(root, marks, warp, sub, side) {
    root.querySelectorAll("td[data-sub]").forEach(td => {
      if (marks.unm.has(+td.dataset.sub)) { td.classList.add("dvchg"); return; }
      const m = marks.cells.get(fkey(warp, td.dataset.lane, td.dataset.sub, td.dataset.iter, td.dataset.occ));
      if (!m) return;
      td.classList.add("dvside", m.absent ? "dvabsent" : "dv");
      if (m.first) td.classList.add("dvfirst");
      td.dataset.otherSide = SIDE_WORD[side];
      if (m.absent) return;
      const kind = valKind(sub[+td.dataset.sub] && sub[+td.dataset.sub].dtype), a = rawOf(td);
      if (a === undefined) { td.dataset.other = fmt(m.other, kind); return; }
      // the card prints both to the digits that tell them apart, and the cell this side's own
      const [fa, fb] = fmtApart(a, m.other, kind);
      td.dataset.other = fb;
      if (fa !== td.dataset.v) td.dataset.aval = fa;
      const dt = deltaText(a, m.other);
      if (dt) td.dataset.delta = dt;
      tailLine(td, fa, fb);
    });
  }

  // The capture line. `captured` is the pre-collapse device count; records[] is what this file carries.
  function metaText(data, tdiff, nWarps) {
    const cap = data.captured != null ? data.captured : data.records.length;
    // a wide value (a float4) is one value of several captured slots
    const vals = data.values != null ? data.values : cap;
    const dcap = data.device_cap || {};
    return (tdiff ? "diff of two captures · " : "")
      + `${data.arch} · ${nWarps} warp${nWarps > 1 ? "s" : ""}`
      + ` · ${cap} captured`
      // A saturated total is a floor the true count may equal.
      + (data.overflow ? ` of ${data.total_saturated ? "at least " : ""}${data.total} fired` : "")
      + (vals !== cap ? ` (${vals} values)` : "")
      + (dcap.truncated ? ` · device cap dropped ${dcap.saturated ? "at least " : ""}${dcap.suppressed} warp firings` : "")
      + (vals !== data.records.length ? ` · ${data.records.length} rendered` : "");
  }

  function legendHtml(data, tdiff, side) {
    const hasProbes = (data.subexprs || []).some(s => s && s.probe);
    const blockLegend = data.block_trace
      ? `<span class="lg"><span class="pmark">&#9702;</span>every row of a block trace is a probe: `
        + `a <code>__trace__</code> point, or one <code>__sass__</code> block's `
        + `<code>in</code>/<code>out</code> binder — a block has no artifact part</span>`
      : "";
    // a call that says why it has no record (trace.calls_not_recorded) has no row, so a fold names it
    const calls = (data.subexprs || []).filter(s => s && s.not_recorded)
      .sort((a, b) => a.line - b.line || (a.col || 0) - (b.col || 0) || a.id - b.id);
    const callsFold = calls.length
      ? `<details class="lg-fold wv-calls"><summary>calls not recorded (${calls.length})</summary><div class="lg-body">`
        + calls.map(s => `<span class="lg">line ${esc(String(s.line))}: <code>${esc(s.text)}</code> is not recorded: `
          + `${esc(s.not_recorded)}</span>`).join("") + `</div></details>`
      : "";
    return `<details class="lg-fold wv-legend"><summary>legend</summary><div class="lg-body">`
      + `<span class="lg">rows = sub-expression instances (one per iteration when looped) · columns = lanes of the warp</span>`
      + (blockLegend || (hasProbes ? `<span class="lg"><span class="pmark">&#9702;</span>probe — instrument-only (condition operand / incr), captured every evaluation; no artifact part</span>` : ""))
      + `<span class="lg"><i class="sw grad"></i>row min &rarr; max</span>`
      + `<span class="lg"><i class="sw swmax"></i>row max</span>`
      + `<span class="lg"><i class="sw swmin"></i>row min</span>`
      + `<span class="lg"><i class="sw swuni"></i>uniform row</span>`
      + `<span class="lg"><i class="sw swoff"></i>inactive lane (divergence)</span>`
      + ((data.exited || []).length ? `<span class="lg"><i class="sw swexit"></i>exited lane (an EXIT in a __sass__ block; nothing after it ran)</span>` : "")
      + `<span class="lg"><i class="sw swbad"></i>NaN / &plusmn;&infin;</span>`
      + (tdiff ? diffLegendHtml(sidedDiff(tdiff) ? PAIR_NAMES.sides : PAIR_NAMES.plain) : "")
      + (side ? `<span class="lg dvsep">|</span><span class="lg"><i class="sw swdv"></i>differs from ${SIDE_WORD[side]}</span>`
        + `<span class="lg"><i class="sw swdvf"></i>first difference (per thread)</span>` : "")
      + `</div></details>` + callsFold
      + (data.deadlock ? (data.hang && data.hang.verdict === "livelock"
          ? `<span class="lg dlnote">⊘ livelock — the warp was still spinning when the watchdog read the trace; it ends at the last record written</span>`
          : `<span class="lg dlnote">⊘ deadlock — the trace stops where the warp got stuck</span>`) : "");
  }

  function diffLegendHtml(names) {
    return `<span class="lg dvsep">|</span>`
      + `<span class="lg"><span class="xn abchip bchip">${esc(names.b)}</span>/<span class="xn abchip achip">${esc(names.a)}</span>`
      + ` a diverging row, drawn twice on one colour scale (the <b>ref/actual rows</b> box)</span>`
      + `<span class="lg"><i class="sw swdv"></i>diverges vs ${esc(names.B)}</span>`
      + `<span class="lg"><i class="sw swdvf"></i>first divergence (per thread)</span>`
      + `<span class="lg"><i class="sw swdvchg"></i>sub-expr changed (not compared)</span>`
      + `<span class="lg"><i class="sw swdvabs"></i>no counterpart in ${esc(names.B)}</span>`;
  }

  // A set-aside cell's tip, by the diff's `why`.
  const EXIT_WHY = {
    past: "this lane ran nothing after it, so the reference's value here is not compared",
    unplaced: "the capture did not keep the entry on which this lane EXITed, so this value cannot be placed before "
      + "or after the EXIT and is not compared (keep more loop iterations to place it)",
    firing: "the two sides kept this value from different firings, so it is not compared",
  };
  // The banner's word on lanes that EXITed in a __sass__ block: they are set aside past their EXIT, not compared.
  function exitedNote(s, an, bn) {
    const ex = s.exited || {};
    const one = (n, who) => n ? `${esc(n)} lane${n > 1 ? "s" : ""} exited in ${esc(who)}` : "";
    const said = [one(ex.a || 0, an), one(ex.b || 0, bn)].filter(Boolean);
    const m = s.exit_moved || 0;
    return (said.length ? ` · ${said.join(", ")}` + (s.after_exit ? ", not compared past the EXIT" : "") : "")
      + (m ? ` · ${esc(m)} lane${m > 1 ? "s" : ""} exited differently in A and B` : "");
  }

  // The diff banner's verdict: {cls, html}. Captures of different inputs are no comparison: the banner names
  // the inputs and never says "identical". A `.db-jump` button in the HTML jumps to the first divergence.
  function bannerView(td, sub) {
    const s = td.summary, a = td.a_meta, b = td.b_meta, gf = s.first_diff;
    // A block trace diffs one kernel against itself, so name the sides.
    const sideName = (t, meta) => {
      const side = t && t.block_trace && t.block_trace.side;
      return side === "sass" ? "your SASS"
           : side === "ref" ? "the else reference"
           : (meta && meta.kernel) || "?";
    };
    const an = sideName(td.a_trace, a), bn = sideName(td.b_trace, b);
    const inputs = s.inputs || {};
    if (inputs.same === false)
      return { cls: "diffbanner warn", html: `<b>&#8856; inputs differ</b> — `
        + `${esc(inputs.note || "the two captures ran on different inputs")}: no verdict`
        + (s.values_identical
          ? ` — ${esc(s.n_compared)} records compared, all bitwise-equal over different inputs`
          : ` — the records differ as well, which the inputs alone may explain`
            + (gf ? ` <button class="db-jump">first divergence &rarr;</button>` : ""))
        + ` &nbsp;<span class="dbmeta">A ${esc(an)} &nbsp;vs&nbsp; B ${esc(bn)}</span>` };
    // records that pair but were all set aside (one trace from before value typing) or none that pair: no verdict
    if (s.n_compared === 0 && !s.exit_moved)
      return { cls: "diffbanner warn", html: (s.n_paired && s.verdict && s.verdict.text
          ? `<b>nothing compared</b> — ${esc(String(s.verdict.text).replace(/^not compared: /, ""))}`
          : s.n_paired
          ? `<b>nothing compared</b> — ${esc(s.n_paired)} records pair up, but each holds one raw word in one trace and `
            + `typed values in the other, because one trace comes from an older version: trace that one again`
          : `<b>nothing paired</b> — no record of one trace has a partner in the other, so no value was compared`)
        + `: no verdict &nbsp;<span class="dbmeta">A ${esc(an)} &nbsp;vs&nbsp; B ${esc(bn)}</span>` };
    // values that paired were all equal but some did not pair (lines moved): the one verdict says so, and no
    // divergence banner stands for it (trace.trace_verdict; a diff stored before it keeps its old banner)
    const v = s.verdict;
    if (v && v.outcome === "not_compared" && v.reason === "partly_paired")
      return { cls: "diffbanner warn", html: `<b>not compared</b> — ${esc(String(v.text).replace(/^not compared: /, ""))}`
        + `: no verdict &nbsp;<span class="dbmeta">A ${esc(an)} &nbsp;vs&nbsp; B ${esc(bn)}</span>` };
    if (s.identical) {
      const lost = s.complete === false
        ? ["a", "b"].flatMap(k => ((s.partial || {})[k] || []).map(w => k.toUpperCase() + ": " + w))
        : [];
      return { cls: "diffbanner ok",
               html: `<b>&#10004; identical</b>` + (lost.length ? " over the captured records only" : "")
        + ` — ${esc(s.threads_compared)} threads, ${esc(s.n_compared)} `
        + `records compared, all bitwise-equal` + exitedNote(s, an, bn)
        + (lost.length ? ` <span class="badge warn" title="${esc(lost.join("\n"))}">partial capture</span>` : "")
        + ` &nbsp;<span class="dbmeta">A ${esc(an)} &nbsp;vs&nbsp; B ${esc(bn)}</span>` };
    }
    const chg = s.subexprs.unmatched_a;   // A-side edited subs (the amber rows shown)
    const [av, bv] = gf ? fmtApart(gf.a_value, gf.b_value, valKind(sub[gf.sub_id] && sub[gf.sub_id].dtype)) : [];
    // a divergence of type alone (1.0 as f32 against 1.0 as f64) names both types; otherwise none
    const typeTag = (t) => (gf && gf.a_type != null && gf.b_type != null && gf.a_type !== gf.b_type
      ? ` [${esc(t)}]` : "");
    return { cls: "diffbanner bad", html:
      `<span class="dbttl">first divergence</span>`
      + (gf
        ? ` thread <b>${esc(gf.tid)}</b> &middot; line <b>${esc(gf.line)}</b> <code>${esc(gf.text)}</code>`
          + ` &mdash; A=<b class="av">${esc(av)}</b>` + typeTag(gf.a_type)
          + ` B=<b class="bv">${esc(bv)}</b>` + typeTag(gf.b_type)
          + ` <button class="db-jump">jump &rarr;</button>`
        : ` none on matched sub-expressions (differences are structural)`)
      + `<span class="dbmeta">${esc(s.threads_diverged)}/${esc(s.threads_compared)} threads diverge` + exitedNote(s, an, bn)
        + (chg ? ` &middot; ${esc(chg)} sub-expr changed` : "")
        + ` &middot; A ${esc(an)} vs B ${esc(bn)}</span>` };
  }

  // The card for one cell, from what the cell carries (its data-* and diff classes) and its sub-expression.
  function cellTipHtml(td, s, names) {
    const iter = td.dataset.iter, nm = names || PAIR_NAMES.plain;
    const head = `<b>lane ${esc(td.dataset.lane)}</b> · ${esc(rowLabel(s).lbl || "?")}`
      + (td.dataset.ref ? ` <span class="itx">${esc(nm.b)}</span>` : "")
      + (s.alias && s.temp ? ` <span class="itx">${esc(s.temp)}</span>` : "")
      + (s.dtype != null ? ` · ${esc(s.dtype)}` : "")
      + (s.probe ? ` · <span class="itx">&#9702; probe (${esc(s.probe)})</span>` : "")
      + (iter !== "0" ? ` <span class="itx">iter ${esc(iter)}</span>` : "");
    const where = `<br><span class="srctext">${esc(s.text)}</span> <span class="ln">line ${esc(s.line)}</span>`;
    let dn = "";
    if (td.classList.contains("dvside"))
      dn = `<br><span class="dvtip">&#9673; ` + (td.classList.contains("dvabsent")
        ? `no counterpart in ${esc(td.dataset.otherSide)}`
        : `differs: ` + (td.dataset.aval ? `this side has <b>${esc(td.dataset.aval)}</b>, ` : "")
          + `${esc(td.dataset.otherSide)} has <b>${esc(td.dataset.other)}</b>`
          + (td.dataset.delta ? ` (this minus that: ${esc(td.dataset.delta)})` : ""))
        + (td.classList.contains("dvfirst") ? ` &middot; <b>FIRST for this thread</b>` : "") + `</span>`;
    else if (td.classList.contains("dv"))
      dn = `<br><span class="dvtip">&#9673; diverges &mdash; `
        // A again at B's digits when the cell's own four decimals print the two alike
        + (td.dataset.aval ? `${esc(nm.A)} = <b>${esc(td.dataset.aval)}</b>, ` : "")
        + `${esc(nm.B)} = <b>${esc(td.dataset.bval)}</b>`
        + (td.dataset.delta ? ` (${esc(nm.A)} &minus; ${esc(nm.B)} = ${esc(td.dataset.delta)})` : "")
        + (td.dataset.btype ? ` recorded as ${esc(td.dataset.btype)}` : "")
        + (td.dataset.same && td.dataset.btype ? " (the same number, another type)" : "")
        + (td.classList.contains("dvfirst") ? ` &middot; <b>FIRST for this thread</b>` : "") + `</span>`;
    else if (td.classList.contains("dvabsent"))
      dn = `<br><span class="dvtip">&#9680; no counterpart in ${esc(nm.B)} (elided / only in ${esc(nm.A)})</span>`;
    else if (td.classList.contains("dvchg"))
      dn = `<br><span class="dvtip">~ sub-expression changed vs ${esc(nm.B)} (not compared)</span>`;
    else if (td.classList.contains("held"))
      dn = `<br><span class="dvtip">&#9167; not compared: ${EXIT_WHY.firing}</span>`;
    return (td.classList.contains("exited")
      ? `${head} — <b class="offtx">exited</b> at the EXIT on line ${esc(td.dataset.exitLine)} in __sass__ block `
        + `${esc(td.dataset.exitBlock)}: ` + (EXIT_WHY[td.dataset.exitWhy] || EXIT_WHY.past) + where
      : td.classList.contains("off")
      ? `${head} — <b class="offtx">inactive</b> (divergence)` + where
      : `${head} = <b>${esc((td.dataset.ref && td.dataset.full) || td.dataset.v)}</b>`
        + (td.dataset.ext ? ` <span class="exttx">(${td.dataset.ext})</span>` : "") + where) + dn;
  }

  // The cell card on the grid: one delegated listener set, since a large trace renders thousands of
  // cells per warp switch. It shows once the tooltip latch applies (200 ms cold, at once while warm).
  // A press closes the card, and the pressed cell opens none until the pointer moves on.
  // subOf(id) is the cell's sub-expression.
  function cellCard(gridEl, given, subOf, namesOf) {
    let tooltip = given;
    if (!tooltip) {
      tooltip = document.createElement("div");
      tooltip.className = "tooltip"; tooltip.style.display = "none";
      document.body.appendChild(tooltip);
    }
    let tipAt = null, wired = false;
    const latch = window.KTooltips && KTooltips.latch
      ? KTooltips.latch((td) => {
          if (td && td.isConnected) { tooltip.style.display = ""; place(); }
          else tooltip.style.display = "none";
        }, 0, { card: () => tooltip, follows: true })     // in "fade" it fades as a title's tip does
      : null;
    // beside the pointer and inside the window (tooltips.js "inside the window")
    function place() {
      if (!tipAt) return;
      if (window.KTooltips && KTooltips.fit) { KTooltips.fit(tooltip, { x: tipAt[0], y: tipAt[1] }); return; }
      tooltip.style.left = (tipAt[0] + 14) + "px"; tooltip.style.top = (tipAt[1] + 16) + "px";
    }
    function wire() {
      if (wired) return;
      wired = true;
      let pressedTd = null;
      gridEl.addEventListener("mousedown", e => {
        pressedTd = e.target.closest ? e.target.closest("td.cell") : null;
        if (latch) latch.now();
        tooltip.style.display = "none";
      });
      gridEl.addEventListener("mousemove", e => {
        const td = e.target.closest && e.target.closest("td.cell");
        if (!td || !gridEl.contains(td)) { pressedTd = null; if (latch) latch.set(null); return; }
        if (td === pressedTd) return;
        pressedTd = null;
        tooltip.innerHTML = cellTipHtml(td, subOf(td.dataset.sub), namesOf ? namesOf() : null);
        tipAt = [e.clientX, e.clientY];
        if (!latch) { tooltip.style.display = ""; place(); return; }
        latch.set(td);                  // the cell is the card's key
        if (latch.value === td) place();
      });
      gridEl.addEventListener("mouseout", e => {
        const td = e.target.closest && e.target.closest("td.cell");
        if (td && !(e.relatedTarget && td.contains(e.relatedTarget))) {
          if (latch) latch.set(null);
          tooltip.style.display = "none";
        }
      });
    }
    return {
      wire,
      // Close at once: the cells it was keyed by are going.
      close() { if (latch) latch.now(); },
      dispose() { latch?.now(); if (!given) tooltip.remove(); },
    };
  }

  // TIMING-1: a big trace is painted by pages near the scrollport; every other page is one spacer row of its
  // height, so the scrollbar still measures the whole table. One warp of a large capture was ~17k rows and a
  // minute's freeze.
  const PAGE = 64;           // rows per page
  const FULL_MAX = 400;      // tables this short are painted whole
  const BUSY_MIN = 100000;   // records: build after a "building" line paints
  const ROW_GUESS = 28;      // px per row until a painted page is measured
  // The row header gives back width first; what still does not fit scrolls behind clickable edge fades.
  const HDR_MAX = 290, HDR_MIN = 160;

  // A page's rows, and the spacer an unpainted page stands as: its measured height, else rows x row guess.
  const pageRows = (V, k) => Math.min(V.items.length, (k + 1) * PAGE) - k * PAGE;
  const padH = (V, k) => V.pageH[k] || pageRows(V, k) * V.rowPx;
  const padRow = (V, k) => `<tr class="wv-pad" aria-hidden="true"><td colspan="${V.ncols}" `
    + `style="height:${padH(V, k)}px;padding:0;border:0;background:none"></td></tr>`;

  function create(opts) {
    opts = opts || {};
    const gridEl = opts.gridEl;
    if (!gridEl) throw new Error("Waveform.create: missing gridEl");
    let disposed = false;
    const observers = [];
    const observe = (fn) => { const ro = new ResizeObserver(fn); observers.push(ro); ro.observe(gridEl); };

    // The capture: trace, diff, sub-expressions by id, the warp and lanes shown, the part map.
    let DATA = null, SUB = {}, WARP = 0, SEL = null, TDIFF = null, partMap = null;
    // SIDES: the block trace's diff while one is given (its side switch shows); viewMap: partMap for the side shown;
    // SIDEMARKS: the lanes that differ, marked on a side shown alone (sideMarks).
    let SIDES = null, BTOA = null, SIDEMARKS = null;
    const viewMap = (id) => (BTOA ? (BTOA.has(id) ? partMap(BTOA.get(id)) : null) : partMap(id));
    const pairNames = () => (SIDES ? PAIR_NAMES.sides : PAIR_NAMES.plain);
    // What setData was last given: an identical re-set only refits, keeping the reader's place.
    let sourceTrace = null, sourceDiff = null, sourceLinks = [];
    // The built table (build()), or null; PENDING: data arrived while the grid was hidden (TIMING-2).
    let VIEW = null, PENDING = false, buildTok = 0, building = false, scrollRaf = 0, HIT = null;
    let byPart = new Map();               // partIdx -> [<tr.winst>...] (cross-pane index)
    const card = cellCard(gridEl, opts.tooltip, (id) => SUB[id], () => pairNames());

    let warpSel = null, lanesInput = null, splitBox = null, splitCtl = null, sideCtl = null;
    let colInputs = [];                   // [[input, setting id]] of the column width bounds
    const colUnsubs = [];
    let SPLIT = splitPref();
    // A block trace's diff holds both captures: the diff (A's values, the reference's beside each differing row),
    // or one side alone. A new diff opens on the diff.
    let SIDE = "diff";
    if (opts.controlsEl) {
      opts.controlsEl.innerHTML =
        `<span class="ctl wv-sides" role="group" aria-label="which side of the block trace is shown" style="display:none">`
        + SIDE_VIEWS.map(([k, label, tip]) => `<button type="button" class="wv-side" data-side="${k}" aria-pressed="${k === SIDE}"`
          + ` title="${esc(tip)}" data-tip="help" data-not-setting="which side of this block trace is shown">${label}</button>`).join("")
        + `</span>` +
        `<label class="ctl" title="The captured warp these rows show" data-tip="help">warp <select class="wv-warp" aria-label="captured warp to show" data-not-setting="which captured warp is shown"></select></label>` +
        `<label class="ctl" title="Show lanes: 0-7,16 or 24-31; empty shows all." data-tip="help">lanes <input class="ivl wv-lanes" placeholder="all, or 0-7,16" aria-label="lanes to show" data-not-setting="a filter on the lanes shown"></label>` +
        `<label class="ctl wv-cols" title="Narrowest and widest lane column in px. Hover a cut value to read it." data-tip="help">width ` +
        `<input type="number" class="ivl wv-colmin" min="0" max="400" step="1" placeholder="auto" aria-label="narrowest lane column in px" data-setting="trace.colMin">` +
        `&ndash;<input type="number" class="ivl wv-colmax" min="0" max="400" step="1" placeholder="no limit" aria-label="widest lane column in px" data-setting="trace.colMax"></label>` +
        `<label class="ctl wv-splitctl" style="display:none" title="Split a row whose lanes differ: reference above, actual below" data-tip="help">` +
        `<input type="checkbox" class="wv-split" data-setting="${SPLIT_SETTING}"> ref/actual rows</label>`;
      warpSel = opts.controlsEl.querySelector(".wv-warp");
      lanesInput = opts.controlsEl.querySelector(".wv-lanes");
      splitBox = opts.controlsEl.querySelector(".wv-split");
      splitCtl = opts.controlsEl.querySelector(".wv-splitctl");
      sideCtl = opts.controlsEl.querySelector(".wv-sides");
      sideCtl.querySelectorAll("button.wv-side").forEach(b => { b.onclick = () => showSide(b.dataset.side); });
      splitBox.checked = SPLIT;
      warpSel.onchange = () => { WARP = +warpSel.value; render(); };
      lanesInput.oninput = () => { readLanes(); render(); };
      colInputs = [[opts.controlsEl.querySelector(".wv-colmin"), "trace.colMin"],
                   [opts.controlsEl.querySelector(".wv-colmax"), "trace.colMax"]];
      colInputs.forEach(([el, id]) => {
        el.onchange = () => {
          // text that is not a number reads as an empty value, so validity, not the value, refuses it
          if (!el.checkValidity()) { el.reportValidity(); return; }
          if (typeof KSettings !== "undefined") KSettings.set(id, el.value.trim() ? Math.round(+el.value) : 0);
          showCols();
        };
        // a change made anywhere else (the Settings dialog, an agent) redraws this grid
        if (typeof KSettings !== "undefined" && KSettings.on) colUnsubs.push(KSettings.on(id, colsApply));
      });
      showCols();
      splitBox.onchange = () => {
        SPLIT = splitBox.checked; setSplitPref(SPLIT); render();
        if (window.KSettings && KSettings.paneChanged) KSettings.paneChanged(SPLIT_SETTING);
      };
      SPLIT_APPLIERS.add(splitApply);
    }
    // The lane columns' bounds in px (trace.colMin, trace.colMax; 0 is automatic): the lane-count rule's width is
    // the automatic narrowest, and a widest below the narrowest pulls the narrowest down to it.
    function colPx(id) {
      try { return typeof KSettings !== "undefined" ? Math.max(0, Math.round(+KSettings.get(id) || 0)) : 0; }
      catch (e) { return 0; }               // a page without the setting (a stub): automatic
    }
    function colWidths(auto) {
      const max = colPx("trace.colMax"), min = colPx("trace.colMin") || auto;
      return { min: max ? Math.min(min, max) : min, max };
    }
    // the boxes show the settings as stored, blank for automatic; a box being typed in keeps its text
    function showCols() {
      colInputs.forEach(([el, id]) => { if (document.activeElement !== el) el.value = colPx(id) || ""; });
    }
    function colsApply() {
      if (disposed) return;
      showCols();
      // a grid behind a hidden tab is rebuilt when it shows (TIMING-2), as setData does
      if (DATA && hidden()) { PENDING = true; dropTable(); return; }
      render();
    }
    // The settings table's change: the checkbox's own effect, with the box repainted.
    function splitApply(on) {
      if (disposed) return;
      SPLIT = !!on;
      if (splitBox) splitBox.checked = SPLIT;
      // a grid behind a hidden tab is rebuilt when it shows (TIMING-2), as setData does
      if (DATA && hidden()) { PENDING = true; dropTable(); return; }
      render();
    }

    // A list that names nothing shows every lane, as its title says.
    function readLanes() {
      const t = lanesInput.value.trim();
      SEL = parseIntervals(t);
      const bad = !!t && !(SEL && t.split(",").every(p => /^\s*\d+\s*(-\s*\d+\s*)?$/.test(p)));
      if (bad) SEL = null;
      lanesInput.classList.toggle("wv-bad", bad);
      if (bad) lanesInput.setAttribute("aria-invalid", "true"); else lanesInput.removeAttribute("aria-invalid");
      // an empty title would hide the label's help tip over the box, so a valid list has none
      if (bad) lanesInput.title = "not a lane list: use 0-7, 16 or 24-31 (every lane is shown)";
      else lanesInput.removeAttribute("title");
    }

    function setData(trace, tdiff, pmap) {
      if (disposed) return;
      const links = (trace?.subexprs || []).map(s => pmap ? pmap(s.id) : null);
      if (trace && trace === sourceTrace && tdiff === sourceDiff &&
          links.length === sourceLinks.length && links.every((p, i) => p === sourceLinks[i])) {
        partMap = pmap || null; show(); return;
      }
      if (tdiff !== sourceDiff) SIDE = "diff";
      sourceTrace = trace; sourceDiff = tdiff; sourceLinks = links;
      partMap = pmap || null;
      load(false);
    }

    // Show one side of a block trace's diff, or the diff, from the captures the diff already holds: no new capture.
    function showSide(side) {
      if (disposed || !SIDE_VIEWS.some(v => v[0] === side) || side === SIDE) return;
      SIDE = side;
      const top = gridEl.scrollTop, left = gridEl.scrollLeft;
      load(true);
      gridEl.scrollTop = top; gridEl.scrollLeft = left;
    }

    // DATA and TDIFF from what setData was given and the side shown. `keep`: the warp on screen stays.
    function load(keep) {
      let trace = sourceTrace, tdiff = sourceDiff;
      SIDES = sidedDiff(tdiff) ? tdiff : null;
      if (SIDES && SIDE !== "diff") { trace = SIDE === "ref" ? SIDES.b_trace : SIDES.a_trace; tdiff = null; }
      // Old traces carry the warp-wave ordinal in iter; a tdiff is skipped so its overlay keys keep matching.
      if (trace && !tdiff) { trace = structuredClone(trace); normalizeLaneIters(trace); }
      DATA = trace ? coerceTrace(trace) : null;
      TDIFF = tdiff ? coerceTdiff(tdiff) : null;
      // the else side's sub-expressions are the diff's B ids: each links as its matched A id does
      BTOA = SIDES && SIDE === "ref" ? new Map(((SIDES.subexpr_map || {}).matched || []).map(([a, b]) => [b, a])) : null;
      SIDEMARKS = SIDES && SIDE !== "diff" ? sideMarks(SIDES, SIDE) : null;
      paintSides();
      SUB = {};
      if (opts.controlsEl) opts.controlsEl.hidden = !DATA;
      if (!DATA) {
        PENDING = false;
        dropTable();
        if (opts.metaEl) opts.metaEl.textContent = "";
        if (opts.infoEl) opts.infoEl.innerHTML = "";
        return;
      }
      DATA.subexprs.forEach(s => SUB[s.id] = s);
      const warps = [...new Set(DATA.records.map(r => r.warp))].sort((a, b) => a - b);
      showControls(warps, keep);
      if (opts.metaEl) opts.metaEl.textContent = (SIDES && SIDE !== "diff" ? SIDE_META[SIDE] : "")
        + metaText(DATA, TDIFF, warps.length);
      if (opts.dlBadgeEl) {
        const dl = opts.dlBadgeEl;
        if (DATA.deadlock) { dl.style.display = ""; dl.className = "badge bad"; dl.textContent = DATA.hang && DATA.hang.verdict === "livelock" ? "LIVELOCK" : "DEADLOCK"; }
        else dl.style.display = "none";
      }
      if (opts.infoEl) opts.infoEl.innerHTML = legendHtml(DATA, TDIFF, SIDEMARKS ? SIDE : null);
      // TIMING-2: built when the grid is on screen; a big trace built behind a hidden tab was 600k nodes.
      if (hidden()) { PENDING = true; dropTable(); return; }
      render();
    }

    // The side switch: shown only for a block trace's diff, the side on screen pressed.
    function paintSides() {
      if (!sideCtl) return;
      sideCtl.style.display = SIDES ? "" : "none";
      sideCtl.querySelectorAll("button.wv-side").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.side === SIDE)));
    }

    // A new capture starts on its first warp, with the lane list read again; another side of the same capture
    // (`keep`) stays on the warp shown.
    function showControls(warps, keep) {
      if (warpSel) {
        warpSel.innerHTML = "";
        warps.forEach(w => { const o = document.createElement("option"); o.value = w; o.textContent = w; warpSel.appendChild(o); });
      }
      WARP = keep && warps.includes(WARP) ? WARP : warps.length ? warps[0] : 0;
      if (warpSel) warpSel.value = WARP;
      if (lanesInput) readLanes();
      // a block trace's side alone keeps the box's room, hidden, so the side switch beside it never moves
      if (splitCtl) {
        splitCtl.style.display = TDIFF || SIDES ? "" : "none";
        splitCtl.style.visibility = TDIFF ? "" : "hidden";
      }
    }

    // Forget the built table, and any build still on its way.
    function dropTable() {
      buildTok++; building = false; VIEW = null; byPart = new Map();
      card.close();
      gridEl.innerHTML = "";
      removeBanner();
      if (opts.titleEl) opts.titleEl.textContent = "";
      updateEdges();
    }

    function hidden() {
      return typeof gridEl.getClientRects === "function" && !gridEl.getClientRects().length;
    }

    function render() {
      if (!DATA) return;
      PENDING = false;
      const tok = ++buildTok;
      if (DATA.records.length >= BUSY_MIN && typeof requestAnimationFrame === "function") {
        building = true;
        card.close();
        VIEW = null; byPart = new Map();
        gridEl.innerHTML = `<div class="wave-note wv-busy" role="status">` +
          KElapsed.wait(`building the CUDA trace view (${DATA.records.length.toLocaleString()} records)…`, performance.now()) + '</div>';
        requestAnimationFrame(() => setTimeout(() => {
          if (tok !== buildTok) return;            // a newer build owns the grid
          building = false;
          if (DATA) build();
        }, 0));
        return;
      }
      building = false;
      build();
    }

    // A table already built is only fitted: rebuilding threw the reader's place away on every visit.
    function show() {
      if (disposed) return;
      if (!DATA || building) return;
      if (PENDING || !VIEW) { render(); return; }
      fit();
      syncPages();
    }

    function build() {
      const inst = instances(DATA.records, WARP);
      const lanes = SEL ? inst.lanes.filter(l => SEL.has(l)) : inst.lanes;
      if (opts.titleEl)
        // the "warp" select names the warp, so the title does only without one
        opts.titleEl.textContent = (warpSel ? "" : `warp ${WARP} · `) + `${inst.list.length} instances × ${lanes.length} lanes`
          + (SEL ? ` (of ${inst.lanes.length})` : "")
          + (DATA.overflow ? "  (OVERFLOW)" : "");
      const cw = lanes.length <= 8 ? 72 : lanes.length <= 16 ? 56 : 44;
      const cols = colWidths(cw);
      const ncols = lanes.length + 1;
      const overlay = TDIFF ? overlayMaps(TDIFF.overlay) : null;
      const cells = exitCells(DATA, TDIFF || SIDES), gone = cells ? { warp: WARP, cells } : null;
      const last = [exitBand(DATA, WARP, ncols), deadlockBand(DATA, SUB, WARP, ncols)].filter(Boolean).join("") || null;
      const { items, grouped } = tableItems(inst.list, ncols, last);
      const paged = items.length > FULL_MAX;
      // partMap is read live: an identical re-set may hand in a new map with the same links.
      const rowCtx = { sub: SUB, lanes, warp: WARP, split: SPLIT ? overlay : null, grouped, gone, names: pairNames(),
                       showVal: cw >= 40, paged, get partMap() { return partMap ? viewMap : null; } };
      const rowHtml = (it) => typeof it === "string" ? it : instRowsHtml(it, rowCtx);
      const np = paged ? Math.ceil(items.length / PAGE) : 0;
      VIEW = { items, rowHtml, ncols, paged, np, tb: [], on: new Set(),
               pageH: new Float64Array(np), rowPx: ROW_GUESS, overlay };
      let h = `<table class="wv${cols.max ? " wv-capped" : ""}" style="--cw: calc(${cols.min}px * var(--box-scale, 1))`
        + (cols.max ? `; --cwmax: calc(${cols.max}px * var(--box-scale, 1))` : "") + `"><thead><tr>`
        + `<th class="rowhdr corner">sub-expression<span class="lanecap">lane &rarr;</span></th>`
        + lanes.map(l => `<th class="lane" data-lane="${esc(l)}">${esc(l)}</th>`).join("") + "</tr></thead>";
      if (!paged) h += "<tbody>" + items.map(rowHtml).join("") + "</tbody>";
      else for (let k = 0; k < np; k++) h += `<tbody class="wv-page" data-page="${k}">${padRow(VIEW, k)}`
        + "</tbody>";
      h += "</table>";
      card.close();
      gridEl.innerHTML = h;
      if (paged) VIEW.tb = [...gridEl.querySelectorAll("tbody.wv-page")];
      fit();
      if (paged) syncPages(); else decorate(gridEl);
      indexInstances();
      card.wire();
      if (TDIFF) renderBanner(); else removeBanner();
      if (opts.onRender) opts.onRender(gridEl, { hasParts: !!partMap });
      if (!(!partMap && opts.onRowHover)) delete gridEl.dataset.hoverSurface;   // part-mapped: the document gate holds the Panes hover
    }

    // Paint pages within one screen of the scrollport and empty those three screens away.
    function syncPages() {
      const V = VIEW;
      if (!V || !V.paged || hidden()) return;
      const g = gridEl.getBoundingClientRect();
      const vh = gridEl.clientHeight || g.height || 600;
      const near = [g.top - vh, g.bottom + vh], keep = [g.top - 3 * vh, g.bottom + 3 * vh];
      const add = [], drop = [];
      for (let k = 0; k < V.np; k++) {
        const r = V.tb[k].getBoundingClientRect();
        if (!V.on.has(k)) { if (r.bottom >= near[0] && r.top <= near[1]) add.push(k); }
        else if (r.bottom < keep[0] || r.top > keep[1]) drop.push(k);
      }
      if (!add.length && !drop.length) return;
      for (const k of drop) {
        V.pageH[k] = V.tb[k].offsetHeight || V.pageH[k];
        V.tb[k].innerHTML = padRow(V, k);
        V.on.delete(k);
      }
      for (const k of add) {
        let h = "";
        for (let i = k * PAGE, n = Math.min(V.items.length, (k + 1) * PAGE); i < n; i++) h += V.rowHtml(V.items[i]);
        V.tb[k].innerHTML = h;
        V.on.add(k);
        decorate(V.tb[k]);
      }
      remeasurePages();
      indexInstances();
      // New elements: the cross-pane layers mark them again.
      if (add.length && window.RowWin && RowWin.painted) RowWin.painted(gridEl);
      else if (add.length && window.Panes && Panes.repaintMarks) Panes.repaintMarks();
    }
    // The painted pages measure a row; the spacers of the others take the new height.
    function remeasurePages() {
      const V = VIEW;
      let px = 0, rows = 0;
      for (const k of V.on) {
        const hh = V.tb[k].offsetHeight;
        if (hh <= 0) continue;
        V.pageH[k] = hh;
        px += hh;
        rows += pageRows(V, k);
      }
      const per = rows ? px / rows : V.rowPx;
      if (Math.abs(per - V.rowPx) <= 0.5) return;
      V.rowPx = per;
      for (let k = 0; k < V.np; k++) {
        const tr = V.on.has(k) ? null : V.tb[k].firstElementChild;
        const td = tr && tr.firstElementChild;
        if (td) td.style.height = padH(V, k) + "px";
      }
    }
    function revealRow(pick) {
      const V = VIEW;
      if (!V) return;
      const i = V.items.findIndex(it => typeof it !== "string" && pick(it));
      if (i < 0 || !V.paged) return;
      const k = Math.floor(i / PAGE);
      if (V.on.has(k)) return;
      gridEl.scrollTop += V.tb[k].getBoundingClientRect().top - gridEl.getBoundingClientRect().top;
      syncPages();
      const tr = V.tb[k].querySelector && V.tb[k].querySelector(`tr.winst[data-pin-key="${instKey(V.items[i])}"]`);
      if (!tr) return;
      const g = gridEl.getBoundingClientRect(), r = tr.getBoundingClientRect();
      gridEl.scrollTop += r.top - g.top - ((gridEl.clientHeight || g.height || 0) - (r.height || 0)) / 2;
      syncPages();
    }
    function decorate(root) {
      if (TDIFF && VIEW && VIEW.overlay) applyDiffOverlay(root, VIEW.overlay, WARP, SUB);
      if (SIDEMARKS) applySideMarks(root, SIDEMARKS, WARP, SUB, SIDE);
      if (HIT != null)
        root.querySelectorAll(`tr.winst[data-part="${HIT}"]`).forEach(tr => tr.classList.add("wv-hit"));
      if (!partMap && opts.onRowHover) {
        const HI = window.KHoverIntent;
        if (HI) gridEl.dataset.hoverSurface = "";
        root.querySelectorAll("tr.winst").forEach(tr => {
          tr.addEventListener("mouseenter", () => {
            const go = () => { if (tr.isConnected) opts.onRowHover(tr.dataset.line, true); };
            if (!HI || HI.pass(tr, go, "wfrow")) go();
          });
          tr.addEventListener("mouseleave", () => {
            if (HI) HI.leave();          // off the row is off every target
            opts.onRowHover(tr.dataset.line, false);
          });
        });
      }
    }
    if (gridEl.addEventListener) gridEl.addEventListener("scroll", () => {
      if (!VIEW || !VIEW.paged || scrollRaf) return;
      scrollRaf = requestAnimationFrame(() => { scrollRaf = 0; syncPages(); });
    }, { passive: true });
    if (window.ResizeObserver)
      observe(() => {
        if (PENDING && !hidden()) render();
        else if (VIEW && VIEW.paged) syncPages();
      });

    function indexInstances() {
      byPart = new Map();
      gridEl.querySelectorAll("tr.winst[data-part]").forEach(tr => {
        const p = +tr.dataset.part;
        (byPart.get(p) || byPart.set(p, []).get(p)).push(tr);
      });
    }

    function flashPart(p, how) {
      HIT = p;                    // a page painted later is marked too (decorate)
      gridEl.querySelectorAll("tr.winst.wv-hit").forEach(e => e.classList.remove("wv-hit"));
      if (p == null) return;
      // A part with no painted row: paint its first instance's page and scroll to it, unless how.scroll is false.
      if (!byPart.has(p) && how && how.scroll && VIEW && VIEW.paged && partMap && !hidden()
          && !(gridEl.matches && gridEl.matches(":hover")))
        revealRow(it => viewMap(it.sub_id) === p);
      (byPart.get(p) || []).forEach(tr => tr.classList.add("wv-hit"));
    }

    function bannerParent() { return opts.bannerHost || gridEl.parentNode; }
    function removeBanner() {
      const host = bannerParent();
      const b = host && host.querySelector(".diffbanner");
      if (b) b.remove();
    }
    function renderBanner() {
      const host = bannerParent();
      if (!host) return;
      let banner = host.querySelector(".diffbanner");
      if (!banner) {
        banner = document.createElement("div");
        banner.id = "diffbanner"; banner.className = "diffbanner";   // #diffbanner.diffbanner CSS
        const anchor = frame && frame.parentNode === host ? frame : gridEl;
        host.insertBefore(banner, anchor.parentNode === host ? anchor : host.firstChild);
      }
      const v = bannerView(TDIFF, SUB);
      banner.className = v.cls;
      banner.innerHTML = v.html;
      const jb = banner.querySelector(".db-jump");
      if (jb) jb.onclick = jumpToFirst;
    }

    function jumpToFirst() {
      const gf = TDIFF.summary.first_diff;
      if (!gf) return;
      const warp = gf.tid >> 5;
      let again = !VIEW;
      if (warp !== WARP) { WARP = warp; if (warpSel) warpSel.value = warp; again = true; }
      if (SEL && !SEL.has(gf.tid & 31)) { SEL = null; if (lanesInput) lanesInput.value = ""; again = true; }
      if (again) { buildTok++; building = false; PENDING = false; build(); }   // the cell is looked up next
      const occ = gf.occ || 0;
      revealRow(it => it.sub_id === gf.sub_id && it.iter === gf.iter && it.occ === occ && it.lanes.has(gf.tid & 31));
      const cell = gridEl.querySelector(
        `td.dv[data-sub="${gf.sub_id}"][data-iter="${gf.iter}"][data-lane="${gf.tid & 31}"]`
        + (occ ? `[data-occ="${occ}"]` : ":not([data-occ])"));
      if (cell) {
        cell.scrollIntoView({ behavior: "smooth", block: "center", inline: "center" });
        cell.classList.add("dvflash");
        setTimeout(() => cell.classList.remove("dvflash"), 1300);
      }
    }

    let frame = null, edges = null;
    function ensureFrame() {
      if (frame || !opts.scrollHint || typeof document === "undefined" || !gridEl.parentNode) return;
      edges = scrollEdges(gridEl, {
        keys: "focus the grid and use the arrow keys",
        table: () => (DATA && gridEl.querySelector ? gridEl.querySelector("table.wv") : null),
        inset: (t) => { const hdr = t.querySelector("th.rowhdr"); return hdr ? hdr.offsetWidth : 0; },
      });
      frame = edges.frame;
      gridEl.tabIndex = 0;
      gridEl.setAttribute("role", "region");
      gridEl.setAttribute("aria-label", "CUDA trace values: one row per sub-expression instance, one column per lane");
      gridEl.addEventListener("keydown", (e) => {
        if ((e.key !== "Home" && e.key !== "End") || e.ctrlKey || e.metaKey || e.target !== gridEl) return;
        e.preventDefault();
        gridEl.scrollLeft = e.key === "End" ? gridEl.scrollWidth : 0;
      });
      if (window.ResizeObserver) observe(() => fit());
    }
    function fit() {
      ensureFrame();
      const t = gridEl.querySelector && gridEl.querySelector("table.wv");
      if (!t || !opts.scrollHint) return updateEdges();
      const avail = gridEl.clientWidth;
      if (!avail) return updateEdges();               // a hidden tab: fit on the way in
      t.style.removeProperty("--wv-hdr");
      t.classList.remove("wv-narrow");
      const over = t.offsetWidth - avail;
      if (over > 0) {
        // never narrower than the longest label needs ("before __sass__ block 0" was cut at 1512 px): the lanes
        // scroll past the edge instead, as they do once the header reaches its minimum
        // (read at the minimum width, where a longer label overflows and scrollWidth is its own)
        t.style.setProperty("--wv-hdr", HDR_MIN + "px");
        let need = HDR_MIN;
        for (const td of [...t.querySelectorAll("td.rowhdr")].slice(0, 400))
          need = Math.max(need, td.scrollWidth + td.offsetWidth - td.clientWidth + 2);   // +2: scrollWidth rounds down
        // ... but at most 60% of the grid, so a phone still shows lanes (a cut label keeps its title)
        const w = Math.max(Math.min(need, HDR_MAX, Math.max(HDR_MIN, Math.floor(avail * 0.6))), HDR_MAX - over);
        t.style.setProperty("--wv-hdr", w + "px");
        t.classList.toggle("wv-narrow", w < 230);     // no room for "lane →" beside the title
      }
      updateEdges();
    }
    function updateEdges() { if (edges) edges.update(); }

    return {
      setData, render: show,
      flashPart, fit,
      dispose() {
        disposed = true; buildTok++; if (scrollRaf) cancelAnimationFrame(scrollRaf);
        SPLIT_APPLIERS.delete(splitApply);
        colUnsubs.forEach(off => off());
        observers.forEach(ro => ro.disconnect()); edges?.dispose();
        card.dispose(); removeBanner();
        DATA = null; VIEW = null; byPart.clear();
        sourceTrace = null; sourceDiff = null; sourceLinks = [];
      },
      state: () => ({ DATA, WARP, SEL, TDIFF }),
    };
  }

  // One pattern for the CUDA trace's lane grid and the SASS trace's record table; the caller calls update() when the
  // table or its width changes.
  function scrollEdges(scrollEl, o) {
    const frame = document.createElement("div");
    frame.className = "wv-frame";
    scrollEl.parentNode.insertBefore(frame, scrollEl);
    frame.appendChild(scrollEl);
    const edge = (side, glyph, dir) => {
      const b = document.createElement("button");
      b.type = "button"; b.className = "wv-edge wv-edge-" + side; b.tabIndex = -1;
      b.setAttribute("aria-hidden", "true");
      b.title = "More lanes " + (dir > 0 ? "to the right" : "to the left")
        + ": click, Shift+wheel, or " + o.keys;
      b.innerHTML = `<span>${glyph}</span>`;
      b.onclick = () => scrollEl.scrollBy({ left: dir * Math.max(80, scrollEl.clientWidth * 0.7), behavior: "smooth" });
      frame.appendChild(b);
      return b;
    };
    const L = edge("l", "&#8249;", -1), R = edge("r", "&#8250;", 1);
    // Every measurement comes before every write: a read after a write lays the page out again, and on a table of
    // thousands of rows each extra layout costs as much as the first. A value that has not changed is not written.
    // The last value written is the one compared: Chromium reads a fractional length back rounded, so the style
    // read back would never equal a fractional inset, and the write would happen every time.
    const wrote = new Map([[L, {}], [R, {}]]);
    const put = (el, prop, v) => { const w = wrote.get(el); if (w[prop] !== v) { w[prop] = v; el.style[prop] = v; } };
    function update() {
      const t = o.table();
      const max = scrollEl.scrollWidth - scrollEl.clientWidth, x = scrollEl.scrollLeft;
      const h = t ? Math.min(t.offsetHeight, scrollEl.clientHeight) + "px" : null;
      const left = t ? o.inset(t) + "px" : null;
      const right = t ? (scrollEl.offsetWidth - scrollEl.clientWidth) + "px" : null;
      frame.classList.toggle("wv-more-r", !!t && max > 2 && x < max - 2);
      frame.classList.toggle("wv-more-l", !!t && x > 2);
      if (!t) return;
      put(L, "height", h); put(R, "height", h);
      put(L, "left", left);
      put(R, "right", right);
    }
    // Chromium can report a sticky column's pre-scroll place inside the scroll event; read it again two frames later.
    // each scroll restarts that wait; a wait kept from an earlier scroll reads the same stale place as the last one.
    let again = 0;
    scrollEl.addEventListener("scroll", () => {
      update();
      if (typeof requestAnimationFrame !== "function") return;
      if (again && typeof cancelAnimationFrame === "function") cancelAnimationFrame(again);
      again = requestAnimationFrame(() => {
        again = requestAnimationFrame(() => { again = 0; update(); });
      });
    }, { passive: true });
    return { frame, update, dispose() { if (again) cancelAnimationFrame(again); o.table = () => null; } };
  }

  // Mirrors trace.normalize_lane_iters server-side: keep the rules identical. Idempotent; collapsed traces are left alone.
  function normalizeLaneIters(t) {
    if (!t || t.lane_iters || t.collapsed) return t;
    const seen = new Map();
    for (const r of t.records || []) {          // records are seq-ordered
      if (!r || r.lane == null || r.sub_id == null
          || r.kind || r.elided || (r.count || 1) > 1) continue;
      const k = (r.warp || 0) + ":" + r.sub_id + ":" + r.lane;
      const o = seen.get(k) || 0;
      seen.set(k, o + 1);
      if ((r.iter || 0) !== o) { r.wave = r.iter || 0; r.iter = o; }
    }
    t.lane_iters = true;
    return t;
  }

  return { create, traceJoin, traceJoinWhy, traceJoinLoose, traceJoinSameSource, blockTraceJoin,
           traceJoinStatements, traceModeSwitch, isVerbatim, splitMode, normalizeLaneIters, scrollEdges };
})();
