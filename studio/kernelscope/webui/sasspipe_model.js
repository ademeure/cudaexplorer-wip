"use strict";
// The pipeline view's reading of a POST /api/sass_pipe reply: flags, words, and the pure placement scene(m, T).
(function () {
  const MEM_MIN = 1, MEM_MAX = 20000;
  const memOk = (v) => Number.isInteger(v) && v >= MEM_MIN && v <= MEM_MAX;
  const SVGNS = "http://www.w3.org/2000/svg";
  // the reply's constants (pipemodel.py)
  const F_EST = 2, F_UNKNOWN_UNIT = 8, F_CLASSB = 16, F_FIXED = 32;
  const F_INHERITED = 64, F_REL_UNKNOWN = 128, F_WAIT_UNKNOWN = 256, F_RREL_BOUND = 512;
  const F_LOWER = 1024, F_T_EST = 2048, F_WAIT_UNSEEN = 4096;
  // NOP/BRA padding after an unguarded EXIT or unconditional BRA: it never runs.
  const F_UNREACHABLE = 8192;
  // docs/PIPELINE_VIEW.md "Contract vs observed"
  const F_BELOW_CONTRACT = 65536, F_BELOW_OBSERVED = 131072;
  const F_SWITCH = 262144;
  const F_GUARD_OFF = 524288;
  const F_FIXED_CLASS = 1048576;
  const guardOffWords = (m, i) => {
    const R = m.R;
    const rel = (v) => (v >= 0 ? `${v} cy after issue` : "at an unknown cycle (later rows are lower bounds)");
    const bars = [];
    if (R.wb[i] !== NO_BAR) bars.push(`its write barrier ${rel(R.bw[i])}`);
    if (R.rb[i] !== NO_BAR) bars.push(`its read barrier ${rel(R.br[i])}`);
    return "guard off for every active lane: the row issues and holds its unit but does not run" +
      (bars.length ? "; it frees " + bars.join(" and ") : "") + ".";
  };
  const swCost = (R, i) => (Array.isArray(R.csw) && R.csw[i] >= 0 ? R.csw[i] : -1);
  const switchWords = (m, i) => (swCost(m.R, i) >= 0
    ? `a group switch: the other group's next row issues ${swCost(m.R, i)} cy after this row.`
    : "a group switch of unknown cost: none added, so every later cycle is a lower bound.");
  // The half-warp pair: lanes 16-31 go through the pipe one stage behind lanes 0-15, only where the reply's half says so.
  const HALVES = ["0-15", "16-31"];
  const BUSY_BOXES_MAX = 32;
  const HALF_WORDS = "half-warp: lanes 0-15, then 16-31";
  // Nobody measured which lanes or result half a cycle carries, so boxes are named by cycle only.
  const partWords = (n) => `enters its lane over ${n} cycles, a box each: it holds the unit ${n} cycles per warp-instruction`;
  // docs/PIPELINE_VIEW.md "The bank column"
  const CF_FILE = 1, CF_HIT = 2, CF_ANYWAY = 3;
  const FILL_WORDS = "Collector fill: yellow, the cycles a register waits in its operand collector, " +
    "read early; red, the cycle the row needs it; a reuse hit (no file read) has only its red cell, " +
    "outlined green";
  const BANK_ROW = ["be", "bo", "bfe", "bfo", "be0", "bo0", "bce", "bco", "bwe", "bwo", "bcl", "bpv", "bru", "btx", "btip"];
  const BANK_READ = ["cfc", "cfn", "cfs"];
  const BELOW_CONTRACT = "below NVIDIA's contract: tighter than NVIDIA ever emits";
  const BELOW_OBSERVED = "below the result's latency: a stale read is expected";
  const NEVER_RUNS = "never runs: padding after an unguarded EXIT or an unconditional BRA (placed one cycle a row, at no cost)";
  const neverWords = () => NEVER_RUNS;
  const B_START = 0, B_GAP = 1, B_BARRIER = 2, B_UNIT = 3, B_BANK = 4, B_CONTROL = 5;
  const S_LAW = 1, S_TABLE = 2, S_CATALOG = 3, S_MEM = 4;
  // the bank model's per-read flags (bankmodel.py F_*)
  const BF_FLAG = 1, BF_HIT = 2, BF_ANYWAY = 32, BF_LATE = 128, BF_SECOND = 256;
  const NO_BAR = 7;
  const FIXED_LANES = ["fmaheavy", "fma", "alu", "uniform"];
  const PORTS = "ABC";
  const UCOL = {
    fmaheavy: "--purple", fma: "--purple2", alu: "--accent", uniform: "--cyan",
    xu: "--pink", fp64: "--bad2", tensor: "--ok", lsu: "--warn", adu: "--warn2",
    cbu: "--muted2", tex: "--ok2", misc: "--parttint", tma: "--info",
    control: "--muted",
  };
  const SHORT = {
    fmaheavy: "FMA-H", fma: "FMA-L", alu: "ALU", uniform: "UNI", xu: "XU", fp64: "FP64",
    tensor: "MMA", lsu: "LSU", adu: "ADU", cbu: "CBU", tex: "TEX", misc: "misc", tma: "TMA",
    nopipe: "no pipe", control: "control",
  };
  const SUBLABEL = { alulite: "alu-lite" };
  const subLabel = (s) => SUBLABEL[s] || s;
  const catLabel = (l) => (window.Panes && Panes.pipeLabel ? Panes.pipeLabel(l) : l);
  const catLabelTip = (l) => (window.Panes && Panes.pipeLabelTip ? Panes.pipeLabelTip(l) : l);
  const NO_PIPE = "no pipe data";

  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
  const sgn = (d) => (d > 0 ? "+" + d : String(d));
  function fit(s, px, fs) {
    s = String(s == null ? "" : s);
    const n = Math.max(1, Math.floor(px / (fs * 0.6)));
    return s.length <= n ? s : s.slice(0, Math.max(1, n - 1)) + /* not a wait: an abbreviated value or static text. */ "…";
  }
  function mk(tag, attrs, parent) {
    const el = document.createElementNS(SVGNS, tag);
    if (attrs) for (const k in attrs) if (attrs[k] != null) el.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(el);
    return el;
  }
  function txt(parent, x, y, s, cls, extra) {
    const t = mk("text", Object.assign({ x, y, class: cls || "" }, extra || {}), parent);
    t.textContent = s;
    return t;
  }
  const at = (x, y) => `translate(${Math.round(x)}px, ${Math.round(y)}px)`;
  // Through the page's title layer (tooltips.js): data-kstip only, never a native title.
  function tip(el, s) {
    if (!el) return;
    el.removeAttribute("title");
    if (s) el.setAttribute("data-kstip", s);
    else el.removeAttribute("data-kstip");
  }
  // A law note says what the unit does and where its numbers came from; the view keeps the first. An aside in
  // parentheses that names an id, a file, a field or a status word goes whole, and so does a sentence part (split at
  // ";" and ":" outside parentheses) that cites a file or tells the method (launches, a lane, a batch). A part that
  // names an id, a GPU or a status word loses those words, and goes whole only when it then states no number and no
  // rule, so a value or a warning is never dropped. After a dropped sentence head a part needs a number or a rule
  // to stay, and after a dropped method head a warning, since the numbers there are the method's.
  const NOTE_IDS = /\b(?:E\d{4}(?:\s+Part\s+[A-Z])?|KI-\d+|D\d{2,3}|R0\d{3}|G\d+[a-z]?|Batch\s+[A-Z])\b|\b\d{4}-\d{2}-\d{2}\b/;
  const NOTE_FILES = new RegExp([
    /\.json\b|\.md\b|\.py\b|docs\/|analysis\/|rsi-records|\bwiki\b|README|KNOWN_(?:ISSUES|DEFECTS)|§|\bs(?:m|msp)__|(?:^|\s)_[a-z]\w*/.source,
    /\bCONFIRMED\b|\bModal\b|\d-launch|\blaunch(?:es)?\b|\bharness\b/.source,
    /\bproposals?\b|\bcampaign\b|\bcensus\b|\bintegrator\b|\bkernelgod\b|(?<!-)\blane(?:'s)?(?!s)\b|\bthe probes?\b/.source,
    /\bverda\b|\b(?:one|a|each) batch\b|\blends\b|\b(?:retired|ERRATUM|supersedes|superseded|withdrawn|Finding \d+)\b|\.txt\b|(?:^|[\s(])\/(?:mnt|home|tmp)\//.source,
  ].join("|"), "i");
  // A part whose subject is a record, or that opens with where its number came from, is evidence.
  const NOTE_EVIDENCE = /^\s*(?:NCU\b|(?:E\d{4}|R0\d{3})(?:'s)?\s+(?:found|gives?|times?|reads?|shows?|timed)\b|(?:seeded|measured|inferred|inherited|taken|copied|timed)\s+(?:from|on|by|in)\b|(?:the\s+)?(?:B200|B300|H100|L4|GB202)\s+(?:timed|reads?|measured|ran)\b)/i;
  const NOTE_STATUS = /\b(?:NCU|measured|inferred|inherited|refuted|assumed|observed|seeded|silicon|cells?|pipe counters?|records?|probed|status|rounds?(?!\s+trip)|controls?|noise)\b|\b(?:B200|B300|H100|L4|GB202)'s\b(?!\s+\d)/i;
  const NOTE_KEYS = /^\s*[a-z]+(?:_[a-z0-9]+)+(?:\.[\w.]+)?(?:\s*[,;]\s*[a-z]+(?:_[a-z0-9]+)+(?:\.[\w.]+)?)*\s*$/;
  const NOTE_WARN = /\b(?:no-op|never|does not|do not|cannot|wrong|faults?|unsafe|stale|hazard|must|not every|(?:lower|upper) bound|not a guarantee)\b/i;
  const NOTE_RULE = new RegExp(/(?<![\w.\/-])\d+(?:\.\d+)?(?!\w)/.source + "|" + NOTE_WARN.source, "i");
  const NOTE_GPU = "(?:B200|B300|H100|H200|L4|GB202|GB200|RTX[ -]PRO[ -]6000|sm_\\d+a?)";
  const NOTE_SCRUB = [
    [/,\s*not (?:measured|verified|confirmed)\b(?:\s+on\s+silicon)?/gi, ""],
    [/\b(is|are) not (?:measured|verified|confirmed)\b(?:\s+on\s+silicon)?/gi, "$1 unknown"],
    [/,?\s*(?:\ball\s+)?\bmarked\s+(?:inferred|measured|assumed|CONFIRMED)\b|,\s*never a measurement of this arch\b/gi, ""],
    [/,?\s+with (?:its|their) numbers? in the note\b/g, ""],
    // "and the LDG L1-hit cell": a measurement cell, named for where it came from
    [/,?\s*(?:and\s+)?\bthe\s+[\w.-]+(?:\s+[\w.-]+)?\s+cell\b/g, ""],
    [new RegExp(`,?\\s+on\\s+${NOTE_GPU}(?:\\s*(?:,|/|and)\\s*${NOTE_GPU})*(?:\\s+alike)?`, "g"), ""],
    [/(?:,\s*)?\s*\b(?:(?:is|are|was|were)\s+)?(?:not\s+)?(?:measured|inferred|confirmed|assumed|observed)\b(?:\s+(?:from|on|through|by|in|since)\s+[^,;:]*)?/gi, ""],
    [/(?:\s+(?:from|by|through|in|per|of)\s+(?:the\s+)?)?\b(?:E\d{4}(?:\s+Part\s+[A-Z])?|KI-\d+|D\d{2,3}|R0\d{3}|G\d+[a-z]?|Batch\s+[A-Z])(?:'s)?(?:\s+[a-z]+\s+numbers)?\b/g, ""],
    [/\s*\b\d{4}-\d{2}-\d{2}\b/g, ""],
    [/,?\s*\b(?:(?:in|over|at)\s+)?(?:both|two|three|\d+)\s+rounds?\b|,?\s*\bno noise-shape round\b/gi, ""],
    // the arch a note belongs to, or another GPU's figure it is compared with, is where it came from
    [/^\s*On\s+(?:B200|B300|H100|H200|L4|GB202),?\s+/, ""],
    [/,\s*not\s+(?:B200|B300|H100|L4|GB202)(?:\s*\/\s*(?:B200|B300|H100|L4|GB202))*'s\s+[\d-]+/g, ""],
    // "..., as units.uniform.far_consumers": the law field a value is shared with
    [/,?\s+as\s+[a-z_]+(?:\.[a-z_]+)+/g, ""],
  ];
  function scrubPart(p) {
    let t = p;
    for (const [re, to] of NOTE_SCRUB) t = t.replace(re, to);
    return t.replace(/\s{2,}/g, " ").replace(/\s+,/g, ",").replace(/^[\s,]*(?:and\s+)?|[\s,]*(?:\band)?\s*$/g, "");
  }
  // Split at a separator outside parentheses; a "." stays with its sentence.
  function splitTop(s, ch) {
    const out = [];
    let d = 0, from = 0;
    for (let i = 0; i < s.length; i++) {
      const c = s[i];
      if (c === "(") d++;
      else if (c === ")") d = Math.max(0, d - 1);
      else if (c === ch && !d && /\s/.test(s[i + 1] || "") && (ch !== "." || !/\b(?:e\.g|i\.e|vs|cf)$/.test(s.slice(0, i)))) {
        out.push(s.slice(from, ch === "." ? i + 1 : i).trim());
        from = i + 1;
      }
    }
    out.push(s.slice(from).trim());
    return out.filter(Boolean);
  }
  // One part: "" when it goes, else the part without its provenance words. "Not measured: X" says X is unknown.
  function plainPart(p, orphan) {
    if (/^not measured$/i.test(p.trim())) return "unknown";
    // "Only the X is measured: 13 ..." names what the numbers after it are
    const only = /^\s*Only (the .+?) is measured\s*$/i.exec(p);
    if (only) return only[1];
    if (NOTE_FILES.test(p) || NOTE_EVIDENCE.test(p)) return "";
    const q = scrubPart(p), prov = NOTE_IDS.test(p) || NOTE_STATUS.test(p);
    // "that it is X, is inferred" says nothing once its status word goes
    if (/^that\b/i.test(q) && q !== p.trim()) return "";
    return orphan === "method" ? (NOTE_WARN.test(q) ? q : "") : (prov || orphan) && !NOTE_RULE.test(q) ? "" : q;
  }
  // Server phrases whose meaning outlives their provenance only in other words. Each is a phrase, never a whole
  // note, and it runs before the cuts so the cuts see the plain form.
  const NOTE_PHRASES = [
    // newer per-op release entries: which ops this note does not cover is the part a reader needs
    [/\bSince \d{4}-\d{2}-\d{2},? (.+?) carry their own one-warp release\b[^:]*: those entries' sources win over this note\./g,
     "$1 have their own one-warp release, which replaces what this note says of them."],
    [/\bNo KernelScope bank_law entry(?: or reuse_law lender)?: (the bank column stays off)\b/g,
     "CUDA Explorer has no bank model for this arch, so $1"],
    [/\bguard64 \/ data64\b/g, "separate 64-bit guard or data distance"],
    // a GPU named as the evidence's source, and the XU record's runs and its cross-chip remark
    [/\b(?:B200|B300|H100|L4|GB202)\s+(?=observations?\b)/g, ""],
    [/,\s*and the 64-bit CS2R pair, which reads at \d+(?:\s*\([^)]*\))?/g, ""],
    [/\bflip (\d+), wrong at (\d+), in [a-z]+(?: \/ [a-z]+)+\b/g, "$1 reads right, $2 wrong"],
    [/\s*The XU unit differs between \S+ and \S+, so \S+ does not take it\.?/g, ""],
    [/\b(\d+|the largest) is the observed value\b/g, "$1 is the value used"],
    [/\beverywhere measured\b/g, "everywhere tried"],
    [/\bthe slowest measured\b/g, "the slowest seen"],
    [/\b(an?) (?:inferred|measured|observed) (value|bound)\b/g, (_, a, w) => (a === "an" ? "a" : a) + " " + w],
    [/\byour?r? rule's `steer` order\b|\bits rule's `steer` order\b/g, "its steering order"],
    [/\s*The first rule whose form matches wins\.?/g, ""],
    [/\s+by the [a-z]+\d+[a-z]* rule\b/g, ""],
    [/\b[Ee]very (\S+) half_nz round holds a floor of single wrong runs\b/g, "$1 shows a floor of rare single wrong runs"],
    [/,?\s+with the reference included\b/g, ", in the reference too"],
    // probe names before a value list: the values' meaning follows the colon
    [/\(\s*(?:[a-z]\d[a-z]?_ru \d+,?\s*)+:\s*/g, "("],
    // "but L4's cells are round 1, whose rows lacked ...": the doubt stays, the round it names goes
    [/,\s*but\s+(?:\S+'s\s+)?cells are round \d+\b[^:;.]*/g, ", but that reading is unreliable"],
    [/:\s*[a-z_]+ stays unknown(?=\.|;|$)/g, ""],
    [/\bEvery other (\w+) has no rule: no unit busy(?: \(unknown\))?/g,
     "A $1 with no rule draws no unit busy, which does not mean its unit is free"],
    // a row built on an upper bound is one too; "inferred" said only that
    [/,\s*so every row built on it is inferred\b/g, ", so every row built on it is an upper bound too"],
    [/\bNo \S+ record times a request over several (.+?), so lines has no rows(?: \([^)]*\))?/g,
     "A request over several $1 has no rows"],
  ];
  // A sentence that lost its head may point back at it ("its", "each"); these say the same without it.
  const NOTE_ORPHAN = [
    [/^(?:its|their)\s+/i, "the "],
    [/\bissues each at ([\d.]+) cy\/op\b/, "issues one op per $1 cycles"],
  ];
  function plainNote(s) {
    // a trailing ": release.values.DSETP" points at a law field, so it goes; an interval such as (12, 15] is not
    // an aside, so its "(" is masked for the parentheses to pair up
    let t = NOTE_PHRASES.reduce((a, [re, to]) => a.replace(re, to), String(s || ""))
      .replace(/:\s*[a-z_]+(?:\.[A-Za-z0-9_]+)+(?=\.?\s*$|\.\s)/g, "")
      .replace(/\((?=[\d.]+,\s*[\d.]+\])/g, "\u0001");
    // an aside that states a bound is a doubt: it stays, without its status words
    for (let k = 0; k < 3; k++)
      t = t.replace(/\s*\(([^()]*)\)/g, (all, x) =>
        (/\b(?:upper|lower) bound\b/.test(x) && !NOTE_FILES.test(x) ? " (" + scrubPart(x) + ")"
          : NOTE_IDS.test(x) || NOTE_FILES.test(x) || NOTE_STATUS.test(x) || NOTE_KEYS.test(x) ||
            /\bpipe_map\b|\bcatalog\b|\b[a-z]+_note\b|\b[a-z_]+\.[a-z_]+\b/.test(x) ? "" : all));
    let prior = "";
    const sentences = splitTop(t, ".").map((sen) => {
      const end = /\.$/.test(sen);
      let orphan = "", these = false;
      const clauses = splitTop(sen.replace(/\.$/, ""), ";").map((cl, ci) => {
        const parts = splitTop(cl, ":"), kept = parts.map((p, pi) => {
          const q = plainPart(p, orphan);
          if (!q && ci === 0 && pi === 0) {
            orphan = NOTE_FILES.test(p) ? "method" : !p.replace(new RegExp(NOTE_IDS.source, "g"), "").replace(/[\s,()]+/g, "") ? "ids" : "status";
            // "These are observed values: the first cycle ..." still says what each value is
            these = /^\s*These are\b[^,]*\bvalues\s*$/i.test(p);
          }
          return q;
        });
        // a label whose every part after its ":" went goes too
        if (parts.length > 1 && kept[0] && !kept.slice(1).some(Boolean) && !NOTE_RULE.test(kept[0])) return "";
        return kept.filter(Boolean).join(": ");
      }).filter(Boolean);
      // a bound left without its subject ("..., an upper bound") is said of each value
      let out0 = clauses.join("; ");
      // a sentence under a head made only of ids ("Batch B (G5): ...") often restates earlier values
      // as its record found them: an "OP -> target N" the note already said goes, a new one stays
      // ("R2UR -> a vector fixed-pipe reader 10" after "R2UR: ...; a vector ALU consumer 10" is the same value)
      if (orphan === "ids") out0 = out0.split(/\s+and\s+(?=\S+ -> )/).filter((it) => {
        const m = /^(\S+) (-> .+)$/.exec(it);
        if (!m) return true;
        const v = /^-> a vector\b.*\b(?:reader|consumer) (\d+)$/.exec(m[2]);
        const same = v && prior.split(/(?<=\.)\s+/).some((ps) =>
          ps.includes(m[1]) && new RegExp("\\ba vector\\b[^;.]*?\\b(?:reader|consumer) " + v[1] + "\\b").test(ps));
        return !((prior.includes(m[1]) && prior.includes(m[2])) || same);
      }).join(" and ");
      const lost = out0 && !sen.startsWith(out0.slice(0, 12));
      if (lost) out0 = NOTE_ORPHAN.reduce((a, [re, to]) => a.replace(re, to), out0);
      const out = /^an? (?:upper|lower) bound\b/i.test(out0) && !sen.startsWith(out0) ? "each value is " + out0
        : these && lost && /^the\b/.test(out0) ? "each value is " + out0 : out0;
      // a sentence that lost its head starts with a capital; one that starts lower case (a mnemonic) keeps it
      const head = out && !sen.startsWith(out.slice(0, 12)) ? out.charAt(0).toUpperCase() + out.slice(1) : out;
      prior += " " + head;
      return head ? head + (end ? "." : "") : "";
    });
    return sentences.filter(Boolean).join(" ").replace(/\u0001/g, "(");
  }
  function lawTip(head, e, note) {
    const n = plainNote(note != null ? note : e && e.note);
    return [head, n].filter(Boolean).join("\n");
  }

  let ROW_BASE = 0;
  function model(e) {
    // A section's reply counts its rows from the section's first row (pipe_ops.py section.lo), and its words name
    // the function's rows. Every drawing reads model(e) first, so the row numbers it prints are this reply's.
    ROW_BASE = e.res.section ? e.res.section.lo : 0;
    if (e.m) return e.m;
    const R = e.res, n = R.n;
    const ord = [];
    for (let i = 0; i < n; i++) if (R.t[i] >= 0) ord.push(i);
    ord.sort((a, b) => R.t[a] - R.t[b] || a - b);
    const tOrd = ord.map((i) => R.t[i]);
    const uix = {};
    R.units.forEach((u, k) => { if (u && u.id) uix[u.id] = k; });
    let W = 1;
    const xlast = exCols(R).last;
    for (let i = 0; i < n; i++)
      W = Math.max(W, R.lat[i], R.latx[i], R.rrel[i], R.busy[i], col({ R }, "pgrd", i), col({ R }, "pdat", i),
                   col({ R }, "br", i), col({ R }, "bw", i),
                   R.occ[i] > 1 ? Math.max(xlast, R.latx[i]) + R.occ[i] - 1 : 0);
    const writers = new Map();
    for (let i = 0; i < n; i++)
      for (let k = R.wat[i]; k < R.wat[i + 1]; k++) {
        const r = R.wr[k];
        if (!writers.has(r)) writers.set(r, []);
        writers.get(r).push(i);
      }
    const preds = [];
    R.regs.forEach((name, k) => {
      const m = /^(U?)P(\d)$/.exec(name);
      if (m && +m[2] <= 6) preds.push({ k, name, u: !!m[1], n: +m[2] });
    });
    const have = new Set(preds.map((p) => p.name));
    for (let p = 0; p <= 6; p++) if (!have.has("P" + p)) preds.push({ k: -1, name: "P" + p, u: false, n: p });
    preds.sort((a, b) => (a.u - b.u) || (a.n - b.n));
    const sample = R.predicate && Number.isInteger(R.predicate.sample_before_issue)
      ? R.predicate.sample_before_issue : null;
    const D = Math.max(10, (sample != null ? sample : 0) + 1);
    const text = (e.req && e.req.sass) || [];
    const lowerAt = new Array(n).fill(-1);
    let last = -1;
    for (let i = 0; i < n; i++) {
      if ((Array.isArray(R.wus) && R.wus[i] >= 0) || (Array.isArray(R.uus) && R.uus[i] >= 0)) last = i;
      lowerAt[i] = last;
      // An unmeasured group switch or an unsettled bank read bounds the rows after it, not itself.
      if ((R.flags[i] & F_SWITCH) && swCost(R, i) < 0) last = i;
      else if (R.bank != null && bankUnknown(R, i) && bankCyc(R, i) == null) last = i;
      // No bank data: the first fixed row reading a register bounds the rows after it (pipemodel.bound_unbanked).
      else if (R.bank == null && last < 0 && (R.flags[i] & F_FIXED) &&
        !(R.flags[i] & F_UNREACHABLE) && readsGpr(R, i)) last = i;
    }
    const estFirst = new Array(n).fill(-1);
    let prev = -1;
    for (const j of ord) {
      if (R.flags[j] & F_T_EST) estFirst[j] = prev >= 0 && (R.flags[prev] & F_T_EST) ? estFirst[prev] : j;
      prev = j;
    }
    let fill = null;
    if (Array.isArray(R.cfs)) {
      fill = [];
      for (let j = 0; j < n; j++) {
        const regs = [];
        for (let k = R.rat[j]; k < R.rat[j + 1]; k++) {
          const f = R.cfs[k];
          if (!(f > 0) || !(R.cfn[k] >= 0)) continue;
          regs.push({ reg: R.rd[k], a: f === CF_HIT ? R.cfn[k] : R.cfc[k], b: R.cfn[k], src: f });
        }
        if (!regs.length) continue;
        regs.sort((p, q) => p.a - q.a || p.b - q.b || p.reg - q.reg);
        fill.push({ idx: j, lo: Math.min(...regs.map((x) => x.a)), hi: Math.max(...regs.map((x) => x.b)), regs });
      }
    }
    const anyHalf = Array.isArray(R.half) && R.half.some((h) => h === 1);
    return (e.m = { R, n, ord, tOrd, uix, W, writers, preds, sample, D, text, lowerAt, estFirst,
                    xc: exCols(R), fill, anyFill: !!(fill && fill.length), anyHalf });
  }
  // The model says so; the view never infers it.
  const isHalf = (m, i) => Array.isArray(m.R.half) && m.R.half[i] === 1;
  const occOf = (m, i) => (Array.isArray(m.R.occ) && m.R.occ[i] >= 2 ? m.R.occ[i] : isHalf(m, i) ? 2 : 1);
  const classFixed = (m, i) => !(m.R.flags[i] & F_FIXED) && !!(m.R.flags[i] & F_FIXED_CLASS);
  const drawnFixed = (m, i) => !!(m.R.flags[i] & (F_FIXED | F_FIXED_CLASS));
  const ruleOf = (m, i) => (m.R.pipe_map && Array.isArray(m.R.pipe_map.rules) && Array.isArray(m.R.rule) &&
    m.R.rule[i] >= 0 ? m.R.pipe_map.rules[m.R.rule[i]] || null : null);
  // Execute columns: +0 (issue) to the law's cross-pipe cycle; an arch without a forwarding law keeps five.
  function exCols(R) {
    const F = R.forward || {};
    const num = (v) => (Number.isInteger(v) && v > 0 ? v : null);
    const same = num(F.same), cross = num(F.cross);
    const last = cross != null ? cross : 5;
    const cols = [];
    for (let k = 0; k <= last; k++) {
      const fwd = same != null && k === same, xc = cross != null && k === cross;
      const names = [fwd ? "fwd" : null, xc ? "cross-pipe" : null].filter(Boolean);
      const label = `+${k}` + (names.length ? ` (${names.join(", ")})` : "");
      const T = [];
      if (k === 0) T.push("+0: the issue cycle, the row enters its unit. A 2-cycle row issues lanes 0-15 here and lanes 16-31 at +1");
      else T.push(`+${k}: ${plural(k, "cycle")} after issue`);
      if (fwd) T.push(`fwd: the same-domain forward. A result is usable by a consumer in its own forwarding ` +
        `domain ${k} cycles after issue; each row's own value (lat) lights its chip's border`);
      if (xc) T.push(`cross-pipe: the result reaches a consumer on the other pipe ${k} cycles after issue; ` +
        `each row's own value (latx) greens its chip's bar. A row ` +
        "that crosses later (UIADD3 into a vector op) shows here in the cycle it crosses, marked +N");
      cols.push({ k, fwd, cross: xc, label, tip: T.join("\n\n") });
    }
    return { same, cross, last, cols };
  }
  function colLayout(XC, avail) {
    const n = XC.cols.length;
    const need = XC.cols.map((c) => Math.max(30, c.label.length * 8.5 * 0.6 + 8));
    let base = avail / n, big = need.map(() => false);
    for (let it = 0; it <= n; it++) {
      const nb = need.map((v) => v > base);
      const fs = need.reduce((a, v, k) => a + (nb[k] ? v : 0), 0), rest = nb.filter((b) => !b).length;
      big = nb;
      const b2 = rest ? (avail - fs) / rest : base;
      if (Math.abs(b2 - base) < 0.01) break;
      base = b2;
    }
    let wd = need.map((v, k) => (big[k] ? v : base));
    const sum = wd.reduce((a, v) => a + v, 0);
    if (sum > avail) wd = wd.map((v) => v * avail / sum);
    let off = 0;
    return XC.cols.map((c, k) => {
      const w = Math.floor(wd[k]), o = Object.assign({}, c, { off, w });
      off += w;
      return o;
    });
  }
  function lowerBound(a, v) {
    let lo = 0, hi = a.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (a[mid] < v) lo = mid + 1; else hi = mid; }
    return lo;
  }
  const unitOf = (m, i) => (m.R.u[i] >= 0 ? m.R.units[m.R.u[i]] : null);
  const unitId = (m, i) => { const u = unitOf(m, i); return u ? u.id : null; };
  const unit2Id = (m, i) => {
    const k = Array.isArray(m.R.u2) ? m.R.u2[i] : -1;
    return k >= 0 && k < m.R.units.length ? m.R.units[k].id : null;
  };
  function pipeOf(m, i) {
    const k = Array.isArray(m.R.pp) ? m.R.pp[i] : -1;
    return Array.isArray(m.R.pipes) && k >= 0 && k < m.R.pipes.length ? m.R.pipes[k] : null;
  }
  // The row's pipe name is the SASS pane's (catalog entry pp via panes.js pipeLabel); the lane stays the timing
  // law's unit, and where they differ (sm_120a BRA on CBU) the hover names the lane.
  const ISSUE_FMA = { fmaheavy: "fma-heavy", fma: "fma-lite" };
  const catName = (m, i) => { const p = pipeOf(m, i); return p && p.pipe !== "nodata" && p.label ? catLabel(p.label) : null; };
  function fmaIssue(m, i) {
    const p = pipeOf(m, i), u = unitId(m, i);
    if (!p || !/^fma/.test(String(p.label || "")) || !ISSUE_FMA[u]) return null;
    const n = unit2Id(m, i) ? "fma-dual" : ISSUE_FMA[u];
    return n === catLabel(p.label) ? null : n;
  }
  const nameFromCatalog = (m, i) => !!catName(m, i) && !fmaIssue(m, i);
  const pipeId = (m, i) => unitId(m, i) || ((pipeOf(m, i) || {}).pipe || null);
  // A row with no catalog entry reads "no pipe data" even when the law draws it on a lane.
  const noEntry = (m, i) => Array.isArray(m.R.pp) && !pipeOf(m, i);
  function pipeShort(m, i) {
    const u = unitId(m, i), u2 = unit2Id(m, i);
    const name = fmaIssue(m, i) || catName(m, i)
      || (u && !noEntry(m, i) ? (SHORT[u] || u) + (u2 ? "+" + (SHORT[u2] || u2) : "") : null);
    return name || NO_PIPE;
  }
  const nameFamily = (n) => String(n || "").toLowerCase().split(/[-(+]/)[0];
  const unitFamily = (u) => (u === "fmaheavy" ? "fma" : u);
  function laneWords(m, i) {
    const u = unitId(m, i), n = catName(m, i);
    if (!u || !n || fmaIssue(m, i)) return null;
    const st_ = (ruleOf(m, i) || {}).steer;
    if (nameFamily(n) === "alu" && u === "alu" && (m.R.flags[i] & F_CLASSB) && st_ && Array.isArray(st_.value) &&
        st_.value[0] !== "alu")
      return `this issue took the ALU sub-pipe: the ${st_.value[0] === "fmaheavy" ? "FMA-heavy datapath's lite ALU" : unitLabel(m, st_.value[0])} was busy`;
    if (nameFamily(n) === unitFamily(u)) return null;
    if (nameFamily(n) === "alu" && u === "fmaheavy")
      return "this issue took the lite ALU sub-pipe of the FMA-heavy datapath";
    return `drawn on the ${unitLabel(m, u)} lane, not its pipe`;
  }
  function pipeWords(m, i) {
    const p = pipeOf(m, i);
    if (noEntry(m, i) && unitId(m, i))
      return `${NO_PIPE} for this form: drawn on the ${unitLabel(m, unitId(m, i))} lane`;
    if (p && p.pipe === "nodata" && !unitId(m, i)) return null;
    if (!nameFromCatalog(m, i)) return null;
    const lane = laneWords(m, i);
    const tail = lane ? `\n  ${lane}` : "";
    if (p.ncu_no_pipe) return "pipe control" + tail;
    const name = p.pipe === "nopipe" ? "no execution pipe" : `pipe ${catLabelTip(p.label) || p.pipe}`;
    return name + tail;
  }
  const tbl = (m, col, table, i) => {
    const c = m.R[col], t = m.R[table];
    return Array.isArray(c) && Array.isArray(t) && c[i] >= 0 && c[i] < t.length ? t[c[i]] : null;
  };
  const relNote = (R) => (R.release && R.release.note) || R.release_note || null;
  const opName = (m, i) => (m.R.opc[i] >= 0 ? m.R.opcodes[m.R.opc[i]] : "?");
  const regName = (m, k) => (k >= 0 && k < m.R.regs.length ? m.R.regs[k] : "?");
  const destsOf = (m, i) => m.R.wr.slice(m.R.wat[i], m.R.wat[i + 1]);
  function splitDests(m, i) {
    const regs = [], preds = [];
    for (const k of destsOf(m, i)) (/^U?P[0-9T]$/.test(regName(m, k)) ? preds : regs).push(k);
    return { regs, preds };
  }
  const colOf = (m, i) => { const u = pipeId(m, i); return `var(${UCOL[u] || "--muted"})`; };
  const isEst = (m, i) => m.R.src[i] === S_TABLE || !!(m.R.flags[i] & F_EST);
  const rowNo = (i) => "#" + (i + 1 + ROW_BASE);
  function argsOf(m, i) {
    const s = String(m.text[i] || "").trim().replace(/^@!?U?P[0-9T]\s+/, "");
    const k = s.indexOf(" ");
    return k < 0 ? "" : s.slice(k + 1).replace(/\s*;\s*$/, "");
  }
  function guardOf(m, i) {
    const g = m.R.pg[i];
    return g >= 0 ? (m.R.pgn[i] ? "@!" : "@") + regName(m, g) : "";
  }
  const HARD = new Set(["CONFIRMED", "measured"]);
  function markOf(st) {
    if (!st || HARD.has(st)) return "";
    if (st === "nvidia") return "≥";      // NVIDIA's minimum: the real value is at least this
    if (st === "inferred") return "≤";    // the law's safe bound: the value is at most this
    if (st === "assumed") return "";
    return "~";
  }
  // Words only for a status that carries a mark; any other marked status reads as the estimate its ~ says.
  function statusWords(st) {
    if (!markOf(st)) return "";
    return ({ nvidia: "a minimum: the real value may be later",
              inferred: "an upper bound",
              estimate: "an estimate",
              unknown: "unknown" })[st] || "an estimate";
  }
  function tMark(m, i) {
    if (i == null || i < 0) return "";
    const f = m.R.flags[i];
    return (f & F_LOWER ? "≥" : "") + (f & F_T_EST ? "~" : "");
  }
  // `self` names row i in the words, for a hover that stands on another row.
  function tWords(m, i, self = "this row") {
    if (i == null || i < 0) return [];
    const R = m.R, f = R.flags[i], L = [];
    if (f & F_LOWER) {
      const w = m.lowerAt ? m.lowerAt[i] : -1, set = w >= 0 ? col(m, "wus", w) : -1;
      const held = w >= 0 ? col(m, "uus", w) : -1;
      const who = w === i ? self : (w >= 0 ? rowNo(w) + " " + opName(m, w) : "");
      L.push("≥ a lower bound: " + (w >= 0 && w !== i && (R.flags[w] & F_SWITCH) && swCost(R, w) < 0
        ? `after ${who} the warp switches lane group, at an unknown cost`
        : w >= 0 && w !== i && set < 0 && held < 0 && R.bank != null && bankUnknown(R, w)
        ? `${who}'s register-bank reads are unknown (${bankUnknown(R, w)}): the walk could not charge their cycles`
        : w >= 0 && w !== i && set < 0 && held < 0 && R.bank == null
        ? `no bank data (${lawsCut(R.bank_absent) || "no register-bank law for " + R.arch}): the walk charged no ` +
          `register reads their bank cycles, from ${who} on`
        : w >= 0 && held >= 0 && set < 0
        ? `${who} takes a unit ${rowNo(held)} ${opName(m, held)} holds for an unknown time`
        : w >= 0
        ? `${who} waits on a barrier` +
          (set >= 0 ? ` set by ${rowNo(set)} ${opName(m, set)}` : "") + " whose release is unknown"
        : "an earlier row waits on a barrier with an unknown release, or an unknown cost was left out") +
        "; the real cycle can only be later");
    }
    if (f & F_T_EST) {
      const first = m.estFirst ? m.estFirst[i] : -1;
      const w = first >= 0 ? whyOf(m, first) : null;
      const root = w && w.idx != null && (R.flags[w.idx] & F_EST) ? w.idx : -1;
      const cls = root >= 0 ? tbl(m, "cls", "classes", root) : null;
      L.push("~ an estimate: this cycle hangs on " + (root >= 0
        ? `${rowNo(root)} ${opName(m, root)}'s estimated release` + (cls ? ` (class ${cls})` : "")
        : "an estimated release") +
        (first >= 0 && first !== i ? `, through ${rowNo(first)}` : ""));
    }
    return L;
  }
  function cycWords(m, i, T) {
    const R = m.R, mk_ = tMark(m, i);
    const L = [`cycle ${T} · approximate: a one-warp model` +
      (mk_.includes("≥") ? ", so the real cycle can only be later." : ".")];
    const why = tWords(m, i).map((w) => w.replace(/^≥ a lower bound: /, "Lower bound: ")
      .replace(/; the real cycle can only be later$/, "").replace(/^~ an estimate: /, "Estimate: "));
    if (why.length) L.push(why.join("; ") + ".");
    if (memOk(R.mem_cycles) && Array.prototype.some.call(R.src, (s) => s === S_MEM)) L.push(memLine(R));
    return L.join("\n");
  }
  // The number comes from the reply's mem_default, never a constant here.
  function memLine(R) {
    const d = R.mem_default;
    if (R.mem_source !== "default" || !d || typeof d !== "object")
      return `32-bit global load ${R.mem_cycles} cy: wider loads add their extra cycles.`;
    if (d.from === "model")
      return `32-bit global load ${d.value} cy: the default, an estimate for ${d.arch}.`;
    return `32-bit global load ${d.value} cy: ${d.arch}'s L1 hit${d.status === "estimated" ? ", an estimate" : ""}.`;
  }
  // rdcx says why a spacing is not exact; the model then raises no flag.
  const X_LOWER = 1, X_EST = 2, X_LEAVES = 4;
  function contractEdges(m, i) {
    const R = m.R, out = [];
    if (!Array.isArray(R.rdcs) || !Array.isArray(R.rdc) || i == null || i < 0 || R.t[i] < 0) return out;
    for (let k = R.rat[i]; k < R.rat[i + 1]; k++) {
      const cs = R.rdcs[k], j = col(m, "rdw", k);
      if (!(cs >= 0) || !(j >= 0) || R.t[j] < 0) continue;
      const src = Array.isArray(R.contract_sources) ? R.contract_sources[cs] : null;
      const c = src && src !== "none" && R.rdc[k] >= 0 ? R.rdc[k] : null, rdy = col(m, "rdy", k);
      const thin = !!src && src.startsWith("thin ");
      const n = col(m, "rdcn", k), p = col(m, "rdcp", k), pn = col(m, "rdcpn", k);
      const x = Math.max(0, col(m, "rdcx", k));
      const sp = R.t[i] - R.t[j], obs = rdy >= 0 ? rdy - R.t[j] : null;
      // Only a silicon observation is flagged; an inferred bound is just drawn.
      const st = stat(m, col(m, "rds", k)), seen = HARD.has(st);
      out.push({ k, j, name: regName(m, R.rd[k]), sp, src, c, thin, n: n >= 0 ? n : null, obs, st, seen, x,
                 p: p >= 0 ? p : null, pn: pn >= 0 ? pn : null,
                 pthin: p >= 0 && !(pn >= ((R.contract || {}).min_reads || 30)),
                 mark: (x & X_LOWER ? "≥" : "") + (x & X_EST ? "~" : ""),
                 bc: !x && !thin && c != null && sp < c, bo: !x && seen && obs != null && sp < obs,
                 bp: !x && p != null && sp < p && !(c != null && sp < c) });
    }
    return out;
  }
  function edgeWords(m, e) {
    const L = [`${e.name} ← ${rowNo(e.j)} ${opName(m, e.j)}: spacing ${e.mark}${e.sp}` +
      ` · NVIDIA's contract ${e.c != null ? e.c + (e.thin ? " (few samples)" : "") : "none"}` +
      (e.p != null ? ` · NVIDIA's smallest at this operand ${e.p}${e.pthin ? " (few samples)" : ""}` : "") +
      (e.obs == null ? " · latency unknown" : ` · latency ${e.seen ? "" : markOf(e.st)}${e.obs}` +
        (e.seen ? "" : " (a bound, never flagged)"))];
    if (e.bc) L.push("✗ " + BELOW_CONTRACT);
    if (e.bo) L.push("✗ " + BELOW_OBSERVED);
    if (e.bp) L.push(`ℹ below NVIDIA's smallest at this operand (${e.p}): information, not a flag`);
    if (e.x & X_LEAVES) L.push("not flagged: a row between always leaves the straight line (an unguarded EXIT or " +
      "unconditional BRA), so this read is not reached from its producer by falling through");
    else if (e.x & X_LOWER) L.push("not flagged: the spacing is a lower bound");
    else if (e.x & X_EST) L.push("not flagged: the spacing is an estimate");
    else if (e.thin && e.c != null && e.sp < e.c) L.push("not flagged: the contract has few samples");
    return L;
  }
  function belowWords(m, i, which) {
    const es = contractEdges(m, i).filter((e) => e[which]);
    return (which === "bc" ? BELOW_CONTRACT : BELOW_OBSERVED) + "\n\n" +
      es.map((e) => edgeWords(m, e)[0]).join("\n");
  }
  const stat = (m, k) => (Array.isArray(m.R.statuses) && k >= 0 && k < m.R.statuses.length ? m.R.statuses[k] : null);
  const col = (m, name, i) => (Array.isArray(m.R[name]) ? m.R[name][i] : -1);
  // The walk's own barrier releases (bw / br, -1 unknown); a reply without them says nothing, never a stand-in.
  const wbRelease = (m, j) => (Array.isArray(m.R.bw) && m.R.bw[j] >= 0 ? m.R.t[j] + m.R.bw[j] : null);
  const rbRelease = (m, j) => (Array.isArray(m.R.br) && m.R.br[j] >= 0 ? m.R.t[j] + m.R.br[j] : null);
  // An unknown release stays pending until a row that waits on it issues.
  function sbIntervals(m) {
    if (m.sb) return m.sb;
    const R = m.R, iv = [[], [], [], [], [], []];
    const waiters = [[], [], [], [], [], []];
    for (const j of m.ord) for (let b = 0; b < 6; b++) if (R.wait[j] >> b & 1) waiters[b].push(R.t[j]);
    const add = (b, j, rel, kind) => {
      if (!(b >= 0 && b < 6)) return;
      let e = rel, unknown = false;
      if (e == null) {
        unknown = true;
        const w = waiters[b], a = lowerBound(w, R.t[j] + 1);
        e = a < w.length ? w[a] : Infinity;
      }
      // An unmeasured read release is bounded by the write release (sources are read first).
      const bound = !unknown && kind === "read" && !!(R.flags[j] & F_RREL_BOUND);
      iv[b].push({ s: R.t[j], e, idx: j, kind, unknown, bound });
    };
    for (const j of m.ord) {
      if (R.wb[j] !== NO_BAR) add(R.wb[j], j, wbRelease(m, j), "write");
      if (R.rb[j] !== NO_BAR) add(R.rb[j], j, rbRelease(m, j), "read");
    }
    return (m.sb = iv);
  }
  const ULABEL = { fmaheavy: "FMA heavy", fma: "FMA lite", alu: "ALU", uniform: "Uniform", xu: "XU (MUFU)",
                   fp64: "fp64", tensor: "Tensor", lsu: "LSU", adu: "ADU", cbu: "CBU (branch)", tex: "TEX", misc: "misc" };
  function unitLabel(m, id) {
    const k = m.uix[id];
    const u = k != null ? m.R.units[k] : null;
    return (u && u.label && u.label !== id ? u.label : ULABEL[id]) || id || "unknown unit";
  }
  // A row's issue line: its issue cycle (and how far it is from T), its pipe and how long it keeps it busy.
  function issueLine(m, i, T) {
    const R = m.R;
    return `issue cycle ${tMark(m, i)}${R.t[i]}` + (T != null && T !== R.t[i] ? ` (${sgn(R.t[i] - T)} from cycle ${T})` : "") +
      ` · pipe ${pipeShort(m, i)}` + (R.busy[i] ? ` · busy ${plural(R.busy[i], "cycle")}` : "");
  }
  // A row's caption, the first two lines of its hover (rowTip), which the SM Latency Model's facts view shows: the row and
  // its text, then that it never runs, or its issue line.
  function rowCaption(m, i, T) {
    return [`${rowNo(i)}  ${String(m.text[i] || opName(m, i)).trim()}`,
            m.R.flags[i] & F_UNREACHABLE ? neverWords(m) : issueLine(m, i, T)];
  }
  function rowTip(m, i, T) {
    const R = m.R, L = rowCaption(m, i, T);
    if (R.flags[i] & F_UNREACHABLE) L.push(issueLine(m, i, T));
    const id = unitId(m, i);
    if (isHalf(m, i)) L.push("  " + HALF_WORDS);
    else if (occOf(m, i) > 2) L.push("  " + partWords(occOf(m, i)));
    else if (drawnFixed(m, i) && !R.busy[i]) L.push("  busy unknown (no half-warp split drawn)");
    const pw = pipeWords(m, i);
    if (pw) L.push(pw);
    for (const w of tWords(m, i)) L.push("  " + w);
    const ce = contractEdges(m, i);
    if (ce.length) {
      L.push("reads of fixed-latency results (spacing: issue cycles after the producer):");
      for (const e of ce) for (const w of edgeWords(m, e)) L.push("  " + w);
    }
    if (drawnFixed(m, i)) {
      const pd = col(m, "pdat", i), pgd = col(m, "pgrd", i), lf = col(m, "lf", i);
      const { regs, preds } = splitDests(m, i);
      const nm = (ks) => ks.map((k) => regName(m, k)).join(", ");
      if (id === "tensor") L.push(`row-half 0 lands at +${R.lat[i]}, row-half 1 at +${R.latx[i]}`);
      else {
        const asReg = pd >= 0 ? regs : regs.concat(preds);
        if (asReg.length || !preds.length)
          L.push(`${asReg.length ? nm(asReg) + ": " : ""}` + (R.lat[i] >= 0
            ? `usable at ${classFixed(m, i) ? "~" : ""}+${R.lat[i]} in its domain` +
              (R.latx[i] >= 0 ? `, +${R.latx[i]} across` : "")
            : "when it is usable is not known"));
        if (preds.length && pd >= 0) {
          const pst = stat(m, col(m, "pst", i));
          L.push(`${nm(preds)} (a predicate): read as data at ${markOf(pst)}+${pd}, ` +
            `as a guard at +${pgd >= 0 ? pgd : "?"}`);
        }
      }
      if (lf >= 0) L.push(`to a far consumer: +${lf}`);
      // the scoreboard this row sets frees where the walk freed it (bw, else br for a read barrier alone)
      const own = R.wb[i] !== NO_BAR ? R.bw : R.rb[i] !== NO_BAR ? R.br : null;
      if (own) L.push(Array.isArray(own) && own[i] >= 0 ? `its scoreboard frees at ${classFixed(m, i) ? "~" : ""}+${own[i]}`
        : "when its scoreboard frees is not known");
    } else if (R.lat[i] >= 0) {
      L.push(`write barrier clears at +${R.lat[i]} (cycle ${R.t[i] + R.lat[i]})`);
      if (R.src[i] === S_MEM) L.push(`  ℹ a global load: ${R.lat[i]} cycles from the global-load box`);
    }
    if (R.rrel[i] >= 0) L.push(`read barrier clears at +${R.rrel[i]} (cycle ${R.t[i] + R.rrel[i]})`);
    const id2 = unit2Id(m, i);
    if (id2) L.push(`holds ${unitLabel(m, id)} and ${unitLabel(m, id2)} together`);
    const sub = tbl(m, "sub", "subpipes", i);
    if (sub) L.push(`sub-pipe: ${subLabel(sub)}`);
    const rule = R.pipe_map && Array.isArray(R.pipe_map.rules) && Array.isArray(R.rule) && R.rule[i] >= 0
      ? R.pipe_map.rules[R.rule[i]] : null;
    const share = rule && rule.warp_cadence ? ` per SM (one warp alone ${R.busy[i]} cy)` : "";
    // the class name without its counter note ("CBU (NCU label only)", "branch (no pipe counter)")
    const cls = rule ? pipeClassName(rule.class) : "";
    if (rule) L.push(`pipe map: ${cls} · ${rule.busy != null ? rule.busy + " cy" : "cycles unknown"}${share}` + (rule.slots > 1 ? ` · ${rule.slots} issue slots` : "") +
      ` · ${(rule.units || []).join(rule.mode === "both" ? " + " : " or ")}`);
    if (isEst(m, i)) {
      const cls = tbl(m, "cls", "classes", i);
      L.push("~ an estimate" + (cls ? ` (class ${cls})` : ""));
    }
    if (R.flags[i] & F_REL_UNKNOWN) L.push("its barrier release is unknown");
    if (R.flags[i] & F_RREL_BOUND) {
      const rb = rbRelease(m, i);
      L.push(rb != null ? `read barrier clears by cycle ${rb} at the latest (+${rb - R.t[i]})`
        : "read barrier: bounded above by the write release (the sources are read first)");
    }
    if (R.flags[i] & F_WAIT_UNKNOWN) L.push("waits on a barrier with an unknown release: its issue cycle is a lower bound");
    if (R.flags[i] & F_CLASSB) L.push(id === "alu"
      ? "class B: steered between the FMA-heavy datapath's lite ALU and the ALU (this issue: the ALU); " +
        "forwards in the FMA domain"
      : "class B: steered to the FMA side; forwards in the FMA domain");
    if (R.flags[i] & F_UNKNOWN_UNIT) {
      const p = pipeOf(m, i);
      // pipeWords already said "no execution pipe" when the catalog names the form
      const w = !p || p.pipe === "nodata" ? "no pipe data for this opcode"
        : p.pipe === "nopipe" ? (pw ? null : "no execution pipe")
        : "no unit timing for this opcode: drawn at issue only";
      if (w) L.push(w);
    }
    if (T != null && !(R.flags[i] & F_UNREACHABLE)) {
      const s = statusAt(m, i, T);
      if (s) L.push("at cycle " + T + ": " + s);
    }
    return L.join("\n");
  }
  function statusAt(m, i, T) {
    const R = m.R, k = T - R.t[i];
    if (k < 0) return `issues in ${plural(-k, "cycle")}`;
    if (k === 0) return "issuing";
    if (drawnFixed(m, i) && R.lat[i] < 0)
      return k < m.xc.last + occOf(m, i) - 1 ? `${plural(k, "cycle")} after issue; when its result is usable is not known` : "done";
    const end = Math.max(R.lat[i], R.latx[i], R.rrel[i], 0);
    if (k >= end) return "done";
    if (drawnFixed(m, i)) {
      if (k >= R.lat[i]) return `${k} cycles after issue: result usable in its domain`;
      return `${k} cycle${k === 1 ? "" : "s"} after issue`;
    }
    const pct = R.lat[i] > 0 ? Math.round(100 * k / R.lat[i]) : null;
    return `in flight, ${k} of ${R.lat[i] >= 0 ? R.lat[i] : "?"} cycles` + (pct != null ? ` (${pct}%)` : "");
  }

  function scene(m, T) {
    const R = m.R, S = { T, D: m.D, sample: m.sample };
    const lo = lowerBound(m.tOrd, T - m.W - 1), hi = lowerBound(m.tOrd, T + m.D + 1);
    const win = m.ord.slice(lo, hi);
    const iAt = lowerBound(m.tOrd, T);
    S.issue = iAt < m.ord.length && m.tOrd[iAt] === T ? m.ord[iAt] : null;
    S.next = S.issue == null && iAt < m.ord.length ? m.ord[iAt] : null;
    S.prev = iAt > 0 ? m.ord[iAt - 1] : null;
    S.fe = [];
    for (const j of win) {
      const d = R.t[j] - T;
      if (d >= 1 && d <= m.D) S.fe.push({ idx: j, d });
    }
    S.guard = null;
    if (m.sample != null) {
      const g = S.fe.find((f) => f.d === m.sample);
      if (g && R.pg[g.idx] >= 0) {
        const w = col(m, "gwr", g.idx), gr = col(m, "grdy", g.idx);
        const ready = gr >= 0 ? gr : null, need = ready != null ? ready - m.sample : null;
        S.guard = { idx: g.idx, reg: regName(m, R.pg[g.idx]), neg: !!R.pgn[g.idx], producer: w,
                    ready, need, status: stat(m, col(m, "gst", g.idx)),
                    ok: w < 0 ? null : need != null ? need <= T : null };
      }
    }
    S.lanes = {};
    for (const id of FIXED_LANES) S.lanes[id] = { gate: null, stages: [], cross: [] };
    S.xu = []; S.flight = [];
    const xuK = m.uix.xu, XC = m.xc;
    for (const j of win) {
      const k = T - R.t[j];
      if (k < 0) continue;
      const id = unitId(m, j), id2 = unit2Id(m, j);
      for (const lid of [id, id2]) {
        if (!lid || !S.lanes[lid] || !R.busy[j] || k >= R.busy[j]) continue;
        const g = S.lanes[lid].gate;
        if (!g || R.t[j] + R.busy[j] > g.until) S.lanes[lid].gate = { idx: j, until: R.t[j] + R.busy[j], k };
      }
      const pair = isHalf(m, j), N = occOf(m, j);
      if (id && S.lanes[id] && drawnFixed(m, j)) {
        for (let p = 0; p < N && k - p >= 0; p++) {
          const c = k - p, half = pair ? p : null, part = !pair && N > 1 ? p : null;
          if (c < XC.last) {
            S.lanes[id].stages.push({ idx: j, k, col: c, half, part });
            if (id2 && S.lanes[id2]) S.lanes[id2].stages.push({ idx: j, k, col: c, half, part, also: true });
          } else if (R.latx[j] >= XC.last && c <= R.latx[j]) {
            S.lanes[id].cross.push({ idx: j, k: c, half, part });
            if (id2 && S.lanes[id2]) S.lanes[id2].cross.push({ idx: j, k: c, half, part, also: true });
          }
        }
        continue;
      }
      if (xuK != null && R.u[j] === xuK) {
        const end = Math.max(R.lat[j], R.busy[j], 1);
        if (k < end) S.xu.push({ idx: j, k, busy: R.busy[j], lat: R.lat[j], rrel: R.rrel[j] });
        continue;
      }
      // In flight until its barrier clears and while it holds its unit (REDG.F64 holds the LSU 19 cycles, its read barrier clears at 16).
      const end = R.lat[j] >= 0 ? Math.max(R.lat[j], R.latx[j]) : R.rrel[j];
      const held = R.busy[j] > 0 ? R.busy[j] : 0;
      if (end > 0 && k < Math.max(end, held))
        S.flight.push({ idx: j, unit: pipeId(m, j), k, end, held, lat: R.lat[j], latx: R.latx[j], rrel: R.rrel[j],
                        est: isEst(m, j), mma: id === "tensor" && R.latx[j] >= 0, pair });
      else if (end <= 0 && (k === 0 || k < held))
        // No result and no barrier (BRA, EXIT, BSSY, guard off): drawn at issue so every row shows its pipe.
        S.flight.push({ idx: j, unit: pipeId(m, j), k, end: 1, held, lat: -1, latx: -1, rrel: -1,
                        est: false, mma: false, issue: true });
    }
    S.wb = [];
    for (const j of win) {
      const all = destsOf(m, j);
      if (!all.length || R.t[j] > T) continue;
      const k = T - R.t[j], fixed = drawnFixed(m, j), mma = unitId(m, j) === "tensor";
      const pd = col(m, "pdat", j), pgd = col(m, "pgrd", j);
      const { regs, preds } = splitDests(m, j);
      const at = new Map();
      const add = (kind, ks) => { if (ks.length) at.set(kind, (at.get(kind) || []).concat(ks)); };
      if (!fixed) { if (R.lat[j] === k) add("release", all); }
      else if (mma) {
        const half = Math.ceil(all.length / 2);
        if (R.lat[j] === k) add("lo", all.length > 1 ? all.slice(0, half) : all);
        if (R.latx[j] === k && all.length > 1) add("hi", all.slice(half));
      } else {
        const asReg = pd >= 0 ? regs : regs.concat(preds);
        if (R.lat[j] === k) add("same", asReg);
        else if (R.latx[j] === k) add("cross", asReg);
        if (pd >= 0 && preds.length) {
          if (pd === k) add("pdata", preds);
          if (pgd === k) add("pguard", preds);
        }
      }
      for (const [kind, ks] of at) S.wb.push({ idx: j, regs: ks, kind });
    }
    S.sb = [];
    const IV = sbIntervals(m);
    for (let b = 0; b < 6; b++) {
      const s = { b, pending: false, until: null, idx: null, kind: null, unknown: false, bound: false };
      for (const v of IV[b]) {
        if (v.s > T || v.e <= T) continue;
        if (!s.pending || v.e > s.until)
          Object.assign(s, { pending: true, until: v.e, idx: v.idx, kind: v.kind, unknown: v.unknown, bound: v.bound });
      }
      if (s.until === Infinity) s.until = null;
      S.sb.push(s);
    }
    S.pred = m.preds.map((p) => {
      if (p.k < 0) return { name: p.name, idx: null };
      const w = m.writers.get(p.k) || [];
      let j = -1;
      for (let a = w.length - 1; a >= 0; a--) if (R.t[w[a]] >= 0 && R.t[w[a]] <= T) { j = w[a]; break; }
      if (j < 0) return { name: p.name, idx: null, seen: true };
      const pd = col(m, "pdat", j), pgd = col(m, "pgrd", j);
      const ready = pd >= 0 ? R.t[j] + pd : null;
      const guard = pgd >= 0 ? R.t[j] + pgd : null;
      const dst = stat(m, col(m, "pst", j));
      const state = ready == null ? "unknown" : T < ready ? "pending" : guard != null && T < guard ? "readable" : "guard";
      return { name: p.name, idx: j, ready, guard, state, dst, mark: markOf(dst) };
    });
    S.ops = [];
    S.why = null;
    S.oc = null;
    const i = S.issue;
    if (i != null) {
      const seen = new Set();
      for (let k = R.rat[i]; k < R.rat[i + 1]; k++) {
        const reg = R.rd[k];
        if (seen.has(reg)) continue;
        seen.add(reg);
        const name = regName(m, reg);
        if (/^(RZ|PT|URZ|UPT)$/.test(name)) continue;
        const w = col(m, "rdw", k), rdy = col(m, "rdy", k);
        S.ops.push({ reg, name, k, idx: w >= 0 ? w : null, ready: rdy >= 0 ? rdy : null,
                     status: stat(m, col(m, "rds", k)), why: col(m, "rdn", k) });
      }
      S.why = whyOf(m, i);
      S.oc = collector(m, i);
    }
    S.fill = m.fill ? m.fill.filter((f) => f.lo <= T && T <= f.hi)
      .sort((p, q) => (q.idx === S.issue) - (p.idx === S.issue) || p.hi - q.hi || p.idx - q.idx) : null;
    return S;
  }

  function unknownWaits(m, i) {
    const R = m.R, out = [];
    if (!(R.flags[i] & F_WAIT_UNKNOWN)) return out;
    const j = col(m, "wus", i);
    if (j >= 0) {
      for (let b = 0; b < 6; b++)
        if ((R.wait[i] >> b & 1) && (R.wb[j] === b || R.rb[j] === b)) out.push(b);
      if (out.length) return out;
    }
    const IV = sbIntervals(m);
    for (let b = 0; b < 6; b++) {
      if (!(R.wait[i] >> b & 1)) continue;
      let last = null;
      for (const v of IV[b]) if (v.s < R.t[i] && (!last || v.s >= last.s)) last = v;
      if (last && last.unknown) out.push(b);
    }
    return out;
  }
  const BIND_NAMES = ["start", "gap", "sb", "unit", "bank", "ctl"];
  const bindName = (m, i) => BIND_NAMES[m.R.bind[i]] || "?";
  // `self` names row i in the long words, for a hover that stands on another row.
  function whyOf(m, i, self = "this row") {
    const R = m.R, b = R.bind[i];
    const p = (() => { const a = lowerBound(m.tOrd, R.t[i]); return a > 0 ? m.ord[a - 1] : null; })();
    // short enough for a docked pane's ISSUE card (about 20 characters); the hover keeps the long form
    if (b === B_START) return { kind: "start", text: "the first row", long: "the first row of the walk", idx: null };
    if (b === B_GAP && p != null) {
      const y0 = R.stall[p] === 1 && R.y[p] === 0;
      return { kind: "gap", idx: p, text: `${rowNo(p)}'s gap: stall ${R.stall[p]}` + (y0 ? " + raw yield 0" : "") };
    }
    if (b === B_BARRIER) {
      let best = null;
      const IV = sbIntervals(m);
      for (let s = 0; s < 6; s++) {
        if (!(R.wait[i] >> s & 1)) continue;
        for (const v of IV[s]) if (!v.unknown && v.s < R.t[i] && v.e === R.t[i]) best = { sb: s, idx: v.idx, kind: v.kind, bound: v.bound };
      }
      if (best) return { kind: "barrier", idx: best.idx, sb: best.sb,
        text: `SB${best.sb} cleared by ${rowNo(best.idx)}`,
        long: `SB${best.sb} cleared: ${rowNo(best.idx)} ${opName(m, best.idx)}'s ${best.kind} barrier released at cycle ${R.t[i]}` +
          (best.bound ? " at the latest (bounded by its write release)" : "") };
      return { kind: "barrier", idx: null, text: "a scoreboard it waits on cleared" };
    }
    if (b === B_UNIT) {
      // Any unit this row holds (u, u2), held by an earlier row as its u or u2 and freed exactly at this issue.
      const mine = [R.u[i], col(m, "u2", i)].filter((k) => k >= 0);
      const lo = lowerBound(m.tOrd, R.t[i] - m.W - 1), hi = lowerBound(m.tOrd, R.t[i]);
      const rule = R.pipe_map && Array.isArray(R.pipe_map.rules) && col(m, "rule", i) >= 0
        ? R.pipe_map.rules[col(m, "rule", i)] : null;
      const steered = rule && rule.mode !== "both" && Array.isArray(rule.units) && rule.units.length > 1
        ? rule.units.filter((x) => x !== unitId(m, i)) : [];
      const also = steered.length ? `; its other datapath${steered.length > 1 ? "s" : ""} (` +
        steered.map((x) => unitLabel(m, x)).join(", ") + ") busy too" : "";
      for (let a = hi - 1; a >= lo; a--) {
        const j = m.ord[a];
        if (R.t[j] + R.busy[j] !== R.t[i]) continue;
        const held = [R.u[j], col(m, "u2", j)].find((k) => k >= 0 && mine.includes(k));
        if (held == null) continue;
        const name = unitLabel(m, R.units[held].id);
        return { kind: "unit", idx: j, unit: R.units[held].id, text: `${name} held by ${rowNo(j)} (${R.busy[j]} cy)`,
                 long: `${name} was busy: ${rowNo(j)} ${opName(m, j)} held it ${plural(R.busy[j], "cycle")}${also}` };
      }
      const names = mine.map((k) => unitLabel(m, R.units[k].id)).join(" / ");
      return { kind: "unit", idx: null, text: `${names || "its unit"} was busy`, long: `${names || "its unit"} was busy${also}` };
    }
    const second = ((R.btip || [])[i] || {}).blocked_by_second;
    if (b === B_BANK && Array.isArray(second) && second.length) {
      const owners = [...new Set(second.map((c) => c.row))];
      const reads = [...new Set(second.map((c) => `${rowNo(c.row)} re-reads ${c.reg}`))];
      const c = bankCyc(R, i);
      return { kind: "bank", idx: owners[0],
        text: `${owners.map(rowNo).join(", ")}'s second half-row: +${c == null ? "?" : c} cy`,
        long: `${reads.join(", ")} in its second half-row; ${self} carries ` +
          `${c == null ? "unknown" : c} bank-wait cycle${c === 1 ? "" : "s"}` };
    }
    if (b === B_BANK && p != null && Array.isArray(R.bhold) && R.bhold[i] >= 0) {
      const q = R.bhold[i], w = R.bwait[i];
      return { kind: "bank", idx: q, text: `${rowNo(q)}'s register reads: +${w} cy`,
               long: `the operand collectors still held ${rowNo(q)}'s register reads: ${self} waited ` +
                 `${plural(w, "cycle")}` };
    }
    if (b === B_BANK && p != null) {
      // A row that reads no register file does not wait for an earlier row's reads.
      let q = p;
      for (let a = lowerBound(m.tOrd, R.t[i]) - 1; a >= 0 && !(R.conf[q] > 0) && R.t[m.ord[a]] >= R.t[i] - 64; a--)
        q = m.ord[a];
      if (!(R.conf[q] > 0)) q = p;
      const c = bankCyc(R, q);
      if (c == null)
        return { kind: "bank", idx: q, text: `${rowNo(q)}'s bank conflict: ? cy`,
                 long: `${rowNo(q)}'s register reads: bank cycles unknown (${bankWhyUnknown(R, q, "that row")})` };
      return { kind: "bank", idx: q, text: `${rowNo(q)}'s bank conflict: +${c} cy`,
               long: `${rowNo(q)}'s register reads: +${c} bank-conflict cycle${c === 1 ? "" : "s"}` +
                 (q === p ? " on its gap" : `, held until ${self}, the next that reads the register file`) };
    }
    // BSSY interval: the previous timed BSSY, not the previous row, holds the next BSSY / BSYNC / barrier (control.bssy_interval).
    const sp = (R.control && R.control.spellings) || {};
    const ivForms = (sp.forms && sp.forms.bssy_interval) || ["BSSY"];
    const ivHolds = (sp.holds && sp.holds.bssy_interval) || ivForms;
    if (b === B_CONTROL && p != null && ivHolds.includes(opName(m, i))) {
      const iv = R.control && typeof R.control.bssy_interval === "number" ? R.control.bssy_interval : 4;
      let q = null;
      for (let a = lowerBound(m.tOrd, R.t[i]) - 1; a >= 0; a--) {
        const j = m.ord[a];
        if (ivForms.includes(opName(m, j)) && !(R.pg && R.pg[j] >= 0)) { q = j; break; }
      }
      const sync = opName(m, i).startsWith("BSYNC");
      if (q != null && R.t[q] + iv === R.t[i] && (p === q || !/^(BSYNC|WARPSYNC)\b/.test(opName(m, p))))
        return { kind: "gap", idx: q, text: `${rowNo(q)} BSSY: ${iv} cycles ${sync ? "before a BSYNC" : "between BSSYs"}`,
                 long: `${rowNo(q)} ${opName(m, q)}: a ${sync ? "BSYNC" : "BSSY"} issues at least ${iv} cycles after the previous BSSY` };
    }
    if (b === B_CONTROL && p != null && (R.flags[p] & F_SWITCH) && swCost(R, p) >= 0)
      return { kind: "gap", idx: p, text: `${rowNo(p)} group switch: ${swCost(R, p)} cy`,
               long: `${rowNo(p)} ${opName(m, p)}: ` + switchWords(m, p) };
    if (b === B_CONTROL && p != null)
      return { kind: "gap", idx: p, text: `${rowNo(p)} ${opName(m, p)}'s own cost`,
               long: `${rowNo(p)} ${opName(m, p)}: a control-flow row's cost to the next row` };
    return { kind: "gap", idx: p, text: "the previous row's gap" };
  }

  // The SASS pane's lat column (sasslat.js): for each row the walk issued, the cycles from its issue to the next one's,
  // and that next row, so a gap sits on the row whose stall count covers it and equals that count where nothing else
  // holds the next row. The gaps add up from the first issue to the last. The last row that runs has no next one, and a
  // row the walk never issued (t < 0) or the padding after the last EXIT has no gap: -1. `waited` is true where
  // something other than this row's own issue gap set the next issue (a scoreboard, a unit, a register bank, a
  // control-flow cost), and `total` is the last issue cycle of a row that runs.
  function issueGaps(m) {
    if (m.gaps) return m.gaps;
    const R = m.R, gap = new Array(m.n).fill(-1), next = new Array(m.n).fill(-1), waited = new Array(m.n).fill(false);
    const runs = m.ord.filter((i) => !(R.flags[i] & F_UNREACHABLE));
    runs.slice(1).forEach((q, a) => {
      const i = runs[a];
      next[i] = q;
      gap[i] = R.t[q] - R.t[i];
      waited[i] = R.bind[q] !== B_START && R.bind[q] !== B_GAP;
    });
    return (m.gaps = { gap, next, waited, total: runs.length ? R.t[runs[runs.length - 1]] : 0 });
  }

  // Bank column words for row i (docs/PIPELINE_VIEW.md "Drawing it"); the SASS pane's column shows the same.
  const readsGpr = (R, i) => Array.isArray(R.rat) && Array.isArray(R.rd) && Array.isArray(R.regs) &&
    R.rd.slice(R.rat[i], R.rat[i + 1]).some((x) => /^R\d+$/.test(R.regs[x] || ""));
  const bankUnknown = (R, i) => (Array.isArray(R.btip) && R.btip[i] && R.btip[i].unknown) || null;
  // The serve's bank cycles of row i (its bcy, pipecells.py), null when unknown (no bank data, an unsettled row): never
  // the model's padded 0.
  const bankCyc = (R, i) => (R && Array.isArray(R.bcy) && typeof R.bcy[i] === "number" ? R.bcy[i] : null);
  // The serve's bank_absent minus its list of the laws on hand.
  function lawsCut(w) { return w == null ? w : String(w).replace(/ \(laws: [^)]*\)/, ""); }
  // A pipe-map class without the law's notes on how it was found ("CBU (NCU label only)", "(not measured)").
  function pipeClassName(c) { return String(c || "").replace(/\s*\((?:NCU label only|no pipe counter|not measured)\)/g, ""); }
  // Why row i's bank cycles are unknown, in words (null when they are known).
  function bankWhyUnknown(R, i, self = "this row") {
    if (bankCyc(R, i) != null) return null;
    if (!R) return "no pipeline answer";
    if (R.bank == null) return "no bank data for this listing: " + (lawsCut(R.bank_absent) ||
      `no register-bank law for ${R.arch || "this arch"}`);
    const bt = Array.isArray(R.btip) ? R.btip[i] : null;
    if (bt && typeof bt === "object" && bt.unknown != null && bt.unknown !== false)
      return lawsCut(`the bank model cannot settle ${self}'s reads: ` + bt.unknown);
    return `the reply has no bank cycles for ${self}`;
  }
  // The row's bank words hold a doubt: a reuse hit that is not guaranteed, a stale read, a row the model cannot
  // settle, or an early read not proven for want of knowledge (PF_DOUBT; the other reasons are known facts, such as
  // a slot the previous row takes). Such a cell keeps its tip shown (sassbank.js), because it says why its count
  // may be wrong. tests/test_sasspipe_ui.py sorts every reason pipebank.py can give into one side or the other.
  const PF_DOUBT = new Set(["issue_prev_control", "issue_wait", "issue_unit_unknown", "issue_lower_here",
                            "issue_unit_shift", "issue_shift", "ready_shift", "outside_law", "unknown_row",
                            "readiness_unknown", "written_later", "unknown", "collector_unknown"]);
  function bankDoubt(R, i) {
    if (!R || !Array.isArray(R.be) || !(i >= 0 && i < R.be.length)) return false;
    const bt = (R.btip && R.btip[i]) || {};
    if (bt.unknown || (bt.reuse || []).some((h) => !h.guaranteed)) return true;
    if (bt.collection && Object.values(bt.collection.banks || {}).some((b) => b.status === "unknown")) return true;
    if ((bt.pf || []).some((pf) => !pf.ok && PF_DOUBT.has(pf.why))) return true;
    return (R.bank && Array.isArray(R.bank.hazards) ? R.bank.hazards : []).some((h) => h.row === i || h.set_at === i);
  }
  function bankTip(R, i) {
    if (!R || !Array.isArray(R.be) || !(i >= 0 && i < R.be.length)) return "";
    if (R.be[i] < 0 && R.bo[i] < 0) {
      const u = bankUnknown(R, i);
      return u ? (R.btx[i] || "bank reads unknown: " + u) + "\n\nthe bank model cannot settle this row's reads: no count, " +
        "no class, no fill" : "";
    }
    // A section's reply counts its rows from section.lo, and the hover names the function's rows. The base comes from
    // R itself, not model()'s ROW_BASE, because sassbank.js asks for this hover without drawing a model.
    const base = R.section ? R.section.lo : 0;
    const row = (j) => "#" + (base + j + 1) + (Array.isArray(R.opc) && R.opc[j] >= 0 ? " " + R.opcodes[R.opc[j]] : "");
    const reg = (k) => (k >= 0 && k < R.regs.length ? R.regs[k] : "?");
    const whyW = (id) => { const w = (R.bank_why || []).find((x) => x.id === id); return w ? w.words : id; };
    const bt = R.btip[i] || {};
    const c1 = new Set(Array.isArray(bt.cycle1) ? bt.cycle1 : []);
    const L = [];
    if (R.btx[i]) L.push(R.btx[i]);
    // the registers per bank: a register's bank is its number's parity
    const per = [[], []];
    for (let k = R.rat[i]; k < R.rat[i + 1]; k++) {
      const f = R.cfs[k];
      if (f !== CF_FILE && f !== CF_ANYWAY) continue;
      const nm = reg(R.rd[k]), num = parseInt((/\d+/.exec(nm) || ["0"])[0], 10);
      per[num % 2].push(nm + (c1.has(nm) ? " (2nd read cycle)" : "") + (f === CF_ANYWAY ? " (read anyway: a yield row)" : ""));
    }
    if (Array.isArray(bt.first_reads)) {
      per[0] = bt.first_reads.filter((r) => Number(r.slice(1)) % 2 === 0);
      per[1] = bt.first_reads.filter((r) => Number(r.slice(1)) % 2 === 1);
    }
    L.push(`reads: even ${per[0].join(", ") || "none"} · odd ${per[1].join(", ") || "none"}`);
    if (Array.isArray(bt.rereads) && bt.rereads.length)
      L.push(`second half-row at +2: re-reads ${bt.rereads.join(", ")}, without reuse`);
    for (const cause of bt.blocked_by_second || [])
      L.push(`row ${base + cause.row + 1}'s second half-row re-reads ${cause.reg} in the ${cause.bank ? "odd" : "even"} bank`);
    for (const h of bt.reuse || [])
      L.push(`reuse hit: ${h.reg} from port ${h.port}, set by ${h.set >= 0 ? row(h.set) : "an unknown row"}: ` +
        (h.guaranteed ? "guaranteed (no deschedule between can lose it)"
          : "not guaranteed: " + whyW(h.why) + (h.row >= 0 ? ` (${row(h.row)})` : "")));
    if (!bt.collection && R.bpv[i] >= 0) L.push(`the stall-1 rule looked at the previous row: ${row(R.bpv[i])}`);
    for (const pf of bt.pf || [])
      L.push(pf.ok ? `${pf.bank} bank free on the prior S1: ${pf.reg} read in cycle ${pf.at} (the previous row's)`
        : `${pf.bank} bank, no early read proven: ${whyW(pf.why)}` + (pf.row >= 0 ? ` (in the way: ${row(pf.row)})` : ""));
    if (bt.collection && (!Array.isArray(bt.rereads) || bt.collection.mode === "operand_entries")) {
      const c = bt.collection, offset = c.display_offset || 0;
      if (c.mode === "operand_entries") {
        L.push(`operand collection: first attempt ${c.start + offset}, consumption ${c.consume + offset}; ` +
          `demand visibility ${c.visible + offset} (modeled coordinates)`);
        for (const r of c.reads || []) {
          const ports = (r.ports || []).map((p) => "ABCD"[p] || "?").join("/");
          const before = (r.previous || []).map(row).join(", ");
          L.push(`R${r.register}, operand ${ports}, ${r.bank ? "odd" : "even"}: ` +
            `RF read ${r.cycle + offset}, needed ${r.need + offset}` +
            (before ? `; entry previously consumed by ${before}` : "; no earlier consumer in this region"));
        }
        for (const [bank, info] of Object.entries(c.banks || {})) {
          const name = +bank ? "odd" : "even";
          if (info.status === "visibility") {
            const four = (info.four || {}).status;
            L.push(`${name}: an earlier legal placement exists; four-instruction visibility ` +
              (four === "feasible" ? "would suffice" : four === "impossible" ? "is still insufficient" : "is not proven"));
          } else if (info.status === "unavoidable") {
            const p = info.unbounded;
            L.push(`${name}: ${p.required_reads} required reads, ${p.available_cycles} available cycles ` +
              `(${p.cycles.map((v) => v + 1 + offset).join(", ") || "none"}); visibility is relaxed`);
            for (const d of p.demands.slice(0, 8))
              L.push(`  ${row(d.row)} R${d.register}: entry release ${d.release + 1 + offset}, ` +
                `deadline ${d.deadline + 1 + offset}`);
            if (p.demands.length > 8) L.push(`  ${p.demands.length - 8} further demands in the structured proof`);
          } else if (info.status === "unknown") {
            L.push(`${name}: no unconditional prefetch/stall proof: ${info.reason || "unknown history"}`);
          }
        }
      } else {
        L.push(`operand placement is uncertain: ${c.reason || "this read form uses the existing timing rule"}`);
      }
    }
    if (bt.unknown) L.push("the bank model cannot settle this row: " + bt.unknown);
    for (const h of (R.bank && Array.isArray(R.bank.hazards) ? R.bank.hazards : [])) {
      const verb = h.kind === "stale" ? "returns" : "may return";
      const at = (j) => (Number.isInteger(j) && j >= 0 ? row(j) : "?");
      if (h.row === i) L.push(`! stale reuse: R${h.reg} cached at ${at(h.set_at)}, rewritten at ${at(h.written_at)}: this read ${verb} the old value`);
      else if (h.set_at === i) L.push(`! R${h.reg}.reuse here is read stale at ${at(h.row)} (rewritten at ${at(h.written_at)})`);
    }
    const cell = (name, c, w) => {
      const C = c >= 0 ? R.bank_classes[c] : null;
      return C ? `${name}: ${C.colour || "uncoloured"}, ${C.case}: ${C.words}` +
        (w >= 0 && R.bank_why[w] ? `\n  why: ${R.bank_why[w].words}` : "") : name;
    };
    const first = Array.isArray(bt.rereads);
    const ev = first ? R.bfe[i] : R.be[i], ov = first ? R.bfo[i] : R.bo[i];
    const before = first ? bt.first_before : [R.be0[i], R.bo0[i]];
    L.push("", cell("even " + ev, R.bce[i], R.bwe[i]), cell("odd " + ov, R.bco[i], R.bwo[i]));
    if (before && (before[0] !== ev || before[1] !== ov))
      L.push(`before the reuse cache: ${before[0]}+${before[1]} (even+odd)`);
    const N = R.bank_notes || {};
    // the timing note says what a bank wait does to the row's issue; its bank_stall_hides key stays out
    // a row with second-cycle reads is an IMAD.WIDE: say how its reads split, without the law's evidence
    const notes = [N.column, Array.isArray(bt.rereads) ? N.imad_wide : null,
      N.timing ? String(N.timing).replace(/\s*\(bank_stall_hides:[^)]*\)/, "") : null].filter(Boolean);
    if (notes.length) L.push("", ...notes);
    return L.join("\n");
  }
  const bankCls = (R, c) => (Array.isArray(R.bank_classes) && c >= 0 && R.bank_classes[c] ? " bkc-" + R.bank_classes[c].id : "");

  // The reuse cache is the bank model's own: the entries it is certain of before row i's reads
  // (bank.held_at / held / entries: [port, reg, set row, rewritten at]); nothing here walks rows.
  function collector(m, i) {
    const R = m.R, B = R.bank;
    if (!B) return { none: true };
    const nb = B.banks;
    const ops = (r) => {
      const out = [];
      for (let k = B.at[r]; k < B.at[r + 1]; k++)
        out.push({ reg: B.ops[3 * k], port: B.ops[3 * k + 1], flags: B.ops[3 * k + 2] });
      return out;
    };
    const cache = [0, 1, 2].map(() => new Array(nb).fill(null));
    const held = Array.isArray(B.held_at) && Array.isArray(B.held) && Array.isArray(B.entries);
    if (held)
      for (let k = B.held_at[i]; k < B.held_at[i + 1]; k++) {
        const e = 4 * B.held[k], port = B.entries[e], reg = B.entries[e + 1];
        if (port >= 0 && port <= 2)
          cache[port][((reg % nb) + nb) % nb] = { reg, set: B.entries[e + 2], stale: B.entries[e + 3] };
      }
    const reads = ops(i).filter((o) => !(o.flags & BF_SECOND))
      .map((o) => Object.assign(o, { bank: ((o.reg % nb) + nb) % nb }));
    return { nb, reads, cache, held, conf: bankCyc(R, i), kind: Array.isArray(B.kind) ? B.kind[i] : null };
  }

  window.SassPipeModel = { F_CLASSB, F_INHERITED, F_WAIT_UNKNOWN, F_RREL_BOUND, F_LOWER, F_T_EST, F_WAIT_UNSEEN,
    F_UNREACHABLE, F_BELOW_CONTRACT, F_BELOW_OBSERVED, F_SWITCH, F_GUARD_OFF, guardOffWords, swCost,
    switchWords, HALVES, BUSY_BOXES_MAX, HALF_WORDS, partWords, CF_FILE, CF_HIT, CF_ANYWAY, FILL_WORDS,
    BANK_ROW, BANK_READ, neverWords, BF_FLAG, BF_HIT, BF_ANYWAY, BF_LATE, BF_SECOND, NO_BAR, FIXED_LANES, PORTS,
    UCOL, SHORT, subLabel, NO_PIPE, esc, clamp, plural, sgn, fit, mk, txt, at, tip, lawTip, model, isHalf,
    occOf, drawnFixed, colLayout, lowerBound, unitId, unit2Id, pipeId, pipeShort, tbl,
    relNote, opName, regName, destsOf, colOf, isEst, rowNo, argsOf, guardOf, markOf, statusWords, tMark, tWords,
    cycWords, contractEdges, edgeWords, belowWords, stat, col, wbRelease, rbRelease, sbIntervals, unitLabel,
    rowCaption, rowTip, scene, unknownWaits, whyOf, bindName, issueGaps, memLine, bankUnknown, bankCyc, bankWhyUnknown, bankTip, bankDoubt, bankCls, memOk, MEM_MAX, lawsCut, pipeClassName };
})();
