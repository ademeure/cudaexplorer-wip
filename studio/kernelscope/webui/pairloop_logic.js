"use strict";
// window.PairLoopLogic: the pure half of window.PairLoop (pairloop.js), which loads after this file and runs it against
// the page. The pair protocol v2 (kscope-pair@2, docs/PAIR_LOOP.md "The protocol"): a local agent writes a JSON
// request to `go` in the agent folder; the page plans it against the person's controls (Agent requests on/off, the kinds
// the agent may run, fast or cheap), builds when the sources changed, runs the kinds through LiveEdit's step chain, and
// writes the picture after every change: kscope-state.json and kscope-extra.json (the latest) and, for every new
// result, one file in the bounded ring kscope-history/. The person's edits reach the agent as human_diff; focus points
// both ways. The folder's own files (its manifests, Pair in a folder, Stop) are pairfolder.js's, and the trigger row and
// the write-back of the person's edits are the file watch's (filewatch.js); this module is the protocol. The pure parts live in `logic` and run in node (tests/js_pairloop_logic.mjs).
(function () {
  const ResultGpu = typeof module === "object" && module.exports ? require("./resultgpu.js") : window.ResultGpu;
  const TOK = (typeof module === "object" && module.exports
    ? (() => { try { return require("./sass_tokens.js"); } catch (e) { return null; } })()
    : (typeof window === "object" ? window.KSassTokens : null)) || null;
  // the agent folder's names (pairfolder.js): a path inside it, the pair's own files, a kernel of a project document
  const Folder = typeof module === "object" && module.exports ? require("./pairfolder.js").logic : window.PairFolder?.logic;
  const KINDS = ["time", "check", "ktime", "ncu", "sass_trace", "cuda_trace"];
  // Each kind is one step of LiveEdit's step chain (livearmed.js), under the chain's own word. check is the person's
  // plain Run (untimed), so its outputs are compared as the page's compare choice says (launchrules.js compareOf).
  const STEP = { time: "time", check: "run", ktime: "ktime", ncu: "profile", sass_trace: "sass_trace", cuda_trace: "trace" };
  const KIND_OF_STEP = Object.fromEntries(Object.entries(STEP).map(([k, s]) => [s, k]));
  const ALIAS = { time: "time", timing: "time", check: "check", ktime: "ktime", timeline: "ktime", warp_timeline: "ktime",
    ncu: "ncu", profile: "ncu", ncu_profile: "ncu", sass_trace: "sass_trace", sasstrace: "sass_trace",
    cuda_trace: "cuda_trace", cudatrace: "cuda_trace", trace: "cuda_trace", build: "build" };
  const MODES = ["fast", "cheap"];
  // a kind the person has not lit: only they can turn it on, so the words say where
  const NOT_ALLOWED = "not allowed: the person lets you run it by lighting its chip in the Agent row of the watch popover";
  // What `get` fetches whole: the saved launch plan, the settings table, the SASS listing on screen, the kernel's
  // earlier results (`results`), or a kind's stored result (docs/PAIR_LOOP.md "The protocol").
  const GET_KINDS = ["plan", "plan_keys", "isa", "sass_atlas", "sass_diagnose", "sass_check", "sass_banks",
                     "settings", "selection", "sass", "results"].concat(KINDS);
  const getKind = (w) => { const t = String(w == null ? "" : w).trim().toLowerCase();
                           const k = GET_KINDS.includes(t) ? t : normKind(w);
                           return k && k !== "build" ? k : null; };
  const has = (o, k) => Object.prototype.hasOwnProperty.call(o, k);

  function normKind(w) {
    const k = String(w == null ? "" : w).trim().toLowerCase().replace(/[\s-]+/g, "_");
    return has(ALIAS, k) ? ALIAS[k] : null;
  }
  const kindOfStep = (s) => (has(KIND_OF_STEP, s) ? KIND_OF_STEP[s] : null);
  // The person's chip that allows a kind: its own, except that check is allowed whenever time is (a run costs less
  // than a time), and build is no GPU kind and never needs allowing (null).
  const chipOf = (k) => (k === "check" ? "time" : k === "build" ? null : k);
  // The person's pair.allow text as kinds, in one order: the kinds that have a chip.
  function allowedOf(text) {
    const set = new Set();
    String(text == null ? "" : text).split(/[,;\n]+/).forEach((w) => {
      const k = normKind(w);
      if (k && chipOf(k) === k) set.add(k);
    });
    return KINDS.filter(k => set.has(k));
  }
  const allowedText = (list) => KINDS.filter(k => (list || []).indexOf(k) >= 0).join(", ");

  // The requests this loop sends itself for the agent (its result reads, project loads and saves) carry the agent's mark
  // (serve/principal.py AGENT_HEADER), so they go behind people's own work; its builds and runs are marked by
  // kssession.js while it acts.
  const AGENT_MARK = () => (window.KSession && KSession.agentMark ? KSession.agentMark() : undefined);
  // The go file: a JSON object is a request; anything else is the older text trigger,
  // unchanged.
  const listOf = (v) => (Array.isArray(v) ? v : v == null ? [] : [v]);
  function parseGo(text) {
    const t = String(text == null ? "" : text).trim();
    if (t[0] !== "{" && t[0] !== "[") return { legacy: true };
    let o;
    try { o = JSON.parse(t); } catch (e) { return { error: "go is not valid JSON: " + String((e && e.message) || e) }; }
    if (!o || typeof o !== "object" || Array.isArray(o)) return { error: "go must be one JSON object" };
    const id = o.id == null || o.id === "" ? null : String(o.id).slice(0, 64);
    if (o.mode != null && MODES.indexOf(String(o.mode)) < 0)
      return { id, error: `mode must be "fast" or "cheap", not ${JSON.stringify(o.mode)}` };
    const planFile = o.plan == null || o.plan === "" ? null : o.plan;
    if (planFile != null && !planPath(planFile))
      return { id, error: `plan names a .toml file in the agent folder, like "launch.toml", not ${JSON.stringify(o.plan)}` };
    if (o.set != null && (typeof o.set !== "object" || Array.isArray(o.set)))
      return { id, error: 'set is one object of setting ids and values, like {"sass.view": "list"}' };
    const set = o.set == null ? null : Object.assign(Object.create(null), o.set);
    if (set && Object.keys(set).length > MAX_SETS)
      return { id, error: `set changes at most ${MAX_SETS} settings at once, not ${Object.keys(set).length}` };
    // add: files the agent wrote in the folder, by their paths there, that become files of the kernel's project (addFiles)
    const add = listOf(o.add);
    if (!add.every(a => typeof a === "string"))
      return { id, error: 'add is a list of file paths in the agent folder, like ["include/util.h"]' };
    const get = [], gets = listOf(o.get);
    if (gets.length > MAX_GETS) return { id, error: `get asks for at most ${MAX_GETS} results at once, not ${gets.length}` };
    for (const g of gets) {
      if (typeof g === "string") { get.push({ kind: g, id: null, args: null }); continue; }
      const obj = g && typeof g === "object" && !Array.isArray(g);
      if (!obj || typeof g.kind !== "string" || (g.args != null && (typeof g.args !== "object" || Array.isArray(g.args))))
        return { id, error: /* not a wait: a code example or abbreviated explanation. */ 'each get is a kind, like "ktime", or {"kind": "ktime", "id": "<an id>", "args": {...}}' };
      get.push({ kind: g.kind, id: g.id == null || g.id === "" ? null : String(g.id).slice(0, 200), args: g.args || null });
    }
    // against: the version of this kernel's code a time is paired with in one dispatch, as a state's base names it
    // (codeVersion, before the colon; the whole base is read too)
    let against = null;
    if (o.against != null) {
      const m = typeof o.against === "string" ? AGAINST.exec(o.against.trim()) : null;
      if (!m) return { id, error: "against names a version of this kernel's code, the part of a state's base before " +
        `the colon, like "v_3d7e9a1b2c3d", not ${JSON.stringify(o.against).slice(0, 80)}` };
      if (!listOf(o.want).some(w => normKind(w) === "time"))
        return { id, error: 'against pairs a time with that version, so it needs "time" in want' };
      against = m[1];
    }
    return { req: Object.assign({ id, want: listOf(o.want).map(String), mode: o.mode == null ? null : String(o.mode),
                    base: o.base == null ? null : String(o.base),
                    focus: o.focus == null ? null : String(o.focus).slice(0, 200),     // kept in the state: bounded
                    cancel: listOf(o.cancel).map(String), plan: planFile, get,
                    set: set && Object.keys(set).length ? set : null,
                    add: add.length ? Array.from(new Set(add)) : null }, against ? { against } : {}) };
  }
  const AGAINST = /^(v_[0-9a-f]{12})(?::\d+)?$/;
  const MAX_GETS = 32, MAX_SETS = 64;
  // A plan file is a .toml file inside the agent folder, named by its relative path (as the workspace binding names its
  // sources): no absolute path, no backslash, no empty, "." or ".." part.
  function planPath(v) {
    return typeof v === "string" && v.length <= 200 && /\.toml$/i.test(v) && Folder.relOk(v);
  }
  // The names a file go's add makes may not start with, in any case: the pair's own files (pairfolder.js PAIR_NAMES)
  // and the agent guides an agent workspace keeps out of its sources (serve/workspace_ops.py reserved).
  const RESERVED = [...Folder.PAIR_NAMES, "AGENTS.md", "CLAUDE.md", "GEMINI.md", "AGENT.md"].sort();
  const RESERVED_LOWER = new Set(RESERVED.map(n => n.toLowerCase()));
  // Why go's add refuses a file name, or null: it must be a new source file inside the agent folder, and the serve
  // judges the rest when the project is saved (its caps, its path rules, its include guard). `files` are the project's,
  // and `plans` the launch plans the folder's manifest names. Names are compared in any case, because a folder that
  // ignores case, as on macOS and Windows, holds "Go" and "go" as one file.
  const ADD_WHY = {
    path: "not a relative path inside the agent folder (no leading /, no \\, and no empty, . or .. part)",
    pair: "a name CUDA Explorer keeps, in any case, for the pair's own files and an agent's guides, so no source may " +
          "take it",
    plan: "a launch plan: send it with plan",
    // (as a key it would be the prototype of the project's file map, not a file of it: projectdialog.js badName)
    proto: "__proto__ cannot name a file here",
    exists: "already a file of the project: add only makes new files, so edit this one in place in the folder",
    others: "not added, because add adds all its files or none, and another of them was refused",
    moved: "the project document changed while the page added the files, so none was added: send the request again " +
           "with a new id",
    // (a kernel of its own, whose add is a build; the build's own words follow in parentheses, the compiler's first
    // error for a compile that failed)
    build: "the build that adds the files to this kernel did not pass, so none was added; its words follow. Fix the " +
           "code in the folder and send the request again with a new id",
    // (a kernel of its own, whose files are the files its build reads)
    unread: "no file the build read includes it, and a kernel that is not a target of a project is the files its " +
            "build reads: include it from the kernel's code in the same request",
    // (a kernel of its own whose saved build the page did not load: it left the kernel, or the load failed)
    unloaded: "the serve saved the build that adds the files to this kernel, but the page did not load it, so it " +
              "does not show them yet. Once it does (ask the person to reopen the kernel or reload the page) they " +
              "are the kernel's files: read the state, and never name them in add again",
    // (a kernel of its own made from a file elsewhere; its path follows in parentheses)
    away: "this kernel's source is a file outside any folder of its own, and a build of it with new files would " +
          "rename that file: put the code in it instead, or ask the person to make the kernel a target of a project",
    // what each part of a request whose add was refused says (its cancel and focus took effect when it was read)
    rest: "the request's add was refused, so this part of it did not run: requests[id].add says why",
  };
  function addWhy(rel, files, plans) {
    if (!Folder.relOk(rel)) return ADD_WHY.path;
    const lower = rel.toLowerCase(), same = (f) => f.toLowerCase() === lower;
    if (RESERVED_LOWER.has(lower.split("/")[0])) return ADD_WHY.pair;
    if (planPath(rel) || plans.some(same)) return ADD_WHY.plan;
    if (rel === "__proto__") return ADD_WHY.proto;
    return files.some(same) ? ADD_WHY.exists : null;
  }
  // The names an add refuses, {rel: why}, each judged against the project's files and the names before it. (The maps
  // of names are made by fromEntries and read by `has`, so "__proto__" and "constructor" stay names.)
  function addRefusals(names, files, plans) {
    const refused = [], taken = files.slice();
    for (const rel of names) {
      const why = addWhy(rel, taken, plans);
      if (why) refused.push([rel, why]);
      taken.push(rel);
    }
    return Object.fromEntries(refused);
  }
  // An add's answer: every name added, or none, each refused name with why and the others with ADD_WHY.others.
  function addAnswer(names, refused) {
    if (!Object.keys(refused).length) return { added: names.slice(), refused: {} };
    return { added: [], refused: Object.fromEntries(names.map(n => [n, has(refused, n) ? refused[n] : ADD_WHY.others])) };
  }

  // What a request runs. ctx: {agentOn, allowed, mode (the person's default), latest, version (the code now), dirty}.
  // time goes first; cheap reuses a result the code already has; a changed source builds whatever was asked.
  function plan(req, ctx) {
    ctx = ctx || {};
    const mode = MODES.indexOf(req.mode) >= 0 ? req.mode : (ctx.mode === "cheap" ? "cheap" : "fast");
    const out = { mode, run: [], reused: [], refused: {}, build: false, off: !ctx.agentOn };
    const allowed = ctx.allowed || [], latest = ctx.latest || {};
    // a request of fetches, settings or new files alone builds nothing: it reads what the code has
    let build = !!ctx.dirty && !(((req.get || []).length || req.set || req.add) && !(req.want || []).length && !req.plan);
    const seen = new Set();
    for (const w of req.want || []) {
      const k = normKind(w), name = k || String(w);
      if (seen.has(name)) continue;
      seen.add(name);
      if (!k) { out.refused[name] = "unknown kind: ask for " + KINDS.concat(["build"]).join(", "); continue; }
      if (!ctx.agentOn) { out.refused[k] = "agent requests are off"; continue; }
      if (k === "build") { build = true; continue; }
      if (allowed.indexOf(chipOf(k)) < 0) { out.refused[k] = NOT_ALLOWED; continue; }
      const l = latest[k];
      // a request that changes settings runs its kinds under them, never a result from before; a check always runs,
      // because what it compares against can change without the code changing (a pinned reference, the choice), and
      // so does a time against another version, which no earlier time answers
      if (mode === "cheap" && k !== "check" && !(k === "time" && req.against) && !req.set && l &&
          l.version === ctx.version && l.ok !== false) {
        out.reused.push(k); continue;
      }
      out.run.push(k);
    }
    out.run.sort((a, b) => Number(b === "time") - Number(a === "time"));
    out.build = !!ctx.agentOn && build;
    // the plan to save and the results to fetch whole (into kscope-results/): no GPU, so the allowed kinds do not
    // apply; a kind named twice gets a file each (its args may differ)
    out.save = ctx.agentOn && req.plan ? req.plan : null;
    out.get = []; out.unfetched = {};
    const n = {};
    for (const g of req.get || []) {
      const k = getKind(g.kind), name = k || String(g.kind);
      if (!ctx.agentOn) { out.unfetched[name] = "agent requests are off"; continue; }
      if (!k) { out.unfetched[name] = "unknown kind: get one of " + GET_KINDS.join(", "); continue; }
      n[k] = (n[k] || 0) + 1;
      out.get.push({ kind: k, key: n[k] > 1 ? k + "-" + n[k] : k, id: g.id, args: g.args });
    }
    if (req.plan && !ctx.agentOn) out.planWhy = "agent requests are off";
    // the settings to change, before anything else the request does
    out.set = ctx.agentOn && req.set ? req.set : null;
    if (req.set && !ctx.agentOn) out.setWhy = "agent requests are off";
    // the files to add, first of all
    out.add = ctx.agentOn && req.add ? req.add : null;
    if (req.add && !ctx.agentOn) out.addWhy = "agent requests are off";
    return out;
  }
  // A planned request's first state: refused when nothing can run and something was refused, done when nothing needs
  // to (all reused, or nothing asked), else queued.
  function startState(pl) {
    if (pl.off) return "refused";
    if (pl.run.length || pl.build || pl.save || pl.set || pl.add || (pl.get && pl.get.length)) return "queued";
    return (Object.keys(pl.refused).length || Object.keys(pl.unfetched || {}).length) && !pl.reused.length
      ? "refused" : "done";
  }

  // An address as the SASS pane spells it (Panes.hex): 0x and at least four hex digits.
  function pcText(v) {
    let n;
    if (typeof v === "number") n = v;
    else {
      const s = String(v == null ? "" : v).trim().toLowerCase().replace(/^0x/, "");
      if (!/^[0-9a-f]{1,12}$/.test(s)) return null;
      n = parseInt(s, 16);
    }
    if (!Number.isFinite(n) || n < 0) return null;
    return "0x" + n.toString(16).padStart(4, "0");
  }
  // "kernel.cu:87" or "sass:0x2f0".
  function focusOf(s) {
    if (s == null) return null;
    const t = String(s).trim();
    const m = /^sass:(.+)$/i.exec(t);
    if (m) { const pc = pcText(m[1]); return pc ? { kind: "sass", pc } : null; }
    const f = /^(.+):(\d+)$/.exec(t);
    if (!f) return null;
    const line = parseInt(f[2], 10);
    return line > 0 ? { kind: "source", file: f[1], line } : null;
  }
  // A focus as human_focus spells it ("sass:0x02f0", "file.cu:12"), or the text as sent when it names nothing.
  function focusText(s) {
    const f = focusOf(s);
    return !f ? String(s) : f.kind === "sass" ? "sass:" + f.pc : f.file + ":" + f.line;
  }

  // ------------------------------------------------------------------ digests: a few fields, the rest by id
  // The reason in a few words. A tool's multi-line refusal reads by its `error:` line (the file path before its words
  // dropped), the indented lines under it, and a summary line before it that ends in a colon: cut from the top, the
  // words that say why were lost. nvcc's own "kernel.cu(3): error: ..." line keeps its place, and its "1 error
  // detected" trailer goes, and so does the serve's scratch root before a file's path (/tmp/.../proofroot-<hex>/, as
  // livestatus.js scratchPaths drops it), so a header reads as the kernel names it.
  function whyOf(p) {
    const raw = String((p && (p.error || p.patch || p.why || p.code || p.stage)) || "failed")
      .replace(/(^|[\s"'(])\/\S*?\/proofroot-[0-9a-f]+\//g, "$1");
    const all = raw.split("\n").filter(l => l.trim() && l.trim() !== /* not a wait: a code example or abbreviated explanation. */ "…");
    if (all.length <= 1) return raw.trim().slice(0, 300) || "failed";
    const i = all.findIndex(l => /(^|\s|:)error:/i.test(l));
    let pick;
    if (i < 0) pick = all.map(l => l.trim());
    else {
      pick = [all[i].trim().replace(/^error:\s*(?:\S*\/\S*:\s+)?/i, "")];
      for (let k = i + 1; k < all.length && /^\s/.test(all[k]); k++) pick.push(all[k].trim());
      if (i > 0 && /:\s*$/.test(all[0])) pick.unshift(all[0].trim());
    }
    const out = pick.join(" ");
    return out.length > 500 ? out.slice(0, 499) + /* not a wait: a code example or abbreviated explanation. */ "…" : out;
  }
  // A median as the serve's float without its noise (3.7440001033246517 is 3.744).
  const us = (x) => Number(x.toPrecision(6));
  const rel = (now, base) => { const r = (now / base - 1) * 100; return (r >= 0 ? "+" : "") + r.toFixed(1) + "%"; };
  function opcode(s) {
    if (TOK) return TOK.opcode(s) || null;
    const m = /^\s*(?:@!?U?P\w+\s+)?([A-Z_][A-Z0-9_]*)/.exec(String(s == null ? "" : s));
    return m ? m[1] : null;
  }
  // What makes two times the same work, as the serve's ledger reads it (serve/timing_verdict.py launch_key): the
  // geometry, the buffer sizes, the scalar values, the inputs (the reply's work_key as `work`) and the launches per
  // sample when not 1. A ktime base run sends the serve's own key; a run reply has its launch, params and work_key.
  // serve/timing_verdict.py LAUNCH_VIEW_KEYS: the launch's own settings that change its time
  const LAUNCH_VIEW_KEYS = ["grid", "block", "shmem", "cluster", "exec", "multi_gpu", "cooperative", "launch_attrs"];
  // serve/timing_verdict.py LAUNCH_KEY_VERSION: every key holds it, so a key from before that version matches no new one
  const LAUNCH_KEY_VERSION = 2;
  function launchOf(p) {
    if (!p || typeof p !== "object") return null;
    if (p.launch_key && typeof p.launch_key === "object") return Object.keys(p.launch_key).length ? Object.assign({}, p.launch_key) : null;
    const lk = p.launch && typeof p.launch === "object" ? p.launch
      : p.run && p.run.launch && typeof p.run.launch === "object" ? p.run.launch : null;
    if (!lk) return null;
    const out = {};
    for (const k of LAUNCH_VIEW_KEYS) if (lk[k] != null) out[k] = lk[k];
    let gpus = lk.gpu_count_echo != null ? lk.gpu_count_echo : lk.gpu_count;
    if (gpus == null || gpus === "auto") {
      // a compare's top-level launch is the request's: the count it ran on is on its sides
      const side = [p.patched, p.original].find(s => s && s.launch && s.launch.gpu_count_echo != null);
      if (side) gpus = side.launch.gpu_count_echo;
    }
    if (gpus != null && gpus !== 1) out.gpu_count = gpus;
    const counts = [], names = [], scalars = [];
    for (const q of Array.isArray(p.params) ? p.params : []) {
      if (!q || typeof q !== "object") continue;
      if (q.kind === "buffer") { counts.push(q.count); names.push(q.name); }
      else if (q.kind === "scalar") scalars.push(q.value);
    }
    if (counts.length) {
      out.counts = counts;
      if (names.every(n => typeof n === "string" && n) && new Set(names).size === names.length) out.count_names = names;
    }
    if (scalars.length) out.scalars = scalars;
    if (p.work_key && typeof p.work_key === "object" && !Array.isArray(p.work_key)) out.work = p.work_key;
    const b = p.benchmark || (p.patched && p.patched.benchmark) || null;
    // a pre-phase's step count (KernelBox's echo), as the serve's key holds it
    if (b && b.pre_steps && typeof b.pre_steps === "object") out.pre_steps = b.pre_steps.steps;
    // a phased block is keyed by its echoed settings in kerneltools.phased.subject's canonical words, which only the
    // server spells (a reply's launch_key, read above): without them the launch matches nothing (timing_verdict.py
    // phased_settings_of)
    const ph = b && (Array.isArray(b.phased) ? b.phased.find(x => x && typeof x === "object") : b.phased);
    if (b && ((ph && typeof ph === "object" && ph.settings && typeof ph.settings === "object")
              || (b.phased_settings && typeof b.phased_settings === "object"))) return null;
    if (b && Number.isInteger(b.launches_per_sample) && b.launches_per_sample !== 1) out.launches_per_sample = b.launches_per_sample;
    return Object.keys(out).length ? Object.assign(out, {key_version: LAUNCH_KEY_VERSION}) : null;
  }
  // Two launches are the same work as serve/timing_verdict.py launch_differs decides it, except that an unknown
  // launch matches nothing. Buffer counts pair by name when both sides name every buffer once (_same_counts: a name
  // both have holds one count, the other counts compare as a multiset), else by position.
  const LAUNCH_KEYS = LAUNCH_VIEW_KEYS.concat(["gpu_count", "counts", "scalars", "phased", "launches_per_sample",
                                               "pre_steps", "key_version"]);
  const same = (u, v) => JSON.stringify(canon(u)) === JSON.stringify(canon(v));
  function sameCounts(a, b) {
    const x = a.counts, y = b.counts, nx = a.count_names, ny = b.count_names;
    if (!(Array.isArray(x) && Array.isArray(y) && Array.isArray(nx) && Array.isArray(ny) &&
          nx.length === x.length && ny.length === y.length)) return same(x, y);
    const bx = new Map(nx.map((n, i) => [n, x[i]])), by = new Map(ny.map((n, i) => [n, y[i]]));
    if (bx.size !== x.length || by.size !== y.length) return same(x, y);     // a repeated name pairs nothing
    for (const [n, c] of bx) if (by.has(n) && !same(by.get(n), c)) return false;
    const rest = (m, o) => Array.from(m).filter(([n]) => !o.has(n)).map(([, c]) => JSON.stringify(c)).sort();
    return same(rest(bx, by), rest(by, bx));
  }
  // The inputs as serve/pair_verdict.py work_params_differ compares two work keys (_same_param, _same_fill): every
  // parameter's fields alike, and each buffer's starting fill proven alike, by two digests of one algorithm, else by
  // two recipes. An unproven fill matches nothing.
  const canon = (v) => Array.isArray(v) ? v.map(canon) : v && typeof v === "object"
    ? Object.fromEntries(Object.keys(v).sort().map(k => [k, canon(v[k])])) : v;
  const deep = (u, v) => JSON.stringify(canon(u)) === JSON.stringify(canon(v));
  function sameFill(x, y) {
    if (!x || !y || typeof x !== "object" || typeof y !== "object" || x.unproven || y.unproven) return false;
    const bx = x.bytes, by = y.bytes;
    if (bx && by && (bx === by || String(bx).split(":")[0] === String(by).split(":")[0])) return bx === by;
    if (x.recipe != null && y.recipe != null) return deep(x.recipe, y.recipe);
    return false;
  }
  function sameParam(x, y) {
    if (x == null || y == null) return x == null && y == null;
    const kx = Object.keys(x).sort(), ky = Object.keys(y).sort();
    if (!same(kx, ky) || kx.some(k => k !== "fill" && !deep(x[k], y[k]))) return false;
    return !("fill" in x) || sameFill(x.fill, y.fill);
  }
  const isWork = (w) => !!w && typeof w === "object" && !Array.isArray(w);
  function sameWork(a, b) {
    if (!isWork(a) || !isWork(b)) return false;
    return Object.keys(a).concat(Object.keys(b).filter(n => !(n in a))).every(n => sameParam(a[n], b[n]));
  }
  // A whole number past 2^53 (a u64 scalar, or a fill value in a key that did not spell it as ["int", digits], as
  // pair_verdict.py _exact does) reaches the page rounded, so two different values can look alike: a launch with one
  // anywhere is never compared, either way. A launch that names no inputs (work) is never compared either, because
  // nothing says it ran on the same data (timing_verdict.py INPUTS_UNKNOWN).
  const inexact = (v) => typeof v === "number" ? !Number.isFinite(v) || (Number.isInteger(v) && !Number.isSafeInteger(v))
    : Array.isArray(v) ? v.some(inexact) : !!v && typeof v === "object" && Object.values(v).some(inexact);
  const comparable = (l) => !!l && typeof l === "object" && isWork(l.work) && !inexact(l);
  function sameLaunch(a, b) {
    if (!comparable(a) || !comparable(b)) return false;
    // an "auto" GPU count no worker echoed matches nothing (timing_verdict.py launch_differs)
    return LAUNCH_KEYS.every(k => (k === "counts" ? sameCounts(a, b)
                                   : same(a[k], b[k]) && !(k === "gpu_count" && a[k] === "auto")))
      && sameWork(a.work, b.work);
  }
  // What else the ledger keeps apart (timing_verdict.py subject_of, gpu_of, gpu_diff): the function, single or
  // compare, how L2 was prepared, an unverified schedule, and the GPU. A ktime base run sends the serve's own subject
  // and gpu; a run reply has them in its fields.
  function l2Of(b) {
    b = b || {};
    if (b.l2_mode) return String(b.l2_mode);
    if (b.l2_flush === false) return "none";
    return b.l2_read_only ? "read" : b.l2_dirty ? "memset" : "memset_read";
  }
  function basisOf(p) {
    if (!p || typeof p !== "object") return null;
    const compare = p.mode === "compare" || !!p.patched;
    const s = p.subject && typeof p.subject === "object" ? p.subject
      : { function: p.function, mode: compare ? "compare" : "single",
          l2: l2Of(compare ? p.patched && p.patched.benchmark : p.benchmark), unverified: p.unverified_schedule };
    const g = p.gpu && typeof p.gpu === "object" ? p.gpu : null, eg = (p.execution && p.execution.gpu) || {};
    return { function: s.function == null ? null : String(s.function), mode: s.mode === "compare" ? "compare" : "single",
             l2: s.l2 == null ? null : String(s.l2), unverified: !!s.unverified,
             gpu: g ? { uuid: g.uuid || null, name: g.name || null, type: g.type || null }
               : { uuid: eg.uuid || null, name: eg.device_name || null, type: (p.run && p.run.gpu_type) || null } };
  }
  // One GPU when both name the same device; a device named on one side only is unknown, so no baseline.
  function sameGpu(a, b) {
    a = a || {}; b = b || {};
    if (a.uuid && b.uuid) return a.uuid === b.uuid;
    if (a.name && b.name) return a.name === b.name;
    if (a.uuid || a.name || b.uuid || b.name) return false;
    if (a.type && b.type) return a.type === b.type;
    return !(a.type || b.type);
  }
  const sameBasis = (a, b) => !!a && !!b && a.function === b.function && a.mode === b.mode && a.l2 === b.l2 &&
    a.unverified === b.unverified && sameGpu(a.gpu, b.gpu);
  // A launch nobody sized (serve/run/default_launch.py) ran a guess. The page shows a red banner, but the agent
  // reads only the state, so each result of it says so in words with the fix, a failed one too.
  function launchWarning(dl) {
    if (!dl || typeof dl !== "object") return null;
    const geo = "grid " + JSON.stringify(dl.grid) + ", block " + JSON.stringify(dl.block);
    if (Array.isArray(dl.made_up))
      return "made-up sizes: the plan still has the sizes the plan generator made up (" +
        (dl.made_up.slice(0, 6).map(String).join(", ") || "its sizes") + "), so this ran " + geo +
        " on guessed sizes. Write the real sizes to launch.toml and send go with \"plan\": \"launch.toml\", then ask again";
    const which = (Array.isArray(dl.defaulted) ? dl.defaulted : []).filter(k => k !== "shmem").join(" and ") || "launch";
    return "default launch: no plan, stored launch or request set its " + which + ", so this ran the built-in " + geo +
      ". Write a launch plan to launch.toml and send go with \"plan\": \"launch.toml\", then ask again";
  }
  function timeDigest(p, o) {
    if (!p || p.ok !== true) return { ok: false, why: whyOf(p) };
    // a failed benchmark verify or round withholds the time (serve/timing_verdict.py): no time is no result
    const withheld = (typeof p.timing_withheld === "string" && p.timing_withheld) ||
      (p.bench_rounds && typeof p.bench_rounds.timing_withheld === "string" && p.bench_rounds.timing_withheld) || null;
    if (withheld) return { ok: false, why: "timing withheld: " + withheld.slice(0, 280) };
    const b = p.benchmark || (p.patched && p.patched.benchmark) || null;
    const med = b && typeof b.median_us === "number" ? b.median_us : null;
    if (med == null) return { ok: false, why: "the run came back with no time" };
    const out = { ok: true };
    out.median_us = us(med);
    const launch = launchOf(p), basis = basisOf(p);
    const b0 = p.original && p.original.benchmark;
    if (p.patched) {
      // side 0 is a reference when the reply names one (a pinned version, the source's reference, state B), else the
      // original under the patch: the time and the launch are said of what actually ran there
      const side0 = p.reference ? "ref" : "original";
      // a reference compare whose reference ran at its own launch (ref_launch) is two launches: the serve says so
      const cmp = p.timing && p.timing.compare;
      const crossed = cmp && Array.isArray(cmp.launch_differs) && cmp.launch_differs.length ? cmp.launch_differs : null;
      if (crossed) out[side0 + "_launch_differs"] = crossed.slice();
      else if (b0 && b0.median_us > 0) out["vs_" + side0] = rel(med, b0.median_us);
    } else if (comparable(launch) && basis && !basis.unverified) {
      // only a time of the same work is a baseline: n=32 against n=16M is no speedup. An unverified
      // schedule's time is never one (timing_verdict.py row_counts), so it is compared with nothing.
      const seen = Array.isArray(o.baselines) ? o.baselines : [];
      const base = seen.find(x => x && x.median_us > 0 && sameLaunch(x.launch, launch) && sameBasis(x.basis, basis));
      if (base) { out.vs_baseline = rel(med, base.median_us); out.baseline_us = us(base.median_us); }
      else if (seen.length) out.new_launch = true;
    }
    if (launch) out.launch = launch;
    const v = verdictOf(p);
    if (v) out.verdict = v;
    // whose run the previous one was: this folder's request that made it, or null when none of its requests did
    if (v && v.against_run && o.requestOf) v.against_request = o.requestOf(v.against_run);
    if ((p.expected_verdict && p.expected_verdict.pass === false) || (p.verdict && p.verdict.pass === false)) {
      out.ok = false; out.why = "outputs rejected";
    }
    return out;
  }
  // The serve's noise call on a time (serve/timing_verdict.py timing_block): a compare's, against its side 0 in the
  // same dispatch (timing.compare), else against the previous correct run of this kernel at this launch on this GPU
  // (timing.prev). Null when the reply has neither, as a serve without a ledger answers.
  const tenth = (x) => (typeof x === "number" && Number.isFinite(x) ? Math.round(x * 10) / 10 : null);
  const CALLS = ["FASTER", "SLOWER", "PARITY", "INCONCLUSIVE"];
  function verdictOf(p) {
    const t = p.timing && typeof p.timing === "object" ? p.timing : null;
    if (!t) return null;
    const same = p.patched && t.compare && typeof t.compare === "object";
    const c = same ? t.compare : t.prev;
    if (c === undefined) return null;
    const against = same ? sideZero(p) : "previous";
    if (!c || typeof c !== "object")
      return { call: null, delta_pct: null, noise_pct: null, why: String(t.prev_why || "no earlier run to compare with"),
               against };
    const out = { call: CALLS.indexOf(c.call) >= 0 ? c.call : null, delta_pct: tenth(c.delta_pct),
                  noise_pct: tenth(c.noise_pct) };
    if (out.call == null || out.call === "INCONCLUSIVE") out.why = String(c.why || "the serve gave no reason").slice(0, 300);
    out.against = against;
    // what it was compared with: the previous run's median and id (across_runs), or side 0's median in the dispatch
    const other = same ? p.original && p.original.benchmark && p.original.benchmark.median_us : c.median_us;
    if (typeof other === "number" && Number.isFinite(other) && other > 0) out.against_us = us(other);
    if (!same && typeof c.run_id === "string" && c.run_id) out.against_run = c.run_id;
    // a side had nothing to check its outputs against, so a FASTER here is of an unchecked result
    if (c.unchecked) out.unchecked = true;
    return out;
  }
  // A time paired with an earlier version of the code in one dispatch (bench_pair, docs/SAME_BOARD_COMPARE.md): that
  // version is a, the code now b, and the time is b's. The call is the pair's own over its ABBA rounds, with
  // delta_pct b against a, so a negative one is faster, as a time's verdict reads (benchpair.js fromA with b on
  // screen keeps it as it is).
  function pairTimeDigest(r, against) {
    if (!r || r.ok !== true) {
      const out = { ok: false, why: whyOf(r) };
      if (r && typeof r.code === "string" && r.code) out.code = r.code;
      // two versions whose kernels take other arguments cannot run on one set of buffers (look_measure.py
      // look_signature_differs, pair_ops.py pair_outputs_unmatched): say what to do, then the serve's own words
      if (r && (r.code === "pair_outputs_unmatched" || r.side_code === "look_signature_differs"))
        out.why = (against + " and the code now have different kernel signatures, so they cannot run on one set of " +
                   "buffers: build a version of the old code with the same signature change and time against that. " +
                   "The serve (a is " + against + ", b the code now): " + String(r.error || "")).slice(0, 700);
      if (r && Array.isArray(r.buffers) && r.buffers.length) out.buffers = r.buffers.map(String).slice(0, 8);
      return out;
    }
    if (r.pending) return { ok: false, why: "the pair is still running on the server" + (r.id ? " (" + r.id + ")" : "") +
      ": its result lands in the bench ledger, so ask for the time again later" };
    const t = r.timing && typeof r.timing === "object" ? r.timing : {};
    const a = r.a && typeof r.a === "object" ? r.a : {}, b = r.b && typeof r.b === "object" ? r.b : {};
    if (typeof b.median_us !== "number" || !Number.isFinite(b.median_us))
      return { ok: false, why: "the pair came back with no time for the code now" + (t.why ? ": " + String(t.why).slice(0, 280) : "") };
    const out = { ok: true, median_us: us(b.median_us) };
    const lk = b.launch && typeof b.launch === "object" ? b.launch : null;
    if (lk) {
      const l = {};
      for (const k of ["grid", "block", "shmem", "cluster"]) if (lk[k] != null) l[k] = lk[k];
      if (Object.keys(l).length) out.launch = l;
    }
    const v = { call: CALLS.indexOf(t.call) >= 0 ? t.call : null, delta_pct: tenth(t.delta_pct),
                noise_pct: tenth(t.noise_pct), against };
    if (Number.isInteger(t.rounds)) v.rounds = t.rounds;
    if (typeof a.median_us === "number" && Number.isFinite(a.median_us) && a.median_us > 0) v.against_us = us(a.median_us);
    if (v.call == null || v.call === "INCONCLUSIVE") {
      v.why = String(t.why || "the serve gave no reason").slice(0, 300);
      if (typeof t.why_code === "string" && t.why_code) v.why_code = t.why_code;
    }
    const codes = Array.isArray(t.why_codes) ? t.why_codes : t.why_code ? [t.why_code] : [];
    const o = r.outputs && typeof r.outputs === "object" ? r.outputs : {};
    const pairState = typeof o.state === "string" ? o.state : null;
    if (codes.indexOf("pair_outputs_unchecked") >= 0 || pairState === "ran") v.unchecked = true;
    out.verdict = v;
    // the outputs of the code now. Under outputs "same" they are judged against the version's by name (the pair's
    // `same`), and each side by the plan's [expected] too, so the pair's own state is the worst of its parts
    // (run_outcome.py pair_outcome): two versions that agree on the same wrong values fail. Else as the serve
    // judged b's own outputs, else the pair's reading.
    const judged = o.mode === "same";
    const mine = judged ? pairState || (typeof o.same === "string" ? o.same : null)
      : b.outcome && typeof b.outcome.state === "string" ? b.outcome.state : pairState;
    if (mine) out.outputs = mine;
    if (judged) out.outputs_against = against;
    if (REJECTED.indexOf(mine) >= 0) {
      out.ok = false;
      out.why = judged ? pairOutputsWhy(r, o, against) : "outputs rejected";
    }
    out.via = "pair";
    return out;
  }
  const REJECTED = ["fail", "differ", "error"];
  // Why an against pair's outputs were rejected: the code now's differ from the version's, or a side failed the
  // plan's [expected] outputs (each side's own state, outputs.sides), or a side's run failed.
  function pairOutputsWhy(r, o, against) {
    const w = r.outcome && r.outcome.worst && typeof r.outcome.worst === "object" ? r.outcome.worst : null;
    const worst = w && w.name ? " (worst: " + w.name + (Number.isFinite(w.abs) ? ", off by " + w.abs : "") + ")" : "";
    const sides = o.sides && typeof o.sides === "object" ? o.sides : {};
    const bad = (s) => REJECTED.indexOf(sides[s]) >= 0;
    if (REJECTED.indexOf(o.same) >= 0) return "the code now's outputs differ from " + against + "'s" + worst;
    if (sides.b === "error" || sides.a === "error")
      return (sides.b === "error" ? "the code now's" : against + "'s") + " run failed on the GPU";
    if (bad("b")) return "the code now's outputs fail the plan's expected outputs" +
                         (bad("a") ? ", and so do " + against + "'s, though the two agree" : "") + worst;
    if (bad("a")) return against + "'s outputs fail the plan's expected outputs, though the code now's pass them";
    return "the pair's outputs are " + (o.state || "rejected") + (r.outcome && r.outcome.note ? " (" + String(r.outcome.note).slice(0, 120) + ")" : "");
  }
  // What side 0 of a compare reply ran: the pinned reference (the reply names it, serve/run/execute.py), else the
  // patch's original.
  // (a reply's reference is its descriptor; a stored run's table says only `true`, records.py table_of)
  const sideZero = (p) => (p.reference ? "reference" : "original");
  // A check (the untimed Run): the outputs as the serve judged them (serve/run_outcome.py `outcome`), against the side
  // the page's compare choice ran beside them, or the plan's [expected] outputs alone. Only pass and identical are a
  // pass, as run_outcome.py GOOD_STATES says.
  // Why a check did not pass, by the serve's state of its outputs (run_outcome.py), from what judged them (c.against),
  // the outcome (c.o) and the reply (c.p). A state not here is named as it is.
  const UNJUDGED = () => "the outputs were not all judged";
  const NOT_COMPARED = (c) => (c.against ? "nothing was compared: the run read back no outputs"
    : "nothing to compare against: no reference or original ran beside it, and the plan has no expected outputs");
  // beside a reference or original, the plan's [expected] outputs are checked too (run_outcome.py): sides that agree
  // (no buffer differs) can still fail them, and then it is the expected outputs they fail
  function mismatch(c) {
    if (c.against === "expected") return "the outputs do not match the expected outputs";
    const exp = failsExpected(c.p);
    if (exp && !(c.o.differ > 0))
      return "the outputs fail the plan's expected outputs" + (c.against ? ", though they match the " + c.against : "");
    return "the outputs do not match the " + (c.against || "check") + (exp ? ", and they fail the plan's expected outputs" : "");
  }
  const CHECK_WHY = { ran: NOT_COMPARED, none: NOT_COMPARED, fail: mismatch, differ: mismatch,
                      unverified: UNJUDGED, unknown: UNJUDGED, incomplete: UNJUDGED };
  const CHECK_PASS = ["pass", "identical"];
  // the states of a check that compared nothing: no failure of the code, only no check (say, the history name)
  const UNCHECKED = ["ran", "none"];
  function checkDigest(p) {
    const o = p && p.outcome && typeof p.outcome === "object" ? p.outcome : null;
    const state = o && typeof o.state === "string" ? o.state : null;
    const against = !p || p.ok !== true ? null : p.mode === "compare" || p.patched ? sideZero(p)
      : p.expected_verdict || (p.outputs || []).some(x => x && x.expected_verdict) ? "expected" : null;
    const out = { ok: false };
    if (!p || p.ok !== true) out.why = whyOf(p);
    else if (!state) out.why = "the serve did not judge the outputs (its reply has no outcome)";
    else if (CHECK_PASS.indexOf(state) >= 0) out.ok = true;
    else out.why = has(CHECK_WHY, state) ? CHECK_WHY[state]({ against, o, p }) : "the outputs are " + state;
    Object.assign(out, { outputs: state, against, compared: o && typeof o.n === "number" ? o.n : null,
                         differ: o && typeof o.differ === "number" ? o.differ : null,
                         worst: o && o.worst && typeof o.worst === "object" ? o.worst : null });
    if (o && o.note != null) out.note = String(o.note);
    // the serve's word for a comparison (run_outcome.py compare_word), which tells a pass that is "identical" bit for bit
    // from one "identical in a sample" or "within tolerance": `outputs` says "pass" for all three
    if (o && typeof o.word === "string") out.word = o.word;
    return out;
  }
  // Whether the reply's own check against the plan's [expected] outputs failed: on the code's side of a compare (its
  // patched side), or of a single run, at the top or for any output (run_outcome.py _expected_of).
  function failsExpected(p) {
    const side = p && (p.mode === "compare" || p.patched) ? p.patched || {} : p || {};
    const bad = (h) => !!h && typeof h === "object" && (
      (h.expected_verdict && h.expected_verdict.pass === false) ||
      (Array.isArray(h.outputs) && h.outputs.some(x => x && x.expected_verdict && x.expected_verdict.pass === false)));
    return bad(side) || (side !== p && !!p && !!p.expected_verdict && p.expected_verdict.pass === false);
  }
  // Each output's comparison in a check's live reply, which the stored run drops (serve/runs_ops.py keeps the
  // acceptance alone), in the serve's own names: a compare's rows (serve/run/verdict.py compare_outputs, side 0 against
  // the kernel, with `against` naming side 0), else each output's check against the plan's [expected]
  // (expected_verdict, `against: "expected"`). A compare also gives a few values of both sides from just before the
  // first difference, named as first_diffs names them (`out` the code's, `ref` the other side's). Null when the reply
  // compared nothing.
  const fin = (x) => (typeof x === "number" ? (Number.isFinite(x) ? x : String(x)) : x == null ? null : x);
  const pick = (o, keys) => Object.fromEntries(keys.filter(k => o[k] != null).map(k => [k, fin(o[k])]));
  // (whole_by and judged_elements: the GPU server compared the whole buffer, whatever read_back says)
  // (max_rel leaves out differences from a zero reference, which zero_ref_diffs counts)
  const COMPARE_KEYS = ["param", "identical", "within_tol", "n_diff", "n_bad", "max_abs_diff", "max_rel_diff",
                        "zero_ref_diffs", "first_diff_index", "compared", "whole_by", "judged_elements", "read_back",
                        "count", "atol", "rtol", "not_judged"];
  const EXPECTED_KEYS = ["pass", "exact", "n_diff", "n_bad", "max_abs", "max_rel", "zero_ref_diffs",
                         "first_diff_index", "atol", "rtol", "not_compared", "why"];
  const AROUND = 2, SPAN = 6, DIFFS_KEPT = 3;
  const firstDiffs = (list) => (Array.isArray(list) ? list : []).filter(d => d && typeof d === "object")
    .slice(0, DIFFS_KEPT).map(d => pick(d, ["idx", "ref", "out", "abs", "rel"]));
  function checkRows(p) {
    if (!p || typeof p !== "object") return null;
    const rows = [];
    const named = (o, against, keys) => {
      const row = Object.assign({ name: o.name == null ? null : String(o.name), against }, pick(o, keys));
      const fd = firstDiffs(o.first_diffs);
      if (fd.length) row.first_diffs = fd;
      return row;
    };
    const cmp = p.run && Array.isArray(p.run.compare) ? p.run.compare : null;
    if (cmp) {
      const against = sideZero(p);
      const byParam = (side) => new Map(((p[side] || {}).outputs || []).filter(o => o && typeof o === "object")
        .map(o => [o.param, o]));
      const s0 = byParam("original"), s1 = byParam("patched");
      for (const c of cmp) {
        if (!c || typeof c !== "object" || c.probe) continue;
        const row = named(c, against, COMPARE_KEYS);
        // the values the reply read back on both sides, from just before the first difference
        const at = c.first_diff_index, ref = (s0.get(c.param) || {}).values, out = (s1.get(c.param) || {}).values;
        if (Number.isInteger(at) && Array.isArray(ref) && Array.isArray(out)) {
          const from = Math.max(0, at - AROUND), to = Math.min(ref.length, out.length, from + SPAN);
          if (to > from) row.values = { from, out: out.slice(from, to).map(fin), ref: ref.slice(from, to).map(fin) };
        }
        rows.push(row);
      }
    } else {
      for (const o of Array.isArray(p.outputs) ? p.outputs : []) {
        const ev = o && o.expected_verdict;
        if (ev && typeof ev === "object") rows.push(named(Object.assign({ name: o.name }, ev), "expected", EXPECTED_KEYS));
      }
    }
    return rows.length ? rows : null;
  }
  // The baselines after a time `d` of reply `p`: the first time of each work (launch and basis), for the newest
  // BASELINES. The state carries them, so the folder picked again (a reload) compares as before.
  const BASELINES = 50;
  function baselinesAfter(seen, d, p) {
    const list = Array.isArray(seen)
      ? seen.filter(x => x && comparable(x.launch) && x.basis && typeof x.basis === "object" && x.median_us > 0) : [];
    const l = d && d.ok && typeof d.median_us === "number" ? d.launch : null, basis = basisOf(p);
    if (!comparable(l) || !basis || basis.unverified ||
        list.some(x => sameLaunch(x.launch, l) && sameBasis(x.basis, basis))) return list;
    list.push({ launch: l, basis, median_us: d.median_us });
    return list.length > BASELINES ? list.slice(-BASELINES) : list;
  }
  // A wait as the instruction it waits on: the producer, or for a join (a wait on several loads at once) its first
  // candidate, so the line named is the load's, not the FFMA that waited. `cycles` is the median wait when measured.
  // The serve names the file of the line (producer_file); a row inlined from a CUDA header has its call site's line
  // there, and `inlined_from` says which header line it came from (else "kernel.cu:439" could name a header's line).
  function topWait(r, o) {
    if (!r || typeof r !== "object") return null;
    const w = r.waiter && typeof r.waiter === "object" ? r.waiter : {};
    const cands = Array.isArray(r.producers) ? r.producers.filter(x => x && x.text) : [];
    const one = r.producer ? { text: r.producer, pc: r.producer_pc, line: r.producer_line, file: r.producer_file,
                               inlined_from: r.producer_inlined_from } : cands[0] || null;
    const sass = one ? String(one.text) : (w.text ? String(w.text) : null);
    const pc = pcText(one ? one.pc : w.pc);
    const line = one ? one.line : null;
    const named = one && typeof one.file === "string" && one.file ? one.file : null;
    let at = null;
    if (Number.isInteger(line) && line > 0) {
      const f = o.fileOfLine ? o.fileOfLine(line, pc, named) : named;
      at = f ? f + ":" + line : String(line);
    }
    const out = { at, sass, pc, share: typeof r.share === "number" ? Math.round(r.share * 100) / 100 : null };
    const inl = one && one.inlined_from && typeof one.inlined_from === "object" ? one.inlined_from : null;
    if (inl && typeof inl.file === "string" && inl.file && Number.isInteger(inl.line))
      out.inlined_from = inl.file + ":" + inl.line;
    if (typeof r.median_cycles === "number") out.cycles = Math.round(r.median_cycles);
    return out;
  }
  function ktimeDigest(p, o) {
    if (!p || p.ok !== true) return { ok: false, why: whyOf(p) };
    const out = { ok: true };
    if (p.summary && typeof p.summary.headline === "string") out.headline = p.summary.headline;
    const ev = p.summary && Array.isArray(p.summary.evidence) ? p.summary.evidence : [];
    const doc = p.ktime && p.ktime.summary && Array.isArray(p.ktime.summary.top_waits) ? p.ktime.summary.top_waits : [];
    const tw = (ev.length ? ev : doc).slice(0, 3).map(r => topWait(r, o)).filter(Boolean);
    if (tw.length) out.top_waits = tw;
    return out;
  }
  function plainDigest(p) {
    if (!p || p.ok !== true) return { ok: false, why: whyOf(p) };
    const out = { ok: true };
    if (p.summary && typeof p.summary.headline === "string") out.headline = p.summary.headline;
    return out;
  }
  // A block trace whose SASS values differ from its else reference is a failed step (livearmed.js stepSummary).
  // `diff` says what the comparison of the two sides found (serve/blocktrace_ops.py persist's `diff`), so the agent
  // need not fetch it: whether they were identical, whether the comparison was complete, and the first difference.
  function traceDigest(p, o) {
    const d = plainDigest(p);
    const k = blockEntry(p, o && o.fn);
    const s = k ? blockDiffOf(k, o) : null;
    const v = k ? blockVerdict(k) : null;
    // the verdict is the function on screen's, as its diff is; another block kernel that differs is named apart
    const others = (p && Array.isArray(p.kernels) ? p.kernels : [])
      .filter(x => x && x !== k && x.scope === "block" && (blockVerdict(x) || {}).outcome === "differs")
      .map(x => String(x.kernel || x.symbol || "?"));
    if (others.length) d.other_kernels_differ = others.slice(0, 8);
    if (d.ok && v && v.outcome === "differs")
      // a loop count, a one-sided record or an EXIT differs with no value differing: the verdict says which
      return Object.assign({ ok: false, why: v.reason && v.reason !== "values" && v.text
                               ? "the __sass__ block differs from its else reference: " + String(v.text).replace(/^differs: /, "")
                               : "the __sass__ block's values differ from its else reference", diff: s,
                             verdict: "differs" },
                           others.length ? { other_kernels_differ: d.other_kernels_differ } : {});
    if (s) d.diff = s;
    // "not compared" is neither a pass nor a failure: `ok` is null and `why` says what went uncompared
    if (d.ok && v && v.outcome === "not_compared") {
      d.ok = null; d.why = String(v.text || "not compared");
      if (v.why) d.reference_why = String(v.why).slice(0, 400);     // which blocks have no else
    }
    if (d.ok !== false && v && v.outcome) d.verdict = v.outcome;
    return d;
  }
  // A block entry's one verdict (trace.trace_verdict); a reply from before it judges by `identical`
  function blockVerdict(k) {
    if (k.verdict && typeof k.verdict === "object") return k.verdict;
    return k.diff && k.diff.identical === false ? { outcome: "differs" } : null;
  }
  // The block trace of the function on screen in a trace reply (none when it has none), or the first one when the
  // result names no function.
  function blockEntry(p, fn) {
    const ks = p && Array.isArray(p.kernels) ? p.kernels.filter(k => k && k.scope === "block") : [];
    return fn ? ks.find(k => k.kernel === fn || k.symbol === fn) || null : ks[0] || null;
  }
  const short = (v) => (Array.isArray(v) ? v.slice(0, 8).map(fin) : fin(v));
  function blockDiffOf(k, o) {
    const d = k.diff;
    if (!d || typeof d !== "object") return { identical: null, why: "no else reference ran beside the __sass__ blocks" };
    const yesNo = (x) => (x === true ? true : x === false ? false : null);
    const out = { identical: yesNo(d.identical), complete: yesNo(d.complete) };
    if (d.inputs && d.inputs.same === false) out.inputs_differ = String(d.inputs.note || "the two sides ran on other inputs");
    if (d.complete === false && d.partial && typeof d.partial === "object") {
      const why = ["a", "b"].flatMap(s => (Array.isArray(d.partial[s]) ? d.partial[s] : [])
        .map(w => (s === "a" ? "SASS: " : "CUDA: ") + String(w).slice(0, 200)));
      if (why.length) out.partial = why.slice(0, 4);
    }
    if (Number.isInteger(d.threads_diverged)) out.threads_diverged = d.threads_diverged;
    if (Number.isInteger(d.threads_compared)) out.threads_compared = d.threads_compared;
    const fd = d.first_diff && typeof d.first_diff === "object" ? d.first_diff : null;
    if (fd) {
      // the point that differs (trace_view.points_table: its __sass__ block), and the thread as the launch numbers it
      const pt = ((k.point_values || {}).rows || []).find(r => r && r.id === fd.sub_id) || null;
      const f = {};
      if (pt && pt.block != null) f.block = pt.block;
      if (Number.isInteger(fd.line) && fd.line > 0) {
        const file = o && o.fileOfLine ? o.fileOfLine(fd.line, null, null) : null;
        f.at = file ? file + ":" + fd.line : String(fd.line);
      }
      if (fd.text != null) f.point = String(fd.text).slice(0, 200);
      const dims = (k.launch || {}).block;
      const bt = (Array.isArray(dims) ? dims : [dims]).reduce((n, x) => n * (Number(x) > 0 ? Number(x) : 1), 1);
      if (Number.isInteger(fd.tid) && fd.tid >= 0) {
        f.thread_block = Math.floor(fd.tid / bt); f.thread = fd.tid % bt; f.lane = (fd.tid % bt) % 32;
      }
      if (Number.isInteger(fd.iter) && fd.iter > 0) f.iter = fd.iter;
      f.sass = short(fd.a_value); f.cuda = short(fd.b_value);
      out.first = f;
    }
    return out;
  }
  // An inline SASS patch's warnings an agent reads (livearmed.js patchLanded keeps them all)
  const WARNINGS_KEPT = 8, WARNING_CHARS = 300;
  // The build of a loop record (livearmed.js buildSummary): ok, or why and the compiler's first words.
  function buildDigest(b) {
    if (!b || b.ok !== true) {
      const out = { ok: false, why: whyOf(b) };
      if (b?.diagnostics?.length) {
        out.why = b.diagnostics[0].message;
        out.file = b.diagnostics[0].file;
        out.line = b.diagnostics[0].line;
        out.diagnostics = b.diagnostics;
      }
      if (b && typeof b.stderr === "string" && b.stderr) out.stderr = b.stderr.slice(0, 4000);
      // a refused inline SASS patch's code and fix (livearmed.js patchFailed), to branch on as sassref.html says
      if (b && typeof b.code === "string" && b.code) out.code = b.code;
      if (b && typeof b.hint === "string" && b.hint) out.hint = b.hint;
      return out;
    }
    const out = { ok: true }, regs = {};
    (b.kernels || []).forEach((k) => { if (k && k.function && Number.isFinite(k.registers)) regs[k.function] = k.registers; });
    if (Object.keys(regs).length) out.registers = regs;
    // an inline SASS patch's warnings and a schedule nothing verified (a forced build, serve/inline_sass_ops.py
    // unverified_schedule), which the loop record keeps from the patch reply (livearmed.js patchLanded)
    // and what the build says of its source (the reply's cluster_dims_warning, which the record keeps too),
    // one entry a place, so the cut below never takes a second place's words
    const ws = (Array.isArray(b.warnings) ? b.warnings : [])
      .concat(typeof b.cluster_dims_warning === "string" ? b.cluster_dims_warning.split("\n") : [])
      .filter(w => typeof w === "string" && w.trim());
    if (ws.length) out.warnings = ws.slice(0, WARNINGS_KEPT).map(w => w.slice(0, WARNING_CHARS));
    if (b.unverified_schedule) out.unverified = true;
    return out;
  }
  function digest(kind, p, o) {
    o = o || {};
    if (kind === "build") return buildDigest(p);
    // (a time against an earlier version is a bench_pair reply: o.against names that version)
    const pair = kind === "time" && !!o.against;
    const d = pair ? pairTimeDigest(p, o.against) : kind === "time" ? timeDigest(p, o) : kind === "check" ? checkDigest(p)
      : kind === "ktime" ? ktimeDigest(p, o) : kind === "cuda_trace" ? traceDigest(p, o) : plainDigest(p);
    // whether a time's outputs were checked, and how (serve/run_outcome.py)
    if (kind === "time" && !pair && p && p.outcome && typeof p.outcome.state === "string") d.outputs = p.outcome.state;
    // every GPU kind launches. The serve names a guessed launch only when it launched (default_launch.py
    // launch_state), and a failed result says so too, because a guess is a common cause of the failure. A pair names
    // each side's (pair_ops.py _with_default_launch), and b is the code now.
    const dl = p && (pair ? (p.default_launch && p.default_launch.b) || (p.b && p.b.default_launch)
      : p.default_launch || (p.patched && p.patched.default_launch));
    const warning = p ? launchWarning(dl) : null;
    if (warning) d.warning = warning;
    // The agent's state file keeps the device alongside the numbers, even when it omits the full result.
    if (p && typeof p === "object") {
      const boards = [(p.execution || {}).gpu, p.gpu, ((p.ktime || {}).run_provenance || {}).gpu,
                      ((p.sasstrace || {}).run_provenance || {}).gpu];
      if (kind === "cuda_trace" && Array.isArray(p.kernels))
        boards.push(...p.kernels.map(k => k && (k.execution || {}).gpu));
      const device = boards.map(g => g && (g.device_name || g.name || g.device))
        .find(n => typeof n === "string" && n.trim());
      const label = (p.run || {}).gpu_type || p.gpu_type || (p.gpu || {}).type || (pair && (p.gpu || {}).gpu_type)
        || (boards.find(g => g && g.gpu_type_requested) || {}).gpu_type_requested;
      if (device) d.device = ResultGpu.name(label, device);
      if (typeof label === "string" && label.trim()) d.gpu_type = label.trim();
    }
    return d;
  }
  // The id an agent fetches the whole result by (go "get", docs/PAIR_LOOP.md "The protocol").
  function idOf(kind, p, fn) {
    if (!p || typeof p !== "object") return null;
    if (kind === "cuda_trace") {
      // a block trace's entry has no id of its own: its SASS path's is the one to read (sides.sass)
      const idOfK = (k) => (k && typeof k.id === "string" && k.id) ||
        (k && k.sides && k.sides.sass && typeof k.sides.sass.id === "string" && k.sides.sass.id) || null;
      const ks = Array.isArray(p.kernels) ? p.kernels.filter(idOfK) : [];
      const k = ks.find(x => x.kernel === fn || x.symbol === fn) || ks[0];
      return k ? idOfK(k) : null;
    }
    // a run the serve did not store (a pending apply, a profile with persisted false) has no id to fetch. A phase-A
    // time (it rode the build) is held under its id and stored when the build's verify lands, usually within
    // seconds (serve/phase_a_runs.py), so its id fetches it from then on.
    if (p.persisted === false && p.persist_pending !== true) return null;
    return typeof p.run_id === "string" && p.run_id ? p.run_id : null;
  }

  // ------------------------------------------------------------------ the history ring
  // 20261014T174512Z_v3d7e_agent-r7_time-412.3us.json: when, which code, who (and which request), what, the headline.
  const safe = (s, n) => String(s == null ? "" : s).replace(/[^A-Za-z0-9.+]+/g, "-").replace(/^-+|-+$/g, "").slice(0, n);
  const stamp = (at) => new Date(at).toISOString().replace(/\.\d+Z$/, "Z").replace(/[-:]/g, "");
  function num(x) { return Math.abs(x) >= 1000 ? String(Math.round(x)) : String(Number(x.toPrecision(4))); }
  function headlineOf(kind, d) {
    if (kind === "check" && d && UNCHECKED.indexOf(d.outputs) >= 0) return "unchecked";
    if (!d || d.ok === false) return "FAILED";
    if (d.ok === null) return "notcompared";
    if (kind === "time" && typeof d.median_us === "number") return num(d.median_us) + "us";
    if (kind === "ktime" && d.top_waits && d.top_waits[0]) {
      const t = d.top_waits[0], op = opcode(t.sass);
      if (op) return "top-" + op + (typeof t.share === "number" ? "-" + Math.round(t.share * 100) + "pct" : "");
    }
    return "ok";
  }
  function historyName(o) {
    const v = "v" + String(o.version || "").replace(/^v_/, "").slice(0, 4);
    const r = o.reqId != null && o.reqId !== "" ? "-r" + safe(o.reqId, 24) : "";
    const who = o.actor === "agent" ? "agent" + r : "human";
    const what = String(o.kind || "").replace(/_/g, "") + "-" + headlineOf(o.kind, o.digest);
    return `${stamp(o.at)}_${safe(v, 8)}_${who}_${safe(what, 48)}.json`;
  }
  // exactly the names historyName writes (a collision's -<n> included): another file in the folder is never trimmed
  const HIST_RE = /^\d{8}T\d{6}Z_v[0-9a-f]{0,4}_(?:agent(?:-r[A-Za-z0-9.+-]+)?|human)_[a-z]+-[A-Za-z0-9.+-]+\.json$/;
  const ringOwn = (n) => HIST_RE.test(String(n));
  function ringKeep(v) {
    if (v == null || v === "") return 50;
    const n = Math.floor(Number(v));
    return Number.isFinite(n) ? Math.max(1, Math.min(10000, n)) : 50;
  }
  // The names to delete, oldest first: only the ring's own files, never the newest `keep`. Names carry the second;
  // `written` (this page's names in the order it wrote them) orders one second's files.
  function ringTrim(names, keep, written) {
    const at = new Map((written || []).map((n, i) => [n, i]));
    const rank = (n) => (at.has(n) ? at.get(n) : -1);
    const own = (names || []).filter(ringOwn).sort((a, b) =>
      a.slice(0, 16) < b.slice(0, 16) ? -1 : a.slice(0, 16) > b.slice(0, 16) ? 1
        : rank(a) - rank(b) || (a < b ? -1 : a > b ? 1 : 0));
    const k = ringKeep(keep);
    return own.length > k ? own.slice(0, own.length - k) : [];
  }

  // ------------------------------------------------------------------ the code: versions and diffs
  function cyrb53(str) {
    let h1 = 0xdeadbeef, h2 = 0x41c6ce57;
    for (let i = 0; i < str.length; i++) {
      const ch = str.charCodeAt(i);
      h1 = Math.imul(h1 ^ ch, 2654435761);
      h2 = Math.imul(h2 ^ ch, 1597334677);
    }
    h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507);
    h1 ^= Math.imul(h2 ^ (h2 >>> 13), 3266489909);
    h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507);
    h2 ^= Math.imul(h1 ^ (h1 >>> 13), 3266489909);
    return (h2 >>> 0).toString(16).padStart(8, "0") + (h1 >>> 0).toString(16).padStart(8, "0");
  }
  // The code's id: a hash of every file's text (not the serve's version_id, which exists only after a build).
  // A bare content id, the state's "version" (codeVersion): only such a base gets the "not a version" words.
  const VERSION_RE = /^v_[0-9a-f]{12}$/;
  function codeVersion(files) {
    let s = "";
    for (const k of Object.keys(files || {}).sort()) s += k + "\u0000" + String(files[k]) + "\u0001";
    return "v_" + cyrb53(s).slice(0, 12);
  }
  function splitLines(t) {
    const s = String(t == null ? "" : t);
    if (!s) return [];
    const a = s.split("\n");
    if (a[a.length - 1] === "") a.pop();
    return a;
  }
  // Patience anchors keep distant edits separate. Hirschberg handles repeated lines with linear memory.
  function editScript(a, b) {
    const out = [];
    function lcsRow(A, B) {
      let row = new Uint32Array(B.length + 1);
      for (const a of A) {
        const next = new Uint32Array(B.length + 1);
        for (let j = 0; j < B.length; j++)
          next[j + 1] = a === B[j] ? row[j] + 1 : Math.max(row[j + 1], next[j]);
        row = next;
      }
      return row;
    }
    function walk(A, B) {
      let pre = 0, suf = 0;
      while (pre < A.length && pre < B.length && A[pre] === B[pre]) out.push([" ", A[pre++]]);
      while (suf < A.length - pre && suf < B.length - pre && A[A.length - 1 - suf] === B[B.length - 1 - suf]) suf++;
      const tail = A.slice(A.length - suf);
      A = A.slice(pre, A.length - suf); B = B.slice(pre, B.length - suf);
      if (!A.length) B.forEach(l => out.push(["+", l]));
      else if (!B.length) A.forEach(l => out.push(["-", l]));
      else {
        const positions = lines => {
          const m = new Map();
          lines.forEach((l, i) => m.set(l, m.has(l) ? -1 : i));
          return m;
        };
        const aa = positions(A), bb = positions(B), pairs = [];
        A.forEach((l, i) => { if (aa.get(l) === i && bb.get(l) >= 0) pairs.push([i, bb.get(l)]); });
        // Longest increasing subsequence of unique common lines.
        const ends = [], prev = [];
        pairs.forEach((pair, i) => {
          let lo = 0, hi = ends.length;
          while (lo < hi) { const m = (lo + hi) >>> 1; if (pairs[ends[m]][1] < pair[1]) lo = m + 1; else hi = m; }
          prev[i] = lo ? ends[lo - 1] : -1; ends[lo] = i;
        });
        if (ends.length) {
          const anchors = [];
          for (let i = ends.at(-1); i >= 0; i = prev[i]) anchors.push(pairs[i]);
          let x = 0, y = 0;
          for (const [i, j] of anchors.reverse()) { walk(A.slice(x, i), B.slice(y, j)); out.push([" ", A[i]]); x = i + 1; y = j + 1; }
          walk(A.slice(x), B.slice(y));
        } else if (!A.some(l => bb.has(l))) {
          A.forEach(l => out.push(["-", l])); B.forEach(l => out.push(["+", l]));
        } else if (A.length === 1) {
          const i = B.indexOf(A[0]);
          B.slice(0, i).forEach(l => out.push(["+", l])); out.push([" ", A[0]]);
          B.slice(i + 1).forEach(l => out.push(["+", l]));
        } else {
          const m = A.length >>> 1, left = lcsRow(A.slice(0, m), B), right = lcsRow(A.slice(m).reverse(), B.slice().reverse());
          let at = 0, best = -1;
          for (let j = 0; j <= B.length; j++) if (left[j] + right[B.length - j] > best) { best = left[j] + right[B.length - j]; at = j; }
          walk(A.slice(0, m), B.slice(0, at)); walk(A.slice(m), B.slice(at));
        }
      }
      tail.forEach(l => out.push([" ", l]));
    }
    walk(a, b);
    return out;
  }
  const range = (s, c) => (c === 1 ? String(s) : s + "," + c);
  function hunks(script, ctx) {
    const n = script.length, changes = [];
    for (let k = 0; k < n; k++) if (script[k][0] !== " ") changes.push(k);
    if (!changes.length) return [];
    const groups = [];
    let s = changes[0], e = changes[0];
    for (let c = 1; c < changes.length; c++) {
      if (changes[c] - e - 1 <= 2 * ctx) e = changes[c];
      else { groups.push([s, e]); s = e = changes[c]; }
    }
    groups.push([s, e]);
    const oldNo = new Array(n + 1), newNo = new Array(n + 1);
    let o = 1, w = 1;
    for (let k = 0; k < n; k++) {
      oldNo[k] = o; newNo[k] = w;
      if (script[k][0] !== "+") o++;
      if (script[k][0] !== "-") w++;
    }
    return groups.map(([g0, g1]) => {
      const from = Math.max(0, g0 - ctx), to = Math.min(n - 1, g1 + ctx);
      let oc = 0, nc = 0;
      const lines = [];
      for (let k = from; k <= to; k++) {
        const [op, l] = script[k];
        if (op !== "+") oc++;
        if (op !== "-") nc++;
        lines.push(op + l);
      }
      const os = oc ? oldNo[from] : oldNo[from] - 1, ns = nc ? newNo[from] : newNo[from] - 1;
      return `@@ -${range(os, oc)} +${range(ns, nc)} @@\n` + lines.join("\n") + "\n";
    });
  }
  const DIFF_CAP = 32000, DIFF_MORE = /* not a wait: a code example or abbreviated explanation. */ "… the diff is longer: read the files\n";
  // Unified diff of two {file: text} maps (three lines of context), capped in words.
  function unifiedDiff(a, b, opts) {
    a = a || {}; b = b || {};
    const cap = (opts && opts.cap) || DIFF_CAP;
    const names = Array.from(new Set(Object.keys(a).concat(Object.keys(b)))).sort();
    let out = "";
    for (const f of names) {
      const ta = String(a[f] == null ? "" : a[f]), tb = String(b[f] == null ? "" : b[f]);
      if (ta === tb) continue;
      const script = editScript(splitLines(ta), splitLines(tb));
      if (ta.endsWith("\n") !== tb.endsWith("\n") && script.at(-1)?.[0] === " ") {
        const last = script.pop()[1];
        script.push(["-", last], ["+", last]);
      }
      const oldLast = script.findLastIndex(([op]) => op !== "+"), newLast = script.findLastIndex(([op]) => op !== "-");
      for (const i of new Set([ta && !ta.endsWith("\n") ? oldLast : -1, tb && !tb.endsWith("\n") ? newLast : -1]))
        if (i >= 0) script[i][1] += "\n\\ No newline at end of file";
      const hs = hunks(script, 3);
      if (hs.length) out += `--- a/${f}\n+++ b/${f}\n` + hs.join("");
    }
    if (out.length <= cap) return out;
    const cut = out.lastIndexOf("\n", cap - DIFF_MORE.length);
    return out.slice(0, cut + 1) + DIFF_MORE;
  }
  // Who changed the code after the agent's base: every change has a number, the base is one of them. "human" when the
  // person changed it at all, "agent" when only the files did, else null.
  function editedBy(lastHumanN, lastAgentN, sinceN) {
    return lastHumanN > sinceN ? "human" : lastAgentN > sinceN ? "agent" : null;
  }
  // The person's changes since the base, as runs [{from, to}] (one run per stretch of the person's typing; the agent's
  // own edits between them are not runs), one unified diff each: the person's message, never the agent's own lines.
  function humanDiffOf(runs, opts) {
    const cap = (opts && opts.cap) || DIFF_CAP;
    let out = "";
    for (const r of runs || []) out += unifiedDiff(r.from, r.to, { cap: cap * 4 });
    if (out.length <= cap) return out;
    const cut = out.lastIndexOf("\n", cap - DIFF_MORE.length);
    return out.slice(0, cut + 1) + DIFF_MORE;
  }

  // Carry an agent's edits into the comparison base, leaving the person's pending edits out of it.
  // Boundaries come from the actual edit scripts, so insertions in either side keep current line numbers.
  function agentBase(base, before, after) {
    const out = Object.assign({}, base);
    for (const f of new Set([...Object.keys(before || {}), ...Object.keys(after || {})])) {
      if (before[f] === after[f]) continue;
      const a = splitLines(base[f] || ""), b = splitLines(before[f] || "");
      const left = [0], right = [0];
      let old = 0, cur = 0;
      const script = editScript(a, b);
      for (let i = 0; i < script.length;) {
        if (script[i][0] === " ") {
          old++; cur++; i++;
          left[cur] = right[cur] = old;
          continue;
        }
        const start = old, at = cur;
        while (i < script.length && script[i][0] !== " ") {
          if (script[i][0] !== "+") old++;
          if (script[i][0] !== "-") cur++;
          i++;
        }
        if (cur === at) { left[cur] = start; right[cur] = old; }
        else for (let j = at; j <= cur; j++)
          left[j] = right[j] = start + Math.floor((j - at) * (old - start) / (cur - at));
      }
      const changes = [];
      let pos = 0, change = null;
      for (const [op, text] of editScript(b, splitLines(after[f] || ""))) {
        if (op === " ") { change = null; pos++; continue; }
        if (!change) { change = { from: pos, to: pos, lines: [] }; changes.push(change); }
        if (op === "-") change.to = ++pos;
        else change.lines.push(text);
      }
      for (const c of changes.reverse()) {
        if (c.from === c.to) { a.splice(left[c.from], 0, ...c.lines); continue; }
        // A human deletion can sit between two replaced lines. Apply each surviving line separately so that
        // the comparison still contains the deleted line, even when the agent's replacement spans both sides.
        const count = c.to - c.from;
        for (let i = c.to - 1; i >= c.from; i--) {
          const start = Math.floor((i - c.from) * c.lines.length / count);
          const end = Math.floor((i - c.from + 1) * c.lines.length / count);
          a.splice(right[i], Math.max(0, left[i + 1] - right[i]), ...c.lines.slice(start, end));
        }
      }
      const newline = String(before[f] || "").endsWith("\n") === String(after[f] || "").endsWith("\n")
        ? String(base[f] || "").endsWith("\n") : String(after[f] || "").endsWith("\n");
      out[f] = a.join("\n") + (newline && a.length ? "\n" : "");
      if (!has(after, f)) delete out[f];
    }
    return out;
  }
  const changedLines = (a, b) => Object.keys(Object.assign({}, a, b)).reduce((n, f) => {
    const old = a?.[f] || "", now = b?.[f] || "";
    let added = 0, removed = 0, lines = 0;
    for (const [op] of editScript(splitLines(old), splitLines(now))) {
      if (op === " ") { lines += Math.max(added, removed); added = removed = 0; }
      else if (op === "+") added++; else removed++;
    }
    return n + (lines + Math.max(added, removed) || (old !== now ? 1 : 0));
  }, 0);

  // ------------------------------------------------------------------ say: the current code's results as one spoken line
  // For an agent that talks to the person (text to speech): words where a voice would stumble on symbols ("µs", "%",
  // "0x2f0"), three significant digits, the build alone when it failed. null while nothing landed for this code.
  const KIND_WORDS = { ncu: "the NCU profile", sass_trace: "the SASS trace", cuda_trace: "the CUDA trace" };
  const cap1 = (s) => s.charAt(0).toUpperCase() + s.slice(1);
  function spokenUs(x) {
    const r = Number(x.toPrecision(3));            // rounded first: 999.7 is "1 millisecond", not "1000 microseconds"
    const v = r >= 1000 ? Number((r / 1000).toPrecision(3)) : r, unit = r >= 1000 ? "millisecond" : "microsecond";
    return v + " " + unit + (v === 1 ? "" : "s");
  }
  function spokenRel(r, than) {
    const m = /^([+-])(\d+(?:\.\d+)?)%$/.exec(String(r == null ? "" : r));
    if (!m) return null;
    const v = Number(m[2]);
    // a time 52.8 percent lower is 2.1 times as fast, not "52.8 percent faster", so the words say which way it moved
    return v < 0.05 ? "the same as " + than : (m[1] === "-" ? "down " : "up ") + v + " percent from " + than;
  }
  // A file name as a voice reads it: "matmul.cu" is "matmul dot C U", because "matmul.cu" is read as one word.
  function spokenFile(name) {
    const base = String(name).replace(/^.*[\\/]/, "");
    const m = /^(.*)\.([A-Za-z0-9]+)$/.exec(base);
    const stem = (m ? m[1] : base).replace(/_+/g, " ");
    if (!m) return stem;
    return stem + " dot " + (m[2].length <= 3 ? m[2].toUpperCase().split("").join(" ") : m[2]);
  }
  // A launch as a voice reads it: "1 block of 32 threads", the grid and the block each as one count.
  function spokenLaunch(l) {
    if (!l || l.grid == null || l.block == null) return null;
    const n = (v) => (Array.isArray(v) ? v : [v]).reduce((a, x) => a * (Number(x) > 0 ? Number(x) : 1), 1);
    const g = n(l.grid), b = n(l.block);
    return g + " block" + (g === 1 ? "" : "s") + " of " + b + " thread" + (b === 1 ? "" : "s");
  }
  // A guessed launch in words (launchWarning's two kinds), or null. Only a launch whose grid and block both defaulted
  // is "the built-in default launch"; a part left to the default is named alone.
  function spokenGuess(e) {
    const w = e && typeof e.warning === "string" ? e.warning : "";
    if (/^made-up sizes/.test(w)) return "on made-up sizes, so set the plan's real sizes first";
    const m = /^default launch: no plan, stored launch or request set its (.+?), so this ran/.exec(w);
    if (!m) return null;
    if (m[1] !== "grid and block" && m[1] !== "launch") return "on the built-in default " + m[1] + ", so set a launch plan first";
    const geo = spokenLaunch(e.launch);
    return "on the built-in default launch" + (geo ? " of " + geo : "") + ", so set a launch plan first";
  }
  // A time's launch in words: a guessed launch first, because a time of it says little about the code.
  // A time paired with an earlier version in one dispatch: the pair's call in words.
  function spokenPair(v) {
    if (!v || typeof v.against !== "string" || !/^v_/.test(v.against)) return null;
    const than = "version " + v.against.slice(2, 6) + ", timed together";
    if (v.call === "PARITY") return "the same as " + than;
    if ((v.call === "FASTER" || v.call === "SLOWER") && typeof v.delta_pct === "number")
      return (v.delta_pct < 0 ? "down " : "up ") + Math.abs(v.delta_pct) + " percent from " + than;
    return "no call against " + than;
  }
  function spokenTimeNote(t) {
    return spokenGuess(t) || spokenPair(t.verdict) || spokenRel(t.vs_original, "the original") ||
      spokenRel(t.vs_ref, "the reference") ||
      spokenRel(t.vs_baseline, "the first time") ||
      (t.original_launch_differs ? "the original ran at another launch, so there is no comparison" : null) ||
      (t.ref_launch_differs ? "the reference ran at another launch, so there is no comparison" : null) ||
      (t.new_launch ? "the first time at this launch" : null);
  }
  function spokenWait(t) {
    const op = opcode(t.sass), at = t.at ? /^(.*):(\d+)$/.exec(t.at) : null;
    const where = at ? "line " + at[2] + " of " + spokenFile(at[1]) : t.at ? "line " + t.at
      : t.pc ? "address " + parseInt(t.pc, 16) : null;
    return "the top wait is " + (op || "one instruction") + (where ? " at " + where : "") +
      (typeof t.share === "number" ? ", " + Math.round(t.share * 100) + " percent"
        : typeof t.cycles === "number" ? ", " + t.cycles + " cycles" : "");
  }
  // A reason as a voice reads it: nvcc's "kernel.cu(3): error: expected a ";"" is "at line 3 of kernel dot C U: expected
  // a semicolon"; a quoted punctuation mark is named, other quotes and backticks dropped.
  const MARKS = { ";": "semicolon", ",": "comma", ":": "colon", ".": "period", "(": "opening parenthesis",
                  ")": "closing parenthesis", "{": "opening brace", "}": "closing brace", "[": "opening bracket",
                  "]": "closing bracket", "<": "less-than sign", ">": "greater-than sign", "=": "equals sign" };
  function spokenWhy(why, n) {
    let s = String(why == null || why === "" ? "no reason given" : why).split("\n")[0].trim();
    if (s === "outputs rejected") return "the outputs were rejected";
    const at = /^(\S+?)\((\d+)\):\s*(?:error|warning):\s*(.*)$/i.exec(s);
    if (at) s = "at line " + at[2] + " of " + spokenFile(at[1]) + ": " + at[3];
    s = s.replace(/["'`]([;:,.(){}[\]<>=])["'`]/g, (m, c) => MARKS[c]).replace(/["`]/g, "")
      .replace(/\s*\([^()]*\)/g, "");            // a parenthesis is detail a listener can read on screen
    // cut at a word, never on a mark a voice would read out, and end without one: the caller adds the period
    if (s.length > n) s = s.slice(0, s.lastIndexOf(" ", n) > 0 ? s.lastIndexOf(" ", n) : n);
    return s.replace(/[\s.,;:…]+$/, "");
  }
  // a passed check's words from the serve's word (run_outcome.py compare_word): "match" only for outputs identical bit
  // for bit, so a pass within tolerance or in a sample is not said to match
  const SAID = { identical: "match the %", "identical in a sample": "match the % where it was sampled",
                 "within tolerance": "are within tolerance of the %" };
  function sayOf(latest) {
    const l = latest || {}, out = [];
    const b = l.build;
    if (b && b.ok === false) {
      const w = spokenWhy(b.why, 280);
      return "The build failed" + (/^at line /.test(w) ? " " + w : /^(failed|no reason given)$/i.test(w) ? "" : ": " + w) + ".";
    }
    const t = l.time;
    if (t && t.ok && typeof t.median_us === "number") {
      const note = spokenTimeNote(t);
      out.push(spokenUs(t.median_us) + (note ? ", " + note : ""));
    } else if (t && t.ok === false) {
      const w = spokenWhy(t.why, 120), g = spokenGuess(t);
      out.push((/^the outputs/.test(w) ? w : "the time failed: " + w) + (g ? ", " + g : ""));
    }
    const c = l.check;
    const said = c && has(SAID, c.word) ? SAID[c.word] : "passed the check against the %";
    if (c && c.ok) out.push(c.against ? "the outputs " + said.replace("%", c.against === "expected" ? "expected outputs"
      : c.against) : "the outputs check passed");
    else if (c && UNCHECKED.indexOf(c.outputs) >= 0)
      out.push("the outputs were not checked, because " + (c.against ? "the run read back no outputs"
        : "nothing was there to compare them with"));
    else if (c && c.ok === false) out.push("the outputs check failed: " + spokenWhy(c.why, 120));
    // a guessed launch is said once and early, before the cap can cut it: the time says it, else the first other
    // kind that ran on one
    if (!spokenGuess(t)) {
      const g = ["check", "ktime"].concat(Object.keys(KIND_WORDS)).map(kind => spokenGuess(l[kind])).find(Boolean);
      if (g) out.push("it ran " + g);
    }
    const k = l.ktime;
    if (k && k.ok && k.top_waits && k.top_waits[0]) out.push(spokenWait(k.top_waits[0]));
    else if (k && k.ok) out.push("the Warp timeline is in");
    else if (k && k.ok === false) out.push("the Warp timeline failed: " + spokenWhy(k.why, 120));
    for (const kind of Object.keys(KIND_WORDS)) {
      const e = l[kind];
      if (e) out.push(KIND_WORDS[kind] + (e.ok ? " is in" : e.ok === null ? " was not compared: " + spokenWhy(String(e.why || "").replace(/^not compared: /, ""), 80)
        : " failed: " + spokenWhy(e.why, 80)));
    }
    if (!out.length && b && b.ok) {
      const regs = b.registers ? Object.keys(b.registers).map(f => f + " uses " + b.registers[f] + " registers") : [];
      out.push("it builds" + (regs.length === 1 ? ": " + regs[0] : ""));
    }
    if (!out.length) return null;
    const s = out.map(cap1).join(". ") + ".";
    return s.length > 300 ? s.slice(0, 299) + /* not a wait: a code example or abbreviated explanation. */ "…" : s;
  }

  const LATEST = ["build"].concat(KINDS);
  // The whole picture (kscope-pair@1): ids and digests only; a result of other code is not in latest (the history keeps it).
  function stateDoc(m) {
    m = m || {};
    const latest = {};
    for (const k of LATEST) {
      const e = m.latest && m.latest[k];
      latest[k] = e && e.version === m.version ? e : null;
    }
    const out = {
      // the time of this write
      schema: "kscope-pair@1", seq: m.seq || 0, alive_at: new Date(m.at || 0).toISOString(), kernel: m.kernel || null,
      version: m.version || null, base: m.base || null, edited_by: m.editedBy || null, since_agent: m.sinceAgent || null,
      human_diff: m.editedBy === "human" && m.humanDiff ? m.humanDiff : null,
      sources: m.files || null,
      base_warning: m.baseWarning || null,
      conflicts: m.conflicts && m.conflicts.length ? m.conflicts.slice() : null,
      allowed: (m.allowed || []).slice(), mode: m.mode === "cheap" ? "cheap" : "fast",
      requests: m.requests || {}, latest, say: sayOf(latest),
      baselines: Array.isArray(m.baselines) && m.baselines.length ? m.baselines.slice() : null,
      human_focus: m.humanFocus || null, human_selection: m.humanSelection || null, settings: m.settings || null,
      history: m.history || null, previous: m.previous || null, go_error: m.goError ? m.goError.why : null,
      go_error_id: m.goError ? m.goError.id : null,      // the id of the go it answers, so it is never another's
    };
    if (m.launch && typeof m.launch === "object") out.launch = m.launch;
    else if (m.compareAgainst !== undefined || m.expected !== undefined)
      out.launch = { compare_against: m.compareAgainst || null, expected: m.expected !== false };
    return out;
  }
  // The folder gets the picture as two files (docs/PAIR_LOOP.md "The folder"). kscope-state.json holds what an agent
  // reads every time, and with it each small key that is null or empty unless the agent must act on it now.
  // kscope-extra.json holds the rest, which an agent opens only when it needs one of those keys. Both carry the
  // publication's base and seq, so an agent can tell that the two come from one publication. A history file keeps the
  // whole picture in one document (kscope-pair@1, as the single state file was).
  const STATE_KEYS = ["schema", "seq", "base", "kernel", "alive_at", "edited_by", "human_diff", "base_warning",
                      "not_on_disk", "go_error", "go_error_id", "requests", "latest", "say", "human_focus",
                      "human_selection", "ready"];
  const EXTRA_KEYS = ["version", "since_agent", "sources", "settings", "allowed", "mode", "conflicts", "baselines",
                      "history", "previous", "workspace", "built", "launch", "version_ids", "human_base",
                      "go_read", "agent_seq", "written_back"];
  // (every key that is not the state's goes to the extra file, so a new key is never lost; the test holds the extra
  // file to EXTRA_KEYS, the list the docs name)
  function pairFiles(doc) {
    const pick = (out, keys) => { for (const k of keys) if (has(doc, k) && !has(out, k)) out[k] = doc[k]; return out; };
    return { state: pick({ schema: "kscope-pair@2" }, STATE_KEYS),
             extra: pick({ schema: "kscope-pair-extra@1", seq: doc.seq, base: doc.base, kernel: doc.kernel },
                         EXTRA_KEYS.concat(Object.keys(doc).filter(k => STATE_KEYS.indexOf(k) < 0))) };
  }

  // ------------------------------------------------------------------ the SASS listing (go "get": ["sass"])
  // A control word ([stall, yield, write barrier, read barrier, wait mask], flow.ctrl's order) as a __sass__ control
  // span (docs/INLINE_SASS.md: {S<0-15> [Y] W<0-5|-> R<0-5|-> B<list|->}, as sasstransfer.js ctrlSpan writes it), or
  // null when the word is not there.
  const pcNum = (v) => { const t = pcText(v); return t == null ? null : parseInt(t, 16); };
  const SASS_ARGS = ["from", "to", "src"];
  const SASS_LEGEND = "one instruction per line: its address, its control bits as a __sass__ control span when the " +
    "listing has them (never for a word that sets the reserved scoreboard 6, which a span cannot hold), the " +
    "instruction, and after // the source line it maps to (and the line it was inlined from)";
  // The listing's rows ({pc, sass, src, inlined_from, ctrl} per instruction, {label} per label, in order) as text, one
  // instruction per line, each control word written by span (sasstransfer.js ctrlSpan, which throws for a word no
  // span can hold: that row has none). args: from and to (addresses, both kept) or src ("kernel.cu:40" or
  // "kernel.cu:40-52"), which keeps the rows that map there. -> {text, instructions, from, to, controls} or {why}.
  function sassListing(rows, args, span) {
    args = args && typeof args === "object" ? args : {};
    const bad = Object.keys(args).filter(k => SASS_ARGS.indexOf(k) < 0);
    if (bad.length) return { why: 'args for sass take from and to (addresses, like "0x0100") or src (a source line, ' +
                                   'like "kernel.cu:40", or lines, like "kernel.cu:40-52"), not ' + bad.join(", ") };
    const lo = args.from == null ? null : pcNum(args.from), hi = args.to == null ? null : pcNum(args.to);
    if ((args.from != null && lo == null) || (args.to != null && hi == null))
      return { why: 'from and to are SASS addresses, like "0x0100"' };
    let src = null;
    if (args.src != null) {
      const m = /^(.+):(\d+)(?:-(\d+))?$/.exec(String(args.src).trim());
      if (!m) return { why: 'src is a source line, like "kernel.cu:40", or lines, like "kernel.cu:40-52"' };
      src = { file: m[1], lo: Number(m[2]), hi: m[3] ? Number(m[3]) : Number(m[2]) };
    }
    const inSrc = (w) => {
      const m = /^(.*):(\d+)$/.exec(String(w || ""));
      if (!m) return false;
      const n = Number(m[2]), base = (s) => s.slice(s.lastIndexOf("/") + 1);
      return (m[1] === src.file || base(m[1]) === base(src.file)) && n >= src.lo && n <= src.hi;
    };
    const lines = [];
    let n = 0, ctrl = 0, first = null, last = null, label = [];
    for (const r of Array.isArray(rows) ? rows : []) {
      if (!r || typeof r !== "object") continue;
      if (r.label != null) { if (!src) label.push(String(r.label) + ":"); continue; }
      const at = pcNum(r.pc);
      if ((lo != null && !(at >= lo)) || (hi != null && !(at <= hi)) || (src && !inSrc(r.src) && !inSrc(r.inlined_from))) {
        label = [];
        continue;
      }
      lines.push(...label); label = [];
      let c = null;
      try { c = span && r.ctrl ? span(r.ctrl) : null; } catch (e) { c = null; }
      if (c) ctrl++;
      const sass = String(r.sass == null ? "" : r.sass).trim();
      const where = r.src ? r.src + (r.inlined_from ? " (inlined from " + r.inlined_from + ")" : "") : "";
      lines.push(pcText(at) + " " + (c ? c + " " : "") + sass + (where ? "  // " + where : ""));
      if (first == null) first = pcText(at);
      last = pcText(at); n++;
    }
    if (!n) return { why: lo != null || hi != null || src ? "no instruction of the listing is in that range"
                                                         : "the listing on screen has no instructions" };
    return { text: lines.join("\n") + "\n", instructions: n, from: first, to: last, controls: ctrl === n };
  }

  // ------------------------------------------------------------------ whole results, in files an agent can read
  // A fetched result goes to kscope-results/<request>.<kind>.json. Past PAGE_BYTES it is an outline: the same JSON with
  // each big value moved to page files of at most PAGE_BYTES each and named in its place by a stub,
  // {"$page": file, "pointer", "bytes"} for one value or {"$pages": [files], "pointer", "items"|"chars"|"keys", "bytes"}
  // for an array, a string or an object's keys cut into parts. `pointer` is the value's JSON pointer in the whole
  // result; a page holds {pointer, value} or {pointer, from, to, items|text|keys}. The MCP binding pages the same way
  // (serve/mcp_pages.py), but the page has the whole reply, so it writes every part at once.
  const RES = "kscope-results";
  const PAGE_BYTES = 65536;
  const ENVELOPE = 512;                      // a page's own keys around its part; its pointer is counted apart
  const TOO_BIG = 32 * 1024 * 1024;
  const KEY_MAX = 1024, POINTER_MAX = 2048;   // a key or a pointer past these leaves a page no room: refused
  const MAX_PAGES = 100000;                  // far above what 32 MB fills (pages are at least a quarter full)
  function utf8Bytes(t) {
    let n = 0;
    for (let i = 0; i < t.length; i++) {
      const c = t.charCodeAt(i);
      if (c < 0x80) n += 1;
      else if (c < 0x800) n += 2;
      else if (c >= 0xd800 && c < 0xdc00 && i + 1 < t.length) { n += 4; i++; }
      else n += 3;
    }
    return n;
  }
  const sizeOf = (v) => utf8Bytes(JSON.stringify(v));
  const pointerOf = (path) => path.map(k => "/" + String(k).replace(/~/g, "~0").replace(/\//g, "~1")).join("");
  // An own key set as a value, never through a setter, so a "__proto__" key stays a key.
  const setOwn = (o, k, v) => { Object.defineProperty(o, k, { value: v, enumerable: true, writable: true, configurable: true }); return o; };
  const copyOwn = (v, keys) => (keys || Object.keys(v)).reduce((o, k) => setOwn(o, k, v[k]), {});
  const HEAD_KEYS = ["ok", "stage", "code", "error", "hint", "file", "line", "diagnostics"];
  // The whole result as files of at most `limit` bytes each, newline included: {doc, pages: [{name, doc}], bytes},
  // or {error}. A value moved out is named in its place by {"$page": file, "pointer", "bytes"}, or by
  // {"$pages": [first, last], "files": "<base>.p<N>.json", "pointer", "items"|"chars"|"keys", "bytes"} when it was cut
  // into pages first..last, in order (an array's items, a string's text, an object's keys). A page holds
  // {pointer, value} or {pointer, from, to, items|text|keys}, and may hold stubs of its own.
  function pageResult(value, base, limit) {
    limit = limit || PAGE_BYTES;
    if (!(limit >= 8192)) throw new Error("a page under 8 KiB leaves no room for its part");
    const cap = limit - 1;
    const pages = [];
    const put = (doc) => { pages.push({ name: base + ".p" + (pages.length + 1) + ".json", doc }); return pages.length; };
    const fileOf = (n) => base + ".p" + n + ".json";
    const range = (first, last, pointer, extra) =>
      Object.assign({ $pages: [first, last], files: base + ".p<N>.json", pointer }, extra);
    // consecutive pages of at most `room` bytes: each item's size plus a comma
    function parts(count, sz, room, make) {
      const first = pages.length + 1;
      let from = 0, bytes = 2;
      for (let i = 0; i < count; i++) {
        if (i > from && bytes + sz[i] + 1 > room) { put(make(from, i)); from = i; bytes = 2; }
        bytes += sz[i] + 1;
      }
      put(make(from, count));
      return [first, pages.length];
    }
    function cut(v, path, budget) {
      const size = sizeOf(v);
      if (size <= budget) return v;
      const pointer = pointerOf(path);
      if (sizeOf(pointer) > POINTER_MAX) throw new Error("a value sits deeper than a page can name");
      const room = cap - ENVELOPE - sizeOf(pointer);
      if (typeof v === "string") {
        const first = pages.length + 1;
        for (let i = 0; i < v.length;) {
          let n = Math.min(v.length - i, room);
          for (let s = sizeOf(v.slice(i, i + n)); s > room && n > 1; s = sizeOf(v.slice(i, i + n)))
            n = Math.max(1, Math.min(n - 1, Math.floor(n * room / s)));
          // never between the two halves of a surrogate pair: each part is a whole string
          const c = v.charCodeAt(i + n - 1);
          if (n > 1 && i + n < v.length && c >= 0xd800 && c < 0xdc00) n--;
          put({ pointer, from: i, to: i + n, text: v.slice(i, i + n) });
          i += n;
        }
        return range(first, pages.length, pointer, { chars: v.length, bytes: size });
      }
      if (Array.isArray(v)) {
        const items = v.map((x, i) => cut(x, path.concat(i), room - 16));
        const [first, last] = parts(items.length, items.map(sizeOf), room,
                                    (a, b) => ({ pointer, from: a, to: b, items: items.slice(a, b) }));
        return range(first, last, pointer, { items: v.length, bytes: size });
      }
      // an object: its biggest values go to pages of their own until it fits
      const out = copyOwn(v);
      const keys = Object.keys(out);
      if (keys.some(k => sizeOf(k) > KEY_MAX)) throw new Error("a key is longer than a page can hold beside its value");
      let total = size;
      const big = keys.map(k => [k, sizeOf(out[k])]).sort((x, y) => y[1] - x[1]);
      for (const [k, s] of big) {
        if (total <= budget || s < room / 4) break;
        const sub = path.concat(k), ptr = pointerOf(sub);
        const pageRoom = cap - ENVELOPE - sizeOf(ptr);
        let stub;
        if (s <= pageRoom) stub = { $page: fileOf(put({ pointer: ptr, value: out[k] })), pointer: ptr, bytes: s };
        else {
          // too big for one page: its own outline, which is a stub already when the value was cut into pages
          const o = cut(out[k], sub, typeof out[k] === "string" || Array.isArray(out[k]) ? -1 : pageRoom);
          stub = o && o.$pages && o.pointer === ptr ? o : { $page: fileOf(put({ pointer: ptr, value: o })), pointer: ptr, bytes: s };
        }
        total += sizeOf(stub) - s;
        setOwn(out, k, stub);
      }
      if (total <= budget) return out;
      // still too many keys for one file: the keys go to pages in their order; at the top, a refusal's words stay
      const [first, last] = parts(keys.length, keys.map(k => sizeOf(k) + 1 + sizeOf(out[k])), room,
                                  (a, b) => ({ pointer, from: a, to: b, keys: copyOwn(out, keys.slice(a, b)) }));
      const head = path.length ? {} : copyOwn(out, HEAD_KEYS.filter(k => keys.includes(k) &&
        (out[k] === null || typeof out[k] !== "object") && sizeOf(out[k]) <= 2000));
      return Object.assign(head, range(first, last, pointer, { keys: keys.length, bytes: size }));
    }
    const bytes = sizeOf(value);
    if (bytes > TOO_BIG) return { error: "the result is " + Math.round(bytes / 1048576) + " MB, more than the 32 MB the page writes" };
    let doc;
    try { doc = cut(value, [], cap); } catch (e) { return { error: "it cannot be paged: " + e.message }; }
    // the bounds hold by construction; this check says so rather than write a file past them
    if (sizeOf(doc) > cap || pages.some(pg => sizeOf(pg.doc) > cap)) return { error: "a page came out over the limit" };
    if (pages.length > MAX_PAGES) return { error: "it would take more than " + MAX_PAGES + " pages" };
    return { doc, pages, bytes };
  }
  // A request's files are named by its id: a short lower-case id of plain characters as it is, any other id by "_" and
  // a hash, then its plain characters. A plain id never starts with "_", so two ids never share a file, a folder that
  // ignores case included, and no name starts with a name Windows keeps for a device.
  const PLAIN_ID = /^[a-z0-9][a-z0-9.+-]{0,39}$/;
  const DEVICE = /^(con|prn|aux|nul|com\d|lpt\d)(\.|$)/;
  function resultBase(id) {
    const t = String(id);
    return PLAIN_ID.test(t) && !DEVICE.test(t) && !t.endsWith(".") ? t
      : "_" + cyrb53(t) + "-" + safe(t, 24).toLowerCase();
  }
  const RESULT_KEY = new RegExp("^(plan-save|" + GET_KINDS.join("|") + ")(-\\d{1,2})?$");
  // Every file the page wrote for a request, from its `pages` (each key and how many pages it has): the page deletes
  // only these, so a file it did not write is never touched.
  function resultFiles(id, pages) {
    const out = [];
    for (const key of Object.keys(pages || {})) {
      const n = Math.floor(Number(pages[key]));
      if (!RESULT_KEY.test(key) || !(n >= 0)) continue;
      const base = resultBase(id) + "." + key;
      out.push(base + ".json");
      for (let i = 1; i <= Math.min(n, MAX_PAGES); i++) out.push(base + ".p" + i + ".json");
    }
    return out;
  }

  // Why the agent gets no SASS rows of the build on screen, or null: the rows are NVRTC's preview, which nvcc's build
  // has not confirmed (lineinfo_split/nvrtc_preview.py), and an agent sees no chip that says so. `data`: the artifact on
  // screen (app.js DATA).
  function previewWhy(data) {
    return data && data.preview ? "the SASS on screen is NVRTC's preview, which nvcc's build has not confirmed: ask " +
      "again once the build is done (want build waits for it)" : null;
  }

  const logic = { KINDS, STEP, normKind, previewWhy, kindOfStep, allowedOf, allowedText, parseGo, plan, startState, pcText, focusOf,
                  digest, idOf, launchOf, sameLaunch, basisOf, baselinesAfter, historyName, ringTrim, ringOwn, ringKeep, codeVersion, unifiedDiff, editedBy, humanDiffOf,
                  stateDoc, STATE_KEYS, EXTRA_KEYS, pairFiles, sayOf, agentBase, changedLines,
                  opcode, GET_KINDS, getKind, planPath, pageResult, resultBase, resultFiles, PAGE_BYTES,
                  checkRows, blockEntry, sassListing, NOT_ALLOWED, ADD_WHY, RESERVED, addRefusals, addAnswer };
  const EXPORTED = {
    logic, Folder, ResultGpu, AGENT_MARK, LATEST, RES, SASS_LEGEND, VERSION_RE,
    addWhy, cyrb53, focusText, has, listOf, pick, same, short, whyOf,
  };
  if (typeof window === "object") window.PairLoopLogic = EXPORTED;
  if (typeof module === "object" && module.exports) module.exports = EXPORTED;
})();
