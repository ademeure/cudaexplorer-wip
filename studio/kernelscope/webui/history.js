"use strict";
// One bounded pane, several projections of the store's one past (timeline, runs, experiment tree, activity).
// The store is the durable copy; this pane only views it. Records are normalized and clamped: a projection holds
// at most MAX_NODES, a paint emits at most MAX_ROWS rows, and the pane keeps a constant set of delegated listeners.

(function () {
  const ResultGpu = typeof module === "object" && module.exports ? require("./resultgpu.js") : window.ResultGpu;
  const _esc = (s) => String(s).replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;",
       "'": "&#39;" }[c]));
  const esc = (typeof Panes === "object" && Panes && Panes.esc) || _esc;
  const netFetch = (url, opts) => (typeof KNet !== "undefined" && KNet && KNet.profiledFetch ? KNet.profiledFetch
    : ((typeof BuildProfile !== "undefined" && BuildProfile && BuildProfile.fetch) ? BuildProfile.fetch : fetch))(url, opts);
  // A version id's face is its shortest unique prefix (vname.js); a cubin hash shows its first 10 characters.
  let _vn = null;
  // Declared before any function that reads it (a row's [preview] button) can run.
  let CUR_K = null;
  const vshort = (v) => {
    v = String(v || "");
    if (!/^v_[0-9a-f]+$/.test(v)) return v.slice(0, 10);
    if (!_vn) _vn = (typeof KVName !== "undefined" && KVName) ||
      (typeof require === "function" ? require("./vname.js") : null);
    return _vn ? _vn.short(v) : v.slice(0, 10);
  };
  const _fnNames = () => (typeof window !== "undefined" && window.FnNames) || null;
  const fnShort = (fn) => {
    const F = _fnNames();
    return (F && fn) ? F.label(String(fn)) : (fn == null ? "" : String(fn));
  };

  const MAX_NODES = 1500;          // records held in JS
  const MAX_ROWS = 300;            // TOTAL <tr> per paint, details included
  const MAX_OPEN = 20;             // simultaneously expanded rows
  const MAX_DEPTH = 12;            // indent clamp (row width stays bounded)
  const MAX_RAW_CHARS = 8000;      // per-record detail dump, clamped

  const VIEWS = ["timeline", "runs", "experiments", "activity"];

  const _s = (v, n) => (typeof v === "string" && v
    ? v.slice(0, n || 200) : null);
  const _n = (v) => (typeof v === "number" && isFinite(v) ? v : null);
  const _b = (v) => (typeof v === "boolean" ? v : null);

  function pickView(v) {
    return VIEWS.indexOf(String(v)) >= 0 ? String(v) : VIEWS[0];
  }

  const _RAW_CUT = /* not a wait: truncated text or a range. */ "\n… (truncated at " + MAX_RAW_CHARS + " chars — the " +
    "whole record is in the server's own catalog)";
  const _ENOUGH = {};              // thrown when the budget is spent
  function _put(out, s) {
    out.parts.push(s);
    out.n += s.length;
    if (out.n > MAX_RAW_CHARS + 64) throw _ENOUGH;
  }
  const _skip = (v) => (v === undefined || typeof v === "function"
    || typeof v === "symbol");
  function _dump(v, ind, out, seen) {
    if (v === null || typeof v === "number" || typeof v === "boolean"
        || typeof v === "string") {
      _put(out, JSON.stringify(v));            // numbers: non-finite -> null
      return true;
    }
    if (typeof v !== "object") {
      if (typeof v === "bigint") throw new TypeError("bigint");
      return false;                            // undefined/function/symbol
    }
    if (seen.indexOf(v) >= 0) throw new TypeError("circular");
    seen.push(v);
    const pad = ind + "  ";
    if (Array.isArray(v)) {
      if (!v.length) _put(out, "[]");
      else {
        for (let i = 0; i < v.length; i++) {
          _put(out, (i ? ",\n" : "[\n") + pad);
          if (!_dump(v[i], pad, out, seen)) _put(out, "null");
        }
        _put(out, "\n" + ind + "]");
      }
    } else {
      const keys = Object.keys(v);
      let first = true;
      for (let i = 0; i < keys.length; i++) {
        const val = v[keys[i]];                // read AFTER the budget check
        if (_skip(val)) continue;
        _put(out, (first ? "{\n" : ",\n") + pad +
          JSON.stringify(keys[i]) + ": ");
        first = false;
        if (!_dump(val, pad, out, seen)) _put(out, "null");
      }
      _put(out, first ? "{}" : "\n" + ind + "}");
    }
    seen.pop();
    return true;
  }
  function rawDump(o) {
    const out = { parts: [], n: 0 };
    try {
      if (!_dump(o, "", out, [])) return "";
    } catch (e) {
      if (e !== _ENOUGH) return "(not serializable)";
      return out.parts.join("").slice(0, MAX_RAW_CHARS) + _RAW_CUT;
    }
    const t = out.parts.join("");
    return t.length > MAX_RAW_CHARS ? t.slice(0, MAX_RAW_CHARS) + _RAW_CUT : t;
  }

  function _pickNums(o, keys) {
    if (!o || typeof o !== "object") return null;
    const out = {};
    keys.forEach((k) => { const v = _n(o[k]); if (v !== null) out[k] = v; });
    return out;
  }

  const BENCH_KEYS = ["median_ms", "median_us", "min_ms", "max_ms", "cv",
                      "n", "t"];
  const PROF_KEYS = ["duration_ns", "compute_sm_pct", "dram_pct",
                     "memory_sol_pct", "achieved_occupancy_pct", "l1_hit_pct",
                     "l2_hit_pct", "registers_per_thread", "waves_per_sm"];

  function _bench(o) {
    if (!o || typeof o !== "object") return null;
    const out = _pickNums(o, BENCH_KEYS);
    const side = _s(o.side, 20);
    if (side) out.side = side;
    const gpu = _s(o.gpu_type, 40);
    if (gpu) out.gpu_type = gpu;
    // a row with no time to show says why (its outputs failed, say)
    const noTime = _s(o.no_time, 200);
    if (noTime) out.no_time = noTime;
    return Object.keys(out).length ? out : null;
  }

  // why a node's own bench row has no time to show, or null; a row matched from another
  // scope (another kernel's failure) never speaks for this one
  const noTimeWhy = (n) => (n && n.bench && n.bench.no_time && !matchQual(n.bench_match))
    ? n.bench.no_time : null;

  function _profile(o) {
    if (!o || typeof o !== "object") return null;
    const summary = _pickNums(o.summary, PROF_KEYS);
    if (!summary || !Object.keys(summary).length) return null;
    const out = { summary };
    const rid = _s(o.run_id, 40);
    if (rid) out.run_id = rid;
    return out;
  }

  // Templated C++ names run past 200 characters, and the timeline compares whole names.
  const FN_MAX = 4000;

  function _verdict(o) {
    if (!o || typeof o !== "object" || typeof o.pass !== "boolean")
      return null;                 // FAIL-CLOSED: no evaluator block, no verdict
    const out = { pass: o.pass, tier: _n(o.tier) };
    out.reasons = Array.isArray(o.reasons)
      ? o.reasons.slice(0, 4).map((r) => _s(r, 200)).filter(Boolean) : [];
    const st = _b(o.predicate_stale);
    if (st !== null) out.predicate_stale = st;
    const pr = _b(o.predicate);
    if (pr !== null) out.predicate = pr;
    // The serve's word for this verdict and the tolerance that judged it: printed, never worded here.
    const word = _s(o.word, 40);
    if (word) out.word = word;
    const tol = _s(o.tolerance, 300);
    if (tol) out.tolerance = tol;
    const rid = _s(o.run_id, 40);
    if (rid) out.run_id = rid;
    // A cubin holds many kernels; a verdict for another one says nothing about this node.
    const fn = _s(o.function, FN_MAX);
    if (fn) out.function = fn;
    return out;
  }

  // A compare record stored before records kept their outcome may have passed an
  // expected check that skipped an output, and keeps no count of the outputs expected, so its
  // pass is unknown here as in the serve's History verdict (exptree.legacy_expected_pass).
  function _expected(o, r) {
    if (!o || typeof o !== "object") return null;
    const oc = r && r.outcome && typeof r.outcome === "object" ? r.outcome : null;
    const legacy = !!r && r.mode === "compare" && o.pass === true
      && (!oc || typeof oc.state !== "string" || o.n_outputs === 0);
    return { pass: legacy ? null : _b(o.pass), source: _s(o.source, 40),
             n_outputs: _n(o.n_outputs),
             failed: Array.isArray(o.failed)
               ? o.failed.slice(0, 8).map((k) => _s(k, 120)).filter(Boolean)
               : [] };
  }

  function _planId(o) {
    if (!o || typeof o !== "object") return null;
    const h = _s(o.hash, 64);
    return h ? { hash: h, dir: _s(o.dir, 200) } : null;
  }

  function normalizeNode(n) {
    if (!n || typeof n !== "object") return null;
    const id = _s(n.id, 200);
    if (!id) return null;
    const out = {
      id,
      kind: n.kind === "version" ? "version" : "event",
      t: _n(n.t) || 0,
      created_at: _s(n.created_at, 40),
      op: _s(n.op, 40),
      name: _s(n.name, 200),
      label: _s(n.label, 200),
      actor: _s(n.actor, 80),
      version_id: _s(n.version_id, 80),
      cubin_sha256: _s(n.cubin_sha256, 80),
      parent: _s(n.parent, 200),
      parent_version_id: _s(n.parent_version_id, 80),
      parent_source: _s(n.parent_source, 20),
      function: _s(n.function, FN_MAX),
      parent_inferred: _s(n.parent_inferred, 20),
      arch: _s(n.arch, 40),
      lineage: _s(n.lineage, 40),
      bench: _bench(n.bench),
      bench_match: _s(n.bench_match, 20),
      profile: _profile(n.profile),
      profile_match: _s(n.profile_match, 20),
      verdict: _verdict(n.verdict),
      verdict_match: _s(n.verdict_match, 20),
      version_missing: n.version_missing === true ? true : null,
    };
    const pid = _n(n.patch_id);
    if (pid !== null) out.patch_id = pid;
    // byT orders same-second records by the event log's insertion sequence.
    const sq = _n(n.seq);
    if (sq !== null) out.seq = sq;
    const kc = _n(n.kernel_count);
    if (kc !== null) out.kernel_count = kc;
    const ni = _n(n.n_instructions);
    if (ni !== null) out.n_instructions = ni;
    // A focus build can never become the pinned cubin (rsi-records:studio/kernelscope/docs/FOCUS_STUDY.md).
    if (Array.isArray(n.focus) && n.focus.length)
      out.focus = n.focus.slice(0, 12).map((k) => _s(k, 120)).filter(Boolean);
    // docs/design/UNVERIFIED_SCHEDULE.md
    const uv = _s(n.unverified, 160);
    if (uv) out.unverified = uv;
    if (n.rebuilt_from_source === true) {
      out.rebuilt_from_source = true;
      out.from_state = _s(n.from_state, 80);
      out.differs_n = _n(n.differs_n);
      out.differs_enc = _n(n.differs_enc);
    }
    const co = _s(n.copy_of, 200);
    if (co) out.copy_of = co;
    const ft = _s(n.from_target, 200);
    if (ft) out.from_target = ft;
    return out;
  }

  // `launch_plan_mismatch` (serve/plan_versions.py): the run launched its state otherwise than the plan the state
  // was made under, so its output may be wrong for that reason alone. Its warnings, or null.
  function planOther(m) {
    if (!Array.isArray(m)) return null;
    const why = m.map(x => (x && typeof x === "object") ? _s(x.warning, 600) : null)
      .filter(Boolean).join("\n");
    return why || null;
  }
  // A ktime run's schedule label: under "force" a label means pairs shipped unproven, under any
  // other schedule a changed kernel; the whole label is the chip's title. It sits beside the result it
  // qualifies, as planOtherChip does, because the kernel cell cuts its overflow.
  const scheduleChip = (r) => r.scheduleLabel
    ? ` <span class="et-chip ${r.schedule === "force" ? "et-bad" : "et-warn"}" title="${esc(r.scheduleLabel)}">` +
      `${r.schedule === "force" ? "unverified build" : "changed kernel"}</span>` : "";
  // beside the result it qualifies: the kernel cell cuts its overflow
  const planOtherChip = (why) => why
    ? ` <span class="et-chip et-warn tl-planother" title="Launched under another version's plan: ` +
      `${esc(why)}">other plan</span>` : "";

  function normalizeRun(r, i) {
    if (!r || typeof r !== "object") return null;
    const g = (r.gpu && typeof r.gpu === "object") ? r.gpu : {};
    return {
      id: _s(r.id, 200) || ("row" + (i | 0)),
      kind: _s(r.kind, 40),
      mode: _s(r.mode, 40),
      artifact: _s(r.artifact, 200),
      function: _s(r.function, FN_MAX),
      version_id: _s(r.version_id, 80),
      cubin_sha256: _s(r.cubin_sha256, 80),
      measured_version_id: _s(r.measured_version_id, 80),
      measured_from: r.measured_from === "look" ? "look" : null,
      patch_id: _n(r.patch_id),
      stack_version: _s(String(r.stack_version == null ? "" : r.stack_version),
                        40),
      ok: _b(r.ok),
      // Execution success and the plan's output verdict are separate claims.
      expected: _expected(r.expected, r),
      plan: _planId(r.plan),
      gpu_type: _s(r.gpu_type, 40),
      // The transport-resolved principal from the rindex row, never a client claim.
      actor: _s(r.actor, 80),
      device_name: _s(g.device_name, 80),
      sm_arch: _s(g.sm_arch, 40),
      elapsed_ms: _n(r.elapsed_ms),
      created_at: _s(r.created_at, 40),
      submission_id: _s(r.submission_id, 120),
      unverified: (r.unverified_schedule && typeof r.unverified_schedule === "object")
        ? (_s(r.unverified_schedule.reason, 160) || "unverified schedule") : null,
      // a ktime run measured on a changed kernel or an unverified build: its label and its schedule
      scheduleLabel: _s(r.schedule_label, 600),
      schedule: _s(r.schedule, 40),
      planOther: planOther(r.launch_plan_mismatch),
      raw: rawDump(r),
    };
  }

  // An agent's own copy of a target (serve/agent_copy.py) groups under the person's target. A target is a copy
  // only when the serve says so (copy_of from its marker): a name alone proves nothing.
  const COPY_RE = /^(.+)--agent-([A-Za-z0-9_]{1,32})$/;
  function agentCopy(name, copyOf) {
    if (typeof copyOf !== "string" || !copyOf || typeof name !== "string")
      return null;
    const m = COPY_RE.exec(name);
    const agent = m ? m[2] : "an agent";
    const who = agent.charAt(0).toUpperCase() + agent.slice(1);
    return { base: copyOf, agent, who, label: who + "'s copy of " + copyOf };
  }
  function nameCopy(name) {
    const m = typeof name === "string" ? COPY_RE.exec(name) : null;
    return m ? agentCopy(name, m[1]) : null;
  }
  // The target a copy row's "look" opens: the person's target when it is on screen, else the row's own.
  function lookName(name, copyOf, curK) {
    const c = agentCopy(name, copyOf);
    return c && curK && curK === c.base ? c.base : name;
  }
  function kernelLabel(name, copyOf) {
    const c = agentCopy(name, copyOf);
    return c ? c.label : (name == null ? "" : String(name));
  }
  function inScope(name, k, copyOf) {
    if (!k) return true;
    if (name === k) return true;
    const c = agentCopy(name, copyOf);
    return !!c && c.base === k;
  }

  // Each agent copy of `kernel` collapses to one row so a busy agent never drowns the person's History.
  function collapseCopies(nodes, kernel, open) {
    if (!kernel) return nodes || [];
    const out = [], groups = new Map();
    (nodes || []).forEach((n) => {
      const c = n ? agentCopy(n.name, n.copy_of) : null;
      if (!c || c.base !== kernel) { out.push(n); return; }
      let g = groups.get(n.name);
      if (!g) {
        g = { id: "copy:" + n.name, kind: "copy", name: n.name,
              copy_of: c.base, label: c.label, steps: 0, newest: null,
              t: 0, seq: 0, parent: null, members: [] };
        groups.set(n.name, g);
        out.push(g);
      }
      g.steps++;
      g.members.push(n);
      const k = whenKey(n.created_at) || (n.t || 0) * 1000;
      if (k >= (g._k || 0)) { g._k = k; g.newest = n.created_at || null; g.t = n.t || 0; }
    });
    const res = [];
    out.forEach((n) => {
      if (n.kind !== "copy") { res.push(n); return; }
      const members = n.members, ids = new Set(members.map((m) => m.id));
      const g = Object.assign({}, n);
      delete g.members; delete g._k;
      res.push(g);
      if (open && open.has(g.id))
        members.forEach((m) => res.push(ids.has(m.parent) ? m
          : Object.assign({}, m, { parent: g.id })));
    });
    return res;
  }

  // Fresher than the page's /api/subjects, so a copy made after page load still opens from History.
  function noteCopies(map, nodes) {
    (nodes || []).forEach((n) => {
      if (n && typeof n.name === "string" && typeof n.copy_of === "string"
          && n.copy_of) map.set(n.name, n.copy_of);
    });
    return map;
  }

  function copyBanner(name, copyOf) {
    const c = agentCopy(name, copyOf);
    if (!c) return null;
    return { text: c.label + ": its working copy, not yours",
             action: "look at this state on " + c.base, target: c.base };
  }

  function activityRow(n) {
    if (!n || n.kind !== "event") return null;
    return {
      id: n.id,
      t: n.t || 0,
      seq: n.seq != null ? n.seq : 0,
      created_at: n.created_at,
      actor: n.actor || null,
      version_id: n.version_id || null,
      cubin_sha256: n.cubin_sha256 || null,
      chips: [n.op || "?", n.name ? kernelLabel(n.name, n.copy_of) : null,
              n.patch_id != null ? "p" + n.patch_id : null,
              n.arch || null].filter(Boolean),
      raw: rawDump(n),
    };
  }

  function filterActivity(rows, act) {
    let out = rows || [];
    // The window is over the newest of all rows: an actor's stale newest must never become their private "now".
    if (act && act.since > 0 && out.length) {
      const newest = out.reduce((m, e) => Math.max(m, e.t || 0), 0);
      out = out.filter((e) => (e.t || 0) >= newest - act.since);
    }
    if (act && act.actor) out = out.filter((e) => e.actor === act.actor);
    if (act && act.kind)
      out = out.filter((e) => (e.chips || [])[0] === act.kind);
    return out;
  }

  function focusNote(n) {
    if (!n.focus || !n.focus.length) return null;
    return "FOCUS build (kernels kept: " + n.focus.join(", ") + ") — the " +
      "other kernels' bodies are blank, so this cubin is NOT interchangeable " +
      "with the full build and can never become the pinned/active one. " +
      "Static inspection is fine; no " +
      "number here should be acted on.";
  }

  // The server's _sortkey: second, then insertion sequence, then id (t is whole seconds).
  const byT = (a, b) => (a.t - b.t) || ((a.seq || 0) - (b.seq || 0))
    || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);

  // A field on incoming wins only when it says something, so a re-fetch that lost a payload cannot blank it. The
  // parent fields are the exception: the edge is the server's to say, null included.
  const PARENT_KEYS = ["parent", "parent_version_id", "parent_source", "parent_inferred"];
  function mergeNodes(base, incoming) {
    const byId = new Map();
    (base || []).forEach((raw) => {
      const v = normalizeNode(raw);
      if (v) byId.set(v.id, v);
    });
    // A merged build entry (serve/history_merge.py) names the ids it hides: they leave the cache unless shown again.
    const seen = new Set(), hidden = new Set();
    (incoming || []).forEach((raw) => { if (raw && raw.id) seen.add(String(raw.id)); });
    (incoming || []).forEach((raw) => {
      const mf = raw && Array.isArray(raw.merged_from) ? raw.merged_from : [];
      mf.forEach((id) => { if (!seen.has(String(id))) hidden.add(String(id)); });
    });
    (incoming || []).forEach((raw) => {
      const v = normalizeNode(raw);
      if (!v) return;
      const prev = byId.get(v.id);
      if (!prev) { byId.set(v.id, v); return; }
      const merged = Object.assign({}, prev);
      Object.keys(v).forEach((k) => {
        if (v[k] !== null && v[k] !== undefined) merged[k] = v[k];
      });
      // A parent the server now names as null detaches the node, as for the child of a root that was un-starred and
      // merged away again, and one it names again clears an old "missing" mark. A parent that is only outside
      // the server's window (parent_inferred "missing", say in the all-kernels view) keeps the edge the cache knows,
      // unless this reply hides that parent, and so does a node with no parent key (only a
      // compact payload, which the page never asks for).
      const outside = v.parent === null && v.parent_inferred === "missing" && prev.parent && !hidden.has(prev.parent);
      // (an edge kept keeps its own fields too, so its row never shows a lost parent while drawn under one)
      if (raw.parent !== undefined) PARENT_KEYS.forEach((k) => { merged[k] = outside ? prev[k] : v[k]; });
      byId.set(v.id, merged);
    });
    hidden.forEach((id) => byId.delete(id));
    const all = Array.from(byId.values()).sort(byT);
    return all.length > MAX_NODES ? all.slice(all.length - MAX_NODES) : all;
  }

  // Depth is computed inside the kept window: a node whose parent falls outside it is detached, never re-parented.
  // The walk is iterative, so a very deep chain cannot blow the stack.
  function layout(nodes, maxRows, openCount) {
    const cap = rowBudget(maxRows, openCount);
    const sorted = (nodes || []).slice().sort(byT);
    const kept = sorted.length > cap ? sorted.slice(sorted.length - cap)
                                     : sorted;
    const inView = new Set(kept.map((n) => n.id));
    const kids = new Map();
    const roots = [];
    kept.forEach((n) => {
      if (n.parent && inView.has(n.parent) && n.parent !== n.id) {
        if (!kids.has(n.parent)) kids.set(n.parent, []);
        kids.get(n.parent).push(n);
      } else roots.push(n);
    });
    kids.forEach((list) => list.sort(byT));
    roots.sort(byT);
    const rows = [];
    const seen = new Set();
    const drain = (start, forceDetached) => {
      const stack = start.slice().reverse().map((n) => ({ n, depth: 0 }));
      while (stack.length) {
        const cur = stack.pop();
        if (seen.has(cur.n.id)) continue;    // cycle guard (imported files)
        seen.add(cur.n.id);
        const cs = kids.get(cur.n.id) || [];
        rows.push({
          node: cur.n,
          depth: Math.min(cur.depth, MAX_DEPTH),
          children: cs.length,
          detached: forceDetached
            || !!(cur.n.parent && !inView.has(cur.n.parent)),
        });
        for (let i = cs.length - 1; i >= 0; i--)
          stack.push({ n: cs[i], depth: cur.depth + 1 });
      }
    };
    drain(roots, false);
    // Anything unreachable from a root sits in a cycle; dropping it would be worse, so it becomes a detached root.
    kept.forEach((n) => { if (!seen.has(n.id)) drain([n], true); });
    return { rows, dropped: sorted.length - kept.length,
             total: sorted.length };
  }

  function rowBudget(maxRows, openCount) {
    return Math.max(1, ((maxRows | 0) || MAX_ROWS) -
      Math.max(0, Math.min(MAX_OPEN, openCount | 0)));
  }

  function boundRows(list, maxRows, openCount) {
    const all = (list || []).filter(Boolean);
    const cap = rowBudget(maxRows, openCount);
    return { rows: all.slice(0, cap), total: all.length,
             dropped: Math.max(0, all.length - cap) };
  }

  const fmtMs = (v) => (v == null ? null
    : v >= 100 ? v.toFixed(0) + " ms"
    : v >= 1 ? v.toFixed(2) + " ms"
    : (v * 1000).toFixed(1) + " µs");

  const _p2 = (n) => (n < 10 ? "0" + n : String(n));

  // The server writes local-naive, UTC-Z and epoch stamps; all render in the reader's clock so one moment never
  // reads hours apart.
  function fmtWhen(v) {
    if (typeof v === "number") {
      if (!isFinite(v) || v <= 0) return "—";
      const d = new Date(v * 1000);
      return d.getFullYear() + "-" + _p2(d.getMonth() + 1) + "-" +
        _p2(d.getDate()) + " " + _p2(d.getHours()) + ":" +
        _p2(d.getMinutes()) + ":" + _p2(d.getSeconds());
    }
    const s = String(v == null ? "" : v).trim();
    if (!s) return "—";
    if (/(Z|[+-]\d{2}:?\d{2})$/.test(s)) {
      const ms = Date.parse(s);
      if (isFinite(ms)) return fmtWhen(ms / 1000);
    }
    return s.replace("T", " ").slice(0, 19);
  }

  // A string compare is no ordering: producers disagree on width and clock, so Z rows would sort by punctuation.
  function whenKey(v) {
    if (typeof v === "number") return isFinite(v) ? v * 1000 : 0;
    const ms = Date.parse(String(v == null ? "" : v).trim().replace(" ", "T"));
    return isFinite(ms) ? ms : 0;
  }

  // A zone-less stamp is the serve's local clock; the cell says it assumes that is the reader's.
  function whenTitle(v) {
    if (typeof v === "number") return "";
    const s = String(v == null ? "" : v).trim();
    if (!s || /(Z|[+-]\d{2}:?\d{2})$/.test(s)) return "";
    return "Recorded without a time zone, so it shows as your local time. If the " +
      "server is in another zone, this row may sort out of order.";
  }

  // A phone (body.ks-mobile, style.css) shows fmt.js's short form with the full stamp on hover; node tests load no fmt.js.
  function whenTd(v) {
    const t = whenTitle(v), full = fmtWhen(v);
    const short = typeof fmtWhenShort === "function" ? fmtWhenShort(v) : "";
    return `<td class="runs-when"${t ? ` title="${esc(t)}"` : ""}>` + (short
      ? `<span class="rw-full">${esc(full)}</span><span class="rw-short" title="${esc(full + (t ? "\n" + t : ""))}">` +
        `${esc(short)}</span>` : esc(full)) + `</td>`;
  }

  function vidChip(rec) {
    const v = (rec && rec.version_id) || "";
    const c = (rec && rec.cubin_sha256) || "";
    if (!v && !c) return "";
    const title = (v ? "version " + v : "") + (v && c ? " · " : "") +
      (c ? "cubin " + c : "");
    // A label only: the action is the node's labelled "compare with working" button.
    return `<span class="et-vid"${v ? ` data-vid="${esc(v)}"` : ""} title="${esc(title)}">${esc(vshort(v || c))}</span>`;
  }

  // A version built verbatim or quick (verify "off" or "quick", app_state.js builtMode) says so, so an undo or a compare
  // that crosses between it and a proven split build is never silent. (No window when node requires this file for its
  // row tests.)
  const MODE_CHIPS = {
    off: ["statement lines", "Built with no sub-expression split (verify \"off\"): NVCC's compile of the source as " +
      "written, so its SASS rows link to statements and lines"],
    quick: ["quick split", "Built in Quick Split Mode (verify \"quick\"): NVCC's compile of the source as written, its " +
      "rows linked to sub-expressions where one split compile made the same SASS and to statement lines elsewhere"] };
  function modeChip(vid) {
    const A = typeof window !== "undefined" ? window.AppLive : null;
    const chip = vid && A && A.builtMode ? MODE_CHIPS[A.builtMode(vid)] : null;
    return chip ? ` <span class="et-chip et-verbatim" title="${esc(chip[1])}">${chip[0]}</span>` : "";
  }

  // HISTORY_STATE_CONTRACTS.md §1.7 step 1: B = vid of target name, A = that target's working copy.
  function compareWithWorking(name, vid, w, label) {
    const P = w && w.KPair, S = w && w.KSubject, doc = w && w.document;
    if (!P || !S || !doc || !name || !vid) return false;
    const file = name + ".json";
    const looking = S.looking ? S.looking() : null;
    const A = w.AppLive;
    const once = (e) => {
      const d = (e && e.detail) || {};
      if (d.phase === "prepare") return;
      doc.removeEventListener("kscope:subject", once);
      if (d.file === file && !d.look) P.set(vid, label);
    };
    doc.addEventListener("kscope:subject", once);
    if (!S.navigate({ file })) {
      doc.removeEventListener("kscope:subject", once);
      return false;
    }
    const settled = !looking && P.get().target === file && A && A.loadTarget &&
      A.loadTarget() === file && A.artifact && (A.artifact() || {}).file === file;
    if (settled) { doc.removeEventListener("kscope:subject", once); P.set(vid, label); }
    return true;
  }

  // A qualified match was measured in another scope, so it may never render as this node's own result.
  function matchQual(m) {
    const s = String(m || "");
    const i = s.indexOf("/");
    return i < 0 ? null : s.slice(i + 1);
  }

  function measChip(text, match, what, noneWhy) {
    // absent: a bare dash as on the timeline, not a bordered box around nothing
    if (text == null) return `<span class="et-none" title="${esc(noneWhy || "no " + what + " recorded")}">—</span>`;
    const q = matchQual(match);
    const why = q === "one-kernel"
      ? "measured for ONE kernel of this cubin, not for the whole build"
      : q === "other-kernel"
        ? "measured for a DIFFERENT kernel of the same cubin"
        : q === "unattributed"
          ? "the recorded row does not say which kernel it measured"
          : null;
    const tip = why ? (what ? what + " — " : "") + why + ", so it is NOT this node's own number" : what;
    return `<span class="et-chip${q ? " et-warn" : ""}"${tip ? ` title="${esc(tip)}"` : ""}>` +
      `${esc((q ? "≈ " : "") + text)}</span>`;
  }

  function benchText(n) {
    const b = n.bench;
    if (!b) return null;
    const ms = b.median_ms != null ? b.median_ms
      : b.median_us != null ? b.median_us / 1000 : null;
    return ms == null ? null : fmtMs(ms);
  }

  function profileText(n) {
    const s = n.profile && n.profile.summary;
    if (!s) return null;
    const bits = [];
    if (s.compute_sm_pct != null) bits.push("SM " + s.compute_sm_pct.toFixed(0) + "%");
    if (s.dram_pct != null) bits.push("DRAM " + s.dram_pct.toFixed(0) + "%");
    if (s.achieved_occupancy_pct != null)
      bits.push("occ " + s.achieved_occupancy_pct.toFixed(0) + "%");
    if (!bits.length && s.duration_ns != null)
      bits.push(fmtMs(s.duration_ns / 1e6));
    return bits.length ? bits.join(" · ") : null;
  }

  // Absent is its own state and never green: a node is correct only because the evaluator said so (docs/ACCEPTANCE.md).
  function verdictChip(n) {
    const v = n.verdict;
    if (!v)
      return { cls: "et-none", text: "not evaluated",
               title: "No compare with a pass or fail verdict has run on these bytes, so this is NOT a pass" };
    if (!v.pass)
      return { cls: "et-bad", text: v.word || "failed",
               title: (v.reasons[0] || "the acceptance evaluator refused") +
                 (v.tolerance ? "\ntolerance in force: " + v.tolerance : "") };
    // Green is reserved for an exact verdict_match.
    const q = matchQual(n.verdict_match);
    if (q === "other-kernel")
      return { cls: "et-warn", text: "other kernel",
               title: "the newest recorded verdict for these bytes is for " +
                 "kernel " + (fnShort(v.function) || "?") + ", not this node's " +
                 (fnShort(n.function) || "kernel") + " — it says nothing about this one" };
    if (q === "one-kernel")
      return { cls: "et-warn",
               text: (v.function ? fnShort(v.function) + " only" : "one kernel only"),
               title: "this node is a whole-cubin build" +
                 (n.kernel_count > 1 ? " of " + n.kernel_count + " kernels"
                                     : "") +
                 ", and the only recorded verdict for these bytes evaluated " +
                 "kernel " + (fnShort(v.function) || "?") + ". The cubin's OTHER " +
                 "kernels were never evaluated, so this is NOT a pass for " +
                 "the build — compare each kernel you care about." };
    if (q === "unattributed")
      return { cls: "et-warn", text: "unattributed",
               title: "the recorded verdict for these bytes does not say " +
                 "which kernel it evaluated, so it cannot be claimed for " +
                 (fnShort(n.function) || "this node's kernel") };
    if (q)
      return { cls: "et-warn", text: "partial",
               title: "the recorded verdict does not match this node's " +
                 "scope (" + q + ")" };
    return {
      cls: v.predicate_stale ? "et-warn" : "et-ok",
      text: v.word || "passed",
      title: "the server's acceptance evaluator passed (tier " + (v.tier || 1) + ")" +
        (v.tolerance ? "; tolerance in force: " + v.tolerance : "") +
        (v.predicate_stale ? " — the predicate was authored against a different reference pin" : ""),
    };
  }

  // What actually executed, or the request marked as one; never a guess.
  // "NVIDIA A100-SXM4-80GB" is the "A100-80GB" asked for: every asked word, in order, is a whole word of the name.
  // "NVIDIA A100" is not "A10", nor "NVIDIA GB200" "B200". A count ("H100:8") is not part of the name, and a
  // fallback list ("H100,A100-80GB") is the GPU asked for when any of its names ran.
  const gpuWords = (s) => String(s || "").toLowerCase().trim().replace(/:\d+$/, "").split(/[^a-z0-9]+/).filter(Boolean);
  const sameGpu = (device, asked) => String(asked || "").split(",").some((one) => {
    const d = gpuWords(device), a = gpuWords(one);
    let j = 0;
    for (const w of d) if (j < a.length && w === a[j]) j++;
    return a.length > 0 && j === a.length;
  });
  function runGpu(r) {
    if (r.device_name)
      return { text: ResultGpu.name(r.gpu_type, r.device_name) + (r.sm_arch ? " · " + r.sm_arch : ""),
               title: r.gpu_type && !sameGpu(r.device_name, r.gpu_type) ? "requested " + r.gpu_type : "" };
    if (r.gpu_type)
      return { text: r.gpu_type + " (requested)",
               title: "requested GPU type — the run record carries no " +
                 "actual-device identity" };
    return { text: "—", title: "no GPU identity recorded" };
  }

  const RUN_COLS = 6;
  const ACT_COLS = 2;

  // A stored run kind in the words of the Execution pane button that starts it; a kind with no word shows as stored.
  const RUN_WORDS = { sassrun: "run", ktime: "Warp timeline", sasstrace: "SASS trace", profile: "NCU profile",
                      pair: "Time against" };
  const runWord = (kind, mode) => (RUN_WORDS[kind] || kind || "?") + (mode && mode !== "single" ? " · " + mode : "");

  function actorChip(rec) {
    const a = rec && rec.actor;
    if (!a) return "";
    return `<span class="et-chip et-actor">${esc(a)}</span>`;
  }

  function lookChip(r, short) {
    if (!r || r.measured_from !== "look") return "";
    const v = r.measured_version_id || r.state_vid || r.version_id || "";
    return ` <span class="et-chip op-lookmeasured"${v ? ` data-vid="${esc(v)}"` : ""} title="${esc("Measured from look: the saved state " +
      v + "'s own frozen build, measured while looking at it")}">` +
      (short ? "from look" : `measured from look · ${esc(vshort(v))}`) + `</span>`;
  }

  // The expanded set is an argument so the markup a user sees is the markup a test can build.
  function runRowHtml(r, open, fnl) {
    const isOpen = !!(open && open.has(r.id));
    const g = runGpu(r);
    const ex = r.expected && typeof r.expected === "object" ? r.expected : null;
    const exBadge = !ex ? ""
      : ex.pass === false
        ? ' <span class="badge bad" title="' + esc((ex.failed || []).join(", ")) +
          '">expected FAIL</span>'
      : ex.pass === true ? ' <span class="badge ok">expected PASS</span>'
      : ' <span class="se-note">expected ?</span>';
    const ok = r.ok === true
      ? exBadge || '<span class="badge">ran</span>'
      : r.ok === false ? '<span class="badge bad">fail</span>'
      : '<span class="se-note">unknown</span>';
    const vid = vidChip(r);
    const kind = esc(runWord(r.kind, r.mode));
    const fname = r.function
      ? (fnl && fnl.get(r.function)) || fnShort(r.function) : "";
    const what = esc(r.artifact || "?") +
      (r.function ? `:<b title="${esc(r.function)}">` + esc(fname) + "</b>" : "");
    let html = `<tr class="et-row runs-row${isOpen ? " runs-open" : ""}" ` +
      `data-id="${esc(r.id)}" tabindex="0" role="button" aria-expanded="` +
      `${isOpen}">` +
      whenTd(r.created_at) + `<td>${kind}</td>` +
      `<td class="runs-what">${what}` +
      `${r.patch_id ? ` <span class="se-pid">p${esc(
        String(r.patch_id))}</span>` : ""}` +
      `${r.unverified ? ` <span class="et-chip et-warn" title="Unverified ` +
        `schedule (${esc(r.unverified)}): rows below their scheduling floor ` +
        `may read stale values">unverified schedule</span>` : ""}` +
      `${vid ? " " + vid : ""}${lookChip(r)}${actorChip(r) ? " " + actorChip(r) : ""}</td>` +
      `<td>${ok}${planOtherChip(r.planOther)}${scheduleChip(r)}</td>` +
      `<td${g.title ? ` title="${esc(g.title)}"` : ""}>${esc(g.text)}</td>` +
      `<td class="runs-num">${r.elapsed_ms != null ? esc(String(r.elapsed_ms))
        : ""}</td></tr>`;
    if (isOpen) {
      const openBtn = r.artifact
        ? `<button type="button" class="se-btn et-act" ` +
          `data-act="open" data-name="${esc(
            String(r.artifact).replace(/\.json$/, ""))}">` +
          `open ${esc(r.artifact)}</button>`
        : "";
      const acts = openBtn ? `<div class="et-acts">${openBtn}</div>` : "";
      const metadata = [r.stack_version ? "stack " + r.stack_version : "",
        r.plan && r.plan.hash ? "plan " + r.plan.hash : "",
        r.submission_id ? "submission " + r.submission_id : ""].filter(Boolean);
      html += `<tr class="runs-detail et-detail"><td colspan="${RUN_COLS}">` +
        acts + (metadata.length ? `<div class="se-note">${metadata.map(esc).join(" · ")}</div>` : "") +
        `<pre>${esc(r.raw)}</pre></td></tr>`;
    }
    return html;
  }

  function actRowHtml(e, open) {
    const isOpen = !!(open && open.has(e.id));
    const vid = vidChip(e);
    let html = `<tr class="et-row runs-row${isOpen ? " runs-open" : ""}" ` +
      `data-id="${esc(e.id)}" tabindex="0" role="button" aria-expanded="` +
      `${isOpen}">` +
      whenTd(e.created_at != null ? e.created_at : e.t) +
      `<td>${(e.chips || []).map((c) => `<span class="jr-chip">${esc(c)}` +
        `</span>`).join(" ")}${vid ? " " + vid : ""}${
        actorChip(e) ? " " + actorChip(e) : ""}</td></tr>`;
    if (isOpen)
      html += `<tr class="runs-detail et-detail"><td colspan="${ACT_COLS}">` +
        `<pre>${esc(e.raw)}</pre></td></tr>`;
    return html;
  }

  // Newest first: one entry per GPU run joined on its version to that version's node, and with builds one per
  // compiled version. Ids are the record's own, so they stay put across reloads.
  function timelineEntries(runs, nodes, builds, joins) {
    // A run joins the node of the bytes it executed: by cubin first (a patch run can carry its base's version_id),
    // by version only when it recorded no cubin.
    const byC = new Map(), byV = new Map(), evV = new Set();
    const put = (m, k, n) => {
      const x = m.get(k);
      if (!x || (n.kind === "event" && x.kind !== "event")) m.set(k, n);
      // A scoped fetch can fill a bench the server's ledger budget dropped from the whole-forest copy.
      else if (x.id === n.id) {
        const f = Object.assign({}, x);
        ["bench", "verdict", "profile"].forEach((w) => {
          if (f[w] == null && n[w] != null) { f[w] = n[w]; f[w + "_match"] = n[w + "_match"]; }
        });
        m.set(k, f);
      }
    };
    (nodes || []).concat(joins || []).forEach((n) => {
      if (!n) return;
      if (n.cubin_sha256) put(byC, n.cubin_sha256, n);
      if (n.version_id) put(byV, n.version_id, n);
    });
    (nodes || []).forEach((n) => { if (n && n.kind === "event" && n.version_id) evV.add(n.version_id); });
    const copyOf = new Map();
    (nodes || []).forEach((n) => { if (n && n.name && n.copy_of) copyOf.set(n.name, n.copy_of); });
    const tOf = (when, epoch) => whenKey(when) || (epoch ? epoch * 1000 : 0);
    const out = [];
    (runs || []).forEach((r) => {
      if (!r || !r.id) return;
      let v = r.cubin_sha256 ? byC.get(r.cubin_sha256) || null : null;
      const byCubin = !!v;
      // No node holds the run's cubin: the version's facts are about other bytes, so each shows as borrowed.
      const loose = !v && !!r.cubin_sha256 && !!r.version_id && byV.has(r.version_id);
      if (!v && r.version_id) v = byV.get(r.version_id) || null;
      // A clamped name (past FN_MAX) cannot be told apart: "unattributed".
      const known = (a) => typeof a === "string" && a.length > 0;
      const whole = (a) => known(a) && a.length < FN_MAX;
      const other = (fn) => whole(fn) && whole(r.function) && fn !== r.function;
      const same = (fn) => whole(fn) && whole(r.function) && fn === r.function;
      const blind = (fn) => known(fn) && known(r.function) && !other(fn) && !same(fn);
      const nodeOther = !!v && other(v.function);
      const nodeBlind = !!v && blind(v.function);
      const q = (m) => (loose ? "version/other-cubin" : nodeOther ? "run/other-kernel"
        : nodeBlind ? "run/unattributed" : m);
      let vm = v ? q(v.verdict_match) : null;
      const vf = v && v.verdict ? v.verdict.function : null;
      if (other(vf)) vm = "run/other-kernel";
      else if (blind(vf)) vm = "run/unattributed";
      else if (same(vf) && !loose) vm = "run";
      out.push({ id: "run:" + r.id, src: "run", t: tOf(r.created_at), when: r.created_at,
        action: runWord(r.kind, r.mode),
        artifact: String(r.artifact || "").replace(/\.json$/, "") || null,
        copy_of: copyOf.get(String(r.artifact || "").replace(/\.json$/, "")) || null,
        function: r.function || null, version_id: r.version_id || null,
        cubin_sha256: r.cubin_sha256 || null,
        parent_version_id: v ? v.parent_version_id || null : null,
        patch_id: r.patch_id != null ? r.patch_id : (v && v.patch_id != null ? v.patch_id : null),
        sm: r.sm_arch || null, device: r.device_name || null, gpu_type: r.gpu_type || null,
        ok: r.ok, expected: r.expected || null, elapsed_ms: r.elapsed_ms,
        actor: r.actor || null, unverified: r.unverified || null,
        scheduleLabel: r.scheduleLabel || null, schedule: r.schedule || null,
        planOther: r.planOther || null, loose, bench: v ? v.bench : null, bench_match: v ? q(v.bench_match) : null,
        verdict: v ? v.verdict : null, verdict_match: vm,
        kernel_count: v ? v.kernel_count : null,
        profile: v ? v.profile : null, profile_match: v ? q(v.profile_match) : null,
        n_instructions: v && v.n_instructions != null ? v.n_instructions : null,
        // The state this run measured (HISTORY_STATE_CONTRACTS §2.6): exact by cubin, probable by version; else none.
        state_vid: r.measured_version_id || (byCubin ? v.version_id || null : (!r.cubin_sha256 && r.version_id) || null),
        state_match: r.measured_version_id || (byCubin && v.version_id) ? "exact"
          : (!r.cubin_sha256 && r.version_id) ? "probable" : null,
        measured_from: r.measured_from || null,
        raw: r.raw || "" });
    });
    if (builds)
      (nodes || []).forEach((n) => {
        if (!n || !n.version_id) return;
        if (n.kind === "version" && evV.has(n.version_id)) return;
        out.push({ id: "node:" + n.id, src: "build", t: tOf(n.created_at, n.t), when: n.created_at,
          action: n.kind === "version" ? (n.lineage || "version") : (n.op || "build"),
          artifact: n.name || null, copy_of: n.copy_of || null,
          function: n.function || null, version_id: n.version_id,
          cubin_sha256: n.cubin_sha256 || null,
          parent_version_id: n.parent_version_id || null,
          patch_id: n.patch_id != null ? n.patch_id : null, sm: n.arch || null,
          device: null, gpu_type: null, ok: null, expected: null, elapsed_ms: null,
          actor: n.actor || null, unverified: n.unverified || null,
          bench: n.bench, bench_match: n.bench_match,
          verdict: n.verdict, verdict_match: n.verdict_match,
          kernel_count: n.kernel_count, profile: n.profile, profile_match: n.profile_match,
          n_instructions: n.n_instructions != null ? n.n_instructions : null,
          state_vid: n.version_id, state_match: "exact",
          raw: rawDump(n) });
      });
    // A run and the build it ran in one second: the run first.
    return out.sort((x, y) => (y.t - x.t) || (x.src === y.src ? 0 : x.src === "run" ? -1 : 1));
  }

  const TL_COLS = 8;
  const isTwinName = (name) => (typeof window !== "undefined" && window.KSubject && KSubject.isTwin
    ? KSubject.isTwin(name) : /__ref$/.test(String(name || "")));
  // A state of the kernel on screen only: the pin goes under that kernel, and a version of another kernel would need
  // the function it runs named too (the reference popover's "Pin another kernel or version" does that)
  const canPinRef = (name) => typeof window !== "undefined" && !!(window.RefCompare && RefCompare.pinById) &&
    (!RefCompare.live || RefCompare.live()) &&
    !(window.Panes && Panes.preview && Panes.preview()) &&
    !!name && name === CUR_K && !isTwinName(name);
  const pinRefBtn = (name, vid) => vid && canPinRef(name)
    ? `<button type="button" class="se-btn et-act" data-act="pin-ref" data-vid="${esc(vid)}" ` +
      `title="${esc("Pin " + vshort(vid) + " as this kernel's reference")}">pin as ref</button>` : "";
  function previewBtn(name, copyOf, curK, vid) {
    if (!vid || !name || !curK || !inScope(name, curK, copyOf)) return "";
    return `<button type="button" class="se-btn et-act" data-act="preview" ` +
      `data-vid="${esc(vid)}" title="${esc("A read-only diff of " + vid +
      " against the working build or the version before it; ← and → step " +
      "through the versions")}">preview</button>`;
  }
  // The timeline offers no door into the compare flow, which is frozen pending its redesign.
  function tlVid(e) {
    const v = e.version_id || "", c = e.cubin_sha256 || "";
    if (!v && !c) return "";
    return `<span class="et-vid tl-vid"${v ? ` data-vid="${esc(v)}"` : ""} title="${esc((v ? "version " + v : "") +
      (v && c ? " · " : "") + (c ? "cubin " + c : ""))}">${esc(vshort(v || c))}</span>`;
  }
  function starCell(bm, curK, artifact, vid) {
    if (!bm || !curK || artifact !== curK) return "";
    // a row of this kernel with no state to star keeps the star's room, so its name lines up with its neighbours'
    if (!vid) return `<span class="bm-star hs-nostar" aria-hidden="true">☆</span> `;
    return _starHtml(vid, bm(vid) || null) + " ";
  }
  const _starHtml = (vid, m) => (typeof window !== "undefined" && window.KBookmarks)
    ? window.KBookmarks.starHtml(vid, m) : _bareStar(vid, m);
  const _bareStar = (vid, m) => `<button type="button" class="bm-star${m ? " bm-on" : ""}" ` +
    `data-bm="toggle" data-v="${esc(vid)}" data-not-setting="a bookmark of this state" aria-pressed="${!!m}">${m ? "★" : "☆"}</button>`;
  // The arch each requested GPU ran as, learned from the runs that recorded their device: a run that names only the
  // GPU it asked for (a trace, a ktime) then shows the same arch as its siblings, even before the GPU catalog answers.
  function gpuArchSeen(runs) {
    const m = new Map();
    (runs || []).forEach((r) => { if (r && r.gpu_type && r.sm_arch && !m.has(r.gpu_type)) m.set(r.gpu_type, r.sm_arch); });
    return m;
  }
  // The run count is the catalog's, not the held window's.
  function timelineCount(o) {
    const pl = (n, w) => n + " " + w + (n === 1 ? "" : "s");
    const runs = Math.max(o.total || 0, o.runs);
    return (o.builds_on ? pl(runs, "run") + " · " + pl(o.builds, "build") : pl(runs, "run")) +
      (o.dropped || (o.total || 0) > (o.held || 0)
        ? ` · newest ${o.shown} · more in Runs` : "");
  }
  // Lists the bookmarks themselves, so a star older than the loaded rows still shows.
  function starListHtml(marks, curK, faceOf) {
    const ms = (marks || []).filter((m) => m && typeof m.state === "string");
    if (!ms.length)
      return `<div class="runs-empty">No bookmarked state of ${esc(curK || "this kernel")}` +
        ` yet: ☆ on a row, or on the bar while you look at a state, bookmarks it.</div>`;
    const when = (t) => (typeof t === "number" && t > 0 ? fmtWhen(t) : "");
    return `<table class="runs-tab hs-stars"><thead><tr><th>bookmark</th><th>state</th>` +
      `<th>starred</th><th></th></tr></thead><tbody>` + ms.map((m) =>
        `<tr><td>${_starHtml(m.state, m)} ${esc(faceOf ? faceOf(m) : m.label || vshort(m.state))}</td>` +
        `<td><span class="et-vid" data-vid="${esc(m.state)}" title="${esc(m.state)}">${esc(vshort(m.state))}</span></td>` +
        `<td>${esc(when(m.t))}</td>` +
        `<td><button type="button" class="se-btn et-act" data-act="look" data-name="${esc(curK || "")}" ` +
        `data-vid="${esc(m.state)}" title="${esc("Open " + m.state + " read-only")}">look</button>${pinRefBtn(curK, m.state)}</td></tr>`)
        .join("") + `</tbody></table>`;
  }
  function tlRowHtml(e, open, curK, archOf, bm) {
    const isOpen = !!(open && open.has(e.id));
    const cls = ["et-row", "tl-row", e.src === "build" ? "tl-build" : "tl-run"];
    if (curK && e.artifact === curK) cls.push("et-cur");
    const dash = (why) => `<span class="tl-none" title="${esc(why)}">—</span>`;
    const ex = e.expected;
    const result = e.src === "build" ? '<span class="tl-none">—</span>'
      : ex && ex.pass === false ? `<span class="badge bad" title="${esc((ex.failed || []).join(", "))}">FAIL</span>`
      : ex && ex.pass === true ? '<span class="badge ok">PASS</span>'
      : e.ok === true ? '<span class="badge">ran</span>'
      : e.ok === false ? '<span class="badge bad">fail</span>' : dash("unknown");
    const guess = !e.sm && e.src === "run" && e.gpu_type
      ? (archOf ? archOf(e.gpu_type) : null) : null;
    const smTitle = e.src === "build" ? ""
      : e.device ? ResultGpu.name(e.gpu_type, e.device) +
          (guess ? "; it recorded no arch, so " + guess.arch + " is a guess" : "")
      : guess ? guess.arch + " is a guess: this run recorded only the GPU it asked for (" +
          e.gpu_type + ")"
      : e.gpu_type ? e.gpu_type + " (requested; no actual-device identity)" : "no GPU identity recorded";
    const sm = e.sm || (guess && guess.arch) || (e.src === "run" && e.gpu_type ? e.gpu_type : "");
    const b = benchText(e);
    // A borrowed verdict is never this run's pass or fail.
    const vq = e.verdict ? matchQual(e.verdict_match) : null;
    const said = e.verdict ? " (it " + (e.verdict.pass ? "passed" : "failed") + ")" : "";
    const v = !e.verdict ? null
      : vq === "other-kernel" ? { cls: "et-warn", text: "other kernel",
          title: "the recorded verdict for these bytes judged kernel " + (fnShort(e.verdict.function) || "?") +
            ", not this run's " + (fnShort(e.function) || "kernel") + said + " — it says nothing about this one" }
      : vq === "other-cubin" ? { cls: "et-warn", text: "other bytes",
          title: "the verdict of version " + (e.version_id || "?") + said + " judged a different cubin " +
            "than this run executed — it says nothing about these bytes" }
      : vq === "unattributed" && e.src === "run" ? { cls: "et-warn", text: "unattributed",
          title: "the recorded verdict" + said + " cannot be matched to this run's kernel" }
      : verdictChip(e);
    const cp = agentCopy(e.artifact, e.copy_of);
    const what = (cp ? `<span title="${esc(e.artifact)}">${esc(cp.label)}</span>`
      : esc(e.artifact || "?")) + (e.function
      ? `:<b title="${esc(e.function)}">${esc(fnShort(e.function))}</b>` : "");
    let html = `<tr class="${cls.join(" ")}" data-id="${esc(e.id)}" tabindex="0" role="button" ` +
      `aria-expanded="${isOpen}">` +
      whenTd(e.when) +
      `<td class="tl-sm${guess ? " tl-guess" : ""}"${smTitle ? ` title="${esc(smTitle)}"` : ""}>` +
      `${sm ? esc(sm) : dash(smTitle || "no arch recorded")}</td>` +
      `<td class="tl-act">${esc(e.action)}${lookChip(e, true)}</td>` +
      `<td class="runs-what">${starCell(bm, curK, e.artifact, e.state_vid)}${what}` +
      `${e.patch_id ? ` <span class="se-pid">p${esc(String(e.patch_id))}</span>` : ""}` +
      `${e.unverified ? ` <span class="et-chip et-warn" title="Unverified schedule (${esc(e.unverified)})">unverified</span>` : ""}` +
      `${modeChip(e.version_id)} ${tlVid(e)}</td>` +
      `<td>${result}${planOtherChip(e.planOther)}${scheduleChip(e)}</td>` +
      `<td class="runs-num">${b ? measChip(b, e.bench_match, "")
        : dash(noTimeWhy(e) || "no bench median recorded for this version")}</td>` +
      `<td>${v ? `<span class="et-chip ${v.cls}" title="${esc(v.title)}">${esc(v.text)}</span>`
        : '<span class="tl-none">—</span>'}</td>` +
      (e.n_instructions == null ? `<td class="runs-num">${dash("instruction count not recorded")}</td></tr>`
        : e.loose ? `<td class="runs-num et-warn" title="SASS instructions in version ${esc(e.version_id || "")}: ` +
            `this run executed a different cubin of it">≈${esc(String(e.n_instructions))}</td></tr>`
        : `<td class="runs-num">${esc(String(e.n_instructions))}</td></tr>`);
    if (isOpen) {
      const openBtn = e.artifact
        ? `<button type="button" class="se-btn et-act" data-act="open" data-name="${esc(e.artifact)}">` +
          `open ${esc(kernelLabel(e.artifact, e.copy_of))}</button>` : "";
      // An agent copy's state, seen from the person's target, opens there so Work from here brings it back.
      const lookAt = lookName(e.artifact, e.copy_of, curK);
      const lookBtn = e.artifact && e.state_vid
        ? `<button type="button" class="se-btn et-act" data-act="look" data-name="${esc(lookAt)}" ` +
          `data-vid="${esc(e.state_vid)}" title="${esc("Open " + e.state_vid + " read-only" +
            (e.src === "run" ? " — the state this run measured (" + e.state_match + ")" : "") +
            ". Nothing is built or written.")}">look at ${esc(vshort(e.state_vid))}</button>` : "";
      const meta = [e.elapsed_ms != null ? e.elapsed_ms + " ms elapsed" : "",
        e.actor ? "by " + e.actor : "",
        e.parent_version_id ? "parent " + e.parent_version_id : "",
        e.profile ? "NCU " + (profileText(e) || "recorded") +
          (matchQual(e.profile_match) ? " (" + e.profile_match + ": not this row's own)" : "") : ""].filter(Boolean);
      const pvBtn = previewBtn(e.artifact, e.copy_of, curK, e.state_vid);
      const prBtn = pinRefBtn(e.artifact || curK, e.state_vid);
      html += `<tr class="runs-detail et-detail"><td colspan="${TL_COLS}">` +
        (openBtn || lookBtn || pvBtn || prBtn ? `<div class="et-acts">${lookBtn}${prBtn}${pvBtn}${openBtn}</div>` : "") +
        (e.measured_from === "look" ? `<div class="se-note">${lookChip(e).trim()} — that state's ` +
          `own frozen build, measured while looking at it; never your working copy's run</div>` : "") +
        (meta.length ? `<div class="se-note">${meta.map(esc).join(" · ")}</div>` : "") +
        `<pre>${esc(e.raw)}</pre></td></tr>`;
    }
    return html;
  }

  const API = { normalizeNode, normalizeRun, activityRow, timelineEntries, tlRowHtml, starListHtml,
                timelineCount, gpuArchSeen,
                agentCopy, nameCopy, kernelLabel, inScope, lookName,
                collapseCopies, copyBanner, noteCopies,
                mergeNodes, layout, boundRows,
                rowBudget, verdictChip, benchText, profileText,
                fmtMs, fmtWhen, whenKey, whenTitle, whenTd, vidChip, compareWithWorking,
                nodeDetailHtml,
                actorChip, focusNote,
                matchQual, measChip, noTimeWhy, runRowHtml, actRowHtml, filterActivity,
                rawDump, runGpu, pickView, VIEWS,
                MAX_NODES, MAX_ROWS, MAX_OPEN, MAX_DEPTH, MAX_RAW_CHARS };
  if (typeof module === "object" && module.exports) module.exports = API;
  if (typeof document === "undefined" || typeof window === "undefined")
    return;                        // node lift-and-run: the pure half only

  const $ = (id) => document.getElementById(id);
  window.KAgentCopy = agentCopy;
  window.KCopyBanner = copyBanner;
  const COPIES_SEEN = new Map();
  window.KCopyOfSeen = (name) => COPIES_SEEN.get(name) || null;
  const body = $("hsBody"), ctl = $("hsCtl");
  if (!body || !$("historyPane")) return;

  Panes.registerPane("history", { title: "History", el: $("historyPane"),
    weight: 1.6, order: 40, zone: "bottom", defaultVisible: false,
    minWidth: 300, settings: "history", advanced: true });

  Panes.injectCss("hs-css", `
.hs-toolbar{display:flex;flex-wrap:wrap;align-items:center;gap:4px 12px;margin:3px 0 5px}
.hs-toolbar .et-tools{margin:0}
/* style.css sizes .jr-ret's number inputs to 5.5ch; a checkbox keeps its own box, next to its word */
.hs-toolbar .jr-ret input[type=checkbox]{width:auto;margin:0;padding:0}
#hsToolTimeline,#hsToolActivity{column-gap:12px}
.et-tools{display:flex;flex-wrap:wrap;gap:.4rem;align-items:center;margin:.25rem 0 .4rem}
.et-tab{width:100%;border-collapse:collapse;font-size:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1)))}
/* style.css heads it like the runs table; the padding lines a head up with its cells */
.et-tab th{padding:2px 6px 4px}
.et-tab td{padding:2px 6px;vertical-align:top;border-top:1px solid var(--border)}
/* a narrow pane broke the stamp at its dashes ("2026-10-" over "22") and put a version's star over its id;
   only those two stay whole, so a mixed cell still wraps */
.et-tab td.runs-when,.et-tab .et-nowrap{white-space:nowrap}
.et-row{cursor:pointer}
.et-row:hover{background:color-mix(in srgb,var(--fg) 6%,transparent)}
.et-head td{background:color-mix(in srgb,var(--fg) 7%,transparent);box-shadow:inset 2px 0 0 var(--accent)}
.et-cur td{background:color-mix(in srgb,var(--accent) 11%,transparent)}
.tl-none{color:var(--muted);opacity:.7}
.tl-build .tl-act{font-style:italic;color:var(--muted)}
.tl-sm{white-space:nowrap;color:var(--muted)}
/* an arch the run did not record itself: italic, as .et-inf marks an inferred value */
.tl-sm.tl-guess{font-style:italic}
.hs-nostar{visibility:hidden}
.tl-tab td{padding-right:10px}
/* a cell that holds only its dash centres it, so two empty columns side by side never read as one "— —" cell */
.tl-tab td:has(> .tl-none:only-child){text-align:center}
.et-cur td:nth-child(4){color:var(--accent);font-weight:600}
.et-graph{font-family:ui-monospace,monospace;white-space:pre;opacity:.65}
.et-op{font-weight:600}
.et-vid{font-family:ui-monospace,monospace;opacity:.75}
.et-chip{display:inline-block;border-radius:3px;padding:0 4px;font-size:max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1)));
  border:1px solid var(--border);white-space:nowrap}
/* theme tokens, so a chip reads on the light theme too */
.et-ok{color:var(--ok);border-color:color-mix(in srgb,var(--ok) 45%,transparent)}
.et-bad{color:var(--bad);border-color:color-mix(in srgb,var(--bad) 45%,transparent)}
.et-warn{color:var(--warn);border-color:color-mix(in srgb,var(--warn) 45%,transparent)}
.et-none{opacity:.55}
.et-verbatim{color:var(--accent);border-color:color-mix(in srgb,var(--accent) 45%,transparent)}
.et-inf{opacity:.6;font-style:italic}
.et-detail pre{margin:.2rem 0;max-height:16rem;overflow:auto;font-size:max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1)))}
.et-acts{display:flex;gap:.35rem;flex-wrap:wrap;margin:.25rem 0}
.et-bad-msg{color:var(--bad)}
.hs-hide{display:none}
.hs-pick{margin-right:.4rem}
`);

  let VIEW = VIEWS[0];      // the selected projection
  let KERNEL = null;        // the experiments scope: null = every kernel
  let NODES = [];           // experiments: merged forest (bounded MAX_NODES)
  let REFS = [];            // exp_tree `refs` rows (every actor's positions)
  let ACTOR = null;         // the requesting principal (payload.actor)
  let STORE_ID = null;      // identity of the data dir now answering
  // undefined until a read answers, so a view drawn while its first read is out says nothing rather than "none yet"
  let SERVER;               // null = the tree read failed
  let TREE_ERR = "";        // why the last tree read failed
  let RUNS;                 // runs: null = the catalog read failed; [] = empty
  let RUNS_ERR = "";        // why the last runs read failed, ending its sentence
  let RUNS_FETCHED = false; // the rindex is fetched ONCE and shared
  // RUNS is a MAX_NODES window of the catalog: RUNS_TOTAL is the whole count, RUNS_FROM the window's start,
  // RUNS_PAGE the first row shown.
  let RUNS_TOTAL = 0;
  let RUNS_FROM = 0;
  let RUNS_PAGE = 0;
  let RUNS_SHOWN = 0;       // rows the last runs page showed (open rows take room)
  let RUNS_BACK = [];       // the page starts walked through, for "‹ newer"
  let RUNS_LOADING = false; // a window re-read in flight: the pager waits
  // Picked from the whole catalog: a week-old version's runs sit past the newest window.
  let RUNS_SCOPED = null;   // {vid, rows (capped MAX_NODES), total}
  // Per-pane view state, not preferences (docs/SETTINGS.md).
  let SUBJ_VERSION = null;  // the subject's asserted version (off the bus)
  let RUNS_ALL = false;     // true = the user chose "all runs"
  let ACT = { actor: "", kind: "", since: 0 };   // activity filters
  const GEN = { experiments: 0, runs: 0 };
  let LISTENERS = 0;        // observable proof of the constant-listener claim
  const OPEN = { timeline: new Set(), experiments: new Set(), runs: new Set(),
                 activity: new Set() };
  let TL_BUILDS = false;    // the timeline also lists every compiled version
  let TL_STARS = false;     // the timeline shows only your bookmarked states
  function bmOf() {
    const S = window.KBookmarks;
    if (!S || !CUR_K || !S.enabled(CUR_K + ".json")) return null;
    return (vid) => S.of(vid, CUR_K + ".json");
  }
  const openSet = () => OPEN[VIEW];

  function viewLoad() { return pickView(KSettings.get("history.view")); }
  function viewSave() { KSettings.set("history.view", VIEW); }

  function ingest(payload, opts) {
    if (payload && typeof payload.store_id === "string")
      STORE_ID = payload.store_id;
    const incoming = (payload && Array.isArray(payload.nodes))
      ? payload.nodes : [];
    NODES = mergeNodes((opts && opts.replace) ? [] : NODES, incoming);
    noteCopies(COPIES_SEEN, NODES);
    // A scoped payload carries one artifact's refs, so keep the rows already held.
    if (payload && Array.isArray(payload.refs)) {
      REFS = payload.name
        ? REFS.filter((r) => r && r.name !== payload.name)
            .concat(payload.refs)
        : payload.refs.slice();
      if (typeof payload.actor === "string") ACTOR = payload.actor;
    }
    fillActivityFilters();
    return NODES.length;
  }

  async function refreshTree(select, opts) {
    const gen = ++GEN.experiments;
    if (!(opts && opts.all) && VIEW !== "timeline") LOADED.timeline = false;
    const req = { limit: MAX_NODES };
    if (select) req.select = select;
    if (KERNEL && !(opts && opts.all)) req.name = KERNEL;
    let d = null, status = 0;
    try {
      const r = await netFetch("api/exp_tree", { method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(req) });
      status = r.status;
      d = await r.json();
      if (!r.ok || !d.ok) throw new Error(d.error || ("HTTP " + r.status));
    } catch (e) {
      if (gen !== GEN.experiments) return null;
      SERVER = null;
      // The note says the read went wrong and why: the serve's own words when it answered ({ok: false}), else the
      // HTTP status, else that nothing answered.
      TREE_ERR = String((d && d.error) || (status ? "HTTP " + status : "the server did not answer"));
      // the notes end on the reason, so it ends its sentence once, whether or not the serve's words already did
      if (!/[.!?]$/.test(TREE_ERR)) TREE_ERR += ".";
      render();
      return e;
    }
    if (gen !== GEN.experiments) return null;
    TREE_ERR = "";
    // A narrowed fetch replaces the forest: merged into a full one, the MAX_NODES cap would evict the kernel it asked for.
    ingest(d, { replace: !!req.name });
    SERVER = { counts: d.counts || null, store_id: STORE_ID,
               notes: d.notes && typeof d.notes === "object" ? d.notes : null,
               selected: d.selected ? { node: d.selected.node,
                                        note: d.selected.note } : null };
    render();
    return null;
  }

  // A plain file fetch: the serve answers an empty rindex.json before the first recorded run, so only a successful read
  // that holds no runs is the calm empty state. A failed read says it failed and why.
  async function refreshRuns() {
    const gen = ++GEN.runs;
    RUNS_FETCHED = true;
    RUNS_LOADING = true;
    const rt = await Panes.httpJson("data/rindex.json", { cache: "no-store" });
    const p = rt.ok ? rt.json : null;
    if (gen !== GEN.runs) return null;
    RUNS_LOADING = false;
    if (!p || p.schema !== "lineinfo-split/rindex@1"
        || !Array.isArray(p.runs)) {
      RUNS = null;
      const said = rt.json && typeof rt.json === "object" && rt.json.error;
      RUNS_ERR = String(!rt.sent ? "the server did not answer"
        : !rt.ok ? (said || "HTTP " + rt.status) : "the file is not a run catalog");
      if (!/[.!?]$/.test(RUNS_ERR)) RUNS_ERR += ".";
      render();
      return null;
    }
    RUNS_ERR = "";
    const rows = p.runs.map(normalizeRun).filter(Boolean)
      .sort((a, b) => whenKey(b.created_at) - whenKey(a.created_at));
    RUNS_TOTAL = rows.length;
    RUNS_FROM = Math.max(0, Math.min(RUNS_FROM, rows.length - 1));
    RUNS = rows.slice(RUNS_FROM, RUNS_FROM + MAX_NODES);
    if (SUBJ_VERSION) {
      const mine = rows.filter((r) => r.version_id === SUBJ_VERSION);
      RUNS_SCOPED = { vid: SUBJ_VERSION, rows: mine.slice(0, MAX_NODES), total: mine.length };
    } else RUNS_SCOPED = null;
    render();
    return null;
  }

  // An open row takes a row's room, so a page may show fewer than MAX_ROWS; the pager waits for a window re-read.
  function pageRuns(dir) {
    if (RUNS_LOADING) return;
    let next;
    if (dir > 0) {
      next = RUNS_PAGE + Math.max(1, RUNS_SHOWN || MAX_ROWS);
      if (next >= RUNS_TOTAL) return;
      RUNS_BACK.push(RUNS_PAGE);
    } else {
      if (!RUNS_BACK.length) return;
      next = RUNS_BACK.pop();
    }
    RUNS_PAGE = next;
    if (RUNS_PAGE < RUNS_FROM || RUNS_PAGE + MAX_ROWS > RUNS_FROM + (RUNS ? RUNS.length : 0)) {
      RUNS_FROM = dir > 0 ? RUNS_PAGE : Math.max(0, RUNS_PAGE + MAX_ROWS - MAX_NODES);
      RUNS = [];                      // never show the old window under the new offset
      refreshRuns();
    }
    render();
  }
  // Back to the newest page -> whether it read. hidden: the newest page is read when the pane shows, or when the
  // runs view is next opened. Only the runs view pages.
  function runsNewest(hidden) {
    const moved = RUNS_FROM !== 0;
    RUNS_PAGE = 0;
    RUNS_FROM = 0;
    RUNS_BACK = [];
    if (!moved) return false;
    RUNS = [];
    if (!hidden) { refreshRuns(); return true; }
    LOADED.runs = false;
    if (VIEW === "runs") STALE = true;
    return false;
  }

  const LOADED = { timeline: false, experiments: false, runs: false, activity: false };
  // A view a dispatch, a kernel switch or a subject change made stale while the pane was hidden: it reads when the
  // pane shows (a dispatch's timeline refresh was the whole forest, twelve exp_tree reads and the 11 MB run index,
  // ~26 s of the serve's CPU per press on a large store, for a pane nobody saw).
  let STALE = false, autoT = null;
  // The view on screen is stale: read when the pane shows, or, if another view is picked meanwhile, when this one is
  // next opened (a timeline read covers the runs too).
  function staleView() {
    STALE = true;
    LOADED[VIEW] = false;
    if (VIEW === "timeline") LOADED.runs = false;
    if (VIEW === "experiments" || VIEW === "activity") LOADED.experiments = LOADED.activity = false;   // one tree
  }
  const paneHidden = () => {
    for (let e = $("historyPane"); e && e.nodeType === 1; e = e.parentElement)
      if (e.hidden || (e.style && e.style.display === "none")) return true;
    return false;
  };

  function refresh() {
    LOADED[VIEW] = true;
    STALE = false;
    if (autoT) { clearTimeout(autoT); autoT = null; }
    if (VIEW !== "timeline") LOADED.timeline = false;
    if (VIEW === "runs") return refreshRuns();
    if (VIEW === "timeline") {
      LOADED.runs = true;
      const gen = ++TL_GEN;
      TL_JOIN.clear();
      return Promise.all([refreshRuns(), refreshTree(null, { all: true })])
        .then(() => refreshTimelineJoins(gen));
    }
    if (VIEW === "activity") LOADED.experiments = true;
    if (VIEW === "experiments") LOADED.activity = true;
    return refreshTree();
  }

  function graph(row) {
    // A glyph, not a canvas: a canvas per row would defeat the DOM bound.
    const d = row.depth;
    return (d ? "│ ".repeat(Math.max(0, d - 1)) + "└─" : "") +
      (row.children > 1 ? "┬" : "●");
  }

  function nodeRowHtml(row, headIds) {
    const n = row.node;
    const open = openSet();
    if (n.kind === "copy")
      return `<tr class="et-row et-copy" data-id="${esc(n.id)}" tabindex="0" ` +
        `role="button" aria-expanded="${open.has(n.id)}" title="${esc(
          "An agent's own copy of " + n.copy_of + ": click to " +
          (open.has(n.id) ? "fold" : "list") + " its steps")}">` +
        `<td class="et-graph">${esc(graph(row))}</td>` + whenTd(n.newest) +
        `<td colspan="6"><span class="et-chip">${esc(n.label)}</span> · ` +
        `${esc(String(n.steps))} step${n.steps === 1 ? "" : "s"}` +
        `${n.newest ? " · newest " + esc(fmtWhen(n.newest)) : ""}</td></tr>`;
    const isHead = headIds.has(n.id);
    const cls = ["et-row"];
    if (isHead) cls.push("et-head");
    if (CUR_K && n.name === CUR_K) cls.push("et-cur");
    const v = verdictChip(n);
    const bench = benchText(n);
    const prof = profileText(n);
    const lostParent = n.parent_inferred === "missing";
    const what = n.kind === "event"
      ? `<span class="et-op">${esc(n.op || "?")}</span>` +
        (n.rebuilt_from_source && n.from_target ? ` <span class="et-chip" title="${esc(
          "Built from " + (n.from_state || "a state") + " of " + (nameCopy(n.from_target) ? nameCopy(n.from_target).label : n.from_target) +
          ", as its source: a SASS edit made there does not come back")}">from ${esc(
          nameCopy(n.from_target) ? nameCopy(n.from_target).who + "'s copy" : n.from_target)}</span>`
        : n.rebuilt_from_source ? ` <span class="et-chip et-warn" title="Rebuilt ` +
          `from ${esc(n.from_state || "the state")}'s source with today's toolchain: ` +
          `its machine code differs from that state's` +
          (n.differs_n ? ` (${esc(String(n.differs_n))} instructions differ)`
            : n.differs_enc ? ` (no instruction text differs; ${esc(String(n.differs_enc))} ` +
              `encodings do)` : n.differs_n === 0 ? " (no instruction text differs)" : "") +
          `">rebuilt from source</span>` : "")
      : `<span class="et-op et-inf" title="A saved version that no recorded ` +
        `experiment step produced" ` +
        `data-tip="help">version</span>`;
    return `<tr class="${cls.join(" ")}" data-id="${esc(n.id)}" ` +
      `tabindex="0" role="button" aria-expanded="${open.has(n.id)}">` +
      `<td class="et-graph">${esc(graph(row))}</td>` +
      whenTd(n.created_at) + `<td>${what}${n.patch_id ? ` <span class="et-chip">p${esc(
        String(n.patch_id))}</span>` : ""}` +
      `${row.detached ? ` <span class="et-chip et-none" title="This node's ` +
         `parent is outside the shown window; it is NOT a root">${/* not a wait: truncated text or a range. */ "…"}</span>`
        : ""}` +
      `${lostParent ? ` <span class="et-chip et-none" title="Its parent is not in this history, so it is ` +
        `not a root">~</span>` : ""}` +
      `${n.parent_source === "checkout" ? ` <span class="et-chip et-warn" ` +
        `title="A checkout, not a restore: this experiment may not be built ` +
        `from its parent's bytes">declared</span>` : ""}` +
      `${n.focus ? ` <span class="et-chip et-warn" title="FOCUS build ` +
        `(kernels kept: ${esc(n.focus.join(", "))}): the other kernels are ` +
        `blank, so no number here should be acted on">focus · not ` +
        `pinnable</span>` : ""}` +
      `${n.unverified ? ` <span class="et-chip et-warn" title="Unverified ` +
        `schedule (${esc(n.unverified)}): rows below their scheduling floor ` +
        `may read stale values">unverified schedule</span>` : ""}${modeChip(n.version_id)}</td>` +
      (agentCopy(n.name, n.copy_of)
        ? `<td title="${esc(n.name)}"><span class="et-chip">${esc(
            kernelLabel(n.name, n.copy_of))}</span></td>`
        : `<td>${esc(n.name || "")}</td>`) +
      `<td><span class="et-nowrap">${n.version_missing ? "" : starCell(bmOf(), CUR_K, n.name, n.version_id)}` +
      `${vidChip(n)}</span>${actorChip(n) ? " " + actorChip(n) : ""}</td>` +
      `<td>${measChip(bench, n.bench_match,
        "median kernel time", noTimeWhy(n))}</td>` +
      `<td>${measChip(prof, n.profile_match,
        "Nsight Compute summary")}</td>` +
      `<td><span class="et-chip ${v.cls}" title="${esc(v.title)}">${esc(
        v.text)}</span></td></tr>` +
      (open.has(n.id) ? nodeDetailHtml(n, isHead) : "");
  }

  function nodeDetailHtml(n, isHead) {
    const acts = [];
    if (n.kind === "event" && !isHead)
      acts.push(`<button type="button" class="se-btn et-act" ` +
        `data-act="select" data-id="${esc(n.id)}" title="Check this node ` +
        `out: the next experiment branches from it; the trunk is never ` +
        `rewritten" data-tip="help">branch from here</button>`);
    if (n.name)
      acts.push(`<button type="button" class="se-btn et-act" data-act="open" ` +
        `data-name="${esc(n.name)}">open ${esc(kernelLabel(n.name, n.copy_of))}</button>`);
    if (n.version_id && !n.version_missing)
      acts.push(previewBtn(n.name, n.copy_of, CUR_K, n.version_id));
    if (n.version_id && n.name && !n.version_missing && !isHead)
      acts.push(`<button type="button" class="se-btn et-act" data-act="pair" ` +
        `data-name="${esc(n.copy_of || n.name)}" data-vid="${esc(n.version_id)}" title="B = ` +
        `this state on the state bar: every pane shows your working copy ` +
        `against it" data-tip="help">compare with working</button>`);
    const cp = agentCopy(n.name, n.copy_of);
    const here = !!cp && lookName(n.name, n.copy_of, CUR_K) === cp.base;
    if (n.version_id && n.name && !n.version_missing)
      acts.push(`<button type="button" class="se-btn et-act" data-act="look" ` +
        `data-name="${esc(here ? cp.base : n.name)}" data-vid="${esc(n.version_id)}" ` +
        `title="Open this state read-only; Work from here (the state bar) makes ` +
        `it your working copy` + (here ? ` of ${esc(cp.base)}, from its source` : "") +
        `">look at this state</button>`);
    if (n.version_id && n.name && !n.version_missing) {
      const pr = pinRefBtn(n.copy_of || n.name, n.version_id);
      if (pr) acts.push(pr);
    }
    // History's "restore this state" is retired: it rewound every kernel's files.
    if (n.version_missing)
      acts.push(`<span class="se-note et-bad-msg">this version is not in ` +
        `this server's catalog</span>`);
    const fnote = focusNote(n);
    return `<tr class="runs-detail et-detail"><td colspan="8">` +
      (fnote ? `<div class="se-note et-warn">${esc(fnote)}</div>` : "") +
      `<div class="et-acts">${acts.join("")}</div>` +
      `<pre>${esc(JSON.stringify(n, null, 2))}</pre></td></tr>`;
  }

  // The chrome is built once and never re-created: rebuilding it per paint would stack handlers. render() replaces only the table.
  let CHROME = null;
  function ensureChrome() {
    if (CHROME) return CHROME;
    body.innerHTML =
      `<div class="hs-toolbar"><div class="et-tools hs-hide" id="hsToolTimeline" data-not-setting="a filter of the list">` +
      `<label class="jr-ret" title="Include compiled versions and instruction counts" data-tip="help"><input type="checkbox" id="hsTlBuilds"> ` +
      `builds</label>` +
      `<label class="jr-ret hs-hide" id="hsTlStarsL" title="This kernel’s bookmarks" data-tip="help"><input type="checkbox" id="hsTlStars"> ` +
      `★ only</label></div>` +
      `<div class="et-tools" id="hsToolExperiments">` +
      `<span class="se-note hs-hide" id="etScope"></span>` +
      `<button type="button" class="se-btn hs-hide" id="etScopeAll">` +
      `all kernels</button>` +
      `<button type="button" class="se-btn hs-hide" id="etScopeOnly"></button>` +
      `<span class="se-note hs-hide" id="etBench" data-tip="help"></span></div>` +
      `<div class="et-tools hs-hide" id="hsToolRuns">` +
      `<span class="se-note hs-hide" id="hsRunsScope"></span>` +
      `<button type="button" class="se-btn hs-hide" id="hsRunsAll">` +
      `all runs</button>` +
      `<button type="button" class="se-btn hs-hide" id="hsRunsNewer" ` +
      `title="Newer runs">‹ newer</button>` +
      `<button type="button" class="se-btn hs-hide" id="hsRunsOlder" ` +
      `title="Older runs">older ›</button></div>` +
      `<div class="et-tools hs-hide" id="hsToolActivity" data-not-setting="a filter of the list">` +
      `<label class="jr-ret">actor <select id="hsActActor">` +
      `<option value="">all</option></select></label>` +
      `<label class="jr-ret">kind <select id="hsActKind">` +
      `<option value="">all</option></select></label>` +
      `<label class="jr-ret">since <select id="hsActSince">` +
      `<option value="0">forever</option><option value="3600">1 h</option>` +
      `<option value="86400">24 h</option>` +
      `<option value="604800">7 d</option></select></label></div>` +
      // In the body, not the header: the header clips its controls (E1-11).
      `<div class="et-tools"><button type="button" class="se-btn" ` +
      `id="etRefresh">` +
      `refresh</button><span class="se-note" id="etMsg"></span></div></div>` +
      `<div id="etNote"></div><div id="etTable"></div>`;
    if (ctl)
      ctl.innerHTML =
        `<select class="hs-pick" id="hsView" aria-label="History view" data-setting="history.view">` +
        VIEWS.map((v) => `<option value="${v}"${v === VIEW ? " selected" : ""}` +
          `>${v}</option>`).join("") +
        `</select>` +
        `<span class="se-note" id="etCount"></span>`;
    const rb = $("etRefresh");
    if (rb) rb.onclick = () => refresh();
    const pick = $("hsView");
    if (pick) pick.onchange = () => setView(pick.value);
    wireTools();
    CHROME = { table: $("etTable"), note: $("etNote"), count: $("etCount"),
               scope: $("etScope"), scopeAll: $("etScopeAll"),
               tools: { timeline: $("hsToolTimeline"),
                        experiments: $("hsToolExperiments"),
                        runs: $("hsToolRuns"),
                        activity: $("hsToolActivity") } };
    return CHROME;
  }

  function setKernel(name) {
    const next = _s(String(name == null ? "" : name).replace(/\.json$/, ""),
                    200);
    if (next === KERNEL) return;
    KERNEL = next;
    if (next) CUR_K = next;
    render();
    // A hidden pane must not POST on every kernel switch.
    if (VIEW === "timeline") LOADED.experiments = LOADED.activity = false;
    else if (LOADED.experiments && paneHidden()) {
      LOADED.experiments = LOADED.activity = false;     // read again when next shown
      if (VIEW !== "runs") STALE = true;
    } else if (LOADED.experiments) refreshTree();
  }

  function setView(v) {
    const next = pickView(v);
    if (next === VIEW) return;
    VIEW = next;
    viewSave();
    if (VIEW !== "runs") runsNewest();
    else if (RUNS_FETCHED && SUBJ_VERSION && !(RUNS_SCOPED && RUNS_SCOPED.vid === SUBJ_VERSION)) {
      // the runs of another subject: read now (it is the view's read, so a reveal's read is not needed), when the
      // pane shows, or by the unread view's read below
      if (paneHidden()) staleView();
      else if (LOADED.runs) { STALE = false; refreshRuns(); }
    }
    const pick = $("hsView");
    if (pick && pick.value !== VIEW) pick.value = VIEW;
    msg("");
    render();
    // a pick made while hidden (another tab's history.view) reads when the pane shows
    if (!LOADED[VIEW]) { if (paneHidden()) STALE = true; else refresh(); }
  }

  const scopedNodes = () => (KERNEL
    ? NODES.filter((n) => inScope(n.name, KERNEL, n.copy_of)) : NODES);

  function treeTable() {
    const open = openSet();
    const lay = layout(collapseCopies(scopedNodes(), KERNEL, open), MAX_ROWS,
                       open.size);
    // Prune to what is on screen: an unbounded id set is the quiet leak in a long session.
    const visible = new Set(lay.rows.map((r) => r.node.id));
    Array.from(open).forEach((id) => { if (!visible.has(id)) open.delete(id); });
    const headIds = new Set(REFS.filter((r) => r && r.actor === ACTOR)
      .map((r) => r.event_id));
    const bt = SERVER && SERVER.notes ? _n(SERVER.notes.bench_truncated) : null;
    const note = SERVER === null
      ? `<div class="se-note">Experiments could not be read: ${esc(TREE_ERR)}</div>` : "";
    const html = lay.rows.length
      ? `<table class="et-tab"><thead><tr><th></th><th>when</th><th>experiment</th>` +
        `<th>artifact</th><th>version</th><th title="Median kernel time" ` +
        `data-tip="help">bench</th>` +
        `<th title="Nsight Compute summary" data-tip="help">NCU profile</th>` +
        `<th title="The compare verdict recorded for this version; &quot;not evaluated&quot; is not a pass" ` +
        `data-tip="help">correct</th>` +
        `</tr></thead><tbody>` +
        lay.rows.map((r) => nodeRowHtml(r, headIds)).join("") + `</tbody></table>`
      // a failed read: the note above says so, and "No experiments yet" would claim what nobody looked up
      : SERVER == null ? ""
      : `<div class="runs-empty" title="Every recompile, SASS patch or ` +
        `reschedule that makes a version becomes a node here" data-tip="help">No ` +
        (KERNEL ? `experiments for ${esc(KERNEL)} yet. “all kernels” shows ` +
          `every kernel's.` : `experiments yet.`) + `</div>`;
    // with no node the body says so: the header says nothing, not "0 experiments"
    // The serve joins bench ledgers for a bounded number of kernels, so a dash past it is "not looked up". Every kernel
    // is still listed, so the toolbar says it in a few words beside the kernel filter, not a row over the table.
    return { html, note,
             count: lay.total ? lay.total + " experiment" + (lay.total === 1 ? "" : "s") +
               (lay.dropped ? ` (showing newest ${lay.rows.length})` : "") : "",
             bench: bt && SERVER ? { text: `bench not looked up for ${bt} kernel${bt === 1 ? "" : "s"}`,
               tip: `The serve looks up bench times for a limited number of kernels, so ${bt} ` +
                 `kernel${bt === 1 ? " shows" : "s show"} a dash under bench. Pick one kernel to see all of its bench times.` }
               : null };
  }

  const tlArchOf = (g) => {
    try { return window.Boundary && Boundary.archOfGpu ? Boundary.archOfGpu(g) || null : null; }
    catch (e) { return null; }
  };
  // The whole-forest fetch is capped, so the kernels the shown runs name are fetched by name too; the join map is
  // bounded by the rows on screen.
  const TL_JOIN = new Map();
  let TL_GEN = 0;
  async function refreshTimelineJoins(gen) {
    if (gen !== TL_GEN || !RUNS || !RUNS.length) return;
    const shown = RUNS.slice(0, MAX_ROWS);
    const needC = new Set(shown.map((r) => r.cubin_sha256).filter(Boolean));
    const needV = new Set(shown.map((r) => r.version_id).filter(Boolean));
    const want = [];
    for (const r of RUNS.slice(0, MAX_ROWS)) {
      const a = String(r.artifact || "").replace(/\.json$/, "");
      if (a && want.indexOf(a) < 0) want.push(a);
      if (want.length >= 12) break;
    }
    if (!want.length) return;
    await Promise.all(want.map(async (name) => {
      try {
        const r = await netFetch("api/exp_tree", { method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name, limit: 300 }) });
        const d = await r.json();
        // A newer refresh owns the map: an older response is dropped.
        if (gen !== TL_GEN || !r.ok || !d || !d.ok || !Array.isArray(d.nodes)) return;
        d.nodes.forEach((n) => {
          const x = normalizeNode(n);
          if (!x) return;
          const keep = (k) => {
            const o = TL_JOIN.get(k);
            if (!o || (x.kind === "event" && o.kind !== "event")) TL_JOIN.set(k, x);
          };
          if (x.cubin_sha256 && needC.has(x.cubin_sha256)) keep("c:" + x.cubin_sha256);
          if (x.version_id && needV.has(x.version_id)) keep("v:" + x.version_id);
        });
      } catch (e) { }
    }));
    if (gen === TL_GEN && VIEW === "timeline") render();
  }

  // A failed runs read says so and why, and the body under it claims no "No runs recorded yet" that nobody read.
  const runsNote = () => RUNS === null
    ? `<div class="se-note">Run history could not be read: ${esc(RUNS_ERR)}</div>` : "";

  function timelineTable() {
    const open = openSet();
    const bm = bmOf();
    if (TL_STARS && bm) {
      const marks = window.KBookmarks.list(CUR_K + ".json");
      return { html: starListHtml(marks, CUR_K, window.KBookmarks.face), note: "",
               count: marks.length ? marks.length + " bookmark" + (marks.length === 1 ? "" : "s") : "" };
    }
    // no run and no build: there is nothing for the builds tick to list either
    if (!(RUNS && RUNS.length) && !NODES.length)
      return { html: RUNS == null || SERVER === undefined ? ""
        : `<div class="runs-empty">No runs recorded yet. Run a kernel from the ` +
        `Execution pane to start its history.</div>`, note: runsNote(), count: "" };
    const all = timelineEntries(RUNS || [], NODES, TL_BUILDS, Array.from(TL_JOIN.values()));
    const seen = gpuArchSeen(RUNS);
    // A recorded device outranks the GPU list: that list is today's boundary's, and the run may have used another.
    const archOf = (g) => seen.has(g) ? { arch: seen.get(g) }
      : tlArchOf(g) ? { arch: tlArchOf(g) } : null;
    const b = boundRows(all, MAX_ROWS, open.size);
    const visible = new Set(b.rows.map((r) => r.id));
    Array.from(open).forEach((id) => { if (!visible.has(id)) open.delete(id); });
    const held = all.filter((e) => e.src === "run").length;
    const count = timelineCount({ runs: held, builds: all.length - held, total: RUNS_TOTAL,
      held: (RUNS || []).length, shown: b.rows.length, dropped: b.dropped,
      builds_on: TL_BUILDS });
    if (!b.total)
      return { html: RUNS === null ? "" : `<div class="runs-empty">No runs recorded yet` +
        (TL_BUILDS ? "" : ` — tick "builds" to list the compiled versions`) + `.</div>`,
        note: runsNote(), count: "" };
    return {
      html: `<table class="runs-tab tl-tab"><thead><tr>` +
        `<th>when</th><th title="The SM the run executed on (a build: the arch it targets)" ` +
        `data-tip="help">sm</th><th>action</th><th>kernel</th>` +
        `<th title="ran: it executed, with no output comparison recorded" data-tip="help">result</th>` +
        `<th class="runs-num" title="Median kernel time for this version" data-tip="help">bench</th>` +
        `<th title="The compare verdict recorded for this version; — means none was recorded, which is not a pass" ` +
        `data-tip="help">correct</th>` +
        `<th class="runs-num" title="SASS instructions in this version" data-tip="help">inst</th>` +
        `</tr></thead><tbody>` + b.rows.map((e) => tlRowHtml(e, open, CUR_K, archOf, bm)).join("") +
        `</tbody></table>`,
      note: runsNote(), count };
  }

  function runsTable() {
    const open = openSet();
    const scoping = !!(SUBJ_VERSION && !RUNS_ALL && RUNS);
    const sc = $("hsRunsScope"), sa = $("hsRunsAll");
    if (sc) {
      sc.textContent = scoping
        ? "runs of " + vshort(SUBJ_VERSION) + " — the version on screen"
        : "";
      sc.classList.toggle("hs-hide", !scoping);
    }
    if (sa) {
      sa.classList.toggle("hs-hide", !(SUBJ_VERSION && RUNS));
      sa.textContent = RUNS_ALL ? "scope to version" : "all runs";
    }
    if (RUNS === undefined) return { html: "", note: "", count: "" };
    if (RUNS === null) return { html: "", note: runsNote(), count: "" };
    const paging = !scoping && RUNS_TOTAL > MAX_ROWS;
    const scoped = scoping && RUNS_SCOPED && RUNS_SCOPED.vid === SUBJ_VERSION
      ? RUNS_SCOPED : null;
    const pool = scoping
      ? (scoped ? scoped.rows : RUNS.filter((r) => r.version_id === SUBJ_VERSION))
      : RUNS.slice(RUNS_PAGE - RUNS_FROM);
    const b = boundRows(pool, MAX_ROWS, open.size);
    const visible = new Set(b.rows.map((r) => r.id));
    Array.from(open).forEach((id) => { if (!visible.has(id)) open.delete(id); });
    const nw = $("hsRunsNewer"), ol = $("hsRunsOlder");
    if (!scoping) RUNS_SHOWN = b.rows.length;
    if (nw) {
      nw.classList.toggle("hs-hide", !paging);
      nw.disabled = RUNS_LOADING || !RUNS_BACK.length;
    }
    if (ol) {
      ol.classList.toggle("hs-hide", !paging);
      ol.disabled = RUNS_LOADING || RUNS_PAGE + b.rows.length >= RUNS_TOTAL;
    }
    const total = scoping ? (scoped ? scoped.total : b.total) : RUNS_TOTAL;
    const count = total + " run" + (total === 1 ? "" : "s") +
      (paging && b.rows.length
        ? ` · ${RUNS_PAGE + 1}–${RUNS_PAGE + b.rows.length} shown`
        : b.dropped ? ` (showing newest ${b.rows.length})` : "");
    // a page re-read in flight empties the window: it is not a catalog with no runs. A version's own read has no
    // count yet: the window's rows are not that version's.
    if (!b.total && RUNS_LOADING) return { html: "", note: "", count: scoping && !scoped ? "" : count };
    if (!b.total)
      return { html: scoping
        ? `<div class="runs-empty">No runs are recorded for the version on screen. ` +
          `“all runs” lists every version's.</div>`
        : `<div class="runs-empty">No runs recorded yet. Run a kernel from the Execution pane to start its history.</div>`,
        note: "", count: "" };
    const fnLabels = _fnNames()
      ? _fnNames().labels(b.rows.map((r) => r.function).filter(Boolean)) : null;
    return {
      html: `<table class="runs-tab"><thead><tr>` +
        `<th>when</th><th>action</th><th>kernel</th>` +
        `<th title="ran: it executed, with no output comparison recorded" data-tip="help">result</th>` +
        `<th>GPU</th><th class="runs-num">elapsed ms</th>` +
        `</tr></thead><tbody>` +
        b.rows.map((r) => runRowHtml(r, open, fnLabels)).join("") +
        `</tbody></table>`,
      note: "", count };
  }

  const activityRows = () => scopedNodes().map(activityRow).filter(Boolean)
    .sort((a, b) => (b.t - a.t) || (b.seq - a.seq)
      || whenKey(b.created_at) - whenKey(a.created_at));

  function activityTable() {
    const open = openSet();
    const all = activityRows();
    const pool = filterActivity(all, ACT);
    const filtered = pool.length !== all.length;
    const b = boundRows(pool, MAX_ROWS, open.size);
    const visible = new Set(b.rows.map((r) => r.id));
    Array.from(open).forEach((id) => { if (!visible.has(id)) open.delete(id); });
    const note = SERVER === null
      ? `<div class="se-note">Activity could not be read: ${esc(TREE_ERR)}</div>` : "";
    // with no event the body's "No activity yet" says it: the header says nothing, not "0 events"
    const count = (all.length ? all.length + " event" + (all.length === 1 ? "" : "s") : "") +
      ((SERVER && SERVER.counts && SERVER.counts.truncated_events)
        ? " (older events beyond the fetch window were cut server-side)"
        : "") +
      (filtered ? ` (${pool.length} match the filters)` : "") +
      (b.dropped ? ` (showing newest ${b.rows.length})` : "");
    return {
      html: b.rows.length
        ? `<table class="jr-table"><thead><tr><th>when</th><th>what</th></tr></thead>` +
          `<tbody>${b.rows.map((e) => actRowHtml(e, open)).join("")}` +
          `</tbody></table>`
        // no server activity: the note says so, and "No activity yet" would claim what nobody looked up
        : SERVER === undefined || (SERVER === null && !filtered) ? ""
        : `<div class="runs-empty">${filtered
            ? "No activity matches the filters. Set actor and kind to all and since to forever to see every event."
            : "No activity yet. Each build and edit is listed here."}</div>`,
      note, count };
  }

  function fillActivityFilters() {
    const fill = (id, values) => {
      const el = $(id);
      if (!el) return;
      const cur = el.value;
      el.innerHTML = `<option value="">all</option>` +
        values.slice(0, 50).map((v) =>
          `<option value="${esc(v)}">${esc(v)}</option>`).join("");
      if ([...el.options].some((o) => o.value === cur)) el.value = cur;
    };
    const evs = NODES.filter((n) => n.kind === "event");
    const uniq = (get) => Array.from(new Set(
      evs.map(get).filter(Boolean))).sort();
    fill("hsActActor", uniq((e) => e.actor));
    fill("hsActKind", uniq((e) => e.op));
    // A refill can drop the selected value: the applied filter must follow the visible state.
    ACT = { actor: $("hsActActor") ? $("hsActActor").value : "",
            kind: $("hsActKind") ? $("hsActKind").value : "",
            since: ACT.since };
  }

  function render() {
    const c = ensureChrome();
    VIEWS.forEach((v) => {
      const t = c.tools[v];
      if (t) t.classList.toggle("hs-hide", v !== VIEW);
    });
    if (c.scope) {
      c.scope.textContent = KERNEL ? "showing " + KERNEL + " only" : "";
      c.scope.classList.toggle("hs-hide", !KERNEL);
    }
    if (c.scopeAll) c.scopeAll.classList.toggle("hs-hide", !KERNEL);
    const only = $("etScopeOnly");
    if (only) {
      only.classList.toggle("hs-hide", !!KERNEL || !CUR_K);
      only.textContent = CUR_K ? "only " + CUR_K : "";
      // The two buttons take each other's place, and the next Enter on the other one would undo the press.
      const at = document.activeElement;
      if ((at === only || at === c.scopeAll) && !at.checkVisibility()) KFocus.rest(at.closest(".et-tools"));
    }
    const sl = $("hsTlStarsL");
    if (sl) sl.classList.toggle("hs-hide", !bmOf());
    const p = VIEW === "timeline" ? timelineTable()
      : VIEW === "runs" ? runsTable()
      : VIEW === "activity" ? activityTable() : treeTable();
    if (c.count) c.count.textContent = p.count;
    const bench = $("etBench");
    if (bench) {
      bench.textContent = p.bench ? p.bench.text : "";
      bench.title = p.bench ? p.bench.tip : "";
      bench.classList.toggle("hs-hide", !p.bench);
    }
    if (c.note) c.note.innerHTML = p.note;
    const held = heldFocus(c.table);
    c.table.innerHTML = p.html;
    if (held) keepFocus(c.table, held);
  }

  // The focus rule (WEBUI_MAP.md): a repaint keeps the focus on the same row or button, and when that control is gone
  // the focus rests on the table. Opening another kernel from a row repaints the table, which dropped the keyboard to
  // the page body.
  const sig = (el) => [el.tagName, el.textContent.trim(), ...["act", "name", "vid", "id", "bm", "v"].map((k) =>
    el.dataset[k])].join("|");
  function heldFocus(table) {
    const a = document.activeElement;
    if (!a || a === table || !table.contains(a)) return null;
    let tr = a.closest("tr");
    while (tr && !tr.classList.contains("et-row")) tr = tr.previousElementSibling;   // a detail row's own row
    return { row: tr ? tr.dataset.id : null, self: a === tr, sig: sig(a), seen: inPaneView(table, a) };
  }
  // at least partly in view between the pane's sticky header and its bottom edge
  function inPaneView(table, el) {
    const pane = table.closest(".pane");
    if (!pane) return false;
    const head = pane.querySelector(":scope > h2"), p = pane.getBoundingClientRect(), r = el.getBoundingClientRect();
    return r.bottom > (head ? head.getBoundingClientRect().bottom : p.top) && r.top < p.bottom;
  }
  function keepFocus(table, held) {
    if (table.contains(document.activeElement)) return;
    const row = held.row != null ? table.querySelector(`.et-row[data-id="${CSS.escape(held.row)}"]`) : null;
    let same = held.self ? row : null;
    for (let tr = row; !same && tr && (tr === row || !tr.classList.contains("et-row")); tr = tr.nextElementSibling)
      same = [...tr.querySelectorAll("button, a[href], input, select")].find((el) => sig(el) === held.sig);
    // The repaint can move the focused row (a toggle closes an older detail above it), so a row that was in view is
    // brought back into view. One the reader scrolled away from stays where it is, or a background refresh would
    // pull the pane back to it.
    if (same) { same.focus({ preventScroll: true }); if (held.seen) bringIntoView(table, same); }
    else KFocus.rest(table);
  }
  // The nearest edge, clear of the pane's sticky header, which would otherwise cover a row brought to the top. Only the
  // pane scrolls, and only up and down: scrollIntoView also lined a row wider than a narrow pane up with its left edge,
  // which slid the whole table sideways (and scrolled every box around it).
  function bringIntoView(table, el) {
    const pane = table.closest(".pane");
    if (!pane) return;
    const head = pane.querySelector(":scope > h2"), p = pane.getBoundingClientRect(), r = el.getBoundingClientRect();
    const k = p.height / pane.offsetHeight || 1;            // screen px per pane px, under a UI scale
    const top = head ? head.getBoundingClientRect().bottom : p.top, bottom = p.top + (pane.clientTop + pane.clientHeight) * k;
    if (r.top < top) pane.scrollTop -= (top - r.top + 4) / k;
    else if (r.bottom > bottom) pane.scrollTop += Math.min(r.bottom - bottom, r.top - top - 4) / k;
  }

  function msg(t, bad, busy = false) {
    const el = $("etMsg");
    if (el) { KElapsed.show(el, esc(t), busy); el.classList.toggle("et-bad-msg", !!bad); }
  }

  // Assigns .onclick, so a stray second call replaces instead of stacking.
  function wireTools() {
    const sa = $("etScopeAll");
    if (sa) sa.onclick = () => setKernel(null);
    const so = $("etScopeOnly");
    if (so) so.onclick = () => setKernel(CUR_K);
    const tb = $("hsTlBuilds");
    if (tb) tb.onchange = () => { TL_BUILDS = !!tb.checked; render(); };
    const ts = $("hsTlStars");
    if (ts) ts.onchange = () => { TL_STARS = !!ts.checked; render(); };
    const ra = $("hsRunsAll");
    // Scoping reads the newest window: a paged-back window could hold none of its runs.
    if (ra) ra.onclick = () => { RUNS_ALL = !RUNS_ALL; if (!RUNS_ALL) runsNewest(); render(); };
    const rn = $("hsRunsNewer"), ro = $("hsRunsOlder");
    if (rn) rn.onclick = () => pageRuns(-1);
    if (ro) ro.onclick = () => pageRuns(1);
    ["hsActActor", "hsActKind", "hsActSince"].forEach((id) => {
      const el = $(id);
      if (el) el.onchange = () => {
        ACT = { actor: $("hsActActor").value, kind: $("hsActKind").value,
                since: +($("hsActSince").value) || 0 };
        render();
      };
    });
  }

  async function act(el) {
    const kind = el.dataset.act;
    if (kind === "select") {
      msg("checking out…", false, true);
      const err = await refreshTree(el.dataset.id);
      msg(err ? "checkout failed: " + err.message
              : "checked out — the next experiment branches from here",
          !!err);
      return;
    }
    if (kind === "look") {
      if (!(window.KSubject &&
            KSubject.navigate({ file: el.dataset.name + ".json", look: el.dataset.vid })))
        msg("could not open " + el.dataset.vid, true);
      return;
    }
    if (kind === "pair") {
      const A = window.AppLive;          // B's label: the state's sN
      const label = A && A.stateName ? A.stateName(el.dataset.vid) : null;
      if (!compareWithWorking(el.dataset.name, el.dataset.vid, window, label))
        msg("could not compare with " + el.dataset.vid, true);
      return;
    }
    if (kind === "preview") {
      if (window.KVPreview && window.AppLive && AppLive.preview)
        AppLive.preview(el.dataset.vid);
      else msg("the preview is not on this page", true);
      return;
    }
    if (kind === "pin-ref") {
      // the pin's answer is said here, where it was pressed, as well as in the reference popover
      const vid = el.dataset.vid;
      if (window.RefCompare && RefCompare.pinById)
        Promise.resolve(RefCompare.pinById(vid)).then((r) => {
          if (r && r.ok) msg("pinned " + vshort(vid) + " as this kernel's reference");
          else if (r) msg("not pinned: " + (r.error || "the serve gave no reason"), true);
        });
      else msg("cannot pin reference on this page", true);
      return;
    }
    if (kind === "open") {
      if (!(window.KSubject &&
            KSubject.navigate({ file: el.dataset.name + ".json" })))
        msg("could not navigate to " + el.dataset.name, true);
      return;
    }
  }

  function toggle(id) {
    const open = openSet();
    if (open.has(id)) open.delete(id);
    else {
      // FIFO cap: an expanded row is a second <tr> and a JSON dump.
      while (open.size >= MAX_OPEN) open.delete(open.values().next().value);
      open.add(id);
    }
    render();
  }

  // A fixed set of listeners on containers that outlive every row and view switch: the click and key delegates, the
  // subject bus, the settled-dispatch re-read (E1-11), and the reveal of a stale pane.
  body.addEventListener("click", (e) => {
    const a = e.target.closest("button.et-act");
    if (a) { act(a); return; }
    if (e.target.closest("button") || e.target.closest("a")) return;
    const row = e.target.closest(".et-row");
    if (row) toggle(row.dataset.id);
  });
  LISTENERS++;
  body.addEventListener("keydown", (e) => {
    if (e.key !== "Enter" && e.key !== " ") return;
    const row = e.target.closest(".et-row");
    if (row && !e.target.closest("button, a")) {
      e.preventDefault();
      toggle(row.dataset.id);
    }
  });
  LISTENERS++;
  document.addEventListener("kscope:subject", (e) => {
    const d = e && e.detail;
    const v = d && d.version ? String(d.version) : null;
    if (v !== SUBJ_VERSION) {
      SUBJ_VERSION = v;
      RUNS_ALL = false;   // the widening was for the previous subject
      const read = runsNewest(paneHidden());   // and so was any paging
      if (RUNS_FETCHED && v && VIEW === "runs" && !read) { if (paneHidden()) staleView(); else refreshRuns(); }
      if (VIEW === "runs") render();   // the runs scope follows the subject
    }
    const k = _s(String(d && d.file ? d.file : "").replace(/\.json$/, ""), 200);
    if (k !== CUR_K) {
      CUR_K = k;
      if (KERNEL) setKernel(k); else render();
    }
  });
  LISTENERS++;
  // Only a view the reader has loaded re-reads, so a never-opened pane never POSTs, and a hidden one when it shows.
  // News of a write, the page's own (its dispatch settling) or an agent's (agentactivity.js).
  function news() {
    if (!LOADED[VIEW]) return;
    if (autoT) clearTimeout(autoT);
    autoT = null;
    if (paneHidden()) { staleView(); return; }
    autoT = setTimeout(() => {
      autoT = null;
      if (!LOADED[VIEW]) return;
      if (paneHidden()) staleView(); else refresh();
    }, 400);
  }
  document.addEventListener("kscope:dispatch-settled", news);
  LISTENERS++;
  // The reveal reads after the task that showed it, so a view picked in that task (project.js's jump to runs) is
  // the one read.
  document.addEventListener("kscope:panes-applied", () => {
    if (STALE && !paneHidden()) queueMicrotask(() => { if (STALE && !paneHidden()) refresh(); });
  });
  LISTENERS++;

  VIEW = viewLoad();
  KSettings.on("history.view", (v) => setView(v));   // (no-op when already current)
  render();
  // Lazy: a hidden-by-default pane must not POST on every page load. refresh marks LOADED before it awaits.
  Panes.onFirstReveal($("historyPane"), () => { if (!LOADED[VIEW]) refresh(); });

  window.HistoryPane = Object.assign(API, {
    refresh, refreshTree, refreshRuns, ingest, render, news,
    setView, view: () => VIEW,
    setKernel, kernel: () => KERNEL,
    nodes: () => NODES,
    runs: () => RUNS,
    stats: () => ({
      view: VIEW,
      kernel: KERNEL,
      current: CUR_K,
      nodes: NODES.length,
      scopedNodes: scopedNodes().length,
      runRecords: RUNS ? RUNS.length : 0,
      activityRecords: activityRows().length,
      rows: body.querySelectorAll("tr.et-row").length,
      domRows: body.querySelectorAll("tr").length,
      open: openSet().size,
      openTotal: VIEWS.reduce((a, v) => a + OPEN[v].size, 0),
      listeners: LISTENERS,
      storeId: STORE_ID,
      runsFetched: RUNS_FETCHED,
      maxNodes: MAX_NODES, maxRows: MAX_ROWS, maxOpen: MAX_OPEN,
    }),
  });
})();
