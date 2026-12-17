"use strict";
// Pipeline model capability probe, request construction, reply shape validation, and memoized POST /api/sass_pipe cache.
(function () {
  if (typeof window === "undefined" || typeof document === "undefined") return;
  const { CF_FILE, CF_HIT, CF_ANYWAY, BANK_ROW, BANK_READ, memOk } = window.SassPipeModel;

  const SCHEMA = "kernelscope/sass_pipe@1";
  const RETRY_MS = 10000;
  const MEMO = new Map();
  const MEMO_CAP = 6;
  // A 20k-row answer is ~8 MB of JSON; the newest is always kept.
  const MEMO_ROWS = 60000;
  const HEADS = new Map();
  const HEADS_CAP = 6;
  const BODYK = new WeakMap();

  let ON, LISTING, memWanted, hidesWanted, schedulePaint, apply;
  let CAPS;
  let GEN = 0, KEYC = { flow: null, insns: null, arch: null, gen: -1, mem: null, hides: false, key: null, body: null };
  let POSTS = 0;
  let LAW = null, LAW_SEQ = -1, ASK_SEQ = 0;
  let idleQ = false;

  /**
   * Binds shared SassPipe state and callbacks into the API/cache module.
   * @param {Object} h Shared state snapshot and orchestrator callbacks.
   * @returns {void}
   */
  function bind(h) {
    ({ ON, LISTING, memWanted, hidesWanted, schedulePaint, apply } = h);
  }

  // ------------------------------------------------ the serve's capability
  // /api/status `sass_pipe`: {available, laws, schema}. undefined = not asked.
  /**
   * Probes `/api/status` once for `sass_pipe` capability and caches the descriptor.
   * @returns {Object|null|undefined}
   */
  function caps() {
    if (CAPS !== undefined) return CAPS;
    CAPS = null;
    const probe = window.Panes && Panes.probeStatus ? Panes.probeStatus() : null;
    Promise.resolve(probe).then((st) => {
      const sp = st && st.sass_pipe;
      CAPS = sp && typeof sp === "object" ? sp
        : { available: !!st ? false : null, laws: [],
            why: st ? "this serve has no pipeline model" : "the serve's status is unknown" };
    }, () => { CAPS = { available: null, laws: [], why: "the serve's status did not answer" }; })
      .then(() => { if (!ON) apply(); if (ON) { scheduleFetch(); schedulePaint(); } });
    return CAPS;
  }

  const canon = (a) => {
    const m = /^sm_?(\d+[a-z]?)$/.exec(String(a == null ? "" : a).trim().toLowerCase());
    return m ? "sm_" + m[1] : null;
  };
  function arch() {
    try { return canon(window.AppLive && AppLive.arch ? AppLive.arch() : null); }
    catch (e) { return null; }
  }
  function funcName() {
    try { return typeof FUNC === "string" ? FUNC : null; } catch (e) { return null; }   // app.js global
  }

  function hashStr(str) {
    // two 32-bit hashes (FNV-1a, djb2) and the length: a 64-bit digest
    let a = 0x811c9dc5, b = 5381;
    for (let i = 0; i < str.length; i++) {
      const c = str.charCodeAt(i);
      a = Math.imul(a ^ c, 0x01000193);
      b = (Math.imul(b, 33) + c) | 0;
    }
    return (a >>> 0).toString(16).padStart(8, "0") + (b >>> 0).toString(16).padStart(8, "0") + ":" + str.length;
  }

  // The one rule for the law. A key names the law /api/status reports, read from the page's
  // one status probe, so the view and the bank column (which asks through demand) file an answer under the same key
  // whichever of them asks first, and an answer stays filed under the key it was asked under, never moved. LAW is the
  // law the newest request's answer names: it only moves with an answer to a request sent after the one that set it
  // (LAW_SEQ), so a late answer never moves it by itself. A late answer under another law asks its listing once more,
  // since that law may be older or newer, and the new answer decides. A kept answer under another law than LAW is
  // stale: every read (entry, peek, peekHead) treats it as not there, and an ask replaces it.
  function law() {
    if (CAPS && typeof CAPS.law_sha === "string") return CAPS.law_sha;
    const st = window.PanesBase && PanesBase.statusSync ? PanesBase.statusSync() : undefined;
    const sp = st && st.sass_pipe;
    return sp && typeof sp.law_sha === "string" ? sp.law_sha : "";
  }
  const stale = (e) => !!(e && e.st === "ok" && LAW && e.res && typeof e.res.law_sha === "string" &&
                          e.res.law_sha && e.res.law_sha !== LAW);
  // The one read of a kept answer, for the view and the bank column alike: a stale one reads as not there.
  const fresh = (e) => (e && !stale(e) ? e : null);
  const lawKey = (lw, digest) => "law:" + lw + "|" + digest;

  function listingKey() {
    const c = current();
    if (!c) return null;
    const a = arch(), mem = memWanted(), hides = hidesWanted(), lw = law();
    // on a long function the request is the selection's whole blocks, so another selection is another request
    const sec = window.SassSection ? SassSection.state() : null, at = sec ? String(sec.range) : "";
    const most = window.PanesBase?.statusSync?.()?.long_function_rows || 0;
    const over = !!(most > 0 && Array.isArray(c.flow.rw) && c.flow.rw.length > most);
    if (KEYC.over === over && KEYC.flow === c.flow && KEYC.insns === c.insns && KEYC.arch === a && KEYC.gen === GEN &&
        KEYC.mem === mem && KEYC.hides === hides && KEYC.law === lw && KEYC.at === at) return KEYC.key;
    const body = requestOf(c.flow, c.insns, a, sec);
    const key = body ? lawKey(lw, hashStr(JSON.stringify(body))) : "noflow:" + GEN;
    KEYC = { over, flow: c.flow, insns: c.insns, arch: a, gen: GEN, mem, hides, law: lw, at, key, body };
    return key;
  }

  /**
   * Builds the `/api/sass_pipe` request payload for a listing flow and instruction array, or `{refused}` / `null`.
   * @param {Object} flow Control-flow graph and register metadata (`{rw, regs, blocks, edges}`).
   * @param {Array<Object>} insns Instruction rows.
   * @param {string|null} a Canonical SM architecture string.
   * @param {Object|null=} sec Optional SASS pane section descriptor for long functions.
   * @param {string=} fn The function the rows belong to, the request's `function` (default: the selected one).
   * @returns {Object|null}
   */
  function requestOf(flow, insns, a, sec, fn = funcName()) {
    const error = window.Boundary?.cudaOnlyReason?.(a);
    if (error) return { refused: { code: "cuda_only_arch", final: true, error } };
    if (!Array.isArray(flow.rw) || !Array.isArray(flow.regs) ||
        !Array.isArray(flow.blocks) || !flow.blocks.length) return null;
    const st = window.PanesBase && PanesBase.statusSync ? PanesBase.statusSync() : null;
    const most = st && Number.isInteger(st.long_function_rows) ? st.long_function_rows : 0;
    const ref = window.AppLive && AppLive.storedListing ? AppLive.storedListing(flow, insns) : null;
    let section = null;
    if (most && flow.rw.length > most) {
      const refused = (subject, rows, hint) => ({ refused: { code: "needs_section", final: true, hint,
        error: SassSection.needsSection(subject, rows, most, "the pipeline model") } });
      if (!sec) return refused("this listing", flow.rw.length, "the bank column reads the whole function");
      // a section is read by name, so only from the build the serve holds (app_sass.js storedListing)
      if (!ref) return refused("this listing", flow.rw.length, "select the rows to model in the SASS pane of " +
                               "the loaded build's own listing");
      section = sec.range && SassSection.wholeBlocks(flow.blocks, sec.range);
      if (!section) return refused("this listing", flow.rw.length, "select the rows to model in the SASS pane");
      if (section[1] - section[0] > most)
        return refused("this section", section[1] - section[0], "select fewer rows to model in the SASS pane");
    }
    let body;
    if (ref) body = Object.assign({ format: "json" }, ref, section ? { section } : {});
    else {
      const n = flow.rw.length;
      const ic = new Array(n).fill(null), sass = new Array(n).fill(null);
      for (const ins of insns || []) {
        const i = ins && ins.idx;
        if (!Number.isInteger(i) || i < 0 || i >= n) continue;
        if (typeof ins.ic === "string") ic[i] = ins.ic;
        if (typeof ins.sass === "string") sass[i] = ins.sass.slice(0, 512);
      }
      body = { arch: a, function: fn, ic, sass, rw: flow.rw, regs: flow.regs, blocks: flow.blocks,
               edges: Array.isArray(flow.edges) ? flow.edges : [] };
    }
    body.mem_cycles = memWanted();
    if (hidesWanted()) body.bank_stall_hides = true;
    return body;
  }

  const PER_ROW = ["t", "u", "busy", "lat", "latx", "rrel", "dom", "src", "pg", "pgn", "stall", "y",
                   "wb", "rb", "wait", "reuse", "bind", "flags", "conf", "bcy", "opc", "occ"];
  // bcy: the serve's bank cycles of each row, null where unknown (pipecells.py); another cell would be drawn as a cost
  const bcyError = (r, what) => (r.bcy.every((v) => v === null || (typeof v === "number" && isFinite(v))) ? null
    : `${what} bcy holds a cell that is neither cycles nor unknown`);

  /**
   * Validates the shape of a full `/api/sass_pipe` reply against `n` instruction rows.
   * @param {Object} r Reply JSON object.
   * @param {number} n Expected row count.
   * @returns {string|null} Human-readable mismatch reason, or null when valid.
   */
  function shapeError(r, n) {
    if (!r || r.schema !== SCHEMA) return "not a " + SCHEMA + " reply";
    if (r.n !== n) return `the reply has ${r.n} rows, the listing ${n}`;
    for (const k of PER_ROW)
      if (!Array.isArray(r[k]) || r[k].length !== n) return `the reply's ${k} has the wrong length`;
    for (const k of ["u2", "rule", "cls", "cstat", "sub", "pp", "bst", "half"])
      if (r[k] != null && (!Array.isArray(r[k]) || r[k].length !== n)) return `the reply's ${k} has the wrong length`;
    for (const k of ["grdy", "gwr", "gst", "gdn", "lst", "xst", "ust", "pdat", "pgrd", "lf", "fst", "bw", "br", "wus", "uus"])
      if (r[k] != null && (!Array.isArray(r[k]) || r[k].length !== n)) return `the reply's ${k} has the wrong length`;
    if (Array.isArray(r.rd)) for (const k of ["rdy", "rdw", "rds", "rdn", "rdc", "rdcs", "rdcn", "rdcx", "rdcp", "rdcpn"])
      if (r[k] != null && (!Array.isArray(r[k]) || r[k].length !== r.rd.length)) return `the reply's ${k} does not match its reads`;
    if (Array.isArray(r.rdcs) && !r.rdcs.every((x) => x === -1 || (Array.isArray(r.contract_sources) && x >= 0 &&
        x < r.contract_sources.length))) return "the reply's rdcs names no contract source";
    for (const k of ["wat", "rat"])
      if (!Array.isArray(r[k]) || r[k].length !== n + 1) return `the reply's ${k} has the wrong length`;
    if (!Array.isArray(r.units) || !Array.isArray(r.opcodes) || !Array.isArray(r.regs) ||
        !Array.isArray(r.wr) || !Array.isArray(r.rd)) return "the reply is incomplete";
    if (Array.isArray(r.half))
      for (let i = 0; i < n; i++)
        if (!(r.half[i] === 0 || (r.half[i] === 1 && r.busy[i] === 2))) return `the reply's half[${i}] is not a 2-cycle row's pair`;
    for (let i = 0; i < n; i++)
      if (!(r.occ[i] === 0 || (Number.isInteger(r.occ[i]) && r.occ[i] >= 2 && r.occ[i] === r.busy[i])) ||
          (Array.isArray(r.half) && (r.half[i] === 1) !== (r.occ[i] === 2)))
        return `the reply's occ[${i}] is not the row's busy`;
    if (Array.isArray(r.bst))
      for (let i = 0; i < n; i++)
        if (!(r.bst[i] === -1 || (Number.isInteger(r.bst[i]) && Array.isArray(r.statuses) && r.bst[i] >= 0 &&
            r.bst[i] < r.statuses.length))) return `the reply's bst[${i}] names no status`;
    const bad = bankShapeError(r, n) || bcyError(r, "the reply's");
    if (bad) return bad;
    for (let i = 0; i < n; i++) {
      if (!Number.isInteger(r.t[i])) return `the reply's t[${i}] is not a cycle`;
      if (r.u[i] !== -1 && !(r.u[i] >= 0 && r.u[i] < r.units.length)) return `the reply's u[${i}] names no unit`;
      if (r.pp != null && (!Array.isArray(r.pp) || !Array.isArray(r.pipes) ||
          (r.pp[i] !== -1 && !(r.pp[i] >= 0 && r.pp[i] < r.pipes.length)))) return `the reply's pp[${i}] names no pipe`;
      if (r.opc[i] !== -1 && !(r.opc[i] >= 0 && r.opc[i] < r.opcodes.length)) return `the reply's opc[${i}] names no opcode`;
    }
    const b = r.bank;
    if (b != null) {
      if (!Number.isInteger(b.banks) || b.banks < 1 || !Array.isArray(b.at) || b.at.length !== n + 1 ||
          !Array.isArray(b.ops) || b.ops.length !== 3 * b.at[n]) return "the reply's bank reads do not match its rows";
    }
    return null;
  }

  // A malformed bank field would colour or place another row's numbers, so it fails closed.
  function bankShapeError(r, n) {
    const has = BANK_ROW.concat(BANK_READ).filter((k) => r[k] != null);
    // The model always sends the whole column; a part would draw blanks as if no row had a bank read.
    if (!has.length && r.bank == null) return null;
    if (has.length !== BANK_ROW.length + BANK_READ.length) return "the reply's bank column is incomplete";
    for (const k of BANK_ROW) if (!Array.isArray(r[k]) || r[k].length !== n) return `the reply's ${k} has the wrong length`;
    for (const k of BANK_READ) if (!Array.isArray(r[k]) || r[k].length !== r.rd.length) return `the reply's ${k} does not match its reads`;
    if (!Array.isArray(r.bank_classes) || !Array.isArray(r.bank_why)) return "the reply's bank tables are missing";
    const idx = (v, t) => v === -1 || (Number.isInteger(v) && v >= 0 && v < t.length);
    const cnt = (v) => v === -1 || (Number.isInteger(v) && v >= 0);
    for (let i = 0; i < n; i++) {
      if (!["be", "bo", "be0", "bo0", "bfe", "bfo"].every((k) => cnt(r[k][i]))) return `the reply's bank counts of row ${i} are not counts`;
      if (!idx(r.bce[i], r.bank_classes) || !idx(r.bco[i], r.bank_classes) || !idx(r.bcl[i], r.bank_classes))
        return `the reply's bank class of row ${i} names no class`;
      if (!idx(r.bwe[i], r.bank_why) || !idx(r.bwo[i], r.bank_why)) return `the reply's bank reason of row ${i} names none`;
      if (!(r.bpv[i] === -1 || (Number.isInteger(r.bpv[i]) && r.bpv[i] >= 0 && r.bpv[i] < n)))
        return `the reply's bpv[${i}] names no row`;
    }
    for (let k = 0; k < r.rd.length; k++) {
      const f = r.cfs[k], a = r.cfc[k], b = r.cfn[k];
      if (!(f === 0 || f === CF_FILE || f === CF_HIT || f === CF_ANYWAY)) return `the reply's cfs[${k}] is ${f}`;
      if (!Number.isInteger(a) || !Number.isInteger(b)) return `the reply's fill of read ${k} is not a cycle`;
      if ((f === CF_FILE || f === CF_ANYWAY) && !(a >= 0 && a <= b)) return `the reply's read ${k} is needed before it is collected`;
      if (f === CF_HIT && !(b >= 0 && a === -1)) return `the reply's reuse hit ${k} is not a need cycle alone`;
    }
    return null;
  }

  /**
   * Validates the shape of a head-only `/api/sass_pipe` reply for `n` listing rows.
   * @param {Object} r Reply JSON object.
   * @param {number} n Total listing row count.
   * @returns {string|null} Human-readable mismatch reason, or null when valid.
   */
  function headShapeError(r, n) {
    if (!r || r.schema !== SCHEMA || r.head !== true) return "not a " + SCHEMA + " head reply";
    if (r.of !== n || !Number.isInteger(r.n) || r.n < 1 || r.n > n) return `the head answers ${r.n} of ${r.of} rows, the listing has ${n}`;
    if (!Array.isArray(r.opc) || r.opc.length !== r.n || !Array.isArray(r.opcodes)) return "the head's opcodes have the wrong length";
    if (!Array.isArray(r.rat) || r.rat.length !== r.n + 1 || !Array.isArray(r.rd) || r.rd.length !== r.rat[r.n] ||
        !Array.isArray(r.regs)) return "the head's reads do not match its rows";
    if (!Array.isArray(r.bcy) || r.bcy.length !== r.n) return "the head's bcy has the wrong length";
    return bankShapeError(r, r.n) || bcyError(r, "the head's");
  }

  async function post(body) {
    POSTS++;
    // A listing over the serve's request limit (10.5 MB on a 108k-row megakernel) is refused here, at once
    // (PanesBase.overCap). The text is serialized once and sent as it is.
    const text = JSON.stringify(body);
    const big = window.PanesBase && PanesBase.overCap ? await PanesBase.overCap(text) : null;
    if (big)
      return { ok: false, code: "too_large", error: big + ", so the pipeline view cannot model it whole",
               hint: "an agent can model it by name, a window of rows at a time: MCP sass_pipe " +
                     "{name, function, format: \"text\", rows: [lo, hi]}" };
    const json = await Panes.op("sass_pipe", {}, { body: text });
    if (json.ok !== true)       // a refusal, or the transport's (stage "unreachable" or "malformed")
      return { ok: false, code: json.code || null, error: json.error || "the serve refused the listing",
               hint: json.hint || null,
               // the serve killed the model at its hard timeout, or the listing is too long: asking again fails again
               final: (json.stage === "timeout" && json.killed === true) || json.code === "needs_section" };
    // A listing sent by name is the stored build's, which the serve proved by its generation, so its rows are the
    // reply's own count.
    const n = body.ic ? body.ic.length : body.head ? json.of : json.n;
    const bad = body.head ? headShapeError(json, n) : shapeError(json, n);
    return bad ? { ok: false, code: "bad_reply", error: bad } : json;
  }

  function ask() {
    const key = listingKey();
    if (key == null) return null;
    return askKey(key, KEYC.key === key ? KEYC.body : null);
  }
  const rowsOf = (M) => { let s = 0; for (const e of M.values()) s += e.res && e.res.n > 0 ? e.res.n : 0; return s; };
  function trim(M, cap, rows) {
    while (M.size > cap || (M.size > 1 && rows && rowsOf(M) > rows)) M.delete(M.keys().next().value);
  }
  function askKey(key, body, M) {
    M = M || MEMO;
    const old = M.get(key);
    if (old && !(old.st === "err" && !(old.err && old.err.final) && performance.now() - old.at > RETRY_MS) &&
        !stale(old)) {
      M.delete(key); M.set(key, old);
      return old;
    }
    const e = { key, st: "wait", res: null, err: null, at: performance.now(), req: null, m: null, seq: ASK_SEQ++ };
    M.set(key, e);
    trim(M, M === HEADS ? HEADS_CAP : MEMO_CAP, 0);
    if (!body || body.refused) {
      e.st = "err";
      e.err = body ? body.refused : { code: "no_flow", error: "this listing has no flow data (rw, regs, blocks) to model" };
      return e;
    }
    e.req = body;
    post(body).then((r) => {
      // The answer lands in the listing it was asked for, whatever is on screen now.
      if (M.get(key) !== e) return;
      e.at = performance.now();
      if (r && r.ok) { e.st = "ok"; e.res = r; }
      else { e.st = "err"; e.err = r; console.warn("[sasspipe]", r && r.code, r && r.error); }
      if (r && r.ok && typeof r.law_sha === "string" && r.law_sha) {
        if (e.seq > LAW_SEQ) {
          // a newer answer that repeats the law moves LAW_SEQ too
          const moved = LAW != null && r.law_sha !== LAW;
          LAW = r.law_sha; LAW_SEQ = e.seq;
          if (moved && ON) scheduleFetch();        // the answers kept under the old law are asked again
        } else if (r.law_sha !== LAW && !e.recheck) {
          // An older request's answer under another law names a law older or newer than LAW, which the order of
          // the requests cannot tell apart: ask the same listing once more, and that answer
          // decides.
          const again = askKey(key, body, M);
          if (again !== e) again.recheck = true;
        }
      }
      if (M === MEMO) trim(MEMO, MEMO_CAP, MEMO_ROWS);
      if (ON && M === MEMO) schedulePaint();
      document.dispatchEvent(new CustomEvent("kscope:sass-pipe", { detail: { key: e.key, head: M === HEADS } }));
    });
    return e;
  }

  function bodyKey(flow, insns, a = arch(), fn = funcName()) {
    if (!flow) return null;
    const mem = memWanted(), hides = hidesWanted(), lw = law();
    const c = BODYK.get(flow), most = window.PanesBase?.statusSync?.()?.long_function_rows || 0;
    const over = !!(most > 0 && Array.isArray(flow.rw) && flow.rw.length > most);
    if (c && c.over === over && c.insns === insns && c.arch === a && c.fn === fn && c.mem === mem && c.hides === hides &&
        c.law === lw) return c.bk;
    const body = requestOf(flow, insns, a, null, fn);
    const bk = body ? { body, key: lawKey(lw, hashStr(JSON.stringify(body))) } : null;
    BODYK.set(flow, { over, insns, arch: a, fn, mem, hides, law: lw, bk });
    return bk;
  }

  /**
   * Requests or returns the cached pipeline model entry for `flow` and `insns`.
   * @param {Object} flow Control-flow graph and register metadata.
   * @param {Array<Object>} insns Instruction rows.
   * @param {Object=} options Timeline selection, warp count and detached listing identity.
   * @returns {Object}
   */
  function demand(flow, insns, options = {}) {
    // Columns always ask for the whole function. The timeline follows the panel's
    // selection and generation, even when the panel itself is closed.
    const live = options.timeline && current()?.flow === flow && listingKey() != null;
    const bk = live ? KEYC : bodyKey(flow, insns, options.arch, options.fn);
    if (!bk) return { st: "err", res: null, err: { code: "no_flow", error: "this listing has no flow data (rw, regs, blocks) to model" } };
    if (options.warps > 1 && bk.body && !bk.body.refused)
      return askKey(bk.key + "|warps" + options.warps, { ...bk.body, warps: options.warps });
    return askKey(bk.key, bk.body);
  }

  /**
   * Returns a fresh cached pipeline model entry for `flow` and `insns`, or null if absent/stale.
   * @param {Object} flow Control-flow graph and register metadata.
   * @param {Array<Object>} insns Instruction rows.
   * @returns {Object|null}
   */
  function peek(flow, insns) {
    const bk = bodyKey(flow, insns);
    return bk ? fresh(MEMO.get(bk.key)) : null;
  }
  const headKey = (bk, rows) => bk.key + "|head" + rows;

  /**
   * Requests or returns the cached head-only pipeline model entry for the first `rows` instructions.
   * @param {Object} flow Control-flow graph and register metadata.
   * @param {Array<Object>} insns Instruction rows.
   * @param {number} rows Number of leading rows requested.
   * @returns {Object}
   */
  function demandHead(flow, insns, rows) {
    const bk = bodyKey(flow, insns);
    if (!bk) return { st: "err", res: null, err: { code: "no_flow", error: "this listing has no flow data (rw, regs, blocks) to model" } };
    return askKey(headKey(bk, rows), Object.assign({}, bk.body, { head: rows }), HEADS);
  }

  /**
   * Returns a fresh cached head-only pipeline model entry, or null if absent/stale.
   * @param {Object} flow Control-flow graph and register metadata.
   * @param {Array<Object>} insns Instruction rows.
   * @param {number} rows Number of leading rows requested.
   * @returns {Object|null}
   */
  function peekHead(flow, insns, rows) {
    const bk = bodyKey(flow, insns);
    return bk ? fresh(HEADS.get(headKey(bk, rows))) : null;
  }

  /**
   * Keeps a build reply's answer for `flow` and `insns` (app_sass.js takeSassSeed) as the answer to the request this
   * page would send: the head of `rows` rows when `rows` is given, else the whole answer. Only an answer of the
   * request's shape under the law in force, and only where nothing is kept for that request yet.
   * @param {Object} flow Control-flow graph and register metadata.
   * @param {Array<Object>} insns Instruction rows.
   * @param {Object} r The serve's `/api/sass_pipe` reply.
   * @param {number=} rows The head's row count, or undefined for the whole answer.
   * @returns {boolean}
   */
  function seed(flow, insns, r, rows) {
    const bk = bodyKey(flow, insns);
    if (!bk || !bk.body || bk.body.refused || !r || r.ok !== true) return false;
    const n = flow.rw.length;
    if ((rows ? headShapeError(r, n) : shapeError(r, n)) ||
        (LAW && typeof r.law_sha === "string" && r.law_sha && r.law_sha !== LAW)) return false;
    const M = rows ? HEADS : MEMO, key = rows ? headKey(bk, rows) : bk.key;
    if (M.has(key)) return false;
    const e = { key, st: "ok", res: r, err: null, at: performance.now(), m: null, seq: ASK_SEQ++,
                req: rows ? Object.assign({}, bk.body, { head: rows }) : bk.body };
    M.set(key, e);
    trim(M, M === HEADS ? HEADS_CAP : MEMO_CAP, M === MEMO ? MEMO_ROWS : 0);
    if (typeof r.law_sha === "string" && r.law_sha && LAW == null) { LAW = r.law_sha; LAW_SEQ = e.seq; }
    return true;
  }

  function current() {
    const c = window.SassFlow && SassFlow.current ? SassFlow.current() : null;
    return c && c.flow ? c : null;
  }
  function entry() {
    const key = listingKey();
    return key != null ? fresh(MEMO.get(key)) : null;
  }

  function scheduleFetch() {
    if (idleQ || !ON) return;
    idleQ = true;
    const run = () => {
      idleQ = false;
      if (!ON) return;
      const c = current();
      if (!c) { schedulePaint(); return; }
      const cp = caps();
      if (cp === null) return;
      if (cp && cp.available === false) { schedulePaint(); return; }
      // The open view asks for every listing at once, because it draws the first instruction before any row is
      // chosen, but only while its SASS pane is on screen: a hidden pane, or another pane
      // maximised, asks when it shows again. The bank column (on by default) asks the
      // same whole-listing answer under the same key (law()), so the two share one ask.
      const asking = () => { if (ON) { ask(); schedulePaint(); } };
      const pane = document.getElementById("sassPane");
      if (window.Panes && Panes.paintWhenShown && pane) Panes.paintWhenShown("sasspipe-ask", pane, asking);
      else asking();
    };
    if (typeof requestIdleCallback === "function") requestIdleCallback(run, { timeout: 2000 });
    else setTimeout(run, 200);
  }

  // On a long function the selection is the section modelled (sasssection.js), so a new one is asked for.
  document.addEventListener("kscope:sass-pick", () => {
    if (ON && window.SassSection && SassSection.state()) { scheduleFetch(); schedulePaint(); }
  });

  window.SassPipeApi = {
    bind, caps, arch, funcName, law, listingKey, requestOf, shapeError, headShapeError,
    demand, peek, demandHead, peekHead, seed, current, entry, scheduleFetch,
    sectionAsked: () => (listingKey() != null && KEYC.body && KEYC.body.section) || null,
    bumpGen: () => { GEN++; },
    getCaps: () => CAPS,
    getPosts: () => POSTS,
    get memOk() { return memOk; },
  };
})();
