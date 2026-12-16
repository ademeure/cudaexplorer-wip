"use strict";
// Live edit's conflict recovery: the document base and its shas, a three-way
// line merge, and the conflict banner's actions (liveedit.js assembles the parts).
globalThis.LiveParts = globalThis.LiveParts || {};
LiveParts.merge = function (S, T) {
  const { $, computeDirty, esc } = T;

  // Conflict recovery: merge3 is a line diff3 where a region only one side changed
  // takes that side and a real overlap returns null. Never a guessed merge.
  function lcsPairs(a, b) {
    const n = a.length, m = b.length;
    // O(n*m) with row reuse: bounded by the 1 MiB file cap.
    const prev = new Array(m + 1).fill(0), cur = new Array(m + 1).fill(0);
    const dir = [];
    for (let i = 1; i <= n; i++) {
      const drow = new Uint8Array(m + 1);
      for (let j = 1; j <= m; j++) {
        if (a[i - 1] === b[j - 1]) { cur[j] = prev[j - 1] + 1; drow[j] = 1; }
        else if (prev[j] >= cur[j - 1]) { cur[j] = prev[j]; drow[j] = 2; }
        else { cur[j] = cur[j - 1]; drow[j] = 3; }
      }
      dir.push(drow);
      for (let j = 0; j <= m; j++) { prev[j] = cur[j]; cur[j] = 0; }
    }
    const pairs = [];
    let i = n, j = m;
    while (i > 0 && j > 0) {
      const d = dir[i - 1][j];
      if (d === 1) { pairs.push([i - 1, j - 1]); i--; j--; }
      else if (d === 2) i--;
      else j--;
    }
    return pairs.reverse();
  }
  function merge3Join(base, mine, theirs) {
    if (mine === theirs) return mine;
    if (base === mine) return theirs;
    if (base === theirs) return mine;
    const B = base.split("\n"), M = mine.split("\n"), Th = theirs.split("\n");
    const pm = lcsPairs(B, M), pt = lcsPairs(B, Th);
    const mMap = new Map(pm), tMap = new Map(pt);
    const out = [];
    let bi = 0, mi = 0, ti = 0;
    for (;;) {
      let nb = bi;
      while (nb < B.length && !(mMap.has(nb) && tMap.has(nb))) nb++;
      const nm = (nb < B.length) ? mMap.get(nb) : M.length;
      const nt = (nb < B.length) ? tMap.get(nb) : Th.length;
      if (nm < mi || nt < ti) return null;
      const bSeg = B.slice(bi, nb), mSeg = M.slice(mi, nm), tSeg = Th.slice(ti, nt);
      const eq = (x, y) => x.length === y.length && x.every((v, k) => v === y[k]);
      if (eq(mSeg, bSeg)) out.push(...tSeg);
      else if (eq(tSeg, bSeg) || eq(mSeg, tSeg)) out.push(...mSeg);
      else return null;
      if (nb >= B.length) break;
      out.push(B[nb]);
      bi = nb + 1; mi = nm + 1; ti = nt + 1;
    }
    return out.join("\n");
  }
  // A project-only extra is keyed by its path in every mode, so it never aliases
  // the single-file "" model ("keep mine" would save the main source into it).
  function rekeyDocBase(oldFile, newFile) {
    Object.keys(S.DOC.documentBase).forEach((k) => {
      if (k === oldFile || k.indexOf(oldFile + "::") === 0) {
        S.DOC.documentBase[newFile + k.slice(oldFile.length)] = S.DOC.documentBase[k];
        delete S.DOC.documentBase[k];
      }
    });
  }
  function adoptDocBase(posted, wb, owner, multi) {
    const skipped = new Set(Array.isArray(wb?.skipped) ? wb.skipped : []);
    for (const [rel, text] of Object.entries(posted))
      if (!skipped.has(rel)) owner.documentBase[owner.key(multi ? rel : "")] = text;
  }
  async function docBaseShas(posted, owner, multi, base) {
    const texts = Object.keys(posted).map(rel => [rel,
      owner.documentBase[owner.key(multi ? rel : "")] ?? base?.[multi ? rel : ""]]);
    const out = {};
    for (const [rel, text] of texts) if (text != null) out[rel] = await sha256Hex(text);
    return out;
  }
  // The server's _content_sha: WebCrypto in a secure context, else the pure-JS digest.
  async function sha256Hex(text) {
    const bytes = new TextEncoder().encode(text);
    const subtle = (typeof crypto !== "undefined" && crypto) ? crypto.subtle : null;
    if (subtle && subtle.digest) {
      try {
        const d = await subtle.digest("SHA-256", bytes);
        return Array.from(new Uint8Array(d),
                          (b) => b.toString(16).padStart(2, "0")).join("");
      } catch (e) { /* not usable here: fall through */ }
    }
    return sha256Fallback(bytes);
  }
  function sha256Fallback(bytes) {
    const K = new Uint32Array([
      0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
      0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
      0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
      0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
      0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
      0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
      0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
      0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
      0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
      0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
      0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2]);
    const H = new Uint32Array([
      0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
      0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]);
    const n = bytes.length;
    const padLen = ((n + 9 + 63) >> 6) << 6;
    const buf = new Uint8Array(padLen);
    buf.set(bytes); buf[n] = 0x80;
    const bits = n * 8;                    // < 2^53: the 1 MiB file cap
    buf[padLen - 1] = bits & 0xff;
    buf[padLen - 2] = (bits >>> 8) & 0xff;
    buf[padLen - 3] = (bits >>> 16) & 0xff;
    buf[padLen - 4] = (bits >>> 24) & 0xff;
    buf[padLen - 5] = Math.floor(bits / 0x100000000) & 0xff;
    const W = new Uint32Array(64);
    const rotr = (x, k) => (x >>> k) | (x << (32 - k));
    for (let off = 0; off < padLen; off += 64) {
      for (let i = 0; i < 16; i++)
        W[i] = (buf[off + 4 * i] << 24) | (buf[off + 4 * i + 1] << 16) |
               (buf[off + 4 * i + 2] << 8) | buf[off + 4 * i + 3];
      for (let i = 16; i < 64; i++) {
        const s0 = rotr(W[i - 15], 7) ^ rotr(W[i - 15], 18) ^ (W[i - 15] >>> 3);
        const s1 = rotr(W[i - 2], 17) ^ rotr(W[i - 2], 19) ^ (W[i - 2] >>> 10);
        W[i] = (W[i - 16] + s0 + W[i - 7] + s1) | 0;
      }
      let a = H[0], b = H[1], c = H[2], d = H[3],
          e = H[4], f = H[5], g = H[6], h = H[7];
      for (let i = 0; i < 64; i++) {
        const S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        const ch = (e & f) ^ (~e & g);
        const t1 = (h + S1 + ch + K[i] + W[i]) | 0;
        const S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        const mj = (a & b) ^ (a & c) ^ (b & c);
        const t2 = (S0 + mj) | 0;
        h = g; g = f; f = e; e = (d + t1) | 0;
        d = c; c = b; b = a; a = (t1 + t2) | 0;
      }
      H[0] = (H[0] + a) | 0; H[1] = (H[1] + b) | 0;
      H[2] = (H[2] + c) | 0; H[3] = (H[3] + d) | 0;
      H[4] = (H[4] + e) | 0; H[5] = (H[5] + f) | 0;
      H[6] = (H[6] + g) | 0; H[7] = (H[7] + h) | 0;
    }
    return Array.from(H, (x) => (x >>> 0).toString(16).padStart(8, "0")).join("");
  }
  const cfPost = async (op, req) => {
    const r = await (typeof BuildProfile !== "undefined" ? BuildProfile.fetch : fetch)("api/" + op, { method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req), cache: "no-store" });
    return r.json();
  };
  function conflictBase(rel) {
    if (S.DOC.extras[rel] != null) return S.DOC.extras[rel];   // project-only file: own base
    if (S.DOC.documentBase[S.DOC.baseKey(rel)] != null) return S.DOC.documentBase[S.DOC.baseKey(rel)];
    const art = window.AppLive && AppLive.artifact && AppLive.artifact();
    const row = art && art.data && (art.data.files || [])
      .find((f) => f && f.path === rel);
    return row ? row.orig_source : null;
  }
  async function conflictRecovery(rels) {
    try { await _conflictRecovery(rels); }
    catch (e) { console.log("CFREC ERROR", String(e && e.stack || e)); }
  }
  async function _conflictRecovery(rels) {
    const sub = (window.KSubject && KSubject.current && KSubject.current()) || {};
    const pid = (S.DOC.extraContext && S.DOC.extraContext.pid) || sub.project || null;
    if (!pid) return;
    // A kernel switch during the load must not pair that project's doc with the new models.
    const held = S.DOC, selection = held.selection;
    let p = null;
    try { p = await cfPost("project_load", { id: pid }); } catch (e) { return; }
    if (S.DOC !== held || S.DOC.look || S.DOC.selection !== selection) return;
    if (!p || !p.ok || !p.project) return;
    const doc = p.project;
    const ns = (typeof doc.updated_ns === "number") ? doc.updated_ns : null;
    const plan = [];             // {rel, merged} | {rel, mine, theirs}
    for (const rel of rels) {
      const mine = SrcView.textOf(S.DOC.baseKey(rel));
      const theirs = ((doc.files || {})[rel] || {}).content;
      const base = conflictBase(rel);
      if (mine == null || theirs == null)
        return renderConflictActions(null, rels, doc, ns, held, selection);  // manual only
      // No base: an explicit choice, never a guessed merge.
      const merged = (base != null) ? merge3Join(base, mine, theirs) : null;
      plan.push(merged != null ? { rel, mine, merged }
                               : { rel, mine, theirs, overlap: true });
    }
    renderConflictActions(plan, rels, doc, ns, held, selection);
  }
  // One action row at a time: every refused build re-runs the recovery.
  function clearConflictActions(el) {
    if (!el || !el.querySelectorAll) return;
    el.querySelectorAll(".ed-conflict-act").forEach((n) => n.remove());
  }
  function renderConflictActions(plan, rels, doc, ns, held, selection) {
    const st = $("edStatus");
    if (!st) return;
    clearConflictActions(st);
    const div = document.createElement("div");
    div.className = "ed-conflict-act";
    const clean = plan && plan.every((x) => !x.overlap);
    if (clean) {
      div.innerHTML = '<button type="button" id="edCfMerge" title="Apply both' +
        ' non-overlapping edits, save, and rebuild" data-tip="help">merge & rebuild</button>' +
        '<span class="lpinfo"> your edit and the newer document change do' +
        " not overlap</span>";
    } else {
      const who = plan ? plan.filter((x) => x.overlap).map((x) => x.rel)
                       : rels;
      div.innerHTML = '<span class="lpinfo">the edits overlap on ' +
        esc(who.join(", ")) + ": </span>" +
        '<button type="button" id="edCfMine" title="Overwrite the document\'s' +
        " newer version of these files with your editor text" +
        '" data-tip="help">keep mine</button> ' +
        '<button type="button" id="edCfTheirs" title="Replace your unsaved' +
        " edit with the document's text (undo brings it back)" +
        '" data-tip="help">take document</button>';
    }
    st.appendChild(div);
    // A click after a kernel switch must not save this pane's text into that project.
    const stale = () => S.DOC !== held || S.DOC.look || S.DOC.selection !== selection;
    // Local effects apply only once the doc took the save; a refused save leaves the pane as it was.
    const save = async (docMut, after) => {
      for (const x of (plan || [])) docMut(x);
      const req = { id: doc.id, project: doc };
      if (ns != null) req.expect_updated_ns = ns;
      let q = null;
      try { q = await cfPost("project_save", req); } catch (e) { q = null; }
      if (!q || !q.ok) {
        if (stale()) return false;
        T.setStatus('<span class="badge bad">still conflicted</span> ' +
          esc((q && q.error) || "no reply") + " — the document moved again;" +
          " the offer below is recomputed against it", "bad");
        conflictRecovery(rels);
        return false;
      }
      for (const x of (plan || [])) after(x);
      if (held.extraContext && typeof q.updated_ns === "number") held.extraContext.ns = q.updated_ns;
      try {
        document.dispatchEvent(new CustomEvent("kscope:project-built",
          { detail: { project: doc.id } }));
      } catch (e) { /* listener threw */ }
      return !stale();
    };
    const btn = (id, fn) => { const b = div.querySelector(id); if (b) b.onclick = fn; };
    btn("#edCfMerge", async () => {
      if (stale()) return;
      if (!(await save((x) => { doc.files[x.rel] = { content: x.merged }; },
                       (x) => {
        SrcView.writeIf(held.baseKey(x.rel), { text: x.mine }, x.merged);
        if (held.extras[x.rel] != null) held.extras[x.rel] = x.merged;
        else held.documentBase[held.baseKey(x.rel)] = x.merged;    // the doc holds it now
      }))) return;
      T.buildOwned({ why: "conflict merged" });
    });
    btn("#edCfMine", async () => {
      if (stale()) return;
      const mineOf = (x) => (x.mine != null ? x.mine : x.merged);
      if (!(await save((x) => { doc.files[x.rel] = { content: mineOf(x) }; },
                       (x) => {
        if (held.extras[x.rel] != null) held.extras[x.rel] = mineOf(x);
        else held.documentBase[held.baseKey(x.rel)] = mineOf(x);   // the doc holds it now
      }))) return;
      T.buildOwned({ why: "conflict kept mine" });
    });
    btn("#edCfTheirs", () => {
      if (stale()) return;
      for (const x of (plan || [])) {
        if (x.theirs == null) continue;
        SrcView.setTextFor(held.baseKey(x.rel), x.theirs);
        if (held.extras[x.rel] != null) held.extras[x.rel] = x.theirs;
        else held.documentBase[held.baseKey(x.rel)] = x.theirs;    // the pane shows the doc
      }
      computeDirty();
      T.setStatus('<span class="badge warn">document loaded</span> the ' +
        "current project text replaced your edit (undo restores it); " +
        "review and recompile", "warn");
    });
  }
  return { lcsPairs, merge3Join, rekeyDocBase, adoptDocBase, docBaseShas, sha256Hex, cfPost,
    conflictRecovery };
};
