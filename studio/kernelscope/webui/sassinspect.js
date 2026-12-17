"use strict";
// Exact instruction timings and pipeline assignments.
(function () {
  const cache = new Map(), evidence = new Map(), batches = new Map(), queue = [];
  let running = 0;
  const mnemonic = text => String(text || "").replace(/^\s*@!?U?P\w+\s+/, "").trim().split(/\s+/)[0].replace(/;$/, '');
  function request(url, body) {
    return new Promise((resolve, reject) => {
      queue.push(() => (typeof BuildProfile !== "undefined" && BuildProfile && BuildProfile.fetch ? BuildProfile.fetch : fetch)(url, { ...(body ? {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)} : {}),
        signal: AbortSignal.timeout(15000) }).then(r => {
          if (!r.ok) throw Error(`ISA viewer returned HTTP ${r.status}`);
          return r.json();
        }).then(resolve, reject));
      drain();
    });
  }
  function drain() {
    while (running < 3 && queue.length) {
      running++;
      queue.shift()().finally(() => { running--; drain(); });
    }
  }
  function decode(api, arch, hex) {
    const key = api + arch;
    if (!batches.has(key)) {
      batches.set(key, []);
      setTimeout(() => {
        const pending = batches.get(key); batches.delete(key);
        while (pending.length) {
          const group = pending.splice(0, 64);
          request(api + "decode_batch", {arch, hex: group.map(r => r.hex)}).then(d => {
            if (!d.ok || d.results?.length !== group.length) throw Error(d.error || "Incomplete ISA decode batch");
            group.forEach((r, i) => r.resolve(d.results[i]));
          }).catch(e => group.forEach(r => r.reject(e)));
        }
      }, 0);
    }
    return new Promise((resolve, reject) => batches.get(key).push({hex, resolve, reject}));
  }
  function summary() { return {pipeline: null, basis: "unknown", text: ""}; }
  async function census(api, arch, hex, ins) {
    const op = mnemonic(ins.sass).split(".")[0];
    const d = await decode(api, arch, hex);
    if (!d.ok || !d.matched || !d.vk || !op) return summary({}, ins);
    const q = new URLSearchParams({arch, vk: d.vk, base: op});
    const key = api + q;
    if (!evidence.has(key)) evidence.set(key, request(api + "measured?" + q).catch(e => { evidence.delete(key); throw e; }));
    const data = await evidence.get(key);
    const entry = data.per_arch?.[arch];
    if (!data.ok || !entry?.available || data.base !== op || data.vk !== d.vk) return summary({}, ins);
    // The viewer checks the encoding and any schema merges. A sibling form has no
    // bearing on this word. Timings, by contrast, are paired samples for the opcode.
    const pipe = entry.pipe;
    const pipeline = pipe?.base === op && !pipe.fallback && pipe.classify?.status === "ok"
      && pipe.variant === d.vk && pipe.attributed;
    const lines = pipeline ? ["Measured pipeline · " + pipeline] : [];
    const samples = new Set();
    for (const pair of entry.latency_pairs || []) {
      if (pair.arch !== arch || pair.producer_op !== op || !Number.isFinite(pair.latency_cy)) continue;
      const consumer = pair.consumer_class;
      if (consumer && pair.latency_cy > 0) samples.add(op + " to " + consumer + " · " + pair.latency_cy + " cycles");
    }
    if (samples.size) lines.push("Opcode latency", ...Array.from(samples).slice(0, 4));
    return {pipeline: pipeline || null, basis: pipeline ? "measured" : "unknown", text: lines.join("\n")};
  }

  function inspect(base, arch, ins) {
    if (window.Boundary?.cudaOnlyReason?.(arch)) return Promise.resolve(null);
    const hex = IsaLinks.normalizeIcHex(ins.ic);
    if (!base || !hex || !IsaLinks.normalizeArch(arch)) return Promise.resolve(null);
    let api;
    try { api = new URL("api/", base).href; } catch (_) { return Promise.resolve(null); }
    const key = api + arch + hex;
    if (!cache.has(key)) cache.set(key, (async () => {
      try {
        return await census(api, arch, hex, ins);
      } catch (e) {
        cache.delete(key);
        const meta = summary({}, ins);
        return {...meta, unavailable: true, error: e.message};
      }
    })());
    return cache.get(key);
  }
  window.SassInspect = { inspect, summary };
})();
