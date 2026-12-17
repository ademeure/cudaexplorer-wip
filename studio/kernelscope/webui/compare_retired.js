// compare.html's redirect (a file, so the page's CSP runs no inline script).
// One orientation everywhere (the B chip): A = what is on screen, B = what
// you compare with. -> {url, auto, note?, file?, b?} or null.
//   auto: go there at once; else show `note` with a link to `url`.
//   file + b: the B to seed for that target (statepair.js's per-tab
//   sessionStorage); file + b null: drop a saved B (look's B = working).
function retiredTarget(hash, vindex, tindex) {
  const q = new URLSearchParams(String(hash || "").replace(/^#/, ""));
  const want = q.get("kernel");
  if (want) return captureTarget(want, tindex);
  const a = q.get("a");
  const file = a ? versionFile(vindex, a) : null;
  if (!file) return null;
  const bq = q.get("b");
  const look = "index.html#kernel=" + encodeURIComponent(file) + "&s=" + encodeURIComponent(a);
  if (!bq)               // your working copy, B = that version
    return { url: "index.html#kernel=" + encodeURIComponent(file), auto: true, file, b: a, look };
  const b = versionId(vindex, bq);
  if (b) return { url: look, auto: true, file, b, look };
  return { url: look, auto: false, file, b: null,
           note: "B (" + bq + ") is not on this server, so " + a +
                 " compares with your working copy." };
}
// the artifact file a saved version belongs to, or null
function versionFile(vindex, vid) {
  if (!vindex) return null;
  const d = (vindex.versions || []).find((v) => v && v.id === vid);
  const f = d && d.resources && d.resources.original_artifact;
  if (f) return f;
  const al = vindex.aliases || {};
  return Object.keys(al).find((k) => al[k] === vid && /\.json$/.test(k) && k.indexOf(":") < 0) || null;
}
// a version id, or an alias naming one; null when this server has neither
function versionId(vindex, tok) {
  if (!vindex) return null;
  if ((vindex.versions || []).some((v) => v && v.id === tok)) return tok;
  return (vindex.aliases || {})[tok] || null;
}
// A capture or diff link (#kernel=<file|name>). The main view shows a
// function's NEWEST capture (the SASS side of a block trace) and the diff
// linked to it; it cannot open a given one. So: that capture -> its
// artifact and function; any other -> a note naming it, with that kernel.
// A command-line capture names no artifact, an unknown capture file is
// nobody's kernel: null (the retired note).
function captureTarget(want, tindex) {
  const kernels = (tindex && tindex.kernels) || [], diffs = (tindex && tindex.tdiffs) || [];
  const byFile = (r) => r && (r.file === want || r.file === want + ".json");
  let tr = kernels.find(byFile), td = tr ? null : diffs.find(byFile);
  if (!tr && !td) {
    if (/\.(trace|tdiff|btdiff|json)$/.test(want)) return null;
    tr = kernels.find((r) => r && r.kernel === want) || null;
    if (!tr) return diffs.some((r) => r && r.a === want) ? null
      : { url: "index.html#kernel=" + encodeURIComponent(want) + "&pane=output", auto: true };
  }
  if (td) tr = td.a_trace_id ? kernels.find((r) => r && r.id === td.a_trace_id) : null;
  if (!tr) return td && td.artifact ? named(td.file, td.artifact, null) : null;
  const art = tr.artifact || String(tr.artifact_file || "").replace(/\.json$/, "");
  if (!art) return null;
  const url = "index.html#kernel=" + encodeURIComponent(art) +
    (tr.symbol ? "&k=" + encodeURIComponent(tr.symbol) : "") + "&pane=output";
  const shown = shownCapture(kernels, tr) === tr &&
    (!td || diffs.find((r) => r && r.a_trace_id === tr.id) === td);
  return shown ? { url, auto: true } : named((td || tr).file, art, url);
}
// The capture the main view shows for tr's artifact and function, by the
// viewer's own rule (app.js traceEntryFor, which tests/test_compare_retired.py
// pins to the same fixture): rows of that artifact whose symbol is the
// function, a block trace's SASS side first (even an older one), then the
// LAST catalog row. A row with no symbol cannot be placed: null.
function shownCapture(kernels, tr) {
  if (!tr.symbol) return null;
  const local = (r) => (tr.artifact_file && r.artifact_file === tr.artifact_file) ||
    (tr.artifact && r.artifact === tr.artifact);
  let tier = kernels.filter((r) => r && r.symbol === tr.symbol && local(r));
  const sass = tier.filter((r) => r.block_trace && r.block_trace.side === "sass");
  if (sass.length) tier = sass;
  return tier.length ? tier[tier.length - 1] : null;
}
function named(file, art, url) {
  return { url: url || "index.html#kernel=" + encodeURIComponent(art) + "&pane=output",
           auto: false,
           note: "This link names one capture (" + file + "). CUDA Explorer shows each " +
                 "kernel's newest capture on its Execution pane's CUDA trace tab." };
}
// The redirect's one write: seed or drop the target's B (statepair.js's
// sessionStorage key), never blocking the redirect.
// When B cannot be seeded (storage blocked), the requested version is never
// dropped: #a=v becomes a look at v (B = your working copy), and a link that
// asked for a B says it could not keep it.
function retiredGo(hash, vindex, tindex, store) {
  const t = retiredTarget(hash, vindex, tindex);
  if (!t || !t.file) return t;
  try {
    if (t.b) store.setItem("kscope.pair." + t.file,
                           JSON.stringify({ b: t.b, label: String(t.b).slice(0, 10), mode: "side" }));
    else store.removeItem("kscope.pair." + t.file);
    return t;
  } catch (e) {
    if (!t.b) return t;            // nothing to keep: the note already says B = working
    if (t.url !== t.look) return { url: t.look, auto: true };
    return { url: t.look, auto: false,
             note: "B (" + t.b + ") could not be kept (this browser blocks page storage), " +
                   "so the version compares with your working copy." };
  }
}
(async function () {
  KElapsed.show(document.getElementById("msg"), "Opening CUDA Explorer…", true, performance.now());
  const q = new URLSearchParams(location.hash.slice(1));
  const get = async (f) => {
    try { const r = await fetch("data/" + f, { cache: "no-store" }); return r.ok ? await r.json() : null; }
    catch (e) { return null; }
  };
  const vindex = q.get("a") ? await get("vindex.json") : null;
  const tindex = q.get("kernel") ? await get("tindex.json") : null;
  let store = null;
  try { store = sessionStorage; } catch (e) { store = null; }
  const t = retiredGo(location.hash, vindex, tindex, store);
  if (t && t.auto) { location.replace(t.url); return; }
  const esc = (x) => String(x == null ? "" : x).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  document.getElementById("msg").innerHTML = t
    ? esc(t.note) + " <a href=\"" + esc(t.url) + "\">Open it in CUDA Explorer</a>."
    : "The compare page is retired. To compare, open the kernel in " +
      "<a href=\"index.html\">CUDA Explorer</a> and pick a state on the state bar's " +
      "<b>compare with</b> (or <b>compare with working</b> in History). A capture " +
      "shows in the kernel's Execution pane, on its <b>CUDA trace</b> tab.";
})();
