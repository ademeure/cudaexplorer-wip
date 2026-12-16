// THE "recorded on <gpu>" chip of a stored capture a tutorial bundle seeded
// (docs/TUTORIAL_BUNDLES.md, Seeding rule 4). Every seeded row and document
// carries `seeded: {bundle, kernel, arch, gpu, recorded_at, build_match,
// host_arch, fallback?, unverified?, earlier_plan?, toolkit?}`; every pane that draws one (run timing, Warp timeline, CUDA
// trace, SASS trace, NCU profile) spells its chip here, so they all read the
// same. A row without `seeded` gets nothing from html(); provHtml() gives a
// stored row of an earlier session (`created_at`) its "stored · <when>" chip. The values come from files:
// everything is escaped. Pure; loads with no other script (node tests
// require() it).
(function () {
  "use strict";
  const ResultGpu = globalThis.ResultGpu || (typeof module === "object" && module.exports
    ? require("./resultgpu.js") : window.ResultGpu);
  const esc = (typeof escHtml === "function") ? escHtml
    : (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const str = (v) => (typeof v === "string" && v.trim()) ? v.trim() : "";
  // a seeded block, or null: a non-empty plain object
  function block(s) {
    return s && typeof s === "object" && !Array.isArray(s) && Object.keys(s).length ? s : null;
  }
  // the first `seeded` block among a row and the documents it came with
  function of(...rows) {
    for (const r of rows) {
      const s = r && typeof r === "object" ? block(r.seeded) : null;
      if (s) return s;
    }
    return null;
  }
  function gpuOf(s) {
    const g = s.gpu;
    if (typeof g === "string") return { short: str(g), long: str(g) };
    const o = g && typeof g === "object" ? g : {};
    const short = ResultGpu.name(str(o.gpu_type), str(o.device_name));
    return { short, long: short };
  }
  // the nearest recording of another arch was seeded (rule 5)
  const otherArch = (s) => !!(str(s.arch) && str(s.host_arch) && str(s.arch) !== str(s.host_arch));
  // ...or this serve's arch refused the kernel and it was BUILT for the
  // recording's arch (the bake's fallback): `fallback` says why
  const fallbackOf = (s) => (otherArch(s) && str(s.fallback)) || "";
  /** "recorded on B300", "... (sm_103a)", "... (different build)", both; null without `seeded`. */
  function label(seeded) {
    const s = block(seeded);
    if (!s) return null;
    const g = gpuOf(s).short;
    const why = [];
    if (otherArch(s)) why.push(str(s.arch) + (fallbackOf(s) ? " build" : ""));
    if (s.build_match === false) why.push("different build");
    if (block(s.unverified)) why.push("earlier source");
    if (s.earlier_plan) why.push("earlier plan");
    return (g ? "recorded on " + g : "recorded") + (why.length ? " (" + why.join(", ") + ")" : "");
  }
  /** The chip's hover: when and on what it was recorded, and what differs here. */
  function title(seeded) {
    const s = block(seeded);
    if (!s) return null;
    const g = gpuOf(s).long;
    const bits = ["Recorded" + (str(s.recorded_at) ? " " + str(s.recorded_at) : "") +
                  (g ? " on " + g : "") + (str(s.arch) ? " (" + str(s.arch) + ")" : "") +
                  "."];
    if (fallbackOf(s))
      bits.push("This serve builds for " + str(s.host_arch) + ", which this kernel cannot use, so it is built for " +
                str(s.arch) + ", the recording's arch: the SASS on screen is " + str(s.arch) +
                ". Why: " + fallbackOf(s).replace(/\s+$/, "") + (/[.!?]$/.test(fallbackOf(s)) ? "" : "."));
    else if (otherArch(s))
      bits.push("This serve builds for " + str(s.host_arch) + "; no recording of it ships, so the nearest one is shown.");
    if (s.build_match === false)
      bits.push("This build's SASS differs from the recorded one: the numbers describe the recorded build.");
    if (block(s.unverified))
      bits.push("Recorded from an earlier version of this source with the same code, so the source lines it names may be off.");
    if (s.earlier_plan)
      bits.push("This recording used an earlier launch plan. Its results describe that launch.");
    // made with an older nvcc than this release's toolkit (rule 7's toolkit mark): its why, as a sentence
    const tk = block(s.toolkit), tkWhy = tk ? str(tk.why).replace(/[.\s]+$/, "") : "";
    if (tk && str(tk.nvcc))
      bits.push(tkWhy ? tkWhy[0].toUpperCase() + tkWhy.slice(1) + "."
                      : "Recorded with NVCC " + str(tk.nvcc) + ", not this release's toolkit.");
    bits.push("Your own capture replaces it.");
    return bits.join(" ");
  }
  /** The chip's HTML, escaped; "" without `seeded`. A recording of another
   *  build than this host's (build_match false) wears the warning colour. */
  function html(seeded) {
    const l = label(seeded);
    if (l == null) return "";
    const warn = block(seeded).build_match === false ? " seeded-warn" : "";
    return `<span class="seeded-chip${warn}" title="${esc(title(seeded))}">${esc(l)}</span>`;
  }
  /** The recording GPU's short name ("B300"), "" when the bundle names none. */
  function gpu(seeded) { const s = block(seeded); return s ? gpuOf(s).short : ""; }
  /** { arch, host, fallback } when the recording is of another arch (rule 5;
   *  `fallback`: why this serve's arch refused the kernel, or null), else null. */
  function archs(seeded) {
    const s = block(seeded);
    return s && otherArch(s) ? { arch: str(s.arch), host: str(s.host_arch),
                                 fallback: fallbackOf(s) || null } : null;
  }

  // A STORED row WITHOUT `seeded` (a capture of an earlier session read back
  // from disk, ux-panes firstrun): the same chip, "stored · 2026-10-03 09:15".
  // `created_at` is the row's ISO stamp; none means no chip.
  function when(row) {
    const at = row && typeof row === "object" ? str(row.created_at) : "";
    // in the reader's clock, as the pickers beside it (fmt.js; a "Z" stamp converts), else the stamp as written
    const full = at && typeof fmtWhenFull === "function" ? fmtWhenFull(at) : "";
    if (full) return full.slice(0, 16);
    return at.replace("T", " ").replace(/(\d\d:\d\d):\d\d.*$/, "$1").replace(/Z$/, "");
  }
  /** The words of a stored row's chip: the seeded label, else "stored ·
   *  <when>"; null for a row that is neither (a capture of this session). */
  function provLabel(...rows) {
    const s = of(...rows);
    if (s) return label(s);
    for (const r of rows) { const w = when(r); if (w) return "stored · " + w; }
    return null;
  }
  /** The chip of a stored row, escaped: the seeded chip, else the "stored"
   *  one; "" for neither. */
  function provHtml(...rows) {
    const s = of(...rows);
    if (s) return html(s);
    for (const r of rows) {
      const w = when(r);
      // the hover's stamp in the face's clock (when())
      const full = typeof fmtWhenFull === "function" ? fmtWhenFull(str(r.created_at)) : "";
      if (w) return `<span class="seeded-chip seeded-stored" title="${esc("Stored on this server (" +
        (full || str(r.created_at)) + "): nothing ran on a GPU just now. Your own run or capture replaces it.")}">` +
        esc("stored · " + w) + `</span>`;
    }
    return "";
  }
  const API = { of, label, title, html, gpu, archs, provLabel, provHtml };
  if (typeof window !== "undefined") window.SeededChip = API;
  if (typeof module === "object" && module.exports) module.exports = API;
})();
