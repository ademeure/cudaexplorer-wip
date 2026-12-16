"use strict";
// KernelScope -> SASS ISA viewer links: the exact encoding (Encoding lab), the
// atlas page (plain or embedded) and the viewer API. Kept as a tiny dependency-free
// module so URL/128-bit validation is testable outside the browser.
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  if (root) root.IsaLinks = api;
})(typeof window !== "undefined" ? window : null, function () {
  function gatewayViewerBase(loc) {
    loc = loc || {};
    const path = String(loc.pathname || "");
    // Explorer and the ISA viewer are siblings. Keep links on legacy mounts working.
    const match = path.match(/^(.*)\/(?:ide|explorer|lineinfo)(?:\/|$)/);
    if (!match || !loc.origin) return "";
    return String(loc.origin).replace(/\/$/, "") + match[1] +
      "/isa/index.html";
  }

  function normalizeArch(arch) {
    const value = String(arch || "").trim().toLowerCase();
    return /^sm_[0-9]+[a-z]?$/.test(value) ? value : null;
  }

  function normalizeIcHex(ic) {
    let value;
    if (typeof ic === "bigint") {
      if (ic < 0n || ic >= (1n << 128n)) return null;
      value = ic.toString(16);
    } else if (typeof ic === "string") {
      value = ic.trim().replace(/^0x/i, "");
    } else {
      // A JSON number cannot exactly carry a 128-bit word. Refuse it even if
      // it happens to be small: the link contract is exact, never best-effort.
      return null;
    }
    if (!/^[0-9a-f]+$/i.test(value) || value.length > 32) return null;
    return value.toLowerCase().padStart(32, "0");
  }

  // Base mnemonic of a SASS row (IMAD.MOV.U32 -> IMAD): the viewer's
  // opcode-list join key.
  function normalizeOpcode(op) {
    const value = String(op || "").trim().toUpperCase().split(".")[0];
    return /^[A-Z_][A-Z0-9_]*$/.test(value) ? value : null;
  }

  // Emit the viewer's BROWSE deep link, `#arch:<sm>/<OPCODE>[/v:<KEY>]/ic:<HEX>`.
  // The OPCODE segment is mandatory: the viewer's applyHash only loads `ic:`
  // into the bit editor once an opcode is selected, so an opcode-less link
  // would silently drop the encoding. The variant key is normally absent —
  // KernelScope artifacts carry no schema variant keys.
  function exactHref(base, arch, ic, opts) {
    opts = opts || {};
    const sm = normalizeArch(arch);
    const hex = normalizeIcHex(ic);
    const op = normalizeOpcode(opts.opcode);
    base = String(base || "").trim().split("#", 1)[0].replace(/\/$/, "");
    if (!base || !sm || !hex || !op) return null;
    const variant = opts.variant ? String(opts.variant).trim() : "";
    return base + "#arch:" + encodeURIComponent(sm) +
      "/" + encodeURIComponent(op) +
      (variant ? "/v:" + encodeURIComponent(variant) : "") +
      "/ic:" + hex;
  }

  // Where sass-isa/viewer/run.sh serves the viewer by default; the serve's policy admits it for a page on this
  // computer (serve/csp.py LOCAL_VIEWER).
  const LOCAL_VIEWER = "http://127.0.0.1:8765/";

  // A page this computer's browser opened from itself (or through a tunnel to the serve): its 127.0.0.1 is where
  // a local viewer would answer. A page reached through a gateway or a front is not.
  function loopbackPage(loc) {
    const host = String((loc && loc.hostname) || "").toLowerCase();
    return host === "127.0.0.1" || host === "localhost" || host === "[::1]" || host === "::1";
  }

  // Where ISA links point, in order (design/atlas.md §3.2): the setting
  // (`off` = no links, no atlas pane, no hover card, no hints), the gateway
  // sibling of this page, a URL the serve advertises on /api/status
  // (`isa_viewer_url`, env KSCOPE_ISA_VIEWER_URL), then a viewer the page
  // found answering at LOCAL_VIEWER (`found`, panes_sass.js). None: "" — the
  // feature is off and says so. An advertised URL must be http(s); anything
  // else is ignored, never guessed at.
  function resolveBase(opts) {
    return resolveSource(opts).base;
  }
  // resolveBase's answer and which of the four gave it ("setting", "gateway", "advertised", "found" or "").
  function resolveSource(opts) {
    opts = opts || {};
    const setting = String(opts.setting == null ? "" : opts.setting).trim();
    if (setting.toLowerCase() === "off") return { base: "", source: "setting" };
    if (setting) return { base: setting, source: "setting" };
    const gw = gatewayViewerBase(opts.loc);
    if (gw) return { base: gw, source: "gateway" };
    const adv = String(opts.advertised == null ? "" : opts.advertised).trim();
    if (/^https?:\/\/[^\s]+$/i.test(adv)) return { base: adv, source: "advertised" };
    return opts.found === LOCAL_VIEWER ? { base: LOCAL_VIEWER, source: "found" } : { base: "", source: "" };
  }

  // An absolute URL for `rel` next to the viewer page `base` (…/isa/
  // index.html or a bare http://host:port/). A relative base resolves against
  // `from` (the page's own URL); without one it cannot, and the answer is null.
  function beside(base, rel, from) {
    base = String(base || "").trim().split("#", 1)[0];
    if (!base) return null;
    try {
      const b = from ? new URL(base, from) : new URL(base);
      if (!/^https?:$/.test(b.protocol)) return null;
      return new URL(rel, b);
    } catch (_) { return null; }
  }

  // The viewer's atlas page for `route` (`#arch:sm_103a/IMAD/m:…`):
  //   …/isa/index.html -> …/isa/atlas.html[?embed=1&host=<origin>&theme=…]#route
  // `embed` asks for the compact embedded layout and the atlas-embed@1 bridge;
  // `host` is the origin the frame may talk to (messages carry it explicitly).
  function atlasHref(base, route, opts) {
    opts = opts || {};
    const u = beside(base, "atlas.html", opts.from);
    if (!u) return null;
    const q = [];
    if (opts.embed) q.push("embed=1");
    if (opts.host) q.push("host=" + encodeURIComponent(String(opts.host)));
    if (opts.theme) q.push("theme=" + encodeURIComponent(String(opts.theme)));
    let r = String(route || "").trim();
    if (r && r[0] !== "#") r = "#" + r;
    return u.origin + u.pathname + (q.length ? "?" + q.join("&") : "") + r;
  }

  // The viewer app itself at `route`, with its sidebar, views and the instruction page the route names:
  //   …/isa/index.html -> …/isa/#route
  // The app reads the atlas's route parts (arch, opcode, m:, o:, f:, …) from its own hash (nav.js applyHash).
  function viewerHref(base, route, opts) {
    opts = opts || {};
    const u = beside(base, "./", opts.from);
    if (!u) return null;
    let r = String(route || "").trim();
    if (r && r[0] !== "#") r = "#" + r;
    return u.origin + u.pathname + r;
  }

  // The viewer API endpoint `path` (e.g. "atlas_resolve") beside `base`:
  //   …/isa/index.html -> …/isa/api/atlas_resolve
  function apiUrl(base, path, from) {
    const p = String(path || "").replace(/^\/+/, "").replace(/^api\//, "");
    if (!/^[A-Za-z0-9_./-]+$/.test(p) || p.includes("..")) return null;
    const u = beside(base, "api/" + p, from);
    return u ? u.href : null;
  }

  // The arch of the SASS on screen, published in this origin's storage for
  // the ISA viewer: under a gateway both pages share an origin, and a bare
  // visit to the viewer opens on this arch instead of its server's primary
  // (sass-isa/viewer/app.js kernelScopeArchHint; a viewer URL naming an arch
  // still wins). Best effort: false when the arch is malformed or storage
  // refuses.
  const ARCH_KEY = "kg.kernelscope.arch";
  function publishArch(arch, storage) {
    const sm = normalizeArch(arch);
    if (!sm) return false;
    try {
      (storage || globalThis.localStorage).setItem(ARCH_KEY, sm);
      return true;
    } catch (_) { return false; }
  }

  return { gatewayViewerBase, normalizeArch, normalizeIcHex, normalizeOpcode,
           exactHref, resolveBase, resolveSource, atlasHref, viewerHref, apiUrl, ARCH_KEY, publishArch,
           LOCAL_VIEWER, loopbackPage };
});
