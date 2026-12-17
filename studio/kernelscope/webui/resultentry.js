"use strict";
// window.ResultEntry: one stored result as a result tab's picker lists it (docs/OUTPUT_PANE.md "Earlier results of
// other versions"), "14:02 · v_3d7e · B300 · wait at STS — median 1480 cy": when, another version's short name,
// the launch words, the GPU and the headline, each only when there is one. The Warp timeline and SASS trace pickers
// read it, and the other result tabs' pickers are to. Pure over fmt.js, resultgpu.js and vname.js.
(function (root) {
  // The label a run ran on: a reader's list row holds the board in `gpu`, a runs listing's the label there and the
  // board in `device`.
  function gpu(r) {
    const g = r.gpu, device = r.device || (g && typeof g === "object" ? g.device_name : null);
    return ResultGpu.name(r.gpu_type || (typeof g === "string" ? g : null), device) || "";
  }
  // `o`: vid (another version's, else none), patch (the SASS patch it ran under, beside its version), head (the tab's own headline words, else the row's), when (words in place
  // of the time: a recording's), lead (words before the rest), sameGpu (every listed run ran on this one's GPU).
  function text(r, o) {
    const plan = (r.plan_differs || []).length ? "plan differs: " + r.plan_differs.join(", ") : "";
    let head = String((o.head !== undefined ? o.head : r.headline || r.verdict) || "");
    if (plan) head = head.replace("; " + plan, "");        // a listing's verdict ends with them: said once, here
    // typeof: node harnesses of the pane load this file without fmt.js
    const when = o.when != null ? o.when : typeof fmtWhenShort === "function" ? fmtWhenShort(r.created_at) : r.created_at;
    return [o.lead, when, o.vid ? KVName.short(o.vid) : "", o.patch, plan, o.sameGpu || r.seeded ? "" : gpu(r), head]
      .filter(Boolean).join(" · ");
  }
  const api = { text, gpu };
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.ResultEntry = api;
})(typeof globalThis.window === "object" ? globalThis.window : globalThis);
