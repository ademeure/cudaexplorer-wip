"use strict";
// window.UICaps: ONE client-side source for the UI's fixed vocabularies, and
// for capability lookups into GET /api/status. Loads BEFORE settings.js
// (docs/SETTINGS.md).
//
// The lists below are the pre-status fallback, so the first paint works before
// /api/status answers, and when it never does. `adopt()`
// overwrites them IN PLACE, so a module that took a reference at load time
// keeps the server's vocabulary. Never reassign an array here; splice it.
//
// `has(path)` backs the `capability:` descriptor on a KSettings spec: an
// absent or falsy path hides the spec, so an option for a feature this serve
// cannot do never appears.
(function () {
  const CAPS = {
    verb_order: ["run", "time", "ktime", "trace", "sass_trace", "profile", "build"],
    kind_verbs: { artifact: ["run", "time", "ktime", "trace", "sass_trace", "profile", "build"],
                  project: ["build", "run", "time", "trace"] },
    autorun_modes: ["run", "time", "ktime", "trace", "sass_trace", "profile"],
    // the verbs that launch an IMPORTED kernel (docs/IMPORT_BINARY.md §8.8;
    // server: run.IMPORT_VERBS_LIVE, `time` being the run engine timed)
    import_verbs: ["run", "time", "ktime", "sass_trace", "profile"],
    // server: plan_eval.FORMATS — first is the default
    formats: ["toml", "python"],
    // server: PROFILE_MODES in profile_diff.py — first is the default and is
    // NOT sent on the wire
    prof_modes: ["metrics", "sections", "sol", "kbox", "basic", "detailed",
                 "full", "full_no_pm", "hardware", "roofline"],
    // the Execution pane's tabs, in order (docs/OUTPUT_PANE.md): Overview
    // holds the verbs and the results, Plan (id `launch`) the plan editor, Sweep the plan's sweep points, and
    // Logs (id `details`) the errors, stages and raw replies
    tabs: ["overview", "launch", "compiler", "sweep", "timing", "ktime", "waveform", "sasstrace", "profile", "stdout", "details", "h5"],
    after_choices: ["target", "overview", "h5", "timing", "waveform", "profile", "stdout",
                    "details", "stay"],
  };
  let STATUS;                      // undefined = not probed yet; null = none
  // `waveform` is the CUDA trace (source sub-expression values, trace@1);
  // `sasstrace` is the SASS trace (every destination write, docs/SASS_TRACE.md).
  // The ids stay (`launch`, `overview`: stored settings and every
  // selectTab caller use them); only the labels changed on 2026-09-25, and
  // again on 2026-09-28 (owner): Timeline -> Warp Timeline, Profile -> NCU
  // Profile. On 2026-10-23 (owner) every label went to sentence case. On 2026-12-04 (owner) Details became Logs,
  // and Sweep moved after Compiler.
  const OUTPUT_LABELS = { launch: "Plan", compiler: "Compiler", sweep: "Sweep", overview: "Overview",
    target: "Target results", timing: "Timing", ktime: "Warp timeline", waveform: "CUDA trace", sasstrace: "SASS trace",
    profile: "NCU profile", stdout: "Console", details: "Logs", h5: "H5 Explorer",
    stay: "Stay here" };
  const outputLabel = key => OUTPUT_LABELS[key] || String(key);

  const words = (a) => Array.isArray(a) && a.length > 0
    && a.every((x) => typeof x === "string");
  // A malformed or missing list keeps the fallback rather than emptying the UI.
  function fill(dst, src) {
    if (Array.isArray(dst)) { if (words(src)) dst.splice(0, dst.length, ...src); return; }
    if (!src || typeof src !== "object") return;
    Object.keys(src).forEach((k) => {
      if (Array.isArray(dst[k])) fill(dst[k], src[k]);
      else if (words(src[k])) dst[k] = src[k].slice();
    });
  }

  // Lists where empty is a real answer: a cpu-only serve autoruns nothing and launches no imported kernel.
  const MAY_BE_EMPTY = ["autorun_modes", "import_verbs"];

  // ONE caller: panes_base.js adoptStatus, each time the page's status lands.
  function adopt(status) {
    STATUS = status || null;
    const ui = (status && status.ui) || null;
    if (ui) Object.keys(CAPS).forEach((k) => {
      if (MAY_BE_EMPTY.indexOf(k) >= 0 && Array.isArray(ui[k]) && ui[k].length === 0) CAPS[k].splice(0);
      else fill(CAPS[k], ui[k]);
    });
    return CAPS;
  }

  function has(path) {
    let v = STATUS;
    const parts = String(path || "").split(".");
    for (let i = 0; i < parts.length; i++) {
      if (!v || typeof v !== "object") return false;
      v = v[parts[i]];
    }
    return !!v;
  }

  // There is no op lookup: the page talks only to its own serve, which answers every op this code has, and a serve
  // of other code asks for a reload (panes_base.js noteIdentity), so no control waits on the status's op_names.
  const API = { caps: CAPS, adopt, has, outputLabel, status: () => STATUS };
  if (typeof window !== "undefined") window.UICaps = API;
  if (typeof module === "object" && module.exports) module.exports = API;
})();
