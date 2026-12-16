// Copyright (c) 2026 Aroun Demeure
"use strict";
// window.KSettingsMigrate: localStorage read/write, legacy migrations and value coercion for KSettings.
(function () {
  const root = typeof window !== "undefined" ? window : globalThis;
  function create(AGG_KEY, BY_ID) {
  function rawGet(key) { try { return localStorage.getItem(key); } catch (e) { return null; } }
  function rawSet(key, s) {
    try { if (s == null) localStorage.removeItem(key); else localStorage.setItem(key, s); }
    catch (e) { /* private mode / quota: settings stay in-memory */ }
  }
  function aggLoad() {
    try { const o = JSON.parse(rawGet(AGG_KEY) || "{}"); return o && typeof o === "object" ? o : {}; }
    catch (e) { return {}; }
  }
  function aggSave(o) { rawSet(AGG_KEY, JSON.stringify(o)); }
  const storeKey = (st) => st.scope === "path" ? `lps2:${location.pathname}:${st.key}` : st.key;
  function decode(st, s, dflt) {
    if (s == null) return dflt;
    switch (st.enc) {
      case "str": return s;
      case "bool01": return s !== "0";
      case "numstr": { const n = Number(s); return Number.isFinite(n) ? n : dflt; }
      default: try { return JSON.parse(s); } catch (e) { return dflt; }
    }
  }
  function encode(st, v) {
    switch (st.enc) {
      case "str": return (v == null || v === "") ? null : String(v);
      case "bool01": return v ? "1" : "0";
      case "numstr": return String(v);
      default: return JSON.stringify(v);
    }
  }
  function readStored(spec) {
    const st = spec.store;
    if (!st) { const agg = aggLoad(); return Object.prototype.hasOwnProperty.call(agg, spec.id) ? agg[spec.id] : undefined; }
    const s = rawGet(storeKey(st));
    if (s == null) return undefined;
    if (st.field) {
      const o = decode(st, s, null);
      return (o && typeof o === "object" && st.field in o) ? o[st.field] : undefined;
    }
    return decode(st, s, undefined);
  }
  function writeStored(spec, v, isDefault) {
    const st = spec.store;
    if (!st) {
      const agg = aggLoad();
      if (isDefault) delete agg[spec.id]; else agg[spec.id] = v;
      aggSave(agg); return;
    }
    if (st.field) {
      // A field at its default is not stored, so a later default change reaches everyone who never chose.
      const o = Object.assign({}, decode(st, rawGet(storeKey(st)), null) || {});
      if (isDefault) delete o[st.field]; else o[st.field] = v;
      rawSet(storeKey(st), encode(st, o)); return;
    }
    rawSet(storeKey(st), encode(st, v));
  }

  // src.hoverHighlight replaced two booleans: plainli=true -> plain, orighover=false -> off, else the new default.
  (function migrateHoverHighlight() {
    const spec = BY_ID.get("src.hoverHighlight");
    if (!spec) return;
    const lkey = (k) => `lps2:${location.pathname}:${k}`;
    if (readStored(spec) === undefined) {   // no explicit new-world choice yet
      let v = null;
      if (rawGet(lkey("plainli")) === "true") v = "plain";
      else if (rawGet(lkey("orighover")) === "false") v = "off";
      if (v != null) writeStored(spec, v, false);
    }
    // Consume the legacy keys either way: a surviving one would re-migrate the old choice after a reset.
    rawSet(lkey("plainli"), null);
    rawSet(lkey("orighover"), null);
  })();

  // A stored list from before the blocks default cannot be told from one nobody chose: drop it once (the marker
  // makes a later list stick).
  (function migrateSassViewDefault() {
    const spec = BY_ID.get("sass.view");
    if (!spec) return;
    const mark = `lps2:${location.pathname}:sassview.blocksDefault`;
    if (rawGet(mark) != null) return;
    const st = spec.store, o = decode(st, rawGet(storeKey(st)), null);
    if (o && typeof o === "object" && o.view === "list") {
      delete o.view;
      rawSet(storeKey(st), encode(st, o));
    }
    rawSet(mark, "1");
  })();

  (function migrateLiveDisplay() {
    const spec = BY_ID.get("sass.liveDisplay"), st = spec.store;
    const old = decode(st, rawGet(storeKey(st)), null);
    if (!old || typeof old !== "object") return;
    if (!("liveDisplay" in old) && ("live" in old || "bar" in old)) {
      old.liveDisplay = old.live === false ? "none" : old.bar === false ? "total" : "both";
    }
    delete old.live; delete old.bar;
    // An explicit "all" survives the retired sass.liveAllRegs; the old default becomes "used".
    if (old.allregs === true && readStored(BY_ID.get("sass.regView")) === undefined)
      writeStored(BY_ID.get("sass.regView"), "all", false);
    delete old.allregs;
    rawSet(storeKey(st), encode(st, old));
  })();

  // ui.tabMoves ("Tab leaves editors") retired: Tab in an editor always indents, so the stored
  // choice goes.
  (function retireTabMoves() {
    const agg = aggLoad();
    if (!Object.prototype.hasOwnProperty.call(agg, "ui.tabMoves")) return;
    delete agg["ui.tabMoves"];
    aggSave(agg);
  })();

  // watch.onChange retired: idle/none -> watch.immediate = false, build -> the default. Auto-build is never flipped;
  // the legacy key is consumed so it cannot re-migrate after a reset.
  (function migrateWatchOnChange() {
    const agg = aggLoad();
    if (!Object.prototype.hasOwnProperty.call(agg, "watch.onChange")) return;
    const old = agg["watch.onChange"];
    delete agg["watch.onChange"];
    if (!Object.prototype.hasOwnProperty.call(agg, "watch.immediate") &&
        (old === "idle" || old === "none")) agg["watch.immediate"] = false;
    aggSave(agg);
  })();

  // readback "16" -> "10" (now the smallest count); output.overviewAfterRun retired into output.afterRun.
  (function migrateExecutionPane() {
    const agg = aggLoad();
    let changed = false;
    ["launch.readback.inputs", "launch.readback.outputs"].forEach((k) => {
      if (agg[k] === "16") { agg[k] = "10"; changed = true; }
    });
    if (Object.prototype.hasOwnProperty.call(agg, "output.overviewAfterRun")) {
      delete agg["output.overviewAfterRun"]; changed = true;
    }
    if (changed) aggSave(agg);
  })();

  // nav.jumpOnHover (a bool) became nav.jump: false -> select; true was the default then, so it adopts today's
  // defaults. nav.jump became one setting per pane: a saved nav.jump (only a choice off the old
  // default is saved) carries into each pane's setting that holds no choice of its own (and is stored only where it
  // differs from that pane's default, as a set() would store it); with nothing saved, each
  // pane takes its own default (Source hover, SASS select). Both old keys are consumed, so a reset cannot re-migrate.
  // The migration runs once per browser (JUMP_MIGRATED): choosing a pane's default removes its key, so an absent key
  // cannot tell "never migrated" from "chose the default", and a tab still running older code may write nav.jump
  // again. After the first run an old key is only dropped, never carried into the per-pane settings.
  const JUMP_IDS = ["nav.jumpSource", "nav.jumpSass"];
  const JUMP_WORDS = { true: "hover", false: "select" };   // the old bool's values, as an import's strings
  const JUMP_MIGRATED = "ks:settings@1:jumpPerPane";
  (function migrateJump() {
    const agg = aggLoad(), has = (k) => Object.prototype.hasOwnProperty.call(agg, k);
    const done = rawGet(JUMP_MIGRATED) === "1";
    if (!done) rawSet(JUMP_MIGRATED, "1");
    if (!has("nav.jumpOnHover") && !has("nav.jump")) return;
    if (done) { delete agg["nav.jumpOnHover"]; delete agg["nav.jump"]; aggSave(agg); return; }
    if (agg["nav.jumpOnHover"] === false && !has("nav.jump")) agg["nav.jump"] = "select";
    delete agg["nav.jumpOnHover"];
    if (has("nav.jump")) {
      const v = JUMP_WORDS[String(agg["nav.jump"])] || String(agg["nav.jump"]);
      if (["hover", "select", "never"].indexOf(v) >= 0)
        JUMP_IDS.forEach((id) => { if (!has(id) && v !== BY_ID.get(id).default) agg[id] = v; });
      delete agg["nav.jump"];
    }
    aggSave(agg);
  })();

  // Retired ids: sass.stackGroup (every stack level has both navs now), edit.inlineSassMode (the scheduling
  // preset moved to the serve, edit.schedPreset): a value this browser still holds must never override the server.
  // src.twoEditors went when the Editor pane came. launch.downloadReady ("Download files when
  // ready", the Overview's auto-download of each .h5 and .ncu-rep) went on 2026-10-30: a run's .h5 only opens by
  // itself now, and launch.profileAutoDownload is a separate choice for the .ncu-rep, so the old one is not carried.
  // The Warp timeline's ktime.loopBox (the loop boxes are always drawn) and ktime.activity.stallTypes (the graph's
  // own checkboxes pick its stall curves) went on 2026-11-19. picker.sort (the kernel search's order select) went on
  // 2026-11-25: the "newest first" toggle (picker.newest) replaced it, and an old order is not carried over, because
  // it sorted inside each project. On 2026-12-04 ten more went, because each one's default is plainly the right one
  // or the value can be read or worked out instead. The Warp timeline graph's SM count, warps and CTAs per
  // SM and peak bandwidth now come from the capture or the GPU catalog. ISA Atlas auto apply (Apply to line only), the
  // SASS editor's line numbers (they follow the listing), the bank column's first rows first (always on), the SASS
  // row limit (5,000) and the Source and SASS copy buttons (always shown) keep their defaults. launch.compare went on
  // 2026-12-06, so compare is off by default: the Execution pane's compare switch is kept per kernel
  // (launchrules.js compareOn), and a stored browser-wide choice is not carried over, so every kernel starts off.
  (function retireIds() {
    // The source trace preference also had its own path-scoped store.
    rawSet(storeKey({ scope: "path", key: "values" }), null);
    const agg = aggLoad();
    const gone = ["sass.stackGroup", "edit.inlineSassMode", "src.twoEditors", "launch.downloadReady", "ktime.loopBox",
      "ktime.activity.stallTypes", "picker.sort",
      "ktime.activity.gpuSms", "ktime.activity.warpCapacity", "ktime.activity.ctaCapacity",
      "ktime.activity.peakBandwidth", "atlas.autoApply", "sme.lineNumbers",
      "sass.bank.headFirst", "sass.rowLimit", "src.copyButton", "sass.copyButton", "launch.compare",
      "ui.infoLine", "src.traceValues"]
      .filter(k => Object.prototype.hasOwnProperty.call(agg, k));
    if (!gone.length) return;
    gone.forEach(k => { delete agg[k]; });
    aggSave(agg);
  })();

  // The queue became multi-perf: edit.then's `queue` reads as `perf` (coerce), queue.steps
  // moves to perf.steps unless that is set, and an imported old file maps both (importAll). The old key is consumed.
  // An imported file from before the per-pane jump holds nav.jump, or before that the bool nav.jumpOnHover read as
  // its string (coerce): each maps onto both panes' settings (RENAMED_IDS lists every id an old one became).
  // "Split lines into sub-expressions" (the bool edit.splitLines) became Split mode: off is "off",
  // and on, which a build then sent as no mode, is the default "full".
  const RENAMED_IDS = { "queue.steps": ["perf.steps"], "nav.jumpOnHover": JUMP_IDS, "nav.jump": JUMP_IDS,
                        "edit.splitLines": ["edit.splitMode"] };
  // The build loop's multi-perf step went and every other step stayed: a saved one, or
  // the older queue, runs as run, and the Overview's multi-perf button stays.
  // trace.jumpSource was a bool until its button came: true followed the SASS pane's choice
  // (nav.jumpSass), so it becomes that choice, and false never jumped. A stored bool is rewritten once
  // (migrateAllPerf); the default true, never stored, is carried once too (migrateTraceJump).
  const sassJumpNow = () => {
    const s = BY_ID.get("nav.jumpSass"), v = s ? readStored(s) : undefined;
    const w = v === undefined ? s && s.default : renamedValue("nav.jumpSass", v);
    return ["hover", "select", "never"].indexOf(w) >= 0 ? w : "select";
  };
  const RENAMED_VALUES = { "edit.then": { queue: "run", perf: "run" }, "nav.jumpSource": JUMP_WORDS, "nav.jumpSass": JUMP_WORDS,
                           "trace.jumpSource": { true: sassJumpNow, false: "never" },
                           // a bool until its "?" mode came
                           "ui.tooltips": { true: "on", false: "off" },
                           "edit.splitMode": { true: "full", false: "off" } };
  function renamedValue(id, v) {
    const m = RENAMED_VALUES[id], k = typeof v === "boolean" ? String(v) : v;
    if (!m || typeof k !== "string" || !Object.prototype.hasOwnProperty.call(m, k)) return v;
    return typeof m[k] === "function" ? m[k]() : m[k];
  }
  (function migrateAllPerf() {
    const agg = aggLoad();
    let changed = false;
    Object.keys(RENAMED_IDS).forEach((old) => {
      if (!Object.prototype.hasOwnProperty.call(agg, old)) return;
      RENAMED_IDS[old].forEach((id) => { if (!Object.prototype.hasOwnProperty.call(agg, id)) agg[id] = agg[old]; });
      delete agg[old];
      changed = true;
    });
    if (changed) aggSave(agg);
    Object.keys(RENAMED_VALUES).forEach((id) => {
      const spec = BY_ID.get(id), v = spec ? readStored(spec) : undefined;
      const nv = v === undefined ? v : renamedValue(id, v);
      if (nv !== v) writeStored(spec, nv, nv === spec.default);
    });
  })();
  // The SASS trace's jump was the bool's default true, which followed the SASS pane's choice: a browser whose SASS pane
  // jumps on hover keeps hover jump in the trace. Once per browser, since choosing select jump (the default) stores
  // nothing, so an absent key cannot tell "never carried" from "chose select".
  (function migrateTraceJump() {
    const FLAG = "ks:settings@1:traceJumpButton", spec = BY_ID.get("trace.jumpSource");
    if (rawGet(FLAG) === "1" || !spec) return;
    rawSet(FLAG, "1");
    if (readStored(spec) !== undefined) return;     // a stored bool was carried above
    const v = sassJumpNow();
    if (v !== spec.default) writeStored(spec, v, false);
  })();
  // The SASS pane's lat column stands directly left of S/Y, with pipe left of it, in a column order
  // this browser saved before too. Once per browser, so a column the reader drags away afterwards stays there.
  (function migrateLatBesideStall() {
    const FLAG = "ks:settings@1:latBesideStall", ID = "sass.colOrder", agg = aggLoad();
    if (rawGet(FLAG) === "1") return;
    rawSet(FLAG, "1");
    let ids = String(agg[ID] || "").split(",").map((s) => s.trim()).filter((s) => s && s !== "lat");
    if (!ids.length) return;                        // the default order
    // an order saved before S/Y was a column of its own: it stood right after pipe
    if (ids.indexOf("stall") < 0) ids.splice(ids.indexOf("pipe") + 1 || ids.length, 0, "stall");
    const pipe = ids.indexOf("pipe");
    if (pipe < 0 || pipe > ids.indexOf("stall")) {
      ids = ids.filter((s) => s !== "pipe");
      ids.splice(ids.indexOf("stall"), 0, "pipe");
    }
    ids.splice(ids.indexOf("stall"), 0, "lat");
    agg[ID] = ids.join(",");
    aggSave(agg);
  })();

  function optionsOf(spec) { return typeof spec.options === "function" ? spec.options() : (spec.options || []); }
  function coerce(spec, v) {
    switch (spec.type) {
      case "bool": return !!v;
      case "number": {
        let n = Number(v);
        if (!Number.isFinite(n)) return spec.default;
        if (spec.min != null) n = Math.max(spec.min, n);
        if (spec.max != null) n = Math.min(spec.max, n);
        if (spec.norm) n = spec.norm(n);          // e.g. "0 or at least 30"
        return n;
      }
      case "action": return null;                 // a button, not a value
      case "select": {
        const s = renamedValue(spec.id, v == null ? "" : String(v));
        // A dynamic option list may not be loaded yet: keep the string, unless the row says what it accepts.
        if (typeof spec.options === "function") return !spec.accepts || spec.accepts(s) ? s : spec.default;
        if (optionsOf(spec).some(o => o.v === s)) return s;
        return spec.default;
      }
      case "text": return v == null ? "" : String(v);
      case "colors": return (v && typeof v === "object") ? v : {};
      // kttypes.js owns the shape; before it loads, a list passes
      case "kttypes": return window.KtTypes ? KtTypes.normalize(v) : (Array.isArray(v) ? v : []);
      // heatpalette.js owns the shape; before it loads, an object passes
      case "heatpalette": return window.HeatPalette ? HeatPalette.normalize(v)
        : ((v && typeof v === "object" && !Array.isArray(v)) ? v : spec.default);
      case "json": return (v && typeof v === "object" && !Array.isArray(v)) ? Object.assign({}, spec.default || {}, v) : (spec.default || {});
      // retention.js reads the shape: the serve's retention payload when landed, a change object on its way out
      case "retention": return (v && typeof v === "object" && !Array.isArray(v)) ? v : null;
      default: return v;
    }
  }
  const same = (a, b) => (a && typeof a === "object") ? JSON.stringify(a) === JSON.stringify(b) : a === b;

    return {
      rawGet, rawSet, aggLoad, aggSave, storeKey, decode, encode, readStored, writeStored,
      RENAMED_IDS, RENAMED_VALUES, renamedValue, optionsOf, coerce, same,
    };
  }
  root.KSettingsMigrate = { create };
  if (typeof module === "object" && module.exports) module.exports = { create };
})();
