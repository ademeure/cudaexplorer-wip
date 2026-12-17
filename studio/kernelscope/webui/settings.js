"use strict";
// window.KSettings: one schema and one store for every user preference, plus the theme/font engine and the Monaco
// bridge (docs/SETTINGS.md). Loads after settings_schema.js and settings_migrate.js, before panes.js.
(function () {
  const root = typeof window !== "undefined" ? window : globalThis;
  const SC = root.KSettingsSchema || (typeof require === "function" ? require("./settings_schema.js") : null);
  const MG = root.KSettingsMigrate || (typeof require === "function" ? require("./settings_migrate.js") : null);
  if (!SC || !MG) throw new Error("KSettings: settings_schema.js and settings_migrate.js must load first");

  const {
    AGG_KEY, DEFAULT_FONT, THEMES, TOKENS, onIndex, LAYOUT_ON, NAV, CATEGORIES,
    KEEP_WARM_MAX_S, keepWarmNote, keepWarmTypedNote, keepWarmSeconds,
    SPECS, PANE_TEXT, place, tipOf, paneTabOf, BY_ID,
  } = SC;
  let autoScale = 100;
  const {
    rawGet, rawSet, aggLoad, aggSave, storeKey, decode, encode, readStored, writeStored,
    RENAMED_IDS, RENAMED_VALUES, renamedValue, optionsOf, coerce, same,
  } = MG.create(AGG_KEY, BY_ID);

  SC.bindRuntime({
    getAutoScale: () => autoScale,
    getValue: (id) => VALUES.get(id),
    readStored,
    settingCeiling: (id) => settingCeiling(id),
    getServerLast: () => server.last(),
    get: (id) => get(id),
  });

  // Two kinds of row keep no value here. A `pane` row ({get, set}) is pane state its owner keeps (the Warp timeline
  // capture options of the kernel on screen): get and set go to the owner, whose set returns why it refused, or
  // nothing. A `plan` row is a key of the saved launch plan (`get` reads it): it changes only by saving a plan.
  const kept = (spec) => !spec.server && !spec.pane && !spec.plan;
  const VALUES = new Map();
  const LISTENERS = new Map();   // id -> [cb]
  const ANY = [];
  function get(id) {
    const spec = BY_ID.get(id);
    if (!spec) throw new Error("KSettings: unknown setting " + id);
    if (spec.type === "action") return null;
    if (spec.pane) return spec.pane.get();
    if (spec.plan) return spec.get ? spec.get() : undefined;
    // a number whose bounds the serve has not given yet has no value (installPhasedBounds)
    if (spec.phasedKey && !spec.installed) return undefined;
    if (VALUES.has(id)) return VALUES.get(id);
    const stored = readStored(spec);
    const v = coerce(spec, stored === undefined || (spec.validate && spec.validate(stored)) ? spec.default : stored);
    VALUES.set(id, v);
    return v;
  }
  // The rows the agent last changed (origin "agent"), until anyone else changes them: the dialog marks them.
  const BY_AGENT = new Set();
  function notify(id, v, origin) {
    if (origin === "agent") BY_AGENT.add(id); else BY_AGENT.delete(id);
    // over copies: a listener that unsubscribes while it is told (a detached editor) never makes the next one miss it
    (LISTENERS.get(id) || []).slice().forEach(cb => { try { cb(v, origin); } catch (e) { console.error("KSettings listener", id, e); } });
    ANY.slice().forEach(cb => { try { cb(id, v, origin); } catch (e) { console.error("KSettings listener", id, e); } });
  }
  function set(id, v, origin) {
    const spec = BY_ID.get(id);
    if (!spec) throw new Error("KSettings: unknown setting " + id);
    if (spec.type === "action" || spec.plan || (spec.phasedKey && !spec.installed)) return false;
    if (spec.validate && spec.validate(v)) return false;
    const nv = coerce(spec, v);
    const cur = get(id);
    if (same(cur, nv)) return false;
    if (spec.pane) {
      if (spec.pane.set(nv, origin)) return false;
      notify(id, spec.pane.get(), origin || "set");
      return true;
    }
    VALUES.set(id, nv);
    // An autosize write (the window's preset at every load) is never stored: a stored size is always the user's.
    if (!spec.server && origin !== "autosize") writeStored(spec, nv, same(nv, spec.default));
    notify(id, nv, origin || "set");
    return true;
  }
  // A reset also drops a stored value that equals the default now (ui.scale's default moves with auto).
  function reset(id) {
    const sp = BY_ID.get(id), r = set(id, sp.default, "reset");
    if (!r && kept(sp) && sp.type !== "action" && readStored(sp) !== undefined) writeStored(sp, sp.default, true);
    return r;
  }
  function isDefault(id) { const s = BY_ID.get(id); return s.type === "action" || same(get(id), s.default); }
  // A size knob a preset (or auto) wrote is the preset's, not the user's: Modified, reset and export leave it out.
  function sizeDerived(id) { return SIZE_IDS.indexOf(id) >= 0 && get("ui.sizePreset") !== "custom"; }
  // Pane and plan rows describe the current kernel; they are never changed browser preferences.
  function isModified(id) {
    const s = BY_ID.get(id);
    return !!s && !s.pane && !s.plan && s.type !== "action" && !isDefault(id) && !sizeDerived(id);
  }
  function on(id, cb) {
    if (!BY_ID.has(id)) throw new Error("KSettings: unknown setting " + id);
    const l = LISTENERS.get(id) || []; l.push(cb); LISTENERS.set(id, l);
    return () => { const i = l.indexOf(cb); if (i >= 0) l.splice(i, 1); };
  }
  function onAny(cb) { ANY.push(cb); return () => { const i = ANY.indexOf(cb); if (i >= 0) ANY.splice(i, 1); }; }

  // The phased-timing numbers' bounds and defaults are the KernelBox server's (PHASED_TIMING.md §4.3): /api/status's
  // phased_timing block hands them over (panes_base.js adoptStatus), each spec takes its key's min, max, default and
  // "0, or at least" floor, and its cached value is dropped, so every reader (get, the dialog, coerce) sees the
  // server's numbers. A block without the schema (checking, unavailable, no status) takes them away again, and
  // get() then returns nothing. The block's defaults_by_gpu is read by nothing here: it is {} in kbox-phased@1 until
  // M5b measures per-GPU phases, and then the defaults the GPU on screen takes come from it. -> whether any spec changed.
  function installPhasedBounds(block) {
    const keys = block && typeof block === "object" && block.schema && block.keys;
    const fin = (v) => typeof v === "number" && Number.isFinite(v);
    let changed = false;
    SPECS.forEach(s => {
      if (!s.phasedKey) return;
      const k = keys && keys[s.phasedKey];
      const ok = !!(k && fin(k.min) && fin(k.max) && fin(k.default));
      const z = ok && fin(k.zero_or_at_least) ? k.zero_or_at_least : null;
      const sig = ok ? [k.min, k.max, k.default, z].join(",") : "";
      if (sig === (s.installed || "")) return;
      s.min = ok ? k.min : undefined;
      s.max = ok ? k.max : undefined;
      s.default = ok ? k.default : undefined;
      s.floor = z != null ? z : undefined;
      // whole milliseconds, and "0, or at least z": a value under the floor rises to it
      s.norm = ok ? (n) => { n = Math.round(n); return z != null && n > 0 && n < z ? z : n; } : undefined;
      s.installed = sig;
      VALUES.delete(s.id);
      changed = true;
    });
    if (changed) SPECS.forEach(s => { if (s.phasedKey) notify(s.id, get(s.id), "bounds"); });
    return changed;
  }

  // Writes through set() and repaints from on(); effects belong in the caller's on() listener.
  function bind(id, el, opts) {
    if (!el) return () => {};
    const spec = BY_ID.get(id);
    if (el.dataset) el.dataset.setting = id;     // a node test's stand-in element has none
    const isCb = el.type === "checkbox";
    const paint = (v) => {
      if (isCb) { if (el.checked !== !!v) el.checked = !!v; }
      else if (String(el.value) !== String(v)) el.value = String(v);
    };
    paint(get(id));
    const ev = (opts && opts.event) || (spec.type === "text" && !spec.validate ? "input" : "change");
    if (spec.validate) el.addEventListener("input", () => el.setCustomValidity(""));
    el.addEventListener(ev, () => {
      const v = isCb ? el.checked : el.value;
      if (spec.validate) {
        const why = spec.validate(v);
        el.setCustomValidity(why ? "Needs " + why + "." : "");
        if (why) { el.reportValidity(); return; }
      }
      if (!set(id, v, "input")) paint(get(id));   // clamp echo for numbers
    });
    return on(id, paint);
  }

  // A spec a module adds at run time (a SASS column's visibility, sass.col.<id>) joins SPECS; the first definition wins.
  function define(spec) {
    if (!spec || typeof spec.id !== "string" || !spec.id)
      throw new Error("KSettings.define: a spec needs an id");
    const have = BY_ID.get(spec.id);
    if (have) return have;
    const s = Object.assign({}, spec);
    place(s);
    SPECS.push(s);
    BY_ID.set(s.id, s);
    return s;
  }

  window.addEventListener("storage", (e) => {
    if (!e.key) return;
    SPECS.forEach(spec => {
      if (!kept(spec)) return;
      const k = spec.store ? storeKey(spec.store) : AGG_KEY;
      if (k !== e.key || !VALUES.has(spec.id)) return;
      const stored = readStored(spec);
      const v = coerce(spec, stored === undefined ? spec.default : stored);
      if (same(v, VALUES.get(spec.id))) return;
      VALUES.set(spec.id, v);
      notify(spec.id, v, "storage");
    });
  });

  // GET/POST /api/settings; server values are cached, never written to localStorage. A write generation per setting:
  // a read cannot undo a pending save, and two saves resolving in reverse order cannot restore the older value. The
  // newest read of a setting wins; a read of a few (load({only})) leaves the others to a wider read in flight.
  const SGEN = new Map();
  const WRITING = new Map();
  const RGEN = new Map();
  let readGeneration = 0;
  // the settings reply of the newest request sent, for options that describe the serve: a reply to an older
  // request (a slow read landing after a save) never replaces a newer one's
  let lastPayload = null, lastPayloadSeq = 0, payloadSeq = 0;
  const keepPayload = (seq, p) => { if (seq > lastPayloadSeq) { lastPayloadSeq = seq; lastPayload = p; } };
  // What the serve says about its settings, in one place: the dialog, the GPU chip and save() all ask server.offered()
  // and server.editable(id). A serve that keeps no shared settings answers GET /api/settings 403 (or its status says
  // `settings: false`), so the server rows hide, and a later read that answers brings them back; a network error or
  // another failure says nothing about it, so the newest real answer stands. Until a first read has come back at all,
  // nobody knows, so the server rows are not drawn yet, rather than drawn and then pulled out. A serve whose status
  // names `session_settings` (a person's, serve/status.py, which names none) lets the caller change only those keys:
  // every other server-kept row shows its value read-only and is never posted, and a key with a ceiling in
  // `setting_ceilings` takes no value dearer than it (server.allows). Each change fires `kscope:server-settings` for the views that draw
  // server-kept controls, and so does a read that brings a setting no read has brought yet.
  let settingsRefused = false, refusedSeq = 0, settingsKnown = false, offerSig = "";
  // the settings a read that asked for them has come back for: known() for one setting, since a read of a few
  // (load({only})) says nothing of the others
  const ASKED = new Set();
  const statusNow = () => (typeof UICaps === "object" && UICaps && UICaps.status ? UICaps.status() : null);
  function sessionKeys() {
    const st = statusNow();
    return st && Array.isArray(st.session_settings) ? st.session_settings : null;
  }
  function settingsOffered() {
    const st = statusNow();
    return settingsKnown && !settingsRefused && !(st && st.settings === false);
  }
  function settingEditable(id) {
    const spec = BY_ID.get(id), keys = sessionKeys();
    return !!(spec && spec.server && settingsOffered() && (!keys || keys.indexOf(spec.server) >= 0));
  }
  // A key the status leaves out of session_settings is fixed by the serve, known even before
  // a first read of the settings has answered, so a control drawn that early never posts it.
  function settingFixed(id) {
    const spec = BY_ID.get(id), keys = sessionKeys();
    return !!(spec && spec.server && keys && keys.indexOf(spec.server) < 0);
  }
  // Why a fixed row is fixed, in the spec's one sentence (fixedWhy), or "" for the generic words.
  function settingFixedWhy(id) {
    const spec = BY_ID.get(id);
    const why = spec && (typeof spec.fixedWhy === "function" ? spec.fixedWhy(statusNow()) : spec.fixedWhy);
    return why || "";
  }
  // A person's serve lets them set a capped key no dearer than the server's own value, which its status sends as the
  // key's ceiling (serve/status.py setting_ceilings, handler_api.CAPPED_KEYS): {value, allowed?}, else null.
  function settingCeiling(id) {
    const spec = BY_ID.get(id), st = statusNow();
    const c = spec && spec.server && st && st.setting_ceilings && st.setting_ceilings[spec.server];
    return c && typeof c === "object" ? c : null;
  }
  // Whether a capped key may take `v` here: "" (null, the server's own) or a value its ceiling allows, matched as
  // KernelBox matches GPU labels, case aside. A key with no list (retention: the serve checks each field) allows all.
  function settingAllows(id, v) {
    const c = settingCeiling(id);
    if (!c || !Array.isArray(c.allowed) || v === "" || v == null) return true;
    const want = String(v).toUpperCase();
    return c.allowed.some(a => String(a).toUpperCase() === want);
  }
  // The words a capped row shows while idle, and a refused choice's reason: the spec's own (capWords), else "at most
  // this server's full", or, where the server's value is none a person may choose (a "manual" server's), what they
  // may choose and that a reset follows the server's.
  function ceilingWords(id) {
    const spec = BY_ID.get(id), c = settingCeiling(id);
    if (!c || c.value == null || typeof c.value === "object") return "";
    if (spec.capWords) return spec.capWords(c);
    if (settingAllows(id, c.value)) return "at most this server's " + c.value;
    return "you may choose " + (c.allowed || []).join(" or ") + ", or reset to this server's " + c.value;
  }
  function offersChanged() {
    const keys = sessionKeys();
    const st = statusNow();
    const caps = st && st.setting_ceilings ? JSON.stringify(st.setting_ceilings) : "";
    const sig = settingsKnown + ":" + settingsOffered() + ":" + (keys ? keys.join(",") : "*") + ":" + ASKED.size +
      ":" + caps;
    if (sig === offerSig) return;
    offerSig = sig;
    try { document.dispatchEvent(new CustomEvent("kscope:server-settings", { detail: { refused: settingsRefused } })); }
    catch (e) { /* a listener threw: not the store's business */ }
  }
  function noteAnswer(seq, refused) {
    settingsKnown = true;
    if (refused !== null && seq > refusedSeq) { refusedSeq = seq; settingsRefused = refused; }
    offersChanged();
  }
  // a status that turns settings on or off, or changes the keys a session may set (no document in a node harness)
  if (typeof document !== "undefined")
    document.addEventListener("kscope:status", () => { if (settingsKnown) offersChanged(); });
  const bump = (id) => { const g = (SGEN.get(id) || 0) + 1; SGEN.set(id, g); return g; };
  const latest = (id, g) => (SGEN.get(id) || 0) === g;
  function landServer(spec, raw, origin) {
    const v = coerce(spec, raw == null ? spec.default : raw);
    if (!same(v, VALUES.get(spec.id))) { VALUES.set(spec.id, v); notify(spec.id, v, origin); }
    return v;
  }
  const server = {
    last() { return lastPayload; },
    refused() { return settingsRefused; },
    known() { return settingsKnown; },
    read: (id) => ASKED.has(id),
    offered: settingsOffered,
    editable: settingEditable,
    fixed: settingFixed,
    fixedWhy: settingFixedWhy,
    ceiling: settingCeiling,
    allows: settingAllows,
    ceilingWords,
    async load(opts) {
      const only = opts && opts.only;
      const gen = ++readGeneration;
      const gens = SPECS.filter(s => s.server && (!only || only.indexOf(s.id) >= 0))
        .map(s => [s, SGEN.get(s.id) || 0, WRITING.has(s.id)]);
      gens.forEach(([s]) => RGEN.set(s.id, gen));
      const seq = ++payloadSeq;
      // Not Panes.httpJson: this file loads before panes.js.
      let refused = null;
      try {
        const r = await fetch("api/settings", { cache: "no-store" });
        if (r.status === 403) refused = true;
        if (!r.ok) return null;
        const p = await r.json();
        if (!p || !p.ok) return null;
        refused = false;
        keepPayload(seq, p);
        // server-load means a read revealed the value; listeners acting on a user's change key on "server".
        gens.forEach(([s, g, writing]) => {
          if (RGEN.get(s.id) === gen && !writing && latest(s.id, g))
            landServer(s, p[s.server], "server-load");
        });
        return p;
      } catch (e) { return null; }
      finally { gens.forEach(([s]) => ASKED.add(s.id)); noteAnswer(seq, refused); }
    },
    async save(id, v) {
      const spec = BY_ID.get(id);
      if (!spec || !spec.server) return { ok: false, error: "not a server setting" };
      // a setting the serve said it keeps fixed is never posted: the serve would refuse it
      if (settingFixed(id) || (settingsKnown && !settingEditable(id))) return { ok: false, error: "fixed on this server" };
      // "custom" only opens the seconds box: it is no value (its wire form would reset the setting)
      if (spec.custom && v === spec.custom.v) return { ok: false, error: "type " + spec.custom.why };
      // a capped key's null or "" is a reset, posted as null: the server's own value, which the serve never refuses
      const reset = !!settingCeiling(id) && (v == null || v === "");
      if (!reset) {
        v = coerce(spec, v);               // the schema's clamp/norm applies BEFORE the wire, and before the cap
        // a choice dearer than the server's own is never posted: the serve would refuse it
        if (!settingAllows(id, v)) return { ok: false, error: ceilingWords(id) };
      }
      const g = bump(id);
      const body = {};
      body[spec.server] = reset ? null : spec.wire ? spec.wire(v) : spec.type === "select" ? (v || null) : v;
      let p = null;
      const seq = ++payloadSeq;
      WRITING.set(id, g);
      try {
        const r = await fetch("api/settings", { method: "POST",
          headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
        p = await r.json();
      } catch (e) { p = null; }
      finally { if (WRITING.get(id) === g) WRITING.delete(id); }
      if (!p || !p.ok) return { ok: false, error: (p && p.error) || "server unreachable", stale: !latest(id, g), reply: p };
      keepPayload(seq, p);
      if (!latest(id, g)) return { ok: true, stale: true, value: coerce(spec, p[spec.server] == null ? spec.default : p[spec.server]), reply: p };
      const landed = landServer(spec, p[spec.server], "server");
      // A no-change save is still newer than any read in flight: tell whoever keeps a copy such a read could overwrite.
      try {
        document.dispatchEvent(new CustomEvent("kscope:server-setting-saved",
          { detail: { id, value: landed } }));
      } catch (e) { /* a listener threw: not the store's business */ }
      return { ok: true, value: landed, reply: p };
    },
  };

  function exportAll() {
    const out = { schema: "kernelscope/settings@1", page: location.pathname, values: {} };
    SPECS.forEach(s => { if (kept(s) && isModified(s.id)) out.values[s.id] = get(s.id); });
    return out;
  }
  function importAll(obj) {
    if (!obj || obj.schema !== "kernelscope/settings@1" || !obj.values || typeof obj.values !== "object")
      throw new Error("not a kernelscope/settings@1 document");
    let n = 0;
    const holds = (k) => Object.prototype.hasOwnProperty.call(obj.values, k);
    const olds = Object.keys(RENAMED_IDS);
    Object.keys(obj.values).forEach(key => {
      const ids = Object.prototype.hasOwnProperty.call(RENAMED_IDS, key) ? RENAMED_IDS[key] : [key];
      ids.forEach((id) => {
        const s = BY_ID.get(id);
        if (!s || !kept(s)) return;
        // A file holding both names: the new one wins, as at load. A later old name of the same setting is newer
        // too (nav.jump beats nav.jumpOnHover).
        if (id !== key && (holds(id) || olds.slice(olds.indexOf(key) + 1)
          .some((o) => holds(o) && RENAMED_IDS[o].indexOf(id) >= 0))) return;
        if (set(id, obj.values[key], "import")) n++;
      });
    });
    return n;
  }
  // Only this page's settings: an index-only option must not be reset from a page that does not show it.
  function resetAll() {
    let n = 0;
    const onThisPage = (s) => !s.page || (s.page === "index" && onIndex);
    SPECS.forEach(s => { if (kept(s) && !sizeDerived(s.id) && (visible(s) || (s.hidden && onThisPage(s))) && reset(s.id)) n++; });
    return n;
  }

  // The agent's view of the table (docs/PAIR_LOOP.md "Settings"): every row, through the same get and set a person's
  // control uses, except the server's rows, a row marked `agent: false` (its agentWhy says why) and actions. So a new
  // row is the agent's from the moment it is defined.
  function agentWhy(spec) {
    if (!spec) return "unknown setting: get [\"settings\"] lists them";
    if (spec.server) return "a server setting: the person changes it";
    if (spec.agent === false) return spec.agentWhy || "the person's own setting";
    if (spec.type === "action") return "an action, not a value";
    return null;
  }
  const valueOf = (spec) => (spec.live ? spec.live.get() : get(spec.id));
  function agentValues() {
    const out = {};
    SPECS.forEach(s => { if (!agentWhy(s)) { try { out[s.id] = valueOf(s); } catch (e) { out[s.id] = null; } } });
    return out;
  }
  function agentTable() {
    return SPECS.filter(s => !agentWhy(s)).map(s => {
      const c = CATEGORIES.find(x => x.id === s.cat);
      const row = { id: s.id, section: c ? c.label : s.cat || null, label: s.label, type: s.type };
      try { row.value = valueOf(s); } catch (e) { row.value = null; }
      if (s.default !== undefined) row.default = s.default;
      if (s.type === "select") row.options = optionsOf(s).map(o => o.v);
      if (s.min != null) row.min = s.min;
      if (s.max != null) row.max = s.max;
      if (s.floor != null) row.zero_or_at_least = s.floor;
      if (s.plan) row.plan = s.plan;
      if (s.help || s.hint) row.help = String(s.help || s.hint);
      return row;
    });
  }
  // What a value of the wrong kind is, in a few words; null when it fits the row.
  function valueWhy(spec, v) {
    if (spec.validate) return spec.validate(v);
    switch (spec.type) {
      case "bool": return typeof v === "boolean" ? null : "true or false";
      case "number": return typeof v === "number" && Number.isFinite(v) ? null : "a number";
      case "text": return typeof v === "string" ? null : "a string";
      case "select": {
        // a select whose options come from the page (GPUs, sections) takes a string until it lists them
        const vs = optionsOf(spec).map(o => o.v);
        if (typeof spec.options === "function" && !vs.length) return typeof v === "string" ? null : "a string";
        return vs.indexOf(v) >= 0 ? null : "one of " + vs.map(x => JSON.stringify(x)).join(", ");
      }
      default: {
        // a structured row (colors, types, JSON) keeps its value's shape: one coerce would turn into the default is
        // refused, never stored over what the person had
        if (v === undefined) return "a value";
        const c = coerce(spec, v);
        return same(c, v) || same(v, spec.default) ? null : "a value shaped like its current one (get [\"settings\"])";
      }
    }
  }
  // The rows among ids whose owners are still applying an agent's change (a pane row's save to the serve): -> {id: why}
  // for each one that did not land, its owner's refusal or that it was still saving after ms. So a request runs on
  // what its settings asked for, or says which one did not land.
  async function agentSettled(ids, ms) {
    const out = {}, open = new Set();
    let timer;
    const waits = ids.map((id) => {
      const s = BY_ID.get(id);
      if (!s || !s.pane || !s.pane.settled) return null;
      open.add(id);
      return Promise.resolve().then(() => s.pane.settled()).then(
        (why) => { if (why) out[id] = String(why); }, (e) => { out[id] = String((e && e.message) || e); })
        .then(() => { open.delete(id); });
    }).filter(Boolean);
    if (!waits.length) return out;
    await Promise.race([Promise.all(waits), new Promise((r) => { timer = setTimeout(r, ms || 15000); })]);
    clearTimeout(timer);
    for (const id of open) out[id] = "still saving after " + Math.round((ms || 15000) / 1000) + " s";
    return out;
  }
  // A pane row's owner changed it (the person's control, a kernel switch): its readers hear of it once per new value.
  const PANE_LAST = new Map();
  function paneChanged(id) {
    const spec = BY_ID.get(id);
    if (!spec || (!spec.pane && !spec.plan)) return;
    const v = get(id);
    if (PANE_LAST.has(id) && same(PANE_LAST.get(id), v)) return;
    PANE_LAST.set(id, v);
    notify(id, v, spec.plan ? "plan" : "pane");
  }
  function planChanged() { SPECS.forEach(s => { if (s.plan) paneChanged(s.id); }); }
  // An agent's set, {id: value}, with each id from before a rename read as the ids it became (RENAMED_IDS) and their
  // values (renamedValue), as an imported file's are, so a go that still sends {"edit.splitLines": false} sets Split
  // mode off, and the pair loop checks Split mode's spec, which builds before the go's kinds run (pairloop.js
  // applySettings). A set that names the new id too keeps that one.
  function agentIds(set) {
    const out = {}, has = (k) => Object.prototype.hasOwnProperty.call(set, k);
    for (const id of Object.keys(set)) {
      if (BY_ID.has(id) || !Object.prototype.hasOwnProperty.call(RENAMED_IDS, id)) out[id] = set[id];
      else RENAMED_IDS[id].forEach((now) => { if (!has(now)) out[now] = renamedValue(now, set[id]); });
    }
    return out;
  }
  // -> {value} (what the row holds now: a number may be clamped) or {why}.
  function agentSet(id, v) {
    const spec = BY_ID.get(id), no = agentWhy(spec);
    if (no) return { why: no };
    if (spec.plan) return { why: "a launch plan key: set " + spec.plan + " in the plan file and send it with \"plan\"" };
    const bad = valueWhy(spec, v);
    if (bad) return { why: "needs " + bad };
    if (spec.phasedKey && !spec.installed) return { why: "not offered until the server sends its bounds" };
    if (spec.live) {
      // the thing itself opens or closes, as its own button does (its set stores the choice and tells the listeners)
      const before = valueOf(spec), why = spec.live.set(coerce(spec, v));
      if (why) return { why: String(why) };
      if (!same(before, valueOf(spec))) BY_AGENT.add(id);
      return { value: valueOf(spec) };
    }
    if (spec.pane) {
      const nv = coerce(spec, v);
      if (!same(spec.pane.get(), nv)) {
        const why = spec.pane.set(nv, "agent");
        if (why) return { why: String(why) };
        PANE_LAST.set(id, spec.pane.get());
        notify(id, spec.pane.get(), "agent");
      }
      return { value: spec.pane.get() };
    }
    set(id, v, "agent");
    return { value: get(id) };
  }
  // Only settings this serve can honour (capability, and a serve that answers /api/settings for server ones).
  // hidden: a stored value with no dialog row, still exported and reset.
  // gpu: a GPU setting; with the run-gated specs (allow_run, execution.configured), a cpu-only server (panes_base.js
  // cpuOnly) has none of them.
  // noPreview: a setting only a serve can honour, or one a visitor's preview never acts on (Auto: every build there is
  // a press of Build), so a visitor's preview (Panes.preview, preview.js) has no row for it.
  // runs: a row about what a run does; a visitor's preview keeps it in its section but not in Most useful (most, below).
  const profileUnavailableNow = () => {
    try { return !!(window.Boundary && Boundary.profileUnavailable && Boundary.profileUnavailable()); }
    catch (e) { return false; }
  };
  const previewNow = () => !!(typeof Panes === "object" && Panes && Panes.preview && Panes.preview());
  const visible = (spec) => !spec.hidden && !spec.pane && !spec.plan && (!spec.page || (spec.page === "index" && onIndex))
                            && (!spec.capability || UICaps.has(spec.capability))
                            && !(spec.ncu && profileUnavailableNow())
                            && !(spec.noPreview && previewNow())
                            && !(spec.server && !server.offered())
                            && !((spec.gpu || spec.capability === "allow_run" || spec.capability === "execution.configured")
                                 && typeof Panes === "object" && Panes && Panes.cpuOnly && Panes.cpuOnly(UICaps.status()));

  // A preset writes every size knob; a hand edit of any knob flips the preset to custom.
  const DENSITY = { compact: 0.7, normal: 1, roomy: 1.3 };
  const SIZE_IDS = ["ui.fontSize", "ui.codeFontSize", "ui.chromeScale", "ui.lineHeight", "ui.density"];
  // layoutdefault.js owns this table when loaded; the copy is for pages that do not. A test pins them equal.
  const PRESETS = (window.KLayout && KLayout.SIZE_PRESETS) || {
    compact:     { "ui.fontSize": 12, "ui.codeFontSize": 12, "ui.chromeScale": 90,  "ui.lineHeight": 1.35, "ui.density": "compact" },
    default:     { "ui.fontSize": 13, "ui.codeFontSize": 13, "ui.chromeScale": 100, "ui.lineHeight": 1.5,  "ui.density": "normal" },
    comfortable: { "ui.fontSize": 14, "ui.codeFontSize": 14, "ui.chromeScale": 120, "ui.lineHeight": 1.6,  "ui.density": "roomy" },
    large:       { "ui.fontSize": 16, "ui.codeFontSize": 16, "ui.chromeScale": 125, "ui.lineHeight": 1.65, "ui.density": "roomy" },
  };
  function autoScaleOf() {
    const cur = window.KLayout && KLayout.current && KLayout.current();
    return (cur && Number(cur.scale)) || 100;
  }
  function autoPreset() {
    const cur = window.KLayout && KLayout.current && KLayout.current();
    if (cur) return cur.preset;
    const w = window.innerWidth || 1600;
    return w < 1400 || w >= 3000 ? "compact" : "default";
  }
  function presetMatching() {          // the preset the current knobs equal, or "custom"
    for (const name of Object.keys(PRESETS)) {
      if (SIZE_IDS.every(id => same(get(id), PRESETS[name][id]))) return name;
    }
    return "custom";
  }
  let applyingPreset = false;
  function applySizePreset(name) {
    const bundle = PRESETS[name === "auto" ? autoPreset() : name];
    if (!bundle) return;
    // auto's scale is ui.scale's default for the page's life; a stored scale is the user's and stays
    autoScale = name === "auto" ? autoScaleOf() : 100;
    if (readStored(BY_ID.get("ui.scale")) === undefined) set("ui.scale", autoScale, "autosize");
    // auto is the window's: stored knobs go, so a stored size stays proof of a choice.
    if (name === "auto") SIZE_IDS.forEach(id => {
      const sp = BY_ID.get(id);
      if (readStored(sp) !== undefined) writeStored(sp, sp.default, true);
    });
    applyingPreset = true;
    try { SIZE_IDS.forEach(id => set(id, bundle[id], name === "auto" ? "autosize" : "preset")); }
    finally { applyingPreset = false; }
  }
  SIZE_IDS.forEach(id => on(id, () => {
    if (applyingPreset) return;
    const cur = get("ui.sizePreset");
    if (cur !== "custom" && presetMatching() === "custom") {
      if (cur === "auto") keepAutoAsUsers();
      set("ui.sizePreset", "custom", "derive");
    }
  }));
  // Leaving auto for custom (a knob edited by hand, or custom picked), the window's five sizes and its scale become
  // the user's: stored as they are on screen.
  function keepAutoAsUsers() {
    SIZE_IDS.forEach(k => { const sp = BY_ID.get(k); writeStored(sp, get(k), same(get(k), sp.default)); });
    const sc = get("ui.scale"), sp = BY_ID.get("ui.scale");
    autoScale = 100;
    if (readStored(sp) === undefined && sc !== 100) writeStored(sp, sc, false);
  }
  let presetWas;
  on("ui.sizePreset", (v, origin) => {
    const was = presetWas;
    presetWas = v;
    if (v === "custom" && origin !== "derive" && was === "auto") keepAutoAsUsers();
    if (v !== "custom" && origin !== "derive") applySizePreset(v);
  });

  // A preset nobody chose is auto, applied in memory at every load; an old profile with a stored knob and no preset
  // becomes custom and keeps it.
  (function autoSizesAtLoad() {
    if (!LAYOUT_ON) {                          // a page without layoutdefault.js, or classic mode
      if (get("ui.sizePreset") === "auto") applySizePreset("auto");
      return;
    }
    if (readStored(BY_ID.get("ui.sizePreset")) === undefined &&
        SIZE_IDS.some(id => readStored(BY_ID.get(id)) !== undefined)) {
      set("ui.sizePreset", "custom", "derive");
      return;
    }
    if (get("ui.sizePreset") === "auto") applySizePreset("auto");
  })();
  presetWas = get("ui.sizePreset");

  const mql = window.matchMedia ? window.matchMedia("(prefers-color-scheme: light)") : null;
  function effectiveTheme() {
    const t = get("ui.theme");
    if (t === "system") return (mql && mql.matches) ? "light" : "dark";
    return THEMES.indexOf(t) >= 0 ? t : "dark";
  }
  // A theme's tone, "dark" or "light" (theme_tokens.js, from gen_theme.py TONE): what a consumer with only a dark and a
  // light look draws for it (the heat washes, the ISA Atlas, H5Web, Monaco's base theme).
  function toneOf(theme) {
    const T = window.KS_THEME_TOKENS;
    return (T && T.tone && T.tone[theme]) || (theme === "light" ? "light" : "dark");
  }
  const effectiveTone = () => toneOf(effectiveTheme());
  const HEX_OK = /^#[0-9a-f]{6}$/i;
  function themeTokenDefaults(theme) {
    const T = window.KS_THEME_TOKENS;
    return (T && T[theme]) || (T && T.dark) || {};
  }
  function customColors(theme) {
    const all = get("ui.colors") || {};
    const o = all[theme || effectiveTheme()];
    return (o && typeof o === "object") ? o : {};
  }
  function setCustomColor(token, hex, theme) {
    theme = theme || effectiveTheme();
    const all = Object.assign({}, get("ui.colors") || {});
    const o = Object.assign({}, all[theme] || {});
    if (hex == null || hex === "" || !HEX_OK.test(hex) ||
        String(hex).toLowerCase() === String(themeTokenDefaults(theme)[token] || "").toLowerCase()) delete o[token];
    else o[token] = String(hex).toLowerCase();
    if (Object.keys(o).length) all[theme] = o; else delete all[theme];
    set("ui.colors", all, "colors");
  }
  // Applies in three parts, each on the changes it needs: colours, sizes, and one pane's text size.
  function applyTheme() {
    applyColors();
    applySizeTokens();
    monacoRefresh();
  }
  function applyColors() {
    const root = document.documentElement;
    const t = effectiveTheme();
    if (t === "dark") root.removeAttribute("data-theme"); else root.setAttribute("data-theme", t);
    TOKENS.forEach(k => root.style.removeProperty("--" + k));
    const ov = customColors(t);
    Object.keys(ov).forEach(k => { if (TOKENS.indexOf(k) >= 0 && HEX_OK.test(ov[k])) root.style.setProperty("--" + k, ov[k]); });
  }
  function applySizeTokens() {
    const root = document.documentElement;
    // ui.scale multiplies base, code and chrome sizes and the root font-size, so everything scales together.
    const k = get("ui.scale") / 100;
    root.style.fontSize = k === 1 ? "" : (k * 100) + "%";
    // style.css reads var(--ui-scale, 1): an offset rule must subtract 1px*k, not 1px.
    root.style.setProperty("--ui-scale", String(k));
    root.style.setProperty("--ui-font-size", (get("ui.fontSize") * k) + "px");
    root.style.setProperty("--code-font-size", (get("ui.codeFontSize") * k) + "px");
    root.style.setProperty("--chrome-scale", String(get("ui.chromeScale") / 100 * k));
    // px boxes (uisize.js mirrors), and the chrome text floor, which bounds the chrome scale only: one UI scale stays linear
    root.style.setProperty("--box-scale", String(k));
    root.style.setProperty("--chrome-floor", (10 * k) + "px");
    root.style.setProperty("--line-height", String(get("ui.lineHeight")));
    root.style.setProperty("--density", String(DENSITY[get("ui.density")] || 1));
    const fam = String(get("ui.fontFamily") || "").trim();
    root.style.setProperty("--mono", fam || DEFAULT_FONT);
    applyPaneText();
  }

  // Scroll offsets stay in px while content resizes: a module keeps the reader's place with sizeWatch(fn). fn(pane)
  // runs with the old sizes laid out and may return a function to run once the new sizes apply.
  const SIZE_WATCHERS = [];
  function sizeWatch(fn) { if (typeof fn === "function") SIZE_WATCHERS.push(fn); }
  function aroundSizes(pane, apply) {
    const afters = [];
    SIZE_WATCHERS.forEach((fn) => {
      try { const a = fn(pane); if (typeof a === "function") afters.push(a); }
      catch (e) { console.error("KSettings sizeWatch", e); }
    });
    apply();
    afters.forEach((a) => { try { a(); } catch (e) { console.error("KSettings sizeWatch", e); } });
  }
  function onSizes() {
    aroundSizes(null, () => { applySizeTokens(); monacoFonts(null); });
  }
  function onPaneText(t) {
    aroundSizes(t.pane, () => { applyPaneText(); monacoFonts(t.pane); });
  }
  // One generated stylesheet of per-pane token copies scaled by (base + delta) / base. :where() keeps specificity 0 so a
  // host's own font rule still wins; controls keep --control-font-size so a field never clips or shrinks.
  const px = (n) => (Math.round(n * 100) / 100) + "px";
  function paneTextCss() {
    const k = get("ui.scale") / 100, ui = get("ui.fontSize"), code = get("ui.codeFontSize");
    const chrome = get("ui.chromeScale") / 100;
    let css = "";
    PANE_TEXT.forEach((t) => {
      const d = Number(get(t.id)) || 0;
      if (!d || !t.hosts.length) return;
      const base = t.base === "code" ? code : ui;
      const r = Math.max(0.3, (base + d) / base);
      css += `:where(${t.hosts.join(", ")}) { --code-font-size: ${px(code * k * r)}; ` +
        `--ui-font-size: ${px(ui * k * r)}; --chrome-scale: ${Math.round(chrome * k * r * 1000) / 1000}; ` +
        `--ui-scale: ${Math.round(k * r * 1000) / 1000}; font-size: var(--ui-font-size); }\n`;
    });
    // Every row's line height becomes the larger size's, so each column sits on the instruction's line box.
    const di = Number(get("sass.insnFontDelta")) || 0;
    if (di) {
      const sz = `calc(var(--code-font-size) + ${px(di * k)})`;
      css += `#sass .row { line-height: calc(max(var(--code-font-size), ${sz}) * var(--line-height)); }\n` +
        `#sass .row > .code { font-size: ${sz}; }\n`;
    }
    return css;
  }
  // The sheet exists only while a pane differs, so the defaults touch no DOM.
  let paneTextEl = null;
  function applyPaneText() {
    const css = paneTextCss();
    if (!css) { if (paneTextEl) { paneTextEl.remove(); paneTextEl = null; } return; }
    if (!paneTextEl) {
      paneTextEl = document.createElement("style");
      paneTextEl.id = "ksPaneText";
      document.head.appendChild(paneTextEl);
    }
    if (paneTextEl.textContent !== css) paneTextEl.textContent = css;
  }
  const tokenValue = (k) => getComputedStyle(document.documentElement).getPropertyValue("--" + k).trim();

  // A Monaco theme is global per page, so one superset theme per colour theme carries CUDA, SASS and diff rules.
  // `line` is the current line's wash (the high-contrast theme keeps Monaco's own ring instead); `kw` and `cStr`, when
  // a theme names them, recolour the base theme's C keywords and strings.
  const MONACO = { MO: null, editors: new Map() };
  const RULES = {
    dark: { cudaKw: "f778ba", cudaVar: "f2cc60", cudaType: "ffa657", str: "a5d6a7", ann: "56d4dd",
            opcode: "d2a8ff", label: "79c0ff", addr: "6e7681", ctrl: "e3b341", gpr: "7ee787",
            ureg: "ffa657", pred: "ff7b72", sreg: "f2cc60", vreg: "39c5cf", directive: "f778ba",
            attr: "a5d6ff", num: "79c0ff", comment: "6e7681",
            ins: "#23863633", del: "#f8514930", insLine: "#23863615", delLine: "#f8514912", line: "#539bf51a" },
    // Light: higher-chroma inks, each of luminance <= 0.13 (>= 5.9:1 on white), so every one keeps 4.5:1 on the
    // strongest light heat wash (luminance >= 0.78, heatpalette.js looks()).
    light: { cudaKw: "b5179e", cudaVar: "915200", cudaType: "b53805", str: "03704f", ann: "0b6b85",
             opcode: "7432e6", label: "1d4ed8", addr: "576373", ctrl: "875800", gpr: "11713a",
             ureg: "b53805", pred: "c21b1b", sreg: "915200", vreg: "0d6b64", directive: "b5179e",
             attr: "1e40af", num: "0b6b85", comment: "576373",
             // the C keywords and strings Monaco's "vs" base draws in #0000ff and #a31515 (light only): cobalt, so
             // the indigo accent stays the colour of actions and selection
             kw: "0550ae", cStr: "03704f",
             ins: "#16a34a33", del: "#e5484d2e", insLine: "#16a34a14", delLine: "#e5484d12", line: "#4f46e50f" },
    hc: { cudaKw: "ff9fd2", cudaVar: "ffe14d", cudaType: "ffbd85", str: "b9f5c9", ann: "7ee8f0",
          opcode: "e4c8ff", label: "9dd4ff", addr: "c2cbd6", ctrl: "ffd24a", gpr: "8ff0a4",
          ureg: "ffbd85", pred: "ff9d95", sreg: "ffe14d", vreg: "6ee8f0", directive: "ff9fd2",
          attr: "b0ddff", num: "9dd4ff", comment: "c2cbd6",
          ins: "#39d35340", del: "#ff6a6940", insLine: "#39d3531c", delLine: "#ff6a691c" },
    // Paper: inks of luminance <= 0.13, as light's, so each keeps 4.5:1 on the strongest heat wash of the cream page.
    paper: { cudaKw: "a3236f", cudaVar: "8a5300", cudaType: "a3420f", str: "35681a", ann: "0d6273",
             opcode: "6b3fb0", label: "22589e", addr: "6e6253", ctrl: "7a5100", gpr: "2e6a1d",
             ureg: "a3420f", pred: "b3262b", sreg: "8a5300", vreg: "0f6a62", directive: "a3236f",
             attr: "1f4f8a", num: "0d6273", comment: "6e6253", kw: "22589e", cStr: "35681a",
             ins: "#4d9a2b33", del: "#d9464f2e", insLine: "#4d9a2b14", delLine: "#d9464f12", line: "#22589e0f" },
    // Dusk and ember: every ink keeps 4.5:1 on the page and on the current line's wash; the selection, cursor and line
    // numbers take the theme's accent and plum or warm greys.
    dusk: { cudaKw: "ff8893", cudaVar: "f1c961", cudaType: "f8ae7b", str: "7be2b8", ann: "59d6dd",
            opcode: "cca3fc", label: "9fb9fc", addr: "a98db0", ctrl: "f1c961", gpr: "7be2b8",
            ureg: "f8ae7b", pred: "fc6983", sreg: "f1c961", vreg: "59d6dd", directive: "ff8893",
            attr: "abc3ff", num: "ddc1ff", comment: "a98db0", kw: "ff8c70", cStr: "7be2b8",
            ins: "#2aa77633", del: "#fc698330", insLine: "#2aa77615", delLine: "#fc698312", line: "#ff8c701a",
            sel: "#ff8c7047", selIdle: "#ff8c7026", cursor: "#ff8c70", lineNum: "#9f85a4", lineNumOn: "#f2e2f0" },
    ember: { cudaKw: "fd9156", cudaVar: "eadb64", cudaType: "ed987d", str: "afd779", ann: "69d5d5",
             opcode: "db9fe9", label: "84c9e5", addr: "a89481", ctrl: "f5cb70", gpr: "afd779",
             ureg: "ed987d", pred: "ff756e", sreg: "eadb64", vreg: "69d5d5", directive: "fd9156",
             attr: "96d2ea", num: "eabdf4", comment: "a89481", kw: "faab3f", cStr: "afd779",
             ins: "#689d4833", del: "#ff756e30", insLine: "#689d4815", delLine: "#ff756e12", line: "#faab3f1a",
             sel: "#faab3f47", selIdle: "#faab3f26", cursor: "#faab3f", lineNum: "#9e8b7a", lineNumOn: "#f0e5d2" },
  };
  // the editor colours a theme may name beside its inks (Monaco's own stay where it names none)
  const EDITOR_COLOURS = { sel: "editor.selectionBackground", selIdle: "editor.inactiveSelectionBackground",
                           cursor: "editorCursor.foreground", lineNum: "editorLineNumber.foreground",
                           lineNumOn: "editorLineNumber.activeForeground" };
  function defineMonacoThemes() {
    const MO = MONACO.MO;
    if (!MO) return;
    THEMES.filter(t => RULES[t]).forEach(t => MO.editor.defineTheme("ks-" + t, monacoTheme(t)));
  }
  // Colour theme t's Monaco theme, as defineMonacoThemes gives it to Monaco. The Source pane's early view
  // (srcearly.js) paints with the same one before Monaco has loaded.
  function monacoTheme(t) {
    const r = RULES[t];
    const bg = (t === effectiveTheme() && tokenValue("bg")) || themeTokenDefaults(t).bg || "#0e1116";
    const fg = (t === effectiveTheme() && tokenValue("fg")) || themeTokenDefaults(t).fg || "#c9d1d9";
    return {
      base: t === "hc" ? "hc-black" : (toneOf(t) === "light" ? "vs" : "vs-dark"), inherit: true,
      rules: [
        { token: "keyword.cuda", foreground: r.cudaKw, fontStyle: "bold" },
        { token: "variable.cuda", foreground: r.cudaVar },
        { token: "type.cuda", foreground: r.cudaType },
        { token: "delimiter.cuda-launch", foreground: r.cudaKw, fontStyle: "bold" },
        { token: "string.raw", foreground: r.str },
        { token: "annotation", foreground: r.ann },
        { token: "keyword.opcode", foreground: r.opcode, fontStyle: "bold" },
        { token: "type.label", foreground: r.label },
        { token: "meta.address", foreground: r.addr },
        { token: "meta.ctrl", foreground: r.ctrl },
        { token: "register.gpr", foreground: r.gpr },
        { token: "register.uniform", foreground: r.ureg },
        { token: "register.predicate", foreground: r.pred, fontStyle: "bold" },
        { token: "register.special", foreground: r.sreg },
        { token: "register.virtual", foreground: r.vreg, fontStyle: "bold" },
        // docs/INLINE_SASS.md: $x is a bound CUDA variable; !x the same name at its last use, emphasized.
        { token: "variable.bind", foreground: r.cudaVar },
        { token: "variable.bindlast", foreground: r.cudaVar, fontStyle: "bold italic" },
        { token: "delimiter.sassblock", foreground: r.ctrl, fontStyle: "bold" },
        { token: "keyword.directive", foreground: r.directive, fontStyle: "italic" },
        { token: "attribute", foreground: r.attr },
        { token: "number", foreground: r.num },
        { token: "comment", foreground: r.comment, fontStyle: "italic" },
        // only a theme that names them recolours the base theme's C keywords and strings
        ...(r.kw ? [{ token: "keyword", foreground: r.kw }, { token: "string", foreground: r.cStr }] : []),
      ],
      colors: Object.assign({
        "editor.background": bg, "editor.foreground": fg,
        "diffEditor.insertedTextBackground": r.ins,
        "diffEditor.removedTextBackground": r.del,
        "diffEditor.insertedLineBackground": r.insLine,
        "diffEditor.removedLineBackground": r.delLine,
      }, r.line ? {
        // Monaco's default drew a 2px box round line 1's number; the high-contrast theme keeps its ring.
        "editor.lineHighlightBorder": "#00000000",
        "editor.lineHighlightBackground": r.line,
      } : {}, Object.fromEntries(Object.entries(EDITOR_COLOURS).filter(([k]) => r[k]).map(([k, name]) => [name, r[k]]))),
    };
  }
  // Monaco's page-wide Tab-moves-focus flag wins over the editor option. Its command, which Ctrl+M (⌃⇧M on a
  // Mac) runs from anywhere in an editor, is replaced with one that does nothing, so the flag never comes on.
  let tabFocusGuarded = false;
  function guardTabFocus() {
    const MO = MONACO.MO || window.monaco;
    if (tabFocusGuarded || !MO || !MO.editor || !MO.editor.registerCommand) return;
    tabFocusGuarded = true;
    MO.editor.registerCommand("editor.action.toggleTabFocusMode", () => {});
  }
  // Tab cannot take the focus out of a writable editor, so the palette's "Leave the editor" does (cmdk.js), and
  // so do the same two rows in the editor's own F1 list, which every browser leaves to the page: Firefox keeps
  // Ctrl+Shift+P for its private window. A row there runs once Monaco has closed its list and given the editor the
  // focus back.
  // A line in the editor's bottom right corner says so when Tab or Shift+Tab brought the focus there, never a click,
  // a return from the palette or a window switch, until the editor takes a key or a click or loses the focus, so it
  // never stays over the code being read or after the editor turns read-only (Apply). It is kept in the layout and
  // only made visible, because Monaco places a bottom widget by the height it measures when it draws.
  let tabLast = false, listening = false;
  const hinted = new WeakSet();
  function editorWayOut(side) {
    const MO = MONACO.MO || window.monaco;
    if (!MO || hinted.has(side)) return;
    hinted.add(side);
    if (!listening) {
      listening = true;
      document.addEventListener("keydown", (e) => { tabLast = e.key === "Tab"; }, true);
      document.addEventListener("pointerdown", () => { tabLast = false; }, true);
      window.addEventListener("blur", () => { tabLast = false; });
    }
    const leave = (back) => () => {
      setTimeout(() => { if (window.KCmdk && KCmdk.leaveEditor) KCmdk.leaveEditor(side.getDomNode(), back); }, 0);
    };
    side.addAction({ id: "ks.leaveEditor", label: "Leave the editor", run: leave(false) });
    side.addAction({ id: "ks.leaveEditorBackwards", label: "Leave the editor backwards", run: leave(true) });
    const MAC = /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent || "");
    const node = document.createElement("div");
    node.className = "ks-leave-hint";
    node.textContent = "Tab indents. To leave: " + (MAC ? "⌘⇧P" : "Ctrl+Shift+P") + " or F1, Leave the editor";
    side.addOverlayWidget({ getId: () => "ks.leaveHint", getDomNode: () => node,
      getPosition: () => ({ preference: MO.editor.OverlayWidgetPositionPreference.BOTTOM_RIGHT_CORNER }) });
    const show = (on) => { node.style.visibility = on ? "" : "hidden"; };
    show(false);
    side.onDidFocusEditorText(() => show(tabLast && !side.getOption(MO.editor.EditorOption.readOnly)));
    side.onDidBlurEditorText(() => show(false));
    side.onKeyDown(() => show(false));
    side.onMouseDown(() => show(false));
  }
  const monaco = {
    ensureThemes(MO) {
      if (MONACO.MO !== MO) { MONACO.MO = MO; defineMonacoThemes(); }
      guardTabFocus();       // before the first editor exists, so no Ctrl+M can come first
      return monaco.themeName();
    },
    themeName: () => "ks-" + effectiveTheme(),
    theme: () => monacoTheme(effectiveTheme()),
    fontFamily: () => String(get("ui.fontFamily") || "").trim() || DEFAULT_FONT,
    // `pane`: a Panes id whose text size (PANE_TEXT) this editor follows
    fontSize: (delta, pane) => (get("ui.codeFontSize") + (delta || 0) + paneDelta(pane)) * (get("ui.scale") / 100),
    register(editor, opts) {
      if (!editor) return;
      MONACO.editors.set(editor, opts || {});
      monacoApply(editor, opts || {});
      if (opts && opts.role === "source" && !editor.getModifiedEditor) watchWrapIndent(editor);
      // Tab in an editor always indents (the "Tab leaves editors" setting is gone), so Monaco's
      // "Toggle Tab Key Moves Focus" does nothing (guardTabFocus). A read-only view has nothing to indent and lets
      // Tab move on, but an editor read-only only for a moment (opts.keepTab, the SASS editor while Apply runs)
      // keeps it: the key does nothing there rather than throwing the focus out mid-edit.
      guardTabFocus();
      const sides = editor.getModifiedEditor ? [editor.getOriginalEditor(), editor.getModifiedEditor()] : [editor];
      // every editor's hover cards on the tooltip clock, with their "?" in "ask" (hoverintent.js)
      if (window.KHoverIntent) sides.forEach((e) => KHoverIntent.monaco(e));
      try {
        sides.forEach(editorWayOut);
      } catch (err) { /* no action or widget API: the palette's rows still work, without the line */ }
      const keep = opts && typeof opts.keepTab === "function" ? opts.keepTab : null;
      if (!keep) return;
      try {
        const side = editor.getModifiedEditor ? editor.getModifiedEditor() : editor;
        side.onKeyDown(e => {
          const be = e.browserEvent || {};
          if (be.key !== "Tab" || e.ctrlKey || e.altKey || e.metaKey) return;
          const MO = MONACO.MO || window.monaco;
          if (!MO || !side.getOption(MO.editor.EditorOption.readOnly) || !keep()) return;
          e.preventDefault(); e.stopPropagation();
        });
      } catch (err) { /* no hook: Tab moves on from the read-only moment */ }
    },
    unregister(editor) { MONACO.editors.delete(editor); },
    editors: () => Array.from(MONACO.editors.keys()),
  };
  function paneDelta(pane) {
    const t = pane ? PANE_TEXT.find(x => x.pane === pane) : null;
    return t ? (Number(get(t.id)) || 0) : 0;
  }
  // Monaco keeps scrollTop in px, so without this every UI scale step scrolls the text under the reader.
  function monacoAnchor(ed) {
    const MO = MONACO.MO;
    const LH = MO && MO.editor.EditorOption.lineHeight;
    const side = ed.getModifiedEditor ? ed.getModifiedEditor() : ed;
    try {
      const h = side.getLayoutInfo().height;
      const vr = side.getVisibleRanges();
      if (!(h > 0) || !vr.length || !side.getModel() || LH == null) return null;
      const top = side.getScrollTop();
      if (top <= 0) return null;
      const pos = side.getPosition();
      // A wrapped line can be in view while the caret's row is not.
      const sv = pos && side.getScrolledVisiblePosition ? side.getScrolledVisiblePosition(pos) : null;
      const caret = pos && (sv ? sv.top >= 0 && sv.top + (sv.height || 0) <= h
                               : vr.some(r => pos.lineNumber >= r.startLineNumber && pos.lineNumber <= r.endLineNumber));
      const line = caret ? pos.lineNumber : vr[0].startLineNumber;
      const topOf = () => (caret && side.getTopForPosition
        ? side.getTopForPosition(pos.lineNumber, pos.column) : side.getTopForLineNumber(line));
      const y = topOf() - top, lh = side.getOption(LH);
      return () => {
        const at = topOf();
        side.setScrollTop(Math.max(0, caret ? at - y / h * side.getLayoutInfo().height
                                            : at - y / lh * side.getOption(LH)));
      };
    } catch (e) { return null; }
  }
  function monacoFonts(pane) {
    if (!MONACO.MO) return;
    MONACO.editors.forEach((o, ed) => {
      if (pane == null || o.pane === pane) monacoApply(ed, o, true);
    });
  }
  // Monaco repeats a wrapped line's own indent on every piece ("same"), and no option caps it, so a line indented past
  // half the editor's width (a parameter list lined up under its '(') wrapped into a column a few letters wide.
  // While its text holds such a line, the editor wraps from the left edge instead.
  function wrapIndent(ed) {
    const m = ed.getModel(), cols = ed.getLayoutInfo().viewportColumn;
    if (!m || !(cols > 0)) return "same";
    for (let i = 1, n = m.getLineCount(); i <= n; i++)
      if (m.getLineLength(i) > cols && m.getLineFirstNonWhitespaceColumn(i) - 1 > cols / 2) return "none";
    return "same";
  }
  function watchWrapIndent(ed) {
    let cols = -1, t = 0;
    const fit = () => {
      const want = wrapIndent(ed);
      if (ed.getRawOptions().wrappingIndent !== want) ed.updateOptions({ wrappingIndent: want });
    };
    ed.onDidChangeModel(fit);
    ed.onDidLayoutChange((L) => { if (L.viewportColumn !== cols) { cols = L.viewportColumn; fit(); } });
    ed.onDidChangeModelContent(() => { clearTimeout(t); t = setTimeout(fit, 250); });
  }
  function monacoApply(ed, o, keepPlace) {
    const opt = { fontSize: monaco.fontSize(o.delta, o.pane), fontFamily: monaco.fontFamily(),
      // Text drops are disabled: the vendored Monaco inserts "$0" as plain text (seen as "proj$0"). Pinned by test_settings_ui
      // and test_live_ui.
      dropIntoEditor: { enabled: false } };
    if (o.role === "source") {
      opt.wordWrap = get("ui.editorWrap") ? "on" : "off";
      // a wrapped comment lines up under its own start (wrapIndent); a diff takes the Source editor's when made (diffpane.js)
      if (!ed.getModifiedEditor) opt.wrappingIndent = wrapIndent(ed);
      const mm = get("ui.editorMinimap");
      if (mm !== "auto") opt.minimap = { enabled: mm === "on" };
      else if (typeof o.minimapAuto === "function") opt.minimap = { enabled: !!o.minimapAuto() };
    }
    // Tab in an editor indents (register keeps Monaco's page-wide flag off too)
    opt.tabFocusMode = false;
    let back = null;
    try {
      const side = ed.getModifiedEditor ? ed.getModifiedEditor() : ed;
      if (keepPlace && MONACO.MO && side.getOption(MONACO.MO.editor.EditorOption.fontSize) !== opt.fontSize)
        back = monacoAnchor(ed);
    } catch (e) { back = null; }
    try { ed.updateOptions(opt); } catch (e) { /* disposed editor */ }
    if (back) back();
  }
  function monacoRefresh() {
    if (!MONACO.MO) return;
    defineMonacoThemes();
    try { MONACO.MO.editor.setTheme(monaco.themeName()); } catch (e) { /* not ready */ }
    MONACO.editors.forEach((o, ed) => monacoApply(ed, o));
  }

  window.KSettings = {
    CATEGORIES, SPECS, THEMES, TOKENS, DEFAULT_FONT,
    spec: (id) => BY_ID.get(id) || null,
    tipOf, optionsOf, get, set, reset, resetAll, isDefault, isModified, on, onAny, bind, define, installPhasedBounds, planChanged,
    exportAll, importAll, server,
    agentTable, agentValues, agentIds, agentSet, agentSettled, agentWhy, byAgent: (id) => BY_AGENT.has(id), paneChanged,
    keepWarmNote, keepWarmTypedNote, keepWarmSeconds, KEEP_WARM_MAX_S,
    visible,
    effectiveTheme, effectiveTone, toneOf, themeTokenDefaults, customColors, setCustomColor, tokenValue,
    applyTheme, monaco,
    sizeWatch,
    PRESETS, SIZE_IDS, autoPreset, presetMatching,
    PANE_TEXT,
    // a visitor's preview runs nothing, so its Most useful leaves out the rows about GPUs and runs (`gpu`, `runs`), and a
    // person's Most useful leaves out a server row their serve keeps fixed for them (settingFixed), since a setting a
    // person cannot change is not offered as one; each stays in its own section
    most: () => SPECS.filter(s => s.most && !((s.gpu || s.runs) && previewNow()) && !settingFixed(s.id)),
    NAV, category: (id) => CATEGORIES.find(c => c.id === id) || null, paneTabOf,
  };

  ["ui.theme", "ui.colors"].forEach(id => on(id, () => { applyColors(); monacoRefresh(); }));
  ["ui.editorWrap", "ui.editorMinimap"].forEach(id => on(id, () => monacoFonts(null)));
  ["ui.fontSize", "ui.codeFontSize", "ui.fontFamily", "ui.chromeScale", "ui.lineHeight",
   "ui.density", "ui.scale"].forEach(id => on(id, onSizes));
  PANE_TEXT.forEach(t => on(t.id, () => onPaneText(t)));
  on("sass.insnFontDelta", () => aroundSizes("sass", applyPaneText));
  if (mql && mql.addEventListener) mql.addEventListener("change", () => { if (get("ui.theme") === "system") applyTheme(); });
  applyTheme();
})();
