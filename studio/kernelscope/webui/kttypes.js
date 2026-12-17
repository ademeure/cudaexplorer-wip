"use strict";
// window.KtTypes: the Timeline's capture types (docs/KTIME_PLAN.md D12), each
// {name, waits: "every" | "match" | "none", classes, opcodes, blocks}. "match" times the
// waits whose producer is in `classes` or matches an opcode glob; "none" times entry,
// exits and marks or blocks; `blocks` also times every __sass__ block. Marks are their
// own toggle, so a type never turns them off behind the reader's back. A type expands to
// plain points keys when the request is built: a capture stores the JSON, never the
// name, so runs stay self-describing. User types live in KSettings ktime.types and are
// edited in Settings › Warp timeline › Capture types (mountEditor). The pure half above the
// DOM line runs under node (tests/test_ktime_types_ui.py).
(function () {
  const SETTING = "ktime.types";
  // The engine's E/classes.py vocabulary, in its order.
  const POINT_CLASSES = ["global-load", "shared-load", "constant-load", "local-load",
    "texture", "mma", "mbarrier", "barsync", "branch", "store", "other"];
  // What each class times, for its box's tooltip (ktime/classes.py root_class decides the class).
  const CLASS_TIPS = {
    "global-load": "Waits for data from global memory: LDG, LDGSTS, a generic LD, or a TMA copy.",
    "shared-load": "Waits for data from shared memory (LDS, LDSM).",
    "constant-load": "Waits for data from constant memory (LDC).",
    "local-load": "Waits for data from local memory (LDL), often a register spill.",
    texture: "Waits for a texture or surface fetch.",
    mma: "Waits for a tensor-core result (HMMA, HGMMA and the like) or a wgmma pipeline sync.",
    mbarrier: "Waits on an mbarrier, such as the arrival of a TMA copy.",
    barsync: "Waits at a barrier of warps: __syncthreads() (BAR.SYNC), a warp sync or a fence.",
    branch: "The instruction a branch lands on: the top of a loop, or either side of an if. It is timed as a point " +
      "of its own.",
    store: "Waits for a store or an atomic (STG, STS, ATOM, RED) to finish.",
    other: "Every other wait, such as one on a special register (S2R) or a warp shuffle.",
  };
  const WAITS = ["every", "match", "none"];
  const WAITS_LABEL = { every: "every wait", match: "only matching waits", none: "no waits" };
  // T1's limits: at most 32 patterns of at most 40 characters from [A-Z0-9._*?].
  const MAX_OPCODES = 32;
  const OPCODE_RE = /^[A-Z0-9._*?]{1,40}$/;
  const NAME_MAX = 40;
  const MAX_TYPES = 40;

  // id is the menu value (round 3's preset keys, so stored choices keep their meaning).
  const BUILTINS = [
    { id: "all", label: "Every wait", waits: "every",
      hint: "every wait gets a clock" },
    { id: "global", label: "Global loads only", waits: "match", classes: ["global-load"],
      hint: "waits on LDG, LDGSTS, generic LD or TMA; not stores" },
    { id: "memory+barriers", label: "Global/const loads + syncs + branches", waits: "match",
      classes: ["global-load", "constant-load", "mbarrier", "barsync", "branch"],
      hint: "global and constant loads, barriers and branches" },
    { id: "barriers", label: "Barriers only", waits: "match", classes: ["mbarrier", "barsync"],
      hint: "BAR syncs and mbarrier waits" },
    { id: "marks", label: "Markers only", waits: "none", marks: true,
      hint: "entry, exits and your marks; no waits" },
    { id: "blocks", label: "SASS blocks", waits: "none", blocks: true,
      hint: "each __sass__ block, entry to exit; no waits" },
  ].map(t => Object.freeze(Object.assign({ classes: [], opcodes: [], blocks: false, marks: false,
    builtin: true }, t)));
  const BUILTIN_BY_ID = new Map(BUILTINS.map(t => [t.id, t]));
  const USER_PREFIX = "type:";

  // ------------------------------------------------------------ validation
  const str = (v) => (v == null ? "" : String(v));
  // A pattern is the opcode as printed; case folds up.
  function parseOpcodes(text) {
    const parts = (Array.isArray(text) ? text : str(text).split(/[\s,;]+/))
      .map(s => str(s).trim().toUpperCase()).filter(Boolean);
    const list = [];
    for (const p of parts) {
      if (!OPCODE_RE.test(p))
        return { list, error: "opcode " + JSON.stringify(p) +
          " must be 1-40 of A-Z 0-9 . _ * ? (a glob on the opcode as printed)" };
      if (!list.includes(p)) list.push(p);
    }
    if (list.length > MAX_OPCODES)
      return { list, error: "at most " + MAX_OPCODES + " opcode patterns" };
    return { list, error: "" };
  }
  /** Classes in vocabulary order; null when one is not a class. */
  function cleanClasses(v) {
    if (v == null) return [];
    if (!Array.isArray(v) || v.some(c => !POINT_CLASSES.includes(c))) return null;
    return POINT_CLASSES.filter(c => v.includes(c));
  }
  const sameList = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
  const sorted = (a) => a.slice().sort();

  /** One user type made canonical, or null when it cannot be one. */
  function clean(t) {
    if (!t || typeof t !== "object" || Array.isArray(t)) return null;
    const name = str(t.name).trim().slice(0, NAME_MAX);
    if (!name) return null;
    const waits = WAITS.includes(t.waits) ? t.waits : "every";
    // A class this build does not know drops alone; the editor shows what it now sends.
    const classes = Array.isArray(t.classes) ? POINT_CLASSES.filter(c => t.classes.includes(c)) : [];
    const op = parseOpcodes(Array.isArray(t.opcodes) ? t.opcodes : []);
    const out = { name, waits, classes: waits === "match" ? classes : [],
                  opcodes: waits === "match" ? op.list.slice(0, MAX_OPCODES) : [], blocks: t.blocks === true };
    // "Only matching" with nothing to match is no type.
    if (out.waits === "match" && !out.classes.length && !out.opcodes.length) return null;
    return out;
  }
  // Bad entries and repeated names drop: a hand-edited or imported value never breaks the menu.
  function normalize(v) {
    if (!Array.isArray(v)) return [];
    const seen = new Set(), out = [];
    for (const t of v) {
      const c = clean(t);
      if (!c) continue;
      const key = c.name.toLowerCase();
      if (seen.has(key) || BUILTINS.some(b => b.label.toLowerCase() === key)) continue;
      seen.add(key); out.push(c);
      if (out.length >= MAX_TYPES) break;
    }
    return out;
  }
  // "" = nothing wrong; others excludes its old self.
  function validate(t, others) {
    const name = str(t && t.name).trim();
    if (!name) return "a type needs a name";
    if (name.length > NAME_MAX) return "a name has at most " + NAME_MAX + " characters";
    const key = name.toLowerCase();
    if (BUILTINS.some(b => b.label.toLowerCase() === key)) return "“" + name + "” is a built-in type";
    if ((others || []).some(o => o.name.toLowerCase() === key)) return "another type is called “" + name + "”";
    if (!WAITS.includes(t.waits)) return "waits must be every, match or none";
    if (t.waits === "match") {
      const op = parseOpcodes(t.opcodesText != null ? t.opcodesText : (t.opcodes || []));
      if (op.error) return op.error;
      if (!(t.classes || []).length && !op.list.length) return "pick a class or write an opcode pattern";
    }
    return "";
  }

  // Marks are the toggle's, never here.
  function expand(t) {
    const out = {};
    if (!t) return out;
    if (t.waits === "none") out.kinds = [];
    else if (t.waits === "match") {
      if (t.classes && t.classes.length) out.classes = [...t.classes];
      if (t.opcodes && t.opcodes.length) out.opcodes = [...t.opcodes];
    }
    if (t.blocks) out.sass_blocks = true;
    return out;
  }
  // Replaces classes, opcodes, sass_blocks and kinds (empty); everything else is kept.
  function apply(points, t) {
    const out = Object.assign({}, points || {});
    delete out.classes; delete out.opcodes; delete out.sass_blocks;
    if (Array.isArray(out.kinds) && !out.kinds.length) delete out.kinds;
    return Object.assign(out, expand(t));
  }
  // null when a type cannot say it (a kinds filter, an unknown class, an explicit block list).
  function signature(points) {
    const p = points && typeof points === "object" && !Array.isArray(points) ? points : {};
    const classes = cleanClasses(p.classes);
    if (!classes) return null;
    if (p.opcodes != null && !Array.isArray(p.opcodes)) return null;
    const op = parseOpcodes(p.opcodes || []);
    if (op.error) return null;
    if (p.sass_blocks != null && typeof p.sass_blocks !== "boolean") return null;
    const blocks = p.sass_blocks === true;
    let waits;
    if (p.kinds != null) {
      if (!Array.isArray(p.kinds) || p.kinds.length) return null;
      if (classes.length || op.list.length) return null;
      waits = "none";
    } else waits = classes.length || op.list.length ? "match" : "every";
    return { waits, classes, opcodes: sorted(op.list), blocks };
  }
  function typeSignature(t) {
    return signature(expand(t));
  }
  function sameSignature(a, b) {
    return !!a && !!b && a.waits === b.waits && a.blocks === b.blocks &&
      sameList(a.classes, b.classes) && sameList(sorted(a.opcodes), sorted(b.opcodes));
  }
  const userId = (name) => USER_PREFIX + name;
  /** The type with this menu value: a built-in id or "type:<name>". */
  function byId(id, users) {
    if (BUILTIN_BY_ID.has(id)) return BUILTIN_BY_ID.get(id);
    if (typeof id === "string" && id.startsWith(USER_PREFIX)) {
      const name = id.slice(USER_PREFIX.length);
      return (users || []).find(t => t.name === name) || null;
    }
    return null;
  }
  // prefer while it still says the same, else the first built-in, else the first user type, else "custom".
  function match(points, users, prefer) {
    const sig = signature(points);
    if (!sig) return "custom";
    const pick = prefer ? byId(prefer, users) : null;
    if (pick && sameSignature(sig, typeSignature(pick))) return prefer;
    for (const b of BUILTINS) if (sameSignature(sig, typeSignature(b))) return b.id;
    for (const t of users || []) if (sameSignature(sig, typeSignature(t))) return userId(t.name);
    return "custom";
  }
  /** A type in words, for the settings list and the Custom… summary. */
  function describe(t) {
    if (!t) return "";
    const bits = [];
    if (t.waits === "every") bits.push("every wait");
    else if (t.waits === "none") bits.push(t.blocks ? "no waits" : "no waits · your marks");
    else {
      if (t.classes.length) bits.push("classes " + t.classes.join(", "));
      if (t.opcodes.length) bits.push("opcodes " + t.opcodes.join(", "));
    }
    if (t.blocks) bits.push("SASS blocks");
    return bits.join(" · ");
  }

  const API = { SETTING, POINT_CLASSES, CLASS_TIPS, WAITS, WAITS_LABEL, BUILTINS, MAX_OPCODES, NAME_MAX,
    MAX_TYPES, USER_PREFIX, parseOpcodes, cleanClasses, clean, normalize, validate, expand,
    apply, signature, typeSignature, sameSignature, byId, match, describe, userId };

  if (typeof document === "undefined") {
    if (typeof module === "object" && module.exports) module.exports = API;
    return;
  }

  // ------------------------------------------------------------------ DOM
  const esc = (typeof escHtml === "function") ? (s) => escHtml(str(s))
    : (s) => str(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const KS = () => window.KSettings;
  /** The user's types, canonical. */
  function list() {
    try { return normalize(KS().get(SETTING)); } catch (e) { return []; }
  }
  function store(next) { KS().set(SETTING, normalize(next), "kttypes"); }
  // A "Save as type…" from the Timeline. "" or the reason it was not saved.
  function add(t) {
    const all = list();
    const why = validate(t, all);
    if (why) return why;
    const c = clean(t);
    if (!c) return "that type selects nothing";
    store([...all, c]);
    return "";
  }

  // The editor's pieces: a user type as a form draft, the JSON a draft sends, the
  // form, and one row of the list (its form under it while it is edited).
  const draftOf = (t) => ({ name: t.name, waits: t.waits, classes: [...t.classes],
    opcodesText: t.opcodes.join(", "), blocks: !!t.blocks });
  function sends(d) {
    const op = parseOpcodes(d.opcodesText);
    const t = { waits: d.waits, classes: d.classes, opcodes: op.list, blocks: d.blocks };
    const json = JSON.stringify(expand(t));
    return json + (d.waits === "none" && !d.blocks ? "  + your marks (the ⚑ toggle)" : "");
  }
  function formHtml(d, err) {
    const match = d.waits === "match";
    return `<div class="ktt-form" role="group" aria-label="edit capture type">` +
      `<label class="ktt-f"><span>name</span><input type="text" class="ktt-name" maxlength="${NAME_MAX}" ` +
        `value="${esc(d.name)}" spellcheck="false" aria-label="type name"></label>` +
      `<label class="ktt-f"><span>waits</span><select class="ktt-waits" aria-label="which waits get a clock">` +
        WAITS.map(w => `<option value="${w}"${w === d.waits ? " selected" : ""}>${esc(WAITS_LABEL[w])}</option>`).join("") +
      `</select><small>${d.waits === "none" ? "entry, exits, and your marks or blocks"
        : d.waits === "every" ? "no filter" : "kept when one producer matches a class or an opcode"}</small></label>` +
      `<div class="ktt-f ktt-classes"${match ? "" : " aria-disabled=\"true\""}><span>classes</span><span class="ktt-checks">` +
        POINT_CLASSES.map(c => `<label><input type="checkbox" value="${c}"${d.classes.includes(c) ? " checked" : ""}` +
          `${match ? "" : " disabled"} aria-label="class ${c}"> ${c}</label>`).join("") + `</span></div>` +
      `<label class="ktt-f"><span>opcodes</span><input type="text" class="ktt-ops" spellcheck="false" ` +
        `placeholder="LDG.E.128*, HMMA*" value="${esc(d.opcodesText)}"${match ? "" : " disabled"} aria-label="opcode patterns">` +
        `<small>globs on the producer's opcode as printed</small></label>` +
      `<label class="ktt-f"><span>also</span><span><input type="checkbox" class="ktt-blocks"${d.blocks ? " checked" : ""}` +
        ` aria-label="also time SASS blocks"> SASS blocks</span></label>` +
      `<div class="ktt-f ktt-sends"><span>sends</span><code>${esc(sends(d))}</code></div>` +
      `<div class="ktt-f ktt-act"><span></span><span><button type="button" class="ktt-save">save</button> ` +
        `<button type="button" class="ktt-cancel">cancel</button>` +
        `<em class="ktt-err" role="status">${esc(err)}</em></span></div>` +
      `</div>`;
  }
  function rowHtml(t, i, editing, err) {
    const user = !t.builtin;
    const name = user ? t.name : t.label;
    const open = editing && user && editing.was === t.name;
    return `<div class="ktt-row${user ? "" : " ktt-builtin"}${open ? " ktt-open" : ""}" data-i="${i}">` +
      `<span class="ktt-nm" title="${esc(name)}">${esc(name)}</span>` +
      `<span class="ktt-desc">${esc(user ? describe(t) : (t.hint || describe(t)))}</span>` +
      (user ? `<span class="ktt-btns"><button type="button" class="ktt-edit" aria-label="edit ${esc(name)}">edit</button>` +
              `<button type="button" class="ktt-del" aria-label="delete ${esc(name)}" title="Delete this type">✕</button></span>`
            : `<span class="ktt-btns"><span class="ktt-tag">built in</span>` +
              `<button type="button" class="ktt-dup" aria-label="duplicate ${esc(name)}">duplicate</button></span>`) +
      `</div>` + (open ? formHtml(editing.draft, err) : "");
  }
  // The first name no user type takes, case-blind: `first`, else nth(2), nth(3)...
  function freeName(first, nth) {
    const users = list();
    let name = first, n = 2;
    while (users.some(u => u.name.toLowerCase() === name.toLowerCase())) name = nth(n++);
    return name;
  }

  // The editor of the user's types, in Settings: the list (built-ins first), one form
  // open at a time under the row it edits, and an undo for a delete.
  function mountEditor(host) {
    let editing = null;          // {was: name|null, draft: {...}} while a form is open
    let undo = null;             // {type, index, timer} after a delete
    let err = "";
    function render() {
      const users = list();
      const newOpen = editing && editing.was == null;
      host.innerHTML = `<div class="ktt-list" role="list">` +
        BUILTINS.map((t, i) => rowHtml(t, "b" + i, editing, err)).join("") +
        users.map((t, i) => rowHtml(Object.assign({}, t), i, editing, err)).join("") +
        (newOpen ? formHtml(editing.draft, err) : "") +
        `</div><div class="ktt-foot"><button type="button" class="ktt-new"${editing ? " disabled" : ""}>+ new type</button>` +
        (undo ? `<span class="ktt-undo" role="status">deleted “${esc(undo.type.name)}” · ` +
          `<button type="button" class="ktt-undo-btn">undo</button></span>` : "") + `</div>`;
      wireList();
      wireForm();
    }
    function focusName() {
      const n = host.querySelector(".ktt-name");
      if (n) { n.focus(); n.select(); }
    }
    function open(was, draft) { editing = { was, draft }; err = ""; render(); focusName(); }
    function close() { editing = null; err = ""; render(); }
    function commit() {
      const users = list();
      const d = editing.draft;
      const others = users.filter(t => t.name !== editing.was);
      const op = parseOpcodes(d.opcodesText);
      const cand = { name: d.name.trim(), waits: d.waits, classes: d.classes,
                     opcodes: op.list, opcodesText: d.opcodesText, blocks: d.blocks };
      err = validate(cand, others);
      if (err) { render(); focusName(); return; }
      const c = clean(cand);
      const i = users.findIndex(t => t.name === editing.was);
      const next = users.slice();
      if (i >= 0) next[i] = c; else next.push(c);
      editing = null; err = "";
      store(next);          // the setting's listener re-renders
      render();
    }
    function readForm() {
      const f = host.querySelector(".ktt-form");
      if (!f || !editing) return;
      const d = editing.draft;
      d.name = f.querySelector(".ktt-name").value;
      d.waits = f.querySelector(".ktt-waits").value;
      d.classes = [...f.querySelectorAll(".ktt-checks input:checked")].map(x => x.value);
      d.opcodesText = f.querySelector(".ktt-ops").value;
      d.blocks = f.querySelector(".ktt-blocks").checked;
    }
    // The list's buttons: duplicate a built-in, edit or delete a user type, undo, new.
    function wireList() {
      host.querySelectorAll(".ktt-dup").forEach(b => b.onclick = () => {
        const t = BUILTINS[+b.closest(".ktt-row").dataset.i.slice(1)];
        const name = freeName(t.label + " (copy)", (n) => t.label + " (copy " + n + ")");
        open(null, draftOf(Object.assign({}, t, { name: name.slice(0, NAME_MAX) })));
      });
      host.querySelectorAll(".ktt-edit").forEach(b => b.onclick = () => {
        const t = list()[+b.closest(".ktt-row").dataset.i];
        if (t) open(t.name, draftOf(t));
      });
      host.querySelectorAll(".ktt-del").forEach(b => b.onclick = () => {
        const users = list(), i = +b.closest(".ktt-row").dataset.i, t = users[i];
        if (!t) return;
        if (undo && undo.timer) clearTimeout(undo.timer);
        undo = { type: t, index: i, timer: setTimeout(() => { undo = null; render(); }, 8000) };
        store(users.filter((_, k) => k !== i));
        render();
        const u = host.querySelector(".ktt-undo-btn");
        if (u) u.focus();
      });
      const ub = host.querySelector(".ktt-undo-btn");
      if (ub) ub.onclick = () => {
        const users = list();
        const at = Math.min(undo.index, users.length);
        if (!users.some(t => t.name.toLowerCase() === undo.type.name.toLowerCase()))
          store([...users.slice(0, at), undo.type, ...users.slice(at)]);
        clearTimeout(undo.timer); undo = null; render();
      };
      const nb = host.querySelector(".ktt-new");
      const name = () => freeName("My type", (n) => "My type " + n);
      if (nb) nb.onclick = () =>
        open(null, { name: name(), waits: "match", classes: ["global-load"], opcodesText: "",
                     blocks: false });
    }
    // The open form: a menu or a box redraws it and keeps the focus; text fields refresh
    // only the sends line, so the caret stays; Enter saves, Escape closes the form only.
    function wireForm() {
      const f = host.querySelector(".ktt-form");
      if (!f) return;
      f.querySelectorAll("select, input[type=checkbox]").forEach(el => el.onchange = () => {
        readForm(); err = ""; render();
        const again = host.querySelector(el.className ? "." + el.className.split(" ")[0] : ".ktt-waits");
        if (again && el.tagName === "SELECT") again.focus();
        else if (el.type === "checkbox") {
          const box = host.querySelector(`.ktt-form input[type=checkbox][value="${el.value}"]`) ||
                      host.querySelector(".ktt-blocks");
          if (box) box.focus();
        }
      });
      f.querySelectorAll("input[type=text]").forEach(el => el.oninput = () => {
        readForm();
        const s = f.querySelector(".ktt-sends code");
        if (s) s.textContent = sends(editing.draft);
      });
      f.querySelector(".ktt-save").onclick = () => { readForm(); commit(); };
      f.querySelector(".ktt-cancel").onclick = close;
      f.addEventListener("keydown", (e) => {
        // Escape closes the editor only (the innermost thing), never the dialog
        if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); close(); }
        else if (e.key === "Enter" && e.target.tagName === "INPUT" && e.target.type === "text") {
          e.preventDefault(); readForm(); commit();
        }
      });
    }
    render();
    // Another tab, an import or a reset: the list follows; an open form keeps its draft.
    const off = KS().on(SETTING, () => { if (host.isConnected) render(); else off(); });
    return { render, host, dispose: off };
  }

  function registerRow() {
    const D = window.KSettingsDialog;
    if (!D || !D.registerRowType) return false;
    D.registerRowType("kttypes", (spec, ctx) => {
      const frag = document.createDocumentFragment();
      const row = document.createElement("div");
      row.className = "kss-row kss-row-colors"; row.dataset.id = spec.id;
      const [why, body] = ctx.whyButton(row, spec);
      row.appendChild(ctx.textCell(spec, null));
      row.appendChild(document.createElement("span"));
      row.appendChild(document.createElement("span"));
      row.appendChild(why);
      if (body) row.appendChild(body);
      ctx.wireHover(row);
      frag.appendChild(row);
      const wrap = document.createElement("div");
      wrap.className = "ktt-host";
      // the dialog or a pane's options call _dispose when they redraw over it (settingsdialog.js disposeRows)
      wrap._dispose = mountEditor(wrap).dispose;
      frag.appendChild(wrap);
      return frag;
    });
    return true;
  }
  if (!registerRow()) document.addEventListener("DOMContentLoaded", registerRow, { once: true });

  window.KtTypes = Object.assign(API, { list, add, mountEditor,
    /** Settings › Warp timeline at Capture types. */
    openSettings: () => window.KSettingsDialog && KSettingsDialog.open("ktime", { group: "Capture types" }) });
})();
