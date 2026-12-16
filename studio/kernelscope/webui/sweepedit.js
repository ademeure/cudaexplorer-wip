"use strict";
// window.KSweepEdit: the Sweep tab's "Edit sweep" form (docs/PLAN_SWEEPS.md "Editing a sweep from the page",
// docs/WEBUI_MAP.md "Sweep"). The form shows the kernel's sweep as its plan text defines it: the named points as
// checkboxes, each generated axis as a list of values, and the most points. "Show change" asks `sweep_plan_edit`
// without `save`, and shows the exact text diff of the plan or the kernel's source, with the lines that move below an
// in-file block said in words. "Save" is a separate press, on only after a preview that changes the text, and it sends
// that preview's `base_sha256` (and for the kernel's source its `version_id`), so a text or a build that moved since
// is refused rather than overwritten.
//
// Unsaved work comes first: for a sweep that lives in the kernel's own source, Save stays off
// while the source editor holds changes that are not built (LiveEdit.isDirty) or follows a watched file on disk
// (FileWatch), since the save rewrites that source. Close is off while a save runs, and the work after a save's reply
// runs whether or not the form is still open (afterSave). Every write into an editor after a save asks, in the same
// turn as the write, whether the editor is still the save's own (editorIsOwn), so a person who moved or typed is never
// written over. After a good in-file save the catalog is read again, and the kernel is reloaded as a successful build
// does (AppLive.refreshIndex and AppLive.reloadKernel, livebuild.js) under the press's own navigation; when it is
// not, the save's kept document takes the saved text as its clean base, if it holds no change of its own (syncAway).
// A failed in-file save never guesses what the disk holds: the reply says (disk_holds), and when the source on disk
// is not its last build the reply's own copy of it (source_on_disk) goes into the editor as an unbuilt change, with
// words (failedInFile). A save that stopped before it answered says the disk may hold the edit and reads the sweep
// again. After any save the launch pane reads the plan again, so the tab's points are the new sweep's.
//
// The form shows what the replies carry and computes nothing else: it turns the person's typing into the request
// (askedSweep) and the reply into words. The request names only the parts that changed, and of the generated axes only
// the axes that changed (null removes one), so an axis the person did not touch keeps its text exactly. A number goes
// out as the very text the person typed, and a number in a reply keeps its own text (ExactNumber, readReply), so 2.0
// stays a float and 9007199254740993 stays itself; a browser without JSON.rawJSON refuses, in words, any typed value it
// cannot carry exactly. sweeppane.js places the form (slotHtml, mount) and its "Edit sweep" button.
(function () {
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const andList = (xs) => (xs.length < 2 ? xs.join("") : xs.slice(0, -1).join(", ") + " and " + xs[xs.length - 1]);

  // ------------------------------------------------------------------ the words (pure)

  // The words Save shows while the editor holds changes that are not built, for a sweep in the kernel's source.
  const UNBUILT = "Your source has changes that are not built yet. Build or discard them first, because saving this " +
    "edit rewrites the source.";
  // The words Save shows while the editor's source follows a watched file, for a sweep in the kernel's source.
  const WATCHED = "Your source follows a file on your disk (Watch files), which would put its own text back over " +
    "this edit. Change the sweep in that file instead, or stop watching it first.";
  // The sweep's parts in a person's words, for the plan file's keys that win over a block's.
  const PART_WORDS = { points: "the named points", product: "the generated axes", max_points: "the most points",
                       draw: "the drawn points" };

  // A number that a JavaScript number would not carry as written: a whole number written as a decimal (2.0, 1e3), which
  // the plan holds as a float but JSON in a browser holds as the integer 2, or an integer past 2^53
  // (9007199254740993), which a browser rounds. It keeps its text, and goes out as that very text (JSON.rawJSON;
  // buildprofile.js stamps its req_id without parsing the body again). Only a browser with JSON.rawJSON makes one.
  class ExactNumber {
    constructor(text) { this.text = text; }
    // a browser without JSON.rawJSON holds one only to show it (the form is locked then: inexactWords), never to send
    toJSON() {
      if (!SENDS_EXACT) throw new Error(`This browser cannot send ${this.text} exactly.`);
      return JSON.rawJSON(this.text);
    }
  }
  const SENDS_EXACT = typeof JSON.rawJSON === "function";

  // The reply's keys that hold sweep values.
  const SWEEP_KEYS = ["sweep_before", "sweep_after", "block_sweep"];

  /** The reply's text as JSON, with each number in its sweep values that a JavaScript number would not carry as
   *  written kept an ExactNumber, so the form shows the plan's own text. A browser without JSON.rawJSON finds them by
   *  their place in the text (inexactNumbers), and the reply's `inexact` names them, so the form refuses to edit a
   *  sweep it would change. */
  function readReply(text) {
    const reply = JSON.parse(text);
    if (!reply || typeof reply !== "object") return reply;
    if (!SENDS_EXACT) {
      const found = inexactNumbers(text);
      reply.inexact = found.map((n) => n.text);
      if (!found.length) return reply;
      // each such number becomes a marked string in the text, which the reviver turns into an ExactNumber
      let marked = "", at = 0;
      for (const n of found) { marked += text.slice(at, n.start) + JSON.stringify(EXACT_MARK + n.text); at = n.end; }
      const exact = JSON.parse(marked + text.slice(at), (key, value) => (typeof value === "string" &&
        value.startsWith(EXACT_MARK) ? new ExactNumber(value.slice(EXACT_MARK.length)) : value));
      for (const key of SWEEP_KEYS) if (key in exact) reply[key] = exact[key];
      return reply;
    }
    const exact = JSON.parse(text, (key, value, context) => (typeof value === "number" && context &&
      typeof context.source === "string" && context.source !== String(value) ? new ExactNumber(context.source)
      : value));
    for (const key of SWEEP_KEYS) if (key in exact) reply[key] = exact[key];
    return reply;
  }

  // The mark of a number held as its text while a reply is read without JSON.rawJSON (no plan value starts with it).
  const EXACT_MARK = "\u0000exact:";

  /** The numbers in a reply's sweep values that a JavaScript number does not hold as written (2.0, -0.0,
   *  9007199254740993, 1e16), as written: a browser without JSON.rawJSON would send each back changed. */
  const inexactValues = (text) => inexactNumbers(text).map((n) => n.text);

  /** Those numbers with their place in the text: [{text, start, end}]. */
  function inexactNumbers(text) {
    const out = [], token = /"(?:[^"\\]|\\.)*"|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|[{}[\]:]/g;
    let depth = 0, key = null, last = null, m;
    while ((m = token.exec(text))) {
      const t = m[0];
      if (t === "{" || t === "[") depth++;
      else if (t === "}" || t === "]") depth--;
      else if (t === ":" && depth === 1) key = JSON.parse(last);
      else if (/^-?\d/.test(t) && depth > 1 && SWEEP_KEYS.includes(key) && String(Number(t)) !== t)
        out.push({ text: t, start: m.index, end: m.index + t.length });
      last = t;
    }
    return out;
  }

  /** The words that turn Show change and Save off when this browser would change values of the sweep it read, or "". */
  function inexactWords(read) {
    const list = read && Array.isArray(read.inexact) ? [...new Set(read.inexact)] : [];
    return list.length ? `This browser cannot edit this sweep without changing ${andList(list)}, so Show change and ` +
      "Save are off. Change it in the plan's text, or in a browser that keeps them (Chrome 114 or later)." : "";
  }

  // One value as the plan's text writes it: a word in quotes, a decimal with its point, true, 32.
  const valueText = (v) => (v instanceof ExactNumber ? v.text : typeof v === "string" ? JSON.stringify(v) : String(v));
  const sameValues = (a, b) => Array.isArray(a) && Array.isArray(b) && a.length === b.length &&
    a.every((v, i) => valueText(v) === valueText(b[i]));

  /** A number as typed (32, -1.5, 2.0, .5, +3, 1e3) -> {value} carried exactly as typed, or {error} in words. The text
   *  is first spelled as JSON spells a number (.5 is 0.5, +3 is 3, 007 is 7), which keeps its value and its kind. */
  function typedNumber(raw) {
    const m = /^([+-]?)(\d*)(\.?)(\d*)([eE][+-]?\d+)?$/.exec(raw);
    const text = (m[1] === "-" ? "-" : "") + (m[2].replace(/^0+(?=\d)/, "") || "0") +
      (m[3] ? "." + (m[4] || "0") : "") + (m[5] || "");
    const n = Number(text);
    if (!Number.isFinite(n)) return { error: `${raw} is too large a number.` };
    if (String(n) === text) return { value: n };
    if (SENDS_EXACT) return { value: new ExactNumber(text) };
    // without JSON.rawJSON a number goes out as JavaScript spells it: the same value only for an integer below 2^53
    // or a decimal that is not whole
    const whole = Number.isInteger(n);
    if (/[.eE]/.test(text) ? !whole : Number.isSafeInteger(n)) return { value: n };
    return { error: `This browser cannot send ${raw} exactly, so it would be saved as ${n}: change it in the ` +
             "plan's text instead." };
  }

  /** An axis's values as the form shows them for typing: "32, 64, 128", a word in quotes ("fast"), 2.0 as 2.0. */
  function valuesText(values) {
    return (Array.isArray(values) ? values : []).map(valueText).join(", ");
  }

  /** The values typed for an axis -> {values} or {error}. Values are separated by commas; a word in double quotes is
   *  that word, true and false are themselves, a number is a number, and any other bare word is a word. No text at
   *  all is no values. */
  function parseValues(text) {
    const s = String(text == null ? "" : text).trim();
    if (!s) return { values: [] };
    const values = [];
    const token = /\s*("(?:[^"\\]|\\.)*"|[^,]*?)\s*(,|$)/y;
    let at = 0;
    for (;;) {
      token.lastIndex = at;
      const m = token.exec(s);
      const raw = m[1];
      if (!raw) return { error: `"${s}" has an empty value between two commas.` };
      if (raw.startsWith('"')) {
        try { values.push(JSON.parse(raw)); }
        catch (e) { return { error: `${raw} is not a word in quotes.` }; }
      } else if (raw === "true" || raw === "false") values.push(raw === "true");
      else if (/^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(raw)) {
        const got = typedNumber(raw);
        if (got.error) return { error: got.error };
        values.push(got.value);
      }
      else if (/["\s]/.test(raw)) return { error: `${raw} needs double quotes around it to be one word.` };
      else values.push(raw);
      if (!m[2]) return { values };
      at = token.lastIndex;
    }
  }

  /** The sweep the form asks for, from what it first showed (`init`: {points, product, max}) and what it holds now
   *  (`now`: {points: [names checked], axes: [{name, text}], max: text}) -> {sweep} with only the parts that changed
   *  (null removes a part), or {error} in words. The generated axes go as a patch of only the axes that changed: an
   *  axis's new values, or null for an axis emptied, so an axis left as it was keeps its text exactly. */
  function askedSweep(init, now) {
    const sweep = {};
    if (JSON.stringify(now.points) !== JSON.stringify(init.points)) sweep.points = now.points.slice();
    const was = init.product || {};
    const product = {}, named = new Set();
    for (const axis of now.axes) {
      const name = String(axis.name || "").trim();
      const got = parseValues(axis.text);
      if (!name && !String(axis.text || "").trim()) continue;
      if (!name) return { error: "A new axis needs a name." };
      if (got.error) return { error: `The values of ${name}: ${got.error}` };
      const had = Object.prototype.hasOwnProperty.call(was, name);
      if (!got.values.length && !had) continue;
      if (named.has(name)) return { error: `The axis ${name} is named twice.` };
      named.add(name);
      if (!got.values.length) product[name] = null;
      else if (!had || !sameValues(got.values, was[name])) product[name] = got.values;
    }
    if (Object.keys(product).length) sweep.product = product;
    const maxText = String(now.max == null ? "" : now.max).trim();
    if (maxText && !/^\d+$/.test(maxText)) return { error: "The most points must be a whole number." };
    if (maxText !== (init.max == null ? "" : valueText(init.max))) {
      const got = maxText ? typedNumber(maxText) : { value: null };
      if (got.error) return { error: `The most points: ${got.error}` };
      sweep.max_points = got.value;
    }
    return { sweep };
  }

  /** The words for the lines below an in-file block that move: "Lines 20 and below move down by 2.", or "". */
  function movedWords(moved) {
    if (!moved || typeof moved.by !== "number" || !moved.by) return "";
    return `Lines ${moved.after_line} and below move ${moved.by > 0 ? "down" : "up"} by ${Math.abs(moved.by)}.`;
  }

  /** The other kernels a block's sweep reaches, in words, or "". */
  function alsoWords(names, kernelText) {
    const list = (Array.isArray(names) ? names : []).map((n) => (kernelText ? kernelText(n) : String(n)));
    return list.length ? `This block's sweep also applies to ${andList(list)}.` : "";
  }

  /** The parts of the sweep the plan file sets too, whose values win over the block's, in words, or "". */
  function overriddenWords(keys) {
    const list = (Array.isArray(keys) ? keys : []).map((k) => PART_WORDS[k] || String(k));
    if (!list.length) return "";
    return `The plan file also sets ${andList(list)}, and its ${list.length > 1 ? "values win" : "value wins"} over ` +
      "this block's.";
  }

  /** What the kernel's own block sets, when the plan file is the one edited and its settings win key by key, in words
   *  (the setting names stay out of it), or "". */
  function blockWords(block) {
    if (!block || typeof block !== "object" || !Object.keys(block).length) return "";
    const parts = [];
    for (const key of Object.keys(block)) {
      const v = block[key];
      if (key === "points") parts.push(Array.isArray(v) && v.length ? `the named points ${andList(v.map(String))}`
                                                                     : "no named points");
      else if (key === "product" && v && typeof v === "object") {
        const axes = Object.keys(v).map((k) => `${k} (${valuesText(v[k])})`);
        parts.push(`the generated ${axes.length > 1 ? "axes" : "axis"} ${andList(axes)}`);
      } else if (key === "max_points") parts.push(`the most points ${valueText(v)}`);
      else if (key === "draw") parts.push(`the drawn points ${inlineText(v)}`);
      else parts.push("other sweep settings");
    }
    return "The kernel's source sets its own sweep too, and the plan file's settings win over it, key by key. The " +
      `source sets ${andList([...new Set(parts)])}.`;
  }

  /** The diff a preview carries, as lines: each deleted line marked − with its old line number, each added line +
   *  with its new one, the context lines with both, and a gap mark where lines are left out between two hunks. */
  function diffHtml(diff) {
    let html = "", lastOld = null, lastNew = null;
    for (const d of Array.isArray(diff) ? diff : []) {
      const skipped = (d.old != null && lastOld != null && d.old > lastOld + 1) ||
        (d.new != null && lastNew != null && d.new > lastNew + 1);
      if (skipped) html += `<div class="sw-dl sw-dl-gap" aria-label="lines left out">⋯</div>`;
      const mark = d.kind === "del" ? "−" : d.kind === "add" ? "+" : "";
      const said = d.kind === "del" ? "removed" : d.kind === "add" ? "added" : "unchanged";
      html += `<div class="sw-dl sw-dl-${esc(d.kind)}" title="${said}"><span class="sw-dl-n">` +
        `${d.old == null ? "" : esc(d.old)}</span><span class="sw-dl-n">${d.new == null ? "" : esc(d.new)}</span>` +
        `<span class="sw-dl-m">${mark}</span><span class="sw-dl-t">${esc(d.text)}</span></div>`;
      if (d.old != null) lastOld = d.old;
      if (d.new != null) lastNew = d.new;
    }
    return `<div class="sw-diff">${html}</div>`;
  }

  /** A drawn-points table as the plan writes it inline: {seed = 7, count = 8, n = {range = [1, 64]}}. */
  function inlineText(v) {
    if (Array.isArray(v)) return "[" + v.map(inlineText).join(", ") + "]";
    if (v && typeof v === "object" && !(v instanceof ExactNumber))
      return "{" + Object.keys(v).map((k) => `${k} = ${inlineText(v[k])}`).join(", ") + "}";
    return valueText(v);
  }

  // ------------------------------------------------------------------ the form

  // The form of each kernel, by the Sweep tab's subject key: {key, name, fn, ctx, node, reading (when the read went
  // out), read (the read's reply: a preview of no change), readError, init, offered (the named points shown), preview
  // (the newest preview that changes nothing since), sent (the sweep that preview asked for), previewing, saving
  // (when each went out), edits (a count of the person's changes, so a preview that lands after one is dropped),
  // refusal, error (the form's own words about the typing), note (what the last save did), warn (what a failed save
  // left on disk)}.
  const FORMS = new Map();
  let watchingEditor = false;

  const now = () => (window.KElapsed ? KElapsed.now() : Date.now());
  const waitHtml = (words, since) => (window.KElapsed ? KElapsed.wait(esc(words), since) : esc(words));
  const ask = (body) => Panes.op("sweep_plan_edit", body, { parseJson: readReply })
    .catch((e) => ({ ok: false, stage: "unreachable", error: String((e && e.message) || e) }));
  const kernelText = (form, fn) => (form.ctx.kernelText ? form.ctx.kernelText(fn) : String(fn));
  // The reply that says where the edit goes and what else it reaches: the newest preview, else the read.
  const target = (form) => form.preview || form.read;
  const inFile = (form) => !!target(form) && target(form).where === "infile";
  // The page's source editor holds changes that are not built: the kernel on screen is the editor's.
  const editorUnbuilt = () => !!(window.LiveEdit && LiveEdit.isDirty && LiveEdit.isDirty());
  // The editor's source follows a file on the person's disk (Watch files, filewatch.js), paused or not: the serve
  // cannot see that watch, and the file's next sync would put its own text back over the edit.
  const editorWatched = () => {
    const st = window.FileWatch && FileWatch.state ? FileWatch.state() : null;
    return !!st && Array.isArray(st.entries) && st.entries.some((e) => e.tab != null);
  };

  /** Why Save is off now: the words for the editor's unbuilt changes or its watched file, "-" when it is off with
   *  nothing to say (no preview that changes the text, or a read, preview or save out), or "" when Save can be
   *  pressed. */
  function saveWhy(form) {
    if (inexactWords(form.read)) return inexactWords(form.read);
    if (inFile(form) && editorUnbuilt()) return UNBUILT;
    if (inFile(form) && editorWatched()) return WATCHED;
    if (form.reading || form.previewing || form.saving || !form.preview || form.preview.changed !== true) return "-";
    return "";
  }

  function isOpen(sub) { return !!sub && FORMS.has(sub.key); }

  /** The "Edit sweep" button, or "" while the form is open. */
  function buttonHtml(sub) {
    return isOpen(sub) ? "" : `<button type="button" class="sw-cancel" id="swEdit">Edit sweep</button>`;
  }
  /** Where the form goes in the tab's markup, or "" while it is closed. */
  function slotHtml(sub) { return isOpen(sub) ? `<div id="swEditSlot"></div>` : ""; }
  /** Before the tab paints: the field of a form the person is typing in, with its selection, or null. A repaint
   *  rewrites the tab, so mount puts the focus back where it was. */
  function focused() {
    const el = document.activeElement;
    if (!el || ![...FORMS.values()].some((f) => f.node.contains(el))) return null;
    return { el, start: el.selectionStart, end: el.selectionEnd };
  }
  /** After the tab paints: the form's own node, typing and all, in its slot, and the focus `kept` (focused) back. */
  function mount(sub, kept) {
    const slot = document.getElementById("swEditSlot");
    const form = sub ? FORMS.get(sub.key) : null;
    if (!slot || !form) return;
    slot.replaceWith(form.node);
    if (kept && form.node.contains(kept.el) && document.activeElement !== kept.el) {
      kept.el.focus({ preventScroll: true });
      if (kept.start != null && kept.el.setSelectionRange) kept.el.setSelectionRange(kept.start, kept.end);
    }
  }

  /** Open the form for the kernel on screen. `ctx`: {plan() -> {shapes (the plan's named points, generated ones left
   *  out), points (the points its evaluated sweep runs, or null with no sweep)}, kernelText, repaint (paints the
   *  tab)}. */
  function open(sub, ctx) {
    if (isOpen(sub)) return;
    const node = document.createElement("div");
    node.className = "sw-edit";
    node.setAttribute("role", "group");
    node.setAttribute("aria-label", "Edit sweep");
    node.innerHTML = `<div class="sw-edit-head"></div><fieldset class="sw-edit-fields"></fieldset>` +
      `<div class="sw-edit-out"></div>`;
    const form = { key: sub.key, name: sub.name, fn: sub.fn, ctx, node, reading: null, read: null, readError: null,
                   init: null, offered: [], preview: null, sent: null, previewing: null, saving: null, edits: 0,
                   refusal: null, error: "", note: "", warn: "" };
    FORMS.set(sub.key, form);
    node.addEventListener("click", (ev) => {
      const btn = ev.target.closest("button[data-se]");
      if (!btn || btn.disabled) return;
      const what = btn.dataset.se;
      if (what === "show") showChange(form);
      else if (what === "save") save(form);
      else if (what === "read") read(form);
      else if (what === "close") close(form);
    });
    // any change to the form drops the preview: Save writes only a change that was shown
    const changed = () => {
      form.edits++;
      form.error = "";
      form.preview = null;
      form.sent = null;
      paint(form);
    };
    node.addEventListener("input", changed);
    node.addEventListener("change", changed);
    if (!watchingEditor && window.LiveEdit && LiveEdit.onDirty) {
      watchingEditor = true;
      LiveEdit.onDirty(() => { for (const f of FORMS.values()) paint(f); });
    }
    read(form);
    ctx.repaint();
  }

  function close(form) {
    FORMS.delete(form.key);
    form.node.remove();
    form.ctx.repaint();
  }

  /** Read the sweep as the plan text defines it: a preview of no change, which says where the sweep lives and what
   *  it holds. `note` and `warn` keep the last save's words. After a save that stopped before it answered (`stopped`:
   *  the kernel's name), a read refused because the source on disk is not its last build says so in words. */
  async function read(form, note, warn, stopped) {
    form.reading = now();
    form.read = form.readError = form.preview = form.sent = form.refusal = null;
    form.error = "";
    form.note = note || "";
    form.warn = warn || "";
    paint(form);
    const r = await ask({ name: form.name, function: form.fn, sweep: {} });
    if (FORMS.get(form.key) !== form) return;
    form.reading = null;
    if (r && r.ok === true) {
      form.read = r;
      fillFields(form);
    } else {
      form.readError = r || { ok: false, error: "the serve did not answer" };
      form.node.querySelector(".sw-edit-fields").innerHTML = "";
      if (stopped && r && r.code === "unbuilt_source")
        form.warn += ` The saved source of ${stopped} holds a change that is not built, and building from the page ` +
          "puts the editor's text back over it.";
    }
    paint(form);
  }

  // The fields, from the read's sweep: built once per read, so a repaint never drops what the person typed.
  function fillFields(form) {
    const before = form.read.sweep_before || {};
    const plan = form.ctx.plan() || {};
    const shapes = Array.isArray(plan.shapes) ? plan.shapes : [];
    const named = Array.isArray(before.points) ? before.points : null;
    // the named points the plan has, and any its sweep names that the plan read did not list
    form.offered = shapes.concat((named || []).filter((n) => !shapes.includes(n)));
    // with no points named the sweep runs those its evaluation lists (every shape the plan declares)
    const runs = named || (Array.isArray(plan.points) ? plan.points : shapes);
    const checked = form.offered.filter((n) => runs.includes(n));
    const product = before.product && typeof before.product === "object" ? before.product : {};
    const max = before.max_points;
    form.init = { points: checked, product,
                  max: Number.isInteger(max) || max instanceof ExactNumber ? max : null };
    const points = form.offered.length ? form.offered.map((n) => `<label class="op-sect-check sw-edit-pt">` +
      `<input type="checkbox" data-se-point="${esc(n)}"${checked.includes(n) ? " checked" : ""}> ${esc(n)}</label>`)
      .join("") : `<span class="sw-why-not">The plan names no points of its own.</span>`;
    const axis = (name, values) => `<div class="sw-edit-axis">` + (name === null
      ? `<input type="text" class="sw-edit-name" data-se-name="" placeholder="new axis" aria-label="A new axis's name">`
      : `<span class="sw-edit-name" data-se-name="${esc(name)}">${esc(name)}</span>`) +
      `<input type="text" class="sw-edit-vals" data-se-vals="" value="${esc(valuesText(values))}" ` +
      `placeholder="${name === null ? "its values, such as 32, 64" : "no values: the axis is removed"}" ` +
      `aria-label="${esc(name === null ? "The new axis's values" : "The values of " + name)}"></div>`;
    const axes = Object.keys(product).map((k) => axis(k, product[k])).join("") + axis(null, []);
    const draw = before.draw != null ? `<div class="op-sect-bar sw-edit-row"><span class="sw-lead">Drawn points</span>` +
      `<code class="sw-edit-draw">${esc(inlineText(before.draw))}</code><span class="sw-why-not">kept as they are; ` +
      `change them in the plan's text</span></div>` : "";
    form.node.querySelector(".sw-edit-fields").innerHTML =
      `<div class="op-sect-bar sw-edit-row"><span class="sw-lead">Named points</span>${points}</div>` +
      `<div class="op-sect-bar sw-edit-row sw-edit-axes"><span class="sw-lead">Generated axes</span>` +
      `<span class="sw-why-not">every combination of their values is a point</span><div class="sw-edit-axlist">${axes}` +
      `</div></div>` +
      `<div class="op-sect-bar sw-edit-row"><span class="sw-lead" id="swEditMax">Most points</span>` +
      `<input type="text" inputmode="numeric" class="sw-edit-max" data-se-max="" size="5" ` +
      `value="${esc(form.init.max == null ? "" : valueText(form.init.max))}" placeholder="not set" ` +
      `aria-labelledby="swEditMax"></div>` + draw;
  }

  // What the form holds now, as askedSweep reads it.
  function formNow(form) {
    const node = form.node;
    const checked = new Set([...node.querySelectorAll("input[data-se-point]")].filter((i) => i.checked)
      .map((i) => i.dataset.sePoint));
    const axes = [...node.querySelectorAll(".sw-edit-axis")].map((row) => {
      const name = row.querySelector("[data-se-name]");
      return { name: name.tagName === "INPUT" ? name.value : name.dataset.seName,
               text: row.querySelector("[data-se-vals]").value };
    });
    const max = node.querySelector("input[data-se-max]");
    return { points: form.offered.filter((n) => checked.has(n)), axes, max: max ? max.value : "" };
  }

  async function showChange(form) {
    if (inexactWords(form.read)) return;
    const asked = askedSweep(form.init, formNow(form));
    form.refusal = null;
    form.note = "";
    form.preview = form.sent = null;
    form.error = asked.error || "";
    if (asked.error) { paint(form); return; }
    const edits = form.edits;
    form.previewing = now();
    paint(form);
    const r = await ask({ name: form.name, function: form.fn, sweep: asked.sweep });
    if (FORMS.get(form.key) !== form) return;
    form.previewing = null;
    // a change made while the preview was out: what it shows is no longer the form's
    if (form.edits === edits) {
      if (r && r.ok === true) { form.preview = r; form.sent = asked.sweep; }
      else form.refusal = r || { ok: false, error: "the serve did not answer" };
    }
    paint(form);
  }

  async function save(form) {
    if (saveWhy(form)) { paint(form); return; }
    const preview = form.preview;
    // the save's own kernel, as the press found it: its artifact (the editor's document), the navigation that showed
    // it, its name in words, its main model's key, and for an in-file edit the source the edit was shown against (the
    // editor's, which is clean: saveWhy)
    const own = { file: editorFile(), nav: window.KSubject && KSubject.navigation ? KSubject.navigation() : null,
                  kernel: kernelText(form, form.fn), key: window.LiveEdit && LiveEdit.mainDocKey ? LiveEdit.mainDocKey()
                    : null, text: preview.where === "infile" ? editorText() : null };
    form.saving = now();
    form.refusal = null;
    form.note = form.warn = "";
    paint(form);
    // an in-file save names the build it read, so a build of another version meanwhile is refused, not overwritten
    const r = await ask(Object.assign({ name: form.name, function: form.fn, sweep: form.sent,
                                        base_sha256: preview.base_sha256, save: true },
                                      preview.where === "infile" && preview.version_id
                                        ? { version_id: preview.version_id } : {}));
    const after = await afterSave(r, preview, own);
    if (FORMS.get(form.key) !== form) return;
    // whatever the answer, Save waits for the next preview
    form.preview = form.sent = null;
    form.saving = null;
    if (after.reread) { read(form, after.note, after.warn, after.stopped ? own.kernel : null); return; }
    form.refusal = after.refusal || null;
    form.note = after.note || "";
    form.warn = after.warn || "";
    paint(form);
  }

  // The reply of a save that stopped before it answered: cancelled, the serve unreachable, or a timeout.
  const STOPPED = ["cancelled", "unreachable", "timeout"];

  /** The work after a save's reply, which never depends on the form being open: the catalog read again, the kernel
   *  reloaded or its kept model synced, the plan read again, and for a failed in-file save the editor made to agree
   *  with the disk -> {note, warn, refusal, reread (the form reads the sweep again), stopped}. */
  async function afterSave(r, preview, own) {
    if (r && r.ok === true && r.saved === false) return { note: "The text was already this, so nothing was saved." };
    if (!(r && r.ok === true && r.saved === true)) {
      const refusal = r || { ok: false, stage: "unreachable", error: "the serve did not answer" };
      if (preview.where !== "infile") return { refusal };
      // a save that stopped before it answered may have written: the form reads the sweep again, and guesses nothing
      if (STOPPED.includes(refusal.stage))
        return { refusal, reread: true, stopped: true,
                 warn: `The save stopped before it answered, so the source of ${own.kernel} on disk may hold this ` +
                       "edit. The form reads the sweep again from the disk, and so does Show change." };
      return Object.assign({ refusal }, failedInFile(refusal, own));
    }
    // the reply's words describe the text after the edit (an in-file block's new lines)
    let note = `Saved to ${r.where_words || (r.where === "infile" ? "the kernel's source" : "the plan file")}` +
      (r.where === "infile" ? ", and built." : ".");
    if (r.broken === true) note += " The plan does not evaluate now: the Plan tab says why.";
    if (r.where === "infile") note += await showBuilt(r, own);
    // the plan read again, so the tab's points are the new sweep's, and the form's fields after it
    const LP = window.LaunchPanel;
    if (LP && LP.refresh) {
      LP.refresh();
      if (LP.ready) await Promise.resolve(LP.ready()).catch(() => { /* the form reads the sweep anyway */ });
    }
    return { note, reread: true };
  }

  // The artifact whose source the editor holds, the main source as the editor holds it, and that source given a new
  // text as a change that is not built (LiveEdit.putBack, as a kept draft is put back).
  const editorFile = () => (window.LiveEdit && LiveEdit.subject ? LiveEdit.subject().file : null);
  function editorText() {
    const key = window.LiveEdit && LiveEdit.mainDocKey ? LiveEdit.mainDocKey() : null;
    if (!window.SrcView) return null;
    return key && SrcView.textOf ? SrcView.textOf(key) : SrcView.getText();
  }
  function putBackMain(text) {
    if (!window.LiveEdit || !LiveEdit.putBack) return false;
    const bag = LiveEdit.sourceBag ? LiveEdit.sourceBag() : null;
    return LiveEdit.putBack({ [bag && bag.main != null ? bag.main : ""]: text });
  }
  // The navigation that showed the save's kernel still holds the screen (subject.js): no one has moved since the press.
  const ownsNav = (own) => !(window.KSubject && KSubject.ownsNavigation) || KSubject.ownsNavigation(own.nav);
  /** Whether the editor is, at this moment, the save's own: it shows the save's artifact, under the navigation of the
   *  press, with the text it held at the press. Every write into an editor asks this in the same turn as the write,
   *  never across an await, so a person who moved or typed meanwhile is never written over. */
  const editorIsOwn = (own) => editorFile() === own.file && ownsNav(own) && editorText() === own.text;

  /** A failed in-file save: the reply says what the source on disk holds (disk_holds), only once the save handed its
   *  text to the build, and the page never guesses it. No disk_holds, or "before", is a save that wrote nothing. A
   *  source on disk that is not its last build ("edit": this save's text; "other": another write's) goes into the
   *  editor as a change that is not built, from the reply's own copy (source_on_disk; source_on_disk_why says why one
   *  is left out), so the editor and the disk agree and the person sees it (unsaved work first). It is written only
   *  while the editor is still the save's own (editorIsOwn, asked in the same turn), so another kernel's editor or
   *  newer typing is never written over. -> {note} or {warn}, in words. */
  function failedInFile(r, own) {
    const k = own.kernel, holds = r.disk_holds;
    if (holds !== "edit" && holds !== "other")
      return { note: `Nothing was written, so the source of ${k} on disk is as it was.` };
    const differs = holds === "edit"
      ? `The sweep edit was written to the source of ${k}, but its build failed and the source could not be put ` +
        "back, so the source on disk is not its last build."
      : `The source of ${k} on disk was changed by another write, so it is not its last build.`;
    if (editorFile() !== own.file || !ownsNav(own))
      return { warn: `${differs} The page shows another kernel now, so no editor was changed, and a build of ${k} ` +
               "from its editor would write over that source." };
    if (editorText() !== own.text)
      return { warn: `${differs} The editor was typed in during the save, so it was left as it is and does not hold ` +
               "that source." };
    // the reply leaves out a source it cannot carry, and says why in words
    if (typeof r.source_on_disk !== "string")
      return { warn: `${differs} ${r.source_on_disk_why || "The reply did not carry that source."} Reload the page ` +
               "to see it." };
    if (!editorIsOwn(own) || !putBackMain(r.source_on_disk))
      return { warn: `${differs} The page could not put that source in the editor: reload the page to see it.` };
    return { warn: `${differs} That source is now in the editor as a change that is not built: build it, or discard ` +
             "it." };
  }

  /** A good in-file save's new build, shown as a successful build shows it (livebuild.js). The catalog is read again
   *  whatever the person did meanwhile, so the picker and the version rows hold the new version. Then, only if the
   *  editor is still the save's own after that read, the artifact is reloaded under the press's own navigation (app.js
   *  reloadKernel refuses it once anyone moved, and keeps typing made during the load, liveedit.js). When there was no
   *  reload, or it was superseded, the save's kept document is synced instead (syncAway). -> words to add to the
   *  note, or "". */
  async function showBuilt(r, own) {
    const A = window.AppLive, file = r.artifact || own.file;
    if (!A || !A.reloadKernel || !file) return " The page could not show the new build: reload the page.";
    const inline = r.artifact_json && typeof r.artifact_json === "object" && r.artifact_json.functions &&
      !Array.isArray(r.artifact_json_omits) ? r.artifact_json : undefined;
    try {
      if (A.refreshIndex) await A.refreshIndex(r.index, r.version_row, undefined, file);
      if (editorIsOwn(own) && await A.reloadKernel(file, inline, own.nav ? { navigation: own.nav } : undefined) !== false)
        return "";
    } catch (e) {
      return ` The page could not show the new build (${String((e && e.message) || e)}): reload the page.`;
    }
    return syncAway(r, own);
  }

  /** A good in-file save whose new build the page did not load, because the person moved or typed. The page keeps
   *  the save's document while it is away, and a load of a kept document reads its model as the person's edits over
   *  the new build (liveedit.js), so the old text would come back as an unbuilt change whose build undoes the save.
   *  So the document takes the new build's source, as the page loads it (data/<file>), as its clean base, but only
   *  while it holds no unbuilt change at all and still reads the text of the press (LiveEdit.rebaseClean asks both in
   *  the same turn as the write). A document with a change of its own is left as it is, with words. -> words to add
   *  to the note, or "". */
  async function syncAway(r, own) {
    const L = window.LiveEdit, k = own.kernel;
    // no document kept: the next load reads the new build
    if (!L || !L.rebaseClean || !L.cleanFor || !own.file || L.cleanFor(own.file) === null) return "";
    const left = ` The editor of ${k} holds a change that is not built, so it was left as it is: a build of it from ` +
      "the page would write over the saved sweep.";
    let data;
    try {
      const res = await fetch("data/" + (r.artifact || own.file), { cache: "no-cache" });
      if (!res.ok) return ` The page could not read the new build (HTTP ${res.status}): reload the page.`;
      data = await res.json();
    } catch (e) {
      return ` The page could not read the new build (${String((e && e.message) || e)}): reload the page.`;
    }
    const text = data && ((data.files && data.files[0] && data.files[0].orig_source) ?? data.orig_source);
    if (typeof text !== "string") return " The new build carries no source: reload the page.";
    return L.rebaseClean(own.file, own.text, text) ? "" : left;
  }

  // ------------------------------------------------------------------ painting

  const PAINTED = new WeakMap();
  // A part of the form written only when its markup changed: a field's blur repaints the form (its change event), and
  // a button rewritten between a press's mousedown and its mouseup would lose the press.
  function write(el, html) {
    if (PAINTED.get(el) !== html) { el.innerHTML = html; PAINTED.set(el, html); }
  }

  function paint(form) {
    const t = target(form);
    const where = t && t.where_words ? `, in ${esc(t.where_words)}` : "";
    write(form.node.querySelector(".sw-edit-head"), `<span class="sw-lead">Edit sweep</span>` +
      `<span class="sw-edit-where">The sweep of ${esc(kernelText(form, form.fn))}${where}.</span>` +
      `<button type="button" class="sw-cancel" data-se="close"${form.saving ? " disabled" : ""}>Close</button>`);
    form.node.querySelector(".sw-edit-fields").disabled = !!(form.saving || form.reading);
    write(form.node.querySelector(".sw-edit-out"), outHtml(form));
  }

  function outHtml(form) {
    if (form.reading) return `<div class="sw-edit-line">${waitHtml("Reading the sweep…", form.reading)}</div>`;
    if (form.readError)
      return `<div class="sw-refused">${esc(form.readError.error || "The sweep could not be read.")}</div>` +
        `<div class="op-sect-bar sw-edit-bar"><button type="button" class="sw-cancel" data-se="read">Try again` +
        `</button></div>` + (form.note ? `<div class="sw-edit-line sw-edit-note">${esc(form.note)}</div>` : "") +
        (form.warn ? `<div class="sw-edit-line sw-edit-warn">${esc(form.warn)}</div>` : "");
    const t = target(form);
    let html = "";
    for (const words of [alsoWords(t.also_applies_to, (fn) => kernelText(form, fn)),
                         overriddenWords(t.overridden_by_file)])
      if (words) html += `<div class="sw-edit-line sw-edit-reach">${esc(words)}</div>`;
    // the plan file is edited, and the kernel's own block sets sweep keys too: what the block sets
    const block = blockWords(t.block_sweep);
    if (block) html += `<div class="sw-edit-line sw-edit-reach sw-edit-block">${esc(block)}</div>`;
    const why = saveWhy(form);
    const busy = !!(form.previewing || form.saving || inexactWords(form.read));
    html += `<div class="op-sect-bar sw-edit-bar">` +
      `<button type="button" class="sw-cancel" data-se="show"${busy ? " disabled" : ""}>Show change</button>` +
      `<button type="button" class="sw-cancel sw-edit-save" data-se="save"${why ? " disabled" : ""}>Save</button>` +
      (why && why !== "-" ? `<span class="sw-why-not sw-edit-unbuilt">${esc(why)}</span>` : "") +
      (form.previewing ? `<span class="sw-why-not">${waitHtml("Working out the change…", form.previewing)}</span>`
        : "") +
      (form.saving ? `<span class="sw-why-not">${waitHtml(inFile(form) ? "Saving and building…" : "Saving…",
                                                          form.saving)}</span>` : "") + `</div>`;
    if (form.error) html += `<div class="sw-refused sw-edit-error">${esc(form.error)}</div>`;
    if (form.refusal)
      html += `<div class="sw-refused sw-edit-refused">${esc(form.refusal.error || "The serve refused this edit.")}` +
        `</div>`;
    if (form.note) html += `<div class="sw-edit-line sw-edit-note">${esc(form.note)}</div>`;
    if (form.warn) html += `<div class="sw-edit-line sw-edit-warn">${esc(form.warn)}</div>`;
    const p = form.preview;
    if (p && p.changed !== true)
      html += `<div class="sw-edit-line sw-edit-same">This leaves the text as it is, so there is nothing to save.</div>`;
    else if (p) {
      const moved = movedWords(p.lines_moved);
      html += (moved ? `<div class="sw-edit-line sw-edit-moved">${esc(moved)}</div>` : "") + diffHtml(p.diff);
    }
    return html;
  }

  const api = { UNBUILT, WATCHED, ExactNumber, valuesText, parseValues, readReply, askedSweep, movedWords, alsoWords,
                overriddenWords, blockWords, diffHtml, inlineText, inexactValues, afterSave, failedInFile, syncAway, isOpen,
                buttonHtml, slotHtml, focused, mount, open };
  if (typeof module === "object" && module && module.exports) module.exports = api;
  if (typeof window !== "undefined") window.KSweepEdit = api;
})();
