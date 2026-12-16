"use strict";
// window.KBookmarks: a person stars a state to come back to (serve/bookmarks.py; docs/EXPERIMENT_TREE.md "Bookmarks").
// ☆/★ on History rows and the look bar toggles it; a star's name is the state's label until renamed inline on the look
// bar. Yours only, per target. Read with the undo list (app.js loadUndo -> feed); writes POST /api/bookmark and repaint
// from the reply. A page with no serve status shows no stars. Fires "kscope:bookmarks" ({name}) after any change.
// list(file?), of(vid, file?), toggle(vid, file?), rename(vid, label, file?), starHtml (pure), barHtml(vid), enabled(),
// readStart(file) -> a token; feed(file, marks, token) drops a read when a write on that target started since.

(function () {
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const MAX_LABEL = 80;

  // The same in the bar, the B menu and History: its name, else the state's short name and time.
  function faceText(mark, name, when) {
    if (mark && mark.label) return String(mark.label);
    return String(name || "") + (when ? " · " + when : "");
  }

  /** PURE: the ☆/★ toggle of state `vid` (`mark`: its bookmark or null). */
  function starHtml(vid, mark, cls) {
    const on = !!mark;
    // A bookmark that comes with the kernel is everyone's, so the server keeps it: the star only shows it.
    if (on && mark.shared) return `<span class="bm-star bm-on bm-fixed${cls ? " " + cls : ""}" ` +
      `title="${esc(`“${mark.label}” comes with this kernel, so it stays bookmarked.`)}">★</span>`;
    const title = on ? (mark.label ? "Bookmarked as “" + mark.label + "”" : "Bookmarked") +
        ": click to remove the bookmark"
      : "Bookmark this state to come back to it";
    return `<button type="button" class="bm-star${on ? " bm-on" : ""}${cls ? " " + cls : ""}" ` +
      `data-bm="toggle" data-v="${esc(vid)}" aria-pressed="${on}" data-not-setting="a bookmark of this state" title="${esc(title)}" ` +
      `aria-label="${on ? "Remove bookmark" : "Bookmark this state"}">${on ? "★" : "☆"}</button>`;
  }

  // While editing, a text box holding the draft, so a bar repaint keeps it.
  function barPartHtml(vid, mark, editing, draft, shown) {
    if (!mark) return `<span class="bm-bar">${starHtml(vid, null)}</span>`;
    const face = mark.label || shown || (typeof KVName !== "undefined" ? KVName.short(vid) : String(vid).slice(0, 10));
    if (mark.shared) return `<span class="bm-bar">${starHtml(vid, mark)}<span class="bm-name bm-fixed" ` +
      `style="flex-basis:calc(${Math.min(face.length, 10)}ch + 6px)">${esc(face)}</span></span>`;
    const name = editing
      ? `<input type="text" class="bm-name-in" data-bm="name-in" data-v="${esc(vid)}" ` +
        `maxlength="${MAX_LABEL}" value="${esc(typeof draft === "string" ? draft : mark.label || "")}" ` +
        `placeholder="name it" aria-label="Bookmark name" ` +
        `title="Enter keeps the name, Esc drops the change">`
      : `<button type="button" class="bm-name${mark.label ? "" : " bm-unnamed"}" data-bm="rename" data-v="${esc(vid)}" ` +
        // an unnamed bookmark shows the state's short name: copy gives its id
        (mark.label ? "" : `data-vid="${esc(vid)}" `) +
        // the look bar grows the name from its first 10 characters (statebar.css; the face is monospace)
        `style="flex-basis:calc(${Math.min(face.length, 10)}ch + 6px)" ` +
        `title="${esc(mark.label ? "Rename this bookmark" : "Name this bookmark")}">${esc(face)}</button>`;
    return `<span class="bm-bar">${starHtml(vid, mark)}${name}</span>`;
  }

  // Writes go one at a time in order (a pending rename goes before ★), and a read's snapshot is dropped when a write
  // started or was pending since it began: the write's own reply is the truth. send(name, body) -> Promise<reply
  // null>.
  function createBookmarks(send, changed, failed) {
    const BY = new Map();
    // Per target: a write on one target never drops another's read.
    const GEN = new Map();       // name -> bumped when a write is asked for
    const PENDING = new Map();   // name -> writes asked for, not yet answered
    const gen = (name) => GEN.get(name) || 0;
    const pending = (name) => PENDING.get(name) || 0;
    let QUEUE = Promise.resolve();
    const list = (name) => BY.get(name) || [];
    // A target whose read answered no list (no person) or was never read.
    const known = (name) => BY.has(name) && !NOPERSON.has(name);
    const NOPERSON = new Set();
    const of = (name, vid) => list(name).find((m) => m && m.state === vid) || null;
    function put(name, marks) {
      if (!Array.isArray(marks)) {         // a read with no person: nobody can star
        if (NOPERSON.has(name)) return;
        NOPERSON.add(name);
        BY.delete(name);
        changed(name);
        return;
      }
      NOPERSON.delete(name);
      const next = Array.isArray(marks) ? marks.filter((m) => m && typeof m.state === "string") : [];
      if (JSON.stringify(next) === JSON.stringify(BY.get(name) || null)) return;
      BY.set(name, next);
      changed(name);
    }
    /** A read's token for target `name`, taken BEFORE it is sent. */
    const readStart = (name) => (pending(name) ? -1 : gen(name));
    /** A read's list -> fed (true), or dropped as older than a write. */
    function feed(name, marks, token) {
      if (!name) return false;
      if (token !== undefined && (token !== gen(name) || pending(name))) return false;
      put(name, marks);
      return true;
    }
    function write(name, body) {
      GEN.set(name, gen(name) + 1);
      PENDING.set(name, pending(name) + 1);
      const run = QUEUE.then(async () => {
        let j = null;
        try { j = await send(name, body); } catch (e) { j = null; }
        PENDING.set(name, pending(name) - 1);
        if (!j || !j.ok) { failed((j && j.error) || "the server did not answer"); return null; }
        put(name, j.bookmarks);
        return j;
      });
      QUEUE = run.catch(() => null);
      return run;
    }
    /** Star or unstar, as the star looked when it was clicked. */
    function toggle(name, vid) {
      return write(name, of(name, vid) ? { state: vid, remove: true } : { state: vid });
    }
    /** A new name for a starred state; never stars one (the server agrees). */
    function rename(name, vid, label) {
      const l = String(label || "").trim().slice(0, MAX_LABEL);
      const m = of(name, vid);
      if (!m || !l || l === m.label) return Promise.resolve(null);
      return write(name, { state: vid, label: l, rename: true });
    }
    return { list, of, known, feed, readStart, toggle, rename, gen };
  }

  if (typeof module === "object" && module.exports)
    module.exports = { starHtml, barPartHtml, faceText, createBookmarks, MAX_LABEL };
  if (typeof document === "undefined" || typeof window === "undefined") return;

  const nameOf = (f) => String(f || "").replace(/\.json$/, "");
  const curFile = () => {
    const c = window.KSubject && KSubject.current ? KSubject.current() : null;
    return c && c.file ? c.file : null;
  };
  let EDIT = null;               // the state whose name is being edited
  let DRAFT = null;              // what was typed in its box (null: nothing yet)

  // A serve answers and its read named your bookmarks.
  function enabled(file) {
    const A = window.AppLive;
    return !!(A && A.canWork && A.canWork()) && CORE.known(tgt(file));
  }
  /** A bookmark's face (faceText): its name, else the state's short name
   *  and time. */
  function face(mark) {
    if (!mark) return "";
    const A = window.AppLive;
    const name = A && A.stateName ? A.stateName(mark.state)
      : (typeof KVName !== "undefined" ? KVName.short(mark.state) : String(mark.state).slice(0, 10));
    const v = A && A.versions ? (A.versions() || []).find((x) => x && x.id === mark.state) : null;
    // the state's own time, else the star's: fmt.js's one compact stamp, in the reader's clock
    const when = fmtWhenShort(v && v.created_at) || fmtWhenShort(mark.t);
    return faceText(mark, name, when);
  }
  function fire(name) {
    if (window.KStateBar && KStateBar.repaint) KStateBar.repaint();
    // History keeps exactly four listeners (tests/test_history_ui.py): repaint it from here.
    if (window.HistoryPane && HistoryPane.render) HistoryPane.render();
    document.dispatchEvent(new CustomEvent("kscope:bookmarks", { detail: { name } }));
  }
  async function send(name, body) {
    if (!window.Panes || !Panes.httpPost) return null;
    const r = await Panes.httpPost("api/bookmark", Object.assign({ name }, body));
    return r && r.json;
  }
  const CORE = createBookmarks(send, fire, (why) => {
    if (window.KStateBar && KStateBar.toast)
      KStateBar.toast("Bookmark not saved: " + why, { kind: "bad" });
  });
  const tgt = (file) => nameOf(file || curFile());
  const list = (file) => CORE.list(tgt(file));
  const of = (vid, file) => CORE.of(tgt(file), vid);
  /** The list a read answered (undo_list's `bookmarks`); `token` is
   *  readStart() taken before that read was sent. */
  const feed = (file, marks, token) => CORE.feed(nameOf(file), marks, token);
  const readStart = (file) => CORE.readStart(tgt(file));
  const toggle = (vid, file) => (tgt(file) ? CORE.toggle(tgt(file), vid) : Promise.resolve(null));
  const rename = (vid, label, file) =>
    (tgt(file) ? CORE.rename(tgt(file), vid, label) : Promise.resolve(null));
  function barHtml(vid) {
    if (!vid || !enabled()) return "";
    const m = of(vid);
    return barPartHtml(vid, m, EDIT === vid, EDIT === vid ? DRAFT : null, face(m));
  }

  // ---- the inline rename (the look bar's name) ----------------------------
  function startEdit(vid) {
    EDIT = vid;
    DRAFT = null;
    fire(nameOf(curFile()));
    const inp = document.querySelector('.bm-name-in[data-v="' + CSS.escape(vid) + '"]');
    if (inp) { inp.focus(); inp.select(); }
  }
  function endEdit(save) {
    const vid = EDIT, typed = DRAFT;
    EDIT = null;
    DRAFT = null;
    if (save && vid && typed != null) rename(vid, typed).then((r) => { if (!r) fire(nameOf(curFile())); });
    else fire(nameOf(curFile()));
    const b = vid && document.querySelector('.bm-name[data-v="' + CSS.escape(vid) + '"]');
    if (b) b.focus();
  }

  // One click listener for every star on the page.
  document.addEventListener("click", (e) => {
    const t = e.target && e.target.closest ? e.target.closest("[data-bm]") : null;
    if (!t) return;
    const k = t.dataset.bm;
    if (k === "toggle") {
      e.preventDefault();
      // the keyboard stays on the star after the repaint (bar or History)
      const where = t.closest("#ksStateBar") ? "#ksStateBar" : t.closest("#hsBody") ? "#hsBody" : null;
      const vid = t.dataset.v;
      toggle(vid).then(() => {
        const n = where && document.querySelector(where + ' [data-bm="toggle"][data-v="' + CSS.escape(vid) + '"]');
        if (n) n.focus();
      });
    }
    else if (k === "rename") { e.preventDefault(); startEdit(t.dataset.v); }
  });
  // On the window, capturing: before the page's own Esc leaves look mode.
  window.addEventListener("keydown", (e) => {
    const t = e.target;
    if (!t || !t.classList || !t.classList.contains("bm-name-in")) return;
    if (e.key !== "Enter" && e.key !== "Escape") return;
    e.preventDefault();
    e.stopImmediatePropagation();
    endEdit(e.key === "Enter");
  }, true);
  // what is typed is kept here: a bar repaint redraws the box from it
  document.addEventListener("input", (e) => {
    const t = e.target;
    if (EDIT && t && t.classList && t.classList.contains("bm-name-in") && t.dataset.v === EDIT)
      DRAFT = t.value;
  });
  // A repaint that swaps the box (the new one gets focus at once) is not leaving it.
  document.addEventListener("focusout", (e) => {
    const t = e.target;
    if (!(EDIT && t && t.classList && t.classList.contains("bm-name-in"))) return;
    setTimeout(() => {
      const a = document.activeElement;
      if (EDIT && !(a && a.classList && a.classList.contains("bm-name-in"))) endEdit(true);
    }, 0);
  });
  // a new subject ends an edit
  document.addEventListener("kscope:subject", () => { if (EDIT) { EDIT = null; DRAFT = null; } });

  // Theme tokens only.
  const css = `
.bm-star{font:inherit;line-height:1;background:none;border:0;padding:0 2px;cursor:pointer;
  color:var(--muted);border-radius:3px}
.bm-star.bm-on{color:var(--warn)}
.bm-star:hover{color:var(--warn)}
.bm-star:focus-visible,.bm-name:focus-visible{outline:2px solid var(--accent);outline-offset:1px}
.bm-star.bm-fixed{cursor:default}
.bm-name.bm-fixed{cursor:default;border-bottom:0}
.et-row .bm-star:not(.bm-on){opacity:.4}
.et-row:hover .bm-star,.et-row:focus-within .bm-star{opacity:1}
.bm-bar{display:inline-flex;align-items:center;gap:2px}
.bm-name{font:inherit;font-family:var(--mono);background:none;border:0;padding:0 3px;cursor:text;
  color:var(--fg);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;
  border-bottom:1px dotted var(--muted)}
.bm-name.bm-unnamed{color:var(--muted)}
.bm-name-in{font:inherit;font-family:var(--mono);width:14em;max-width:40vw;padding:0 4px;
  color:var(--fg);background:var(--bg);border:1px solid var(--accent);border-radius:4px}
.kp-group{padding:3px 12px 1px;color:var(--muted);font-size:.9em}
.kp-bm{display:flex;align-items:stretch}
.kp-bm .kp-item:first-child{flex:1 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis}
.kp-bm .kp-look{flex:none;color:var(--muted)}
.kp-sep{border-top:1px solid var(--border);margin:3px 0}
`;
  const st = document.createElement("style");
  st.id = "bm-css";
  st.textContent = css;
  (document.head || document.documentElement).appendChild(st);

  window.KBookmarks = { list, of, toggle, rename, feed, readStart, starHtml, barPartHtml, barHtml,
                        face, faceText,
                        enabled, editing: () => EDIT };
})();
