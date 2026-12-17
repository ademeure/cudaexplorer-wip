"use strict";
// The header breadcrumb: project, target, kernel and version segments. The project segment is the kernel search's
// button (#ksPickBtn): the magnifier and the project's name in one box, and picker.js opens its panel from it. The
// "kernel" chip is the __global__ function (the choices provider's level stays "function"). The crumb renders from
// kscope:subject and navigates by KSubject.navigate; app.js provides the target, function and version choices for its
// one menu. A segment goes live only when its level lists choices: a chip that opens nothing would be dishonest. A
// version row shows only what its descriptor records. Bounds: chrome built once, listeners once, at most MAX_MENU_ROWS
// rows per menu (and it says when it cut), hidden under body.ks-mobile. Pure helpers export through CJS.

(function () {
  const MAX_MENU_ROWS = 200;       // rows PAINTED per menu open, then it says so
  // `level` is the choices-provider vocabulary, `name` is what the chip says.
  const SEGDEF = [{ level: "project", name: "project" },
                  { level: "target", name: "target" },
                  { level: "function", name: "kernel" },
                  { level: "version", name: "version" }];
  const LEVELS = SEGDEF.map((s) => s.level);
  // The levels the crumb's own menu lists; the project segment opens the kernel search instead.
  const MENU_LEVELS = ["target", "function", "version"];

  // `_Z9layernormPfS_` reads `layernorm(…)`, as the picker does (FnNames.label, which reads namespaces and -rdc's
  // file-local names too); the mangled symbol rides the title. The rule below stands in where FnNames is not loaded.
  function fnFace(fn) {
    if (typeof window !== "undefined" && window.FnNames && fn) return window.FnNames.label(String(fn));
    const m = /^_Z(\d+)/.exec(fn || "");
    if (!m) return fn || "";
    const start = m[0].length, len = +m[1];
    const name = String(fn).slice(start, start + len);
    if (!len || name.length < len) return fn;
    return name + (fn[start + len] === "I" ? /* not a wait: an abbreviated value or static text. */ "<…>" : "") + /* not a wait: an abbreviated value or static text. */ "(…)";
  }

  /** ISO timestamp -> a short relative age, else the date part.
   *  Unparseable -> "". */
  function relTime(iso, nowMs) {
    const t = Date.parse(iso || "");
    if (!isFinite(t)) return "";
    const s = Math.max(0, ((nowMs != null ? nowMs : Date.now()) - t) / 1000);
    if (s < 60) return "just now";
    if (s < 3600) return Math.floor(s / 60) + "m ago";
    if (s < 86400) return Math.floor(s / 3600) + "h ago";
    if (s < 45 * 86400) return Math.floor(s / 86400) + "d ago";
    // the date in the reader's clock, as the "ago" above counts it
    return (typeof fmtWhenFull === "function" && fmtWhenFull(iso) || String(iso)).slice(0, 10);
  }

  // Only what the descriptor records: no stats block means the time alone (absence, never zeros).
  function versionMeta(v, nowMs) {
    const parts = [];
    const t = relTime(v && v.created_at, nowMs);
    if (t) parts.push(t);
    const st = (v && v.stats) || {};
    if (typeof st.n_instructions === "number")
      parts.push(st.n_instructions + " SASS");
    if (typeof st.source_lines === "number")
      parts.push(st.source_lines + (st.source_lines === 1 ? " line" : " lines"));
    return parts.join(" · ");
  }

  // A null coordinate reads as an em dash. kernel (the file stem) is for pure-API callers: the crumb would duplicate target.
  function segModel(cur) {
    const c = cur || {};
    const seg = (v, clip, face) => ({
      label: v ? (clip && String(face || v).length > clip
        ? String(face || v).slice(0, clip) + /* not a wait: an abbreviated value or static text. */ "…" : String(face || v)) : "—",
      title: v ? String(v) : "",
    });
    const stem = c.file ? String(c.file).replace(/\.json$/, "") : null;
    // the project by the name a person reads ("default project" for the stored id "scratch", subject.js)
    const subj = typeof KSubject !== "undefined" ? KSubject : require("./subject.js");
    return {
      project: seg(c.project && subj.projectName(c.project), 24),
      target: seg(c.target, 24),
      kernel: seg(stem, 24),
      function: seg(c.kernel, 28, fnFace(c.kernel)),
      // Its short name (vname.js); the full id rides the title.
      version: seg(c.version, 0, c.version && typeof KVName !== "undefined"
        ? KVName.short(c.version) : c.version && String(c.version).slice(0, 10)),
    };
  }

  // Plain LCS line diff: rows [op, text], op " "
  // "-"
  // "+". Above cap lines a side, a whole-file replace that says so. Pure.
  function diffLines(aText, bText, cap) {
    const A = String(aText == null ? "" : aText).split("\n");
    const B = String(bText == null ? "" : bText).split("\n");
    cap = cap || 1500;
    if (A.length > cap || B.length > cap) {
      return { capped: true,
               rows: A.map((l) => ["-", l]).concat(B.map((l) => ["+", l])) };
    }
    const n = A.length, m = B.length;
    // This backtracks, so rolling rows are not enough; 1500^2 Int32 is ~9 MB worst case.
    const W = m + 1;
    const L = new Int32Array((n + 1) * W);
    for (let i = n - 1; i >= 0; i--)
      for (let j = m - 1; j >= 0; j--)
        L[i * W + j] = A[i] === B[j]
          ? L[(i + 1) * W + j + 1] + 1
          : Math.max(L[(i + 1) * W + j], L[i * W + j + 1]);
    const rows = [];
    let i = 0, j = 0;
    while (i < n && j < m) {
      if (A[i] === B[j]) { rows.push([" ", A[i]]); i++; j++; }
      else if (L[(i + 1) * W + j] >= L[i * W + j + 1]) rows.push(["-", A[i++]]);
      else rows.push(["+", B[j++]]);
    }
    while (i < n) rows.push(["-", A[i++]]);
    while (j < m) rows.push(["+", B[j++]]);
    return { capped: false, rows };
  }

  // Read off the same rows its menu lists: the short name of the version on screen. A scratch kernel asserts no
  // version: say what the list holds rather than a dash, but only once the working state is known (rows.settling: the
  // serve has not said yet), so the face never reads "2 saved" for a moment before the name.
  function versionFace(rows) {
    rows = Array.isArray(rows) ? rows : [];
    if (!rows.length || (rows.settling && !rows.some((r) => r && r.current))) return { label: "—", title: "" };
    const cur = rows.find((r) => r && r.current);
    // a row that names its version reads as its short name (vname.js)
    const short = cur && cur.vid
      ? (typeof KVName !== "undefined" ? KVName.short(cur.vid)
        : String(cur.vid).slice(0, 10)) : null;
    if (cur) return { label: String(short || cur.face || cur.label),
                      title: String(cur.title || cur.label) };
    const n = rows.length;
    return { label: n + " saved",
             title: n + " saved version" + (n === 1 ? "" : "s") +
                    "; none is marked as the one on screen" };
  }

  const API = { segModel, fnFace, relTime, versionMeta, versionFace,
                diffLines, MAX_MENU_ROWS, LEVELS };
  if (typeof module === "object" && module.exports) module.exports = API;
  if (typeof document === "undefined" || typeof window === "undefined")
    return;                        // node lift-and-run: the pure half only

  const header = document.querySelector("header");
  const h1 = header && header.querySelector("h1");
  if (!header || !h1 || !window.Panes) return;   // not the index chrome

  const esc = Panes.esc;
  Panes.injectCss("ks-crumb-css", `
#ksCrumb{display:inline-flex;align-items:center;gap:.15rem;position:relative;
  font-size:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1)));white-space:nowrap}
.ks-crumb-seg{background:none;border:0;color:inherit;cursor:pointer;
  font:inherit;padding:1px 3px;border-radius:3px;max-width:16em;
  overflow:hidden;text-overflow:ellipsis}
.ks-crumb-seg:hover:not([disabled]){background:var(--ch-hover)}
.ks-crumb-seg[disabled]{cursor:default;opacity:.75}
.ks-crumb-lbl{opacity:.5;user-select:none}
.ks-crumb-lbl:not(:first-child){margin-left:.5em}
#ksCrumbMenu{position:absolute;top:100%;left:0;z-index:60;
  max-width:min(72em, calc(100vw - 16px));max-height:60vh;overflow-y:auto;
  background:var(--panel);border:1px solid var(--ch-pop-line);
  border-radius:4px;box-shadow:var(--ch-shadow);padding:2px}
.ks-crumb-rowwrap{display:flex;align-items:baseline;gap:.4em;
  border-radius:3px;padding-right:4px;cursor:pointer}
.ks-crumb-rowwrap:hover{background:var(--ch-hover)}
.ks-crumb-row{display:block;flex:1 1 auto;min-width:0;text-align:left;
  background:none;border:0;color:inherit;cursor:pointer;font:inherit;
  padding:2px 8px;border-radius:3px;overflow:hidden;text-overflow:ellipsis;
  white-space:nowrap}
.ks-crumb-row:focus-visible{outline-offset:-2px}
.ks-crumb-row.ks-cur{box-shadow:inset 2px 0 0 var(--accent)}
.ks-crumb-head{opacity:.6;font-size:max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1)));
  text-transform:uppercase;letter-spacing:.04em;padding:5px 9px 1px}
.ks-crumb-head.ks-crumb-rule{padding:0;margin:4px 6px;border-top:1px solid var(--ch-line)}
.ks-crumb-meta{flex:0 0 auto;opacity:.55;font-size:max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1)));white-space:nowrap}
.ks-crumb-act{flex:0 0 auto;font:inherit;font-size:max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1)));color:inherit;
  background:none;border:1px solid var(--ch-line);border-radius:3px;
  cursor:pointer;padding:0 5px;opacity:.8}
.ks-crumb-act:hover{background:var(--ch-hover);opacity:1}
.ks-crumb-cut{opacity:.6;padding:2px 8px}
body.ks-mobile #ksCrumb{display:none}
/* the #func select retires from the DESKTOP chrome exactly like the
   kernel select (style.css .ks-kernel-native): state carrier + phone
   picker only — the crumb's function segment is the desktop surface */
body:not(.ks-mobile) .ks-func-native{display:none}`);

  // ---------------------------------------------------- chrome, built once
  const host = document.createElement("nav");
  host.id = "ksCrumb";
  host.setAttribute("aria-label", "subject");
  const SEGS = {}, LBLS = {};
  // The search button's name is a text node after its icon, so the button's textContent stays the bare name.
  const searchName = document.createTextNode("—");
  SEGDEF.forEach(({ level: lvl, name }) => {
    // A sibling span, so the button's textContent stays the bare coordinate tests compare.
    const l = document.createElement("span");
    l.className = "ks-crumb-lbl";
    l.textContent = name;          // chrome.css draws the › between segments
    host.appendChild(l);
    LBLS[lvl] = l;
    const b = document.createElement("button");
    b.type = "button";
    b.className = "ks-crumb-seg";
    b.dataset.level = lvl;
    if (lvl === "project") {
      // picker.js sets what it opens (aria-haspopup, aria-controls, aria-expanded)
      b.id = "ksPickBtn";
      if (window.KIcons) b.innerHTML = KIcons.svg("search", { size: 14 });
      b.appendChild(searchName);
    } else {
      b.setAttribute("aria-controls", "ksCrumbMenu");
      b.setAttribute("aria-expanded", "false");
      b.textContent = "—";
      b.title = "";
    }
    if (lvl === "version" || lvl === "function") {
      // render() enables it when the provider lists choices for it
      b.disabled = true;
    }
    host.appendChild(b);
    SEGS[lvl] = b;
  });
  // No kernel: the dashes step aside for one muted label after the search button; the segments stay in the DOM.
  const none = document.createElement("span");
  none.className = "ks-crumb-nokernel";
  none.textContent = "no kernel open";
  host.appendChild(none);
  // The search button reads the project's name, or "Search" while no kernel is open. Its label says what it opens
  // ("select projects & search kernels").
  function paintSearch(m) {
    const noKernel = host.classList.contains("ks-crumb-none");
    searchName.data = noKernel ? "Search" : m.project.label;
    const label = noKernel ? "Select projects & search kernels"
      : `Select projects & search kernels (project: ${m.project.title || "—"})`;
    SEGS.project.setAttribute("aria-label", label);
    SEGS.project.title = label;
  }
  // data-settling: the faces still wait for the subject or for which version is working, so chrome.js keeps the
  // header's words until they land rather than refit at each step.
  host.toggleAttribute("data-settling", true);
  const syncNone = () => {
    const none = !!(window.KSubject && KSubject.none && KSubject.none());
    host.classList.toggle("ks-crumb-none", none);
    if (none) host.removeAttribute("data-settling");
    paintSearch(segModel(window.KSubject && KSubject.current ? KSubject.current() : {}));
  };
  syncNone();
  document.addEventListener("kscope:nokernel", syncNone);
  const menu = document.createElement("div");
  menu.id = "ksCrumbMenu";
  menu.hidden = true;
  host.appendChild(menu);
  // DOM order is visual order, so Tab reads the header left to right: the crumb goes after the brand, the Tooltips pill
  // and its box, which sits right behind the pill so that Tab walks from the pill into the open box.
  let at = h1;
  for (const id of ["ksTipsBtn", "ksTipsBox"]) {
    const el = document.getElementById(id);
    if (el && el.previousElementSibling === at) at = el;
  }
  at.after(host);

  // ------------------------------------------------------------- behavior
  let CHOICES = null;              // app.js: (level, cur) => [{label, coords, current, meta?, act?}]
  let PREVIEW = null;              // app.js: (actId, coords) => void — the version preview
  let ROWS = [];                   // the coords behind the OPEN menu's rows
  let OPENER = null;
  let MENU_LEVEL = null;           // the open menu's level
  let MENU_STATE = null;           // the subject and choices behind the open rows
  let LASTV = null;                // the version face last named, {key: file and look, label, title}

  function menuState(cur, choices) {
    const c = cur || {};
    return JSON.stringify([[c.file, c.project, c.target, c.kernel, c.version, c.look, c.func],
      choices.slice(0, MAX_MENU_ROWS), choices.length]);
  }

  function closeMenu(restore = false) {
    menu.hidden = true; ROWS = [];
    OPENER?.setAttribute("aria-expanded", "false");
    if (restore && OPENER?.isConnected) OPENER.focus({ preventScroll: true });
    OPENER = null;
  }

  document.addEventListener("kscope:palette-open", () => {
    if (!menu.hidden) closeMenu(menu.contains(document.activeElement));
  });

  function openMenu(level) {
    const cur = window.KSubject ? KSubject.current() : {};
    const all = (CHOICES && CHOICES(level, cur)) || [];
    if (!all.length) { closeMenu(); return; }
    ROWS = all.slice(0, MAX_MENU_ROWS);
    MENU_LEVEL = level;
    MENU_STATE = menuState(cur, all);
    // Rows that carry a head (a target's chapter) are listed under it; a row whose head is empty after a headed one
    // starts a section of its own, set apart by a rule.
    const heads = ROWS.some((r) => r.head);
    menu.innerHTML = ROWS.map((r, i) =>
      (heads && (i === 0 || r.head !== ROWS[i - 1].head)
        ? `<div class="ks-crumb-head${r.head ? "" : " ks-crumb-rule"}">${esc(r.head || "")}</div>` : "") +
      `<div class="ks-crumb-rowwrap">` +
      // Beside the row button, never inside it: the button's text stays the exact label.
      (r.face ? `<span class="ks-crumb-face">${esc(r.face)}</span>` : "") +
      `<button type="button" class="ks-crumb-row${r.current ? " ks-cur" : ""}"` +
      ` data-i="${i}"` +
      ` title="${esc(r.title || r.label)}">${esc(r.label)}</button>` +
      (r.meta ? `<span class="ks-crumb-meta">${esc(r.meta)}</span>` : "") +
      // The action's explanation is help; its bare name would echo the label.
      (r.act ? `<button type="button" class="ks-crumb-act" data-i="${i}"` +
        ` data-act="${esc(r.act)}"` +
        (r.actTitle ? ` title="${esc(r.actTitle)}" data-tip="help"` : "") +
        `>${esc(r.act)}</button>` : "") +
      `</div>`
    ).join("") + (all.length > ROWS.length
      ?  `<div class="ks-crumb-cut">${/* not a wait: truncated text or a range. */ "…"}and ${all.length - ROWS.length} more ` +
        `(the picker lists everything)</div>` : "");
    // Fixed, not absolute: the crumb clips its segments, which would cut an absolute menu too.
    menu.hidden = false;
    Panes.placePop(SEGS[level], menu, { gap: 0 });
    OPENER?.setAttribute("aria-expanded", "false");
    OPENER = SEGS[level];
    OPENER.setAttribute("aria-expanded", "true");
    (menu.querySelector(".ks-crumb-row.ks-cur") || menu.querySelector(".ks-crumb-row"))?.focus({ preventScroll: true });
  }

  function render(detail) {
    // Working-state metadata also repaints the faces. Keep an unchanged menu and its focus, but close stale rows.
    if (!menu.hidden && MENU_STATE !== menuState(detail, (CHOICES && CHOICES(MENU_LEVEL, detail || {})) || []))
      closeMenu(menu.contains(document.activeElement));
    const m = segModel(detail);
    // A title only when the face does not show the value whole.
    const tipIf = (el, face, v) => {
      el.title = v && face !== v ? el.getAttribute("aria-label") : "";
      // tooltips.js contract.
      if (!el.title) el.removeAttribute("data-kstip");
    };
    paintSearch(m);
    SEGDEF.forEach(({ level: lvl, name }) => {
      if (lvl === "project") return;
      SEGS[lvl].textContent = m[lvl].label;
      const label = name + ": " + (m[lvl].title || "—");
      SEGS[lvl].setAttribute("aria-label", label);
      tipIf(SEGS[lvl], m[lvl].label, m[lvl].title);
    });
    // the target face upgrades to the catalog's own label when it has one
    const ts = (CHOICES && CHOICES("target", detail || {})) || [];
    const tcur = ts.find((r) => r.current);
    if (tcur && tcur.label) {
      SEGS.target.textContent = tcur.label;
      tipIf(SEGS.target, tcur.label, m.target.title);
    }
    // the kernel that lives only in this page (browserkernel.js) goes by the name it was shown under, never by its
    // reserved subject
    if (window.KBrowserKernel && detail && detail.file === KBrowserKernel.FILE && KBrowserKernel.label())
      SEGS.target.textContent = KBrowserKernel.label();
    // A chip that opens nothing would be a lie.
    const fs = (CHOICES && CHOICES("function", detail || {})) || [];
    SEGS.function.disabled = !fs.length;
    const vs = (CHOICES && CHOICES("version", detail || {})) || [];
    // The working-state read decides which row opens the working copy. Wait for that answer before offering rows.
    SEGS.version.disabled = !vs.length || !!vs.settling;
    // Target and kernel are one name with nothing to choose: say it once.
    const same = !!m.function.title && SEGS.target.textContent === SEGS.function.textContent &&
      fs.length <= 1;
    SEGS.function.classList.toggle("ks-crumb-dup", same);
    LBLS.function.classList.toggle("ks-crumb-dup", same);
    if (same) {
      const t = "target and kernel: " + (m.target.title || m.function.title);
      SEGS.target.setAttribute("aria-label", t);
    }
    // The face is the menu's current row (the working state, or the one looked at), the same one the steps menu
    // marks. With none, an asserted version keeps its face, and otherwise it says what the list holds, not a dash.
    // While the serve has not said which state is working (vs.settling), the face it last named for the same file and
    // the same view stays: the working copy, or the one saved version looked at. A move between them shows the dash
    // until the answer comes, never the other one's name.
    if (vs.length && (vs.some((r) => r && r.current) || !(detail && detail.version))) {
      const key = ((detail && detail.file) || "") + "\u0000" + ((detail && detail.look) || "");
      const held = vs.settling && !vs.some((r) => r && r.current) && LASTV && LASTV.key === key;
      const vf = held ? LASTV : versionFace(vs);
      SEGS.version.textContent = vf.label;
      SEGS.version.setAttribute("aria-label", "version: " + (vf.title || vf.label));
      SEGS.version.title = vf.title;
      if (!held && vf.label !== "—") LASTV = { key, label: vf.label, title: vf.title };
    }
    host.toggleAttribute("data-settling", !(detail && detail.file) ||
      (!!vs.settling && !vs.some((r) => r && r.current) && SEGS.version.textContent === "—"));
  }

  document.addEventListener("kscope:subject", (e) => render(e.detail || {}));
  // the working state settles after the subject (the active patch loads later): the version face follows it
  document.addEventListener("kscope:working", () => { if (window.KSubject) render(KSubject.current()); });
  host.addEventListener("click", (e) => {
    const act = e.target.closest(".ks-crumb-act");
    if (act) {
      const r = ROWS[+act.dataset.i];
      closeMenu(true);
      if (r && PREVIEW) PREVIEW(act.dataset.act, r);
      return;
    }
    // A click anywhere on a row picks it as a click on its name does: the whole row lights under the pointer, so its
    // face, its info words and the gaps between them read as one thing to click. The name stays the row's one button.
    const row = e.target.closest(".ks-crumb-rowwrap")?.querySelector(".ks-crumb-row");
    if (row) {
      const r = ROWS[+row.dataset.i], level = MENU_LEVEL;
      closeMenu(true);
      if (!r || !window.KSubject) return;
      // a kernel or target pick jumps Source to the kernel's declaration (fnlens.js); a version pick does not
      const go = () => KSubject.navigate(r.coords);
      if (level !== "version" && window.FnLens) FnLens.pick(r.coords, go); else go();
      return;
    }
    const seg = e.target.closest(".ks-crumb-seg");
    if (!seg || seg.disabled) return;
    // the search button: picker.js opens its panel, and this menu gives way
    if (!MENU_LEVELS.includes(seg.dataset.level)) { closeMenu(); return; }
    if (!menu.hidden) { closeMenu(true); return; }
    openMenu(seg.dataset.level);
  });
  document.addEventListener("click", (e) => {
    if (!menu.hidden && !host.contains(e.target)) closeMenu();
  });
  // Tab past the rows leaves the menu where the focus went, so it never covers the panes or takes the next Escape.
  // Shift+Tab back onto the crumb keeps it, as the crumb's next Enter closes it.
  menu.addEventListener("focusout", (e) => {
    const to = e.relatedTarget;
    if (!menu.hidden && to && !menu.contains(to) && to !== OPENER) closeMenu();
  });
  // Menu keys stay within this owner, before pane shortcuts.
  document.addEventListener("keydown", (e) => {
    if (e.defaultPrevented || menu.hidden) return;
    if (e.key === "Escape") closeMenu(true);
    else if (menu.contains(document.activeElement) && ["ArrowDown", "ArrowUp", "Home", "End"].includes(e.key)) {
      const rows = [...menu.querySelectorAll(".ks-crumb-row")];
      const current = document.activeElement.closest(".ks-crumb-rowwrap")?.querySelector(".ks-crumb-row");
      const at = rows.indexOf(current);
      const next = e.key === "Home" ? 0 : e.key === "End" ? rows.length - 1
        : (at + (e.key === "ArrowDown" ? 1 : -1) + rows.length) % rows.length;
      rows[next]?.focus();
    } else return;
    e.preventDefault(); e.stopPropagation();
  }, true);

  window.Breadcrumb = Object.assign(API, {
    init: (opts) => {
      CHOICES = (opts && opts.choices) || null;
      PREVIEW = (opts && opts.preview) || null;
    },
    render,
    // The same list the segment shows; a disabled segment opens nothing, and the project segment's panel is picker.js's.
    openLevel: (level) => {
      const seg = SEGS[level];
      if (seg && !seg.disabled && MENU_LEVELS.includes(level)) openMenu(level);
    },
    /** The bound-observation seam for the UI tests. */
    stats: () => ({ menuOpen: !menu.hidden, menuRows: ROWS.length,
                    maxMenuRows: MAX_MENU_ROWS }),
  });
})();
