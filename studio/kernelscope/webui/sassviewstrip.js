"use strict";
// sassviewstrip.js — the SASS pane's view strip: ONE row under the pane
// header that picks WHICH listing the pane shows.
//
// The groups, painted by their owners:
//   "binary"  original | active pN   (or pre-patch | patched pN on an
//             inline-SASS build) — app.js paintSassViewStrip
//   "ktime"   baseline | shard 0 | shard 1 ...  — outputpane.js
//             paintKtimeViewSwitch
//   "ncu"     a note only: why the ncu column is hidden — ncusource.js
//   "section" a long function's row count, its section and a callee menu — sasssection.js
// The strip hides itself when no group offers a choice, so a plain kernel
// with one listing never pays a row for it. The provenance facts (patch
// kind, cubin sha, what is exact) ride the hover title of the selected
// option: the face is a short word (CLAUDE.md chrome rule).
(function () {
  const $ = id => document.getElementById(id);
  const esc = (x) => (window.Panes && Panes.esc) ? Panes.esc(x) : escHtml(x == null ? "" : x);
  // declared order on the strip; the ids are the contracts tests read
  const GROUPS = [["binary", "sassBinaryProv"], ["ktime", "ktSassView"],
                  ["ncu", "ncuSassView"], ["section", "sassSectionView"]];

  function strip() { return $("sassViewStrip"); }

  // The group's host element, created in declared order on first use.
  function host(group) {
    const s = strip();
    const g = GROUPS.find(x => x[0] === group);
    if (!s || !g) return null;
    let el = $(g[1]);
    if (el) return el;
    el = document.createElement("span");
    el.id = g[1];
    el.className = "svs-group svs-" + group;
    el.hidden = true;
    // insert before the first LATER group that already exists
    const later = GROUPS.slice(GROUPS.indexOf(g) + 1).map(x => $(x[1])).find(Boolean);
    if (later) s.insertBefore(el, later); else s.appendChild(el);
    return el;
  }

  function offers(el) {
    if (!el || el.hidden) return false;
    return el.querySelectorAll("button").length >= 2 || !!el.querySelector(".svs-note, .kt-sass-mismatch");
  }

  // Show the strip only while some group has a choice (or a note) to show.
  function refresh() {
    const s = strip();
    if (!s) return;
    s.hidden = !GROUPS.some(g => offers($(g[1])));
  }

  // Paint one group from a plain description:
  //   set("binary", { options: [{key, label, on, title, disabled, busy}],
  //                   onPick(key), label, dim, dimTitle, note, noteKind })
  // Fewer than two options hides the group (a choice of one is no choice).
  function set(group, spec) {
    const el = host(group);
    if (!el) return null;
    const opts = (spec && Array.isArray(spec.options)) ? spec.options : [];
    const note = (spec && spec.note) ? String(spec.note) : "";
    el.hidden = opts.length < 2 && !note;
    el.classList.toggle("svs-dim", !!(spec && spec.dim));
    el.title = (spec && spec.dim && spec.dimTitle) ? spec.dimTitle : "";
    let html = "";
    if (opts.length >= 2) {
      html += `<span class="svs-opts" role="group" aria-label="${esc((spec && spec.label) || "SASS listing")}">` +
        opts.map(o => `<button type="button" class="svs-opt${o.on ? " svs-on" : ""}${o.busy ? " svs-busy" : ""}" ` +
          `data-key="${esc(o.key)}" title="${esc(o.title || "")}"${o.help ? ' data-tip="help"' : ""} aria-pressed="${o.on ? "true" : "false"}"` +
          `${o.disabled ? " disabled" : ""}>${o.busy || o.pending ? KElapsed.wait(esc(o.label), o.startedAt, {spinner:false}) : o.clock ? '<span class="svs-clock-label"><span class="ks-wait-label">' + esc(o.label) + '</span><span class="ks-elapsed" aria-hidden="true"></span></span>' : esc(o.label)}</button>`).join("") + `</span>`;
    }
    if (note) html += `<span class="svs-note${spec.noteKind ? " svs-note-" + esc(spec.noteKind) : ""}" title="${esc(spec.noteTitle || note)}">${esc(note)}</span>`;
    // a pick repaints the group, which would drop the focus on the picked button to <body>
    const was = el.contains(document.activeElement) ? document.activeElement.dataset.key : null;
    el.innerHTML = html;
    if (spec && typeof spec.onPick === "function") {
      el.querySelectorAll(".svs-opt").forEach(b => {
        b.onclick = () => {
          if (b.disabled) return;
          // edit mode shows one draft whatever the strip selects: leave it,
          // so the visible rows are the listing the strip names
          const SE = window.SassEditor;
          if (SE && SE.isOpen && SE.isOpen()) SE.hide();
          spec.onPick(b.dataset.key);
        };
      });
    }
    refresh();
    const back = was != null && el.querySelector(`.svs-opt[data-key="${CSS.escape(was)}"]`);
    if (back && !back.disabled) back.focus({ preventScroll: true });
    return el;
  }

  window.SassViewStrip = { host, set, refresh, GROUPS };
})();
