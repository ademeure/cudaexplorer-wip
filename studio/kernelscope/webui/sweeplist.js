"use strict";
// window.KSweepList: the Sweep tab's words for its earlier sweeps (sweeppane.js, docs/WEBUI_MAP.md "Sweep"): one line
// per stored sweep as the "Earlier sweeps" picker and the "Reference from an earlier sweep" pick list it, and the
// words for the build a sweep ran. Each line says when, the kernels, the point count, the build or patch, the GPU and
// the aggregate's state, from the list's entry alone, in the words of resultentry.js as the result tabs' Stored runs
// pickers do (resultentry.js loads before this file). Nothing here computes: it formats what an entry carries. The
// pane reads the list and opens a sweep.
(function () {
  const esc = (s) => escHtml(s == null ? "" : s);   // fmt.js
  const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

  // The words a person reads for the build a sweep or a reference row ran: its saved version's short name, else the
  // first 12 hex digits of its cubin, and the SASS patch on it when there was one. `o`: {version_id, cubin_sha256,
  // patch_id}.
  function buildWords(o) {
    const vid = o && o.version_id, sha = o && o.cubin_sha256, patch = o && o.patch_id;
    const KV = window.KVName;
    const build = vid ? (KV && KV.short ? KV.short(vid) : String(vid))
      : typeof sha === "string" && sha ? "build " + sha.slice(0, 12) : "";
    return [build, Number.isInteger(patch) && patch > 0 ? "patch " + patch : ""].filter(Boolean).join(" · ");
  }

  // When a sweep ran, as the result pickers say it ("19:07" today, "11-14 19:07" this year), or "time unknown" when the
  // list names none.
  const whenWords = (t) => (t == null ? "time unknown"
    : typeof fmtWhenShort === "function" ? fmtWhenShort(t) : String(t));

  /** One stored sweep as a picker lists it: "19:07 · v_3d7e · patch 2 · B200 · sum_v4, sum_v8 · 3 points · pass".
   *  `kernelText` names a kernel as the function picker does. */
  function entryText(e, kernelText) {
    if (e.unreadable) return "A saved sweep that cannot be read";
    const kernels = Array.isArray(e.functions) ? e.functions.map(kernelText).join(", ") : "";
    const agg = e.aggregate && typeof e.aggregate === "object" ? e.aggregate.state : "";
    const head = [kernels, Number.isInteger(e.points) ? plural(e.points, "point") : "", agg].filter(Boolean)
      .join(" · ");
    // ResultEntry names a saved version by itself (vid) and puts any other build words where a patch goes
    const r = { created_at: e.t, gpu_type: e.gpu_type, headline: head };
    const patchWords = buildWords({ cubin_sha256: e.version_id ? null : e.cubin_sha256, patch_id: e.patch_id });
    return ResultEntry.text(r, { vid: e.version_id || "", patch: patchWords, when: whenWords(e.t) });
  }

  // The one line that says where else sweeps may be: a build under another name keeps its own.
  const ELSEWHERE = "Sweeps of a build under another name (another file or target) are not listed here.";

  /** What a list's last reads leave to say after its lines: Show more when it has a `next`, the tab's note about the
   *  last read, and a failed read's words with Try again. `ids`: {more, again}, the buttons' ids; `busy`: they are off. */
  function readsHtml(list, ids, busy) {
    const off = list.loading || busy ? " disabled" : "";
    const more = list.read && list.next
      ? `<button type="button" class="sw-cancel" id="${ids.more}"${off}>Show more</button>` : "";
    const note = list.note ? `<span class="sw-list-why sw-list-note">${esc(list.note)}</span>` : "";
    // a list a visitor's preview does not hold says so quietly, with no Try again (preview.js)
    const fail = !list.error ? "" : list.refused ? `<span class="sw-list-why">${KPreview.quietHtml()}</span>`
      : `<span class="sw-list-why sw-list-fail">Earlier sweeps could not be read: ` +
      `${esc(list.error)}</span><button type="button" class="sw-cancel" id="${ids.again}"${off}>Try again</button>`;
    return more + note + fail;
  }

  /** The "Earlier sweeps" picker: {list: {sweeps, next, read, error, note, loading}, current (the id of the sweep
   *  shown), busy, kernelText}. Every entry is one option, newest first; an unreadable one is listed, and cannot be
   *  opened. A read that failed keeps the lines listed before it and says why, with Try again. "" until the first read
   *  of the list lands. */
  function pickerHtml(o) {
    const list = o.list;
    if (!list || (!list.read && !list.error)) return "";
    const tail = readsHtml(list, { more: "swListMore", again: "swListAgain" }, o.busy);
    if (!list.read) return `<div class="op-sect-bar sw-history">${tail}</div>`;
    if (!list.sweeps.length)
      return `<div class="op-sect-bar sw-history"><span class="sw-list-why">No earlier sweeps. ${esc(ELSEWHERE)}` +
        `</span>${tail}</div>`;
    const options = list.sweeps.map((e) => {
      const on = e.sweep_id === o.current;
      return `<option value="${esc(e.sweep_id)}"${on ? " selected" : ""}${e.unreadable ? " disabled" : ""}>` +
        `${on ? "● " : ""}${esc(entryText(e, o.kernelText))}</option>`;
    }).join("");
    return `<div class="op-sect-bar sw-history"><label for="swEarlier" class="sw-lead">Earlier sweeps</label>` +
      `<select id="swEarlier" aria-label="Open an earlier sweep"${o.busy ? " disabled" : ""}>` +
      `<option value=""${o.current && list.sweeps.some((e) => e.sweep_id === o.current) ? "" : " selected"}>` +
      `Choose a sweep (${list.sweeps.length}${list.next ? "+" : ""})</option>${options}</select>${tail}</div>`;
  }

  window.KSweepList = { entryText, buildWords, whenWords, pickerHtml, readsHtml, ELSEWHERE };
})();
