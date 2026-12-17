"use strict";
// window.KRetention: the Retention group of Settings › History (docs/SETTINGS.md "Version retention"), owned by the
// settings dialog through registerRowType. The serve keeps retention as ONE nested object in its settings.json
// (retention.py: mode, keep-all window, thinning tiers, three pairs of caps, interval, per-project and per-kernel
// overrides), saved as a change merged onto what is stored, where null puts a key back to its default. The flat
// one-key-per-spec rows cannot carry that: a row maps one settings.json key to one control and its reset to the
// spec's default, while here one key holds a dozen fields, "modified" means "present in the stored object", and the
// group also shows a dry-run report and a log. So the spec `history.retention` (type "retention") holds the serve's
// whole retention payload ({stored, policy, defaults, last}), every save goes through KSettings.server.save with a
// change object, and this module draws the rows in the dialog's own row layout (label, control, reset, ?).
(function () {
  const KS = window.KSettings, KD = window.KSettingsDialog;
  if (!KS || !KD || !KD.registerRowType) return;
  const ID = "history.retention";
  const NUM = (n) => Number(n).toLocaleString("en-US");
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  // Decimal units (1 GB = 10^9 bytes), as the design doc measures; caps stay in GiB, the serve's unit.
  function bytes(b) {
    b = Number(b) || 0;
    if (b >= 1e9) return (b / 1e9).toFixed(1) + " GB";
    if (b >= 1e6) return (b / 1e6).toFixed(1) + " MB";
    if (b >= 1e3) return (b / 1e3).toFixed(1) + " kB";
    return NUM(b) + " B";
  }
  const gib = (b) => (Number(b) / 1073741824).toFixed(2) + " GiB";
  const versions = (n) => NUM(n) + " version" + (n === 1 ? "" : "s");
  // fmt.js's one compact stamp (epoch seconds), with its full form for a hover
  const clock = (t) => (t ? fmtWhenShort(t) : "");
  const clockTd = (t) => `<td title="${esc(t ? fmtWhenFull(t) : "")}">${esc(clock(t))}</td>`;
  const CAP_SCOPE = { target: "per-kernel", project: "per-project", global: "whole-server" };
  function capsText(c) {
    if (!c) return "";
    const v = c.max_versions == null ? "no version cap" : versions(c.max_versions);
    const g = c.max_gib == null ? "no size cap" : c.max_gib + " GiB";
    return v + ", " + g;
  }
  function reasonText(r) {
    const m = /^thin (\S+)\/(\S+)$/.exec(r || "");
    if (m) return "older than " + m[1] + ", one kept per " + m[2];
    const c = /^cap (target|project|global)$/.exec(r || "");
    if (c) return "over the " + CAP_SCOPE[c[1]] + " cap";
    return r || "?";
  }

  const MODES = [
    { v: "preview", l: "preview: plans, deletes nothing" },
    { v: "on", l: "on: deletes thinned versions" },
    { v: "off", l: "off: does nothing" },
  ];
  // A person's serve caps the policy at the server's (KSettings.server.ceiling): by the server's mode, the modes it
  // takes (retention.py MODES_UNDER), and the fields that stay the server's, which the serve refuses to change
  // (retention.py looser): thinning keeps one version per clock-aligned window, and the check also runs the owner's
  // rules for the person's workspace.
  const MODES_UNDER = { on: ["on"], preview: ["preview", "on", "off"], off: ["off"] };
  const SERVERS_FIELDS = new Set(["thin", "interval_minutes"]);
  const CAPPED_NOTE = "You may make this policy keep less than this server's, never more: no longer keep-everything " +
    "window, no larger caps, and only the modes this server's mode allows. The thinning tiers and the check " +
    "interval stay this server's.";
  // k: the retention key a row edits; caps rows edit one scope object; "overrides" edits projects and targets.
  const FIELDS = [
    { k: "mode", label: "Mode", type: "select",
      help: "Preview plans what a run would delete and deletes nothing. On deletes the bytes of the " +
        "versions the plan thins: their artifact, cubin and proof files go, while their History rows stay, marked " +
        "thinned. Off does nothing, not even the plan. On is a server's default, and a person's default is the " +
        "server's mode. Protected states never go: the working copy, every bookmark, " +
        "the pinned reference, anything a stored run, trace or comparison names, and the recent undo steps." },
    { k: "keep_all_hours", label: "Keep everything for (hours)", type: "number", min: 0, max: 8784,
      help: "Every version younger than this stays, whatever the tiers and caps say. Default 72 hours; empty puts " +
        "the default back." },
    { k: "thin", label: "Thin older versions", type: "text", placeholder: "72h:1d",
      help: "Tiers separated by commas, each written AGE:EVERY: a version older than AGE is kept at most once per " +
        "EVERY. Units are m, h, d and w. In each window a protected version is the one kept, else the newest one " +
        "that was measured, else the newest. Default `72h:1d`; empty puts the default back." },
    { k: "target", label: "Cap per kernel", type: "caps",
      help: "At most this many versions holding bytes, and at most this many GiB, for each kernel. Past a cap the " +
        "oldest unprotected versions go. An empty box means no cap; ↺ puts the defaults back." },
    { k: "project", label: "Cap per project", type: "caps",
      help: "The same caps over the sum of a project's kernels. An empty box means no cap; ↺ puts the defaults back." },
    { k: "global", label: "Cap for the whole server", type: "caps",
      help: "The same caps over every version on this serve. An empty box means no cap; ↺ puts the defaults back." },
    { k: "interval_minutes", label: "Check every (minutes)", type: "number", min: 5, max: 10080,
      help: "How often the serve runs retention in the background, from 5 minutes to a week. In preview it only " +
        "plans; in on it also deletes. Default 60; empty puts the default back." },
    { k: "overrides", label: "Per-project and per-kernel overrides", type: "json",
      placeholder: '{"projects": {"case_studies": {"keep_all_hours": 168}},\n "targets": {"saxpy_live": {"target": {"max_versions": 50}}}}',
      help: /* not a wait: a code example or abbreviated explanation. */ 'JSON: {"projects": {NAME: {...}}, "targets": {KERNEL: {...}}}. A project may set keep_all_hours, ' +
        "thin, target and project; a kernel may set keep_all_hours, thin and target. Each override replaces only " +
        "the keys it names. Saved when the box loses focus (or Ctrl+Enter); the serve checks it and says what is " +
        "wrong. Empty drops every override." },
  ];
  const RUN_HELP = "Preview asks the serve what a run would delete right now: how many versions and bytes, by " +
    "reason, the heaviest kernels, what is protected and why, and any cap that protected versions alone exceed. It " +
    "changes nothing. Run now deletes that set after you confirm here, and only in mode on. Log lists the newest " +
    "deletions, one line per version plus a line per run.";

  // Per-field state survives a re-render of the dialog body; a fresh open (status "loading…") clears it.
  const ST = new Map();          // k -> {status, cls, msg, dirty}
  let out = null;                // {kind, data} of the result area, redrawn on a re-render
  let confirmPlan = null;        // the plan a pending Run now confirmation names
  let chain = Promise.resolve(); // saves go one at a time: each is a change merged onto the stored object
  let block = null;
  let ranHere = null;            // {t, applied} of a Run now from this page

  const payload = () => KS.get(ID);
  const stored = () => (payload() && payload().stored) || {};
  const policy = () => (payload() && payload().policy) || null;
  const defaults = () => (payload() && payload().defaults) || null;
  const /* wait state accessor */ st = (k) => { if (!ST.has(k)) ST.set(k, {}); return ST.get(k); };
  const isStored = (k) => k === "overrides"
    ? ("projects" in stored() || "targets" in stored()) : (k in stored());
  // Under a server's cap (cap: its policy) a person's mode defaults to the server's, which each push stores in
  // their file (serve/personal_backend.py:apply_settings), so the Mode row is changed only when theirs differs, and
  // its reset, a null the serve reads as the server's mode (serve/handler_api.py:_capped_save), says so.
  const isChanged = (k, cap) => isStored(k) && !(k === "mode" && cap && stored().mode === cap.mode);

  function valueOf(k) {
    const p = policy();
    if (!p) return "";
    if (k === "overrides") {
      const s = stored(), o = {};
      if (s.projects && Object.keys(s.projects).length) o.projects = s.projects;
      if (s.targets && Object.keys(s.targets).length) o.targets = s.targets;
      return Object.keys(o).length ? JSON.stringify(o, null, 2) : "";
    }
    return p[k] == null ? "" : p[k];
  }
  function defaultText(k, cap) {
    const d = defaults();
    if (k === "mode" && cap && cap.mode) return "this server's " + cap.mode;
    if (!d) return "";
    if (k === "overrides") return "none";
    if (k === "mode") return d.mode;
    if (k === "keep_all_hours") return d.keep_all_hours + " hours";
    if (k === "interval_minutes") return d.interval_minutes + " minutes";
    if (k === "thin") return d.thin;
    return capsText(d[k]);
  }

  const post = (body) => Panes.op("retention", body);

  function save(k, change) {
    const s = st(k);
    // pending: paint leaves the box as typed until the serve answers (a refused value stays to be fixed)
    s.waitStart = performance.now(); s.status = "saving…"; s.cls = ""; s.dirty = true; paint();
    const job = chain.then(async () => {
      const r = await KS.server.save(ID, change);
      s.waitStart = undefined;
      if (r.ok) { s.status = "saved"; s.cls = "ok"; s.msg = ""; s.dirty = false; }
      else { s.status = "failed"; s.cls = "bad"; s.msg = r.error || "not saved"; s.dirty = true; }
      paint();
      return r;
    });
    chain = job.catch(() => null);
    return job;
  }

  function commit(f, row) {
    const k = f.k;
    if (f.type === "caps") return;       // caps commit per box (commitCap)
    const el = row.querySelector(".kss-in");
    const raw = el.value;
    if (f.type === "select") return save(k, { [k]: raw });
    if (f.type === "number") return save(k, { [k]: raw.trim() === "" ? null : Number(raw) });
    if (f.type === "text") return save(k, { [k]: raw.trim() === "" ? null : raw.trim() });
    // overrides: the box shows projects and targets; the change names every old name the text no longer has as
    // null, because the serve merges per name
    const s = st(k);
    let doc = {};
    if (raw.trim()) {
      try { doc = JSON.parse(raw); } catch (e) {
        s.status = "failed"; s.cls = "bad"; s.msg = "not JSON: " + e.message; s.dirty = true; paint(); return;
      }
      if (!doc || typeof doc !== "object" || Array.isArray(doc)) {
        s.status = "failed"; s.cls = "bad"; s.msg = /* not a wait: a code example or abbreviated explanation. */ 'the overrides must be one object: {"projects": {...}, "targets": {...}}';
        s.dirty = true; paint(); return;
      }
      const extra = Object.keys(doc).filter(x => x !== "projects" && x !== "targets");
      if (extra.length) {
        s.status = "failed"; s.cls = "bad"; s.dirty = true;
        s.msg = "the overrides box takes only \"projects\" and \"targets\", not " + extra.map(x => JSON.stringify(x)).join(", ");
        paint(); return;
      }
    }
    const change = {}, old = stored();
    ["projects", "targets"].forEach(key => {
      const now = doc[key], was = old[key] || {};
      if (now === undefined || now === null) { if (key in old) change[key] = null; return; }
      if (typeof now !== "object" || Array.isArray(now)) { change[key] = now; return; }  // the serve names the error
      const c = {};
      Object.keys(was).forEach(n => { if (!(n in now)) c[n] = null; });
      Object.keys(now).forEach(n => { c[n] = now[n]; });
      if (Object.keys(c).length) change[key] = c;
    });
    if (!Object.keys(change).length) { s.dirty = false; s.msg = ""; s.status = ""; paint(); return; }
    return save(k, change);
  }
  // One box of a caps pair: the scope object as stored, with this key set (empty = null = no cap). The serve
  // merges a scope per cap, so sending the stored pair with one key changed says exactly that change.
  function commitCap(k, key, raw) {
    const cur = Object.assign({}, stored()[k] || {});
    cur[key] = raw.trim() === "" ? null : Number(raw);
    return save(k, { [k]: cur });
  }
  function reset(f) {
    const s = st(f.k);
    s.dirty = false; s.msg = "";
    return save(f.k, f.k === "overrides" ? { projects: null, targets: null } : { [f.k]: null });
  }

  function control(f, row, ctx) {
    const ctl = document.createElement("span");
    ctl.className = "kss-ctl";
    const status = document.createElement("span");
    status.className = "kss-status";
    ctl.appendChild(status);
    const idOf = (x) => "kss-ret-" + f.k + (x ? "-" + x : "");
    if (f.type === "caps") {
      [["max_versions", "versions", "1"], ["max_gib", "GiB", "any"]].forEach(([key, unit, step]) => {
        const lab = document.createElement("label");
        lab.className = "kss-ret-cap";
        const el = document.createElement("input");
        el.type = "number"; el.className = "kss-in"; el.id = idOf(key); el.dataset.cap = key;
        el.min = key === "max_gib" ? "0.01" : "1"; el.step = step; el.placeholder = "no cap";
        el.setAttribute("aria-label", f.label + ": " + (key === "max_gib" ? "GiB" : "versions"));
        el.addEventListener("change", () => commitCap(f.k, key, el.value));
        lab.appendChild(el);
        lab.appendChild(document.createTextNode(unit));
        ctl.appendChild(lab);
      });
      return { ctl, forId: idOf("max_versions") };
    }
    if (f.type === "json") {
      // the box spans the row under the label (.kss-ret-wide); the control column holds the status only
      const wide = document.createElement("div");
      wide.className = "kss-ret-wide";
      const ta = document.createElement("textarea");
      ta.className = "kss-in kss-ret-json"; ta.id = idOf(); ta.spellcheck = false; ta.rows = 3;
      ta.placeholder = f.placeholder; ta.setAttribute("aria-label", f.label);
      ta.addEventListener("change", () => commit(f, row));
      ta.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); commit(f, row); }
      });
      wide.appendChild(ta);
      row._wide = wide;
      return { ctl, forId: ta.id };
    }
    let el;
    if (f.type === "select") {
      el = document.createElement("select");
      el.innerHTML = MODES.map(o => `<option value="${esc(o.v)}">${esc(o.l)}</option>`).join("");
    } else {
      el = document.createElement("input");
      el.type = f.type === "number" ? "number" : "text";
      if (f.type === "number") { el.min = f.min; el.max = f.max; el.step = "any"; }
      else { el.spellcheck = false; el.placeholder = f.placeholder; }
    }
    el.className = "kss-in"; el.id = idOf();
    el.setAttribute("aria-label", f.label);
    el.addEventListener("change", () => commit(f, row));
    ctl.appendChild(el);
    return { ctl, forId: el.id };
  }

  function fieldRow(f, ctx) {
    const row = document.createElement("div");
    row.className = "kss-row kss-ret-row"; row.dataset.ret = f.k;
    const spec = { id: ID + "." + f.k, label: f.label, help: f.help };
    const [why, body] = ctx.whyButton(row, spec);
    const { ctl, forId } = control(f, row, ctx);
    const rs = document.createElement("button");
    rs.type = "button"; rs.className = "kss-reset"; rs.textContent = "↺";
    rs.setAttribute("aria-label", "Reset " + f.label);
    rs.onclick = () => reset(f);
    row.appendChild(ctx.textCell(spec, forId)); row.appendChild(ctl); row.appendChild(rs); row.appendChild(why);
    if (row._wide) row.appendChild(row._wide);
    if (body) row.appendChild(body);
    const msg = document.createElement("div");
    msg.className = "kss-ret-msg kss-status bad"; msg.hidden = true;
    row.appendChild(msg);
    ctx.wireHover(row);
    return row;
  }

  function runRow(ctx) {
    const row = document.createElement("div");
    row.className = "kss-row kss-ret-row"; row.dataset.ret = "run";
    const spec = { id: ID + ".run", label: "What a run would delete", help: RUN_HELP };
    const [why, body] = ctx.whyButton(row, spec);
    const cell = ctx.textCell(spec, null);
    const last = document.createElement("div");
    last.className = "kss-hint kss-ret-last";
    cell.appendChild(last);
    const ctl = document.createElement("span");
    ctl.className = "kss-ctl";
    ctl.innerHTML = '<button type="button" class="kss-action" data-act="preview">Preview</button>' +
      '<button type="button" class="kss-action" data-act="run" hidden>Run now</button>' +
      '<button type="button" class="kss-ret-link" data-act="log">Log</button>';
    ctl.querySelector('[data-act="preview"]').onclick = () => preview();
    ctl.querySelector('[data-act="run"]').onclick = () => runNow();
    ctl.querySelector('[data-act="log"]').onclick = () => showLog();
    const gap = document.createElement("span");
    row.appendChild(cell); row.appendChild(ctl); row.appendChild(gap); row.appendChild(why);
    if (body) row.appendChild(body);
    ctx.wireHover(row);
    return row;
  }

  // what a run kept slim: the disk gets those bytes back when the serve next starts (the old copy stays readable
  // until then, retention.py _slim_kept), what it left for the next check to try, and why slimming stopped
  function slimPhrase(sl) {
    if (!sl) return "";
    return (sl.versions ? "; kept " + versions(sl.versions) + " slim (" + bytes(sl.bytes) +
                          " back on disk when the serve next starts)" : "") +
      (sl.waiting ? "; " + versions(sl.waiting) + " left whole for now, because a kernel was open or in use or " +
                    "the run ran out of time, and the next check tries again" : "") +
      (sl.error ? "; slimming stopped: " + sl.error : "");
  }

  function lastLine() {
    const p = payload(), pol = policy();
    if (!p || !pol) return "";
    // the newer of the serve's last check and a run this page made (the op may run in another process than the
    // one that answers GET /api/settings, so its result need not show in `last`)
    const L = (ranHere && !((p.last || {}).t > ranHere.t)) ? ranHere : (p.last || {});
    if (L.error) return "Last check " + clock(L.t) + " failed: " + L.error;
    if (L.applied) return "Last run " + clock(L.t) + ": deleted " + versions(L.applied.deleted) + " (" +
      bytes(L.applied.bytes) + ")" + slimPhrase(L.applied.slimmed) + ".";
    if (L.would_delete) {
      const w = L.would_delete;
      return "Last check " + clock(L.t) + (L.mode === "preview" ? " (preview)" : "") + ": would delete " +
        versions(w.versions) + " (" + bytes(w.bytes) + ") of " + NUM(L.versions || 0) + " (" + bytes(L.bytes) + ")" +
        (L.over_cap ? "; protected versions alone exceed " + L.over_cap + " cap" + (L.over_cap === 1 ? "" : "s") : "") + ".";
    }
    if (pol.mode === "off") return "Retention is off: nothing runs.";
    return "No check has run since the serve started; one runs every " + pol.interval_minutes + " minutes.";
  }

  // ---- the result area: a preview, a confirmation, a run's outcome or the log
  function planHtml(plan) {
    const d = plan.delete || { versions: 0, bytes: 0 };
    let h = d.versions
      ? `<p class="kss-ret-head">Would delete <b>${versions(d.versions)} (${bytes(d.bytes)})</b> of ` +
        `${NUM(plan.versions)} (${bytes(plan.bytes)}).</p>`
      : `<p class="kss-ret-head">Would delete nothing: all ${versions(plan.versions)} (${bytes(plan.bytes)}) stay.</p>`;
    const s = plan.slim;
    if (s && s.versions)
      h += `<p>Would keep up to ${versions(s.versions)} past the keep-all window slim (${bytes(s.bytes)} now): their ` +
        "source, build settings and machine code stay, and Work from here builds their listing again, the same " +
        "listing while the toolchain, the kernel's settings and KernelScope are those that built it.</p>";
    if (plan.thinned_before) h += `<p>${versions(plan.thinned_before)} were thinned earlier.</p>`;
    const reasons = Object.entries(plan.by_reason || {});
    if (reasons.length) {
      h += '<table class="kss-ret-table" data-t="reasons"><caption>By reason</caption><thead><tr><th>reason</th>' +
        '<th class="n">versions</th><th class="n">size</th></tr></thead><tbody>' +
        reasons.map(([r, a]) => `<tr><td title="${esc(r)}">${esc(reasonText(r))}</td>` +
          `<td class="n">${NUM(a.versions)}</td><td class="n">${bytes(a.bytes)}</td></tr>`).join("") +
        "</tbody></table>";
    }
    const tg = (plan.targets || []).slice(0, 8);
    if (tg.length) {
      const more = (plan.targets || []).length - tg.length;
      h += '<table class="kss-ret-table" data-t="targets"><caption>Heaviest kernels</caption><thead><tr>' +
        '<th>kernel</th><th class="n">delete</th><th class="n">size</th><th class="n">kept</th></tr></thead><tbody>' +
        tg.map(t => `<tr><td>${esc(t.target)}</td><td class="n">${NUM(t.versions)}</td>` +
          `<td class="n">${bytes(t.bytes)}</td><td class="n">${NUM(t.kept)}</td></tr>`).join("") +
        (more > 0 ? `<tr><td colspan="4" class="kss-ret-more">and ${NUM(more)} more</td></tr>` : "") +
        "</tbody></table>";
    }
    const pr = plan.protected || {};
    if (pr.versions) {
      const why = Object.entries(pr.by_reason || {}).map(([r, n]) => NUM(n) + " " + esc(r)).join(", ");
      h += `<p data-t="protected">Protected: ${versions(pr.versions)}${why ? " (" + why + ")" : ""}. ` +
        "A version can have several reasons.</p>";
    }
    (plan.over_cap || []).forEach(o => {
      const cap = [o.max_versions != null ? versions(o.max_versions) : null,
                   o.max_gib != null ? o.max_gib + " GiB" : null].filter(Boolean).join(" and ");
      const who = o.scope === "global" ? "the whole-server cap" : `the ${CAP_SCOPE[o.scope] || o.scope} cap of ${esc(o.name)}`;
      h += `<p class="kss-status bad" data-t="over">Protected versions alone exceed ${who}: ` +
        `${versions(o.versions)} (${gib(o.bytes)}) against ${cap}.</p>`;
    });
    return h;
  }
  function logHtml(rows) {
    if (!rows.length) return '<p class="kss-ret-head">The log is empty: retention has deleted nothing on this serve.</p>';
    return '<table class="kss-ret-table" data-t="log"><caption>Newest deletions</caption><thead><tr><th>time</th>' +
      '<th>kernel and version</th><th class="n">size</th><th>reason</th></tr></thead><tbody>' +
      rows.map(r => r.summary
        ? `<tr class="kss-ret-sum">${clockTd(r.t)}<td colspan="3">run ${esc(r.run || "")} by ` +
          `${esc(r.by || "?")}: deleted ${versions(r.deleted || 0)} (${bytes(r.bytes)})` +
          (r.skipped ? `, skipped ${NUM(r.skipped)}` : "") + "</td></tr>"
        : `<tr>${clockTd(r.t)}<td>${esc(r.target || "?")} <span class="kss-ret-vid">` +
          `${esc(String(r.id || "").slice(0, 10))}</span>${r.label && r.label !== r.target ? " " + esc(r.label) : ""}</td>` +
          `<td class="n">${bytes(r.bytes)}</td><td title="${esc(r.reason)}">${esc(reasonText(r.reason))}</td></tr>`)
        .join("") + "</tbody></table>";
  }
  function drawOut() {
    if (!block) return;
    const box = block.querySelector(".kss-ret-out");
    if (!out) { box.hidden = true; box.innerHTML = ""; return; }
    box.hidden = false;
    const o = out;
    if (o.kind === "busy") box.innerHTML = `<p class="kss-ret-head">${KElapsed.wait(esc(o.data), o.startedAt)}</p>`;
    else if (o.kind === "error") box.innerHTML = `<p class="kss-status bad">${esc(o.data)}</p>`;
    else if (o.kind === "plan") box.innerHTML = planHtml(o.data);
    else if (o.kind === "log") box.innerHTML = logHtml(o.data);
    else if (o.kind === "done") box.innerHTML = `<p class="kss-ret-head kss-status ok">${esc(o.data)}</p>`;
    else if (o.kind === "confirm") {
      const d = o.data.delete, s = o.data.slim || { versions: 0, bytes: 0 };
      const ask = (d.versions ? `Delete ${versions(d.versions)} (${bytes(d.bytes)})` +
                   (s.versions ? ` and keep up to ${versions(s.versions)} slim` : "") + " now? Their files go; their " +
                   "History rows stay, marked thinned." : `Keep up to ${versions(s.versions)} slim now?`) +
        (s.versions ? " A slim one keeps its source, build settings and machine code, and Work from here builds " +
                      "its listing again, the same while the toolchain and settings are unchanged." : "");
      box.innerHTML = planHtml(o.data) +
        `<div class="kss-ret-confirm" role="group" aria-label="confirm the run"><span>${ask}</span>` +
        `<button type="button" class="kss-action kss-ret-danger" data-act="confirm">` +
        `${d.versions ? "Delete them" : "Keep them slim"}</button>` +
        '<button type="button" data-act="cancel">Cancel</button></div>';
      box.querySelector('[data-act="confirm"]').onclick = () => confirmRun();
      box.querySelector('[data-act="cancel"]').onclick = () => { confirmPlan = null; out = null; drawOut(); };
    }
  }
  function setOut(kind, data) { out = { startedAt: performance.now(), kind, data }; drawOut(); }

  async function dryRun() {
    await chain;                          // a save in flight lands first
    const p = await post({ dry_run: true });
    if (!p.ok) { setOut("error", "Preview failed: " + (p.error || "no reply")); return null; }
    return p.plan;
  }
  async function preview() {
    confirmPlan = null;
    setOut("busy", "Asking the serve what a run would delete…");
    const plan = await dryRun();
    if (plan) setOut("plan", plan);
  }
  async function runNow() {
    setOut("busy", "Planning the run…");
    const plan = await dryRun();
    if (!plan) return;
    if (!(plan.delete && plan.delete.versions) && !(plan.slim && plan.slim.versions)) {
      confirmPlan = null;
      setOut("plan", plan);
      return;
    }
    confirmPlan = plan;
    setOut("confirm", plan);
  }
  async function confirmRun() {
    if (!confirmPlan) return;
    // the serve plans again; a plan that would delete more than this one deletes nothing
    const n = confirmPlan.delete.versions;
    confirmPlan = null;
    setOut("busy", "Deleting…");
    const p = await post({ dry_run: false, at_most: n });
    if (!p.ok) { setOut("error", "Not run: " + (p.error || "no reply") + (p.hint ? " (" + p.hint + ")" : "")); return; }
    const a = (p.run && p.run.applied) || { deleted: 0, bytes: 0, skipped: [] };
    const sk = (a.skipped || []).length;
    const sl = a.slimmed || { versions: 0, bytes: 0 };
    ranHere = { t: Math.floor(Date.now() / 1000), applied: { deleted: a.deleted, bytes: a.bytes, slimmed: sl } };
    setOut("done", "Deleted " + versions(a.deleted) + " (" + bytes(a.bytes) + ")" + slimPhrase(sl) +
      (sk ? "; skipped " + NUM(sk) + " that became protected or " + (sk === 1 ? "was" : "were") +
            " in use meanwhile" : "") +
      (a.stopped ? "; stopped: " + a.stopped : "") + ".");
    paint();                              // the last-run line, from this run
    KS.server.load({ only: [ID] });
  }
  async function showLog() {
    confirmPlan = null;
    setOut("busy", "Reading the log…");
    const p = await post({ log: true, limit: 30 });
    if (!p.ok) { setOut("error", "Log failed: " + (p.error || "no reply")); return; }
    setOut("log", p.log || []);
  }

  // ---- paint: values from the payload, the changed bar, statuses, enabled state
  let context;
  let status = undefined;           // the dialog's server status for this spec
  function paint() {
    if (!block) return;
    const p = payload(), pol = policy();
    // a serve that keeps the policy fixed (KSettings.server.editable) shows it read-only; the preview and the log
    // still run, since they change nothing
    const fixed = !!(KS.server && KS.server.known && KS.server.known() && KS.server.editable && !KS.server.editable(ID));
    // the server's own policy, as a person's serve sends it to cap theirs (serve/status.py setting_ceilings)
    const cap = !fixed && KS.server && KS.server.ceiling ? (KS.server.ceiling(ID) || {}).value || null : null;
    const ready = status === "" && !!pol;
    const note = block.querySelector(".kss-ret-note");
    let noteText = "";
    if (status === "no serve") noteText = "";
    else if (fixed && pol) noteText = "Fixed on this server: the preview and the log show what it would do.";
    else if (status === "" && !pol) noteText = "This serve has no retention setting (an older serve).";
    else if (p && p.error) noteText = p.error;
    else if (cap && pol) noteText = CAPPED_NOTE;
    note.textContent = noteText; note.hidden = !noteText;
    note.classList.toggle("bad", !(pol && (fixed || noteText === CAPPED_NOTE)));
    const modeEl = block.querySelector("#kss-ret-mode");
    if (modeEl) [...modeEl.options].forEach(o => {
      o.disabled = !!cap && !(MODES_UNDER[cap.mode] || []).includes(o.value);
    });
    FIELDS.forEach(f => {
      const row = block.querySelector(`.kss-ret-row[data-ret="${f.k}"]`);
      if (!row) return;
      const s = st(f.k);
      row.classList.toggle("kss-changed", !!pol && isChanged(f.k, cap));
      row.querySelectorAll(".kss-in").forEach(el => {
        // a field that stays the server's keeps its reset, which puts back the server's value
        el.disabled = !ready || fixed || (!!cap && SERVERS_FIELDS.has(f.k));
        if (!pol || s.dirty || document.activeElement === el) return;
        const v = f.type === "caps" ? ((pol[f.k] || {})[el.dataset.cap]) : valueOf(f.k);
        el.value = v == null ? "" : String(v);
        if (f.type === "json") el.rows = Math.max(3, Math.min(12, el.value.split("\n").length));
      });
      const rs = row.querySelector(".kss-reset");
      rs.disabled = !ready || fixed;
      rs.title = "Back to the default: " + defaultText(f.k, cap);
      const stEl = row.querySelector(".kss-ctl .kss-status");
      const text = status === /* not a wait: the loading-state comparison. */ "loading…" || status === "no serve" ? status : (s.status || "");
      const startedAt = context?.serverWait?.(ID) ?? s.waitStart;
      KElapsed.show(stEl, esc(text), startedAt != null, startedAt);
      stEl.className = "kss-status" + (text === "no serve" || s.cls === "bad" ? " bad" : (s.cls === "ok" ? " ok" : ""));
      const msg = row.querySelector(".kss-ret-msg");
      msg.textContent = s.msg || ""; msg.hidden = !s.msg;
    });
    const run = block.querySelector('.kss-ret-row[data-ret="run"]');
    run.querySelectorAll("button[data-act]").forEach(b => { b.disabled = !ready; });
    run.querySelector('[data-act="run"]').hidden = !(pol && pol.mode === "on");
    if (pol && pol.mode !== "on" && confirmPlan) { confirmPlan = null; out = null; drawOut(); }
    run.querySelector(".kss-ret-last").textContent = lastLine();
  }

  function render(spec, ctx) {
    context = ctx;
    status = ctx.serverStatus ? ctx.serverStatus(ID) : "";
    // a fresh open renders while the read is out: the last open's statuses and results do not carry over
    if (status === /* not a wait: the loading-state comparison. */ "loading…") { ST.clear(); out = null; confirmPlan = null; }
    const wrap = document.createElement("div");
    wrap.className = "kss-custom kss-ret"; wrap.dataset.id = ID;
    const note = document.createElement("p");
    note.className = "kss-ret-note kss-status bad"; note.hidden = true;
    wrap.appendChild(note);
    FIELDS.forEach(f => wrap.appendChild(fieldRow(f, ctx)));
    wrap.appendChild(runRow(ctx));
    const box = document.createElement("div");
    box.className = "kss-ret-out"; box.hidden = true; box.setAttribute("aria-live", "polite");
    wrap.appendChild(box);
    wrap._paint = (s) => { status = s; paint(); };
    block = wrap;
    paint();
    drawOut();
    return wrap;
  }

  KD.registerRowType("retention", render);
  window.KRetention = { bytes, reasonText, lastLine, FIELDS: FIELDS.map(f => f.k) };
})();
