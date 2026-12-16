// The workspace's data (docs/CHROME.md "The header"): one top-bar item,
// right of the GPU chip, says how much data the workspace holds. A person's reads "0.4 of 1 GiB" against their limit;
// the shared workspace (the owner's, or a serve with no people) reads only its size. A click opens a popover that says
// in plain words what is kept, for how long, what happens when it is full, and what the data is.
//
// Everything comes from GET /api/status `workspace` ({policy, usage_bytes, max_mib, ttl_hours, results_hours, full,
// people}); a status with no such block, or no `usage_bytes` key in it, shows no item. The words are the page's
// own, never the block's `line`, and its `age_s` is never shown. The breakdown is the op `workspace_usage`
// (serve/space.py:report:
// {usage_bytes, parts, rebuild, owners, rest}): the data by part and the largest kernels and projects. A serve that
// does not offer it shows the popover without the rows. Under the rows, "Free data older than N days" frees what is
// older than N days and can be made again or that nothing names (the op workspace_free with older_than_days,
// serve/space.py:free_old), never a source, a plan input but those a Run draws again from their seeds (the seed
// line, on by default) or an imported kernel's PTX or SASS: its button and the rows'
// "Can free" column show what a dry run of it
// would free for that N, asked when the popover opens and again when N changes, and the lines under it say per kind
// what goes and what stays and why, with a box for each optional line (the .h5 files of runs only a bench ledger names).
//
// The item draws once. The serve stamps the shell with `<html data-kg-workspace>` ("personal:1024", "personal:" for no
// limit, "shared:gg" for a shared workspace of 10 to 100 GiB, or "shared" before its first walk), so the item's slot is
// reserved, unseen, from the first paint at the width of the widest face that limit, or that size's magnitude, can show
// (`.ws-room`, a hidden copy, as the proof badge keeps its room). The status's number then lands in that slot; the slot
// never narrows while the page is open, and widens only when a shared workspace's size grows a magnitude. The breakdown is asked when the pointer or the
// focus reaches the item, so it has usually landed when the popover opens; its rows are drawn from the first frame and
// filled in place.
(function () {
  "use strict";
  const REFRESH_MS = 120000, MEASURE_MS = 10000, ASK_MS = 15000;
  const MIB = 1 << 20, GIB = 1 << 30, TIB = 1024 * GIB;
  // the breakdown's parts in one fixed order (serve/space.py:PARTS), each with what it is in a few words
  const PARTS = [["builds", "Builds", "SASS maps, cubins and CUDA build leftovers"],
                 ["results", "GPU results", "Runs, timings, traces, NCU reports"],
                 ["inputs", "Plan inputs", "Input buffers runs reuse, saved data"],
                 ["work", "Sources and notes", "Sources, plans, patches and history"],
                 ["caches", "Caches", "Speed up builds and tools"]];
  const OWNERS = 5;           // the largest kernels and projects drawn; the list shows all the op names
  const FRESH_MS = 10000;     // an answer this young, asked as the pointer came, is what an open shows
  const PART_WORDS = { builds: "builds", results: "results", inputs: "inputs", work: "sources", caches: "caches" };
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const num = (v) => typeof v === "number" && isFinite(v);
  const limited = (mib) => num(mib) && mib > 0;

  // a limit at its real value: "2 GiB", "10.5 GiB", "11.25 GiB"; "512 MiB" under one GiB
  function limitText(mib) {
    if (mib < 1024) return Math.round(mib) + " MiB";
    return String(Math.round(mib / 1024 * 100) / 100) + " GiB";
  }
  // a size on its own: whole MiB under 1000 ("149 MiB"), else GiB with one decimal ("12.3 GiB") under 1000, else TiB,
  // so no face reads "1000 MiB" or "1000.0 GiB"
  function sizeText(bytes) {
    const mib = Math.round(bytes / MIB);
    if (mib < 1000) return mib + " MiB";
    if (Math.round(bytes / GIB * 10) / 10 < 1000) return (bytes / GIB).toFixed(1) + " GiB";
    return (bytes / TIB).toFixed(1) + " TiB";
  }
  // a size's magnitude, as serve/server.py:size_magnitude stamps it: "m" for MiB, "g" to "ggg" for 1 to 3 whole GiB
  // digits, "t" for TiB; and the widest face of each, the room a shared workspace's item keeps
  function magnitude(bytes) {
    if (Math.round(bytes / MIB) < 1000) return "m";
    const g = Math.round(bytes / GIB * 10) / 10;
    return g < 1000 ? "g".repeat(String(Math.floor(g)).length) : "t";
  }
  const ROOMS = { m: "000 MiB", g: "0.0 GiB", gg: "00.0 GiB", ggg: "000.0 GiB", t: "000.0 TiB" };
  const SIZE_ROOM = "000.0 GiB";
  // a breakdown row's size: as above, with KiB for what is under a MiB and "none" for nothing
  function rowSize(bytes) {
    if (!num(bytes) || bytes <= 0) return "none";
    if (bytes < MIB) return Math.max(1, Math.round(bytes / 1024)) + " KiB";
    return sizeText(bytes);
  }
  // the usage against a GiB limit, in GiB: "<0.1" under 0.05, one decimal under 10, whole numbers from 10 on
  function gib(used) {
    const g = used / GIB;
    if (g < 0.05) return "<0.1";
    const r = Math.round(g * 10) / 10;
    return r >= 10 ? String(Math.round(g)) : r.toFixed(1);
  }
  // a person's face against a limit, and `room`, the widest face that limit can show (kept by the hidden copy):
  // "0.4 of 1 GiB" ("<0.1 of 1 GiB" is the widest up to 9999 GiB), or "300 of 512 MiB" for a limit under a GiB
  function personFace(used, mib) {
    const lim = limitText(mib);
    if (mib < 1024) return { text: Math.round(used / MIB) + " of " + lim, room: "0000 of " + lim };
    return { text: gib(used) + " of " + lim, room: "<0.1 of " + lim };
  }
  // a span of time in a sentence: "3 days" for whole days from 48 h, else hours, minutes under one
  function hoursText(h) {
    if (h >= 48 && h % 24 === 0) return h / 24 + " days";
    if (h < 1) { const m = Math.round(h * 60); return m + (m === 1 ? " minute" : " minutes"); }
    const r = Math.round(h * 10) / 10;
    return r + (r === 1 ? " hour" : " hours");
  }
  // a person's workspace upkeep (serve/personal_upkeep.py) in one sentence, as serve/server.py:_upkeep_words says it,
  // from retention.personal's results_hours; "" when it is off (0 or missing). It runs at the front's idle stop
  // (serve/people.py:IDLE_STOP_S, 15 minutes), which a request puts off, and a visible tab's own polls for at most
  // 4 hours after the last request (people.py:POLL_KEEPS_S); a hidden tab sends none (agentactivity.js sync, read()
  // below, importview.js FOLLOW and boundary.js liveOpen), and what it does send, its kernel say and its settings
  // keep-alive, moves no clock (people.py:CLOCKLESS)
  function upkeepText(hours) {
    if (!(num(hours) && hours > 0)) return "";
    return "Runs, captures and caches go once they are " + hoursText(hours) + " old and no request has come for " +
      "15 minutes (4 hours and 15 minutes while a studio tab stays in view), or sooner when the whole workspace " +
      "expires.";
  }
  // the slot to reserve before the status, from the shell's stamp; null for no stamp (an older serve)
  function stamped(attr) {
    if (typeof attr !== "string" || !attr) return null;
    if (attr === "shared") return { room: SIZE_ROOM };
    if (attr.startsWith("shared:")) return { room: ROOMS[attr.slice(7)] || SIZE_ROOM };
    const m = /^personal:(\d*(?:\.\d+)?)$/.exec(attr);
    if (!m) return null;
    const mib = m[1] ? Number(m[1]) : null;
    return { room: limited(mib) ? personFace(0, mib).room : SIZE_ROOM };
  }

  /** PURE: what the item shows for a status, or null for no item. Person or shared is the block's `policy` alone. A
   *  block with no `usage_bytes` key shows no item. `usage_bytes: null` (the serve's first walk of the workspace has
   *  not ended) keeps the slot reserved and unseen (`pending`), so no wrong number shows and the number lands in place. */
  function model(st) {
    const w = st && st.workspace;
    if (!w || typeof w !== "object" || !("usage_bytes" in w)) return null;
    if (w.policy !== "personal" && w.policy !== "shared") return null;
    const used = num(w.usage_bytes) && w.usage_bytes >= 0 ? w.usage_bytes : null;
    const person = w.policy === "personal";
    const mib = person && limited(w.max_mib) ? w.max_mib : null;
    const f = mib ? personFace(used || 0, mib)
      : { text: sizeText(used || 0), room: person ? SIZE_ROOM : used == null ? "" : ROOMS[magnitude(used)] };
    const p = w.people && typeof w.people === "object" ? w.people : null;
    return { person, text: used == null ? "" : f.text, room: f.room, pending: used == null, used,
             full: person && w.full === true, mib, limit: mib ? limitText(mib) : null,
             ttl: person && num(w.ttl_hours) && w.ttl_hours > 0 ? w.ttl_hours : null,
             upkeep: person ? upkeepText(w.results_hours) : "",
             people: p && num(p.ttl_hours) && p.ttl_hours > 0 ? { ttl: p.ttl_hours,
               limit: limited(p.max_mib) ? limitText(p.max_mib) : null,
               upkeep: upkeepText(p.results_hours) } : null };
  }

  // Keep previous H5, as the H5 pane reads it (h5store.js prevState): a line only where the serve offers it. Until
  // the settings' read has landed the line keeps its room unseen, so it fills in place.
  const H5_OFF = "A kernel's older run .h5 files are deleted on each new run of it, except the previous run's.";
  // the line for a count of previous runs kept (null: every one)
  const h5Line = (n) => (n == null ? "Keep previous H5 keeps every run's .h5 file."
    : n === 1 ? H5_OFF
    : n === 0 ? "A kernel's older run .h5 files are deleted on each new run of it."
    : "A kernel's older run .h5 files are deleted on each new run of it, except the previous " +
      n.toLocaleString("en-US") + " runs'.");
  function h5Html() {
    const H = window.H5Store;
    const prev = H && H.prevState ? H.prevState() : null;
    if (!prev) return "";
    if (!prev.known) return `<p class="ws-pending" aria-hidden="true">${esc(H5_OFF)}</p>`;
    if (!prev.offered) return "";
    return `<p>${esc(h5Line(prev.count))}</p>`;
  }

  /** PURE: the popover's sentences for a model. */
  function rulesHtml(m) {
    const p = (t, cls) => `<p${cls ? ` class="${cls}"` : ""}>${esc(t)}</p>`;
    const then = (t, more) => (more ? t + " " + more : t);     // a sentence and the upkeep's, if any
    let out = m.full ? p("Your workspace is full. Building and running stop until you delete kernels.", "ws-full") : "";
    if (m.used != null)
      out += p(m.person ? "You are using " + sizeText(m.used) + (m.limit ? " of your " + m.limit : "") + "."
        : "This workspace holds " + sizeText(m.used) + ".");
    if (!m.person) {
      out += p("This workspace is shared and has no data limit.");
      if (m.people)
        out += p(then("Each person's own workspace is kept " + hoursText(m.people.ttl) + " after their last action" +
                      (m.people.limit ? ", up to " + m.people.limit : "") + ".", m.people.upkeep));
      return out + h5Html();
    }
    if (m.ttl) out += p(then("Your work is kept for " + hoursText(m.ttl) + " after your last action.", m.upkeep));
    if (!m.limit) return out + p("It has no data limit.") + h5Html();
    return out +
      p("Everything in your workspace counts toward your " + m.limit + ": runs with their .h5 files, timelines and " +
        "NCU reports, captures, builds and projects.") +
      p("When it's full, files that can be made again go first: caches and build files that the next build " +
        "makes again, and ktime and trace memos that the next timing run makes again. The open kernel, a kernel in " +
        "use or shown since this serve started, within 15 minutes, and an imported kernel keep theirs. A " +
        "workspace that shares its limit with a group skips this step. Then the oldest runs and captures go, then " +
        "old builds that no kernel or bookmark uses. The " +
        "open kernel's newest run, each kernel's current version and your bookmarked (★) states are never removed to " +
        "make room. If nothing more can go, building and running stop until you delete kernels.") + h5Html();
  }

  // The breakdown: one row per part, always in the same order, then the total, then the largest kernels and
  // projects and a row for the others. Every row is drawn while the op is in flight and filled in place, so the
  // popover never reflows. How many owner rows there are comes from the last answer (OWNERS before any), because a
  // workspace with two kernels has two; owners past those rows count in the others' row. A failed or timed-out ask
  // shows the parts as unknown, never an older answer's numbers.
  let BY = null;              // this open's answer, or "failed"
  let ask = null;             // the ask in flight and its monotonic start, forgotten when the popover closes
  let rows = OWNERS;          // the owner rows to draw, from the last answer
  let rowsNext = null;        // an answer's owner rows while the popover is open, drawn from the next open
  const again = (v) => num(v) && v > 0 ? rowSize(v) : "";
  const plural = (n, one, many) => n.toLocaleString("en-US") + " " + (n === 1 ? one : many);
  function ownerHtml(o) {
    if (!o) return `<div class="ws-row ws-owner"><span class="ws-name">&nbsp;</span><span class="ws-v"></span>` +
      `<span class="ws-v"></span></div>`;
    const big = Object.keys(o.parts || {}).sort((a, b) => o.parts[b] - o.parts[a])[0];
    // what most of it is: its builds counted when they are the most, else the part's word
    const most = big === "builds" && o.builds > 0 ? plural(o.builds, "build", "builds")
      : big ? "mostly " + PART_WORDS[big] : "";
    const what = o.kind === "workspace" ? "outside any kernel or project" : (o.kind === "project" ? "project · " : "") + most;
    const name = o.kind === "workspace" ? "Workspace files" : o.name;
    // an owner's "Can free" stays blank: the dry run sizes each part, not each kernel or project
    return `<div class="ws-row ws-owner" data-owner="${esc(o.kind)}"><span class="ws-name" title="${esc(name)}">` +
      `<span class="ws-n">${esc(name)}</span><small>${esc(what)}</small></span>` +
      `<span class="ws-v">${esc(rowSize(o.bytes))}</span><span class="ws-v ws-again"></span></div>`;
  }
  function rowsHtml() {
    const r = BY && BY !== "failed" ? BY : null;
    const val = (v) => r ? rowSize(v) : BY === "failed" ? "unknown" : "—";
    const total = ask ? KElapsed.wait("", ask.startedAt, { spinner: false }) : esc(val(r && r.usage_bytes));
    // "Can free": the dry run's bytes of each part for the chosen N, blank until one lands
    const d = r && dryShown();
    // this workspace's own parts: at the root of personal workspaces the dry run's sums cover each person's too
    const own = d && (d.own || d.parts);
    const can = (k) => own && num(own[k]) ? again(own[k]) : "";
    // and their sum beside this workspace's total; the button says what the free takes across every workspace
    const ownTotal = (o) => Object.values(o).reduce((t, v) => t + (num(v) ? v : 0), 0);
    if (LIST && r) return listHtml(r);
    let out = `<div class="ws-row ws-head"><span></span><span class="ws-v">Size</span><span class="ws-v">Can free</span></div>`;
    out += PARTS.map(([k, label, what]) =>
      `<div class="ws-row ws-part" data-part="${k}"><span class="ws-name">${esc(label)}<small>${esc(what)}</small></span>` +
      `<span class="ws-v">${esc(val(r && r.parts[k]))}</span><span class="ws-v ws-again">${esc(can(k))}</span></div>`)
      .join("");
    out += `<div class="ws-row ws-total"><span>Total</span><span class="ws-v">${total}</span>` +
      `<span class="ws-v ws-again">${esc(d ? again(d.own ? ownTotal(d.own) : d.total) : "")}</span></div>`;
    out += `<div class="ws-row ws-sub"><span>Largest</span><span></span><span></span></div>`;
    const owners = r ? r.owners : [];
    for (let i = 0; i < rows; i++) out += ownerHtml(owners[i]);
    // the others' row: the answer's rest, and its owners past the rows drawn
    const past = owners.slice(rows);
    const rest = r ? { owners: past.length + (r.rest.owners || 0),
                       bytes: past.reduce((a, o) => a + o.bytes, r.rest.bytes || 0) } : null;
    const any = rest && rest.owners > 0;
    const more = any && esc(plural(rest.owners, "more kernel or project", "more kernels and projects"));
    return out + `<div class="ws-row ws-owner ws-rest"><span class="ws-name">${!any ? "&nbsp;" : past.length
      ? `<button type="button" class="ws-more" id="wsMore">${more}</button>` : more}</span>` +
      `<span class="ws-v">${any ? esc(rowSize(rest.bytes)) : ""}</span><span class="ws-v ws-again"></span></div>`;
  }

  // The workspace rules (serve/space_rules.py): under the breakdown, what the rules' last hourly pass removes at the
  // next pass and what falls due over the days ahead if the kernels stay idle, per part, from the breakdown's `rules`
  // block (op workspace_usage). Nothing shows before the first pass. The rules are on by default, so report-only
  // mode (preview) is a stored setting, or one the serve forces when its setting cannot be read, which the note
  // then says (policy_error). In preview the note says that nothing is removed until a person turns the rules on,
  // but for the plan inputs a Run draws again, which still go while plan_inputs is on.
  const AUTO_PARTS = [["caches", "Caches"], ["builds", "Build leftovers"], ["inputs", "Plan inputs"],
                      ["unrecorded", "Saved data with no record"]];
  // a setting's idle time in words: whole hours below a day (the least is an hour), else days to a tenth
  function daysText(d) {
    if (!num(d)) return "";
    if (d < 1) { const h = Math.round(d * 24); return h === 1 ? "1 hour" : h + " hours"; }
    const r = Math.round(d * 10) / 10;
    return r === 1 ? "1 day" : r + " days";
  }
  const dash = (v) => num(v) && v > 0 ? rowSize(v) : "—";
  // What happens to a saved data file (a plan's .data.h5), by the setting unrecorded_data (serve/space_rules.py, "saved data
  // with no record"), and how to keep one: the rules judge only a name that ends in .data.h5 right in a plan's folder,
  // so a renamed file stays. "" from a serve without the setting.
  function savedText(s) {
    const how = s.unrecorded_data;
    if (!["age_and_floor", "floor_only", "never"].includes(how)) return "";
    const after = daysText(s.input_idle_days), floor = num(s.free_floor_gib) && s.free_floor_gib > 0;
    const keep = " To keep one, rename it so that its name no longer ends in .data.h5 and point its plan at the new name.";
    if (how === "age_and_floor")
      return "A saved data file (a plan's .data.h5) expires after " + after + " idle" +
        (floor ? ", or sooner if the disk runs short" : "") + ", even one that nothing can make again." + keep;
    return "A saved data file that a conversion made and recorded (its name holds the hash of its bytes, and its TOML " +
      "plan names the Python plan that drew it) expires after " + after + " idle and comes back when that plan is " +
      "converted again; one with no such record " +
      (how === "floor_only" && floor ? "goes only if the disk runs short." : "is never removed.") + keep;
  }
  /** PURE: the rules' block for a `rules` answer, "" for none; `clock` writes a time of day. */
  function autoHtml(rules, clock) {
    if (!rules || typeof rules !== "object") return "";
    const note = (t) => `<p class="ws-auto-note">${esc(t)}</p>`;
    // a preview the serve forced, because its setting cannot be read, says why (serve/usage.py workspace_usage),
    // whatever the last pass, whose settings are cached, still shows: failed, off, or the rules or plan inputs on
    const forced = rules.policy_error ? note("Report only: " + rules.policy_error + ".") : "";
    if (rules.error) return forced + note("The workspace rules' last pass failed: " + rules.error);
    if (rules.mode === "off") return forced + note("The workspace rules are off: nothing is removed automatically.");
    if (!rules.now) return forced;
    const s = rules.settings || {}, ahead = Array.isArray(rules.ahead) ? rules.ahead : [];
    const later = (k) => ahead.reduce((t, d) => t + (num(d[k]) ? d[k] : 0), 0);
    const when = num(rules.next_ns) && clock ? "At " + clock(rules.next_ns) : "Next pass";
    let out = `<div class="ws-row ws-head"><span>Removed automatically</span><span class="ws-v">${esc(when)}</span>` +
      `<span class="ws-v">${esc("Next " + ahead.length + " days")}</span></div>`;
    // the row of saved data with no record only from a serve that has the rule, and while it may remove some: never
    // under never, nor under floor_only with no floor
    const floorOn = num(s.free_floor_gib) && s.free_floor_gib > 0;
    const parts = AUTO_PARTS.filter(([k]) => k !== "unrecorded" || (k in rules.now && s.unrecorded_data !== "never" &&
      (s.unrecorded_data !== "floor_only" || floorOn)));
    out += parts.map(([k, label]) => `<div class="ws-row ws-auto-part" data-part="${k}"><span class="ws-name">` +
      `${esc(label)}</span><span class="ws-v">${esc(dash(rules.now[k]))}</span><span class="ws-v">${esc(dash(later(k)))}` +
      `</span></div>`).join("");
    const same = s.cache_idle_days === s.build_idle_days;
    const allSame = same && s.input_idle_days === s.cache_idle_days;
    out += note("A kernel idle " + daysText(s.cache_idle_days) + (allSame
      ? " loses its caches, its build leftovers, the plan inputs its TOML plan draws again and the data a " +
        "conversion of its Python plan saved."
      : (same ? " loses its caches and build leftovers"
        : " loses its caches, idle " + daysText(s.build_idle_days) + " its build leftovers") + ", and idle " +
        daysText(s.input_idle_days) + " the plan inputs its TOML plan draws again and the data a conversion of its " +
        "Python plan saved.") +
      // the cap and the floor take from kernels not yet idle, but never one a page showed this recently
      // (serve/space_rules.py:SHOWN_NOW_NS), and every idle time is at least an hour (retention.RULE_BOUNDS)
      " Nothing goes from a kernel a run is using or one open in a tab someone used in the last 15 minutes, and a" +
      " kernel's idle time counts from its last use, such a tab included." +
      (!num(s.active_cache_gib) ? "" : s.active_cache_gib > 0 ? " Once the caches of the kernels still active hold " +
        "more than " + s.active_cache_gib + " GiB in all, they go too, the longest idle first."
        : " The caches of the kernels still active go at each pass too.") +
      (num(s.free_floor_gib) && s.free_floor_gib > 0 ? " If the disk would hold less than " + s.free_floor_gib +
        " GiB free once the rest has gone, the plan inputs and " + (s.unrecorded_data && s.unrecorded_data !== "never"
        ? "saved data" : "conversions' saved data") + " of the kernels still active" +
        // under floor_only no saved data with no record goes by age, so the floor takes an idle kernel's too
        (s.unrecorded_data === "floor_only" ? ", and the saved data with no record of every kernel," : "") + " go " +
        "too, the longest idle first, until enough would be free." : "") +
      " Sources, plans, notes, history and GPU results are never removed.");
    const saved = savedText(s);
    if (saved) out += note(saved);
    if (forced)
      out += forced;
    // retention.py plan_inputs: in preview the plan inputs a Run draws again still go
    else if (rules.mode === "preview" && s.plan_inputs === "on")
      out += note("Report only, as the rules are set to preview here, but for plan inputs a Run draws again: they " +
        "go from a kernel idle " + (daysText(s.input_idle_days) || "a while") + ", and its next Run draws them " +
        "again first. Nothing else is removed until the rules are switched on.");
    else if (rules.mode === "preview")
      out += note("Report only, as the rules are set to preview here: nothing is removed until they are switched on.");
    const got = rules.applied && rules.applied.freed;
    if (got) {
      const sum = Object.values(got).reduce((t, v) => t + (num(v) ? v : 0), 0);
      out += note(sum > 0 ? "The last pass removed " + rowSize(sum) + "." : "The last pass removed nothing.");
    }
    return out;
  }

  // Every kernel and project: the others' row opens them all in the rows' own box, at its height, scrolling, and Back
  // (or a close) returns to the parts.
  let LIST = false;
  function listHtml(r) {
    return `<div class="ws-all"><div class="ws-row ws-head ws-allhead"><span class="ws-name">` +
      `<button type="button" class="ws-back" id="wsBack">Back</button></span>` +
      `<span class="ws-v">Size</span><span class="ws-v"></span></div>${r.owners.map(ownerHtml).join("")}` +
      (r.rest.owners > 0 ? `<div class="ws-row ws-owner ws-rest"><span class="ws-name">${esc(plural(r.rest.owners,
        "more kernel or project", "more kernels and projects"))}</span><span class="ws-v">${esc(rowSize(r.rest.bytes))}` +
        `</span><span class="ws-v ws-again"></span></div>` : "") + `</div>`;
  }
  function listEnd() {
    LIST = false;
    const el = $("wsPopRows");
    if (el) { el.classList.remove("ws-listing"); el.style.height = ""; }
  }

  // Free data older than N days: one row under the breakdown, "Free data older than [7] days" and a button whose words
  // are what it would free ("Free 4.3 GiB", off at "Nothing to free"), from a dry run of the op workspace_free asked
  // when the popover opens and again a moment after N changes. A press turns the row into one confirmation in the page,
  // "Delete 4.3 GiB older than 7 days? [Delete] [Cancel]"; Delete runs the free, the line under the row says what it
  // freed, and the breakdown the op measured after is drawn in place. The row and its two lines keep their room from
  // the first frame (built once, filled in place), so nothing moves. N is this viewer's own, kept in the browser.
  const DAYS_KEY = "kscope.ws.freeDays", DAYS_DEFAULT = 7, DAYS_MAX = 3660, DRY_WAIT_MS = 350;
  // the dry run reads every run, trace, comparison and old version of the workspace to size them, which takes tens of
  // seconds in a large one (85 GiB on one host took 36 s), and the status line shows its clock meanwhile, so a
  // slow answer is a wait the person sees, not "Could not measure". It is never given up: past DRY_ASK_MS the line says
  // it is still measuring and the answer lands when the serve sends it (the first after the free reads a version's
  // files once, serve/space.py:FILE_SETS_MEMO, may take minutes)
  const DRY_ASK_MS = 180000;
  // the free button's widest words, one a line in its data-room, which a hidden line under its face lays out (as
  // .ws-room does for the item), so the size lands in place
  const FREE_ROOM = ["Free 000.0 GiB", "Nothing to free"].join("\n");
  // a confirmation's buttons ignore presses this long after it appears, so the second press of a double click on
  // Free neither deletes nor cancels
  const ARM_MS = 500;
  // what goes and what stays, in the words of serve/space.py:free_old: a CUDA kernel's build leftovers go because the
  // serve compiles it again, and an imported kernel keeps its PTX and SASS because nothing here can make them again
  const GOES = "This deletes runs, timings, traces and NCU reports, old versions nothing keeps, CUDA build leftovers, " +
    "caches and folders no kernel claims, which the next build or run makes again or nothing names. Imported kernels " +
    "(Triton, uploaded cubins) keep their PTX and SASS, because nothing here can rebuild them. Sources and plans " +
    "stay, and so do a kernel's notes, saved data and plan inputs (unless their box is ticked), as a folder no kernel " +
    "claims does unless it holds only build leftovers and caches, and the versions and runs a head, a verdict, a " +
    "bookmark or a plan keeps, as the lines above say.";
  // the lines under the free row: what the free takes and keeps of each kind (serve/space.py:KINDS, in its order), and
  // why it keeps what it keeps (serve/space.py:KEPT_WHY, `<kind>.<reason>` in the answer's `kept`)
  const KIND_WORDS = [["versions", "Old versions"], ["results", "Runs and traces"],
                      ["ledger_h5", "Run .h5 files only a bench ledger names"], ["caches", "Caches and memos"],
                      ["build_files", "CUDA build leftovers"], ["folders", "Folders no kernel claims"],
                      ["seed_inputs", "Plan inputs a Run draws again from their seeds in seconds"],
                      ["inputs", "Plan inputs"]];
  const KEPT_WORDS = {
    "versions.head": "a head names", "versions.verdict": "a verdict measured", "versions.bookmark": "bookmarked",
    "versions.note": "with a note", "versions.imported": "imported kernels'", "versions.plan": "a plan names",
    "versions.reads": "a plan's code reads files", "versions.result": "tied to kept results",
    "versions.base": "bases of kept versions",
    "versions.source": "the only copy of a source", "versions.work": "a draft, patch tree, ledger or run job names",
    "versions.unread": "a plan, draft, patch tree or folder listing could not be read",
    "versions.history": "a plan history too big or broken to read",
    "results.verdict": "a verdict, review or bookmark keeps", "results.plan": "a plan names",
    "results.reads": "a plan's code reads files", "results.young": "tied to newer items",
    "results.unread": "a plan or folder listing could not be read",
    "results.history": "a plan history too big or broken to read",
    "results.ledger": "a bench ledger names",
    "caches.verdicts": "schedule verdicts", "caches.kept": "shadow tree and kept memos",
    "folders.young": "written recently", "folders.files": "holding files no build or tool makes again",
    "folders.named": "a plan or project names", "folders.reads": "a plan's code reads files",
    "folders.unread": "a plan, project or folder listing could not be read",
    "folders.history": "a plan history too big or broken to read",
    "seed_inputs.reads": "a plan's code reads files",
    "seed_inputs.unread": "a plan or folder listing could not be read",
    "seed_inputs.history": "a plan history too big or broken to read",
    "inputs.plan": "a plan may read",
    // a real free's batch that the workspace kept changing under, kept for the next free (a dry run never says it)
    "versions.changed": "changed while the free ran", "results.changed": "changed while the free ran",
    "ledger_h5.changed": "changed while the free ran", "folders.changed": "changed while the free ran",
    "seed_inputs.changed": "changed while the free ran",
    // a batch the store was too busy to check within a second (serve/space.py:IN_WRITE_S), kept for the next free
    "versions.slow": "too busy to check, left for the next free",
    "results.slow": "too busy to check, left for the next free",
    "ledger_h5.slow": "too busy to check, left for the next free" };
  // the optional lines (serve/space.py:LINES) on and off, as the last answer said them, so their defaults are the
  // serve's; a box ticked sends the lines on by name
  let LINES_ON = null;
  const linesAsked = () => (LINES_ON ? Object.keys(LINES_ON).filter((k) => LINES_ON[k]) : undefined);
  // each optional line's bytes while it is off, kept for its one reason
  const LINE_KEPT = { ledger_h5: "ledger_h5.ledger", seed_inputs: "seed_inputs.seeds" };
  function readDays() {
    let v = null;
    try { v = window.localStorage.getItem(DAYS_KEY); } catch (e) { v = null; }
    const n = v == null ? NaN : Number(v);
    return Number.isInteger(n) && n >= 0 && n <= DAYS_MAX ? n : DAYS_DEFAULT;
  }
  let DAYS = DAYS_DEFAULT;    // the N chosen, or null while the field holds no whole number from 0 to 3660
  // the last dry run's answer {days, total, parts, stale}, or {days, failed: true}; a close makes it
  // stale, so it is drawn until the next open's own lands but never freed from
  let DRY = null;
  // the dry runs in flight by N, each {startedAt, gen}. One outlives a close and a change of N, so a reopen or a return
  // to that N waits for it instead of asking the serve to read the whole workspace again; a free bumps dryGen, so one
  // asked before the free lands as nothing
  const dryAsks = new Map();
  let dryGen = 0;
  let dryTimer = null;
  let CONFIRM = false;        // the row asks "Delete … ?"
  let armedAt = 0;            // when the confirmation's buttons take a press (performance.now())
  let FREEING = null;         // {startedAt} while a free runs
  let FREED = "";             // what the last free of this open did
  let FREEANS = null;         // its answer, whose lines under the row show while FREED does
  // A free's answer can be cut on its way while the serve's free goes on: a front or door in between stops waiting
  // (the door's limit is an hour, frontdoor.py:BACKEND_TIMEOUT_S), the network drops, or a release's restart cuts the
  // hop (killed_by_restart). Every answer of the serve's own names its stage, so any answer without one, or the
  // transport's own (unreachable, malformed), says only that the answer did not arrive, never that the free failed.
  const FREE_CUT = "The free's answer did not arrive, but it may still be running. Open this again later to see " +
    "what is left.";
  const freeCut = (r) => !r || typeof r !== "object" || !r.stage || r.stage === "unreachable" ||
    r.stage === "malformed" || r.code === "killed_by_restart";
  // the dry run's answer says a real free runs in the serve (usage.py:_op_workspace_free free_running). Nothing asks
  // again on its own, because an open tab's repeated asks would keep its serve from its idle stop, but
  // such an answer is never kept for a later ask (runDry), so the next open, N or tick asks afresh.
  const FREE_RUNNING = "A free of old data is running. These sizes are what is left so far. Open this again after it " +
    "ends to see what is left.";
  const FREE_RUNNING_TITLE = "A free of old data is running in this workspace. Open this again after it ends.";
  // the dry run's own answer for `days`, or null while none has landed for it this open
  const dryFor = (days) => DRY && !DRY.failed && !DRY.stale && DRY.days === days ? DRY : null;
  // what the button and "Can free" show: the last answer, while N's own is on its way
  const dryShown = () => DRY && !DRY.failed ? DRY : null;
  /** PURE: the summary of a free's answer, naming only what went: "Freed 4.1 GiB from 6,631 runs, 771 traces and
   *  caches. 1.2 GiB in use stayed." Comparisons and failed runs count as runs, captures as traces. At the root of
   *  personal workspaces it says in how many workspaces (`stores`), and how many did not answer or were not reached. */
  function freedText(r) {
    const c = r.counts || {}, n = (k) => (num(c[k]) && c[k] > 0 ? c[k] : 0);
    const many = (k, one, more) => k.toLocaleString("en-US") + " " + (k === 1 ? one : more);
    const runs = n("runs") + n("comparisons") + n("failed_runs");
    const what = [[runs, "run", "runs"], [n("captures"), "trace", "traces"], [n("versions"), "version", "versions"],
                  [n("ledger_files"), "run .h5 file", "run .h5 files"],
                  [n("build_files"), "CUDA build file", "CUDA build files"],
                  [n("folder_files"), "file of unclaimed folders", "files of unclaimed folders"]]
      .filter(([k]) => k > 0).map(([k, one, more]) => many(k, one, more));
    if (n("cache_files")) what.push("caches");
    const list = what.length > 1 ? what.slice(0, -1).join(", ") + " and " + what[what.length - 1] : what.join("");
    const kept = r.kept && num(r.kept.in_use_bytes) && r.kept.in_use_bytes > 0
      ? " " + rowSize(r.kept.in_use_bytes) + " in use stayed." : "";
    const others = (num(r.unknown) && r.unknown > 0 ? " " + many(r.unknown, "workspace", "workspaces") + " did not answer." : "") +
      (num(r.skipped) && r.skipped > 0 ? " " + many(r.skipped, "workspace was", "workspaces were") + " not reached." : "");
    const where = num(r.stores) && r.stores > 1 ? " in " + r.stores + " workspaces" : "";
    // a release's drain stopped the free between two removals (serve/space.py:free_old): the rest waits for the next
    const stopped = r.stopped === true ? " It stopped for a serve restart; press Free again to free the rest." : "";
    return (num(r.freed_bytes) && r.freed_bytes > 0
      ? "Freed " + rowSize(r.freed_bytes) + where + (list ? " from " + list : "")
      : "Nothing was freed" + where) + "." + kept + others + stopped;
  }
  // the row's elements, made once in #wsPopFree and filled in place
  function freeBuild() {
    const box = $("wsPopFree");
    if (!box || box.firstChild) return;
    box.innerHTML = `<div class="ws-freectl"><label class="ws-freeask" id="wsFreeAsk">Free data older than ` +
      `<input type="number" class="ws-days" id="wsFreeDays" min="0" max="${DAYS_MAX}" step="1" inputmode="numeric"> days</label>` +
      `<span class="ws-freeq" id="wsFreeQ" hidden></span><span class="ws-act">` +
      `<button type="button" class="ws-free ws-yes" id="wsFreeYes" hidden>Delete</button>` +
      `<button type="button" class="ws-free ws-sized" id="wsFree" data-room="${esc(FREE_ROOM)}">` +
      `<span class="ws-face">${/* not a wait: the button's label until a size is known (the status line under it times the dry run); the press asks to confirm. */ "Free …"}</span></button>` +
      `<button type="button" class="ws-free" id="wsFreeNo" hidden>Cancel</button></span></div>` +
      `<div class="ws-freed" id="wsFreed" role="status"><span>&nbsp;</span></div>` +
      `<div class="ws-kinds" id="wsFreeKinds"></div>` +
      `<p class="ws-goes">${esc(GOES)}</p>`;
    $("wsFreeKinds").addEventListener("change", onLine);
    DAYS = readDays();
    $("wsFreeDays").value = String(DAYS);
    $("wsFreeDays").addEventListener("input", onDays);
    $("wsFreeDays").addEventListener("change", () => { if (DAYS != null) $("wsFreeDays").value = String(DAYS); });
    $("wsFreeDays").addEventListener("keydown", (e) => { if (e.key === "Enter" && !$("wsFree").disabled) confirmFree(); });
    $("wsFree").addEventListener("click", confirmFree);
    $("wsFreeYes").addEventListener("click", () => { if (armed()) freeOld(); });
    $("wsFreeNo").addEventListener("click", () => { if (armed()) { CONFIRM = false; paintFree(); $("wsFree").focus(); } });
  }
  function onDays() {
    const v = $("wsFreeDays").value.trim(), n = Number(v);
    DAYS = v !== "" && Number.isInteger(n) && n >= 0 && n <= DAYS_MAX ? n : null;
    if (DAYS != null) { try { window.localStorage.setItem(DAYS_KEY, String(DAYS)); } catch (e) { /* this view's only */ } }
    FREED = "";
    FREEANS = null;
    askDry(false);
    if (POP && POP.isOpen()) paintPop();
  }
  // an optional line ticked on or off: the dry run is asked again with the lines now on, and one asked before lands as
  // nothing
  function onLine(e) {
    const box = e.target.closest("input[data-line]");
    if (!box || FREEING) return;
    LINES_ON = Object.assign({}, LINES_ON, { [box.dataset.line]: box.checked });
    FREED = "";
    FREEANS = null;
    DRY = null;
    dryGen += 1;
    dryAsks.clear();
    askDry(true);
    if (POP && POP.isOpen()) paintPop();
  }
  /** PURE: the lines under the free row for answer `a` (a dry run's or a free's): per kind, what goes and what stays
   *  and why, largest first, and the optional lines as boxes to tick, each with the bytes it takes when ticked. */
  function kindsHtml(a, freed) {
    if (!a || !a.kinds || !a.kept) return "";
    const n = (v) => (num(v) && v > 0 ? v : 0);
    let out = "";
    for (const [k, label] of KIND_WORDS) {
      const keeps = Object.keys(KEPT_WORDS).filter((r) => r.startsWith(k + ".") && n(a.kept[r]))
        .sort((x, y) => a.kept[y] - a.kept[x]).map((r) => rowSize(a.kept[r]) + " " + KEPT_WORDS[r]);
      if (k in LINE_KEPT) {
        // a box with the bytes the line takes when ticked, and what keeps them while it is ticked
        const on = !!(a.lines && a.lines[k]), size = n(a.kinds[k]) || n(a.kept[LINE_KEPT[k]]);
        if (size || keeps.length) {
          out += `<label class="ws-kind ws-line"><span><input type="checkbox" data-line="${k}"` +
            `${on ? " checked" : ""}${FREEING ? " disabled" : ""}> ${esc(label)}</span>` +
            `<span class="ws-v">${size ? esc(rowSize(size)) : ""}</span>` +
            (keeps.length ? `<small>keeps ${esc(keeps.join(", "))}</small>` : "") + `</label>`;
        }
        continue;
      }
      if (!n(a.kinds[k]) && !keeps.length) continue;
      out += `<div class="ws-kind"><span>${esc(label)}</span><span class="ws-v">` +
        `${n(a.kinds[k]) ? esc((freed ? "freed " : "frees ") + rowSize(a.kinds[k])) : ""}</span>` +
        (keeps.length ? `<small>keeps ${esc(keeps.join(", "))}</small>` : "") + `</div>`;
    }
    if (n(a.kept.in_use_bytes)) {
      out += `<div class="ws-kind"><span>In use</span><span class="ws-v"></span>` +
        `<small>keeps ${esc(rowSize(a.kept.in_use_bytes))} a request was using</small></div>`;
    }
    return out;
  }
  const armed = () => performance.now() >= armedAt;
  function confirmFree() {
    if (!dryFor(DAYS) || !(dryFor(DAYS).total > 0) || dryFor(DAYS).running || FREEING || CONFIRM) return;
    CONFIRM = true;
    armedAt = performance.now() + ARM_MS;
    paintFree();
    $("wsFreeNo").focus();
  }
  function askDry(now) {
    clearTimeout(dryTimer);
    dryTimer = null;
    if (DAYS == null || !(window.Panes && Panes.op)) return;
    if (now) runDry(); else dryTimer = setTimeout(runDry, DRY_WAIT_MS);
  }
  async function runDry() {
    dryTimer = null;
    const days = DAYS;
    if (days == null || FREEING || dryAsks.has(days) || (dryFor(days) && !dryFor(days).running)) return;
    const mine = { startedAt: KElapsed.now(), gen: dryGen };
    dryAsks.set(days, mine);
    if (POP && POP.isOpen()) paintPop();          // the status line's clock starts now
    const timer = setTimeout(() => { mine.late = true; if (POP && POP.isOpen()) paintPop(); }, DRY_ASK_MS);
    let r = null;
    const body = { older_than_days: days, dry_run: true, lines: linesAsked() };
    try { r = await Panes.op("workspace_free", body); }
    catch (e) { r = null; }
    clearTimeout(timer);
    if (dryAsks.get(days) === mine) dryAsks.delete(days);
    // a free ran meanwhile, or N is another now: the answer is not this view's
    if (mine.gen !== dryGen || days !== DAYS) { if (POP && POP.isOpen()) paintPop(); return; }
    DRY = r && r.ok !== false && num(r.would_free_bytes) && r.parts && typeof r.parts === "object"
      ? { days, total: r.would_free_bytes, parts: r.parts,
          own: r.own_parts && typeof r.own_parts === "object" ? r.own_parts : null, stores: num(r.stores) ? r.stores : 1,
          // workspaces the free reaches whose size is not in the total: they did not answer in time or were not reached
          unmeasured: (num(r.unknown) ? r.unknown : 0) + (num(r.skipped) ? r.skipped : 0),
          // people whose serve is not running: the free leaves their workspace as it is
          notRunning: num(r.not_running) ? r.not_running : 0,
          // what goes and what stays of each kind, for the lines under the row
          kinds: r.kinds && typeof r.kinds === "object" ? r.kinds : null, kept: r.kept && typeof r.kept === "object" ? r.kept : null,
          lines: r.lines && typeof r.lines === "object" ? r.lines : null,
          // a real free runs in the serve meanwhile (one whose answer was cut, or another tab's): the sizes are so far
          running: r.free_running === true }
      : { days, failed: true };
    // the serve's defaults for the optional lines, until this view ticks one
    if (!LINES_ON && DRY.lines) LINES_ON = Object.assign({}, DRY.lines);
    // one that lands while the popover is closed is drawn at the next open until that open's own lands
    if (!(POP && POP.isOpen())) { if (!DRY.failed) DRY.stale = true; return; }
    paintPop();
  }
  function paintFree() {
    const box = $("wsPopFree");
    if (!box) return;
    freeBuild();
    box.hidden = false;
    const d = dryFor(DAYS), failed = DRY && DRY.failed && DRY.days === DAYS;
    const btn = $("wsFree"), q = $("wsFreeQ");
    $("wsFreeAsk").hidden = CONFIRM;
    q.hidden = !CONFIRM;
    btn.hidden = CONFIRM;
    $("wsFreeYes").hidden = $("wsFreeNo").hidden = !CONFIRM;
    // the question stays short so it fits a narrow popover, and the status line under it gives the days; an owner's
    // free that covers several workspaces names them all, those whose size is not in the total included
    const reach = d ? d.stores + (d.unmeasured || 0) : 1;
    if (CONFIRM && d) q.textContent = "Delete " + rowSize(d.total) + (reach > 1 ? " in " + reach + " workspaces" : "") + "?";
    // the button's words: what it would free, kept while N's own dry run is on its way, "Free …" before any; the
    // button keeps the room of its widest words (FREE_ROOM), so a size that lands moves nothing
    // while a free runs in the serve the button says so, off, and its title says when to look again
    const shown = d || dryShown();
    btn.firstChild.textContent = d && d.running ? "Freeing" : shown
      ? (shown.total > 0 ? "Free " + rowSize(shown.total) : "Nothing to free")
      : /* not a wait: the button's label until a size is known; the status line under it times the dry run. */ "Free …";
    btn.title = d && d.running ? FREE_RUNNING_TITLE : "";
    btn.disabled = !!FREEING || !d || !(d.total > 0) || d.running;
    $("wsFreeDays").disabled = !!FREEING;
    let line = "";
    if (FREEING) line = KElapsed.wait("Freeing", FREEING.startedAt, { spinner: false });
    else if (CONFIRM) line = esc("Older than " + plural(DAYS, "day", "days") + ". This cannot be undone." +
      (d && d.unmeasured > 0 ? " " + plural(d.unmeasured, "workspace", "workspaces") + " did not answer in time, so " +
        (d.unmeasured === 1 ? "its" : "their") + " old data is not in that size." : "") +
      (d && d.notRunning > 0 ? " " + plural(d.notRunning, "workspace was", "workspaces were") +
        " not running, so " + (d.notRunning === 1 ? "its" : "their") + " old data stays." : ""));
    else if (d && d.running) line = esc(FREE_RUNNING);
    else if (FREED) line = esc(FREED);
    else if (DAYS == null) line = esc("Enter a whole number of days from 0 to " + DAYS_MAX + ".");
    // N's dry run on its way: the wait shows its clock, also while the button still shows an earlier answer, and ahead
    // of an earlier failure for the same N that this ask retries
    else if (!d && dryAsks.has(DAYS)) {
      const asking = dryAsks.get(DAYS);
      line = KElapsed.wait(asking.late ? "Still measuring what can be freed" : "Measuring what can be freed",
                           asking.startedAt, { spinner: false });
    }
    else if (failed) line = esc("Could not measure what can be freed.");
    // the lines under the row: the free's own answer while its summary shows, else the dry run's
    const kinds = kindsHtml(FREED && FREEANS ? FREEANS : d || dryShown(), !!(FREED && FREEANS));
    if ($("wsFreeKinds").innerHTML !== kinds) $("wsFreeKinds").innerHTML = kinds;
    const span = $("wsFreed").firstChild;
    if (span.innerHTML !== (line || "&nbsp;")) {
      span.querySelectorAll(".ks-elapsed").forEach(KElapsed.stop);
      span.innerHTML = line || "&nbsp;";
    }
  }
  async function freeOld() {
    const d = dryFor(DAYS);
    if (FREEING || !CONFIRM || !d || !(window.Panes && Panes.op)) return;
    CONFIRM = false;
    FREEING = { startedAt: KElapsed.now() };
    FREEANS = null;
    FREED = "";
    paintPop();
    let r = null;
    try { r = await Panes.op("workspace_free", { older_than_days: d.days, lines: linesAsked() }); } catch (e) { r = null; }
    FREEING = null;
    ask = null;                                   // a breakdown asked before the free is older than its answer
    DRY = null;                                   // what is left to free is asked again
    dryGen += 1;                                  // and a dry run asked before the free lands as nothing
    dryAsks.clear();
    const seen = POP && POP.isOpen();             // closed meanwhile: the next open shows the breakdown, not this line
    const u = r && r.ok !== false && r.usage;
    if (u && u.parts && Array.isArray(u.owners)) {
      FREED = seen ? freedText(r) : "";
      FREEANS = seen && r.kinds && r.kept ? r : null;
      BY = { usage_bytes: u.usage_bytes, parts: u.parts, rebuild: u.rebuild || {}, owners: u.owners,
             rest: u.rest || { owners: 0, bytes: 0 } };
      landed = performance.now();
    } else {
      FREED = !seen ? "" : freeCut(r) ? FREE_CUT : r.code === "free_running" && r.error ? String(r.error)
        : "Could not free data" + (r.error ? ": " + r.error : "");
      BY = null;                                  // some may have gone: the breakdown is asked again
      askBreakdown();
    }
    if (seen) askDry(true);
    if (POP && POP.isOpen()) { paintPop(); if ($("wsFree")) $("wsFree").focus(); }
    read();                                       // the item shows what is left
  }

  const $ = (id) => document.getElementById(id);
  let M = null, ST = null, POP = null, lastRules = "";
  let closing = false;        // true while a close gives the focus back to the item

  function paintPop() {
    if (!M || !$("wsPopRules")) return;
    const rules = rulesHtml(M);
    if (rules !== lastRules) { $("wsPopRules").innerHTML = rules; lastRules = rules; }
    const el = $("wsPopRows");
    if (LIST && !(BY && BY !== "failed")) listEnd();       // a re-read under way: the parts show its wait
    {                                 // written again, the list keeps its place and the focus its button
      const all = el.querySelector(".ws-all"), top = all ? all.scrollTop : 0;
      const focus = el.contains(document.activeElement) ? document.activeElement.id : "";
      el.innerHTML = rowsHtml();
      const list = el.querySelector(".ws-all");
      if (list) list.scrollTop = top;
      if (focus && $(focus)) $(focus).focus();
    }
    paintFree();
    const auto = $("wsPopAuto");
    if (auto) {
      const html = autoHtml(BY && BY !== "failed" ? BY.rules : null,
                            (ns) => new Date(ns / 1e6).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }));
      if (auto.innerHTML !== html) auto.innerHTML = html;
      auto.hidden = !html;
    }
    $("wsPopFoot").hidden = !(M.person && M.limit);
    // the owner's popover on a studio with people: a person's popover never shows it, and the door makes an
    // invite only for the owner's session anyway (frontdoor.py:INVITE)
    if ($("wsPopInvite")) $("wsPopInvite").hidden = !(!M.person && M.people);
  }

  // The public sign-up: under the owner's invite, one line of its
  // counts and the box that sets its limit, read and set with the owner's session (GET and POST /_kg/public-invite,
  // frontdoor.py:_public_page_call). The door answers counts and a time, never a link or a person, and it refuses
  // whoever is not the owner, so the line stays hidden for them and on a door that has no such call. The counts are
  // read at each opening of the popover, and only where the owner's invite shows.
  let PUBLIC_ASK = 0;         // the last ask sent: an older one's answer is dropped
  let PUBLIC_SETTING = false; // a Set is out: its answer is the line's next words, so no read is sent meanwhile
  const PUBLIC_MS = 30000;    // how long an ask waits for the door
  /** PURE: the owner's line from the door's counts {state, limit, made, left, expires, people, signups}, at `nowS`
   *  seconds since the epoch, as [the short line shown, the full sentences it gives on hover], because a
   *  message a person reads is short, with the rest on hover. */
  function publicWords(j, nowS) {
    const accounts = (n) => plural(n, "account", "accounts"), num = (n) => n.toLocaleString("en-US");
    const all = accounts(j.people) + " in all";
    if (j.state === "off")
      return ["Public sign-up off" + (j.made ? " · " + num(j.made) + " made through it" : "") + " · " + all,
              "Public sign-up is off" + (j.made ? ", after " + accounts(j.made) + " made through it" : "") + ". " +
              all + "."];
    // the door's own brakes hold for the public link too: a visitor is then told closed or full whatever the limit
    const [held, heldFull] = j.signups === "paused"
      ? [" · sign-ups paused", " Sign-ups are paused, so nobody can register until they resume."]
      : j.signups === "capped"
        ? [" · studio takes no more accounts", " The studio holds all the accounts it takes for now, so nobody can register."]
        : ["", ""];
    const end = held + " · " + all, endFull = heldFull + " " + all + ".";
    if (j.state === "full")
      return ["Public sign-up full: " + num(j.made) + " made, limit " + num(j.limit) + end,
              "Public sign-up is full: " + accounts(j.made) + " made through the public link, and the limit is " +
              num(j.limit) + "." + endFull];
    const made = num(j.made) + " of " + num(j.limit) + " made";
    const madeFull = num(j.made) + " of " + accounts(j.limit) + " made through the public link";
    if (j.state === "closed")
      return ["Public sign-up closed: " + made + " · link ended, set the limit to renew it" + end,
              "Public sign-up is closed, because its link ended: " + madeFull +
              ". Set the limit again to renew the link." + endFull];
    // The link is good until its places run out (frontdoor.py Door._keep_public_open), so its end, years off, is not
    // said. One whose end the door could not move has 7 days or less, which are: hours under a day, else whole days,
    // with a day's last hour counted as that day, so the words never say over an hour more than the link has.
    const s = Math.max(1, j.expires - nowS);
    const [n, one, many] = s < 86400 ? [Math.ceil(s / 3600), "hour", "hours"]
      : [Math.floor((s + 3600) / 86400), "day", "days"];
    const [ends, endsFull] = s > 8 * 86400 ? ["", " The link lasts until they are taken or you turn it off."]
      : [" · link lasts " + plural(n, one, many), " The link lasts " + plural(n, "more " + one, "more " + many) + "."];
    return ["Public sign-up: " + made + ", " + num(j.left) + " left" + ends + end,
            "Public sign-up: " + madeFull + ", " + num(j.left) + " left." + endsFull + endFull];
  }
  // The line's words, with its fuller sentences on hover where it has any. While the tip layer shows the line's tip,
  // its title waits in data-kstip (tooltips.js), so new sentences go there, and words with none clear both, or the
  // old sentences would come back as the title when the pointer leaves.
  function publicSay(text, full) {
    const said = $("wsPublicSaid");
    said.textContent = text;
    if (full) said.setAttribute(said.hasAttribute("data-kstip") ? "data-kstip" : "title", full);
    else { said.removeAttribute("title"); said.removeAttribute("data-kstip"); }
  }
  // Draw the door's counts `j` (a Set's answer where `set`), and answer whether they could be read.
  function publicPaint(j, set) {
    const ok = !!j && j.ok === true && ["off", "open", "full", "closed"].includes(j.state) &&
      [j.made, j.left, j.people].every(Number.isInteger) && (Number.isInteger(j.limit) || (j.limit === null &&
      j.state === "off")) && (j.state !== "open" || Number.isInteger(j.expires));
    if (!ok) return false;
    publicSay(...publicWords(j, Date.now() / 1000));
    // a read that lands while the owner types in the box leaves their number alone
    if (set || document.activeElement !== $("wsPublicLimit")) $("wsPublicLimit").value = j.limit === null ? "" : j.limit;
    $("wsPublic").hidden = false;
    return true;
  }
  // Read the counts (no argument), or set the limit to a number of accounts or to null, which is off. A Set is sent
  // whatever read is out, and that read's answer is then dropped as the older one. While a Set is out nothing else
  // is sent: the button is disabled, and a second Enter does nothing.
  async function publicAsk(limit) {
    const set = limit !== undefined, go = $("wsPublicGo");
    if (PUBLIC_SETTING || !$("wsPublic")) return;
    const mine = ++PUBLIC_ASK;
    if (set) {
      PUBLIC_SETTING = true;
      go.disabled = true;
      publicSay("Setting the limit");
    }
    let r = null, j = null;
    try {
      // the door answers at once, so an ask with no answer in PUBLIC_MS has failed, and the button comes back
      r = await fetch(OwnerLink.doorRoot() + "/_kg/public-invite", Object.assign({ credentials: "same-origin",
        signal: window.AbortSignal && AbortSignal.timeout ? AbortSignal.timeout(PUBLIC_MS) : undefined },
        set ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ limit }) } : {}));
      j = await r.json().catch(() => null);
    } catch (e) { r = null; }
    if (set) { PUBLIC_SETTING = false; go.disabled = false; }
    if (mine !== PUBLIC_ASK) return;
    if (r && r.ok && publicPaint(j, set)) return;
    // a read with no counts hides the line, so counts of an earlier opening never show as today's
    if (!set) { $("wsPublic").hidden = true; return; }
    // A Set the door refused says so in the door's words. One with no answer that can be read (a timeout, a lost
    // connection, a proxy's error) may have set the limit all the same, so the words never say it did not: setting it
    // again would withdraw the link just made.
    publicSay((r && !r.ok && j && typeof j.error === "string" && j.error) ||
      "The studio's answer did not arrive, so the limit may or may not be set. Open this again to see it.");
  }
  function publicSet() {
    if (PUBLIC_SETTING) return;           // one Set at a time
    const box = $("wsPublicLimit"), raw = box.value.trim(), n = Number(raw);
    // a number box whose text the browser cannot read ("1,000", "5e") answers an empty value, which must not turn
    // the public sign-up off
    if ((box.validity && box.validity.badInput) || (raw !== "" && !(Number.isInteger(n) && n >= 0 && n <= 10000))) {
      publicSay("The limit is a whole number of accounts from 0 to 10,000, or empty for off.");
      return;
    }
    publicAsk(raw === "" ? null : n);
  }

  // The owner's invite: the door mints a sign-up link for one person, or for as many as
  // the number beside the button says, with the owner's session (POST /_kg/invite, frontdoor.py:_invite_page_call),
  // and the popover shows it ready to copy. Each person who opens it chooses a username and a password. The door's root is this
  // page's address before its /lineinfo/ (ownerlink.js:doorRoot, as the owner's console links find it), as the link
  // the administrator's invite command prints is the public address, then /_kg/join.
  let INVITING = false;
  async function invite() {
    if (INVITING) return;
    const go = $("wsInviteGo"), said = $("wsInviteSaid"), label = $("wsInviteName").value.trim();
    const uses = Math.round(Number(($("wsInviteUses") || {}).value)) || 1;
    if (uses < 1 || uses > 10000) { said.textContent = "A link is for 1 to 10,000 people."; return; }
    // a link is this page's own address: one only this machine can open is no use to anyone else, so none is made
    // (and no person with it) where the page is open on a loopback address
    if (/^(127(\.\d{1,3}){3}|(.+\.)?localhost|\[::1\]|\[::ffff:(7f[0-9a-f]{2}:[0-9a-f]{1,4}|127(\.\d{1,3}){3})\])\.?$/i
        .test(location.hostname)) {
      said.textContent = "This page is open at " + location.host + ", which nobody else can reach, so no link is made " +
        "here. Open the studio at its public address to invite someone, or have the administrator make one on the server.";
      return;
    }
    INVITING = true;
    go.disabled = true;
    said.textContent = "Making a link";
    let r = null, j = null;
    try {
      r = await fetch(OwnerLink.doorRoot() + "/_kg/invite", { method: "POST", credentials: "same-origin",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(Object.assign(label ? { label } : {}, uses > 1 ? { uses } : {})) });
      j = await r.json().catch(() => null);
      // a share_code that is not a string (no door sends one) is dropped, so the link below keeps the long code
      //
      if (j && typeof j === "object" && typeof j.share_code !== "string") delete j.share_code;
    } catch (e) { r = null; }
    INVITING = false;
    go.disabled = false;
    if (r && r.ok && j && typeof j.code === "string") {
      $("wsInviteLink").value = OwnerLink.doorRoot() + (j.join || "/_kg/join") + "#" + (j.share_code || j.code);
      $("wsInviteOut").hidden = false;
      $("wsInviteName").value = "";
      said.textContent = "Send this link to " + (label || (uses > 1 ? "them" : "one person")) + ". " +
        (uses > 1 ? uses + " people" : "One person") + " can sign up with it within 7 days, each with a username " +
        "and a password of their own. A lost password cannot be recovered.";
    } else {
      said.textContent = (j && j.error) || "The studio did not make a link. Try again.";
    }
  }
  async function copyLink() {
    const el = $("wsInviteLink"), said = $("wsInviteSaid");
    try { await navigator.clipboard.writeText(el.value); }
    catch (e) { el.select(); try { document.execCommand("copy"); } catch (e2) { /* the link stays selected */ } }
    said.textContent = "Copied. " + said.textContent.replace(/^Copied\. /, "");
  }
  let landed = 0;             // performance.now() when BY last landed
  // an answer young enough to show, and asked since the status last moved the size
  const fresh = () => BY && BY !== "failed" && performance.now() - landed < FRESH_MS;
  // the breakdown's ask in flight, as a promise, so the dry run can wait for it
  let askP = Promise.resolve();
  function askBreakdown() {
    if (!ask) askP = askBreakdownNow();
    return askP;
  }
  // The breakdown first, then the dry run: the breakdown is one quick walk and the dry run judges every run and plan,
  // so the rows draw at once and only the button and "Can free" fill in after (`rows`: ask the breakdown too).
  function askBoth(rows) {
    (rows ? askBreakdown() : askP).then(() => { if (!dryFor(DAYS)) askDry(true); }, () => {});
  }
  async function askBreakdownNow() {
    if (ask || !(window.Panes && Panes.op)) return;
    const mine = ask = { startedAt: KElapsed.now() };
    let timer;
    const late = new Promise((resolve) => { timer = setTimeout(() => resolve(null), ASK_MS); });
    let r = null;
    try { r = await Promise.race([Panes.op("workspace_usage", {}), late]); }
    catch (e) { r = null; }
    clearTimeout(timer);
    if (ask !== mine) return;                     // closed meanwhile: forgotten, a reopen asks again
    ask = null;
    const ok = r && r.ok !== false && r.parts && typeof r.parts === "object" && r.rebuild && Array.isArray(r.owners);
    BY = ok ? { usage_bytes: r.usage_bytes, parts: r.parts, rebuild: r.rebuild, owners: r.owners,
                rest: r.rest || { owners: 0, bytes: 0 }, rules: r.rules || null } : "failed";
    landed = performance.now();
    // the next open draws as many owner rows as this answer has; an open one keeps its rows
    if (ok) {
      const next = Math.min(OWNERS, BY.owners.length);
      if (POP && POP.isOpen()) rowsNext = next; else rows = next;
    }
    if (POP && POP.isOpen()) paintPop();
  }

  // the slot, reserved and unseen, at `room`'s width, or the wider room it already keeps: it never narrows on a page
  let held = "";
  function reserve(room) {
    const host = $("wsHost");
    if (!host) return;
    if (room.length > held.length) held = room;
    const r = host.querySelector(".ws-room");
    r.setAttribute("data-room", held);
    host.classList.add("ws-pending");
    host.hidden = false;
  }

  function paint(st) {
    const host = $("wsHost"), btn = $("wsChip");
    if (!host || !btn) return;
    ST = st;
    const before = M && M.used;
    M = Panes.preview() ? null : model(st);       // a visitor's preview has no workspace of its own: no item
    if (M && M.used !== before && !(POP && POP.isOpen())) landed = 0;   // a moved size: the next open asks
    if (!M || M.pending) { if (POP) POP.close(); }
    if (!M) { host.hidden = true; schedule(); return; }
    // words only, no chevron: the item is as narrow as its face, because the crumb needs the room
    const face = `<span class="ws-face">${esc(M.text)}</span>`;
    if (btn.innerHTML !== face) btn.innerHTML = face;
    // an unmeasured shared size (its first walk, or a restarted serve's) keeps the room the page holds
    const room = M.room || held || SIZE_ROOM;
    reserve(M.text.length > room.length ? M.text : room);
    host.classList.toggle("ws-pending", M.pending);
    btn.classList.toggle("ws-isfull", M.full);
    btn.setAttribute("aria-label", "Workspace data: " + M.text + (M.person && M.limit ? " used" : "") +
      (M.full ? ", full" : "") + ". Open for what is kept.");
    if (POP && POP.isOpen()) paintPop();
    schedule();
  }

  // ONE status re-read loop, one read at a time. The usage moves with every build and run, so it reads again every
  // two minutes, and while the serve has not measured the workspace after 10, 20, 40 s and so on up to two minutes.
  // Each read makes the serve look at the workspace, so the loop stops with no item and waits while the tab is hidden.
  // A reply older than the newest status painted is dropped (`seq`), so a slow read never paints over a newer one.
  let seq = 0, painted = 0, timer = null, reading = false, backoff = MEASURE_MS, dueHidden = false, reread = false;
  // `kscope:workspace` says the status painted here changed, so the Welcome's Good to know reads the same numbers as
  // this item at the same moment (its own two-minute read comes past Panes.statusSync and kscope:status)
  let shownWs;
  function apply(st, n) {
    if (n < painted) return;
    painted = n;
    paint(st);
    shownWs = st ? st.workspace : undefined;
    document.dispatchEvent(new CustomEvent("kscope:workspace", { detail: shownWs }));
  }
  function schedule() {
    clearTimeout(timer);
    timer = null;
    if (!M || reading) return;
    const wait = M.pending ? backoff : REFRESH_MS;
    backoff = M.pending ? Math.min(backoff * 2, REFRESH_MS) : MEASURE_MS;
    timer = setTimeout(read, wait);
  }
  async function read() {
    clearTimeout(timer);
    timer = null;
    if (document.hidden) { dueHidden = true; return; }
    if (!(window.Panes && Panes.httpJson)) return;
    if (reading) { reread = true; return; }        // asked during a read (after a free): read once more after it
    reading = true;
    const n = ++seq;
    let st = null;
    try {
      // the page's own read, not its person's activity: a personal front lets their serve rest through it, and
      // answers it with no status while the serve is stopped, so the item keeps what it shows (people.py page_poll)
      const t = await Panes.httpJson("api/status", { cache: "no-store", headers: { "X-KScope-Poll": "1" } });
      if (t.ok && t.json && t.json.schema === "lineinfo-split/serve-status@1") st = t.json;
    } catch (e) { st = null; }
    reading = false;
    if (reread) { reread = false; read(); return; }   // this reply was asked before what changed the size
    if (st && n >= painted) apply(Object.assign({}, ST, st), n);
    else schedule();                              // failed, or older than what is painted: the loop goes on
  }

  function start() {
    const btn = $("wsChip"), el = $("wsPop");
    // Behind the door the item is folded into the account box (account.js), whose Breakdown opens this popover under
    // the account button
    const folded = () => { const a = $("ksAcct"); return a && !a.hidden ? $("ksAcctBtn") : null; };
    if (btn && el && window.KChrome && KChrome.pop)
      POP = KChrome.pop(btn, el, { align: "end", anchor: folded, onOpen: () => {
          // an answer asked as the pointer came is this open's; anything older is asked again, the dry run after it
          const stale = !fresh();
          if (stale) BY = null;
          askBoth(stale);
          paintPop();
          if ($("wsPopInvite") && !$("wsPopInvite").hidden) publicAsk();
        },
        onClose: () => {
          ask = null; BY = null;
          if (!FREEING) FREED = "";
          // the next open asks its own dry run, showing this one's numbers until it lands
          CONFIRM = false; clearTimeout(dryTimer); dryTimer = null;
          // the focus a close gives back to the item is no pointer on its way: it asks nothing
          closing = true; setTimeout(() => { closing = false; }, 0);
          if (DRY) DRY = DRY.failed ? null : Object.assign({}, DRY, { stale: true });
          if (rowsNext != null) { rows = rowsNext; rowsNext = null; }
          listEnd();
          const el = $("wsPopRows");
          el.querySelectorAll(".ks-elapsed").forEach(KElapsed.stop);
          el.innerHTML = rowsHtml();
          paintFree();
          if ($("wsPopFree")) $("wsPopFree").querySelectorAll(".ks-elapsed").forEach(KElapsed.stop);   // a free's clock ticks only while seen
        } });
    const rowsEl = $("wsPopRows");
    freeBuild();
    if ($("wsInviteGo")) {
      $("wsInviteGo").addEventListener("click", invite);
      $("wsInviteCopy").addEventListener("click", copyLink);
      $("wsInviteName").addEventListener("keydown", (e) => { if (e.key === "Enter") invite(); });
    }
    if ($("wsPublicGo")) {
      $("wsPublicGo").addEventListener("click", publicSet);
      $("wsPublicLimit").addEventListener("keydown", (e) => { if (e.key === "Enter") publicSet(); });
    }
    if (rowsEl) rowsEl.addEventListener("click", (e) => {
      if (!(e.target && e.target.closest)) return;
      const more = e.target.closest("#wsMore");
      if (!more && !e.target.closest("#wsBack")) return;
      if (more) {
        rowsEl.style.height = rowsEl.getBoundingClientRect().height + "px";   // the list scrolls in the parts' box
        rowsEl.classList.add("ws-listing");
        LIST = true;
      } else listEnd();
      paintPop();
      const to = $(more ? "wsBack" : "wsMore");
      if (to) to.focus();
    });
    // the pointer or the focus on its way to the item asks for the breakdown, so the popover opens on its answer
    const early = () => {
      if (!M || (POP && POP.isOpen()) || closing) return;
      const stale = !fresh();
      if (stale) BY = null;
      askBoth(stale);
    };
    if (btn) { btn.addEventListener("pointerenter", early); btn.addEventListener("focus", early); }
    if (!(window.Panes && Panes.probeStatus)) return;
    const n = ++seq;
    Panes.probeStatus().then((st) => apply(st, n), () => {});
    document.addEventListener("kscope:status", (e) => { if (e && e.detail) apply(e.detail, ++seq); });
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden && dueHidden) { dueHidden = false; read(); }
    });
    // Keep previous H5 changed here or in Settings: the popover's line follows
    const again = () => { if (POP && POP.isOpen()) paintPop(); };
    document.addEventListener("kscope:server-settings", again);
    if (window.KSettings && KSettings.on) KSettings.on("h5.keepPrevious", again);
  }

  /** The item's face for the account box (account.js), or null where the item shows nothing: its words, whether the
   *  workspace is full, and whether its popover holds the owner's invite. */
  const face = () => (M && !M.pending ? { text: M.text, full: !!M.full, invites: !M.person && !!M.people } : null);
  /** Open the item's popover, the storage breakdown, from the account box. */
  const openBreakdown = () => { if (POP && M) POP.open(); };
  const API = { model, personFace, sizeText, magnitude, rowSize, hoursText, upkeepText, rulesHtml, autoHtml, stamped,
                limitText, freedText, h5Line, workspace: () => shownWs, face, openBreakdown };
  if (typeof window !== "undefined" && typeof document !== "undefined") {
    // the Welcome's Good to know says the same numbers in the same words (welcome.js personalWorkspace)
    window.KWsData = API;
    // the slot from the first paint, before any request: the shell's stamp says which room to keep
    const s = stamped(document.documentElement.getAttribute("data-kg-workspace"));
    if (s) reserve(s.room);
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
    else start();
  }
  if (typeof module === "object" && module.exports) module.exports = API;
})();
