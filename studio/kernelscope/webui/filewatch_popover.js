"use strict";
// The "Watch files" popover that the source header's watch button opens (docs/FILE_WATCH.md): its markup, its paint
// from the watch's state, its place under the button, and its controls. It holds no watch state of its own.
// filewatch.js makes one with FileWatchPopover.create(ctx) once it has mounted the button, and ctx is the whole
// interface between the two files:
//   host, btn   the button's slot and the button itself
//   view()      the facts a paint shows (see filewatch.js popoverView)
//   logic       filewatch.js's pure logic object (summary, ruleText, hhmmss)
//   goPaused(e) whether a serve go row is paused behind the agent folder
//   paint()     repaints the button face, and this popover through it while it is open
//   act         what each control asks filewatch.js to do, by the name the control's data-act or id gives it
// The settings, PairLoop, DiffPane and the toolbar are page globals, read here as filewatch.js read them.
(function () {
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const setting = (id) => (window.KSettings ? KSettings.get(id) : undefined);

  const POP_HTML =
    '<div class="fw-head"><span class="fw-title" id="fwTitle">Watch files</span>' +
      '<span class="fw-sum" id="fwSum"></span></div>' +
    '<p class="fw-intro" id="fwIntro">Edit files in your favorite IDE; this pane follows them.</p>' +
    '<div class="fw-alerts" id="fwAlerts" role="status"></div>' +
    '<section class="fw-sec" aria-labelledby="fwLabFs">' +
      '<h3 class="fw-lab" id="fwLabFs">On this computer</h3>' +
      /* not a wait: an action label, input hint or layout measurement. */ '<div class="fw-line"><button type="button" class="fw-b" id="fwPickFs">Pick files…</button>' +
      '<span class="fw-note" id="fwFsNote"></span></div>' +
      '<div class="fw-line"><button type="button" class="fw-b" id="fwSave"></button>' +
      '<span class="fw-note" id="fwSaveNote"></span></div></section>' +
    '<section class="fw-sec" id="fwServeSec" aria-labelledby="fwLabSv">' +
      '<h3 class="fw-lab" id="fwLabSv">On the serve</h3>' +
      '<div class="fw-line" id="fwServeOn">' +
        '<input type="text" id="fwServePath" spellcheck="false" autocomplete="off" data-not-setting="a path typed for an action" ' +
          'aria-label="Path of a file on the serve">' +
        '<button type="button" class="fw-b" id="fwServeAdd">Add</button></div>' +
      '<div class="fw-note fw-roots" id="fwRoots"></div></section>' +
    '<section class="fw-sec" id="fwListSec" aria-labelledby="fwLabList">' +
      '<h3 class="fw-lab" id="fwLabList">Watching</h3>' +
      '<div class="fw-list" id="fwList" role="list"></div></section>' +
    '<section class="fw-sec" id="fwResSec" aria-labelledby="fwLabRes">' +
      '<h3 class="fw-lab" id="fwLabRes">Results</h3>' +
      '<div class="fw-line fw-res" id="fwRes"></div></section>' +
    // The pair protocol (docs/PAIR_LOOP.md "The protocol"): the agent folder and what the agent may run.
    '<section class="fw-sec" id="fwAgentSec" aria-labelledby="fwLabAgent">' +
      '<h3 class="fw-lab" id="fwLabAgent">Agent' +
        '<a class="fw-guide" href="pair.html" target="_blank" rel="noopener" ' +
          'title="Pair with an agent, request builds from Python and resolve common problems">' +
          'how it works ↗</a></h3>' +
      '<div class="fw-line fw-agenthead"><span class="fw-line fw-res" id="fwAgent"></span>' +
        '<select id="fwAgentMode" aria-label="How the agent\'s requests run" title="fast: runs time first, then the rest ' +
          'straight after it, each result showing as it lands. cheap: reuses results this code already has and runs the rest ' +
          'one at a time, stopping at the first failure.">' +
          '<option value="fast">fast</option><option value="cheap">cheap</option></select></div>' +
      '<div class="fw-note" id="fwPairModeNote"></div>' +
      '<div class="fw-line" id="fwAgentCtl">' +
        '<label class="fw-tog" id="fwAgentOnWrap" title="Requests the agent writes to its go file may run only the kinds lit ' +
          'here. Off: every request is refused, but its file edits still land.">' +
          '<input type="checkbox" id="fwAgentOn"> requests</label>' +
        '<span class="fw-kinds" id="fwKinds" role="group" aria-label="What the agent may run" data-setting="pair.allow">' +
          [["time", "time"], ["ktime", "Warp timeline"], ["cuda_trace", "CUDA trace"], ["sass_trace", "SASS trace"],
           ["ncu", "NCU"]].map(([k, l]) =>
            `<label class="fw-tog fw-kind" title="The agent may ask for ${k === "ktime" ? "the Warp timeline" : l}">` +
            `<input type="checkbox" data-kind="${k}"> ${l}</label>`).join("") + "</span></div>" +
      '<div class="fw-line fw-human-edits"><button type="button" class="fw-b fw-quiet" id="fwHumanEdits" ' +
        'data-act="humanedits">Your edits for the agent: 0 lines</button></div>' +
      '<div class="fw-line fw-agent-notice" id="fwAgentNotice" aria-live="polite"></div></section>' +
    '<section class="fw-sec" aria-labelledby="fwLabRule">' +
      '<h3 class="fw-lab" id="fwLabRule">When a file changes</h3>' +
      '<p class="fw-rule" id="fwRule"></p>' +
      '<div class="fw-line"><label class="fw-tog" id="fwImmWrap">' +
        '<input type="checkbox" id="fwImmediate"> build as soon as a file is saved</label>' +
        '<span class="fw-note" id="fwImmHint">needs Auto-build</span>' +
        '<button type="button" class="fw-b fw-quiet" id="fwAutoOn">turn it on</button></div>' +
      '<div class="fw-line"><label class="fw-cap" for="fwConflict">plain watched files</label>' +
        '<select id="fwConflict">' +
          '<option value="disk">disk wins (undo restores)</option>' +
          '<option value="keep">keep my typing</option></select></div></section>' +
    '<div class="fw-foot">' +
      '<button type="button" class="fw-b" id="fwPause">Pause</button>' +
      '<span class="fw-note" id="fwPauseNote"></span>' +
      /* not a wait: an action label, input hint or layout measurement. */ '<button type="button" class="fw-b fw-quiet" id="fwSettings">Settings…</button></div>';

  // Replacing a node under the pointer (a button, an open select) would eat the click.
  function setHtml(el, html) {
    if (!el || el.__fw === html) return;
    el.__fw = html; el.innerHTML = html;
  }
  function setText(el, text) { if (el && el.textContent !== text) el.textContent = text; }
  function show(el, on) { if (el && el.hidden === !!on) el.hidden = !on; }

  // The trigger toggle is a mark, not a word: the row's tab select keeps the width (its words are in the title).
  const BOLT = '<svg viewBox="0 0 16 16" width="13" height="13" aria-hidden="true" focusable="false" ' +
    'stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"><path d="M9.2 1.5 3.5 9h4.3l-1 5.5L12.5 7H8.2z"/></svg>';

  function create(ctx) {
    const { host, btn, logic, goPaused, paint, act } = ctx;
    const { summary, ruleText, hhmmss } = logic;
    const pop = document.createElement("div");
    const q = (id) => pop.querySelector("#" + id);

    function stateOf(e) {
      if (e.src === "fs" && e.perm !== "granted") return ["warn", "needs OK"];
      if (e.missing) return ["warn", "missing"];
      if (goPaused(e)) return ["held", "paused"];
      if (e.held != null) return ["held", "waits"];
      if (!e.tab && !e.trigger) return ["warn", "no tab"];
      if (e.tooLarge) return ["warn", "too large"];
      return ["ok", "ok"];
    }
    function rowHtml(e, i, ts) {
      const [kind, word] = stateOf(e);
      const opts = ts.map(p => `<option value="${esc(p)}"${p === e.tab ? " selected" : ""}>${esc(p)}</option>`).join("");
      const where = e.src === "serve" ? "serve" : "local";
      const full = e.src === "serve" ? e.path : e.name;  // a cut-off name reads whole on hover
      return `<div class="fw-row" role="listitem">` +
        `<span class="fw-name" title="${esc(full)}">${esc(e.name)}</span>` +
        `<span class="fw-arrow" aria-hidden="true">→</span>` +
        `<select class="fw-tab" data-i="${i}" data-not-setting="part of a watched file's entry" aria-label="Tab for ${esc(e.name)}">` +
          `<option value=""${e.tab ? "" : " selected"}>${e.trigger ? "signal" : /* not a wait: an action label, input hint or layout measurement. */ "pick a tab…"}</option>${opts}</select>` +
        `<span class="fw-src">${where}</span>` +
        `<span class="fw-state" data-kind="${kind}"${word === "paused" ? ' title="Paused while the agent folder is attached: the agent&#39;s go file triggers this document&#39;s builds"'
          : kind === "held" ? ' title="Changed on disk; lands when the trigger changes"' : ""}>${word}</span>` +
        `<button type="button" class="fw-trig" data-act="trigger" data-i="${i}" data-not-setting="part of a watched file's entry" aria-pressed="${e.trigger ? "true" : "false"}" ` +
          `aria-label="Trigger: ${esc(e.name)}" ` +
          `title="${e.trigger ? "The trigger: when it changes, the files that wait land together and build. Click to stop."
            : "Make this the trigger: the other files wait until it changes, then land together and build. " +
              "An agent writes it when an edit is done; text like “time ktime” picks the steps."}">${BOLT}</button>` +
        `<button type="button" class="fw-x" data-act="remove" data-i="${i}" ` +
          `aria-label="Stop watching ${esc(e.name)}">✕</button></div>`;
    }

    // s is the button's snapshot (filewatch.js snapshot): the row count, the alerts and the face.
    function paintPop(s) {
      const v = ctx.view();
      const hadFocus = pop.contains(document.activeElement);
      const L = v.loop;
      setHtml(q("fwSum"), `<span class="fw-dot" data-state="${s.f.state}" aria-hidden="true"></span>` +
        esc(summary({ n: s.n, paused: v.paused, lastChangeAt: v.lastChangeAt, pending: v.pending,
                      held: v.entries.filter(e => e.held != null).length })));
      show(q("fwIntro"), !s.n);
      setHtml(q("fwAlerts"), s.al.map(a => `<div class="fw-alert" data-kind="${a.kind}">` +
        `<span>${esc(a.text)}</span>` +
        (a.kind === "reallow" ? '<button type="button" class="fw-b" data-act="reallow">Re-allow</button>' : "") +
        (a.kind === "save" ? '<button type="button" class="fw-b" data-act="saveover" ' +
            'title="Write this kernel&#39;s text over the folder&#39;s">Overwrite</button>' +
          '<button type="button" class="fw-b" data-act="savekeep" title="Keep the folder&#39;s files: the editor takes ' +
            'their text, and Ctrl/⌘Z brings yours back">Load the folder&#39;s</button>' +
          '<button type="button" class="fw-b fw-quiet" data-act="savecancel">Cancel</button>' : "") +
        (a.kind === "stop" ? '<button type="button" class="fw-b" data-act="stopforce">Stop anyway</button>' +
          '<button type="button" class="fw-b fw-quiet" data-act="stopcancel">Cancel</button>' : "") +
        "</div>").join(""));
      const sv = v.status && v.status.watch;
      const svOn = !!(sv && sv.enabled);
      const pick = q("fwPickFs");
      if (pick) pick.disabled = !v.supported;
      setText(q("fwFsNote"), v.supported ? "the browser reads only the files you pick"
        : svOn ? "needs Chrome or Edge — or add a file on the serve below" : "needs Chrome or Edge");
      // Save to a folder; where the browser cannot write a folder, a download of the same files
      const nf = v.saveCount, save = q("fwSave");
      setText(save, v.dirOk ? /* not a wait: an action label, input hint or layout measurement. */ "Save to a folder…" : "Download files");
      if (save) {
        save.disabled = !nf;
        const t = v.dirOk ? "Write this kernel's files into a folder you pick, then watch them there"
          : "This browser cannot write to a folder, so this downloads the files";
        if (save.title !== t) save.title = t;
      }
      setText(q("fwSaveNote"), !nf ? "" : nf === 1
        ? (v.dirOk ? "writes this kernel's source there and watches it" : "this kernel's source")
        : (v.dirOk ? `writes this kernel's ${nf} files there and watches them` : `a .zip of this kernel's ${nf} files`));
      // a serve that watches no files has no section, nor does a page with no serve status
      show(q("fwServeSec"), !!v.status && svOn);
      if (svOn) {
        const roots = (sv.roots || []).map(String);
        setHtml(q("fwRoots"), roots.length
          ? "under " + roots.map(r => `<code>${esc(r)}</code>`).join(" · ") : "");
        const rt = q("fwRoots");
        if (rt) rt.title = roots.join("\n");
        const inp = q("fwServePath");
        if (inp) inp.placeholder = roots.length ? roots[0].replace(/\/+$/, "") + /* not a wait: an action label, input hint or layout measurement. */ "/…/kernel.cu" : "/path/to/kernel.cu";
      }
      // Rebuilt only when it changed: an open select or half-typed path must survive the poll.
      show(q("fwListSec"), s.n > 0);
      const ts = v.tabPaths;
      setHtml(q("fwList"), v.entries.map((e, i) => rowHtml(e, i, ts)).join(""));
      setText(q("fwRule"), ruleText(L));
      show(q("fwResSec"), v.saveOk && (s.n > 0 || !!v.result));
      setHtml(q("fwRes"), resultHtml(v.result));
      show(q("fwAgentSec"), v.dirOk);
      setHtml(q("fwAgent"), pairHtml(v));
      const notice = q("fwAgentNotice");
      if (notice) notice.textContent = window.PairLoop?.status?.()?.notice || "";
      const human = window.PairLoop?.humanEdits?.(), humanButton = q("fwHumanEdits");
      if (humanButton) {
        humanButton.textContent = `Your edits for the agent: ${human?.lines || 0} lines`;
        humanButton.disabled = !human?.lines;
        humanButton.title = "Changes since the agent's last look, including edits you have not built or saved. Open Diff.";
      }
      const agentOn = setting("pair.agent") !== false;
      // The binds paint only on a change, and a browser that restores a page's form state can leave a bound
      // control showing an old value (the requests box unticked while requests ran), so each paint sets them
      // again from their settings, as it does the kinds below.
      [["fwAgentOn", "pair.agent"], ["fwImmediate", "watch.immediate"], ["fwConflict", "watch.conflict"],
       ["fwAgentMode", "pair.mode"]].forEach(([id, key]) => {
        const el = q(id), val = setting(key);
        if (!el || val === undefined) return;
        if (el.type === "checkbox") { if (el.checked !== !!val) el.checked = !!val; }
        else if (String(el.value) !== String(val)) el.value = String(val);
      });
      const allow = window.PairLoop ? PairLoop.logic.allowedOf(setting("pair.allow")) : [];
      pop.querySelectorAll("#fwKinds input[data-kind]").forEach((i) => {
        const on = allow.indexOf(i.dataset.kind) >= 0;
        if (i.checked !== on) i.checked = on;
      });
      const kinds = q("fwKinds");
      const cpu = !!window.Panes?.cpuOnlyNow?.();
      show(kinds, !cpu);
      const note = q("fwPairModeNote");
      const hint = !agentOn ? "Requests are off. Source edits still sync."
        : cpu ? "CPU builds only. Keep this tab open to receive requests."
        : "Builds are on. Lit GPU actions are allowed; on Modal each is a paid GPU job. Time also allows output checks.";
      if (note && note.textContent !== hint) note.textContent = hint;
      if (kinds) kinds.dataset.off = agentOn ? "0" : "1";
      const modeSel = q("fwAgentMode");
      if (modeSel) modeSel.disabled = !agentOn;
      const imm = q("fwImmediate");
      if (imm) imm.disabled = !L.autoBuild;
      const wrap = q("fwImmWrap");
      if (wrap) wrap.dataset.off = L.autoBuild ? "0" : "1";
      show(q("fwImmHint"), !L.autoBuild); show(q("fwAutoOn"), !L.autoBuild);
      const pb = q("fwPause");
      show(pb, s.n > 0); show(q("fwPauseNote"), s.n > 0);
      setText(pb, v.paused ? "Resume" : "Pause");
      setText(q("fwPauseNote"), v.paused ? "changes apply when you resume" : "stop following until resumed");
      // Removing or hiding a focused row leaves focus on body. Keep Escape inside this open dialog.
      if (hadFocus && document.activeElement === document.body) pop.focus({ preventScroll: true });
      place();
    }

    function resultHtml(result) {
      if (!result)
        return '<button type="button" class="fw-b" data-act="respick" title="After each build and its steps, write the ' +
          /* not a wait: an action label, input hint or layout measurement. */ 'outcome as JSON (kernelscope-loop@1) to a file on this computer, for an agent to read">Write to a file…</button>';
      const st = result.perm !== "granted" ? '<span class="fw-state" data-kind="warn">needs OK</span>'
        : result.error ? `<span class="fw-state" data-kind="warn" title="${esc(result.error)}">not written</span>`
        : result.at ? `<span class="fw-state" data-kind="ok">written ${hhmmss(result.at)}</span>`
        : /* not a wait: an action label, input hint or layout measurement. */ '<span class="fw-state">…</span>';
      return `<span class="fw-name" title="kernelscope-loop@1 after each build and its steps">${esc(result.name)}</span>` +
        st + '<button type="button" class="fw-x" data-act="resdrop" aria-label="Stop writing results">✕</button>';
    }
    // The agent folder's line: its name, when the state was last written (or why not), Stop.
    function pairHtml(v) {
      const { folderBusy, askName, pair } = v;
      // a pick under way: the folder's name, and what the page does with it, in the place the paired folder takes
      if (folderBusy)
        return `<span class="fw-name">${esc(folderBusy.name)}/</span>` +
          `<span class="fw-state" data-kind="held">${KElapsed.wait(esc(folderBusy.what), folderBusy.at)}</span>`;
      // a pick that asks about the folder's text: its question is the alert above, so this line goes with it
      if (askName != null)
        return `<span class="fw-name">${esc(askName)}/</span><span class="fw-state" data-kind="held">waits for your answer</span>`;
      if (!pair)
        return '<button type="button" class="fw-b" data-act="pairfolder" title="Pick a folder for you and your coding ' +
          'agent. An empty folder gets this kernel&#39;s project: its sources, launch plans and kscope-project.json. A ' +
          'folder that holds a project opens its kernel. Either way the agent&#39;s requests in go run here, and the ' +
          /* not a wait: an action label, input hint or layout measurement. */ 'answers land in kscope-state.json.">Pair in a folder…</button>' +
          '<span class="fw-note">a project folder for you and your agent</span>';
      const ps = window.PairLoop && PairLoop.status ? PairLoop.status() : null;
      const st = pair.perm !== "granted" ? '<span class="fw-state" data-kind="warn">needs OK</span>'
        : ps && ps.error ? `<span class="fw-state" data-kind="warn" title="${esc(ps.error)}">not written</span>`
        : ps && ps.active ? `<span class="fw-state" data-kind="held" title="the agent's request ${esc(ps.active)} runs">` +
          KElapsed.wait(`running ${esc(ps.active)}`, ps.startedAt) + `</span>`
        : ps && ps.writtenAt ? `<span class="fw-state" data-kind="ok">written ${hhmmss(ps.writtenAt)}</span>`
        : /* not a wait: an action label, input hint or layout measurement. */ '<span class="fw-state">…</span>';
      return `<span class="fw-name" title="The kernel's project, go, kscope-state.json and kscope-history/ live in this folder">` +
        `${esc(pair.name)}/</span>` + st +
        '<button type="button" class="fw-b fw-quiet fw-stop" data-act="pairdrop" title="Stop pairing. The folder keeps ' +
          'the project, and picking it again resumes here.">Stop</button>';
    }

    const anchored = () => !!(btn && btn.getClientRects().length);
    function place() {
      if (pop.hidden || !anchored()) return;
      if (window.Panes && Panes.placePop) Panes.placePop(btn, pop, { align: "start" });
    }
    // The button moves without notice (resize, spill into the drawer): one rect read per frame keeps the popover on
    // it, and a button that left the screen closes it.
    let followRaf = 0, followKey = "";
    const rectKey = () => {
      const r = btn.getBoundingClientRect();
      return r.width || r.height ? [r.left, r.top, r.width, r.height].map(Math.round).join() : "";
    };
    function follow() {
      followRaf = 0;
      if (pop.hidden || !btn) return;
      const k = rectKey();
      if (k !== followKey) {
        followKey = k;
        if (!anchored()) {
          const had = pop.contains(document.activeElement);
          closePop(false);
          const pane = had && host && host.closest ? host.closest(".pane") : null;
          const more = pane && pane.querySelector(".tb-more");
          if (more) { try { more.focus({ preventScroll: true }); } catch (e) { /* gone */ } }
          return;
        }
        place();
      }
      followRaf = requestAnimationFrame(follow);
    }
    function openPop() {
      if (!btn) return;
      if (!anchored() && window.KToolbar && KToolbar.reveal) KToolbar.reveal(host);
      pop.hidden = false;
      btn.setAttribute("aria-expanded", "true");
      paint();
      followKey = rectKey();
      if (!followRaf) followRaf = requestAnimationFrame(follow);
      try { pop.focus({ preventScroll: true }); } catch (e) { /* old browser */ }
    }
    function closePop(restoreFocus) {
      if (pop.hidden) return;
      pop.hidden = true;
      if (followRaf) { cancelAnimationFrame(followRaf); followRaf = 0; }
      if (btn) btn.setAttribute("aria-expanded", "false");
      paint();                              // the button's tooltip comes back
      if (restoreFocus && btn) { try { btn.focus({ preventScroll: true }); } catch (e) { /* gone */ } }
    }
    const togglePop = () => { if (pop.hidden) openPop(); else closePop(false); };

    btn.addEventListener("click", (ev) => { ev.stopPropagation(); togglePop(); });
    pop.className = "fw-pop";
    pop.id = "fwMenu";
    pop.hidden = true;
    pop.tabIndex = -1;
    pop.setAttribute("role", "dialog");
    pop.setAttribute("aria-labelledby", "fwTitle");
    pop.innerHTML = POP_HTML;
    document.body.appendChild(pop);
    const on = (id, ev, fn) => { const el = q(id); if (el) el.addEventListener(ev, fn); };
    on("fwPickFs", "click", () => { act.pick(); });
    on("fwSave", "click", () => { act.save(); });
    const addServe = async () => {
      const inp = q("fwServePath");
      const p = inp && inp.value.trim();
      if (!p) return;
      const e = await act.addServe(p);
      if (e && inp) inp.value = "";
      act.refresh();
    };
    on("fwServeAdd", "click", addServe);
    on("fwServePath", "keydown", (ev) => { if (ev.key === "Enter") { ev.preventDefault(); addServe(); } });
    on("fwPause", "click", () => act.togglePause());
    on("fwAutoOn", "click", () => { if (window.KSettings) KSettings.set("edit.autoRecompile", true); });
    on("fwSettings", "click", () => {
      closePop(false);
      if (window.KSettingsDialog) KSettingsDialog.open("editing");
    });
    // The same state as the settings dialog's rows.
    if (window.KSettings && KSettings.bind) {
      KSettings.bind("watch.immediate", q("fwImmediate"));
      KSettings.bind("watch.conflict", q("fwConflict"));
      KSettings.bind("pair.agent", q("fwAgentOn"));
      KSettings.bind("pair.mode", q("fwAgentMode"));
    }
    // A row's control names its row by data-i, and every other data-act is one of act's names.
    pop.addEventListener("click", (ev) => {
      const t = ev.target && ev.target.closest ? ev.target.closest("[data-act]") : null;
      if (!t) return;
      const name = t.dataset.act;
      if (name === "humanedits") { closePop(false); window.DiffPane?.showHumanEdits?.(); }
      else if (Object.prototype.hasOwnProperty.call(act, name)) act[name](Number(t.dataset.i));
    });
    pop.addEventListener("change", async (ev) => {
      const s = ev.target;
      // a kind the agent may run: the chips are pair.allow, in one order
      if (s && s.dataset && s.dataset.kind && window.KSettings && window.PairLoop) {
        const kinds = Array.from(pop.querySelectorAll("#fwKinds input[data-kind]")).filter(i => i.checked)
          .map(i => i.dataset.kind);
        KSettings.set("pair.allow", PairLoop.logic.allowedText(kinds));
        return;
      }
      if (!s || !s.classList || !s.classList.contains("fw-tab")) return;
      await act.setTab(Number(s.dataset.i), s.value || null);
    });
    // stopPropagation keeps a pinned ⋯ drawer open.
    const onEsc = (ev) => {
      if (ev.key !== "Escape" || pop.hidden) return;
      ev.preventDefault(); ev.stopPropagation();
      closePop(true);
    };
    pop.addEventListener("keydown", onEsc);
    btn.addEventListener("keydown", onEsc);
    document.addEventListener("pointerdown", (ev) => {
      if (pop.hidden) return;
      const path = ev.composedPath ? ev.composedPath() : [ev.target];
      if (path.indexOf(pop) >= 0 || path.indexOf(host) >= 0) return;
      closePop(false);
    }, true);
    // No relatedTarget: the window lost focus to the native file picker, so stay open.
    pop.addEventListener("focusout", (ev) => {
      const to = ev.relatedTarget;
      if (!to || pop.contains(to) || host.contains(to)) return;
      closePop(false);
    });

    return { el: pop, isOpen: () => !pop.hidden, open: openPop, close: closePop, paint: paintPop };
  }

  window.FileWatchPopover = { create };
})();
