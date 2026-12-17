"use strict";
// whatsnew.js — window.KWhatsNew: what this release changed, one click from
// each item to the thing itself (docs/CHROME.md, "What's new").
//
// The help menu's "What's new" row opens a small dialog: one row per new
// feature, a sentence, and "Show me", which closes the dialog and opens the
// feature (the palette, the heat colours, the watch popover, ...). The help
// button wears a dot until the dialog has been opened once for this release
// (localStorage "ks:whatsnew:seen" holds SEEN). Nothing opens by itself.
(function () {
  const RELEASE = "2026-10-01";
  // a second release on one day gets a suffix here (RELEASE + ".2"): the seen
  // mark tells the two apart, so the dot comes back for the later one
  const SEEN = RELEASE;
  const KEY = "ks:whatsnew:seen";
  const $ = (id) => document.getElementById(id);
  const lsGet = (k) => { try { return localStorage.getItem(k); } catch (e) { return null; } };
  const lsSet = (k, v) => { try { localStorage.setItem(k, v); } catch (e) { /* private mode */ } };
  const tab = (name) => document.querySelector('#opTabs .op-tabbtn[data-tab="' + name + '"]');
  // a row that opens an Execution tab leaves the keyboard on that tab, as Tooltips and the build loop do on theirs
  // (asked again after the click, which paints the tab strip anew)
  const openTab = (name) => { tab(name).click(); tab(name).focus(); };
  // a control the header spilled into its ⋯ drawer is revealed first
  const reveal = (el) => { if (el && window.KToolbar && KToolbar.reveal) KToolbar.reveal(el); return el; };
  // the phone layout hides the watch control and the picker (native selects
  // serve phones): nothing there to show
  const phone = () => document.body.classList.contains("ks-mobile");

  // can(): the feature exists on this page (a phone has no drawers); show(): open it
  const ITEMS = [
    { id: "tooltips", title: "Tooltips: ?, fade, on or off",
      text: "The Tips button in the header shows the tooltip mode, and a click opens a small box to change it. ? (the default) shows a small ? beside what you hover, and moving onto it opens the tip. Fade opens the tip at once and fades it after a moment. On opens every tip as you hover. Off turns off every hover tip and card, the ISA Atlas pane's too, and the button then reads off. The box also sets how long a tip waits before it fades, and turns basic help tips and the Inline SASS tooltips on or off. Highlights still show.",
      can: () => !!$("ksTipsBtn") && !$("ksTipsBtn").hidden, show: () => $("ksTipsBtn").focus() },
    { id: "buildloop", title: "The build loop, inline",
      text: "The Source pane's header sets the build loop: build automatically after a pause in typing, and pick what runs after each clean build. \"rerun last\" repeats the last GPU action you started.",
      can: () => !!$("edAutoRun"), show: () => { reveal($("edLoop")); $("edAutoRun").focus(); } },
    { id: "advanced", title: "Advanced panes",
      text: "Bindings, Split Source, SM Latency Timeline and History moved off the tab row into the Advanced menu after the tabs. An open one keeps its tab.",
      can: () => !!document.querySelector(".pb-adv-menu:not([hidden]) > summary"),
      show: () => { document.querySelector(".pb-adv-menu").open = true; } },
    { id: "marks", title: "Warp timeline marks",
      text: "Mark a SASS row or bracket rows in the ⚑ column, or write __mark__(\"name\"); in CUDA or .mark, .begin and .end in a __sass__ block. A capture times every mark and bracket, and pane marks follow your code across rebuilds.",
      can: () => !!(window.SassMarks && window.KCmdk && document.querySelector("#sass .row")),
      show: () => { if (!SassMarks.menuPinned()) KCmdk.open("Warp timeline: mark"); } },
    { id: "marksview", title: "Marks on the Warp timeline",
      text: "A mark is a tick on every warp with a flag lane above; a bracket is a solid band. The card lists each one's time, and the header chips give the largest span and first to last (± across launches). Shift+N/P steps through them.",
      can: () => !!tab("ktime"), show: () => openTab("ktime") },
    { id: "ktypes", title: "Capture types",
      text: "The Warp timeline's time menu picks what a capture times: every wait, global loads only, markers only, SASS blocks, or a type of your own.",
      can: () => !!(window.KtTypes && KtTypes.openSettings && window.KSettingsDialog), show: () => KtTypes.openSettings() },
    { id: "capture", title: "Capture settings, by where they act",
      text: "The settings fold splits inside loops (keep, ring) from everywhere, and says what a loop mode costs outside loops. Latency total + hidden, global loads only counts the hidden wait of LDG, LDGSTS and LD alone.",
      can: () => !!tab("ktime"), show: () => openTab("ktime") },
    { id: "atlas", title: "The ISA Atlas, in CUDA Explorer",
      text: "Click a SASS opcode twice (or Alt+I) to open the atlas in a pane: pick modifiers, operands or a form, then Apply to row or Apply to line. Inline SASS lines show the atlas's reading on hover.",
      can: () => !!(window.AtlasPane && AtlasPane.available && AtlasPane.available()),
      show: () => { if (!AtlasPane.openPinnedRow()) AtlasPane.showEmpty(); } },
    { id: "srcstack", title: "Source stack: two steps per level",
      text: "Each level of the source stack has two steppers: one through its sub-expressions and, under it, one through its lines (Shift+←/→). Drag the box anywhere; the arrow you press stays under your pointer.",
      can: () => !!(window.KSourceStack && KSourceStack.canOpen()), show: () => KSourceStack.open() },
    { id: "regview", title: "The SASS footer: line, op and ±",
      text: "The SASS footer counts the rows from the hovered row's source line and from its sub-expression (7 line · 5 op). Registers the row writes are green and those it reads are blue (red where the value dies); one it both reads and writes is pink, marked ±.",
      can: () => !!(window.KSettingsDialog && KSettingsDialog.open), show: () => KSettingsDialog.open(null, { focus: "sass.regView" }) },
    { id: "newkernel", title: "+ new kernel, from a template",
      text: "The header's + new kernel (Alt+N) starts a kernel in the default project that runs as-is. The Inline SASS playground tests one instruction: add a line, build, run, read the value.",
      can: () => !!(window.KCatalog && KCatalog.canCreate && KCatalog.canCreate()), show: () => KCatalog.newKernel() },
    { id: "ncu", title: "Nsight Compute stalls per SASS row",
      text: "After a profile, the ncu column shows each row's share of the stall samples and its top reason; hover it for the breakdown.",
      can: () => !!tab("profile"), show: () => openTab("profile") },
    { id: "palette", title: "Command palette",
      text: "Every action, pane, kernel and setting by name. Ctrl/⌘+K from anywhere.",
      can: () => !!(window.KCmdk && KCmdk.open), show: () => KCmdk.open() },
    { id: "watch", title: "Watch files",
      text: "Edit in your favorite IDE: the Source pane follows each save and builds by your build loop's rule.",
      can: () => !!(window.FileWatch && FileWatch.open && $("fwBtn")) && !phone(), show: () => FileWatch.open() },
    { id: "catalog", title: "Projects by category",
      text: "The kernel search groups projects by category. Old kernels are archived, not deleted.",
      can: () => !!(window.Picker && Picker.open) && !phone(), show: () => Picker.open() },
    { id: "settings", title: "Settings by section",
      text: "Grouped by what they change, with Most useful and Modified first.",
      can: () => !!(window.KSettingsDialog && KSettingsDialog.open), show: () => KSettingsDialog.open() },
  ];

  const esc = escHtml;   // fmt.js
  const unseen = () => lsGet(KEY) !== SEEN;
  function paintDot() {
    const b = $("ksHelpBtn"), row = $("ksHelpNew");
    const on = unseen();
    // the accessible name stays "Help": the menu's own row says What's new
    if (b) b.classList.toggle("ks-has-new", on);
    if (row) row.classList.toggle("ks-mi-new", on);
  }

  let dlg = null;
  function build() {
    dlg = document.createElement("dialog");
    dlg.id = "ksWhatsNew";
    dlg.className = "ks-wn";
    dlg.setAttribute("aria-labelledby", "ksWnTitle");
    dlg.innerHTML =
      '<div class="ks-wn-head"><h2 id="ksWnTitle">What\'s new</h2>' +
      '<span class="ks-wn-rel">' + esc(RELEASE) + '</span>' +
      '<button type="button" class="ks-wn-x" aria-label="Close">×</button></div>' +
      '<ul class="ks-wn-list">' + ITEMS.map((it) =>
        '<li class="ks-wn-row" data-id="' + it.id + '"><div class="ks-wn-t"><b>' + esc(it.title) +
        '</b><span>' + esc(it.text) + '</span></div>' +
        '<button type="button" class="ks-wn-go" data-id="' + it.id + '">Show me</button></li>').join("") +
      '</ul><div class="ks-wn-foot">The <a href="guide.html" target="_blank" rel="noopener">guide</a> ' +
      'walks through all of it.</div>';
    document.body.appendChild(dlg);
    dlg.querySelector(".ks-wn-x").addEventListener("click", close);
    // a press on the backdrop (the dialog element itself, outside its box)
    dlg.addEventListener("click", (e) => { if (e.target === dlg) close(); });
    dlg.querySelectorAll(".ks-wn-go").forEach((b) => b.addEventListener("click", () => {
      const it = ITEMS.find((x) => x.id === b.dataset.id);
      close();
      // after the dialog is gone: a popover opened under a modal would close
      // on the modal's own focus return
      setTimeout(() => { try { if (it && it.can()) it.show(); } catch (e) { console.error(e); } }, 0);
    }));
  }
  function open() {
    if (!dlg) build();
    dlg.querySelectorAll(".ks-wn-go").forEach((b) => {
      const it = ITEMS.find((x) => x.id === b.dataset.id);
      let ok = false;
      try { ok = !!(it && it.can()); } catch (e) { ok = false; }
      b.disabled = !ok;
      // tooltips.js stashes a shown title in data-kstip: clearing one clears both
      if (ok) { b.removeAttribute("title"); b.removeAttribute("data-kstip"); }
      else b.title = "Not on this page";
    });
    if (!dlg.open) dlg.showModal();
    lsSet(KEY, SEEN);
    paintDot();
    const first = dlg.querySelector(".ks-wn-go:not(:disabled)");
    if (first) first.focus();
  }
  function close() { if (dlg && dlg.open) dlg.close(); }

  function init() {
    const row = $("ksHelpNew");
    if (row) row.addEventListener("click", () => {
      if (window.KChrome && KChrome.closeAll) KChrome.closeAll(true);
      open();
    });
    paintDot();
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();

  window.KWhatsNew = { open, close, isOpen: () => !!(dlg && dlg.open), RELEASE,
                       items: () => ITEMS.map((it) => ({ id: it.id, title: it.title })) };
})();
