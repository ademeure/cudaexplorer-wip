"use strict";
// pageacts.js: what a control written into a markup string does (the status line's links, a busy line's cancel,
// the GPU wait's "run on…", the build timeline's download). The page's CSP runs no inline handler, so such
// markup names its action in data-ks-act and this file runs it. It listens on the window at capture time, so an
// action runs before any other listener sees the event, as the inline handler did, and a pane that stops a
// click's propagation cannot swallow it. Every action here is a link to "#" or a control that goes nowhere, so the
// default (a hash navigation the page would route) never happens.
(function () {
  const CLICK = {
    cancel: (el) => window.LaunchPanel && LaunchPanel.cancel(el),
    "cancel-chain": (el) => window.LaunchPanel && LaunchPanel.cancelChain(el),
    "op-cancel": (el) => window.KScopeCancel && KScopeCancel(el),
    // the status line's folded details: the span right after the link. The link keeps its word, so it does not
    // move under the pointer, and says whether the details are open.
    fold: (el) => {
      const d = el.nextElementSibling;
      if (!d) return;
      const on = d.style.display !== "none";
      d.style.display = on ? "none" : "";
      el.setAttribute("aria-expanded", String(!on));
    },
    "cp-fix": () => window.CompilePane && CompilePane.open(),
    "cp-reset": () => window.CompilePane && CompilePane.revert(),
    "ct-adv": (el) => window.KScopeCtAdv && KScopeCtAdv(el),
    verify: () => window.LiveEdit && LiveEdit.verifyNow(),
    "source-problems": () => window.SrcIde?.toggleProblems(true),
    "source-rebuild": () => window.LiveEdit?.recompile(),
    // a build refused saved_during_build: build the save, or watch the file that holds it (livestatus.js)
    "source-build-saved": (el) => window.LiveEdit?.buildSaved?.(el),
    "source-watch-file": () => window.FileWatch?.open(),
    "source-line": (el) => window.LiveEdit?.showDiagnostic(el.dataset.file, Number(el.dataset.line)),
    "timing-json": (el) => window.BuildProfile && BuildProfile.download(el.dataset.id === "" ? null : Number(el.dataset.id), el),
    // a control that offers one setting (data-ks-setting, its id): Settings opens at that row, focused
    setting: (el) => window.KSettingsDialog && KSettingsDialog.open(null, { focus: el.dataset.ksSetting }),
  };
  const CHANGE = {
    // the GPU wait's "run on…": the select stays off while the run moves, and comes back empty if it did not
    "run-on": (el) => {
      if (!window.LaunchPanel || !LaunchPanel.runOn) return;
      el.disabled = true;
      Promise.resolve(LaunchPanel.runOn(el.value)).then((r) => {
        if (r === false) { el.disabled = false; el.value = ""; }
      });
    },
  };
  const target = (ev, table) => {
    const el = ev.target && ev.target.closest ? ev.target.closest("[data-ks-act]") : null;
    return el && Object.prototype.hasOwnProperty.call(table, el.dataset.ksAct) ? el : null;
  };
  addEventListener("click", (ev) => {
    const el = target(ev, CLICK);
    if (!el) return;
    ev.preventDefault();
    CLICK[el.dataset.ksAct](el, ev);
  }, true);
  addEventListener("change", (ev) => {
    const el = target(ev, CHANGE);
    if (el) CHANGE[el.dataset.ksAct](el, ev);
  }, true);
  // A control kept off the page (a busy line's [cancel] that a look replaced, busy.js cancelOf) is pressed here, since
  // its click reaches no listener.
  window.PageActs = {
    press: (el) => {
      const act = el && el.dataset ? el.dataset.ksAct : null;
      if (act && Object.prototype.hasOwnProperty.call(CLICK, act)) CLICK[act](el);
    },
  };
})();
