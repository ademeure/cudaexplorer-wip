"use strict";
// window.VTipSwitch: the Tooltips on/off switch (sass-isa/docs/ISA_ATLAS.md "Tooltips on/off"). The choice is
// this browser's (localStorage KEY; storage that throws leaves tips on); a framed page follows its host's mode
// (host(m), atlas-embed@1 `prefs.tooltips`: "ask", "fade", "on" or "off", or a boolean) and never writes it back. Loads after
// tooltips.js.
(function () {
  const VT = window.KTooltips;
  if (!VT || !VT.setMode) return;
  const KEY = "sass-isa:tooltips";
  let hosted = false;
  const buttons = [];
  const stored = () => {
    try { return localStorage.getItem(KEY) !== "0"; } catch (e) { return true; }
  };
  // Lucide's message-square and message-square-off icons (ISC, see licenses/Lucide.txt)
  const ICON = {
    on: '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/><path d="M8 9h8M8 13h5"/>',
    off: '<path d="M21 15V5a2 2 0 0 0-2-2H9"/><path d="m2 2 20 20"/><path d="M3.6 3.6c-.4.3-.6.8-.6 1.4v16l4-4h10"/>',
  };
  function paint(b, on) {
    b.setAttribute("aria-pressed", String(on));
    b.innerHTML = '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" ' +
      'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">' + ICON[on ? "on" : "off"] + "</svg>" +
      '<span class="vts-txt">Tooltips</span><span class="vts-state">' + (on ? "on" : "off") + "</span>";
  }
  // on: true, false, or a host's mode (tooltips.js setMode)
  function apply(on) {
    VT.setMode(on);
    for (const b of buttons) paint(b, VT.enabled());
  }
  function set(on) {
    if (hosted) return;
    try { localStorage.setItem(KEY, on ? "1" : "0"); } catch (e) { /* this page only */ }
    apply(on);
  }
  function mount(slot) {
    if (!slot || slot.querySelector(".vts-pill")) return;
    const b = document.createElement("button");
    b.type = "button";
    b.className = "vts-pill";
    b.setAttribute("aria-label", "Tooltips");
    b.addEventListener("click", () => set(!VT.enabled()));
    slot.appendChild(b);
    buttons.push(b);
    paint(b, VT.enabled());
  }
  // Another tab, or the page that frames this one (same origin), flipped it.
  addEventListener("storage", (e) => { if (!hosted && (e.key === KEY || e.key === null)) apply(stored()); });

  const css = document.createElement("style");
  css.textContent =
    ".vts-pill{display:inline-flex;align-items:center;gap:6px;height:26px;padding:0 11px 0 9px;box-sizing:border-box;" +
    "border:1px solid;border-radius:999px;font:600 12px/1 system-ui,sans-serif;white-space:nowrap;cursor:pointer}" +
    ".vts-pill .vts-state{text-transform:uppercase;letter-spacing:.06em;font-size:11px}" +
    ".vts-pill[aria-pressed=true]{color:#76ff03;border-color:#76ff0373;background:#76ff031f}" +
    ".vts-pill[aria-pressed=false]{color:#ff5d73;border-color:#ff5d7380;background:#ff5d7324}" +
    ".vts-pill:hover{filter:brightness(1.15)}" +
    "html[data-atlas-theme=light] .vts-pill[aria-pressed=true]{color:#1a7f37;border-color:#1a7f3766;background:#1a7f3714}" +
    "html[data-atlas-theme=light] .vts-pill[aria-pressed=false]{color:#c62828;border-color:#c6282866;background:#c6282812}" +
    "html[data-atlas-theme=light] .vts-pill:hover{filter:brightness(.92)}";
  document.head.appendChild(css);

  apply(stored());
  window.VTipSwitch = {
    KEY, mount, set,
    host(m) { hosted = true; apply(m); },
    isOn: () => VT.enabled(),
  };
  const mountAll = () => document.querySelectorAll("[data-tipswitch]").forEach(mount);
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", mountAll);
  else mountAll();
})();
