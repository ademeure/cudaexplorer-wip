// focusrule.js (window.KFocus): the page's one focus rule (docs/WEBUI_MAP.md, "The focus rule").
//
// A held key is one press. A repeated Enter or Space presses nothing and reaches no element but the one the key went
// down on, and only that key's own release ends this, so letting go of Shift changes nothing. A control that hands the
// focus on, or repaints under the key, therefore needs no guard of its own. Two things still repeat, and only where the
// key went down: typing in a text field or an editor (Ctrl, Cmd or Alt make the key a shortcut there, which is a press),
// and a control that steps on a held key, which opts in with data-key-repeats. A stepper that a step repaints names
// itself there (data-key-repeats="name"), so its new node counts as the one the key went down on.
//
// A repeat on a plain element, such as a focused listing, still reaches no handler, but the browser's own action stays,
// so a held Space keeps scrolling. That is off when the page took the press itself (the pipe view's Space plays).
//
// KFocus.rest(place) is where the focus goes when the pressed control goes away or disables: the pane, section or dialog
// around it, which does nothing on the next key and shows no ring, and the next Tab continues from there into it.
(function () {
  const TYPING = "textarea, [contenteditable]:not([contenteditable=false]), .monaco-editor, input:not(" +
    ["button", "submit", "reset", "checkbox", "radio", "file", "image", "color", "range"]
      .map((t) => `[type=${t}]`).join(", ") + ")";
  // What a key activates when it reaches the element itself, so a repeat there must not act.
  const PRESSABLE = "button, a[href], summary, select, input, label, " +
    ["button", "menuitem", "menuitemcheckbox", "menuitemradio", "tab", "option", "switch", "checkbox", "radio", "link"]
      .map((r) => `[role=${r}]`).join(", ");
  const downOn = new Map();    // a held Enter or Space, by its physical key: the element it went down on, and the press
  const keyOf = (e) => e.code || e.key;
  function mayRepeat(e, down) {
    const t = e.target;
    if (!(t instanceof Element)) return false;
    const name = t.dataset?.keyRepeats;
    if (t !== down.el) return !!name && name === down.el.dataset?.keyRepeats;
    return name !== undefined || (!e.ctrlKey && !e.metaKey && !e.altKey && !!t.closest(TYPING));
  }
  // The browser's own action on a repeat, which only a plain element keeps: a held Space scrolls it.
  function keepsNativeAction(t, down) {
    return t === down.el && t instanceof Element && !down.press.defaultPrevented && !t.matches(PRESSABLE) && !t.closest(TYPING);
  }
  window.addEventListener("keydown", (e) => {
    if (e.key !== "Enter" && e.key !== " ") return;
    if (!e.repeat) { downOn.set(keyOf(e), { el: e.target, press: e }); return; }
    const down = downOn.get(keyOf(e));
    if (down && mayRepeat(e, down)) return;
    e.stopImmediatePropagation();
    if (!down || !keepsNativeAction(e.target, down)) e.preventDefault();
  }, true);
  window.addEventListener("keyup", (e) => { downOn.delete(keyOf(e)); }, true);
  // A key let go in another window sends no release here, and a repeat with no key down on record presses nothing.
  window.addEventListener("blur", () => { downOn.clear(); });

  // In view when part of it shows through every box that clips it: the focus then moves without a scroll.
  function inView(el) {
    const r = el.getBoundingClientRect();
    const clear = (b) => r.bottom > b.top && r.top < b.bottom && r.right > b.left && r.left < b.right;
    for (let box = el.parentElement; box; box = box.parentElement)
      if (getComputedStyle(box).overflow !== "visible" && !clear(box.getBoundingClientRect())) return false;
    return clear({ top: 0, left: 0, bottom: innerHeight, right: innerWidth });
  }
  // visibility:hidden counts as not shown, because such a place cannot take the focus (a loading SASS column header).
  const shown = (el) => el.isConnected && el.checkVisibility({ visibilityProperty: true });
  // The nearest shown place, from `place` outwards: the place itself can go with the control that had the focus.
  function rest(place) {
    let at = place;
    while (at && at !== document.body && !shown(at)) at = at.parentElement;
    if (!at || at === document.body) at = document.getElementById("ksMain");
    if (!at) return null;
    const added = !at.hasAttribute("tabindex");
    const leave = () => {
      // The window losing the focus blurs it too, and it has the focus again when the window comes back.
      if (document.activeElement === at) { at.addEventListener("blur", leave, { once: true }); return; }
      delete at.dataset.focusRest;
      if (added) at.removeAttribute("tabindex");
    };
    if (added) at.tabIndex = -1;
    at.dataset.focusRest = "";
    at.addEventListener("blur", leave, { once: true });
    at.focus({ preventScroll: inView(at) });
    if (document.activeElement === at) return at;
    at.removeEventListener("blur", leave);
    leave();                   // an inert place, behind a modal dialog
    return null;
  }

  window.KFocus = { rest };
})();
