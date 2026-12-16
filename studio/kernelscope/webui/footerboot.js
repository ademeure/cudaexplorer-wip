/* The source footer's width owns its one- or two-row reservation. Start in
   the head so neither metadata nor chrome.js's boot can delay that shape.
   Measure without CSS containment: build-detail popovers are viewport-fixed. */
(() => {
  "use strict";
  function attach() {
    const foot = document.getElementById("srcFoot");
    if (!foot) return false;
    const classify = () => foot.classList.toggle("ks-foot-narrow", foot.clientWidth < 560);
    classify();
    if (window.ResizeObserver) new ResizeObserver(classify).observe(foot);
    // The resize observer alone is late on a slow load: the parse measures the pre-boot grid's third
    // (533 px at 1600), panes.js then moves the pane into its zone (797 px), and Chromium painted that
    // frame with the two-row shape before the observer's first callback, so the footer dropped 28 px
    // once it came (tests/test_cls_ui.py). A change to an ancestor (a move, its display, a
    // zone's columns) is a mutation, so its microtask sets the shape before any paint can show it. The
    // parser's own appends to the ancestors move nothing and force no layout: only the footer's move counts,
    // which its old parent, an ancestor until then, sees as a removal.
    const moved = (r) => r.type === "attributes" ||
      [...r.addedNodes, ...r.removedNodes].some((n) => n.contains(foot));
    const ancestors = new MutationObserver((records) => {
      if (records.some(moved)) { classify(); watch(); }
    });
    const watch = () => {
      ancestors.disconnect();
      for (let el = foot.parentElement; el; el = el.parentElement)
        ancestors.observe(el, { childList: true, attributes: true,
                                attributeFilter: ["style", "class", "hidden"] });
    };
    watch();
    return true;
  }
  if (!attach()) {
    // Parser mutations are delivered before rendering the newly added footer.
    const observer = new MutationObserver(() => {
      if (attach()) observer.disconnect();
    });
    observer.observe(document.documentElement, { childList: true, subtree: true });
  }
})();
