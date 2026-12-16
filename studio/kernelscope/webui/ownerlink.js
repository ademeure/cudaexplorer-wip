// THE OWNER-CONSOLE LINK (first-run orientation). A deployment's owner has a
// console page (the front door's /_kg/console: GPU choice, warm time, tokens);
// nothing in this UI led there. Two plain links, in the Help menu and at the
// foot of Settings, carry `data-owner-only` and stay hidden until the serve
// says the viewer is the owner: GET /api/status -> `viewer.owner === true`,
// which the serve resolves from the front door's signed actor (it never sends
// the actor string or a token). An agent session and a local serve see no
// link.
//
// The href is the door's root and then /_kg/console: the console is a sibling
// of the door's /lineinfo mount, so that mount must not be added, but a prefix
// in front of the door (the gateway's /<prefix>/lineinfo/ in its door mode,
// studio/gateway/README.md) must. The root is this page's origin and its path
// before its last /lineinfo/ (doorRoot), as the owner's invite finds it
// (wsdata.js), so a page with no door in front opens <origin>/_kg/console, and
// a path that starts with // never names another host. This file never calls
// /_kg/api/*.
(function () {
  "use strict";
  let OWNER = false, KNOWN = false;

  /** PURE: is this /api/status payload's viewer the owner? Exactly `true`. */
  function isOwner(status) {
    return !!status && typeof status === "object" && !!status.viewer &&
      typeof status.viewer === "object" && status.viewer.owner === true;
  }
  /** The door's root path for an Explorer workspace, including on a legacy mount. */
  function doorPath(pathname) {
    const p = String(pathname);
    const i = Math.max(p.lastIndexOf("/ide/"), p.lastIndexOf("/explorer/"), p.lastIndexOf("/lineinfo/"));
    return i >= 0 ? p.slice(0, i) : "";
  }
  /** The door's root: this page's origin, then doorPath, so a path that starts with // never names another host. */
  const doorRoot = () => location.origin + doorPath(location.pathname);
  /** Show or hide every owner-only element under `root` (default: the page). Every owner-only link (data-owner-only
   *  on an <a>: #ksHelpConsole, #kssConsole) is the console link, so a new owner-only link must be one too. */
  function apply(root) {
    (root || document).querySelectorAll("[data-owner-only]").forEach((el) => {
      el.hidden = !OWNER;
      if (el.matches("a")) el.setAttribute("href", doorRoot() + "/_kg/console");
    });
  }
  async function start() {
    let st = null;
    try { st = window.Panes && Panes.probeStatus ? await Panes.probeStatus() : null; }
    catch (e) { st = null; }
    OWNER = isOwner(st);
    KNOWN = true;
    apply();
  }

  const API = { isOwner, doorPath, doorRoot, apply, known: () => KNOWN, owner: () => OWNER };
  if (typeof window !== "undefined" && typeof document !== "undefined") {
    window.OwnerLink = API;
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
    else start();
    // a status re-read (a server setting changed) is asked again by nobody:
    // who the viewer is does not change within a page
  }
  if (typeof module === "object" && module.exports) module.exports = API;
})();
