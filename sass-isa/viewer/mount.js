"use strict";
// The viewer's pages ask for /api/..., /schemas/... and the server's other addresses from its root. Behind a
// proxy that serves the viewer under a mount (the studio's door at /isa/, studio/gateway at /<prefix>/isa/), the
// root is this page's folder, so every fetch and XMLHttpRequest of an address that starts with one "/" goes there.
// At the server's own root the folder is "" and nothing changes. The page's policy runs no script a proxy adds,
// so the page does this itself, as the proxies' own fetch shim did (studio/gateway/proxy.py _shim). Load it first.
(function () {
  var mount = location.pathname.replace(/\/[^/]*$/, "");
  if (!mount) return;
  function under(u) {
    return typeof u === "string" && u.charAt(0) === "/" && u.charAt(1) !== "/" && u.indexOf(mount + "/") !== 0
      ? mount + u : u;
  }
  var fetch0 = window.fetch;
  window.fetch = function (u, o) { return fetch0.call(window, under(u), o); };
  var open0 = XMLHttpRequest.prototype.open;
  XMLHttpRequest.prototype.open = function (method, u) {
    var args = [].slice.call(arguments);
    args[1] = under(u);
    return open0.apply(this, args);
  };
})();
