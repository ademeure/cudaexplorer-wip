"use strict";
// knet.js — window.KNet: one fetch middleware stack and one profiledFetch helper for the page.
//
// Each script that intercepts fetch calls KNet.use(name, mw) instead of wrapping window.fetch on its own.
// Middlewares compose in sequential wrap order (last registered runs outermost, first registered runs closest
// to rawFetch), preserving the page's script-load order while installing only one window.fetch dispatcher.
(function (root, factory) {
  const api = factory(root);
  if (typeof module === "object" && module.exports) module.exports = api;
  if (root) root.KNet = api;
})(typeof window !== "undefined" ? window : null, function (root) {
  const middlewares = [];
  let installed = false;
  let rawFetch = null;

  function targetWindow() {
    if (root) return root;
    if (typeof window !== "undefined") return window;
    return typeof globalThis !== "undefined" ? globalThis : null;
  }

  // Runs fns over rawFetch, the last one outermost.
  function run(fns, input, init) {
    if (!rawFetch) return Promise.reject(new TypeError("fetch is unavailable"));
    function step(idx, inp, ini) {
      if (idx < 0) return ini === undefined ? rawFetch(inp) : rawFetch(inp, ini);
      const fn = fns[idx];
      return fn((nextInput, nextInit) => step(idx - 1, nextInput, nextInit), inp, ini);
    }
    return step(fns.length - 1, input, init);
  }

  function dispatcher(input, init) {
    return run(middlewares.map((m) => m.fn), input, init);
  }

  // A fetch through only the middlewares registered before `name`: the fetch a script that wrapped
  // window.fetch itself saw when it loaded. signout.js sends its own calls through it, so that they
  // still pass preview's net (a preview sends no write) without passing its own reply watcher.
  function below(name) {
    return function (input, init) {
      const idx = middlewares.findIndex((m) => m.name === name);
      const fns = middlewares.slice(0, idx < 0 ? middlewares.length : idx).map((m) => m.fn);
      return run(fns, input, init);
    };
  }

  function ensureInstalled() {
    if (installed) return true;
    const win = targetWindow();
    if (!win || typeof win.fetch !== "function") return false;
    rawFetch = win.fetch.bind(win);
    api.rawFetch = rawFetch;
    win.fetch = dispatcher;
    installed = true;
    return true;
  }

  function use(name, mw) {
    if (typeof name !== "string" || !name) {
      throw new TypeError("KNet.use: middleware name must be a non-empty string");
    }
    if (typeof mw !== "function") {
      throw new TypeError("KNet.use: middleware must be a function");
    }
    ensureInstalled();
    const idx = middlewares.findIndex((m) => m.name === name);
    if (idx >= 0) middlewares[idx].fn = mw;
    else middlewares.push({ name, fn: mw });
    return api;
  }

  function unuse(name) {
    const idx = middlewares.findIndex((m) => m.name === name);
    if (idx < 0) return false;
    middlewares.splice(idx, 1);
    return true;
  }

  function list() {
    return middlewares.map((m) => m.name);
  }

  function profiledFetch(url, init) {
    const bp = (root && root.BuildProfile) || (typeof BuildProfile !== "undefined" ? BuildProfile : null);
    if (bp && typeof bp.fetch === "function") {
      return arguments.length < 2 ? bp.fetch(url) : bp.fetch(url, init);
    }
    const win = targetWindow();
    const fn = (win && typeof win.fetch === "function") ? win.fetch.bind(win)
      : (typeof fetch === "function" ? fetch : null);
    if (!fn) return Promise.reject(new TypeError("fetch is unavailable"));
    return arguments.length < 2 ? fn(url) : fn(url, init);
  }

  const api = {
    use,
    unuse,
    list,
    below,
    profiledFetch,
    rawFetch: null,
  };
  return api;
});
