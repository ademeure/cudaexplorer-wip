// Pure ES module middleware stack matching webui/knet.js semantics without touching globals.

export function createMiddlewareStack(options = {}) {
  const middlewares = [];
  const getBaseFetch = typeof options.getFetch === "function"
    ? options.getFetch
    : () => (typeof fetch === "function" ? fetch.bind(globalThis) : null);

  function run(fns, input, init) {
    const baseFetch = getBaseFetch();
    if (!baseFetch) return Promise.reject(new TypeError("fetch is unavailable"));
    function step(idx, inp, ini) {
      if (idx < 0) return ini === undefined ? baseFetch(inp) : baseFetch(inp, ini);
      const fn = fns[idx];
      return fn((nextInput, nextInit) => step(idx - 1, nextInput, nextInit), inp, ini);
    }
    return step(fns.length - 1, input, init);
  }

  function dispatch(input, init) {
    return run(middlewares.map((m) => m.fn), input, init);
  }

  function below(name) {
    return function (input, init) {
      const idx = middlewares.findIndex((m) => m.name === name);
      const fns = middlewares.slice(0, idx < 0 ? middlewares.length : idx).map((m) => m.fn);
      return run(fns, input, init);
    };
  }

  function use(name, mw) {
    if (typeof name !== "string" || !name) {
      throw new TypeError("KNet.use: middleware name must be a non-empty string");
    }
    if (typeof mw !== "function") {
      throw new TypeError("KNet.use: middleware must be a function");
    }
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

  const api = { use, unuse, list, below, dispatch };
  return api;
}
