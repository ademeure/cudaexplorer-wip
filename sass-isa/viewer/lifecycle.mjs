// Browser resources belong to one mount. Closing or superseding it revokes work.
const mounts = new WeakMap();
export class Lifetime {
  constructor(host, parent = null, win = null) {
    if (parent && !parent.alive) throw new DOMException('Cannot mount under a released owner', 'AbortError');
    mounts.get(host)?.close();
    this.host = host;
    this.window = win || host.ownerDocument?.defaultView || globalThis;
    this.AbortController = this.window.AbortController || globalThis.AbortController;
    this.AbortSignal = this.window.AbortSignal || globalThis.AbortSignal;
    this.abort = new this.AbortController();
    this.slots = new Map();
    this.listeners = new WeakMap();
    this.timers = new Set();
    this.frames = new Set();
    this.disposers = new Set();
    this.children = new Set();
    this.parent = parent;
    this.errors = [];
    parent?.children.add(this);
    mounts.set(host, this);
  }
  get alive() { return !this.abort.signal.aborted && mounts.get(this.host) === this && (!this.parent || this.parent.alive); }
  guard(callback) {
    const scope = this;
    return function (...args) { if (scope.alive) return typeof callback === 'function' ? callback.apply(this, args) : callback.handleEvent(...args); };
  }
  element(factory, tag, props, ...kids) {
    if (props) {
      props = {...props};
      for (const [key, value] of Object.entries(props)) if (key.startsWith('on') && typeof value === 'function') props[key] = this.guard(value);
    }
    return factory(tag, props, ...kids);
  }
  attempt(channel) {
    this.slots.get(channel)?.abort();
    const abort = new this.AbortController();
    if (!this.alive) abort.abort();
    else this.slots.set(channel, abort);
    return {signal: abort.signal, current: () => this.alive && this.slots.get(channel) === abort && !abort.signal.aborted};
  }
  invalidate(channel) { this.slots.get(channel)?.abort(); this.slots.delete(channel); }
  child(host) { return new Lifetime(host, this); }
  listen(target, type, callback, options = {}) {
    if (!target || !callback || !this.alive) return;
    options ||= {};
    if (typeof options === 'boolean') options = {capture: options};
    const signal = this.AbortSignal.any([this.abort.signal, ...(options.signal ? [options.signal] : [])]);
    let callbacks = this.listeners.get(target);
    if (!callbacks) this.listeners.set(target, callbacks = new WeakMap());
    let kinds = callbacks.get(callback);
    if (!kinds) callbacks.set(callback, kinds = new Map());
    const key = `${type}:${!!options.capture}`;
    if (!kinds.has(key)) kinds.set(key, this.guard(callback));
    target.addEventListener(type, kinds.get(key), {...options, signal});
    if (!(target instanceof (this.window.EventTarget || globalThis.EventTarget))) this.own(() => target.removeEventListener(type, kinds.get(key), !!options.capture));
  }
  unlisten(target, type, callback, options = {}) {
    const capture = typeof options === 'boolean' ? options : !!options?.capture;
    const wrapped = this.listeners.get(target)?.get(callback)?.get(`${type}:${capture}`);
    if (wrapped) target.removeEventListener(type, wrapped, capture);
  }
  activate(target, listeners, initialize, failed) {
    if (!this.alive) return;
    for (const [type, callback] of Object.entries(listeners)) this.listen(target, type, callback);
    try { return initialize(); }
    catch (error) { if (this.alive) return failed(error); }
  }
  version(channel) { return this.slots.get(channel) || null; }
  advance(channel) { this.attempt(channel); return this.version(channel); }
  timeout(callback, ms = 0, ...args) {
    if (!this.alive) return null;
    const id = this.window.setTimeout(() => { this.timers.delete(id); if (this.alive) callback(...args); }, ms);
    this.timers.add(id);
    return id;
  }
  cancelTimeout(id) { this.window.clearTimeout(id); this.timers.delete(id); }
  frame(callback) {
    if (!this.alive) return null;
    const id = this.window.requestAnimationFrame(t => { this.frames.delete(id); if (this.alive) callback(t); });
    this.frames.add(id);
    return id;
  }
  cancelFrame(id) { this.window.cancelAnimationFrame(id); this.frames.delete(id); }
  fetch(url, options = {}) {
    const signal = this.AbortSignal.any([this.abort.signal, ...(options.signal ? [options.signal] : [])]);
    return this.window.fetch(url, {...options, signal});
  }
  own(disposer) { if (this.alive) this.disposers.add(disposer); else disposer(); return disposer; }
  close() {
    if (this.abort.signal.aborted) return;
    this.abort.abort();
    for (const abort of this.slots.values()) abort.abort();
    for (const child of this.children) { try { child.close(); this.errors.push(...child.errors); } catch (e) { this.errors.push(e); } }
    for (const id of this.timers) this.window.clearTimeout(id);
    for (const id of this.frames) this.window.cancelAnimationFrame(id);
    for (const dispose of this.disposers) { try { dispose(); } catch (e) { this.errors.push(e); } }
    this.slots.clear(); this.children.clear(); this.timers.clear(); this.frames.clear(); this.disposers.clear();
    this.parent?.children.delete(this);
    if (mounts.get(this.host) === this) mounts.delete(this.host);
  }
}
