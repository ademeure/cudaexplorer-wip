import { Lifetime } from './lifecycle.mjs';
/* sass-isa/atlas-embed@1: the atlas inside another page's frame (KernelScope's atlas pane frames
   atlas.html?embed=1&host=<origin>). A message counts only from window.parent at the `host` origin and every
   reply is posted to that origin by name, never "*"; without a valid host or a parent frame the bridge
   stays off. The messages and their fields: sass-isa/docs/ISA_ATLAS.md, "The embed". */

export const EMBED_VERSION = 1;
// Announced in `ready` (additive).
export const FEATURES = ['reset-id', 'sync', 'acts', 'escape', 'edit', 'input'];
export const ID_MAX = 128;

// At most 8 buttons with a unique name (a-z and -) and a label, at most 6 words; the rest is dropped, never guessed.
const ACT_KINDS = ['ok', 'bad', 'busy', 'muted'];
export function hostActsOf(m) {
  const str = (v, n) => (typeof v === 'string' && v.trim() ? v.slice(0, n) : '');
  const seen = new Set(), acts = [], status = [];
  for (const a of Array.isArray(m && m.acts) ? m.acts.slice(0, 8) : []) {
    if (!a || typeof a.act !== 'string' || !/^[a-z][a-z-]{0,31}$/.test(a.act) || seen.has(a.act) || !str(a.label, 60)) continue;
    seen.add(a.act);
    acts.push({ act: a.act, label: str(a.label, 60), on: a.on === true, title: str(a.title, 600), primary: a.primary === true });
  }
  for (const t of Array.isArray(m && m.status) ? m.status.slice(0, 6) : []) {
    if (!t || !str(t.text, 600)) continue;
    const timing = t.kind === 'busy' && Number.isFinite(t.startedAt) && Number.isFinite(t.timeOrigin)
      ? {startedAt: t.startedAt + t.timeOrigin - performance.timeOrigin} : {};
    status.push({ text: str(t.text, 600), kind: ACT_KINDS.includes(t.kind) ? t.kind : '', title: str(t.title, 600), ...timing });
  }
  return { acts, status, ...(m?.autoApply ? {autoApply:{on:m.autoApply.on === true, enabled:m.autoApply.enabled === true,
    acting:m.autoApply.acting === null ? null : m.autoApply.acting === true}} : {}) };
}

// 1 to ID_MAX characters, else none.
export function requestId(v) {
  return typeof v === 'string' && v.length > 0 && v.length <= ID_MAX ? v : null;
}

// An http(s) origin exactly (no path, no "*", no "null"), or null.
export function hostOrigin(raw) {
  const s = String(raw || '');
  try {
    const u = new URL(s);
    return (u.protocol === 'http:' || u.protocol === 'https:') && u.origin === s ? u.origin : null;
  } catch (_) {
    return null;
  }
}

export function startEmbed(atlas, { host, win = window } = {}) {
  const origin = hostOrigin(host);
  const parent = win.parent;
  if (!origin || !parent || parent === win) return null;
  // The page's policy lets only pages on the viewer's own names frame it (frame-ancestors), so the parent is one of
  // them. Where the browser names the parent's origin (Chromium and Safari), a `host` that is not it gets no bridge.
  const named = win.location && win.location.ancestorOrigins;
  if (named && named.length && named[0] !== origin) return null;
  const lifecycle = new Lifetime(atlas, atlas.lifecycle, win);
  const post = msg => {
    if (!lifecycle.alive) return;
    try { parent.postMessage(msg, origin); } catch (_) { /* the host went away */ }
  };
  let last = '';
  let hold = 0;
  let held = null;
  let curId = null;              // the latest open's id: every state until the next open carries it
  const tagged = (msg, id) => (id == null ? msg : { ...msg, id });
  // A reset with an id is sent with reset: <id> once it has taken effect (its target on screen, at once with
  // nothing to reset, or after the line being read lands), and every later state carries it until the next
  // open or reset.
  let resetId = null, resetAfterOpen = null;
  const send = st => {
    const out = resetId != null ? { ...st, reset: resetId } : st;
    const s = JSON.stringify(out);
    if (s === last) return;
    last = s;
    post(tagged({ type: 'state', v: EMBED_VERSION, ...out }, curId));
  };
  atlas.onEmbedState = st => { if (hold) held = st; else send(st); };
  atlas.onEmbedEdit = (st, base, composition, delta) => {
    if (!hold && requestId(base?.id) && typeof base.text === 'string') {
      const out = resetId != null ? {...st, reset:resetId} : st;
      last = JSON.stringify(out);
      post({ type: 'edit', v: EMBED_VERSION, ...out, id: base.id, source: base.text, composition, delta });
    }
  };
  atlas.onEmbedEditing = on => post({ type: 'editing', v: EMBED_VERSION, on: !!on });
  atlas.onEmbedPrefs = p => post({ type: 'prefs', v: EMBED_VERSION, ...p });
  atlas.onEmbedAct = a => post({ type: 'act', v: EMBED_VERSION, ...a });
  let hosted = false;
  let keys = 'kscope';
  // KernelScope's UI scale keys, as its uisize.js reads them: Alt = − 0, or Control on macOS (Option types characters
  // there). The browser's own zoom keys, Ctrl/⌘ + − 0, are never taken.
  const nav = win.navigator || (typeof navigator !== 'undefined' ? navigator : null);
  const MAC = /Mac|iPhone|iPad/.test((nav && nav.platform) || '');
  const onKey = e => {
    if (!hosted || keys === 'browser' || e.defaultPrevented || e.metaKey || e.isComposing || e.keyCode === 229) return;
    if (MAC ? !e.ctrlKey || e.altKey : !e.altKey || e.ctrlKey) return;
    // Windows types a character as Alt and numpad digits: a numpad digit is never ours there
    if (!MAC && /^Numpad\d$/.test(e.code || '')) return;
    const t = e.target, tag = t && t.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || (t && t.isContentEditable)) return;
    // Shift only with = and +, which a layout may need it for (JIS)
    const up = e.key === '=' || e.key === '+';
    if (e.shiftKey && !up) return;
    const dir = up ? 1 : e.key === '-' || e.key === '−' ? -1
      : e.key === '0' || e.code === 'Digit0' ? 0 : null;
    if (dir == null) return;
    e.preventDefault();
    post({ type: 'ui-key', v: EMBED_VERSION, dir });
  };
  const doReset = rid => {
    const mine = lifecycle.attempt('reset');
    resetId = null;
    resetAfterOpen = null;
    const r = atlas.resetRead() || {};
    if (rid == null) return;
    const answer = () => {
      if (!mine.current()) return;
      resetId = rid;
      last = '';
      if (!atlas.embedState) return;
      const st = atlas.embedState();
      if (hold) held = st; else send(st);
    };
    if (r.kind === 'reading') resetAfterOpen = rid;
    else if (r.kind === 'opened' && r.done) r.done.then(answer, answer);
    else answer();
  };
  const onMessage = async ev => {
    if (ev.source !== parent || ev.origin !== origin) return;
    const m = ev.data;
    if (!m || typeof m !== 'object' || m.v !== EMBED_VERSION) return;
    hosted = true;
    if (m.type === 'theme') { atlas.setTheme(m.theme, m.palette); return; }
    if (m.type === 'ui') {
      if (m.keys === 'browser' || m.keys === 'kscope') keys = m.keys;
      if (atlas.setUiScale) atlas.setUiScale(m.scale);
      return;
    }
    if (m.type === 'prefs') {
      if (typeof m.allPaths === 'boolean' && atlas.setAllPaths) atlas.setAllPaths(m.allPaths, true);
      // a mode ("ask", "fade", "on" or "off"), or a boolean from an older KernelScope; anything else is dropped
      const tips = m.tooltips;
      if ((typeof tips === 'boolean' || ['ask', 'fade', 'on', 'off'].includes(tips)) && globalThis.VTipSwitch) globalThis.VTipSwitch.host(tips);
      // how long a fading tip or a "?" waits, in seconds (KernelScope's ui.tipFadeS); an older host sends none
      if (typeof m.tipFadeS === 'number' && globalThis.KTooltips && globalThis.KTooltips.setFade) globalThis.KTooltips.setFade(m.tipFadeS);
      // how soon a tip opens (KernelScope's ui.tipOpenMs, ui.tipWarmMs, ui.tipSlowPxS, ui.tipRestMs); a field an older
      // host leaves out keeps its value
      if (globalThis.KTooltips && globalThis.KTooltips.setTiming) {
        const n = (v) => (typeof v === 'number' ? v : undefined);
        globalThis.KTooltips.setTiming({ openMs: n(m.tipOpenMs), warmMs: n(m.tipWarmMs), slowPxS: n(m.tipSlowPxS), restMs: n(m.tipRestMs) });
      }
      return;
    }
    if (m.type === 'acts') { if (atlas.setHostActs) atlas.setHostActs(hostActsOf(m)); return; }
    if (m.type === 'reset') { doReset(requestId(m.id)); return; }
    if (m.type === 'sync') {
      // An open field is set as a click elsewhere sets it (its state goes first), then the answer.
      const open = atlas.syncEdit ? atlas.syncEdit() : false;
      post(tagged({ type: 'synced', v: EMBED_VERSION, open }, requestId(m.id)));
      return;
    }
    if (m.type === 'escape') { if (atlas.hostEscape) atlas.hostEscape(); return; }
    if (m.type === 'accept') {
      if (requestId(m.id) && atlas.acceptLine && atlas.acceptLine(m)) {
        curId = m.id;
        last = '';
        atlas.emitState();
      }
      return;
    }
    if (m.type === 'route') { if (typeof m.route === 'string') atlas.openRoute(m.route); return; }
    if (m.type !== 'open') return;
    const mine = lifecycle.attempt('open');
    const id = requestId(m.id);
    curId = id;
    resetId = null;
    resetAfterOpen = null;
    lifecycle.invalidate('reset');
    hold = mine;
    held = null;
    last = '';
    if (m.theme) atlas.setTheme(m.theme, m.palette);
    try {
      const r = await atlas.openLine(String(m.text || ''), { arch: m.arch, context: m.context, ic: m.ic,
        origin: m.origin, regs: m.regs, base: { id, text: typeof m.source === 'string' ? m.source : String(m.text || '') }, ...(m.inline ? {inline:m.inline} : {}) });
      if (mine.current()) post(tagged({ type: 'resolved', v: EMBED_VERSION, resolve: r }, id));
    } catch (e) {
      if (mine.current()) post(tagged({ type: 'error', v: EMBED_VERSION, error: String((e && e.message) || e) }, id));
    } finally {
      if (mine.current()) {
        hold = 0;
        if (held) { const h = held; held = null; send(h); }
        if (resetAfterOpen != null) { const rid = resetAfterOpen; resetAfterOpen = null; doReset(rid); }
      }
    }
  };
  // The host hears no click or key inside this frame, so it is told one happened (at most every 100 ms), once it has
  // sent anything: KernelScope turns a notice back on the reader's next interaction.
  let inputAt = -Infinity;
  const onInput = () => {
    const now = win.performance ? win.performance.now() : Date.now();
    if (!hosted || now - inputAt < 100) return;
    inputAt = now;
    post({ type: 'input', v: EMBED_VERSION });
  };
  lifecycle.listen(win, 'message', onMessage);
  lifecycle.listen(win, 'keydown', onKey);
  lifecycle.listen(win, 'pointerdown', onInput, true);
  lifecycle.listen(win, 'keydown', onInput, true);
  post({ type: 'ready', v: EMBED_VERSION, features: FEATURES });
  const hooks = Object.fromEntries(['onEmbedState', 'onEmbedEdit', 'onEmbedEditing', 'onEmbedPrefs', 'onEmbedAct'].map(name => [name, atlas[name]]));
  lifecycle.own(() => {
    for (const [name, callback] of Object.entries(hooks)) if (atlas[name] === callback) atlas[name] = null;
    hold = 0; held = null; resetAfterOpen = null;
  });
  return { origin, post, stop: () => lifecycle.close() };
}
