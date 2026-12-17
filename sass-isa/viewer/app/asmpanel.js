// The SASS Checker: a panel docked beside or below the Instruction Atlas page where a reader types several SASS lines.
// Each line is checked by our own assembler only (POST /api/assemble_lines, which never runs nvdisasm), the
// cursor's line opens in the atlas, and the atlas's Apply to line writes its line back. The link drives the
// atlas through the host half KernelScope's atlas pane uses (openLine, the state hooks and setHostActs,
// docs/ISA_ATLAS.md "The embed"). docs/PAGES.md, "SASS Checker".
import { hostActsOf } from '../atlas_embed.js';
import { sameLine } from '../atlas/route.js';
import { lifecycle, lsGet, lsRemove, lsSet, state } from './core.js';
import { postAssembleLines, pushNav, switchView } from './nav.js';
import { runHexDecoder } from './decode.js';
import { atlasCtl, atlasShown, showAtlasForPanel } from './detail.js';
import { withSchema } from './arch.js';

const TEXT_KEY = 'viewer.sassLines.text', DOCK_KEY = 'viewer.sassLines.dock', OPEN_KEY = 'viewer.sassLines.open';
// Each dock keeps its own size in pixels: the CSS variable that style.css clamps, and the key that keeps it.
const SIZE = { right: { css: '--sl-w', key: 'viewer.sassLines.width' }, bottom: { css: '--sl-h', key: 'viewer.sassLines.height' } };
const CHECK_MS = 350, FOLLOW_MS = 400, RETRY_MS = 1000, BUSY_TRIES = 5, CACHE_MAX = 2000;
// A shared viewer (VIEWER_SHARED, which /api/archs tells the page as state.shared) asks only after 1 s without an
// edit, so a reader typing costs its server fewer checks.
const SHARED_CHECK_MS = 1000;
// The server's caps (decode.py LINES_LIMITS) until a reply carries them.
const SL_LIMITS = { lines: 256, line_chars: 512 };

// ---- pure helpers (tests/js_sass_lines_logic.mjs) ----

function slLines(text) {
  return String(text == null ? '' : text).split(/\r?\n/);
}
function slLineAt(text, caret) {
  return String(text).slice(0, Math.max(0, caret)).split('\n').length - 1;
}
function slLineStart(text, i) {
  return i ? slLines(text).slice(0, i).join('\n').length + 1 : 0;
}
// The request: the first `limits.lines` lines as typed, each cut one character past the cap (the server counts
// characters as Python does, by code point, and refuses such a line whole, so a cut never reaches the
// assembler), except a line already answered for this SM, sent as "" (the server answers blank). So a request
// carries only new lines, stays under the size cap, and keeps the text's positions.
function slRequestLines(lines, arch, cache, limits) {
  return lines.slice(0, limits.lines).map(l => (cache.has(arch + '\u0000' + l) ? ''
    : l.length <= limits.line_chars ? l : Array.from(l).slice(0, limits.line_chars + 1).join('')));
}
function slCapCut(lines, limits) {
  return lines.length > limits.lines
    ? { at: limits.lines, code: 'lines', error: `only the first ${limits.lines} lines are checked` } : null;
}
// A row is kept for its line unless it is a passing failure: an `unchecked` answer for any reason but "only
// nvdisasm could vouch for these bits", which stays so until the text changes.
function slKeep(row) {
  return !(row && row.kind === 'unchecked' && row.class !== 'OracleUnavailableError');
}
// The server's rows into the cache, or into `passing` (this reply's only) when not kept. A line sent as "" kept
// its cached row. Returns how many answers it added, so a check cut short knows whether going on gains anything.
function slMergeRows(lines, sent, rows, arch, cache, passing) {
  let kept = 0;
  rows.forEach((row, i) => {
    if (sent[i] === '' && lines[i] !== '') return;
    const key = arch + '\u0000' + lines[i], keep = slKeep(row);
    kept += keep && !cache.has(key);
    (keep ? cache : passing).set(key, row);
  });
  return kept;
}
// Room for new answers: the oldest ones go first, never one a line of the text still has.
function slTrim(cache, lines, arch, max) {
  const keep = new Set(lines.map(l => arch + '\u0000' + l));
  for (const k of cache.keys()) {
    if (cache.size <= max) break;
    if (!keep.has(k)) cache.delete(k);
  }
}
// One mark per line: ok, bad (the assembler refuses it), warn (only nvdisasm could vouch for its bits), wait
// (not checked yet, or past a cap) or '' (blank). `tip` is the assembler's own words.
function slMark(row, cut) {
  if (!row) return { mark: 'wait', tip: cut ? cut.error : 'not checked yet' };
  if (row.blank) return { mark: '', tip: '' };
  if (row.ok) return { mark: 'ok', tip: slSays(row) };
  return { mark: row.kind === 'unchecked' ? 'warn' : 'bad', tip: row.error || 'refused' };
}
function slWord(row) {
  return String(row.ic_hex || '').replace(/^0x/, '').padStart(32, '0');
}
// An assembled line's form and word. A branch's word is the one at address 0, and the outputs place it.
function slSays(row) {
  return `${row.vk}   ${slWord(row)}` + (row.branch ? '   at address 0' : '');
}
// What a download needs: every line answered and assembled, at least one instruction. `why` names the first
// line that stands in the way, and `at` is its index.
function slOutput(rows) {
  const words = [];
  for (let i = 0; i < rows.length; i++) {
    const r = rows[i];
    if (r && r.blank) continue;
    if (!r) return { ok: false, at: i, why: `Line ${i + 1} is not checked yet` };
    if (!r.ok) return { ok: false, at: i, why: `Line ${i + 1} does not assemble` };
    words.push(slWord(r));
  }
  return words.length ? { ok: true, words } : { ok: false, why: 'There is no instruction yet' };
}
// The words as the GPU holds them: 16 bytes each, least significant byte first.
function slBytes(words) {
  const out = new Uint8Array(words.length * 16);
  words.forEach((w, j) => {
    for (let b = 0; b < 16; b++) out[j * 16 + b] = parseInt(w.slice(30 - 2 * b, 32 - 2 * b), 16);
  });
  return out;
}
function slSummary(rows) {
  const n = { ok: 0, bad: 0, warn: 0, wait: 0 };
  for (const r of rows) { const m = slMark(r, null).mark; if (m) n[m]++; }
  const parts = [`${n.ok} assemble`];
  if (n.bad) parts.push(`${n.bad} refused`);
  if (n.warn) parts.push(`${n.warn} need nvdisasm`);
  if (n.wait) parts.push(`${n.wait} not checked`);
  return parts.join(' · ');
}
// A reply that answers no line: the server's own words, the size cap named when the reply is a 413.
function slRequestError(status, j, limits) {
  if (status === 413) return `The text is over the ${limits && limits.bytes ? Math.round(limits.bytes / 1024) + ' KB' : 'size'} one check takes, so nothing was checked.`;
  return (j && j.error) || `The assembler answered ${status}.`;
}
// A line's indentation, its instruction and its // comment. nvdisasm's /*address*/ and /* hex */ are no part
// of the instruction.
function slParts(line) {
  const raw = String(line == null ? '' : line), s = raw.replace(/\/\*.*?\*\//g, '');
  const note = s.match(/\s*\/\/.*$/);
  return { indent: raw.match(/^\s*/)[0], instr: (note ? s.slice(0, note.index) : s).trim(), note: note ? note[0] : '' };
}
// Apply to line: the atlas's line in place of the instruction, keeping the indentation, a closing ; and the //
// comment; the address and hex comments go, since they describe the old bytes.
function slApplied(oldLine, line) {
  const old = slParts(oldLine), now = line.trim();
  const semi = /;$/.test(old.instr) && !/;$/.test(now) ? ' ;' : '';
  return old.indent + now + semi + old.note;
}

// ---- the panel ----

let panel = null;

function bindSassLines() {
  const btn = document.getElementById('btnSassLines'), dock = document.getElementById('sassLines');
  if (!btn || !dock) return;
  const text = dock.querySelector('.sl-text'), gutter = dock.querySelector('.sl-gutter');
  const status = dock.querySelector('.sl-status'), msg = dock.querySelector('.sl-msg');
  const outBtns = [...dock.querySelectorAll('[data-out]')];
  const example = dock.querySelector('#slExample');
  const p = panel = { rows: [], cut: null, limits: SL_LIMITS, error: '', cubinRefused: '', cache: new Map(),
    passing: new Map(), busy: false, again: false, busyTries: 0, timer: null, edited: 0, follow: null, link: null, linkSeq: 0 };
  text.value = lsGet(TEXT_KEY) || '';

  const arch = () => state.arch || state.archPrimary;
  const view = document.getElementById('view-browse');
  const setDock = side => {
    side = side === 'bottom' ? 'bottom' : 'right';
    lsSet(DOCK_KEY, side);
    view.classList.toggle('sl-right', !dock.hidden && side === 'right');
    view.classList.toggle('sl-bottom', !dock.hidden && side === 'bottom');
    dock.querySelectorAll('[data-dock]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.dock === side)));
    dock.querySelector('.sl-grip').setAttribute('aria-orientation', side === 'right' ? 'vertical' : 'horizontal');
  };
  // A press opens the atlas beside the panel; a page that starts with the panel open stays on its view.
  const setOpen = (on, pressed) => {
    if (on && state.referenceOnly && !state.localAssembly) return;
    dock.hidden = !on;
    btn.setAttribute('aria-pressed', String(on));
    lsSet(OPEN_KEY, on ? '1' : '0');
    setDock(lsGet(DOCK_KEY));
    if (on) {
      if (pressed) { showAtlasForPanel(); text.focus(); }
      paint();
      soon();
    } else unlink();
  };
  const unlink = () => {
    lifecycle.cancelTimeout(p.follow);
    p.link = null;
    if (!atlasCtl) return;
    atlasCtl.setHostActs(null);
    atlasCtl.onEmbedState = atlasCtl.onEmbedEdit = atlasCtl.onEmbedAct = null;
  };
  const paint = () => {
    const lines = slLines(text.value), a = arch();
    const rows = p.rows = lines.map((l, i) => (!l.trim() ? { blank: true } : i >= p.limits.lines ? null
      : p.cache.get(a + '\u0000' + l) || p.passing.get(a + '\u0000' + l) || null));
    const marks = document.createDocumentFragment();     // appended one by one: a spread of 200,000 throws
    rows.forEach((r, i) => {
      const m = slMark(r, p.cut);
      const d = document.createElement('div');
      d.className = 'sl-g' + (m.mark ? ' sl-' + m.mark : '');
      d.textContent = String(i + 1);
      if (m.tip) d.title = m.tip;
      d.dataset.line = String(i);
      marks.append(d);
    });
    gutter.replaceChildren(marks);
    gutter.scrollTop = text.scrollTop;
    const head = lines.some(l => l.trim()) ? slSummary(rows) : '';
    status.textContent = [head, p.cut ? p.cut.error : '', p.error].filter(Boolean).join(' · ');
    status.classList.toggle('sl-error', !!p.error);
    const i = slLineAt(text.value, text.selectionStart), r = rows[i];
    msg.textContent = !r || r.blank ? '' : r.ok ? slSays(r) : r.error;
    msg.className = 'sl-msg' + (r && !r.blank ? (r.ok ? ' sl-ok' : r.kind === 'unchecked' ? ' sl-warn' : ' sl-bad') : '');
    const out = slOutput(rows);
    const canAssemble = !state.referenceOnly || state.localAssembly;
    const hasText = !!text.value.trim();
    if (example) example.hidden = !canAssemble || hasText;
    for (const b of outBtns) {
      if (b.dataset.out === 'decode') b.hidden = !canAssemble || !hasText;
      const cubinless = b.dataset.out === 'cubin' && p.cubinRefused;
      b.disabled = !out.ok;
      b.title = !out.ok ? out.why : cubinless ? p.cubinRefused : b.dataset.tip;
    }
  };
  // One request at a time per page; an edit meanwhile asks again when it lands.
  async function check() {
    lifecycle.cancelTimeout(p.timer);
    if (dock.hidden) return;
    if (p.busy) { p.again = true; return; }
    const a = arch(), lines = slLines(text.value), sent = slRequestLines(lines, a, p.cache, p.limits);
    if (!sent.some(Boolean)) { p.cut = slCapCut(lines, p.limits); p.error = ''; paint(); return; }
    p.busy = true;
    let res, kept = 0;
    try { res = await postAssembleLines({ arch: a, lines: sent }); } finally { p.busy = false; }
    if (!lifecycle.alive) return;
    if (res.j && res.j.limits) p.limits = res.j.limits;
    if (res.ok) {
      p.passing.clear();
      kept = slMergeRows(lines, sent, res.j.rows, a, p.cache, p.passing);
      slTrim(p.cache, lines, a, CACHE_MAX);
      p.cut = res.j.cut || slCapCut(lines, p.limits);
      p.error = '';
    } else p.error = slRequestError(res.status, res.j, p.limits);
    paint();
    // A request cut short by its time budget goes on from where it stopped (the answered lines cost nothing),
    // while it keeps answers; a busy assembler is asked a few times more, then again at the next edit.
    p.busyTries = !res.ok && res.status === 503 ? p.busyTries + 1 : 0;
    const busy = p.busyTries > 0 && p.busyTries <= BUSY_TRIES;
    // An edit made meanwhile still waits out the rest of its idle.
    if (p.again || busy || (res.ok && kept && p.cut && p.cut.code === 'budget')) {
      lifecycle.cancelTimeout(p.timer);        // an edit's own timer, set meanwhile: this one takes its place
      p.timer = lifecycle.timeout(check, p.again ? Math.max(0, p.edited + idle() - performance.now()) : RETRY_MS);
      p.again = false;
    }
  }
  // How long the panel waits after the last edit before it asks the server: 1 s on a shared viewer, and
  // also before /api/archs has said which kind of viewer this is, because state.shared is unset until then.
  const quiet = () => state.shared !== false;
  const idle = () => (quiet() ? SHARED_CHECK_MS : CHECK_MS);
  const soon = () => {
    p.edited = performance.now();      // the page's own clock, which a step of the system clock does not move
    lifecycle.cancelTimeout(p.timer);
    p.timer = lifecycle.timeout(check, idle());
  };

  // ---- the atlas link ----
  const lineNow = () => slLineAt(text.value, text.selectionStart);
  // The atlas's openLine asks the server too, so on a shared viewer it waits for the same 1 s.
  function follow() {
    lifecycle.cancelTimeout(p.follow);
    const hash = location.hash;
    p.follow = lifecycle.timeout(() => {
      if (location.hash === hash) openLine(lineNow());
    }, quiet() ? SHARED_CHECK_MS : FOLLOW_MS);
  }
  function openLine(i) {
    if (dock.hidden || state.view !== 'browse') return;
    const line = slLines(text.value)[i], instr = slParts(line).instr;
    if (!instr || (p.rows[i] && p.rows[i].blank)) return;
    if (p.link && p.link.line === i && p.link.text === line && p.link.arch === arch()) return;
    const atlas = showAtlasForPanel();
    if (!atlas) return;
    const link = p.link = { id: 'sl-' + (++p.linkSeq), line: i, text: line, arch: arch(), state: null };
    atlas.onEmbedState = st => atlasState(link, st);
    atlas.onEmbedEdit = st => atlasState(link, st);
    atlas.onEmbedAct = a => atlasAct(link, a);
    atlas.setHostActs(hostActsOf({ acts: [applyAct(link)] }));
    const current = () => p.link === link && atlasShown() && !dock.hidden && arch() === link.arch
      && lineNow() === i && slLines(text.value)[i] === line;
    atlas.openLine(instr, { arch: link.arch, context: 'listing', base: { id: link.id, text: line },
      typed: true, current, offline: true })
      .catch(() => { /* the atlas's banner says why */ })
      .finally(() => { if (p.link === link && !current()) p.link = null; });
  }
  function applyAct(link) {
    const st = link.state, cur = slLines(text.value)[link.line];
    const on = !!(st && st.line && st.arch === link.arch && st.ready !== false && cur != null
      && !sameLine(st.line, slParts(cur).instr));
    const title = on ? `Write ${st.line} into line ${link.line + 1}`
      : st && st.ready === false ? (st.check && st.check.why) || 'The line in the atlas is not finished'
        : 'Change the instruction here first';
    return { act: 'apply', label: `Apply to line ${link.line + 1}`, on, primary: true, title };
  }
  function atlasState(link, st) {
    if (p.link !== link) return;
    link.state = st;
    if (atlasCtl) atlasCtl.setHostActs(hostActsOf({ acts: [applyAct(link)] }));
  }
  function atlasAct(link, a) {
    if (p.link !== link || a.act !== 'apply' || a.open) return;
    const st = link.state, cur = slLines(text.value)[link.line];
    if (!st || !st.line || cur !== link.text) {
      p.error = `Line ${link.line + 1} changed since the atlas opened it: put the cursor on it again.`;
      paint();
      return;
    }
    // As an edit of the reader's, so Undo takes it back and the cursor stays on the line.
    const start = slLineStart(text.value, link.line), next = slApplied(cur, st.line);
    text.focus();
    text.setSelectionRange(start, start + cur.length);
    if (!document.execCommand('insertText', false, next)) text.setRangeText(next, start, start + cur.length, 'end');
    lsSet(TEXT_KEY, text.value);
    p.error = '';
    p.link = null;
    openLine(link.line);
    paint();
    soon();
  }

  // ---- the grip: a drag or an arrow key sizes the dock, a double click or Home gives back the default ----
  const grip = dock.querySelector('.sl-grip');
  const sideNow = () => (view.classList.contains('sl-bottom') ? 'bottom' : 'right');
  const drawn = side => { const box = dock.getBoundingClientRect(); return side === 'right' ? box.width : box.height; };
  const kept = side => { const px = Number(lsGet(SIZE[side].key)); return px > 0 ? px : null; };
  // A size of null gives back the default; any number goes to the clamp, so a drag past the edge stops there.
  const setSize = (side, px) => {
    if (px == null) view.style.removeProperty(SIZE[side].css);
    else view.style.setProperty(SIZE[side].css, Math.max(0, Math.round(px)) + 'px');
  };
  // The size kept is the one the clamp drew, so a drag past a limit keeps the limit.
  const keep = side => { const px = drawn(side); setSize(side, px); lsSet(SIZE[side].key, String(Math.round(px))); };
  const reset = () => { const side = sideNow(); setSize(side, null); lsRemove(SIZE[side].key); };
  for (const side in SIZE) setSize(side, kept(side));
  let drag = null;
  // The dock a drag began on is closed, moved to the other side, or on a phone, which hides the grip.
  const gone = side => dock.hidden || sideNow() !== side || !grip.offsetWidth;
  // A click keeps nothing, and a drag whose dock went under it goes back to the size that side kept.
  const dragEnd = () => {
    if (!drag) return;
    const { side, moved } = drag;
    drag = null;
    grip.classList.remove('sl-dragging');
    if (gone(side)) setSize(side, kept(side));
    else if (moved) keep(side);
  };
  lifecycle.listen(grip, 'pointerdown', e => {
    if (e.button !== 0) return;
    e.preventDefault();
    const side = sideNow();
    drag = { side, x: e.clientX, y: e.clientY, size: drawn(side), moved: false };
    grip.setPointerCapture(e.pointerId);
    grip.classList.add('sl-dragging');
  });
  lifecycle.listen(grip, 'pointermove', e => {
    if (!drag) return;
    if (gone(drag.side)) return dragEnd();
    const by = drag.side === 'right' ? drag.x - e.clientX : drag.y - e.clientY;
    if (Math.abs(by) >= 3) drag.moved = true;      // a click that drifts a pixel or two is still a click
    if (drag.moved) setSize(drag.side, drag.size + by);
  });
  lifecycle.listen(grip, 'pointerup', dragEnd);
  lifecycle.listen(grip, 'lostpointercapture', dragEnd);
  lifecycle.listen(grip, 'dblclick', reset);
  // From the keyboard: the arrow keys move the grip 16px, as a drag would, and Home gives back the default.
  lifecycle.listen(grip, 'keydown', e => {
    if (e.altKey || e.ctrlKey || e.metaKey) return;      // the browser's own shortcuts, such as Alt+Left for Back
    const side = sideNow(), toward = side === 'right' ? { ArrowLeft: 1, ArrowRight: -1 } : { ArrowUp: 1, ArrowDown: -1 };
    if (e.key === 'Home') reset();
    else if (toward[e.key]) { setSize(side, drawn(side) + 16 * toward[e.key]); keep(side); }
    else return;
    e.preventDefault();
  });

  // Opened from elsewhere (openSassChecker): beside the atlas, with `line`, when given, as the text's last line
  // and the cursor on it, so the atlas follows it.
  const openWith = line => {
    if (state.referenceOnly && !state.localAssembly) return;
    setOpen(true, true);                  // open and focus first: the insert below edits the focused text box
    if (!line) return;
    const kept = text.value.replace(/\s+$/, '');
    if (slLines(kept).pop() !== line) {
      // As an edit of the reader's, so Undo takes it back, as the atlas's Apply does (atlasAct).
      const add = (kept ? '\n' : '') + line;
      text.setSelectionRange(kept.length, text.value.length);
      if (!document.execCommand('insertText', false, add)) text.setRangeText(add, kept.length, text.value.length, 'end');
      lsSet(TEXT_KEY, text.value);
      p.busyTries = 0;
      soon();
    }
    const end = text.value.replace(/\s+$/, '').length;     // the end of the line, past any blank lines after it
    text.setSelectionRange(end, end);
    paint();
    follow();
  };

  lifecycle.listen(btn, 'click', () => withSchema(() => setOpen(dock.hidden, true)));
  if (example) lifecycle.listen(example, 'click', () => openWith('FFMA R0, R1, R2, R3;'));
  // The Decode view's pointer: encoding is this panel's.
  const toChecker = document.getElementById('disToChecker');
  if (toChecker) lifecycle.listen(toChecker, 'click', () => openWith(''));
  lifecycle.listen(dock.querySelector('.sl-close'), 'click', () => setOpen(false));
  dock.querySelectorAll('[data-dock]').forEach(b => lifecycle.listen(b, 'click', () => setDock(b.dataset.dock)));
  lifecycle.listen(text, 'input', () => { lsSet(TEXT_KEY, text.value); p.busyTries = 0; paint(); soon(); follow(); });
  for (const ev of ['keyup', 'mouseup', 'focus']) lifecycle.listen(text, ev, () => { paint(); follow(); });
  lifecycle.listen(text, 'scroll', () => { gutter.scrollTop = text.scrollTop; });
  lifecycle.listen(gutter, 'click', e => {
    const g = e.target.closest('.sl-g');
    if (!g) return;
    const at = slLineStart(text.value, Number(g.dataset.line));
    text.focus();
    text.setSelectionRange(at, at);
    paint();
    follow();
  });
  outBtns.forEach(b => { b.dataset.tip = b.title; lifecycle.listen(b, 'click', () => output(b.dataset.out)); });
  // The outputs come from one request of the whole text with `place`: each line assembled at its own address,
  // since a branch's word depends on where it lands, while the marks read every line at address 0.
  async function placed(kind) {
    const lines = slLines(text.value), a = arch(), cap = slCapCut(lines, p.limits);
    if (cap) return { why: `An output needs every line, and ${cap.error}` };
    const res = await postAssembleLines({ arch: a, lines: slRequestLines(lines, a, new Map(), p.limits),
      place: true, cubin: kind === 'cubin' });
    if (!res.ok) return { why: slRequestError(res.status, res.j, p.limits) };
    if (res.j.cut) return { why: `An output needs every line, and ${res.j.cut.error}` };
    const out = slOutput(res.j.rows), bad = out.ok ? null : res.j.rows[out.at];
    if (!out.ok) return { why: bad && bad.error ? `${out.why} at its address: ${bad.error}` : out.why };
    return { words: out.words, j: res.j };
  }
  async function output(kind) {
    if (!slOutput(p.rows).ok) return;
    const a = arch(), submitted = text.value, got = placed(kind);
    let done = null;
    try {
      if (kind === 'hex') {
        // The words reach the clipboard as a promise, so the press still counts when the request lands.
        const textOf = got.then(g => { if (!g.words) throw new Error(g.why); return g.words.join('\n') + '\n'; });
        if (window.ClipboardItem && navigator.clipboard.write) {
          await navigator.clipboard.write([new ClipboardItem({ 'text/plain': textOf.then(t => new Blob([t], { type: 'text/plain' })) })]);
        } else await navigator.clipboard.writeText(await textOf);
        done = 'Copied.';
      }
    } catch (_) { /* named below: the server's reason, else the clipboard's */ }
    const g = await got;
    if (!lifecycle.alive || arch() !== a) return;       // the SM changed meanwhile: the reply is the old one's
    if (kind === 'decode' && (dock.hidden || state.view !== 'browse' || submitted !== text.value)) return;
    p.error = g.why || (kind === 'hex' && !done ? 'The browser refused the clipboard.' : '');
    if (g.words && kind === 'decode') {
      // A round trip should leave the reader's saved paste and clipboard alone.
      document.getElementById('disInput').value = g.words.join('\n');
      switchView('disasm');
      pushNav();
      runHexDecoder();
    }
    if (g.words && kind === 'bin') save(new Blob([slBytes(g.words)]), `sass_lines_${a}.bin`);
    if (kind === 'cubin') {
      p.cubinRefused = (g.j && g.j.cubin_refused) || '';
      if (g.j && g.j.cubin_b64) save(new Blob([Uint8Array.from(atob(g.j.cubin_b64), c => c.charCodeAt(0))]), `sass_lines_${a}.cubin`);
    }
    paint();
    if (done && !p.error) status.textContent = done;
  }
  function save(blob, name) {
    const url = URL.createObjectURL(blob), link = document.createElement('a');
    link.href = url;
    link.download = name;
    link.click();
    lifecycle.timeout(() => URL.revokeObjectURL(url), 1000);
  }
  setOpen(lsGet(OPEN_KEY) === '1', false);
  p.paint = paint;
  p.check = check;
  p.unlink = unlink;
  p.open = openWith;
}

// The lab's ⇄ Assemble SASS: the SASS Checker does the encoding, so its decode becomes the checker's last line.
// A page with no panel does nothing.
function openSassChecker(line) {
  if (panel) panel.open(line);
}

// The SM changed: every answer belongs to the old one.
function sassLinesArchChanged() {
  if (!panel) return;
  panel.unlink();
  panel.cubinRefused = '';
  panel.paint();
  panel.check();
}

export { bindSassLines, openSassChecker, sassLinesArchChanged };
