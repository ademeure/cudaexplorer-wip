// Corpus search results: kernel rows, examples, facets and the landing page.
import { archManifestFirst, escapeHtml, lifecycle, lsSet, offSentence, state } from './core.js';
import { opDrawerOpen, reapplyHash } from './nav.js';
import { hoverLatch } from './cutile.js';
import { displayArch, noteDegradedSearch } from './arch.js';
import { CORPUS_STALL_SELECTS, atlasPinsForHead, buildAtlasHash, buildSearchHash, compileSearchRegex, corpusPersistHash,
  corpusScopeArch, corpusStallValues, corpusState, ctrlCellHtml, cubinSource, escapeRegex, exactHeadOfQuery,
  exactHeadPattern, fnShort, focusKernelSassAddr, headFacetRows, kernelBodyEl, kernelBodyId, kernelCardEl,
  kernelKey, markedSlice, mnemonicOfQuery, mnemonicPattern, openKernelInSearch, opsFacetRows,
  queryLeadMnemonic, searchMatchRanges, sourceFacetRows, splitSassLine, syncCorpusFilterSummary } from './corpus.js';
import { decodeControl, mountKernelBody } from './kernel.js';
import { enterVizFullscreen, renderSearchPager, vizFsState } from './ptx.js';

function runCorpusSearch(newOffset) {
  const inp = document.getElementById('corpusSearch');
  const q = (inp ? inp.value : '').trim();
  const inpB = document.getElementById('corpusSearchB');
  // Emptying the first pattern ends a pair search: the hash carries no q2: without q:, so a leftover B
  // would silently turn the next search into a pair search. A pattern typed since stays.
  if (inpB && !q && corpusState.query && inpB.value.trim() && inpB.value.trim() === corpusState.queryB)
    inpB.value = '';
  syncCorpusFilterSummary();
  const ptxSel = document.getElementById('corpusPtxFilter');
  const srcSel = document.getElementById('corpusSrcFilter');
  const depSel = document.getElementById('corpusDepFilter');
  // A shared studio keeps the Followed-by search off, so a B pattern a later deep link put in the hidden
  // box is never sent (app/arch.js showSharedSearch).
  const qB = state.shared ? '' : (inpB ? inpB.value : '').trim();
  const ptx = (ptxSel && ptxSel.value) || 'either';
  // A stale value without a source index is ignored.
  const src = (corpusState.hasSrcIndex && srcSel && srcSel.value) || 'either';
  // It tests the next instruction only, so it needs B, as do the stall bounds.
  const dep = (depSel && depSel.value) || 'either';
  const stallVals = corpusStallValues();
  const stall = qB ? stallVals.join(',') : 'any,any,any,any';
  const requestArch = corpusScopeArch();
  const fileInp = document.getElementById('corpusFileFilter');
  const dirInp = document.getElementById('corpusDirFilter');
  const fileRe = (requestArch && fileInp ? fileInp.value : '').trim();
  const dirRe = (requestArch && dirInp ? dirInp.value : '').trim();
  const statusEl = document.getElementById('searchStatus');
  const resultsEl = document.getElementById('searchResults');
  const pagerEl = document.getElementById('searchPager');
  const chipsEl = document.getElementById('searchArchChips');
  // New search shows while a search is on screen; the landing, where it leads, hides it (renderCorpusLanding)
  const fresh = document.getElementById('corpusNewSearch');
  if (fresh) fresh.hidden = false;
  if (!q && !(fileRe || dirRe)) {
    lifecycle.advance('corpus');
    corpusState.query = '';
    corpusState.fileRe = corpusState.dirRe = '';
    corpusState.lastResp = null;
    corpusPersistHash();
    clearCorpusHot();
    resultsEl?.classList.remove('skr-busy');
    if (statusEl) statusEl.textContent = '';
    renderCorpusLanding('Enter a regex above to search every SASS instruction in the corpus (or a file/source name filter to list kernels by name).');
    if (pagerEl) pagerEl.innerHTML = '';
    if (chipsEl) chipsEl.innerHTML = '';
    return;
  }
  // Any parameter change resets pagination and expansion.
  if (q !== corpusState.query || qB !== corpusState.queryB ||
      ptx !== corpusState.ptx || src !== corpusState.src ||
      dep !== corpusState.dep || stall !== corpusState.stall ||
      requestArch !== corpusState.arch ||
      fileRe !== corpusState.fileRe || dirRe !== corpusState.dirRe) {
    corpusState.offset = 0;
    corpusState.arch = requestArch;
    corpusState.expanded.clear();
  }
  if (typeof newOffset === 'number') corpusState.offset = newOffset;
  corpusState.query = q;
  corpusState.queryB = qB;
  corpusState.ptx = ptx;
  corpusState.src = src;
  corpusState.dep = dep;
  corpusState.stall = stall;
  corpusState.fileRe = fileRe;
  corpusState.dirRe = dirRe;
  corpusPersistHash();
  lsSet('corpusSearch.q', q);
  if (statusEl) statusEl.innerHTML = '<span class="search-pending">searching…</span>';
  // The old results fade while this one runs (CSS delays it, so a quick answer never flickers).
  resultsEl?.classList.add('skr-busy');
  const seq = lifecycle.advance('corpus');
  const params = new URLSearchParams({
    q, limit: String(corpusState.limit), offset: String(corpusState.offset),
    examples: '3', facets: '1',
  });
  if (corpusState.nocase) params.set('nocase', '1');
  if (requestArch) params.set('arch', requestArch);
  if (fileRe) params.set('file', fileRe);
  if (dirRe) params.set('dir', dirRe);
  if (!corpusState.showCtrl) params.set('ctrl', '0');
  // The server ignores context under a 2nd criterion.
  if (corpusState.exCtx && q && !qB) params.set('context', '1');
  if (qB) { params.set('q2', qB); }
  if (qB && dep && dep !== 'either') params.set('dep', dep);
  if (qB) CORPUS_STALL_SELECTS.forEach(([, key], i) => { if (stallVals[i] !== 'any') params.set(key, stallVals[i]); });
  if (ptx && ptx !== 'either') params.set('ptx', ptx);
  if (src && src !== 'either') params.set('src', src);
  const t0 = performance.now();
  // A search index that is starting answers at once: the old results stay faded under its sentence, and the
  // same request goes again until the answer comes, unless a newer search took over.
  const ask = tries => lifecycle.fetch('/api/search?' + params.toString()) .then(lifecycle.guard(r => r.json())) .then(lifecycle.guard(d => {
      if (seq !== lifecycle.version('corpus')) return;
      const again = searchStartingRetryMs(d, tries);
      if (again != null) {
        if (statusEl) statusEl.innerHTML = searchRefusalHtml(d);
        lifecycle.timeout(() => { if (seq === lifecycle.version('corpus')) ask(tries + 1); }, again);
        return;
      }
      corpusState.lastResp = d;
      resultsEl?.classList.remove('skr-busy');
      renderCorpusResults(d, performance.now() - t0);
    })).catch(lifecycle.guard(err => {
      if (seq !== lifecycle.version('corpus')) return;
      resultsEl?.classList.remove('skr-busy');
      if (statusEl) statusEl.innerHTML =
        `<span class="search-err">request failed: ${escapeHtml(String(err))}</span>`;
    }));
  ask(0);
}

// A shared studio stops the corpus-index helpers nobody has used for a while, and a search that needs one
// answers {ok: false, starting: true, error: <sentence>} at once while it starts again (server/corpus.py). The
// page asks again after this many ms: every second for the first 20 asks, about 20 s, which a start fits in
// (sm_120a's took 10.7 s on the shared server under load, all eight members' 18.3 s), so the results show within a second of
// coming; then 1 s more each time up to 5 s. Any other reply gives null.
function searchStartingRetryMs(d, tries) {
  if (!d || d.ok !== false || d.starting !== true) return null;
  return tries < 20 ? 1000 : Math.min(1000 * (tries - 18), 5000);
}

// The status line of a search that brought no results. A shared studio's Followed-by search is off and its
// search index may be starting (searchStartingRetryMs); neither is a failure, so each shows its sentence as
// plain text. Any other reply shows as an error.
function searchRefusalHtml(d) {
  if (offSentence(d)) return `<span>${escapeHtml(offSentence(d))}</span>`;
  if (searchStartingRetryMs(d, 0) != null && typeof d.error === 'string')
    return `<span class="search-pending">${escapeHtml(d.error)}</span>`;
  return `<span class="search-err">✗ ${escapeHtml((d && (d.error || d.hint)) || 'search failed')}</span>`;
}

function emptyCorpusHtml(search) {
  const filtered = search.dirRe || search.fileRe || search.queryB ||
    search.ptx !== 'either' || search.src !== 'either';
  let hint = 'Try a shorter pattern, such as FFMA.';
  if (filtered) {
    hint = (search.query ? 'Try the same pattern without filters.' : 'Try a shorter file or directory name.')
      + ' <button type="button" class="btn-secondary search-reset">Clear filters</button>';
  } else if (!search.nocase) {
    hint = 'Turn on “ignore case” or try a shorter pattern.';
  } else if (search.scope === 'selected') {
    hint = 'Try a shorter pattern or select All SMs to search every architecture.';
  }
  return '<div class="search-empty">No kernels matched. ' + hint + '</div>';
}

function renderCorpusResults(d, clientMs) {
  // A chip hovered over the old results lit what is gone.
  clearCorpusHot();
  const statusEl = document.getElementById('searchStatus');
  const resultsEl = document.getElementById('searchResults');
  const pagerEl = document.getElementById('searchPager');
  const chipsEl = document.getElementById('searchArchChips');
  if (!d || !d.ok) {
    if (d && d.degraded) noteDegradedSearch();
    if (statusEl) statusEl.innerHTML = searchRefusalHtml(d);
    if (resultsEl) resultsEl.innerHTML = '';
    if (pagerEl) pagerEl.innerHTML = '';
    if (chipsEl) chipsEl.innerHTML = '';
    return;
  }
  // A page past the end (a stale or hand-typed qo:) shows the first page, not "No kernels matched".
  if (Array.isArray(d.results) && !d.results.length && d.offset > 0 && d.total_kernels > 0) {
    runCorpusSearch(0);
    return;
  }
  // Proximity counts A->B pairs and reports its own scan cap.
  const prox = !!d.proximity;
  corpusState.nameOnly = !!d.name_only;
  const trunc = d.truncated ? (prox
        ? ' <span class="search-trunc" title="Only the densest candidate kernels were scanned by position (under a stall bound, only those whose control words were read in time). Narrow A/B or add an arch filter for exact totals.">(scan capped)</span>'
        : ' <span class="search-trunc" title="The server capped the match set. Refine the regex for exact totals.">(capped)</span>') : '';
  const ptxNote = (d.ptx && d.ptx !== 'either')
    ? ` · <span class="search-ptxnote">${d.ptx === 'with' ? 'with PTX' : 'without PTX'}</span>` : '';
  const srcNote = (d.src && d.src !== 'either')
    ? ` · <span class="search-ptxnote">${d.src === 'with' ? 'with source' : 'without source'}</span>` : '';
  const depNote = (prox && d.dep && d.dep !== 'either')
    ? ` · <span class="search-ptxnote" title="Only A→B pairs where B ${d.dep === 'with' ? 'reads a register A writes (read-after-write)' : 'reads no register A writes'}">${d.dep === 'with' ? 'dependent' : 'independent'} only</span>`
    : '';
  // {a: [min, max], b: [min, max]}, null = unbounded; stall_skipped = kernels left unjudged.
  const stallSide = (tag, b) => {
    if (!Array.isArray(b) || (b[0] == null && b[1] == null)) return '';
    const [lo, hi] = b;
    const rng = (lo != null && hi != null) ? (lo === hi ? `= ${lo}` : `${lo}–${hi}`) : (lo != null ? `≥ ${lo}` : `≤ ${hi}`);
    return `${tag} stall ${rng}`;
  };
  const stallParts = (prox && d.stall) ? [stallSide('A', d.stall.a), stallSide('B', d.stall.b)].filter(Boolean) : [];
  const stallNote = stallParts.length
    ? ` · <span class="search-ptxnote" title="Stall is the control word's 4-bit stall field, in cycles. Only pairs inside these bounds count.">${stallParts.join(', ')}</span>` : '';
  const stallSkip = (prox && d.stall_skipped)
    ? ` <span class="search-trunc" title="Kernels whose control words could not be read from the cubin in time. They are left out of every count; narrow A/B for a complete answer.">(${d.stall_skipped.toLocaleString()} kernel${d.stall_skipped === 1 ? '' : 's'} unread)</span>` : '';
  const nameNote = (d.file || d.dir) ? ` · <span class="search-ptxnote">${
        [d.file && `file ~ ${escapeHtml(d.file)}`,
         d.dir && `source ~ ${escapeHtml(d.dir)}`] .filter(Boolean).join(' · ')}</span>` : '';
  if (statusEl) {
    const countLine = d.name_only ? `<b>${d.total_kernels.toLocaleString()}</b> kernels listed by name` +
        ` <span class="search-prox-meta" title="The name filter alone chose these kernels, biggest first">(no SASS criterion)</span>`
      : prox ? `<b>${d.total_kernels.toLocaleString()}</b> kernels · ` +
          `<b>${d.total_matches.toLocaleString()}</b> A→B pairs${trunc} ` +
          `<span class="search-prox-meta">` +
          `(next-instruction, ${(d.candidates || 0).toLocaleString()} candidates)</span>`
        : `<b>${d.total_kernels.toLocaleString()}</b> kernels · ` +
          `<b>${d.total_matches.toLocaleString()}</b> matching instructions${trunc}`;
    const secs = clientMs >= 1000 ? `${(clientMs / 1000).toFixed(1)} s` : `${Math.round(clientMs)} ms`;
    const timeTip = `${prox ? 'pair scan' : 'index search'} ${d.elapsed_ms} ms on the server` +
      `${d.cached ? ' (a cached answer)' : ''}; ${Math.round(clientMs)} ms end to end, network and drawing included`;
    statusEl.innerHTML =
      countLine + ptxNote + srcNote + depNote + stallNote + stallSkip + nameNote + ` · ` +
      `<span class="search-latency" title="${escapeHtml(timeTip)}">${secs}</span>`;
  }
  if (chipsEl) {
    // The SM tally steers only when the results span SMs.
    const tally = d.arch_tally || {};
    const entries = Object.entries(tally).filter(([a]) => a);
    chipsEl.innerHTML = entries.length > 1 ? '<span class="sf-lbl">SMs</span>' + entries.map(([a, n]) =>
      `<button class="search-arch-chip${a === corpusState.arch ? ' active' : ''}" ` +
      `data-arch="${escapeHtml(a)}" title="search ${escapeHtml(displayArch(a))} alone">${escapeHtml(a)} ` +
      `<span class="chip-n">${n.toLocaleString()}</span></button>`).join('') : '';
  }
  if (resultsEl) {
    // One SM in view: the per-card SM chip repeats the scope, so it steps back.
    const archs = new Set(d.results.map(r => r.arch));
    resultsEl.classList.toggle('skr-one-arch', archs.size <= 1 && !!corpusState.arch);
    if (!d.results.length) {
      resultsEl.innerHTML = emptyCorpusHtml(corpusState);
    } else {
      resultsEl.innerHTML = `<div class="search-facets" id="searchFacets"></div>`
        + d.results.map(renderKernelRow).join('');
      // Kernels expanded before a re-render reopen (the body is lazily refetched).
      d.results.forEach(r => { if (corpusState.expanded.has(kernelKey(r.arch, r.id))) openKernelBody({ id: r.id, arch: r.arch || '' }); });
      renderCorpusFacets(d);
    }
  }
  renderSearchPager(d);
  // Honour a kernel jump-back once; openKernelInSearch synthesises a row if that kernel paged off.
  const focus = corpusState.pendingFocus;
  corpusState.pendingFocus = null;
  if (focus && Number.isFinite(focus.kid)) { openKernelInSearch(focus.kid, focus.addr, focus.arch); }
}

function renderKernelRow(r) {
  const ptxBadge = r.has_ptx ? '<span class="skr-badge skr-badge-ptx" title="PTX available: expanding shows SASS‖PTX">PTX</span>' : '';
  const srcBadge = r.has_src
    ? '<span class="skr-badge skr-badge-src" title="CUDA source available: expanding shows CUDA‖PTX‖SASS">SRC</span>' : '';
  // The row label is the cubin path: which corpus file matters more than the mangled symbol. The function
  // moves to the meta slot, demangled server-side and shortened.
  const cubin = String(r.cubin || r.cubin_base || '');
  const src = cubinSource(cubin);
  const file = cubin.slice(cubin.lastIndexOf('/') + 1).replace(/\.cubin$/, '');
  const fnFull = r.fn_demangled || r.function || '';
  const fnLbl = r.fn_demangled ? fnShort(r.fn_demangled) : demangleShort(r.function);
  const isProx = Array.isArray(r.pairs);
  const exHtml = isProx ? renderPairExamples(r.pairs, r.arch) : renderSingleExamples(r.examples || [], r.arch);
  const n = Number(r.matches) || 0;
  const countTitle = isProx ? 'A→B pairs in this kernel: B is the instruction right after A'
    : (corpusState.nameOnly ? 'Listed by the cubin-name filter; no SASS criterion'
        : 'Matching instructions in this kernel');
  const countLbl = isProx ? `${n.toLocaleString()}<span class="skr-unit"> pair${n === 1 ? '' : 's'}</span>`
    : (corpusState.nameOnly ? 'name' : `${n.toLocaleString()}<span class="skr-unit">×</span>`);
  const share = !isProx && !corpusState.nameOnly && r.n_sass > 0 ? Math.min(1, n / r.n_sass) : null;
  const pct = share == null ? '' : share >= 0.1 ? Math.round(share * 100) + '%' : (share * 100).toFixed(share >= 0.01 ? 1 : 2) + '%';
  const dens = share == null ? '' : `<span class="skr-dens" style="--d:${share.toFixed(4)}" `
    + `title="${pct} of its ${Number(r.n_sass).toLocaleString()} instructions match"></span>`;
  const fsBtn = Number.isFinite(r.id) ? `<button type="button" class="skr-headbtn skr-fullscreen" data-kid="${r.id}" ` +
      `data-arch="${escapeHtml(r.arch || '')}" ` +
      `title="Open in the full-screen visualizer. Esc exits. Key: f">`
      + `<span aria-hidden="true">⤢</span><span class="skr-btn-lbl"> Full screen</span></button>` : '';
  // An encoding the router refuses falls back to X-ray, which explains why.
  const xrBtn = !state.referenceOnly && Number.isFinite(r.id) ? `<button type="button" class="skr-headbtn skr-instr" data-kid="${r.id}" ` +
      `data-arch="${escapeHtml(r.arch || '')}" ` +
      `title="Open the first matching instruction on its instruction page, these exact 128 bits in the bit editor. An unroutable encoding opens in X-ray instead, which explains the refusal. Key: i">`
      + `<span aria-hidden="true">↗</span><span class="skr-btn-lbl"> Instruction</span></button>`
    : '';
  const cols = exampleColumns(isProx ? [] : (r.examples || []));
  const colVars = isProx ? '' : ` style="--skr-pd:${cols.pd};--skr-hd:${cols.hd}"`;
  return `
    <div class="search-kernel" data-kid="${r.id}" data-arch="${escapeHtml(r.arch || '')}" data-src="${escapeHtml(src)}">
      <div class="skr-head" data-kid="${r.id}" data-arch="${escapeHtml(r.arch || '')}" tabindex="0" role="button" aria-expanded="false"
           title="Open the whole kernel here: SASS, PTX and source. Keys: ↑ ↓ move, Enter opens">
        <span class="skr-caret" aria-hidden="true">▶</span>
        <span class="skr-arch">${escapeHtml(r.arch || '?')}</span>
        <span class="skr-matchcount" title="${escapeHtml(countTitle)}">${countLbl}</span>${dens}
        <span class="skr-fn" title="${escapeHtml(cubin)}&#10;${escapeHtml(fnFull)}">${src ? `<span class="skr-src">${escapeHtml(src)}</span>` : ''}<span class="skr-file">${escapeHtml(file)}</span></span>
        ${ptxBadge}
        ${srcBadge}
        <span class="skr-meta" title="${escapeHtml(fnFull)}&#10;${escapeHtml(r.function)}">${Number(r.n_sass).toLocaleString()} inst · ${escapeHtml(fnLbl)}</span>
        <span class="skr-acts">${fsBtn}${xrBtn}</span>
      </div>
      ${exHtml ? `<div class="skr-examples${isProx ? ' skr-examples-prox' : ''}"${colVars}>${exHtml}</div>` : ''}
      ${offSentence(r) ? `<div class="skr-off">${escapeHtml(offSentence(r))}</div>` : ''}
      <div class="skr-body" id="${escapeHtml(kernelBodyId(r.arch, r.id))}"></div>
    </div>`;
}

// The head is capped so one long head cannot push every operand off the card.
function exampleColumns(examples) {
  let pd = 0, hd = 0;
  for (const e of examples || []) {
    const t = splitSassLine(Array.isArray(e) ? e[1] : e);
    if (t.pred) pd = Math.max(pd, t.pred[1] - t.pred[0]);
    hd = Math.max(hd, t.head[1] - t.head[0]);
  }
  return { pd, hd: Math.min(hd, 34) };
}

// With +-1 context the rows are merged windows and `...` separates non-adjacent rows; without context the
// examples are arbitrary matches, so no gaps are drawn.
function renderSingleExamples(examples, arch) {
  const hasCtx = examples.some(e => Array.isArray(e) && e.length === 4);
  const cols = exampleColumns(examples);
  const re = compileSearchRegex(corpusState.query, corpusState.nocase);
  const parts = [];
  let prevAddr = null;
  for (const e of examples) {
    const addr = (Array.isArray(e) && Number.isFinite(e[0])) ? e[0] : null;
    if (hasCtx && prevAddr != null && addr != null && addr !== prevAddr + 16) {
      parts.push('<span class="skr-ex-gap">⋯</span>');
    }
    parts.push(renderSingleExample(e, { arch, re, pd: cols.pd }));
    prevAddr = addr;
  }
  return parts.join('');
}

// [addr, text, ic] (ic null when byte recovery failed), or [addr, text, ic, isMatch] under +-1 context
// (context rows dimmed); older data is a plain string. ◆ opens its head in the atlas, ↗ these very bits.
function renderSingleExample(e, opts) {
  opts = opts || {};
  let addr = null, text = '', ic = null, isMatch = true;
  if (Array.isArray(e)) {
    [addr, text, ic] = e;
    if (e.length === 4) isMatch = !!e[3];
  } else { text = e; }
  text = String(text || '');
  let ctrlHtml = '';
  if (corpusState.showCtrl && Array.isArray(e)) {
    let ctrl = null;
    if (ic) { try { ctrl = decodeControl(BigInt(ic)); } catch (_) { ctrl = null; } }
    ctrlHtml = ctrlCellHtml(ctrl);
  }
  const sp = splitSassLine(text);
  const ranges = isMatch ? searchMatchRanges(text, opts.re) : [];
  const cell = (span, cls) => `<span class="${cls}">${span ? markedSlice(text, ranges, span[0], span[1]) : ''}</span>`;
  const pd = opts.pd ? cell(sp.pred, 'skr-ex-pd') + ' ' : '';
  const code = pd + cell(sp.head, 'skr-ex-hd') + (sp.ops[1] > sp.ops[0] ? ' ' + cell(sp.ops, 'skr-ex-ops') : '');
  const acts = lineActionsHtml(text, sp.headText, ic, opts.arch || '');
  const addrAttr = Number.isFinite(addr) ? ` data-addr="${addr}"` : '';
  const wrapCls = 'skr-ex-wrap' + (isMatch ? '' : ' skr-ex-ctx');
  return `<div class="${wrapCls}"${addrAttr} data-head="${escapeHtml(sp.headText)}" data-mn="${escapeHtml(sp.mn)}">`
    + `${ctrlHtml}<code class="skr-ex">${code}</code>${acts}</div>`;
}

// ◆ the head in the atlas, ↗ its own 128 bits on their instruction page, ⌕ the corpus for the same instruction.
function lineActionsHtml(text, head, ic, arch) {
  const hasIc = typeof ic === 'string' && /^(0x)?[0-9a-f]{1,32}$/i.test(ic);
  return `<span class="skr-ex-acts">`
    + (head ? `<button type="button" class="skr-ex-btn skr-ex-atlas" data-head="${escapeHtml(head)}" data-arch="${escapeHtml(arch)}" `
      + `title="${escapeHtml(head)} in the Instruction Atlas, this combination picked">◆</button>` : '')
    + (hasIc && !state.referenceOnly ? `<button type="button" class="skr-ex-btn skr-ex-instr" data-ic="${escapeHtml(ic)}" data-arch="${escapeHtml(arch)}" `
      + `title="These exact 128 bits on their instruction page">↗</button>` : '')
    + `<button class="sass-search-btn" data-sass="${escapeHtml(text)}" `
    + `title="Search the corpus for this instruction, on any registers">⌕</button></span>`;
}

// Each pair is [a_addr, a_text, b_addr, b_text, a_ic?, b_ic?, dep?]; `dep` is the server's RAW verdict.
function renderPairExamples(pairs, arch) {
  const reA = compileSearchRegex(corpusState.query, corpusState.nocase);
  const reB = compileSearchRegex(corpusState.queryB, corpusState.nocase);
  return (pairs || []).map(p => {
    const [aAddr, aText, bAddr, bText, aIc, bIc, dep] = p;
    // Best-effort gap; the addresses are authoritative.
    const gap = (Number.isFinite(aAddr) && Number.isFinite(bAddr) && bAddr > aAddr) ? Math.max(1, Math.round((bAddr - aAddr) / 16)) : null;
    const gapTitle = gap != null ? `B is ${gap} instruction${gap === 1 ? '' : 's'} after A` : 'B is the instruction immediately after A';
    const gapTag = gap != null ? `+${gap}` : '→';
    // dep is tri-state: true (RAW), false, or undefined when the server did not tag it.
    const depBadge = (dep === true)
      ? `<span class="skr-pair-dep skr-pair-dep-yes" title="B reads a register A writes: a read-after-write dependency, so B waits for A's result">dep</span>`
      : (dep === false)
        ? `<span class="skr-pair-dep skr-pair-dep-no" title="B reads no register A writes: no data dependency, so their nearness is not latency-bound">indep</span>`
        : '';
    return `<div class="skr-pair" data-dep="${dep === true ? 'yes' : dep === false ? 'no' : ''}">` +
      depBadge +
      pairSideRow('A', aText, aIc, reA, 'skr-ex-a', gapTag,
                  gapTitle, aAddr, arch) +
      pairSideRow('B', bText, bIc, reB, 'skr-ex-b', '', '',
                  bAddr, arch) +
      `</div>`;
  }).join('');
}

// `linkTag`/`linkTitle` render the A row's gap chip (blank on B, so it sits once between).
function pairSideRow(tag, text, ic, re, cls, linkTag, linkTitle, addr, arch) {
  let ctrlHtml = '';
  if (corpusState.showCtrl) {
    let ctrl = null;
    if (ic) { try { ctrl = decodeControl(BigInt(ic)); } catch (_) { ctrl = null; } }
    ctrlHtml = `<span class="skr-pair-ctrl">${ctrlCellHtml(ctrl)}</span>`;
  } else ctrlHtml = '<span class="skr-pair-ctrl"></span>';
  const linkHtml = linkTag ? `<span class="skr-pair-link" title="${escapeHtml(linkTitle)}">${linkTag}</span>`
    : '<span class="skr-pair-link"></span>';
  // Matched on the whole line and marked per column, so a match straddling head and operands marks both.
  const s = String(text || '');
  const sp = splitSassLine(s);
  const ranges = searchMatchRanges(s, re);
  const cellOf = (span) => span ? markedSlice(s, ranges, span[0], span[1]) : '';
  const predCell = `<span class="skr-pair-pred ${cls}">${cellOf(sp.pred)}</span>`;
  const mnCell = `<span class="skr-pair-mn ${cls}">${cellOf(sp.head)}</span>`;
  const opsCell = `<span class="skr-pair-ops ${cls}">${cellOf(sp.ops[1] > sp.ops[0] ? sp.ops : null)}</span>`;
  const btn = lineActionsHtml(s, sp.headText, ic, arch);
  const addrAttr = Number.isFinite(addr) ? ` data-addr="${addr}"` : '';
  return `<div class="skr-pair-row" data-side="${tag}"${addrAttr} data-head="${escapeHtml(sp.headText)}" data-mn="${escapeHtml(sp.mn)}">` +
    `<span class="skr-pair-tag">${tag}</span>` +
    linkHtml + ctrlHtml + predCell + mnCell + opsCell + btn +
    `</div>`;
}

// One promise per SM (index) and per SM + mnemonic. A failed fetch is forgotten, so the next search asks again.
function corpusAtlasFetch(cache, key, url, cap) {
  let p = cache.get(key);
  if (!p) {
    p = lifecycle.fetch(url, { priority: 'low' }).then(lifecycle.guard(r => r.json())).then(lifecycle.guard(d => (d && d.ok ? d : null))).catch(lifecycle.guard(() => null));
    p.then(lifecycle.guard(d => { if (!d && cache.get(key) === p) cache.delete(key); }));
    cache.set(key, p);
    if (cap && cache.size > cap) cache.delete(cache.keys().next().value);
  }
  return p;
}
function corpusAtlasIndex(arch) {
  return corpusAtlasFetch(corpusState.atlasIndex, arch, '/api/atlas_index?arch=' + encodeURIComponent(arch));
}
function corpusAtlasDoc(arch, op) {
  return corpusAtlasFetch(corpusState.atlasDocs, arch + '/' + op,
    `/api/atlas?arch=${encodeURIComponent(arch)}&op=${encodeURIComponent(op)}`, 24);
}

// The example library counts the actual matching heads and collections across pages.
// Reduce the counts here so the strip can paint without fetching an entire Atlas.
function galleryFacets(facets, lead) {
  const totals = new Map();
  const heads = Object.entries(facets.heads).map(([val, rows]) => {
    const op = val.split('.')[0];
    totals.set(op, (totals.get(op) || 0) + rows);
    return { val, op, rows };
  });
  const rank = rows => {
    const total = rows.reduce((n, item) => n + item.rows, 0) || 1;
    for (const item of rows) item.share = item.rows / total;
    return rows.sort((a, b) => b.rows - a.rows || a.val.localeCompare(b.val));
  };
  const ops = rank(Array.from(totals, ([val, rows]) => ({ val, rows })));
  const headOp = totals.has(lead) ? lead : (ops.length === 1 ? ops[0].val : null);
  return { ops, headOp, heads: rank(heads.filter(h => h.op === headOp)), srcRows: facets.sources };
}

// A chip narrows the search. Hovering highlights the corresponding lines.
function renderCorpusFacets(d) {
  const host = document.getElementById('searchFacets');
  if (!host) return;
  const seq = lifecycle.version('corpus');
  const q = corpusState.query;
  const atlasArch = corpusState.arch || state.arch || state.archPrimary;
  const view = { d, atlasArch, ops: null, heads: null, headOp: null, doc: null,
    srcRows: (d.results || []).length ? sourceFacetRows(d.results) : [] };
  const paint = () => {
    if (seq !== lifecycle.version('corpus') || !host.isConnected) return;
    corpusState.facetView = view;
    host.innerHTML = corpusFacetsHtml(view);
    // The line's latch holds, so new chips under a resting pointer are lit here.
    if (_corpusLineL && _corpusLineL.value) paintCorpusLineChips(_corpusLineL.value);
  };
  if (d.facets) Object.assign(view, galleryFacets(d.facets, queryLeadMnemonic(q)));
  paint();
  if (d.facets || state.archList?.find(a => a.arch === atlasArch)?.counts?.example_heads) return;
  if (!q || !atlasArch) return;
  const re = compileSearchRegex(q, corpusState.nocase);
  const lead = queryLeadMnemonic(q);
  corpusAtlasIndex(atlasArch).then(lifecycle.guard(ix => {
    if (!ix || seq !== lifecycle.version('corpus')) return;
    view.ops = opsFacetRows(ix, re, lead);
    const known = new Set(view.ops.map(o => o.val));
    view.headOp = lead && known.has(lead) ? lead : (view.ops.length === 1 ? view.ops[0].val : null);
    paint();
    if (!view.headOp || !re) return;
    corpusAtlasDoc(atlasArch, view.headOp).then(lifecycle.guard(doc => {
      if (!doc || seq !== lifecycle.version('corpus')) return;
      view.doc = doc;
      view.heads = headFacetRows(doc, re);
      paint();
    }));
  }));
}

function corpusFacetsHtml(v) {
  const { d, atlasArch } = v;
  const sm = displayArch(atlasArch);
  const q = corpusState.query;
  const exactHead = exactHeadOfQuery(q);
  const exactOp = mnemonicOfQuery(q);
  const open = corpusState.facetOpen;
  const pct = s => s >= 0.1 ? Math.round(s * 100) + '%' : s >= 0.001 ? (s * 100).toFixed(1) + '%' : '<0.1%';
  const row = (kind, label, tip, chips, cap, tail) => {
    const shown = open[kind] ? chips : chips.slice(0, cap);
    const more = chips.length > cap ? `<button type="button" class="sf-more" data-kind="${kind}">`
      + `${open[kind] ? 'fewer' : `+${chips.length - cap} more`}</button>` : '';
    return `<div class="sf-row" data-kind="${kind}"><span class="sf-lbl" title="${escapeHtml(tip)}">${label}</span>`
      + `<div class="sf-chips">${shown.join('')}${more}${tail || ''}</div></div>`;
  };
  const bar = (w) => `<span class="sf-bar" style="--w:${Math.max(0.02, w).toFixed(3)}"></span>`;
  const counted = !!d.facets;
  const opBasis = counted
    ? (d.proximity ? 'first instructions in matching pairs' : 'matching instructions')
    : `historical Atlas observations for these mnemonics on ${sm}`;
  const count = item => counted ? `<span class="sf-n">${item.rows.toLocaleString()}</span>` : '';
  const out = [];
  if (v.ops && v.ops.length > 1) {
    const max = v.ops[0].share || 1;
    const chips = v.ops.map(o => `<button type="button" class="sf-chip${o.val === exactOp ? ' active' : ''}" data-kind="op" data-val="${escapeHtml(o.val)}" `
      + `title="${escapeHtml(`${o.val} accounts for ${pct(o.share)} of ${opBasis} (${o.rows.toLocaleString()}). Click to search ${o.val} alone.`)}">`
      + `<span class="sf-t">${escapeHtml(o.val)}</span>${count(o)}${bar(o.share / max)}</button>`);
    out.push(row('op', 'Instructions', `Each mnemonic’s share of ${opBasis}`, chips, 8));
  }
  // The head as printed, mnemonic greyed and modifiers white.
  if (v.heads && v.heads.length && v.headOp) {
    const op = v.headOp;
    const max = v.heads[0].share || 1;
    const basis = counted ? `${op} hits across all result pages` : `historical ${op} observations on ${sm} in the Atlas`;
    const chips = v.heads.map(h => {
      const mods = h.val.slice(op.length);
      const active = h.val === exactHead;
      const tip = `${h.val} accounts for ${pct(h.share)} of ${basis} (${h.rows.toLocaleString()}). `
        + (active ? `Click to search every ${op} head again.` : 'Click to search this head alone.');
      return `<button type="button" class="sf-chip sf-head${active ? ' active' : ''}" data-kind="head" data-val="${escapeHtml(h.val)}" title="${escapeHtml(tip)}">`
        + `<span class="sf-t">${mods ? `<span class="sf-mn">${escapeHtml(op)}</span>${escapeHtml(mods)}` : escapeHtml(op)}</span>${count(h)}${bar(h.share / max)}</button>`;
    });
    const one = v.doc && (exactHead || (v.heads.length === 1 ? v.heads[0].val : null));
    const pins = one && v.doc ? atlasPinsForHead(v.doc, one) : null;
    const atlas = `<a class="sf-atlas" href="${buildAtlasHash(op, pins, atlasArch)}" title="${escapeHtml(
      (one ? one + ' picked' : op) + ' in the Instruction Atlas: every modifier, its PTX, operands and bits')}">◆ ${escapeHtml(one || op)} in the atlas</a>`;
    out.push(row('head', `${escapeHtml(op)} heads`, `Each printed combination of mnemonic and modifiers, by its share of ${basis}`, chips, 8, atlas));
  }
  // A click keeps one source (the directory filter, Selected SM only).
  const dirNow = String(d.dir || '').trim();
  const srcOn = v.srcRows.find(r => dirNow === '^' + escapeRegex(r.val) + '$');
  if (v.srcRows.length > 1 || srcOn) {
    const page = !counted && d.total_kernels > (d.results || []).length;
    const can = !!corpusScopeArch();
    const chips = v.srcRows.map(r => {
      const on = r === srcOn;
      const tip = `${r.val || '(no source directory)'}: ${r.kernels.toLocaleString()} kernel${r.kernels === 1 ? '' : 's'}${page ? ' on this page' : ''}, `
        + `${r.matches.toLocaleString()} ${d.proximity ? 'pairs' : 'matches'}. `
        + (!can ? 'Source filters need the Selected SM scope.' : on ? 'Click to let this source go.' : 'Click to keep only this source.');
      return `<button type="button" class="sf-chip sf-src${on ? ' active' : ''}" data-kind="src" data-val="${escapeHtml(r.val)}"${can ? '' : ' disabled'} title="${escapeHtml(tip)}">`
        + `<span class="sf-t">${escapeHtml(r.val || '(none)')}</span><span class="sf-n">${r.kernels.toLocaleString()}</span></button>`;
    });
    out.push(row('src', 'Sources', `Where the kernels ${page ? 'on this page (the ones with the most matches) ' : ''}come from, with their kernel counts`, chips, 6));
  }
  if (!out.length) return '';
  const legend = corpusState.showCtrl && !d.name_only
    ? `<span class="sf-legend" title="${escapeHtml('Each line\'s control word, left of it: the stall count (cycles before the warp issues again) over a meter of 0-15; y when the warp may yield; ↑n / ↓n the write / read scoreboard it sets; six dots for scoreboards 0-5, lit for each one it waits on.')}">`
      + `<span class="skr-cw skr-cw-demo"><span class="skr-cw-st" style="--st:8">8</span><span class="skr-cw-y">y</span><span class="skr-cw-sb"><b class="w">↑1</b></span><span class="skr-cw-wt"><i></i><i class="on"></i><i></i><i></i><i></i><i></i></span></span>`
      + ` stall · yield · sets · waits</span>` : '';
  return out.join('') + legend;
}

function handleFacetClick(e) {
  const start = e.target.closest && e.target.closest('#searchLanding .sl-chip');
  if (start) {
    e.stopPropagation();
    // A fresh search from the landing drops a B a past session left in its box.
    const b = document.getElementById('corpusSearchB');
    if (b) b.value = '';
    runCorpusQuery(exactHeadPattern(start.dataset.head || ''));
    return true;
  }
  const el = e.target.closest && e.target.closest('#searchFacets .sf-chip, #searchFacets .sf-more');
  if (!el) return false;
  e.stopPropagation();
  const kind = el.dataset.kind, val = el.dataset.val || '';
  if (el.classList.contains('sf-more')) {
    corpusState.facetOpen[kind] = !corpusState.facetOpen[kind];
    const host = document.getElementById('searchFacets');
    if (host && corpusState.facetView) host.innerHTML = corpusFacetsHtml(corpusState.facetView);
    if (_corpusLineL && _corpusLineL.value) paintCorpusLineChips(_corpusLineL.value);
    return true;
  }
  if (el.disabled) return true;
  clearCorpusHot();
  if (kind === 'op') runCorpusQuery(mnemonicPattern(val));
  else if (kind === 'head') {
    const op = corpusState.facetView?.headOp || val.split('.')[0];
    runCorpusQuery(el.classList.contains('active') ? mnemonicPattern(op) : exactHeadPattern(val));
  } else if (kind === 'src') {
    const inp = document.getElementById('corpusDirFilter');
    if (!inp || !corpusScopeArch()) return true;
    const want = '^' + escapeRegex(val) + '$';
    inp.value = corpusState.dirRe === want ? '' : want;
    runCorpusSearch(0);
  }
  return true;
}

function runCorpusQuery(q) {
  const inp = document.getElementById('corpusSearch');
  if (inp) inp.value = q;
  runCorpusSearch(0);
}

// The page before a search: an optional note, then the heads this SM prints most, each a click from its search.
function renderCorpusLanding(noteHtml) {
  const res = document.getElementById('searchResults');
  if (!res) return;
  const arch = state.arch || state.archPrimary;
  const seq = lifecycle.version('corpus');
  // every way to the landing (an empty search, an SM switch) leaves no search on screen for New search to leave
  const fresh = document.getElementById('corpusNewSearch');
  if (fresh) fresh.hidden = true;
  const examples = state.archList?.find(a => a.arch === arch)?.counts;
  res.innerHTML = (noteHtml && !examples?.example_heads ? `<div class="search-empty">${noteHtml}</div>` : '')
    + '<div class="search-landing" id="searchLanding"></div>';
  if (!arch) return;
  if (examples?.example_heads) {
    document.getElementById('searchLanding').innerHTML = corpusLandingHtml(examples, arch);
    return;
  }
  if (state.archManifestMissing && !state.archManifestFailed) {
    // On an initial link to the primary SM the schema can arrive first.
    // Wait for the example counts before trying the Atlas fallback.
    archManifestFirst.then(lifecycle.guard(() => {
      if (seq === lifecycle.version('corpus') && !state.archManifestMissing) renderCorpusLanding(noteHtml);
    }));
    return;
  }
  corpusAtlasIndex(arch).then(lifecycle.guard(ix => {
    const host = document.getElementById('searchLanding');
    if (!ix || !host || seq !== lifecycle.version('corpus') || (state.arch || state.archPrimary) !== arch) return;
    host.innerHTML = corpusLandingHtml(ix, arch);
  }));
}
function landingHeads(ix, n) {
  if (ix?.example_heads)
    return ix.example_heads.slice(0, n).map(([val, rows]) => ({ val, op: val.split('.')[0], rows }));
  const out = [];
  for (const o of (ix && ix.ops) || []) {
    for (const [mods, rows] of o.top || []) {
      out.push({ val: mods ? o.mnemonic + '.' + mods : o.mnemonic, op: o.mnemonic, rows: rows || 0, title: o.title || '' });
    }
  }
  out.sort((a, b) => (b.rows - a.rows) || (a.val < b.val ? -1 : a.val > b.val ? 1 : 0));
  return out.slice(0, n);
}
function exampleSearchLinks(arch) {
  const link = (q, filter, label, title, hint) =>
    `<a class="sl-example" href="${escapeHtml(buildSearchHash(q, arch) + filter)}">`
    + `<code>${label}</code><strong>${title}</strong><span>${hint}</span></a>`;
  return '<div class="sl-examples">'
    + link('FFMA', '/qd:demos', 'FFMA · CUDA', 'Trace a multiply-add',
      'Open sgemm_tiled and follow a CUDA line through PTX to SASS.')
    + link('HMMA', '/qd:ptx', 'HMMA · PTX', 'Compare matrix instructions',
      'See how the instruction changes with the matrix shape and element type.')
    + (state.shared ? '' : link('FFMA', '/q2:FFMA', 'FFMA → FFMA', 'Read a schedule',
      'Find consecutive multiply-adds. Open a kernel to inspect stalls and waits.'))
    + '</div>';
}
function corpusLandingHtml(ix, arch) {
  const heads = landingHeads(ix, 30);
  if (!heads.length) return '';
  const sm = displayArch(arch);
  const examples = !!ix.example_heads;
  const max = heads[0].rows || 1, total = (examples ? ix.instructions : ix.arch_rows) || 0;
  const chips = heads.map(h => {
    const mods = h.val.slice(h.op.length);
    const share = total ? ` (${(h.rows / total * 100).toFixed(h.rows / total >= 0.01 ? 1 : 2)}% on ${sm})` : '';
    const where = examples ? 'matches in the bundled examples' : 'historical observations in the Atlas';
    const tip = `${h.val}${h.title ? ' · ' + h.title : ''} · ${h.rows.toLocaleString()} ${where}${share}`;
    return `<button type="button" class="sf-chip sl-chip" data-head="${escapeHtml(h.val)}" title="${escapeHtml(tip)}">`
      + `<span class="sf-t">${mods ? `<span class="sf-mn">${escapeHtml(h.op)}</span>${escapeHtml(mods)}` : escapeHtml(h.op)}</span>`
      + `<span class="sf-bar" style="--w:${Math.max(0.02, h.rows / max).toFixed(3)}"></span></button>`;
  }).join('');
  const heading = examples
    ? `${ix.kernels.toLocaleString()} compiled examples for ${escapeHtml(sm)} · ${total.toLocaleString()} instructions`
    : `Most frequent instructions in the Atlas for ${escapeHtml(sm)}`;
  const scope = corpusState.scope === 'all' ? 'Search covers all architectures. ' : '';
  return `<div class="sl-h">${heading}</div>`
    + (examples && corpusState.scope !== 'all' ? exampleSearchLinks(arch) : '')
    + `<div class="sl-sub">${scope}Choose a common instruction for ${escapeHtml(sm)} or enter a pattern above.</div>`
    + `<div class="sf-chips">${chips}</div>`;
}

// A facet chip, a line's head or a card's source lights what it names and dims the rest; a line lights its
// chips. Both on the tooltip layer's clock; the atlas's grace keeps a quick move between marks from
// flashing the page undimmed.
let _corpusHotId = '', _corpusHotL = null, _corpusLineL = null;
function paintCorpusHot(key) {
  const res = document.getElementById('searchResults');
  if (!res) return;
  // The mark already lit repaints nothing: a full page is hundreds of lines.
  const id = key ? key.kind + '\u0000' + key.val : '';
  if (key && id === _corpusHotId && res.dataset.hot === key.kind) return;
  _corpusHotId = id;
  res.querySelectorAll('.skr-lit').forEach(n => n.classList.remove('skr-lit'));
  if (!key) { delete res.dataset.hot; return; }
  res.dataset.hot = key.kind;
  if (key.kind === 'src') {
    res.querySelectorAll('.search-kernel').forEach(k => { if (k.dataset.src === key.val) k.classList.add('skr-lit'); });
    return;
  }
  const attr = key.kind === 'op' ? 'mn' : 'head';
  res.querySelectorAll('.skr-ex-wrap, .skr-pair-row').forEach(l => {
    if (l.dataset[attr] !== key.val) return;
    l.classList.add('skr-lit');
    l.closest('.skr-pair')?.classList.add('skr-lit');
    l.closest('.search-kernel')?.classList.add('skr-lit');
  });
}
function corpusHotKey(el) {
  if (!el || !el.closest) return null;
  const chip = el.closest('#searchFacets .sf-chip');
  if (chip) return { kind: chip.dataset.kind, val: chip.dataset.val || '', chip: true };
  const hd = el.closest('#searchResults .skr-ex-hd, #searchResults .skr-pair-mn');
  const line = hd && hd.closest('.skr-ex-wrap, .skr-pair-row');
  if (line && line.dataset.head) return { kind: 'head', val: line.dataset.head };
  const src = el.closest('#searchResults .skr-head .skr-src');
  const card = src && src.closest('.search-kernel');
  if (card && card.dataset.src != null) return { kind: 'src', val: card.dataset.src };
  return null;
}
function paintCorpusLineChips(line) {
  const facets = document.getElementById('searchFacets');
  if (!facets) return;
  facets.querySelectorAll('.sf-lit').forEach(n => n.classList.remove('sf-lit'));
  if (!line) return;
  for (const c of facets.querySelectorAll('.sf-chip')) {
    if ((c.dataset.kind === 'head' && c.dataset.val === line.dataset.head)
        || (c.dataset.kind === 'op' && c.dataset.val === line.dataset.mn)) c.classList.add('sf-lit');
  }
}
// The hover's value is the mark's id, the same across a chip's own parts and across two heads of one value.
function onCorpusHover(e, over) {
  if (!_corpusHotL) {
    _corpusHotL = hoverLatch(id => {
      const at = id ? id.indexOf('\u0000') : -1;
      paintCorpusHot(id ? { kind: id.slice(0, at), val: id.slice(at + 1) } : null);
    }, { grace: 140, warms: false });
    _corpusLineL = hoverLatch(paintCorpusLineChips, { warms: false });
  }
  if (e.type === 'focusin' || e.type === 'focusout') {
    _corpusHotL.now();
    paintCorpusHot(over ? corpusHotKey(e.target) : null);
    return;
  }
  const el = over ? e.target : e.relatedTarget;
  const key = corpusHotKey(el);
  _corpusHotL.set(key ? key.kind + '\u0000' + key.val : null);
  const line = !key?.chip && el && el.closest ? el.closest('#searchResults .skr-ex-wrap, #searchResults .skr-pair-row') : null;
  _corpusLineL.set(line);
}
function clearCorpusHot() {
  if (_corpusHotL) { _corpusHotL.now(); _corpusLineL.now(); }
  paintCorpusHot(null);
}

// A head the atlas document never saw opens the mnemonic alone. A late answer after the reader moved on is dropped.

function openHeadInAtlas(head, arch, btn) {
  const a = arch || state.arch || state.archPrimary;
  const op = String(head || '').split('.')[0];
  if (!op || !a) return;
  const seq = lifecycle.advance('corpusAtlas'), searchSeq = lifecycle.version('corpus'), archSeq = lifecycle.version('archSwitch');
  if (btn) btn.classList.add('busy');
  corpusAtlasDoc(a, op).then(lifecycle.guard(doc => {
    if (btn) btn.classList.remove('busy');
    if (seq !== lifecycle.version('corpusAtlas') || searchSeq !== lifecycle.version('corpus') || archSeq !== lifecycle.version('archSwitch')
        || state.view !== 'search') return;
    const hash = buildAtlasHash(op, doc ? atlasPinsForHead(doc, head) : null, a);
    if (location.hash !== hash) history.pushState(null, '', hash);
    reapplyHash();
  }));
}

// Search view only, never while typing or with the drawer, full screen or More menu open: / focuses the
// pattern, j/k (or ↓ ↑) move between cards, Enter or Space opens one, f full screen, i first match's
// instruction page, a first line's head in the atlas.
function bindCorpusKeys() {
  lifecycle.listen(document, 'keydown', e => {
    if (state.view !== 'search' || e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey) return;
    if (opDrawerOpen() || (typeof vizFsState !== 'undefined' && vizFsState && vizFsState.open)) return;
    if (document.getElementById('navMore')?.open) return;
    const t = e.target;
    if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || t.isContentEditable)) return;
    if (e.key === '/') {
      const inp = document.getElementById('corpusSearch');
      if (!inp) return;
      e.preventDefault();
      inp.focus();
      inp.select();
      return;
    }
    const heads = [...document.querySelectorAll('#searchResults .search-kernel > .skr-head')];
    if (!heads.length) return;
    const onHead = !!(t && t.classList && t.classList.contains('skr-head') && heads.includes(t));
    const card = t && t.closest ? t.closest('#searchResults .search-kernel') : null;
    const i = card ? heads.indexOf(card.querySelector(':scope > .skr-head')) : -1;
    const move = k => {
      const h = heads[Math.max(0, Math.min(heads.length - 1, k))];
      h.focus({ preventScroll: true });
      h.scrollIntoView({ block: 'nearest' });
    };
    if (e.key === 'j' || (onHead && e.key === 'ArrowDown')) { e.preventDefault(); move(i + 1); return; }
    if (e.key === 'k' || (onHead && e.key === 'ArrowUp')) { e.preventDefault(); move(i < 0 ? 0 : i - 1); return; }
    if (!onHead) return;
    const pick = sel => card && card.querySelector(sel);
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); t.click(); }
    else if (e.key === 'f') { e.preventDefault(); pick('.skr-fullscreen')?.click(); }
    else if (e.key === 'i') { e.preventDefault(); pick('.skr-instr')?.click(); }
    else if (e.key === 'a') { e.preventDefault(); pick('.skr-ex-atlas')?.click(); }
  });
}

// Not a real demangler: the last identifier-ish token before the template/argument soup.
function demangleShort(sym) {
  if (!sym) return '(anonymous)';
  if (!sym.startsWith('_Z')) return sym.length > 80 ? sym.slice(0, 80) + '…' : sym;
  const m = sym.match(/(?:[0-9]+)([A-Za-z_][A-Za-z0-9_]{2,})/g);
  if (m && m.length) {
    const names = m.map(s => s.replace(/^[0-9]+/, '')) .filter(s => !/^_V_|^_GLOBAL_|^thrust$|^cub$|^detail$/.test(s));
    const pick = names.find(s => s.length > 4) || names[names.length - 1] || sym;
    return pick.length > 70 ? pick.slice(0, 70) + '…' : pick;
  }
  return sym.length > 80 ? sym.slice(0, 80) + '…' : sym;
}

// Read the way the result lines read it (compileSearchRegex: a pattern JavaScript cannot compile goes
// unmarked). Matches are found on the raw text and each piece escaped, so a mark never splits an entity.
function highlightMatch(text) {
  const s = String(text || '');
  return markedSlice(s, searchMatchRanges(s, compileSearchRegex(corpusState.query, corpusState.nocase)), 0, s.length);
}

function corpusQueryRegex() {
  return compileSearchRegex(corpusState.query, corpusState.nocase);
}

// A ripgrep query that is not a valid JS regex falls back to a literal substring.
function firstMatchAddr(d) {
  if (!d || !d.sass || !corpusState.query) return null;
  const re = corpusQueryRegex();
  const lit = re ? null : (corpusState.nocase ? corpusState.query.toLowerCase() : corpusState.query);
  for (const [addr, text] of d.sass) {
    if (re) { re.lastIndex = 0; if (re.test(text)) return addr; }
    else if ((corpusState.nocase ? text.toLowerCase() : text).includes(lit)) return addr;
  }
  return null;
}

function toggleKernel(k, focusMatch) {
  const key = kernelKey(k.arch, k.id);
  if (corpusState.expanded.has(key)) {
    corpusState.expanded.delete(key);
    const body = kernelBodyEl(k);
    const row = kernelCardEl(k);
    if (body) body.innerHTML = '';
    if (row) row.classList.remove('expanded');
    row?.querySelector(':scope > .skr-head')?.setAttribute('aria-expanded', 'false');
  } else {
    corpusState.expanded.add(key);
    // 'match' scrolls to the first matching instruction once the SASS lands.
    openKernelBody(k, focusMatch === true ? 'match' : undefined);
  }
}

// focus: an integer address, or 'match' for the first instruction matching the active query.
function openKernelBody(k, focus) {
  const key = kernelKey(k.arch, k.id);
  const body = kernelBodyEl(k);
  const row = kernelCardEl(k);
  if (!body) return;
  if (row) row.classList.add('expanded');
  row?.querySelector(':scope > .skr-head')?.setAttribute('aria-expanded', 'true');
  const resolveFocusAddr = (d) => {
    if (Number.isFinite(focus)) return focus;
    if (focus === 'match') return firstMatchAddr(d);
    return null;
  };
  const doFocus = (d) => {
    const addr = resolveFocusAddr(d);
    if (Number.isFinite(addr)) focusKernelSassAddr(k, addr);
  };
  const cached = corpusState.kernelCache.get(key);
  if (cached) {
    const sl0 = row?.querySelector('.skr-standalone-lbl');
    if (sl0 && cached.function) {
      sl0.textContent = demangleShort(cached.function);
      sl0.title = cached.function;
    }
    mountKernelBody(body, cached); doFocus(cached); return;
  }
  body.innerHTML = '<div class="skr-loading">loading full SASS…</div>';
  const reqArch = state.arch;
  // The kernel's own SM: /api/kernel refuses an id asked for on an SM it does not belong to.
  lifecycle.fetch('/api/kernel?id=' + k.id + '&arch=' + encodeURIComponent(k.arch || state.arch || '')).then(lifecycle.guard(r => r.json())).then(lifecycle.guard(d => {
    if (reqArch !== state.arch) return;
    if (!d || !d.ok) {
      body.innerHTML = `<div class="search-err">✗ ${escapeHtml((d && d.error) || 'load failed')}</div>`;
      return;
    }
    // A concurrent load may have landed first: adopt its payload so every surface shares one object.
    const raced = corpusState.kernelCache.get(key);
    if (raced) d = raced;
    corpusState.kernelCache.set(key, d);
    // A deep-linked kernel without a result header was titled "kernel #N".
    const sl = row?.querySelector('.skr-standalone-lbl');
    if (sl && d.function) {
      sl.textContent = demangleShort(d.function);
      sl.title = d.function;
    }
    if (corpusState.expanded.has(key)) { mountKernelBody(body, d); doFocus(d); }
  })).catch(lifecycle.guard(err => { body.innerHTML = `<div class="search-err">✗ ${escapeHtml(String(err))}</div>`; }));
}

function openSearchKernelFullscreen(kid, btn, arch) {
  if (!Number.isFinite(kid)) return;
  // The later action wins: a navigation, another action or a new search drops this one while its kernel loads.
  const seq = lifecycle.advance('searchInstr'), archSeq = lifecycle.version('archSwitch'), searchSeq = lifecycle.version('corpus');
  lifecycle.advance('corpusAtlas');
  // /api/kernel is arch-validated and All-SMs rows come from other archs.
  const rowArch = arch || state.arch;
  const key = kernelKey(rowArch, kid);
  const cached = corpusState.kernelCache.get(key);
  if (cached) { enterVizFullscreen(cached, 'corpus', firstMatchAddr(cached)); return; }
  const orig = btn ? btn.innerHTML : '';
  // A focused button's open tip holds its title in data-kstip (tooltips.js).
  const origTitle = btn ? (btn.getAttribute('data-kstip') ?? btn.title) : '';
  const restore = () => { if (btn) { btn.disabled = false; btn.innerHTML = orig; btn.title = origTitle; } };
  const fail = (why) => {
    if (!btn) return;
    btn.disabled = false;
    btn.textContent = '✗ failed';
    btn.title = 'Could not load this kernel: ' + why;
    lifecycle.timeout(() => { btn.innerHTML = orig; btn.title = origTitle; }, 2500);
  };
  if (btn) { btn.disabled = true; btn.textContent = 'loading…'; }
  lifecycle.fetch('/api/kernel?id=' + kid + '&arch=' + encodeURIComponent(rowArch)) .then(lifecycle.guard(r => r.json())).then(lifecycle.guard(d => {
      if (!d || !d.ok) { fail(d && d.error ? String(d.error) : 'server refused'); return; }
      restore();
      // A load from before a new search or an SM or scope switch must not reach the cache.
      if (archSeq !== lifecycle.version('archSwitch') || searchSeq !== lifecycle.version('corpus')) return;
      const raced = corpusState.kernelCache.get(key);
      if (raced) d = raced;
      corpusState.kernelCache.set(key, d);
      if (seq !== lifecycle.version('searchInstr') || state.view !== 'search') return;
      enterVizFullscreen(d, 'corpus', firstMatchAddr(d));
    })).catch(lifecycle.guard(err => fail(String(err))));
}

export { bindCorpusKeys, clearCorpusHot, corpusQueryRegex, demangleShort, handleFacetClick, highlightMatch,
  onCorpusHover, openHeadInAtlas, openKernelBody, openSearchKernelFullscreen, renderCorpusLanding,
  runCorpusSearch, toggleKernel };
