// The Encoding lab's bit editor: bands, field rows and live decode.
import { decodeHexChunk, decoderRequests, hexEditAdopt, parseHexBlob } from '../hex.mjs';
import { Lifetime } from '../lifecycle.mjs';
import { decodeCtrlBlock } from '../ctrlword.mjs?v=retire_jsdec_v1';
import { BIT_WIDTH, IC_BITS, archCapability, escapeHtml, factoredAbsBit, factoredCache, factoredForGroup,
  factoredSubValue, hasGeneratedSample, loadFactored, lsSet, offSentence, placeholderKind, state,
  viewerLifetime } from './core.js';
import { copyWithFlash, insnBits, insnHere, labInsn, labPin, labShown, persistIcToHash, postJson, setInsn } from './nav.js';
import { hoverLatch, swapPaint } from './cutile.js';
import { archBody, archQuery, displayArch } from './arch.js';
import { atlasWordless, bitSampleKey, fmtBitsRange, formatBitWindows, markLabStale, paintExactRwRow, sayNoWord, synthDonorKey } from './detail.js';
import { attestAvailable, decorateFieldOptionsReal, paintF2fpDecodeRow, renderAttestDecodeRow } from './evidence.js';
import { flagCompatSummary } from './modifiers.js';
import { searchSameSass } from './corpus.js';
import { HIDE_BAD_OPTS, bindFieldCombo, branchTargetTip, buildBitRegions, certifiedWitnessIc,
  comboBuildFacets, comboCountText, comboDisplayToken, comboFacetApply, comboFacetChoices,
  comboFacetSelection, comboVisibleOptions, comboWantsCombo, nameAddressForms, refreshFlagRegionsIn, setHideBadOpts,
  toggleInlineCopyPop, witnessChannelNotice } from './fields.js';
import { applyContextGate, bitEditorQuery, captureDecodeState, currentDecodeText, decodeCaptureHasContent,
  decodeTimingTitle, diffSassHtml, extractFieldsFromState, fieldOptions, fieldSharedBits,
  intersectOwnWindows, markUnnamedTokensHtml, overlappingValueTables, parseIntFlexible, projectJointOptions,
  pulseField, randomizableFieldOptions, removeCrossSmPanel, restoreDecodeState, routeMismatchInfo,
  scheduleCrossSm, setFieldHover, showVariantSampleLink, showVariantSampleNote, windowsToBits } from './decode.js';
import { xrayNavigate } from './xray.js';
import { openSassChecker } from './asmpanel.js';

// Every field edit goes through here. The debounced decode keeps the latest ic; `ed` carries the sequence
// number every response is guarded by, the debounce timer and the >5s stale timer.
function refreshLiveDecodeIn(ed, ic) {
  const lifecycle = ed.lifecycle;
  const sendJson = (path, body, timeoutMs = 10000, priority = 'auto') => postJson(path, body, timeoutMs, priority, lifecycle);
  const decodeRequests = decoderRequests(sendJson);

  // The bitmap view stacks one editor per variant.
  const uniRow = bitEditorQuery(ed.container, '#decodedUnified');
  const ourRow = bitEditorQuery(ed.container, '#decodedLine');
  const nvRow = bitEditorQuery(ed.container, '#nvdisasmLine');
  const ctrlRow = bitEditorQuery(ed.container, '#decodedCtrl');
  const attRow = bitEditorQuery(ed.container, '#decodedAttest');
  const pill = bitEditorQuery(ed.container, '#decodeMatch');
  if (!uniRow || !ourRow || !nvRow) return;
  const uniVal = uniRow.querySelector('.decoded-value');
  const ourVal = ourRow.querySelector('.decoded-value');
  const nvVal = nvRow.querySelector('.decoded-value');
  // Invalidate now, not inside the timer, or an older request could pass the stale guard.
  const seq = lifecycle.advance('decode');
  const previousRetry = bitEditorQuery(ed.container, '.decode-retry');
  if (previousRetry) { previousRetry.disabled = true; previousRetry.textContent = 'Decoding…'; }
  // Hold the height freeze until both the decode paint and the attest row landed, so the host re-sizes once.
  const wantAttest = !!(attRow && attestAvailable());
  let paintedMain = false;
  let paintedAtt = !wantAttest;
  const releaseHostHeight = () => {
    if (ed.decodeHost && paintedMain && paintedAtt && seq === lifecycle.version('decode')) { ed.decodeHost.style.minHeight = ''; }
  };
  // The previous result stays painted until the new pair settles; only a virgin block shows the ellipsis.
  if (uniRow.hidden && ourRow.hidden) {
    uniRow.hidden = false; uniRow.className = 'decoded-row unified-row';
    uniVal.textContent = '…';
    if (pill) { pill.hidden = true; pill.textContent = '…'; pill.className = 'decode-match-pill'; }
  }
  ed.container._decodePending = true;
  if (ed.timer) lifecycle.cancelTimeout(ed.timer);
  const norm = (s) => (s || '').replace(/;\s*$/, '').trim();
  ed.timer = lifecycle.timeout(() => {
    const hex = ic.toString(16).padStart(32, '0');
    const body = { hex, ...archBody() };
    // Dim only when the settle is overdue (>5s).
    if (ed.staleTimer) lifecycle.cancelTimeout(ed.staleTimer);
    ed.staleTimer = lifecycle.timeout(() => {
      if (seq === lifecycle.version('decode') && !paintedMain) { uniRow.closest('.decoded-block')?.classList.add('decode-stale'); }
    }, 5000);
    // Paint once both land: the layout depends on whether they agree.
    let our = undefined, nv = undefined;   // {text|null, err:bool}
    const nowMs = () => (typeof performance !== 'undefined' && performance.now ? performance.now() : Date.now());
    const tSent = nowMs();
    let ourMs = null, nvMs = null;
    const settle = () => {
      // A newer renderBitLayout can re-mount the container mid-flight; a superseded instance painting would
      // inject phantom X-ray history.
      if (ed.container._bitLayoutState !== ed.state_) return;
      if (our === undefined || nv === undefined || seq !== lifecycle.version('decode')) return;
      const haveBoth = our.text != null && nv.text != null && !our.err && !nv.err;
      const same = haveBoth && norm(our.text) === norm(nv.text);
      if (same) {
        // The control bits already live in the bit view above.
        uniRow.hidden = false;
        uniRow.className = 'decoded-row unified-row match';
        uniVal.innerHTML = markUnnamedTokensHtml(escapeHtml(our.text));
        ourRow.hidden = true; nvRow.hidden = true;
        if (ctrlRow) ctrlRow.hidden = true;
        if (pill) pill.hidden = true;
      } else {
        uniRow.hidden = true;
        ourRow.hidden = false; nvRow.hidden = false;
        const canDiff = our.text != null && nv.text != null && !our.err && !nv.err;
        // An unrouted word nvdisasm decodes is our coverage hole (copyable); one it rejects too is illegal.
        const covGap = !!(our.err && our.noRoute && !nv.err && nv.text != null);
        // "illegal" only from a real nvdisasm rejection: a busy server also arrives as an error.
        const nvRejects = /illegal|reject|unrecognized/i.test(nv.msg || '');
        const illegalEnc = !!(our.err && our.noRoute && nv.err && (nv.msg || '').startsWith('error: ') && nvRejects);
        const bothDown = !!(our.err && nv.err && !illegalEnc && !nvRejects);
        // The untouched default seed is still being verified: a stale sample can be illegal on the live schema.
        const seedUnverified = !!(ed.container._seedPending != null && ed.state_.ic === ed.container._seedPending && (our.err || nv.err));
        ed.container._seedHeld = seedUnverified;
        if (seedUnverified) {
          ourVal.textContent = 'verifying the default encoding against the corpus… (a certified witness replaces a stale sample)';
          nvVal.textContent = nv.text != null ? nv.text : (nv.msg || '…');
        } else if (canDiff) {
          const [oh, nh] = diffSassHtml(our.text, nv.text);
          ourVal.innerHTML = markUnnamedTokensHtml(oh);
          nvVal.innerHTML = markUnnamedTokensHtml(nh);
        } else if (covGap) {
          const report = 'coverage-gap ' + (archBody().arch || '') + ' ic:' + hex + ' nvdisasm:"' + norm(nv.text) + '"';
          ourVal.innerHTML = '<span class="decode-covgap">coverage gap: ' + 'nvdisasm decodes these bits — no schema variant claims them'
            + '</span> <code class="copyable decode-covgap-copy" data-copy="'
            + escapeHtml(report) + '" title="Copy as a defect report">' + '⧉ defect report</code>';
          // Painted after the editor bound its copyables.
          const copy = ourVal.querySelector('.decode-covgap-copy');
          if (copy) lifecycle.listen(copy, 'click', () => copyWithFlash(copy, report, { ms: 900 }));
          nvVal.textContent = nv.text;
        } else if (illegalEnc) {
          ourVal.textContent =
            'illegal encoding: nvdisasm also rejects this word — not a schema gap';
          nvVal.textContent = nv.msg || 'rejected';
        } else if (bothDown) {
          ourVal.textContent = 'Decode unavailable: ' + String(our.msg || 'no response').replace(/^error:\s*/, '').slice(0, 240) + ' ';
          const retry = document.createElement('button');
          retry.type = 'button'; retry.className = 'decode-retry'; retry.textContent = 'Retry';
          lifecycle.listen(retry, 'click', () => {
            if (ed.container.isConnected && ed.container._bitLayoutState === ed.state_
                && ed.state_.ic === ic && lifecycle.version('decode') === seq && state.arch === body.arch) refreshLiveDecodeIn(ed, ic);
          });
          ourVal.appendChild(retry);
          nvVal.textContent = nv.msg || 'no answer';
        } else {
          ourVal.textContent = our.text != null ? our.text : (our.msg || 'error');
          nvVal.textContent = nv.text != null ? nv.text : (nv.msg || 'error');
        }
        ourRow.classList.toggle('err', !!our.err); ourRow.classList.toggle('diff', canDiff);
        ourRow.classList.remove('match');
        nvRow.classList.toggle('err', !!nv.err); nvRow.classList.toggle('diff', canDiff);
        nvRow.classList.remove('match');
        if (ctrlRow) ctrlRow.hidden = false;
        if (pill) {
          pill.hidden = false;
          pill.textContent = seedUnverified ? '…' : canDiff ? '✗ differ' : covGap ? 'coverage gap' : illegalEnc ? '✗ illegal' : '—';
          pill.className = 'decode-match-pill '
            + (seedUnverified ? '' : canDiff ? 'diff' : covGap ? 'covgap' : illegalEnc ? 'illegal' : '');
        }
      }
      paintedMain = true;
      ed.container._decodePending = false;
      if (ed.staleTimer) { lifecycle.cancelTimeout(ed.staleTimer); ed.staleTimer = null; }
      uniRow.closest('.decoded-block')?.classList.remove('decode-stale');
      const chipEl = bitEditorQuery(ed.container, '#routeMismatch');
      if (chipEl) {
        const info = routeMismatchInfo(ed.v.key, our && our.vk, synthDonorKey(ed.v));
        chipEl.hidden = !info;
        if (info) { chipEl.textContent = info.text; chipEl.title = info.title; }
      }
      // Keyed by hex, so one bit pattern can never borrow another's primary decode in the cross-SM panel.
      ed.container._primarySass = our && !our.err && our.text != null ? { hex, sass: our.text } : null;
      paintExactRwRow(ed.container, our && our.vk,
                      our && !our.err ? our.text : null);
      paintF2fpDecodeRow(ed.container, our && our.vk, hex,
                         our && !our.err ? our.text : null,
                         () => seq === lifecycle.version('decode'));
      if (state.crossSmDecode) scheduleCrossSm(ed.container, hex, seq);
      else removeCrossSmPanel(ed.container);
      // What Inline SASS formats: nvdisasm's text of these exact bits, and ours beside it.
      ed.container._settled = { hex, vk: (our && our.vk) || null,
        ourText: our && !our.err && our.text != null ? our.text : null,
        nvText: nv && !nv.err && nv.text != null ? nv.text : null, nvErr: nv && nv.err ? (nv.msg || 'rejected') : null,
        nvOff: (nv && nv.off) || null };
      if (ed.container._inlinePopRefresh) ed.container._inlinePopRefresh();
      // For composing surfaces (X-ray).
      if (ed.container._onDecodeSettle) {
        try {
          ed.container._onDecodeSettle({
            hex,
            vk: (our && our.vk) || null,
            ourText: (our && our.text) != null ? our.text : null,
            nvText: (nv && nv.text) != null ? nv.text : null,
          });
        } catch (err) { console.warn('onDecodeSettle hook failed:', err); }
      }
      const timing = decodeTimingTitle(ourMs, nvMs);
      uniRow.title = timing; ourRow.title = timing; nvRow.title = timing;
      releaseHostHeight();
    };
    // 'high' priority: the interactive path jumps ahead of cold panel requests.
    decodeRequests.decode(body).then(lifecycle.guard(d => {
      ourMs = nowMs() - tSent;
      if (seq !== lifecycle.version('decode')) return;
      if (d.ok && d.matched) our = { text: d.sass, err: false, vk: d.vk };
      else if (d.ok && d.deferred) our = { text: null, err: true,
        msg: `(deferred district ${d.deferred.shape}: ${d.deferred.reason} — ${d.deferred.doc})` };
      else if (d.ok) our = { text: null, err: true, noRoute: true, msg: '(no schema variant matches these bits)' };
      else our = { text: null, err: true, msg: 'error: ' + (d.error || 'unknown') };
    })).catch(lifecycle.guard(e => {
      ourMs = nowMs() - tSent;
      if (seq !== lifecycle.version('decode')) return;
      our = { text: null, err: true, msg: 'request failed: ' + e.message };
    })).finally(settle);
    decodeRequests.disasm(body).then(lifecycle.guard(d => {
      nvMs = nowMs() - tSent;
      if (seq !== lifecycle.version('decode')) return;
      if (d.ok) nv = { text: d.sass || '(empty)', err: false };
      // nvdisasm off on a shared studio is no failure: its sentence stands in the nvdisasm row as plain text.
      else if (offSentence(d)) nv = { text: null, err: false, msg: offSentence(d), off: offSentence(d) };
      else nv = { text: null, err: true, msg: 'error: ' + (d.error || 'unknown') };
    })).catch(lifecycle.guard(e => {
      nvMs = nowMs() - tSent;
      if (seq !== lifecycle.version('decode')) return;
      nv = { text: null, err: true, msg: 'request failed: ' + e.message };
    })).finally(settle);
    // Independent of the decode settle so it never blocks or flashes it.
    if (wantAttest) {
      // order=ic: without it the cuobjdump-first parse can attest the byte-swapped variant.
      lifecycle.fetch('/api/attest?hex=' + hex + '&order=ic' + archQuery(),
            { priority: 'low' }).then(lifecycle.guard(r => r.json())).then(lifecycle.guard(d => {
        if (seq !== lifecycle.version('decode')) return;
        renderAttestDecodeRow(attRow, d);
        decorateFieldOptionsReal(ed.container._fieldHost || ed.container, d);
        paintedAtt = true;
        releaseHostHeight();
      })).catch(lifecycle.guard(() => {
        if (seq !== lifecycle.version('decode')) return;
        attRow.hidden = true;
        paintedAtt = true;
        releaseHostHeight();
      }));
    }
  }, 140);
}

// Chosen synchronously: a schema-bound CUDA-certified default is the only safe pick; legacy bundles keep
// the samples fallback until /api/witness certifies it. Else 0n and the async witness fills.
function buildEditorSeed(v) {
  let sampleIc = 0n;
  let seededFromCertified = false;
  let selectedDefaultCandidate = false;
  const certifiedIc = certifiedWitnessIc(v);
  if (certifiedIc != null) {
    sampleIc = certifiedIc;
    seededFromCertified = true;
    selectedDefaultCandidate = true;
  }
  if (!seededFromCertified && sampleIc === 0n) {
    // A redirected row can carry a word that no longer routes here.
    const s = state.samples?.[bitSampleKey(v)];
    if (s && s.sample_ic) {
      try {
        sampleIc = BigInt(s.sample_ic);
        selectedDefaultCandidate = true;
      } catch {}
    }
  }
  return { ic: sampleIc, fromCertified: seededFromCertified,
           isDefaultCandidate: selectedDefaultCandidate };
}

// Readout rows are filled by the settle; restoreDecodeState puts the previous paint back.
function bitEditorShellHtml(view) {
  return `
    <div class="bitlayout-table-wrap">
      <div class="hex-row">
        <input class="hex-edit hex-val-full" data-which="full" spellcheck="false"
               autocomplete="off" value="0x${view.hexHi}${view.hexLow}"
               title="128-bit instruction as one big-endian number (hi||lo). Editable: paste nvdisasm/NSight 0x… word pairs (read lo||hi), 32 plain hex chars (read as shown), cuobjdump byte rows or hexdumps. Enter or blur applies. A format that does not name its byte order is auto-picked against the schema; unmatched input loads as raw bits.">
        <button class="btn-reset hex-copy" id="btnHexCopy" data-copy="0x${view.hexHi}${view.hexLow}" title="Copy the 128-bit hex">⧉</button>
        <div class="hex-actions">
          <span class="decode-match-pill" id="decodeMatch" title="Our schema decode vs nvdisasm for these exact bits">…</span>
          <span class="route-mismatch-chip" id="routeMismatch" hidden></span>
          <button class="btn-reset" id="btnReset">Reset</button>
          <button class="btn-reset" id="btnRand" title="Set the editable fields to a random schema-legal combination, skipping INVALID modifiers. Schema-legal means the decoder accepts it, not that it is verified on silicon.">🎲 Random</button>
          <button class="btn-reset" id="btnRandBits" title="Flip a few random bits of the current instruction. The result may be an invalid encoding.">🎲 Bits</button>
          <button class="btn-reset" id="btnGenerated" ${view.generated ? '' : 'hidden disabled'} title="Load a schema example checked with nvdisasm. This is an illustration for the bit editor.">Example</button>
          <button class="btn-reset" id="btnRandSample" title="Sample an observed 16-byte encoding of this variant.">🎲 Sample</button>
          <button class="btn-reset" id="btnAssembleSass" title="Add this decode as the last line of the SASS Static Check, which assembles it back to bytes. Edit it there.">⇄<span class="btn-label"> Assemble SASS</span></button>
          <button class="btn-reset" id="btnInlineSass" aria-haspopup="dialog" aria-expanded="false" title="Show nvdisasm's text of these bits as a CUDA Explorer __sass__ line or block, with a Copy button">❐<span class="btn-label"> Show Inline SASS ▾</span></button>
          <button class="btn-reset" id="btnSearchCorpus" title="Find examples of this instruction in Corpus Search, allowing any registers.">⌕<span class="btn-label"> Find examples</span></button>
          ${!view.showXray ? '' : `<button class="btn-reset" id="btnToXray" title="Open these bits in X-ray: per-bit anatomy and the routing competition, with every candidate variant and why it qualified or was eliminated">✚<span class="btn-label"> X-ray</span></button>`}
          <button class="btn-share" id="btnShare" title="The link keeps this exact bit state">Copy link</button>
        </div>
      </div>
      ${(() => {
        const m = witnessChannelNotice(view.seedVerified,
          state.witnessDefaults, state.witnessDefaultsStatus);
        // nvdisasm off on a shared studio (the witness channel's status, or the live witness's answer) is
        // information, not a warning.
        const off = view.seedVerified ? null : view.seedOff || (state.witnessDefaultsStatus === 'off' ? m : null);
        if (off) return `<div class="witness-channel-warn off">${escapeHtml(off)}</div>`;
        return m ? `<div class="witness-channel-warn" title="The editor seed is not verified yet. The live witness check can verify or replace it.">⚠ ${escapeHtml(m)}</div>` : '';
      })()}
      <div class="bitlayout-halves">
        ${view.bands.map((h) => `
          <table class="bitlayout-table">
            <tr class="axis-row">${h.axisCells.join('')}</tr>
            <tr class="label-row">${h.labelRow.join('')}</tr>
            <tr class="bit-row">${h.bitRow.join('')}</tr>
          </table>`).join('')}
      </div>
      <!-- Live oracle comparison: our REAL Python decoder (server-side,
           against the LIVE schema this server loaded — no JS reimpl, so a
           schema change shows up the instant the server reloads it) next to
           nvdisasm's ground truth. Both fire on every bit/field/variant
           change, concurrently and non-blocking; each pane fills in when it
           resolves. -->
      <div class="decoded-block">
        <!-- Unified line shown ONLY when our decode == nvdisasm: a single
             green "decode:" with no second pane, no match tick, no ctrl line
             (the control bits are already in the bit view above). -->
        <div class="decoded-row unified-row" id="decodedUnified" hidden>
          <span class="decoded-label">decode:</span><span class="decoded-value">…</span>
        </div>
        <!-- Both panes + the ctrl line are revealed ONLY on a mismatch, with
             the differing tokens highlighted so the disagreement is obvious. -->
        <div class="decoded-row schema-row" id="decodedLine" hidden>
          <span class="decoded-label">our decode:</span><span class="decoded-value">…</span>
        </div>
        <div class="decoded-row nvdisasm-row" id="nvdisasmLine" hidden>
          <span class="decoded-label">nvdisasm:</span><span class="decoded-value">…</span>
        </div>
        <div class="decoded-row ctrl-row" id="decodedCtrl" hidden>
          <span class="decoded-label">ctrl:</span><code class="copyable ctrl-copy decoded-value" data-copy="${view.ctrlStr}">${view.ctrlStr}</code>
        </div>
        <div class="decoded-row decoded-rw-row" id="decodedRw" hidden>
          <span class="decoded-label">registers:</span><span class="decoded-value"></span>
        </div>
        <!-- Real-compiler attestation for THESE exact bits: the routed
             variant's per-arch verdict + this exact modifier combination's
             own per-arch verdict (variant corpus-safe + combo oracle-only is
             a common, important answer). Filled by an extra /api/attest?hex=
             beside the decode; hidden entirely when attestation is absent. -->
        <div class="decoded-row att-row" id="decodedAttest" hidden>
          <span class="decoded-label">corpus:</span><span class="decoded-value">…</span>
        </div>
        <!-- F2FP layer model: the Layer 2 compound alias for these exact
             bits as a first-class field, plus the taxonomy chips
             (ILLEGAL / COUPLED / ALIAS / ELIDED). Filled by /api/f2fp
             beside the decode; hidden entirely on an arch or opcode with no
             measured layer artifact, which is most of the fleet. -->
        <div class="decoded-row f2fp-row" id="decodedF2fp" hidden>
          <span class="decoded-label">f2fp:</span><span class="decoded-value">…</span>
        </div>
      </div>
      <div class="field-editor">
        <div class="field-editor-title">Edit fields directly</div>
        ${view.fieldRows}
        ${view.anyReservedOpts ? `<div class="field-editor-foot"><label class="opt-hide-toggle" title="Hides reserved or underived values (INVALID, UNKNOWN, ???) from the dropdowns. The current value always stays."><input type="checkbox" id="hideBadOpts"${HIDE_BAD_OPTS ? ' checked' : ''}> hide reserved (?/INVALID)</label></div>` : ''}
      </div>
  </div>`;
}

function icApplyField(st, start, len, val) {
  const mask = ((1n << BigInt(len)) - 1n) << BigInt(start);
  const shifted = (BigInt(val) & ((1n << BigInt(len)) - 1n)) << BigInt(start);
  st.ic = (st.ic & ~mask) | shifted;
}
// LSB first.
function icApplyBitsList(st, bitsList, val) {
  let bigVal = BigInt(val);
  let shift = 0n;
  for (const [s, ln] of bitsList) {
    const piece = (bigVal >> shift) & ((1n << BigInt(ln)) - 1n);
    icApplyField(st, s, ln, Number(piece));
    shift += BigInt(ln);
  }
}

// Two groups can share start:len, so the groupKey keeps caches from cross-writing.
function fieldRowKey(f) { return `${f.groupKey || 'f'}@${f.start}:${f.len}`; }
// Memoized so the render branch and the count line agree.
function fieldFacetsFor(ctx, f, opts) {
  const k = fieldRowKey(f);
  if (!ctx.facetMemo.has(k)) ctx.facetMemo.set(k, comboBuildFacets(opts, HIDE_BAD_OPTS));
  return ctx.facetMemo.get(k);
}

// Picker taxonomy, in order: factored giant table (one picker per verified axis); context-gated to nothing
// (disabled, never the unsliced table); big or compound (combo + facets); ordinary table (<select>); no
// table (project another render source's joint table onto these bits).
function buildFieldRowHtml(f, ctx) {
  const fieldLabel = escapeHtml(f.label);
  const v = f.bitsList ? readBitsList(ctx.st.ic, f.bitsList) : Number(ctx.st.ic >> BigInt(f.start) & ((1n << BigInt(f.len)) - 1n));
  // Millions of option objects per render was the lock-up.
  const fEntry = f.bitsList && f.meta && f.meta.values ? factoredForGroup(state.arch, ctx.st.v?.key, f.bitsList) : null;
  let opts = fEntry ? null : fieldOptions(f);
  // Overlapping windows: only rows consistent with the shared bits' current values; empty disables it.
  const sharedCtx = fieldSharedBits(f, ctx.st.regions);
  const optsTotal = opts ? opts.length : 0;
  const gate = fEntry ? { opts: null, ctxGated: false, ctxEmpty: false } : applyContextGate(opts, sharedCtx, ctx.st.ic);
  opts = gate.opts;
  const { ctxGated, ctxEmpty } = gate;
  if (!ctx.anyReservedOpts && opts && opts.some(o => o.reserved)) ctx.anyReservedOpts = true;
  // A value legal alone may be illegal with other field bits: each candidate is checked against the
  // cross-probe's truth table over the modifier-control bits.
  const j = ctx.st.v.joint_legality;
  // Huge tables get the combo, not a dropdown.
  if (opts && opts.length <= 400 && j && j.illegal_packed && j.control_bits) {
    const illegal = new Set(j.illegal_packed);
    for (const o of opts) {
      if (o.seen === 'illegal') continue;
      let probe = ctx.st.ic;
      if (f.bitsList) {
        let shift = 0;
        for (const [st, ln] of f.bitsList) {
          for (let i = 0; i < ln; i++) {
            const mask = 1n << BigInt(st + i);
            probe &= ~mask;
            if ((o.value >> (shift + i)) & 1) probe |= mask;
          }
          shift += ln;
        }
      } else {
        for (let i = 0; i < f.len; i++) {
          const mask = 1n << BigInt(f.start + i);
          probe &= ~mask;
          if ((o.value >> i) & 1) probe |= mask;
        }
      }
      let packed = 0n;
      for (let i = 0; i < j.control_bits.length; i++) { packed |= ((probe >> BigInt(j.control_bits[i])) & 1n) << BigInt(i); }
      if (illegal.has(Number(packed))) o.seen = 'illegal';
    }
  }
  const bitsAttr = f.bitsList ? ` data-bitslist="${escapeHtml(JSON.stringify(f.bitsList))}"` : '';
  const bitsRange = fmtBitsRange(f);
  let select = '';
  let facetsBelow = '';
  let projNote = '';
  if (fEntry) {
    const axes = fEntry.axes || [];
    // Inert axes (every value renders nothing) get one muted chip.
    const inert = [];
    const strips = [];
    const nowToks = [];
    let nAxes = 0;
    for (let i = 0; i < axes.length; i++) {
      const ax = axes[i];
      const valMap = ax.values || {};
      const vkeys = Object.keys(valMap).map(Number).sort((a, b) => a - b);
      const allEmpty = vkeys.every(k => !(valMap[String(k)] || []).length);
      const bitsAbs = ax.bit_positions.map(p => factoredAbsBit(f.bitsList, p)).join(',');
      // An axis that never changes this group's tokens can still print through another joint table.
      let axProj = null;
      if (allEmpty) {
        if (ctx.st.v) {
          const axisWins = ax.bit_positions.map(p => [factoredAbsBit(f.bitsList, p), 1]);
          for (const tbl of overlappingValueTables(ctx.st.v, axisWins)) {
            axProj = projectJointOptions(tbl.wins, tbl.values, axisWins,
                                         ctx.st.ic);
            if (axProj) break;
          }
        }
        if (!axProj) { inert.push(bitsAbs); continue; }
      }
      nAxes++;
      const sub = factoredSubValue(v, ax.bit_positions);
      // A compound value with any placeholder part is reserved.
      const axOpts = axProj ? axProj.opts : vkeys.map(k => {
        const toks = valMap[String(k)] || [];
        const rsv = toks.some(t => placeholderKind(t)) ? 'reserved' : '';
        return { value: k, label: toks.length ? '.' + toks.join('.') : '(none)',
                 seen: 'none', reserved: rsv };
      });
      if (axOpts.some(o => o.reserved)) ctx.anyReservedOpts = true;
      const curAx = axOpts.find(o => o.value === sub);
      if (!axProj && curAx && curAx.label !== '(none)') nowToks.push(curAx.label);
      const key = `${fieldRowKey(f)}:ax${i}`;
      const axFacets = comboBuildFacets(axOpts, HIDE_BAD_OPTS);
      const positions = ax.bit_positions.slice();
      const packedNow = () => f.bitsList ? readBitsList(ctx.st.ic, f.bitsList)
        : Number(ctx.st.ic >> BigInt(f.start) & ((1n << BigInt(f.len)) - 1n));
      ctx.pickerReg.set(key, { opts: axOpts, facets: axFacets,
                           curVal: () => factoredSubValue(packedNow(), positions),
                           write: (o) => {
        const cur = packedNow();
        let next = cur >>> 0;
        for (let p = 0; p < positions.length; p++) {
          const bit = (1 << positions[p]) >>> 0;
          next = ((next & ~bit) >>> 0) | (((o.value >> p) & 1) ? bit : 0);
        }
        if (f.bitsList) ctx.applyBitsList(f.bitsList, next >>> 0);
        else ctx.applyField(f.start, f.len, next >>> 0);
      } });
      const name = `bits ${bitsAbs.split(',').length > 3 ? bitsAbs.split(',').slice(0, 2).join(',') + '…' : bitsAbs}`;
      strips.push(axFacets.length && comboWantsCombo(axOpts, axFacets)
        ? facetStripHtml(key, axOpts, sub, axFacets, name) : simplePillHtml(key, axOpts, sub, name));
    }
    if (inert.length) {
      strips.push(`<span class="field-optcount" title="Bits ${inert.join(' · ')} never change the rendered text anywhere in this table (checked over all ${fEntry.n_keys.toLocaleString()} entries). Edit them from the bitmap if needed.">+${inert.length} inert</span>`);
    }
    facetsBelow = `<span class="field-facets">${strips.join('')}</span>`;
    select = `<span class="field-factored" data-start="${f.start}" data-len="${f.len}"${bitsAttr}><code class="field-now" title="What this group prints now">${escapeHtml(nowToks.join('') || '(none)')}</code><span
      class="field-optcount" title="The ${fEntry.n_keys.toLocaleString()}-entry enumerated table factors into ${nAxes} independent field${nAxes === 1 ? '' : 's'} (lossless re-encoding verified by tools/factor_flat_groups.py). The schema keeps the flat table; this split is display-only.">⊞ ${nAxes}</span></span>`;
  } else if (ctxEmpty) {
    // No learned row matches the shared bits: any pick would rewrite sibling bits.
    const owners = [...new Set(sharedCtx.map(s => s.owner))].join(', ');
    select = `<span class="field-select-wrap"><select class="field-select ctx-empty" disabled aria-label="${fieldLabel}: named value"
      data-start="${f.start}" data-len="${f.len}"${bitsAttr}
      title="None of the ${optsTotal} learned values matches the current shared bits ${sharedCtx.map(s => s.bit).join(',')} (owned by ${escapeHtml(owners)}). The unsliced table is never offered: a pick from it would rewrite those bits. Change ${escapeHtml(owners)}, or edit the value or bits directly, to re-slice.">
      <option selected>(no named value in this context)</option>
    </select><span class="field-optcount" title="0 of ${optsTotal} learned rows match the current shared-bit context">0/${optsTotal}</span></span>`;
  } else if (opts && comboWantsCombo(opts, fieldFacetsFor(ctx, f, opts))) {
    // Big or compound: facets plus the searchable combo, never a bare <select>.
    const facets = fieldFacetsFor(ctx, f, opts);
    ctx.bigOptCache.set(fieldRowKey(f), opts);
    const curOpt = opts.find(o => o.value === v) || null;
    // meta.values alone misses operand fields.
    const curTok = curOpt ? curOpt.label : comboDisplayToken(f.meta?.values?.[String(v)]);
    const visibleN = comboVisibleOptions(opts, '', v, HIDE_BAD_OPTS).length;
    const reservedN = opts.filter(o => o.reserved && o.value !== v).length;
    const countText = comboCountText(visibleN, opts.length,
                                     HIDE_BAD_OPTS ? reservedN : 0);
    const key = fieldRowKey(f);
    ctx.pickerReg.set(key, { opts, facets,
      curVal: () => f.bitsList ? readBitsList(ctx.st.ic, f.bitsList) : Number(ctx.st.ic >> BigInt(f.start) & ((1n << BigInt(f.len)) - 1n)),
      write: (o) => {
        if (f.bitsList) ctx.applyBitsList(f.bitsList, o.value);
        else ctx.applyField(f.start, f.len, o.value);
      } });
    const facetHtml = facets.length ? `<span class="field-facets">${facetStripHtml(key, opts, v, facets, '')}</span>` : '';
    facetsBelow = facetHtml;
    select = `<span class="field-combo"><span class="field-combo-main"><input class="field-combo-input" type="text" aria-label="${fieldLabel}: named value"
      data-start="${f.start}" data-len="${f.len}" data-key="${escapeHtml(key)}"${bitsAttr}
      value="${escapeHtml(curTok)}"
      placeholder="⌕ ${countText}"
      spellcheck="false" autocomplete="off"
      title="Type to filter: Enter applies the highlighted or exact token, ↑/↓ move, ▾ opens the full list.${curOpt == null ? ' The current value is not in the learned table.' : ''}${HIDE_BAD_OPTS && reservedN ? ' Reserved values (???, INVALID, UNKNOWN) are hidden; the toggle at the foot of the editor shows them.' : ''}"><button
      type="button" class="field-combo-btn" tabindex="-1"
      aria-label="Open the value list">▾</button><span
      class="field-optcount" title="${countText} for this field${HIDE_BAD_OPTS && reservedN ? ' (reserved values hidden by the toggle at the foot of the editor)' : ''}">${visibleN.toLocaleString()}${HIDE_BAD_OPTS && reservedN ? `<span class="fc-hidden-n">/${opts.length.toLocaleString()}</span>` : ''}</span></span></span>`;
  } else if (opts && opts.length) {
    const current = opts.find(o => o.value === v);
    const extra = current ? '' : `<option value="${v}" selected>${v} (?)</option>`;
    select = `<span class="field-select-wrap"><select class="field-select" aria-label="${fieldLabel}: named value" data-start="${f.start}" data-len="${f.len}"${bitsAttr}>
      ${extra}${opts.filter(o => !HIDE_BAD_OPTS || o.value === v || !o.reserved).map(o => {
        // 'this' plain; 'sibling' italic; 'none' italic + dim (legal, unseen); 'illegal' struck + disabled.
        const cls = [o.seen === 'sibling' ? 'opt-sibling' : o.seen === 'illegal' ? 'opt-illegal' : o.seen === 'none' ? 'opt-unseen' : '',
                   o.reserved ? 'opt-rsv' : ''].filter(Boolean).join(' ');
        const attrs = (cls ? ` class="${cls}"` : '') + (o.seen === 'illegal' ? ' disabled' : '');
        return `<option value="${o.value}"${attrs}${o.value === v ? ' selected' : ''}>${escapeHtml(o.label)}</option>`;
      }).join('')}
    </select><span class="field-optcount" title="${opts.length} named value${opts.length === 1 ? '' : 's'} for this field${ctxGated ? ` (context-gated from ${optsTotal})` : ''}">${opts.length}${ctxGated ? `/${optsTotal}` : ''}</span></span>`;
  } else {
    // No value table of its own (*_inert groups): project another source's joint table under the current context.
    let proj = null;
    let projSrc = null;
    let subPills = '';
    if (ctx.st.v) {
      const ownWins = f.bitsList || [[f.start, f.len]];
      const tables = overlappingValueTables(ctx.st.v, ownWins);
      for (const t of tables) {
        proj = projectJointOptions(t.wins, t.values, ownWins, ctx.st.ic);
        if (proj) { projSrc = t; break; }
      }
      if (!proj) {
        // No single table indexes the whole window: a picker per table, leftovers named text-inert.
        const covered = new Set();
        const pills = [];
        for (let ti = 0; ti < tables.length; ti++) {
          const t = tables[ti];
          const sub = intersectOwnWindows(ownWins, t.wins);
          if (!sub.length || sub.some(w => covered.has(w[0]))) continue;
          const p = projectJointOptions(t.wins, t.values, sub, ctx.st.ic);
          if (!p) continue;
          for (const w of sub) covered.add(w[0]);
          if (p.opts.some(o => o.reserved)) ctx.anyReservedOpts = true;
          const key = `${fieldRowKey(f)}:proj${ti}`;
          const subWins = sub.slice();
          ctx.pickerReg.set(key, { opts: p.opts, facets: [],
            curVal: () => readBitsList(ctx.st.ic, subWins),
            write: (o) => { ctx.applyBitsList(subWins, o.value); } });
          const cur2 = readBitsList(ctx.st.ic, subWins);
          pills.push(simplePillHtml(key, p.opts, cur2,
            `bits ${sub.map(w => w[0]).join(',')} → ${t.label}`));
        }
        if (pills.length) {
          const rest = windowsToBits(ownWins).filter(b => !covered.has(b));
          if (rest.length) {
            pills.push(`<span class="field-optcount" title="No render source's value table reads bits ${rest.join(',')}, so no value changes the decoded text (the live decode below shows it). Silicon behavior of unusual patterns is a separate question.">+${rest.length} bit${rest.length === 1 ? '' : 's'} no text effect</span>`);
          }
          subPills = `<span class="field-facets">${pills.join('')}</span>`;
        }
      }
    }
    if (proj) {
      if (proj.opts.some(o => o.reserved)) ctx.anyReservedOpts = true;
      const curP = proj.opts.find(o => o.value === v);
      const extraP = curP ? '' : `<option value="${v}" selected>${v} (?)</option>`;
      const srcTip = `These bits have no modifier table of their own but index ${projSrc.label}, a joint table shared with other bits. The options are that table sliced to the current values of its other bits; a value with no row prints nothing. Changing the shared bits (for example the dtype facets) re-slices them.`;
      projNote = `<span class="field-ctx-note" title="${escapeHtml(srcTip)}">(via ${escapeHtml(projSrc.label)})</span>`;
      select = `<span class="field-select-wrap"><select class="field-select" aria-label="${fieldLabel}: named value" data-start="${f.start}" data-len="${f.len}"${bitsAttr}>
        ${extraP}${proj.opts.filter(o => !HIDE_BAD_OPTS || o.value === v || !o.reserved).map(o =>
          `<option value="${o.value}"${o.reserved ? ' class="opt-rsv"' : ''}${o.value === v ? ' selected' : ''}>${escapeHtml(o.label)}</option>`).join('')}
      </select><span class="field-optcount" title="${escapeHtml(`${proj.rows} row${proj.rows === 1 ? '' : 's'} of the ${projSrc.label} joint table match the current context`)}">${proj.rows}</span></span>`;
    } else if (subPills) {
      facetsBelow = subPills;
      select = '<span class="field-select-empty"></span>';
    } else if (/(^|_)inert$/.test(String(f.meta && f.meta.role || ''))) {
      select = `<span class="field-optcount field-inert-note" title="The schema split pooled these bits as inert: no value changes the decoded text in this context (the live decode below shows it for any value you set). Silicon behavior of unusual patterns is a separate question; see the silicon evidence panel.">(no text effect here)</span>`;
    } else { select = '<span class="field-select-empty"></span>'; }
  }
  // Decimal, or hex once the reader typed 0x.
  const fmtKey = `${f.start}:${f.len}`;
  const fmt = ctx.st.fieldFmt[fmtKey] || (f.len >= 12 ? 'hex' : 'dec');
  const displayVal = fmt === 'hex' ? `0x${v.toString(16)}` : fmt === 'bin' ? `0b${v.toString(2)}` : String(v);
  const altHint = fmt === 'hex' ? `${v}` : `0x${v.toString(16)}`;
  const derived = f.meta?.derivedSentinels || [];
  const derivedDescriptions = derived.map(x => {
    const max = 2 ** f.len - 1;
    const sentinel = x.value === max ? ({ R: 'RZ', UR: 'URZ', P: 'PT', UP: 'UPT' }[f.meta?.operandKind] || x.value) : x.value;
    const token = x.tokens.map(t => '.' + t).join('');
    return { short: `${sentinel}(${x.value}) → ${token}`,
             full: `value ${sentinel}(${x.value}) selects pseudo-op ${token}` };
  });
  const derivedNote = derivedDescriptions.length
    ? `<span class="field-derived-note" title="${escapeHtml(derivedDescriptions.map(x => x.full).join(' · '))} · operand metadata, not another editable bit field">↳ ${derivedDescriptions.map(x => escapeHtml(x.short)).join(' · ')}</span>` : '';
  const ctxNote = ctxEmpty
    ? `<span class="field-ctx-note ctx-empty">(no rows in context)</span>`
    : ctxGated
    ? `<span class="field-ctx-note" title="Bits ${sharedCtx.map(s => s.bit).join(',')} are owned by ${escapeHtml([...new Set(sharedCtx.map(s => s.owner))].join(', '))}. This table is indexed jointly over them, so only the ${opts.length} of ${optsTotal} rows that match their current values are listed. A pick never rewrites the other selector; changing it re-slices this list.">(context-gated)</span>`
    : '';
  return `<div class="field-row" data-start="${f.start}" data-len="${f.len}"${bitsAttr}>
    <span class="field-label ${f.cls}">${fieldLabel}${ctxNote}${projNote}${derivedNote}</span>
    <input class="field-edit" type="text" inputmode="numeric" aria-label="${fieldLabel}: raw value"
           value="${displayVal}" data-start="${f.start}" data-len="${f.len}"${bitsAttr}
           spellcheck="false" autocomplete="off"
           title="${f.len}-bit value: accepts 42, 0x2a or 0b101010">
    ${select}
    <span class="field-hint" title="Bit range · the value in the other base">${bitsRange} · ${altHint}</span>
    ${facetsBelow}
  </div>`;
}

  // Segment[0] contributes the LSB, as in schema_decode._group_value.
function readBitsList(ic, bitsList) {
  let v = 0n, shift = 0n;
  for (const [st, ln] of bitsList) {
    const mask = (1n << BigInt(ln)) - 1n;
    v |= ((ic >> BigInt(st)) & mask) << shift;
    shift += BigInt(ln);
  }
  return Number(v);
}

  // Constant slots are fixed chips; varying facets are small selects (count 0 = closest legal).
function facetStripHtml(key, opts, curVal, facets, name) {
  if (!facets || !facets.length) return '';
  const curOpt = opts.find(o => o.value === curVal) || null;
  const sel = comboFacetSelection(facets, curOpt ? curOpt.label : '');
  const choices = comboFacetChoices(opts, facets, sel, HIDE_BAD_OPTS);
  const pills = facets.map((fc, i) => {
    if (fc.constant) {
      // The current row may be one the hide toggle removed, so it does not print this slot's token.
      if (sel[i] !== fc.tokens[0]) {
        return `<span class="ffc ffc-const opt-rsv" title="Every visible value of this table prints .${escapeHtml(fc.tokens[0])} here; the current value, hidden by the reserved-values toggle, prints ${escapeHtml(sel[i] ? '.' + sel[i] : 'nothing')}">${escapeHtml(sel[i] ? '.' + sel[i] : '(none)')} (hidden)</span>`;
      }
      return `<span class="ffc ffc-const" title="Every legal value of this table prints .${escapeHtml(fc.tokens[0])} in this slot: fixed, not a choice">.${escapeHtml(fc.tokens[0])}</span>`;
    }
    const single = fc.kind === 'opt' && fc.tokens.length === 1;
    const fname = fc.kind === 'core' ? `slot${fc.slot}`
      : single ? '' : fc.tokens.slice(0, 3).join('/') + (fc.tokens.length > 3 ? '/…' : '');
    // A reserved current value has no choice in the list and the browser would show the first option.
    const curShown = choices[i].some(c => c.token === sel[i]);
    const optsHtml = (curShown ? '' :
        `<option value="${escapeHtml(sel[i])}" selected disabled class="opt-rsv" title="Hidden by the reserved-values toggle">${escapeHtml(sel[i] ? '.' + sel[i] : '(none)')} (hidden)</option>`)
      + choices[i].map(c => {
      const label = c.token === '' ? (single ? `(no ${fc.tokens[0]})` : '(none)') : '.' + c.token;
      const cur = c.token === sel[i];
      const far = c.count === 0 && !cur;
      const tip = far
        ? `No legal value has ${label} with the other current tokens. Picking it jumps to the closest value that has it, and the other fields follow.`
        : `${c.count.toLocaleString()} legal value${c.count === 1 ? '' : 's'} with ${label} and the other current tokens`;
      return `<option value="${escapeHtml(c.token)}"${cur ? ' selected' : ''}${far ? ' class="ffc-far"' : ''} title="${escapeHtml(tip)}">${escapeHtml(label)}${far ? ' ≈' : ''}</option>`;
    }).join('');
    const tip = fc.kind === 'core'
      ? `Core token slot ${fc.slot} of this table's values (${fc.tokens.length} tokens seen here). Every choice writes a real value's bits.`
      : single ? `Optional token .${fc.tokens[0]}: present in some values of this table, absent in others`
        : `Optional slot (${fc.tokens.join(' / ')}): one of these or none`;
    return `<label class="ffc" title="${escapeHtml(tip)}">${fname ? `<span class="ffc-name">${escapeHtml(fname)}</span>` : ''}<select class="ffc-select" data-key="${escapeHtml(key)}" data-facet="${i}">${optsHtml}</select></label>`;
  }).join('');
  const nVar = facets.filter(fc => !fc.constant).length;
  return `<span class="ffc-group">${name ? `<span class="ffc-axis-name">${escapeHtml(name)}</span>` : ''}${pills}<span class="field-optcount ffc-note" title="This ${opts.length.toLocaleString()}-value table is compound (several tokens per value) and its legal set is not a full cross-product, so it cannot split into independent schema fields. The facets are read from the table: each choice is a legal value, ≈ marks a choice that also changes other fields, and a plain chip is a slot that never varies here.">⊞ ${nVar} facet${nVar === 1 ? '' : 's'}</span></span>`;
}

function simplePillHtml(key, opts, curVal, name) {
  const shown = comboVisibleOptions(opts, '', curVal, HIDE_BAD_OPTS);
  const hidden = opts.length - shown.length;
  const cur = opts.find(o => o.value === curVal);
  const extra = cur ? '' : `<option value="${curVal}" selected>${curVal} (?)</option>`;
  const optHtml = extra + shown.map(o => `<option value="${o.value}"${o.value === curVal ? ' selected' : ''}${o.seen === 'illegal' ? ' disabled class="opt-illegal"' : o.reserved ? ' class="opt-rsv"' : ''}>${escapeHtml(o.label)}</option>`).join('');
  return `<span class="ffc-group">${name ? `<span class="ffc-axis-name">${escapeHtml(name)}</span>` : ''}<label class="ffc"><select class="ffc-select ffc-plain" data-key="${escapeHtml(key)}" title="${comboCountText(shown.length, opts.length, hidden)}">${optHtml}</select></label>${hidden ? `<span class="field-optcount" title="${comboCountText(shown.length, opts.length, hidden)} (reserved values hidden by the toggle at the foot of the editor)">${shown.length}<span class="fc-hidden-n">/${opts.length.toLocaleString()}</span></span>` : ''}</span>`;
}
// Carried across renderDetail so the Decode band never blanks.
let _carriedDecodeCap = null;
function carryDecodeCapture(cap) { _carriedDecodeCap = cap; }


// `opcodeEditable` only in X-ray.
function buildBitBandHtml(st, loBit, hiBit, opcodeEditable) {
  const axisCells = [];
  for (let i = loBit; i < hiBit; i++) { axisCells.push(`<td class="axis">${i % 8 === 0 ? i : (i % 4 === 0 ? '·' : '')}</td>`); }
  const labelRow = [];
  const bitRow = [];
  let i = loBit;
  while (i < hiBit) {
    const r = st.regions[i];
    let span = 1;
    while (i + span < hiBit && st.regions[i + span].groupKey === r.groupKey) span++;
    labelRow.push(`<td class="bitgrp ${r.kind}" colspan="${span}" data-label="${r.label}" data-field="${escapeHtml(r.groupKey)}" title="${r.kind} ${r.label} bits ${formatBitWindows([[r.fieldStart, r.fieldLen]])}">${r.label}</td>`);
    for (let b = i; b < i + span; b++) {
      const val = (st.ic >> BigInt(b)) & 1n;
      const isCtrl = b >= IC_BITS;
      const rg = st.regions[b];
      let tip = `bit ${b}`;
      if (rg.kind === 'ctrl') tip += ' · control code';
      else if (rg.kind === 'reserved') tip += ' · reserved';
      else {
        const fieldLen = rg.fieldLen;
        const posInField = b - rg.fieldStart;
        tip += ` · ${rg.label || rg.kind}`;
        if (fieldLen > 1) { tip += ` [bit ${posInField} of ${fieldLen}-bit field at ${formatBitWindows([[rg.fieldStart, fieldLen]])}]`; }
        const fieldVal = Number((st.ic >> BigInt(rg.fieldStart)) & ((1n << BigInt(fieldLen)) - 1n));
        tip += ` · field = ${fieldVal} (0x${fieldVal.toString(16)})`;
        const sent = rg.meta?.derivedSentinels?.filter(x => x.value === fieldVal) || [];
        if (sent.length) { tip += ` · operand sentinel selects pseudo-op ${sent.flatMap(x => x.tokens).map(x => '.' + x).join(' ')}`; }
        if (rg.meta?.flag) {
          tip += ` · ${flagCompatSummary(rg.meta.flagCompat)}`;
          if (rg.meta.flagCompat?.status === 'opcode-routing' ||
              rg.meta.flagCompat?.status === 'unmodeled-structural') {
            tip += ' · NOT a modifier of this variant';
          }
        }
        if (rg.meta?.branchTarget) { tip += ` · ${branchTargetTip(rg.meta.branchTarget, st.ic)}`; }
        if (rg.sharedWith?.length) { tip += ` · SHARED bit — also indexed by ${rg.sharedWith.map(s => s.label || s.kind).join(', ')}`; }
      }
      const isOpcode = rg.kind === 'opcode';
      const isIgnored = rg.ignored;
      if (isIgnored) tip += ' · ignored by nvdisasm in this context';
      if (isOpcode && opcodeEditable) tip += ' · toggling it re-routes to another variant';
      const cellText = Number(val);
      const sharedAttr = rg.sharedWith?.length ? ` data-shared="${escapeHtml(rg.sharedWith.map(s => s.groupKey).join(' '))}"` : '';
      bitRow.push(`<td class="bit ${rg.kind}${isCtrl ? ' ctrl' : ''}${isOpcode ? ' readonly' : ''}${isIgnored ? ' ignored-bit' : ''}${sharedAttr ? ' bit-shared' : ''}" data-bit="${b}" data-field="${escapeHtml(rg.groupKey)}"${sharedAttr} title="${tip}">${cellText}</td>`);
    }
    i += span;
  }
  return { axisCells, labelRow, bitRow };
}

function renderBitLayout(container, v, decodeHost = null, fieldHost = null) {
  const lifecycle = new Lifetime(container, viewerLifetime);
  const sendJson = (path, body, timeoutMs = 10000, priority = 'auto') => postJson(path, body, timeoutMs, priority, lifecycle);
  const decodeRequests = decoderRequests(sendJson);
  const decodeChunkAuto = chunk => decodeHexChunk(chunk, sendJson, archBody());

  const seed = buildEditorSeed(v);
  const pinnedIc = container.id === 'detailBitlayout' ? labPin() : null;
  let sampleIc = pinnedIc !== null ? pinnedIc : seed.ic;
  const seededFromCertified = seed.fromCertified;
  const selectedDefaultCandidate = seed.isDefaultCandidate;
  // No corpus ground truth: the grid opens at 0n and /api/witness seeds a decoder-verified encoding.
  let liveVerified = false;
  // The live witness's sentence when a shared studio keeps nvdisasm off, so none could verify the seed.
  let witnessOff = null;

  const regions = buildBitRegions(v);
  const refreshFlagRegions = () => { refreshFlagRegionsIn(v, regions); };

  const state_ = { ic: sampleIc, v, regions, fieldFmt: {} };
  container._bitLayoutState = state_;
  // The lab on screen writes the page's instruction, unless it opened on it. A seed still to come is none, nor is one shown
  // while the atlas's line has no word.
  const writeInsn = () => {
    if (container.id !== 'detailBitlayout' || !container.isConnected || !labShown()) return;
    if (pinnedIc !== null) {
      const now = insnHere(), pinned = labInsn(pinnedIc);
      if (now?.vk !== pinned.vk || now.hex !== pinned.hex) setInsn(pinned);
      return;
    }
    setInsn(state_.ic !== 0n && !atlasWordless() ? labInsn(state_.ic, true) : null);
    sayNoWord();
  };
  writeInsn();
  lifecycle.own(() => {
    if (container._bitLayoutState !== state_) return;
    for (const name of ['_bitLayoutState', '_decodeSeqNow', '_crossSmRefresh', '_refreshFlagCompat', '_adoptReadyDefault', '_settled', '_seedPending']) delete container[name];
    container._decodePending = false;
    if (decodeHost) decodeHost.style.minHeight = '';
  });
  container._decodeHost = decodeHost;
  container._fieldHost = fieldHost;
  if (!factoredCache.has(state.arch)) {
    loadFactored(state.arch).then(lifecycle.guard(r => {
      if (r && container.isConnected && container._bitLayoutState === state_
          && !container.contains(document.activeElement) && !fieldHost?.contains(document.activeElement)) renderOnce();
    }));
  }
  container._setIc = (val) => {
    try { state_.ic = typeof val === 'bigint' ? val : BigInt(val); }
    catch { return; }
    renderOnce();
    persistIcToHash(state_.ic);
  };

  const hasExample = () => archCapability('variant_sample') && hasGeneratedSample(bitSampleKey(v));
  const renderOnce = () => {
    nameAddressForms(regions, state_.ic);
    // Four 32-bit bands: a 64-wide row pushed the decode lines far below the label.
    const opcodeEditable = container.id === 'xrayBitHost';
    const bands = [
      buildBitBandHtml(state_, 0, 32, opcodeEditable),
      buildBitBandHtml(state_, 32, 64, opcodeEditable),
      buildBitBandHtml(state_, 64, 96, opcodeEditable),
      buildBitBandHtml(state_, 96, BIT_WIDTH, opcodeEditable),
    ];

    const low64 = state_.ic & ((1n << 64n) - 1n);
    const hi64  = (state_.ic >> 64n) & ((1n << 64n) - 1n);
    const hexLow = low64.toString(16).padStart(16, '0');
    const hexHi  = hi64.toString(16).padStart(16, '0');

    const fields = extractFieldsFromState(state_);
    const ctx = {
      st: state_,
      bigOptCache: new Map(),
      pickerReg: new Map(),
      facetMemo: new Map(),
      applyField: (start, len, val) => icApplyField(state_, start, len, val),
      applyBitsList: (bitsList, val) => icApplyBitsList(state_, bitsList, val),
      anyReservedOpts: false,
    };
    const fieldRows = fields.map(f => buildFieldRowHtml(f, ctx)).join('');

    const ctrlStr = decodeCtrlBlock(state_.ic, state.schema?.control_code?.fields);

    // The markup is born all-hidden, so capture the current state first and restore it.
    let decodeCapture = captureDecodeState(container);
    // A fresh editor dims the carried previous-variant capture as stale.
    let decodeCarried = false;
    if (!decodeCaptureHasContent(decodeCapture) && _carriedDecodeCap) {
      decodeCapture = _carriedDecodeCap;
      decodeCarried = true;
    }
    _carriedDecodeCap = null;

    container.innerHTML = bitEditorShellHtml({
      hexHi, hexLow, bands, ctrlStr, fieldRows,
      anyReservedOpts: ctx.anyReservedOpts,
      generated: hasExample(),
      seedVerified: seededFromCertified || liveVerified,
      seedOff: witnessOff,
      showXray: container.id !== 'xrayBitHost',
    });

    // Moved, never cloned, so ids stay unique.
    if (decodeHost) {
      const block = container.querySelector('.decoded-block');
      if (block) {
        // Every re-render swaps a painted block for a hidden one: freeze the host height until the repaint.
        if (decodeHost.offsetHeight) { decodeHost.style.minHeight = decodeHost.offsetHeight + 'px'; }
        decodeHost.replaceChildren(block);
      }
    }
    const fieldScope = fieldHost || container;
    if (fieldHost) {
      const fe = container.querySelector('.field-editor');
      if (fe) fieldHost.replaceChildren(fe);
    }
    restoreDecodeState(container, decodeCapture);
    if (decodeCarried) {
      bitEditorQuery(container, '#decodedUnified')?.closest('.decoded-block')
        ?.classList.add('decode-stale');
    }
    if (decodeCapture.panel && state.crossSmDecode) {
      const blk = bitEditorQuery(container, '#decodedUnified')?.closest('.decoded-block');
      if (blk) blk.insertAdjacentElement('afterend', decodeCapture.panel);
    }

    [...new Set([...container.querySelectorAll('.hex-val.copyable, .ctrl-copy'),
     ...(decodeHost?.querySelectorAll('.ctrl-copy') || [])])].forEach(el => {
      lifecycle.listen(el, 'click', () => copyWithFlash(el, el.dataset.copy || el.textContent));
    });

    const btnHexCopy = container.querySelector('#btnHexCopy');
    if (btnHexCopy) {
      lifecycle.listen(btnHexCopy, 'click', () =>
        copyWithFlash(btnHexCopy, btnHexCopy.dataset.copy, { label: false }));
    }
    container.querySelectorAll('.hex-row button').forEach(button => {
      button.onfocus = lifecycle.guard(() => { if (button.matches(':focus-visible'))
        button.scrollIntoView({block: 'nearest', inline: 'nearest'}); });
    });
    // Commit on Enter, blur or paste, never per keystroke.
    const hexInp = container.querySelector('.hex-edit');
    if (hexInp) {
      const shownHex = `0x${hexHi}${hexLow}`;
      const reject = () => {
        hexInp.classList.add('invalid');
        lifecycle.timeout(() => hexInp.classList.remove('invalid'), 500);
        hexInp.value = shownHex;
      };
      const commit = () => {
        const raw = hexInp.value.trim();
        if (!raw || raw === shownHex || hexInp._lastCommitted === raw) return;
        hexInp._lastCommitted = raw;
        const parsed = parseHexBlob(raw);
        if (!parsed.ok || !parsed.icList.length) { reject(); return; }
        const chunk = parsed.icList[0];
        const extraNote = parsed.icList.length > 1 ? `${parsed.icList.length} instructions pasted — loaded the first` : null;
        const reqArch = state.arch;
        const mySeq = lifecycle.advance('hexCommit');
        decodeChunkAuto(chunk).catch(lifecycle.guard(() => null))
          .then(lifecycle.guard(auto => {
            if (mySeq !== lifecycle.version('hexCommit') || reqArch !== state.arch || container._bitLayoutState !== state_) return;
            const adopt = hexEditAdopt(chunk, auto);
            if (!adopt) { reject(); return; }
            container._setIc(adopt.ic);
            if (extraNote) showVariantSampleNote(container, extraNote);
          }));
      };
      lifecycle.listen(hexInp, 'keydown', (e) => {
        if (e.key === 'Enter') { e.preventDefault(); commit(); }
        else if (e.key === 'Escape') {
          if (hexInp.value !== shownHex) { e.preventDefault(); e.stopPropagation(); }
          hexInp.value = shownHex; hexInp.blur();
        }
      });
      lifecycle.listen(hexInp, 'change', commit);
      lifecycle.listen(hexInp, 'paste', () => lifecycle.timeout(commit, 0));
    }

    container.querySelectorAll('.bit-row .bit').forEach(cell => {
      lifecycle.listen(cell, 'click', () => {
        // Opcode bits are read-only except in X-ray, where editing them re-routes.
        if (cell.classList.contains('readonly') && container.id !== 'xrayBitHost') return;
        const b = BigInt(cell.dataset.bit);
        state_.ic ^= (1n << b);
        renderOnce();
        persistIcToHash(state_.ic);
      });
      lifecycle.listen(cell, 'dblclick', (e) => {
        e.preventDefault();
        pulseField(container, cell.dataset.field);
      });
    });
    container.querySelectorAll('.label-row .bitgrp').forEach(lbl => {
      lifecycle.listen(lbl, 'click', () => pulseField(container, lbl.dataset.field));
    });
    // One hover latch per grid, kept across re-renders.
    const fieldHover = container._fieldHover || (container._fieldHover = hoverLatch(swapPaint((row, on) => {
      const anyCell = container.querySelector(`.bit-row .bit[data-bit="${parseInt(row.dataset.start, 10)}"]`);
      if (anyCell) setFieldHover(container, anyCell.dataset.field, on);
    }), { warms: false }));
    fieldScope.querySelectorAll('.field-row').forEach(row => {
      lifecycle.listen(row, 'mouseenter', () => fieldHover.set(row));
      lifecycle.listen(row, 'mouseleave', () => fieldHover.set(null));
    });

    const applyField = (start, len, val) => icApplyField(state_, start, len, val);
    const applyBitsList = (bitsList, val) => icApplyBitsList(state_, bitsList, val);
    const parseBitsList = (el) => {
      const j = el.dataset.bitslist;
      if (!j) return null;
      try { return JSON.parse(j); } catch { return null; }
    };
    fieldScope.querySelectorAll('.field-edit').forEach(inp => {
      lifecycle.listen(inp, 'change', () => {
        const start = parseInt(inp.dataset.start, 10);
        const len = parseInt(inp.dataset.len, 10);
        const bitsList = parseBitsList(inp);
        const raw = inp.value;
        const parsed = parseIntFlexible(raw);
        if (parsed == null) {
          inp.classList.add('invalid');
          lifecycle.timeout(() => inp.classList.remove('invalid'), 500);
          const cur = bitsList ? readBitsList(state_.ic, bitsList) : Number(state_.ic >> BigInt(start) & ((1n << BigInt(len)) - 1n));
          inp.value = cur;
          return;
        }
        // Remember the format for later re-renders.
        const s = String(raw).trim();
        const fmtKey = `${start}:${len}`;
        if (/^0x/i.test(s)) state_.fieldFmt[fmtKey] = 'hex';
        else if (/^0b/i.test(s)) state_.fieldFmt[fmtKey] = 'bin';
        else state_.fieldFmt[fmtKey] = 'dec';
        let val = parsed;
        if (val < 0) val = 0;
        if (bitsList) applyBitsList(bitsList, val);
        else applyField(start, len, val);
        renderOnce();
        persistIcToHash(state_.ic);
      });
    });
    fieldScope.querySelectorAll('.field-select').forEach(sel => {
      lifecycle.listen(sel, 'change', () => {
        const start = parseInt(sel.dataset.start, 10);
        const len = parseInt(sel.dataset.len, 10);
        const val = parseInt(sel.value, 10);
        if (!Number.isFinite(val)) return;
        const bitsList = parseBitsList(sel);
        if (bitsList) applyBitsList(bitsList, val);
        else applyField(start, len, val);
        renderOnce();
        persistIcToHash(state_.ic);
      });
    });
    // Combos: the same hide-reserved semantics as <select>; facets write legal values.
    fieldScope.querySelectorAll('.field-combo').forEach(root => {
      const inp = root.querySelector('.field-combo-input');
      const opts = inp && ctx.bigOptCache.get(inp.dataset.key);
      if (!opts) return;
      const bitsList = parseBitsList(inp);
      const start = parseInt(inp.dataset.start, 10);
      const len = parseInt(inp.dataset.len, 10);
      const cur = bitsList ? readBitsList(state_.ic, bitsList) : Number(state_.ic >> BigInt(start) & ((1n << BigInt(len)) - 1n));
      bindFieldCombo(root, opts, cur, (o) => {
        if (bitsList) applyBitsList(bitsList, o.value);
        else applyField(start, len, o.value);
        renderOnce();
        persistIcToHash(state_.ic);
      });
    });
    // A facet change is one lookup and one write of that value's bits.
    fieldScope.querySelectorAll('.field-facets .ffc-select').forEach(selEl => {
      const reg = ctx.pickerReg.get(selEl.dataset.key);
      if (!reg) return;
      lifecycle.listen(selEl, 'change', () => {
        let next = null;
        if (selEl.classList.contains('ffc-plain')) {
          const val = parseInt(selEl.value, 10);
          next = reg.opts.find(o => o.value === val) || null;
        } else {
          const i = Number(selEl.dataset.facet);
          const cur = reg.curVal();
          const curOpt = reg.opts.find(o => o.value === cur) || null;
          const sel = comboFacetSelection(reg.facets, curOpt ? curOpt.label : '');
          next = comboFacetApply(reg.opts, reg.facets, sel, i, selEl.value, HIDE_BAD_OPTS);
          if (next && next.value === cur) next = null;
        }
        if (!next) {
          selEl.classList.add('invalid');
          lifecycle.timeout(() => selEl.classList.remove('invalid'), 500);
          return;
        }
        reg.write(next);
        renderOnce();
        persistIcToHash(state_.ic);
      });
    });
    const hideBad = fieldScope.querySelector('#hideBadOpts');
    if (hideBad) {
      lifecycle.listen(hideBad, 'change', () => {
        setHideBadOpts(hideBad.checked);
        lsSet('hideBadOpts', HIDE_BAD_OPTS ? '1' : '0');
        renderOnce();
      });
    }

    const btnReset = container.querySelector('#btnReset');
    if (btnReset) {
      lifecycle.listen(btnReset, 'click', () => {
        state_.ic = sampleIc;
        renderOnce();
        persistIcToHash(state_.ic);
      });
    }

    // Opcode, reserved and ctrl bits stay untouched. Scoped to this container: ids are not unique page-wide.
    const btnRand = container.querySelector('#btnRand');
    if (btnRand) {
      lifecycle.listen(btnRand, 'click', () => {
        const fields = extractFieldsFromState(state_);
        for (const f of fields) {
          const opts = fieldOptions(f);
          let val;
          if (opts && opts.length) {
            // Corpus-attested first, then legal-but-unseen; never illegal or placeholders.
            const pool = randomizableFieldOptions(opts);
            // No clean value: leave the field alone (a full-list fallback let Random pick a placeholder).
            if (!pool.length) continue;
            val = pool[Math.floor(Math.random() * pool.length)].value;
          } else {
            const max = (1 << Math.min(f.len, 30)) - 1;
            val = Math.floor(Math.random() * (max + 1));
          }
          if (f.bitsList) applyBitsList(f.bitsList, val);
          else applyField(f.start, f.len, val);
        }
        renderOnce();
        persistIcToHash(state_.ic);
      });
    }

    // "Random Bits" flips 1-4 bits of the current word, ignoring field legality; the panes say so.
    const btnRandBits = container.querySelector('#btnRandBits');
    if (btnRandBits) {
      lifecycle.listen(btnRandBits, 'click', () => {
        const k = 1 + Math.floor(Math.random() * 4);
        const picked = new Set();
        while (picked.size < k) picked.add(Math.floor(Math.random() * IC_BITS));
        for (const b of picked) state_.ic ^= (1n << BigInt(b));
        renderOnce();
        persistIcToHash(state_.ic);
      });
    }

    // Greyed when the variant has no corpus rows, enabled when unknown.
    for (const generated of [false, true]) {
      const btnRandSample = container.querySelector(generated ? '#btnGenerated' : '#btnRandSample');
      if (!btnRandSample) continue;
      const vk = v.key || (v.source_key ? `${v.source_key}.${v.ins_key}` : null);
      // Fail closed unless this arch advertises a witness source: variant keys collide across SMs.
      if (!archCapability('variant_sample')) {
        btnRandSample.disabled = true;
        btnRandSample.title =
          `No architecture-qualified corpus samples for ${displayArch(state.arch)}`;
      }
      // Grey only when both corpora agree: a variant absent from the gold row_cache can still occur in real cubins.
      const cov = vk ? (state.perVariantCov && state.perVariantCov[vk]) : null;
      const witnessKnown = state.witnessVks instanceof Set;
      const witnessed = !!(vk && witnessKnown && state.witnessVks.has(vk));
      const examples = state.archList?.find(a => a.arch === state.arch)?.counts?.example_heads;
      if (!generated && !examples && cov && cov.total === 0 && witnessKnown && !witnessed) {
        btnRandSample.disabled = true;
        // Per-arch corpora differ in which probe classes were ingested: never word it as "NVIDIA never emits it".
        btnRandSample.title = 'No instances in this arch\'s audited corpora, '
          + 'so nothing to sample. Corpus composition varies per arch (probe '
          + 'classes differ); this is not proof the compiler never emits it.';
      }
      lifecycle.listen(btnRandSample, 'click', () => {
        if (btnRandSample.disabled || !vk) return;
        const orig = btnRandSample.textContent;
        btnRandSample.disabled = true;
        btnRandSample.textContent = '… sampling';
        // Only a definitive "no rows" greys it; a budget miss is transient (selection is randomized).
        let permaDisable = false;
        const reqArch = state.arch;
        const source = generated ? '&source=generated' : '';
        lifecycle.fetch('/api/variant_sample?vk=' + encodeURIComponent(vk) + archQuery() + source) .then(lifecycle.guard(r => r.json())) .then(lifecycle.guard(d => {
            if (reqArch !== state.arch || !btnRandSample.isConnected || container._bitLayoutState !== state_) return;
            if (d && d.ok && d.found && d.ic_hex) {
              if (generated !== (d.source === 'schema_generated')) {
                showVariantSampleNote(container, 'The requested sample source is unavailable.');
                return;
              }
              state_.ic = BigInt(d.ic_hex);
              renderOnce();
              persistIcToHash(state_.ic);
              showVariantSampleLink(container, d);
            } else if (d && d.ok && !d.found) {
              showVariantSampleLink(container, d);
              if (!generated && d.coverage_total === 0 && !witnessed) {
                permaDisable = true;
                btnRandSample.title = 'No instances of this variant in this arch\'s corpora, so nothing to sample. '
                  + 'This is not proof the compiler never emits it.';
              }
            } else {
              showVariantSampleNote(container,
                offSentence(d) || 'sample failed: ' + ((d && d.error) || 'unknown'));
            }
          })) .catch(lifecycle.guard(e => showVariantSampleNote(container, 'request failed: ' + e.message))) .finally(lifecycle.guard(() => {
            btnRandSample.textContent = orig;
            btnRandSample.disabled = permaDisable;
          }));
      });
    }

    // The URL already encodes the bits (persistIcToHash).
    const btnToXray = container.querySelector('#btnToXray');
    if (btnToXray) {
      lifecycle.listen(btnToXray, 'click', () =>
        xrayNavigate(state_.ic.toString(16).padStart(32, '0'), state.arch));
    }
    const btnShare = container.querySelector('#btnShare');
    if (btnShare) { lifecycle.listen(btnShare, 'click', () => copyWithFlash(btnShare, location.href, { ms: 800 })); }

    const withDecodedText = (use) => {
      const clean = (s) => (s || '').replace(/;\s*$/, '').trim();
      const shown = currentDecodeText(container);
      if (shown && shown !== '…' && !shown.startsWith('(') && !shown.startsWith('error')) {
        use(clean(shown));
        return;
      }
      const hex = state_.ic.toString(16).padStart(32, '0');
      sendJson('/api/decode', { hex, ...archBody() }) .then(lifecycle.guard(d => use(d.ok && d.matched ? clean(d.sass) : ''))) .catch(lifecycle.guard(() => use('')));
    };
    const btnAsmSass = container.querySelector('#btnAssembleSass');
    if (btnAsmSass) {
      // The SASS Checker does the encoding: the decode becomes its last line, and it assembles it.
      lifecycle.listen(btnAsmSass, 'click', () => withDecodedText(text => openSassChecker(text)));
    }

    const btnInline = container.querySelector('#btnInlineSass');
    if (btnInline) lifecycle.listen(btnInline, 'click', () => toggleInlineCopyPop(btnInline, container, () => state_.ic));

    // Scoped to this container: the bitmap view mounts one editor per variant.
    const btnSearchCorpus = container.querySelector('#btnSearchCorpus');
    if (btnSearchCorpus) {
      lifecycle.listen(btnSearchCorpus, 'click',
        () => withDecodedText((text) => { if (text) searchSameSass(text); }));
    }

    // Every ic change fires our decoder and nvdisasm concurrently. Ours is the same code the audit runs.
    refreshLiveDecode(state_.ic);
  };

  const ed = { container, v, state_, decodeHost, lifecycle, timer: null, staleTimer: null };
  const refreshLiveDecode = (ic) => refreshLiveDecodeIn(ed, ic);

  // A cold corpus can leave the zero seed without a witness: adopt a later certified default only while
  // this editor is untouched.
  container._adoptReadyDefault = () => {
    if (!container.isConnected || container._bitLayoutState !== state_) return;
    // A Studio link may mount this editor before the example index arrives.
    // Update the control in place even for a pinned word or a focused input.
    const example = container.querySelector('#btnGenerated');
    const hidden = !hasExample();
    if (example && example.hidden !== hidden) {
      example.hidden = hidden;
      example.disabled = hidden;
    }
    if (pinnedIc !== null || seed.ic !== 0n || state_.ic !== 0n || lifecycle.version('hexCommit') !== null
        || /(?:^#|\/)ic:/.test(location.hash)
        || container.contains(document.activeElement) || fieldHost?.contains(document.activeElement)) return;
    const ic = certifiedWitnessIc(v);
    if (ic === null) return;
    sampleIc = state_.ic = ic;
    writeInsn();
    liveVerified = true;
    renderOnce();
  };

  container._decodeSeqNow = () => lifecycle.version('decode');
  container._crossSmRefresh = () => {
    if (!state.crossSmDecode) { removeCrossSmPanel(container); return; }
    scheduleCrossSm(container, state_.ic.toString(16).padStart(32, '0'), lifecycle.version('decode'));
  };
  container._refreshFlagCompat = () => {
    refreshFlagRegions();
    renderOnce();
  };
  renderOnce();

  // Fires for every default seed and the unseeded 0n case; a reader edit or ic: link still wins.
  if (selectedDefaultCandidate || sampleIc === 0n) {
    const witnessIc = sampleIc;
    // While in flight the seed is unverified, and the settle says so instead of "illegal".
    container._seedPending = witnessIc;
    const seedDone = () => {
      // A superseded mount must not clear the newer mount's pending seed.
      if (container._bitLayoutState !== state_ || container._seedPending !== witnessIc) return;
      container._seedPending = null;
      if (state_.ic === witnessIc && container._bitLayoutState === state_ && container._seedHeld) refreshLiveDecode(state_.ic);
    };
    decodeRequests.witness({ vk: v.key || v.source_key, ...archBody() }).then(lifecycle.guard(d => {
      seedDone();
      // nvdisasm off on a shared studio: the seed stays unverified, and the lab says why (bitEditorShellHtml).
      if (d && !d.ok && offSentence(d)) {
        witnessOff = offSentence(d);
        if (state_.ic === witnessIc && container._bitLayoutState === state_) renderOnce();
        return;
      }
      if (!d.ok || !d.matched || !d.ic_hex) return;
      let ic;
      try { ic = BigInt('0x' + d.ic_hex); } catch { return; }
      liveVerified = true;
      if (ic === witnessIc) {
        if (state_.ic === witnessIc && container._bitLayoutState === state_) { renderOnce(); }
        return;
      }
      sampleIc = ic;
      const lab = container.id === 'detailBitlayout';
      // A lab out of sight is drawn again when it shows; the reader's own bits, flipped and flipped back, stay.
      if (lab && !labShown()) markLabStale();
      else if (pinnedIc === null && state_.ic === witnessIc && container._bitLayoutState === state_ && !(lab && insnBits() !== null)) {
        state_.ic = ic;
        writeInsn();
        renderOnce();
      }
    })).catch(lifecycle.guard(() => { seedDone(); }));
  }
}

export { carryDecodeCapture, renderBitLayout };
