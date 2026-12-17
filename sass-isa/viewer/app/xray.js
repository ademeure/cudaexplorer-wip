// The Coverage tab and the X-ray view.
import { normalizeIcHex, parseHexBlob, xrayOrderPick } from '../hex.mjs';
import { archCapability, archEntry, escapeHtml, lifecycle, offSentence, state, xrayState } from './core.js';
import { buildOpHash, fetchJson, makeNavLink, postJson, pushNav, reapplyHash, replaceNav,
  searchUnderDrawerParts } from './nav.js';
import { hoverLatch } from './cutile.js';
import { archBody, attestHeadline, displayArch, proofDetail, proofLabel } from './arch.js';
import { formatBitWindows } from './detail.js';
import { evidenceSuppressedPillsHtml } from './evidence.js';
import { corpusState, kernelKey } from './corpus.js';
import { corpusQueryRegex } from './results.js';
import { kernelDataForScroll } from './kernel.js';
import { exitVizFullscreen, vizFsState } from './ptx.js';
import { renderBitLayout } from './bitedit.js';
import { diffSassHtml } from './decode.js';

// Missing artifacts never turn into zero coverage.
function renderCoverage() {
  const target = document.getElementById('coverageGrid');
  if (!target) return;
  const arch = escapeHtml(displayArch(state.arch));
  const att = attestHeadline();
  const totals = state.coverage?.totals;
  const rows = totals ? Object.entries(totals).filter(([, n]) => Number.isFinite(n) && n > 0) : [];
  const labels = {
    PASS: 'Exact decode agreement', BRANCH_PC_DIFF_ONLY: 'Branch target differs only',
    MISMATCH: 'Decode mismatch', LOOKUP_FAIL: 'No matching variant',
    CODE_ERR: 'Decode error', NOT_ACCEPTED_BY_PTXAS: 'Probe rejected by ptxas',
    NO_SASS_CAPTURED: 'Probe produced no SASS',
  };
  const capabilities = [['schema', 'ISA model'], ['decode', 'Schema decode'], ['disasm', 'nvdisasm'],
    ['assemble', 'Assemble'], ['corpus', 'Corpus Search'], ['ptx_lines', 'PTX line mappings'],
    ['ptx', 'PTX ↔ SASS'], ['coverage', 'Compiler probe coverage']];
  target.innerHTML = `<div class="about-page">
    <h2>About the ISA Viewer</h2>
    <p class="page-lead">Explore NVIDIA SASS instructions, encodings, compiler output, and hardware evidence.</p>
    <div class="about-block">
      <h3>Reading the evidence</h3>
      <dl class="evidence-definitions">
        <div><dt>Schema</dt><dd>The learned encoding model for ${arch}. A declared form alone does not establish hardware support.</dd></div>
        <div><dt>Decoder agreement</dt><dd>Our decode compared with nvdisasm for the same bytes and architecture.</dd></div>
        <div><dt>Corpus use</dt><dd>An instruction or modifier observed in compiled kernels. Unobserved does not mean illegal.</dd></div>
        <div><dt>Silicon</dt><dd>A hardware result for the tested encoding and setup. Measurements do not apply to every form of an opcode.</dd></div>
      </dl>
      <p class="landing-note">Unknown, untested, and unavailable are not passing results.</p>
    </div>
    <div class="about-block">
      <h3>Evidence on ${arch}</h3>
      <p>${state.opList.length} opcodes · ${state.opList.reduce((n, op) => n + op.variants.length, 0).toLocaleString()} encoding variants.</p>
      ${att ? `<p><b>${att.text}</b> ${att.strict ? 'corpus rows agree with nvdisasm' : 'corpus rows route to a variant'}.</p>
        <details class="view-help"><summary>Corpus audit details</summary><p>${escapeHtml(att.tip)}</p></details>`
        : state.publicInstall ? '' : `<p class="landing-note">Corpus audit ${archEntry()?.suppressed?.attestation ? 'withheld: ' + escapeHtml(archEntry().suppressed.attestation) : 'unavailable for this architecture'}.</p>`}
      <details class="about-details"><summary>Architecture status &amp; capabilities</summary>
        <p>${archEntry()?.proof
          ? `<b>${escapeHtml(proofLabel())}</b>${proofDetail() ? ' · ' + escapeHtml(proofDetail()) : ''}`
          : '<b>Proof not published</b>'}</p>
        <table class="about-table"><tbody>${capabilities.map(([cap, name]) => `<tr><td>${name}</td><td>${!archEntry() ? 'Status not loaded' : archCapability(cap) ? 'Available' : 'Unavailable'}</td></tr>`).join('')}</tbody></table>
      </details>
      <p><a href="silicon.html#tab=coverage&arch=${encodeURIComponent(state.arch || '')}">Silicon coverage →</a></p>
      ${rows.length ? `<details class="about-details"><summary>Compiler probe outcomes</summary>
        <p class="landing-note">${state.publicInstall ? '' : 'Separate from the corpus audit above. '}A rejected or empty probe never reached decode comparison.</p>
        <table class="about-table"><thead><tr><th>Outcome</th><th>Rows</th></tr></thead><tbody>${rows.map(([key, n]) => `<tr><td>${escapeHtml(labels[key] || key)}</td><td>${n.toLocaleString()}</td></tr>`).join('')}</tbody></table>
      </details>` : '<p class="landing-note">No compiler probe rollup is loaded.</p>'}

    </div>
    <details class="about-details detailed-report" id="detailedReport"><summary>Detailed probe report &amp; reference</summary>
      <div id="coverageReport"></div>
    </details>
    <div class="about-block">
      <h3>Navigate and share</h3>
      <p>Copy the address bar to share an instruction, variant, or encoding. Viewer links preserve the selected architecture.</p>
      <p>Instruction links open a detail drawer while you explore other views. Use <b>Open instruction page</b> for the full page, or <kbd>Esc</kbd> to close the drawer.</p>
      <p class="landing-note">The ISA model is reverse engineered. NVIDIA's nvdisasm is the comparison reference; the viewer is not an official NVIDIA specification.</p>
    </div>
  </div>`;
  lifecycle.listen(document.getElementById('detailedReport'), 'toggle', e => {
    if (e.currentTarget.open && !document.getElementById('coverageReport').hasChildNodes()) renderCoverageReport();
  });
}

function renderProjectStats() {
  const n_ops = state.opList.length;
  const n_var = state.opList.reduce((t, o) => t + o.variants.length, 0);
  const vars_pass = state.perVariantCov ? Object.values(state.perVariantCov).filter(c => {
        if (!c || !Object.values(c).some(x => x)) return false;
        const p = (c.PASS || 0) + (c.BRANCH_PC_DIFF_ONLY || 0);
        return p > 0 && !(c.MISMATCH || 0);
      }).length : 0;
  const uv_total = state.unverified?.total_unverified || 0;
  const uv_heads = state.unverified?.heads_with_unverified || 0;
  const ptx_heads = state.ptxCorr?.ptx_to_sass ? Object.keys(state.ptxCorr.ptx_to_sass).length : 0;
  const sass_heads = state.ptxCorr?.sass_to_ptx ? Object.keys(state.ptxCorr.sass_to_ptx).length : 0;
  const rows = [
    ['opcodes', n_ops],
    ['variants (total)', n_var.toLocaleString()],
    ['variants (all-pass)', state.perVariantCov && n_var > 0
      ? `${vars_pass} / ${n_var.toLocaleString()} (${((vars_pass / n_var) * 100).toFixed(1)}%)`
      : `— ${evidenceSuppressedPillsHtml() || '<span style="color: var(--fg-2)" title="Per-variant evidence is not loaded for this arch. This is NOT a claim that nothing passes.">(no coverage evidence loaded)</span>'}`],
    ['unverified ins_keys', state.unverified ? `${uv_total.toLocaleString()} across ${uv_heads} head${uv_heads === 1 ? '' : 's'}` : 'unavailable'],
    ['PTX ↔ SASS correlation', state.ptxCorr ? `${ptx_heads} PTX heads ↔ ${sass_heads} SASS heads` : 'unavailable'],
  ];
  return `
    <div class="section">
      <h3>Project snapshot</h3>
      <div class="table-grid">
        ${rows.map(([k, v]) => `<div class="row"><span class="k">${k}</span><span class="v">${v}</span><span class="b"></span></div>`).join('')}
      </div>
    </div>
  `;
}

// In an external assembler reference but never seen in any cubin or ptxas evidence: inferred, not cross-checked.
function renderUnverified() {
  const uv = state.unverified;
  if (!uv) return '';
  const heads = Object.entries(uv.by_head || {}).sort((a, b) => b[1].length - a[1].length);
  const cards = heads.slice(0, 30).map(([head, keys]) => {
    const op = state.opList.find(o => o.name === head);
    const hasDetail = !!op;
    const link = hasDetail ? `<a href="${buildOpHash(head)}" class="uv-head-link">${head}</a>` : `<span>${head}</span>`;
    let sev = 'soft';
    if (op) {
      const anyPass = op.variants.some(v => {
        const c = state.perVariantCov?.[v.key];
        if (!c) return false;
        return (c.PASS || 0) + (c.BRANCH_PC_DIFF_ONLY || 0) > 0;
      });
      if (!anyPass) sev = 'hard';
    }
    return `<div class="uv-card uv-${sev}" title="${sev === 'hard' ? 'no passing siblings anywhere' : 'cross-checked through sibling variants'}">
      <span class="uv-head">${link}</span>
      <span class="uv-count">${keys.length} variant${keys.length === 1 ? '' : 's'}</span>
    </div>`;
  }).join('');
  return `
    <div class="section">
      <h3>Unverified ins_keys (${uv.total_unverified.toLocaleString()} across ${uv.heads_with_unverified} head${uv.heads_with_unverified === 1 ? '' : 's'})</h3>
      <div class="cov-axes-note" style="margin: 0 0 10px">
        These ins_keys come from an external SASS-assembler reference list but no
        cubin in the attestation corpus — and no PTX enumerator probe — has
        produced them. Their encodings
        are inferred from the linear solver + modifier masks but lack an external
        ground-truth check. Top 30 heads by variant count shown; click to inspect.
      </div>
      <div class="uv-grid">${cards}</div>
    </div>
  `;
}

function renderCoverageReport() {
  const target = document.getElementById('coverageReport');
  const totals = state.coverage?.totals || {};
  const passStrict = totals.PASS || 0;
  const branchPc = totals.BRANCH_PC_DIFF_ONLY || 0;
  const pass = passStrict + branchPc;
  const mm = totals.MISMATCH || 0;
  const lf = totals.LOOKUP_FAIL || 0;
  const ce = totals.CODE_ERR || 0;
  const att = pass + mm + lf + ce;
  const pct = att ? (pass / att) : 0;
  // Probe-only outcomes never reached a decode comparison: reported, but out of the pass-rate denominator.
  const naptx = totals.NOT_ACCEPTED_BY_PTXAS || 0;
  const nosass = totals.NO_SASS_CAPTURED || 0;

  const summary = `
    <div class="cov-summary">
      <div class="cov-summary-big">
        <span class="cov-pct">${att ? (pct * 100).toFixed(4) + '%' : '—'}</span>
        <span class="cov-pct-label">effective pass-rate</span>
      </div>
      <div class="cov-summary-small">
        <div><span class="stat-val ok">${passStrict.toLocaleString()}</span><span class="stat-label">PASS (exact)</span></div>
        <div><span class="stat-val">${branchPc.toLocaleString()}</span><span class="stat-label">branch PC</span></div>
        <div><span class="stat-val warn">${mm.toLocaleString()}</span><span class="stat-label">MISMATCH</span></div>
        <div><span class="stat-val">${ce.toLocaleString()}</span><span class="stat-label">CODE_ERR</span></div>
        <div><span class="stat-val">${lf.toLocaleString()}</span><span class="stat-label">LOOKUP_FAIL</span></div>
        <div><span class="stat-val">${att.toLocaleString()}</span><span class="stat-label">attempted</span></div>
      </div>
    </div>

    <div class="cov-axes-banner${mm ? ' has-mismatch' : ''}">
      <div class="cov-axes-title">
        Decode outcomes — computed live from <code>coverage.json</code>
        <a class="doc-link" href="docs/METRICS.md" target="_blank"
           title="Corpus, fixture and held-out numbers: the single source of truth">↗ docs/METRICS.md</a>
      </div>
      <div class="cov-axes-grid">
        <div class="cov-axis headline">
          <div class="cov-axis-name">PASS (exact decode)</div>
          <div class="cov-axis-sub">our decode === nvdisasm, byte for byte</div>
          <div class="cov-axis-val">${passStrict.toLocaleString()}</div>
        </div>
        <div class="cov-axis">
          <div class="cov-axis-name">Branch-PC-diff-only</div>
          <div class="cov-axis-sub">differs solely in a relative branch target</div>
          <div class="cov-axis-val">${branchPc.toLocaleString()}</div>
        </div>
        <div class="cov-axis${mm ? ' cov-axis-bad' : ''}">
          <div class="cov-axis-name">MISMATCH</div>
          <div class="cov-axis-sub">decode disagrees with nvdisasm — the real gap</div>
          <div class="cov-axis-val${mm ? ' bad' : ''}">${mm.toLocaleString()}</div>
        </div>
        <div class="cov-axis">
          <div class="cov-axis-name">Not accepted by ptxas</div>
          <div class="cov-axis-sub">probe SASS rejected before any decode</div>
          <div class="cov-axis-val">${naptx.toLocaleString()}</div>
        </div>
        <div class="cov-axis">
          <div class="cov-axis-name">No SASS captured</div>
          <div class="cov-axis-sub">ptxas emitted nothing we could compare</div>
          <div class="cov-axis-val">${nosass.toLocaleString()}</div>
        </div>
        <div class="cov-axis">
          <div class="cov-axis-name">Effective pass-rate</div>
          <div class="cov-axis-sub">(PASS + branch-PC) / attempted decodes</div>
          <div class="cov-axis-val">${att ? (pct * 100).toFixed(4) + '%' : '—'}</div>
        </div>
      </div>
      <div class="cov-axes-note">
        ${mm
          ? `${mm.toLocaleString()} instruction${mm === 1 ? '' : 's'} still decode differently from nvdisasm across the corpus — these are the residual schema gaps, not zero. `
          : att ? `No decode mismatches against nvdisasm in this rollup. ` : `No decode comparisons are available in this rollup. `}
        Per-corpus and held-out numbers (and what each metric actually means)
        live in <a class="doc-link" href="docs/METRICS.md" target="_blank">docs/METRICS.md</a>;
        this tab only reports the totals shipped in <code>coverage.json</code>.
      </div>
    </div>
    <div class="section deep-links">
      <h3>Deep links</h3>
      <div class="cov-axes-note" style="margin: 0 0 10px">
        Every state of this viewer is addressable by URL fragment — copy the
        address bar (or middle-click any in-app link) to share it. Links the
        app emits always pin the browsed SM via <code>arch:</code>.
      </div>
      <div class="help-grid">
        <code>#OP</code><span>open opcode detail</span>
        <code>#arch:sm_120a/…</code><span>pin every view, opcode, and encoding to one SM</span>
        <code>#OP/v:KEY</code><span>+ specific variant</span>
        <code>#OP/view:bits</code><span>+ view mode</span>
        <code>#view:search/q:LDG/q2:IMAD/qd:SRC/qf:FILE/scope:all/qo:100</code><span>Corpus Search: pattern, next instruction, source and file filters, all SMs, the page's first kernel (a <code>/</code> or <code>%</code> in a value is written <code>%252F</code>, <code>%2525</code>)</span>
        <code>#view:archdiff/sms:sm_100a,sm_103a/adtab:vocab</code><span>ISA SM Versions — exact SM set + matrix/vocab/attest tab</span>
        <code>#view:cutile/ctm:source/ctk:K/cta:A/ctl:N</code><span>linked cuTile kernel, architecture, and source line</span>
      </div>
      <h3>Examples</h3>
      <div class="help-grid">
        <code><a href="#arch:sm_89/view:browse/FFMA">Instruction Atlas</a></code><span>Inspect a fused multiply-add.</span>
        <code><a href="#arch:sm_89/view:search/q:FFMA/qd:demos">CUDA demos</a></code><span>Trace an instruction to source.</span>
        <code><a href="#arch:sm_89/view:search/q:FFMA/q2:FFMA">Adjacent instructions</a></code><span>Find two consecutive multiply-adds.</span>
        <code><a href="#arch:sm_89/view:isa/iq:FFMA">ISA Search</a></code><span>Find it in the instruction set.</span>
      </div>
      <p>List the examples in your checkout with <code>uv run sass-isa/search.py --stats</code>.</p>
    </div>
    <p><a href="silicon.html#tab=pipelines">Explore fresh pipeline measurements</a>. Associations without current evidence are unknown.</p>
    ${renderUnverified()}
    ${renderProjectStats()}
    <a href="#" id="backToTop" class="back-to-top" aria-label="Back to top">↑</a>
  `;

  const fam = state.coverage?.per_family || {};
  // A family with only NOT_ACCEPTED_BY_PTXAS looks like a coverage failure when its real evidence lives
  // under another corpus key.
  const isProbeOnly = s => {
    const p = (s.PASS || 0) + (s.BRANCH_PC_DIFF_ONLY || 0);
    const m = s.MISMATCH || 0;
    return p === 0 && m === 0;
  };
  const famReal = {};
  const famProbeOnly = {};
  for (const [name, s] of Object.entries(fam)) { (isProbeOnly(s) ? famProbeOnly : famReal)[name] = s; }
  const famHeader = Object.keys(famReal).length
    ? `<div class="cov-family-header">Per-family coverage <span class="cov-family-hint">— ${Object.keys(famReal).length} opcode families · sorted alphabetically · bar = pass/(pass+mismatch)</span></div>`
    : '';
  const cardFor = ([name, s]) => {
    const p = (s.PASS || 0) + (s.BRANCH_PC_DIFF_ONLY || 0);
    const a = p + (s.MISMATCH || 0);
    const pc = a ? (p / a) : 0;
    const cls = pc > 0.9 ? 'ok' : pc > 0.5 ? 'mid' : 'low';
    const total = Object.values(s).reduce((x, y) => x + y, 0);
    return `<div class="cov-card ${cls}">
      <div class="cov-name">${name}</div>
      <div class="cov-stats">${p} / ${a} pass · ${total} total</div>
      <div class="cov-bar"><div class="cov-bar-fill" style="width: ${(pc * 100).toFixed(1)}%"></div></div>
    </div>`;
  };
  const cards = Object.entries(famReal).sort((a, b) => a[0].localeCompare(b[0])).map(cardFor).join('');
  // Collapsed, so probe-only families do not outweigh real evidence.
  let probeOnlyBlock = '';
  if (Object.keys(famProbeOnly).length) {
    const probeCards = Object.entries(famProbeOnly).sort((a, b) => a[0].localeCompare(b[0])).map(([name, s]) => {
        const total = Object.values(s).reduce((x, y) => x + y, 0);
        const breakdown = Object.entries(s).filter(([, n]) => n > 0).map(([k, n]) => `${k}=${n}`).join(' · ');
        return `<div class="cov-card low cov-card-probe">
          <div class="cov-name">${name}</div>
          <div class="cov-stats cov-stats-probe">probe-only · ${breakdown || 'no data'}</div>
        </div>`;
      }).join('');
    probeOnlyBlock = `<details class="cov-probe-details">
      <summary>
        ${Object.keys(famProbeOnly).length} ${Object.keys(famProbeOnly).length === 1 ? 'family' : 'families'} with probe-only evidence
        (no PASS/MISMATCH)
        <span class="cov-probe-hint"> — these families have no PASS/MISMATCH decode
        evidence in this rollup: no corpus or library row reached a decode comparison,
        so a family whose real evidence lives elsewhere (e.g. <code>tcgen05_mma</code>)
        still shows its counts in the per-family coverage above.</span>
      </summary>
      <div class="cov-grid">${probeCards}</div>
    </details>`;
  }
  target.innerHTML = summary + famHeader + cards + probeOnlyBlock;
  if (!state.coverage?.totals) {
    target.querySelector('.cov-summary')?.remove();
    target.querySelector('.cov-axes-banner')?.remove();
    target.insertAdjacentHTML('afterbegin', '<p class="landing-note">Detailed compiler probe outcomes are unavailable for this architecture.</p>');
  }
  const btt = target.querySelector('#backToTop');
  if (btt) lifecycle.listen(btt, 'click', (e) => {
    e.preventDefault();
    target.scrollIntoView({ block: 'start', behavior: 'smooth' });
  });
}

// X-ray: the bit grid is renderBitLayout, observed through _onDecodeSettle. A flip across a routing
// boundary remounts the editor; /api/explain gives the routing competition in lockstep with
// tools/_variant_resolve; every settle is diffed against the pinned original.
// Defers to initXrayView so a deep link into a not-yet-shown view initializes once.
function xrayApplyHashIc(icHex) {
  const h = normalizeIcHex(icHex);
  if (!h) { console.warn('X-ray: unusable ic in hash:', icHex); return; }
  const arch = state.arch || state.archPrimary;
  if (h === xrayState.hex && xrayState.arch === arch) {
    // Already shown: an explain still in flight for that one must not land over it.
    xrayState.asked = null;
    lifecycle.advance('xray');
    setXrayStatus('');
    xrayReflectInput(h);
    return;
  }
  xrayState.asked = h;
  xrayState.pendingHex = h;
  initXrayView();
}

function initXrayView() {
  bindXrayOnce();
  const sampleBtn = document.getElementById('xraySample');
  if (sampleBtn) {
    sampleBtn.hidden = !xrayRandomSampleHex();
    const generated = state.samples && Object.values(state.samples).some(row => row?.source === 'schema');
    sampleBtn.textContent = generated ? '🎲 Generated example' : '🎲 Corpus sample';
    sampleBtn.title = generated
      ? 'Inspect a schema example checked with nvdisasm. For compiler output, open Corpus Search.'
      : 'Explain a random observed encoding from this table';
  }
  const arch = state.arch || state.archPrimary;
  if (xrayState.pendingHex) {
    const h = xrayState.pendingHex;
    xrayState.pendingHex = null;
    if (h !== xrayState.hex || xrayState.arch !== arch) {
      xrayState.mountedVk = null;
      xrayExplain(h, { pin: true });
      return;
    }
  }
  if (xrayState.hex && xrayState.arch !== arch) {
    // Same bits, new schema: remount.
    xrayState.mountedVk = null;
    const host = xrayDetachBitHost();
    if (host) host.innerHTML = '';
    xrayExplain(xrayState.hex, { pin: true });
    return;
  }
  renderXrayPanels();
}

function bindXrayOnce() {
  if (xrayState.bound) return;
  xrayState.bound = true;
  const inp = document.getElementById('xrayInput');
  const go = async () => {
    const parsed = parseHexBlob(inp ? inp.value : '');
    if (!parsed.ok) {
      setXrayStatus(parsed.error || 'no hex digits found', true);
      return;
    }
    const chunk = parsed.icList[0];
    let note = parsed.icList.length > 1 ? `${parsed.icList.length} instructions pasted — explaining the first. ` : '';
    // Format-implied byte order (fail-closed): 0x-pair pastes convert from lo||hi, bare 32-hex is big-endian;
    // an order-less blob takes the server's auto-order pick.
    let ic;
    if (chunk.impliedOrder) {
      ic = chunk.candidates[xrayOrderPick(chunk.impliedOrder, null).idx].ic;
    } else {
      setXrayStatus('resolving byte order…');
      let ao = null;
      try {
        ao = await postJson('/api/decode', { hex: chunk.fullHex,
                                             auto_order: true,
                                             ...archBody() });
  if (!lifecycle.alive) return;
      } catch (e) {
  if (!lifecycle.alive) return; ao = null; }
      const pick = xrayOrderPick(null, ao);
      note += pick.note;
      ic = chunk.candidates[pick.idx].ic;
    }
    xrayExplain(ic.toString(16).padStart(32, '0'),
                { pin: true, push: true, note: note.trim() || null });
  };
  lifecycle.listen(document.getElementById('xrayGo'), 'click', go);
  lifecycle.listen(inp, 'keydown', (e) => { if (e.key === 'Enter') go(); });
  lifecycle.listen(document.getElementById('xraySample'), 'click', () => {
    const h = xrayRandomSampleHex();
    if (!h) return;
    if (inp) inp.value = '0x' + h;
    xrayExplain(h, { pin: true, push: true });
  });
  lifecycle.listen(document.getElementById('xrayBody'), 'click', (e) => {
    if (e.target.closest('#xrayPinBtn') && xrayState.data) {
      const d = xrayState.data;
      xrayState.origin = { hex: d.ic_hex, vk: d.winner ? d.winner.vk : null,
                           text: d.winner ? d.winner.text : null };
      xrayState.history = [d.ic_hex];
      renderXrayPanels();
      return;
    }
    if (e.target.closest('#xrayOracleBtn') && xrayState.hex) {
      xrayState.oracle = true;
      xrayExplain(xrayState.hex, { pin: false });
      return;
    }
    const chip = e.target.closest('[data-xr-hex]');
    if (chip && chip.dataset.xrHex !== xrayState.hex) { xrayExplain(chip.dataset.xrHex, { pin: false }); }
  });
}

// Detach before unmounting: the settle guard compares container._bitLayoutState, and a teardown leaving it
// on the superseded instance lets an in-flight settle fire with stale hex.
function xrayDetachBitHost() {
  const host = document.getElementById('xrayBitHost');
  if (!host) return null;
  host._bitLayoutState = null;
  host._onDecodeSettle = null;
  return host;
}

function xrayClear() {
  lifecycle.advance('xray');
  xrayDetachBitHost();
  xrayState.arch = null;
  xrayState.hex = null;
  xrayState.data = null;
  xrayState.origin = null;
  xrayState.history = [];
  xrayState.mountedVk = null;
  xrayState.pendingHex = null;
  xrayState.asked = null;
  xrayReflectInput(null);
  for (const id of ['xrayBitHost', 'xrayDecodeHost', 'xrayFieldHost']) {
    const el = document.getElementById(id);
    if (el) el.innerHTML = '';
  }
  const lg = document.getElementById('xrayLegend');
  if (lg) { lg.hidden = true; lg.innerHTML = ''; }
  const fb = document.getElementById('xrayFieldsBox');
  if (fb) fb.hidden = true;
  setXrayStatus('');
  renderXrayPanels();
}

function setXrayStatus(msg, isError = false) {
  const el = document.getElementById('xrayStatus');
  if (!el) return;
  el.hidden = !msg;
  el.textContent = msg || '';
  el.classList.toggle('xr-err', !!(isError && msg));
}

function xrayRandomSampleHex() {
  const s = state.samples;
  if (!s) return null;
  const rows = Object.values(s).filter(r => r && r.sample_ic);
  if (!rows.length) return null;
  return normalizeIcHex(rows[Math.floor(Math.random() * rows.length)].sample_ic);
}

function xrayGridHex() {
  const st = document.getElementById('xrayBitHost')?._bitLayoutState;
  return st ? st.ic.toString(16).padStart(32, '0') : null;
}

function xraySetGridIc(hex) {
  const host = document.getElementById('xrayBitHost');
  if (host && host._setIc) { try { host._setIc('0x' + hex); } catch {} }
}

// Deep links used to leave the entry field blank.
function xrayReflectInput(hex) {
  const inp = document.getElementById('xrayInput');
  if (inp) inp.value = hex ? '0x' + hex : '';
}

// Any edit inside the composed editor lands here with the final hex.
function xrayOnSettle(info) {
  if (state.view !== 'xray' || !info || !info.hex) return;
  if (info.hex === xrayState.hex) return;
  xrayExplain(info.hex, { pin: false });
}

// opts: pin (comparison original, default true), push (Back point for explicit entry, not flips), note.
async function xrayExplain(hex, opts = {}) {
  hex = normalizeIcHex(hex);
  if (!hex) {
    setXrayStatus('need up to 32 hex chars (one 128-bit instruction)', true);
    return;
  }
  xrayReflectInput(hex);
  // Another encoding asked for since supersedes what the hash asked for.
  if (hex !== xrayState.asked) xrayState.asked = null;
  const arch = state.arch || state.archPrimary;
  const seq = lifecycle.advance('xray');
  setXrayStatus('explaining…');
  let d;
  try {
    d = await fetchJson(
      `/api/explain?ic=${hex}&arch=${encodeURIComponent(arch || '')}` + (xrayState.oracle ? '&oracle=1' : ''));
  if (!lifecycle.alive) return;
  } catch (e) {
  if (!lifecycle.alive) return;
    if (seq === lifecycle.version('xray'))
      setXrayStatus('request failed: ' + e.message, true);
    return;
  }
  if (seq !== lifecycle.version('xray')) return;
  if (!d || !d.ok) {
    setXrayStatus((d && d.error) || 'explain failed', true);
    return;
  }
  // A text-changing arbitrary tie is when adjudication matters: turn the oracle on and re-fetch once.
  if (!xrayState.oracle && d.winner && xrayDecideTone(d.winner) === 'alarm') {
    xrayState.oracle = true;
    return xrayExplain(hex, opts);
  }
  setXrayStatus(opts.note || '');
  const rePin = opts.pin !== false || !xrayState.origin;
  xrayState.arch = arch;
  xrayState.hex = d.ic_hex;
  xrayState.asked = null;
  xrayState.data = d;
  if (rePin) {
    xrayState.origin = { hex: d.ic_hex, vk: d.winner ? d.winner.vk : null,
                         text: d.winner ? d.winner.text : null };
    xrayState.history = [d.ic_hex];
  } else if (!xrayState.history.includes(d.ic_hex)) {
    xrayState.history.push(d.ic_hex);
    if (xrayState.history.length > 25)
      xrayState.history.splice(1, xrayState.history.length - 25);
  }
  // The grid follows the winner; an unrouted flip keeps the last grid.
  const host = document.getElementById('xrayBitHost');
  if (d.winner) {
    if (xrayState.mountedVk !== d.winner.vk || !host?._setIc) {
      xrayMountGrid(d.winner.vk, d.ic_hex);
    } else if (xrayGridHex() !== d.ic_hex) { xraySetGridIc(d.ic_hex); }
  } else if (xrayState.mountedVk && !state.schema?.variants?.[xrayState.mountedVk]) {
    xrayDetachBitHost();
    if (host) host.innerHTML = '';
    xrayState.mountedVk = null;
  } else if (xrayState.mountedVk && host?._setIc && xrayGridHex() !== d.ic_hex) { xraySetGridIc(d.ic_hex); }
  renderXrayPanels();
  if (opts.push) pushNav(); else replaceNav();
}

function xrayMountGrid(vk, hex) {
  const host = document.getElementById('xrayBitHost');
  const decodeHost = document.getElementById('xrayDecodeHost');
  const fieldBox = document.getElementById('xrayFieldsBox');
  const fieldHost = document.getElementById('xrayFieldHost');
  if (!host) return;
  xrayState.mountedVk = null;
  host.innerHTML = '';
  if (decodeHost) decodeHost.innerHTML = '';
  if (fieldHost) fieldHost.innerHTML = '';
  const raw = state.schema?.variants?.[vk];
  if (!raw) {
    host.innerHTML = `<div class="xr-warn">winner ${escapeHtml(vk)} is not `
      + `in the loaded ${escapeHtml(state.arch || '')} schema — grid ` + `unavailable (stale schema in this tab? reload)</div>`;
    if (fieldBox) fieldBox.hidden = true;
    renderXrayLegend();
    return;
  }
  renderBitLayout(host, { key: vk, ...raw }, decodeHost, fieldHost);
  host._onDecodeSettle = xrayOnSettle;
  xrayState.mountedVk = vk;
  if (fieldBox) fieldBox.hidden = false;
  xraySetGridIc(hex);
  renderXrayLegend();
}

// Hovering an entry lights every bit of that category.
function renderXrayLegend() {
  const lg = document.getElementById('xrayLegend');
  if (!lg) return;
  const regions = document.getElementById('xrayBitHost')
    ?._bitLayoutState?.regions;
  // One latch per legend, cleared before its entries are replaced.
  const hover = lg._hover || (lg._hover = hoverLatch(item => {
    const grid = document.getElementById('xrayBitHost');
    grid?.querySelectorAll('.bit.xr-hl').forEach(c => c.classList.remove('xr-hl'));
    const kind = item && item.dataset.kind;
    if (!kind) return;
    const sel = kind === 'op0' ? '.bit.op0,.bit.op1,.bit.op2,.bit.op3,.bit.op4' : '.bit.' + kind;
    grid?.querySelectorAll(sel).forEach(c => c.classList.add('xr-hl'));
  }, { warms: false }));
  hover.now();
  if (!regions) { lg.hidden = true; lg.innerHTML = ''; return; }
  const KINDS = [
    ['opcode', 'opcode / routing bits'],
    ['predicate', 'predicate guard'],
    ['op0', 'operand fields'],
    ['modgrp', 'modifier groups'],
    ['flag', 'single-bit flags'],
    ['routing', 'routing flag (not a modifier)'],
    ['structural', 'structural flag (unmodeled)'],
    ['reserved', 'reserved bits'],
    ['ctrl', 'scheduling control word'],
  ];
  const counts = {};
  for (const r of regions) {
    const k = /^op\d$/.test(r.kind) ? 'op0' : r.kind;
    counts[k] = (counts[k] || 0) + 1;
  }
  lg.innerHTML = KINDS.filter(([k]) => counts[k]).map(([k, label]) =>
    `<span class="legend-item xr-legend-item" data-kind="${k}">`
    + `<span class="legend-swatch bitcell ${k}"></span>${label} ` + `<span class="xr-dim">(${counts[k]})</span></span>`).join('');
  lg.hidden = false;
  lg.querySelectorAll('.xr-legend-item').forEach(item => {
    lifecycle.listen(item, 'mouseenter', () => hover.set(item));
    lifecycle.listen(item, 'mouseleave', () => hover.set(null));
  });
}

function xrayFlippedBits(aHex, bHex) {
  try {
    let x = BigInt('0x' + aHex) ^ BigInt('0x' + bHex);
    const out = [];
    for (let b = 0; x; b++, x >>= 1n) if (x & 1n) out.push(b);
    return out;
  } catch { return []; }
}

// The resolver's clause: the ic's actual value against what it wanted.
function xrayReasonHtml(r) {
  if (!r) return '';
  const win = (w) => `bits ${formatBitWindows(w)}`;
  const hx = (x) => '0x' + Number(x).toString(16);
  if (r.type === 'opcode_part') {
    return `opcode_part${r.role ? ' ' + escapeHtml(String(r.role)) : ''} @ `
      + `${win([[r.start, r.len]])}: expects ${hx(r.expected)}, ` + `ic has ${hx(r.got)}`;
  }
  if (r.type === 'route_when') {
    const sample = (r.value_set_sample || []).map(hx).join(', ');
    const more = r.value_set_size > (r.value_set_sample || []).length ? ', …' : '';
    return `route_when: selector ${win(r.windows)} = ${hx(r.got)} ∉ its ` + `owned value-set (${r.value_set_size} value`
      + `${r.value_set_size === 1 ? '' : 's'}: {${sample}${more}})`;
  }
  if (r.type === 'routing_disqualify') {
    const f = win([r.field]);
    if (r.mode === 'equals') { return `routing_disqualify: field ${f} == ${hx(r.value)} — a value ` + `this variant cannot represent`; }
    if (r.mode === 'not_equals') { return `routing_disqualify: field ${f} = ${hx(r.got)} ≠ required ` + `${hx(r.value)}`; }
    return `routing_disqualify: field ${f} is nonzero (${hx(r.got)}) — a ` + `sibling models these bits as a live field`;
  }
  return escapeHtml(JSON.stringify(r));
}

function xrayRankChips(rank) {
  if (!rank) return '';
  return `<span class="xr-chip" title="opcode_parts specificity: summed bit lengths of the matched opcode parts (rank component 1, higher wins)">spec ${rank.specificity}</span>`
    + `<span class="xr-chip" title="reserved_bits windows this ic violates (rank component 2, fewer wins). Reserved bits are a tie-break, not a routing gate.">resv✗ ${rank.reserved_violations}</span>`
    + `<span class="xr-chip" title="gold_rows stamp from learning time. Display-only since Gen4 (2026-07-22): not a rank component, and NOT re-verified against the current corpus, which may not reproduce it. Provenance, not a witness count.">gold ${Number(rank.gold_rows).toLocaleString()}</span>`
    + `<span class="xr-chip xr-chip-dim" title="Schema file order (final tie-break: first wins)">#${rank.file_idx}</span>`;
}

// 'ok' a semantic component decided; 'alias' file order broke a benign tie (tie_is_alias === true); 'alarm'
// only when tie_is_alias === false; 'unknown' when absent: no defect wording, no benign claim, no oracle auto-fire.
function xrayDecideTone(w) {
  if (!w || !w.decided_by) return null;
  if (w.decided_by === 'gold_rows' || w.decided_by === 'file_order') {
    if (w.tie_is_alias === true) return 'alias';
    if (w.tie_is_alias === false) return 'alarm';
    return 'unknown';
  }
  return 'ok';
}

// `winnerMatch` is the winner's oracle_match (undefined = never compared). 'defect' needs no routed winner,
// or a compared winner that differs while another candidate matches; a runner match with the winner
// untested is 'incomplete'. A negative result is a modeling 'gap' only when oracle.complete === true.
function xrayOracleVerdict(o, curVk, winnerMatch) {
  if (!o) return null;
  if (!o.available) return { kind: 'unavailable' };
  if (o.illegal) return { kind: 'illegal' };
  const agrees = o.agrees_with || null;
  if (agrees && curVk && agrees === curVk) return { kind: 'match', vk: agrees };
  if (agrees) {
    if (!curVk || winnerMatch === false) return { kind: 'defect', vk: agrees };
    return { kind: 'incomplete', vk: agrees, winnerUntested: true };
  }
  if (o.complete === true) return { kind: 'gap' };
  return { kind: 'incomplete' };
}

// Which rank component decided against the best other qualifier.
function xrayDecidedByChip(w) {
  const tone = xrayDecideTone(w);
  if (!tone) return '';
  const cls = tone === 'ok' ? 'xr-badge-decide-ok' : tone === 'alias' ? 'xr-badge-decide-alias'
      : tone === 'unknown' ? 'xr-badge-decide-unknown' : 'xr-badge-alarm';
  const n = (x) => Number(x).toLocaleString();
  const vk = w.decided_against ? escapeHtml(w.decided_against) : '';
  const m = w.margin || [];
  let label, title;
  if (w.decided_by === 'only_candidate') {
    label = 'decided by: only candidate';
    title = 'No other variant survived the routing gates for these bits: the win is structural, with nothing to tie-break against';
  } else if (w.decided_by === 'specificity') {
    label = `decided by specificity (${m[0]} vs ${m[1]})`;
    title = `The winner matches ${m[0]} opcode_part bits vs ${vk}’s ${m[1]}: a semantic decision on the instruction’s own routing bits`;
  } else if (w.decided_by === 'reserved') {
    label = `decided by reserved fit (${m[0]} vs ${m[1]} violations)`;
    title = `These bits violate ${m[0]} of the winner’s reserved windows vs ${m[1]} of ${vk}’s: an encoding-fit decision`;
  } else {
    const what = w.decided_by === 'gold_rows' ? `corpus evidence (gold_rows ${n(m[0])} vs ${n(m[1])})`
      : `file order (#${m[0]} vs #${m[1]})`;
    const by = w.decided_by === 'gold_rows' ? 'corpus statistics are' : 'arbitrary schema file order is';
    if (tone === 'alias') {
      label = `decided by ${what} — benign alias tie`;
      title = `The semantic rank components (specificity, reserved fit) tie with ${vk} and an arbitrary component broke the tie, but both variants render IDENTICAL text for these exact bits, so the pick cannot change decode semantics`;
    } else if (tone === 'unknown') {
      label = `decided by ${what} — alias status unverified`;
      title = `The semantic rank components (specificity, reserved fit) tie with ${vk} and an arbitrary component broke the tie. The runner-up’s render is unavailable, so it is UNKNOWN whether this tie changes decode text; neither benign nor a defect is claimed. Use ⚖ check nvdisasm below to adjudicate.`;
    } else {
      label = `decided by ${what} — recorded routing defect`;
      title = `The semantic rank components (specificity, reserved fit) tie with ${vk} and the rendered text DIFFERS: ${by} deciding decode semantics, the naive-routing disease. Every text-changing tie on the semantic key is recorded in the gen2 route_overlaps worklist for the partial-order routing migration.`;
    }
  }
  return `<span class="xr-badge xr-decide ${cls}" title="${title}">${escapeHtml(label)}</span>`;
}

function xrayCondHtml(cond) {
  const met = !!cond.met;
  const cls = met ? 'xr-cond-ok' : 'xr-cond-bad';
  const mark = met ? '✓' : '✗';
  let label = '', title = '';
  if (cond.kind === 'opcode_part') {
    label = `op[${cond.start}:${cond.len}]=${cond.got}`;
    title = `opcode_part${cond.role ? ' (' + cond.role + ')' : ''}: bits [${cond.start}..${cond.start + cond.len - 1}] must equal ${cond.expected}; got ${cond.got} — ${met ? 'MET' : 'NOT met'}`;
  } else if (cond.kind === 'routing_disqualify') {
    label = `¬dq[${cond.field[0]}:${cond.field[1]}]`;
    const rule = cond.mode === 'nonzero' ? 'nonzero' : `${cond.mode} ${cond.value}`;
    title = `routing_disqualify: field [${cond.field[0]}..${cond.field[0] + cond.field[1] - 1}] disqualifies when ${rule}; got ${cond.got} — clause ${met ? 'does NOT fire (survives)' : 'FIRES (eliminated)'}`;
  } else if (cond.kind === 'route_when') {
    const w = (cond.windows || []).map(x => `${x[0]}:${x[1]}`).join(',');
    label = `rw[${w}]∈set`;
    const s = (cond.value_set_sample || []).join(',');
    const more = cond.value_set_size > (cond.value_set_sample || []).length ? ',…' : '';
    title = `route_when: field ${w} value must be in the ${cond.value_set_size}-value set {${s}${more}}; got ${cond.got} — ${met ? 'IN set' : 'NOT in set'}`;
  } else { return ''; }
  return `<span class="xr-cond ${cls}" title="${escapeHtml(title)}">${mark} ${escapeHtml(label)}</span>`;
}
function xrayConditionsHtml(conds) {
  if (!conds || !conds.length) return '';
  return `<div class="xr-conds">${conds.map(xrayCondHtml).join('')}</div>`;
}

// Idempotent.
function renderXrayPanels() {
  const d = xrayState.data;
  const empty = document.getElementById('xrayEmpty');
  const winEl = document.getElementById('xrayWinner');
  const cmpEl = document.getElementById('xrayCompare');
  const gridWrap = document.getElementById('xrayGridWrap');
  const candsEl = document.getElementById('xrayCands');
  if (!winEl || !cmpEl || !gridWrap || !candsEl) return;
  if (!d) {
    if (empty) empty.hidden = false;
    winEl.hidden = cmpEl.hidden = gridWrap.hidden = candsEl.hidden = true;
    return;
  }
  if (empty) empty.hidden = true;
  const origin = xrayState.origin;
  const curVk = d.winner ? d.winner.vk : null;
  const isFlip = !!(origin && origin.hex !== d.ic_hex);
  const vkChanged = isFlip && (origin.vk || null) !== (curVk || null);

  // Every degraded state is visible, or an unverified winner would look verified.
  let warn = '';
  if (d.engine && d.engine.checked && d.engine.agrees === false) {
    warn += `<span class="xr-badge xr-badge-alarm" title="The resident Rust engine routes these bits to ${escapeHtml(String(d.engine.vk))} but the analysis ranked ${escapeHtml(String(curVk))}: a resolver-parity bug, please report">engine disagrees</span>`;
  } else if (d.engine && (!d.engine.checked || d.engine.error)) {
    warn += `<span class="xr-badge xr-badge-alarm" title="The resident Rust engine could not be consulted for this ic (${escapeHtml(String(d.engine.error || 'check did not run'))}), so the winner is UNVERIFIED against the engine">engine check failed</span>`;
  }
  if (d.mirror && d.mirror.agrees === false) {
    warn += `<span class="xr-badge xr-badge-alarm" title="The in-process routing mirror picked ${escapeHtml(String(d.mirror.vk))}: a resolver-parity bug, please report">mirror disagrees</span>`;
  }
  const nMirrorMM = (d.candidates || []).filter(c => c.mirror_mismatch).length;
  if (nMirrorMM) {
    warn += `<span class="xr-badge xr-badge-alarm" title="${nMirrorMM} candidate verdict${nMirrorMM === 1 ? '' : 's'} disagree${nMirrorMM === 1 ? 's' : ''} with the sanctioned routing mirror (flagged ⚠ in the table below): a resolver-parity bug, please report">${nMirrorMM} mirror mismatch${nMirrorMM === 1 ? '' : 'es'}</span>`;
  }
  const ctrlChip = d.ctrl
    ? `<span class="xr-chip" title="Scheduling control word of these bits (wait-barrier mask : read-bar : write-bar : yield : stall)">${escapeHtml(d.ctrl)}</span>`
    : '';
  const archChip = `<span class="xr-chip xr-chip-dim" title="Architecture of this explanation; follows the global selector">${escapeHtml(displayArch(d.arch || ''))}</span>`;
  const icChip = `<code class="xr-chip xr-chip-dim" title="The explained 128-bit encoding (ic order)">${escapeHtml(d.ic_hex)}</code>`;
  const changedBadge = vkChanged
    ? `<span class="xr-badge xr-badge-changed" title="The winning variant differs from the pinned original's: this flip crossed a routing boundary">variant changed</span>`
    : '';
  if (d.winner) {
    const w = d.winner;
    const opName = w.base_name || '';
    const vkLink = opName && state.opList.find(o => o.name === opName) ? makeNavLink(buildOpHash(opName, w.vk), escapeHtml(w.vk),
                    { cls: 'xr-vk-link' }) : `<code class="xr-chip">${escapeHtml(w.vk)}</code>`;
    winEl.innerHTML =
      `<div class="xr-win-row">`
      + `<span class="xr-badge xr-badge-winner">winner</span>`
      + `<code class="xr-win-text">${escapeHtml(w.text || '(decode failed)')}</code>` + changedBadge
      + `</div><div class="xr-win-meta">${vkLink}${xrayRankChips(w.rank)}` + xrayDecidedByChip(w)
      + ctrlChip + archChip + icChip + warn + `</div>`;
  } else {
    winEl.innerHTML =
      `<div class="xr-win-row">`
      + `<span class="xr-badge xr-badge-none">no variant routes these bits</span>`
      + changedBadge + `</div><div class="xr-win-meta">${ctrlChip}${archChip}${icChip}${warn}</div>`;
  }
  winEl.hidden = false;

  const anyFlips = xrayState.history.length > 1 || isFlip;
  if (anyFlips && origin) {
    let body;
    if (!isFlip) {
      body = `<div class="xr-identical xr-dim">at the pinned original — click bits in the grid to flip and compare</div>`;
    } else {
      const flips = xrayFlippedBits(origin.hex, d.ic_hex);
      const flipsStr = flips.length <= 8 ? `bit${flips.length === 1 ? '' : 's'} ${flips.join(', ')}` : `${flips.length} bits`;
      const curText = d.winner ? d.winner.text : null;
      const head =
        `<div class="xr-cmp-head"><span class="xr-chip" title="Bits that differ from the pinned original">Δ ${escapeHtml(flipsStr)}</span>`
        + changedBadge
        + `<button id="xrayPinBtn" class="xr-hist-chip" title="Also resets the history strip">📌 pin current as original</button></div>`;
      if (origin.text != null && curText != null) {
        if (origin.text === curText) {
          body = head + `<div class="xr-cmp-row"><span class="xr-cmp-lbl">both</span><code>${escapeHtml(curText)}</code></div>`
            + `<div class="xr-identical">decode identical — flipping ${escapeHtml(flipsStr)} does not change the rendered instruction`
            + (vkChanged ? ' (but the routed variant DID change — see the badge)' : '') + `</div>`;
        } else {
          const [oh, nh] = diffSassHtml(origin.text, curText);
          body = head
            + `<div class="xr-cmp-row"><span class="xr-cmp-lbl">original</span><code>${oh}</code></div>`
            + `<div class="xr-cmp-row"><span class="xr-cmp-lbl">flipped</span><code>${nh}</code></div>`;
        }
      } else if (origin.text == null && curText == null) {
        body = head + `<div class="xr-identical">neither encoding routes to any variant</div>`;
      } else if (curText == null) {
        body = head + `<div class="xr-cmp-row"><span class="xr-cmp-lbl">original</span><code>${escapeHtml(origin.text)}</code></div>`
          + `<div class="xr-cmp-row"><span class="xr-cmp-lbl">flipped</span><span class="xr-dim">no variant routes the flipped encoding</span></div>`;
      } else {
        body = head
          + `<div class="xr-cmp-row"><span class="xr-cmp-lbl">original</span><span class="xr-dim">did not route to any variant</span></div>`
          + `<div class="xr-cmp-row"><span class="xr-cmp-lbl">flipped</span><code>${escapeHtml(curText)}</code></div>`;
      }
    }
    const hist = xrayState.history.map(h => {
      const cur = h === d.ic_hex;
      const isOrig = h === origin.hex;
      const dBits = isOrig ? 0 : xrayFlippedBits(origin.hex, h).length;
      const label = isOrig ? 'original' : `Δ${dBits} ·…${h.slice(-6)}`;
      return `<button class="xr-hist-chip${cur ? ' xr-cur' : ''}" ` + `data-xr-hex="${h}" title="${cur ? 'Shown now: ' : ''}`
        + `0x${h}${isOrig ? ' (the pinned original)' : `, ${dBits} bit${dBits === 1 ? '' : 's'} from the original`}">`
        + `${escapeHtml(label)}</button>`;
    }).join('');
    cmpEl.innerHTML = body
      + `<div class="xr-hist" title="The last 25 encodings visited this session; older ones drop off. The original stays pinned first.">${hist}</div>`;
    cmpEl.hidden = false;
  } else {
    cmpEl.hidden = true;
    cmpEl.innerHTML = '';
  }

  gridWrap.hidden = !xrayState.mountedVk && !document.getElementById('xrayBitHost')?.innerHTML;
  // An unroutable ic keeps the previous grid, loudly: the layout shown is hypothetical.
  const gridWarn = document.getElementById('xrayGridWarn');
  if (gridWarn) {
    const stale = !d.winner && !!xrayState.mountedVk;
    gridWarn.hidden = !stale;
    gridWarn.innerHTML = stale ? `⚠ no variant routes this encoding on ${escapeHtml(displayArch(d.arch || ''))} — `
        + `the grid below keeps the PREVIOUS winner's ` + `(<code>${escapeHtml(xrayState.mountedVk)}</code>) layout as a `
        + `HYPOTHETICAL reading; its field ownership does NOT apply to these bits` : '';
  }

  const cands = d.candidates || [];
  // The runner-up: the one row the decided-by comparison was made against.
  const decideTone = d.winner ? xrayDecideTone(d.winner) : null;
  const decideAgainst = (d.winner && d.winner.decided_against) || null;
  let ruMark = '';
  if (decideAgainst && decideTone) {
    const on = d.winner.decided_by === 'gold_rows' ? 'corpus evidence (gold_rows)' : 'schema file order';
    const ruTitle = decideTone === 'alarm'
      ? `The best-ranked other qualifier. The winner beats it only on ${on} and the rendered text DIFFERS: a recorded routing defect (gen2 route_overlaps worklist).`
      : decideTone === 'alias'
        ? `The best-ranked other qualifier. It loses only on ${on} but renders IDENTICAL text for these bits: a benign alias tie.`
        : decideTone === 'unknown'
          ? `The best-ranked other qualifier. It loses only on ${on} and its render is unavailable, so it is UNKNOWN whether this tie changes decode text (use ⚖ check nvdisasm to adjudicate).`
          : 'The best-ranked other qualifier: the winner’s decided-by comparison is against this row';
    ruMark = `<span class="xr-st xr-st-ru xr-st-ru-${decideTone}" title="${ruTitle}">runner-up</span>`;
  }
  const o = d.oracle || null;
  const oracleOn = !!(o && o.available && !o.illegal && o.text != null);
  let oracleHtml = '';
  if (!o && (offSentence(d) || state.shared)) {
    // A shared studio keeps nvdisasm off: its sentence, in place of the button.
    oracleHtml = `<div class="xr-oracle-row">${escapeHtml(offSentence(d) || state.sharedSentences.nvdisasm || '')}</div>`;
  } else if (!o) {
    oracleHtml = `<div class="xr-oracle-bar"><button id="xrayOracleBtn" class="xr-oracle-btn" title="Ask nvdisasm, the ISA oracle and only ground truth, to read these exact bits; force-decode every candidate as if it owned them; and mark which candidate, if any, matches. Runs automatically when an arbitrary tie-break changes decode text.">⚖ check nvdisasm — which candidate is right?</button></div>`;
  } else if (!o.available) {
    oracleHtml = `<div class="xr-oracle-row xr-oracle-unavail">nvdisasm unavailable: ${escapeHtml(o.error || 'unknown error')}</div>`;
  } else if (o.illegal) {
    oracleHtml = `<div class="xr-oracle-row xr-oracle-illegal">`
      + `<span class="xr-oracle-lbl">nvdisasm</span><span>rejects this encoding (illegal instruction)`
      + (curVk ? ` — our router still reads it as <code>${escapeHtml(curVk)}</code>` : ` — and no variant routes it (agreement)`)
      + `</span></div>`;
  } else {
    const wRec = curVk ? cands.find(c => c.vk === curVk) : null;
    const verdict = xrayOracleVerdict(
      o, curVk, wRec ? wRec.oracle_match : undefined);
    const agrees = o.agrees_with || null;
    const tick = verdict.kind === 'match'
      ? `<span class="xr-st xr-nv-match" title="Compared after normalization: routing is oracle-confirmed at this ic">✓ matches winner</span>`
      : '';
    const incChip = o.complete === false
      ? `<span class="xr-chip xr-oracle-inc" title="Adjudication is INCOMPLETE: ${escapeHtml(o.incomplete_reason || 'not every candidate was compared')}. Only ${o.compared} of ${o.total_candidates} candidates carry a forced decode to compare.">compared ${o.compared}/${o.total_candidates}</span>`
      : '';
    oracleHtml =
      (verdict.kind === 'defect'
        ? `<div class="xr-oracle-defect" title="nvdisasm's reading of these exact bits equals the forced decode of a candidate the router did not pick: a live routing defect (the gen2 route_overlaps class). A positive match is proof even when the comparison set is incomplete.">ROUTING DEFECT AT THIS IC — nvdisasm reads these bits as <code>${escapeHtml(agrees)}</code>'s form, but our router ${curVk ? `picked <code>${escapeHtml(curVk)}</code>` : 'routes these bits to NOTHING'}</div>`
        : '') + (verdict.kind === 'gap'
        ? `<div class="xr-oracle-gap" title="Every candidate sharing the opcode window was force-decoded and compared (complete adjudication), and none matches. No variant of this schema renders nvdisasm's text for these bits.">nvdisasm's reading matches NO candidate — modeling gap</div>`
        : '') + (verdict.kind === 'incomplete' ? (verdict.winnerUntested
          ? `<div class="xr-oracle-inc-banner" title="The winner's own render failed, so it was never compared. It could render the identical text (an alias), so a routing-defect claim would be unproven. Fix or retry the render to adjudicate.">adjudication INCOMPLETE — nvdisasm matches <code>${escapeHtml(String(agrees))}</code>, but the WINNER could not be compared</div>`
          : `<div class="xr-oracle-inc-banner" title="Why incomplete: ${escapeHtml(o.incomplete_reason || 'not every candidate was compared')}. An uncompared candidate could still match, so no modeling-gap claim is made.">adjudication INCOMPLETE — nvdisasm matched none of the ${o.compared} compared candidates (of ${o.total_candidates})</div>`)
        : '')
      + `<div class="xr-oracle-row" title="The ground truth every forced decode below is compared against (✓/✗ per row)"><span class="xr-oracle-lbl">nvdisasm</span><code class="xr-oracle-text">${escapeHtml(o.text || '(empty)')}</code>${tick}${incChip}</div>`;
  }
  const note =
    `${d.n_candidates} candidate${d.n_candidates === 1 ? '' : 's'} share ` + `this ic's value in their own opcode window on `
    + `${escapeHtml(displayArch(d.arch || ''))} — rank key: (opcode_parts `
    + `specificity, fewer reserved violations, file order); gold_rows is `
    + `shown for evidence context but no longer routes (Gen4 2026-07-22)` + (d.candidates_truncated
       ? ` · table truncated to ${cands.length}` : '') + (d.forced_truncated ? ' · forced decodes truncated (cap)' : '');
  if (!cands.length) {
    // An empty array with n_candidates>0 is a payload gap, not "no known instruction".
    const knownElsewhere = (d.n_candidates > 0) || d.winner;
    candsEl.innerHTML = `<h3>Routing competition</h3>` + (knownElsewhere ? `<div class="xr-cands-note">candidate table unavailable — the `
          + `server knows ${d.n_candidates || 'at least one'} candidate`
          + `${d.n_candidates === 1 ? '' : 's'} for these bits but shipped ` + `none in this payload</div>`
        : `<div class="xr-cands-note">no variant shares this ic's ` + `opcode-window value on ${escapeHtml(displayArch(d.arch || ''))} — `
          + `nothing to route to (the opcode bits match no known instruction)</div>`) + oracleHtml;
    candsEl.hidden = false;
    return;
  }
  const rows = cands.map(c => {
    const isWin = curVk != null && c.vk === curVk;
    const st = isWin ? 'winner' : (c.qualified ? 'qualified' : 'eliminated');
    const stTip = !isWin && c.qualified ? ' title="Accepts these bits but loses on the rank key"' : '';
    const stBadge = `<span class="xr-st xr-st-${st}"${stTip}>${st}</span>` + (c.mirror_mismatch
         ? `<span class="xr-st xr-st-mm" title="This verdict DISAGREES with the sanctioned routing mirror (variant_resolve): a resolver-parity bug, please report">⚠ mirror</span>`
         : '') + (c.vk === decideAgainst ? ruMark : '');
    const opName = c.base_name || '';
    const vkCell = opName && state.opList.find(o => o.name === opName) ? makeNavLink(buildOpHash(opName, c.vk), escapeHtml(c.vk),
                    { cls: 'xr-vk-link' }) : escapeHtml(c.vk);
    const resvWins = c.reserved_violated_windows || [];
    const rank = c.rank ? `<td class="xr-num">${c.rank.specificity}</td>`
        + `<td class="xr-num"${resvWins.length ? ` title="Violated reserved windows: ${escapeHtml(resvWins.map(w => formatBitWindows([w])).join('; '))}"` : ''}>${c.rank.reserved_violations}</td>`
        + `<td class="xr-num">${Number(c.rank.gold_rows).toLocaleString()}</td>`
        + `<td class="xr-num xr-dim">#${c.rank.file_idx}</td>`
      : `<td class="xr-num xr-dim">·</td><td class="xr-num xr-dim">·</td>`
        + `<td class="xr-num xr-dim" title="Not a factor: this variant never reached ranking">${Number(c.gold_rows).toLocaleString()}</td>`
        + `<td class="xr-num xr-dim">#${c.file_idx}</td>`;
    const nvBadge = oracleOn ? (c.oracle_match === true
        ? `<span class="xr-st xr-nv-match" title="This candidate's forced decode matches nvdisasm's reading of these exact bits (normalized): ground truth reads them as this variant's form">✓ nv</span>`
        : c.oracle_match === false
          ? `<span class="xr-st xr-nv-diff" title="This candidate's forced decode differs from nvdisasm's reading">✗ nv</span>`
          : `<span class="xr-st xr-nv-none" title="No rendered text to compare against nvdisasm (render cap or decode failure)">· nv</span>`)
      : '';
    const forcedLine = c.forced_text != null && c.text == null
      ? `<div class="xr-forced-line"><span class="xr-forced-lbl" title="The ic decoded as if this variant owned these bits: mechanical field extraction under its own windows, with routing (including this row's elimination) ignored">forced</span><code class="xr-cand-text">${escapeHtml(c.forced_text)}</code></div>`
      : '';
    const what = (!c.qualified ? `<span class="xr-elim-reason">${xrayReasonHtml(c.eliminated_by)}</span>${forcedLine}` : (c.text
         ? `<code class="xr-cand-text">${escapeHtml(c.text)}</code>` : (c.text_error
            ? `<span class="xr-elim-reason">render failed: ${escapeHtml(c.text_error)}</span>` : forcedLine
              || `<span class="xr-dim" title="Rendered text is capped to the top qualifiers">—</span>`))) + xrayConditionsHtml(c.conditions);
    return `<tr class="xr-${st}"><td>${stBadge}${nvBadge}</td>`
      + `<td class="xr-vk">${vkCell}</td>${rank}<td class="xr-what">${what}</td></tr>`;
  }).join('');
  candsEl.innerHTML =
    `<h3>Routing competition</h3><div class="xr-cands-note">${note}</div>` + oracleHtml
    + `<div class="xr-cands-scroll"><table class="xr-cands"><thead><tr>` + `<th>status</th><th>variant</th>`
    + `<th class="xr-num" title="Rank component 1: summed matched opcode_part bit lengths (higher wins)">spec</th>`
    + `<th class="xr-num" title="Rank component 2: reserved_bits windows the ic violates (fewer wins)">resv✗</th>`
    + `<th class="xr-num" title="gold_rows stamp from learning time. Display-only since Gen4 (2026-07-22), no longer a rank component.">gold</th>`
    + `<th class="xr-num" title="Final tie-break: schema file order (first wins)">file</th>`
    + `<th>decode / why eliminated · routing conditions (✓ met · ✗ not)</th>` + `</tr></thead><tbody>${rows}</tbody></table></div>`;
  candsEl.hidden = false;
}

// Rides the hash machinery so arch, Back and deep links behave. Closes full-screen without popping its sentinel
// and reuses that entry: popping is async and would race the push.
function goToHash(hash) {
  if (vizFsState && vizFsState.open) {
    exitVizFullscreen('hashchange');
    history.replaceState(null, '', hash);
  } else if (location.hash !== hash) { history.pushState(null, '', hash); }
  reapplyHash();
}

function xrayNavigate(icHex, arch) {
  const h = normalizeIcHex(icHex);
  if (!h) return;
  const a = arch || state.arch || state.archPrimary;
  goToHash(`#arch:${encodeURIComponent(a)}/view:xray/ic:${h}`);
}

// With byte recovery (firstMatchAddr's matcher). matched:false means no matching row carried bytes and
// `ic` is merely the first byte-carrying row; callers must say so.
function firstMatchIcHex(d) {
  if (!d || !d.sass || !d.ic) return null;
  const re = corpusState.query ? corpusQueryRegex() : null;
  const lit = (corpusState.query && !re) ? (corpusState.nocase ? corpusState.query.toLowerCase() : corpusState.query) : null;
  let firstAny = null;
  for (let i = 0; i < d.sass.length; i++) {
    const icx = d.ic[i];
    if (!icx) continue;
    if (firstAny == null) firstAny = icx;
    if (!corpusState.query) break;
    const text = d.sass[i][1];
    if (re) { re.lastIndex = 0; if (re.test(text)) return { ic: icx, matched: true }; }
    else if (lit && (corpusState.nocase ? text.toLowerCase() : text).includes(lit)) return { ic: icx, matched: true };
  }
  return firstAny ? { ic: firstAny, matched: !corpusState.query } : null;
}

// Through the live decoder, so the page opens on the real variant with the bits pinned (ic:); an encoding
// unroutable on this SM opens in X-ray, which can say why. `current()` drops an answer the reader moved on
// from; `fail(why)` reports a failed request.
function routeIcToInstruction(icHex, arch, current, fail) {
  const hex = String(icHex).replace(/^0x/i, '').padStart(32, '0');
  return postJson('/api/decode', { hex, arch }).then(lifecycle.guard(dec => {
    if (!current()) return;
    if (dec && dec.ok && dec.matched && dec.vk && dec.base_name) {
      const hash = '#arch:' + encodeURIComponent(arch) + '/' + encodeURIComponent(dec.base_name)
        + '/v:' + encodeURIComponent(dec.vk) + '/ic:' + encodeURIComponent(hex)
        + searchUnderDrawerParts().map(p => '/' + p).join('');
      goToHash(hash);
    } else {
      xrayNavigate(hex, arch);
    }
  })).catch(lifecycle.guard(err => fail(`decode request failed: ${err.message}`)));
}
function openSearchKernelInstr(kid, btn, arch) {
  if (!Number.isFinite(kid)) return;
  const rowArch = arch || state.arch;
  const orig = btn ? btn.innerHTML : '';
  const row = btn?.closest('.search-kernel');
  const seq = lifecycle.advance('searchInstr'), archSeq = lifecycle.version('archSwitch'), searchSeq = lifecycle.version('corpus');
  const current = () => seq === lifecycle.version('searchInstr') && archSeq === lifecycle.version('archSwitch') && searchSeq === lifecycle.version('corpus')
    && state.view === 'search' && (!btn || btn.isConnected);
  const restore = () => { if (btn) { btn.disabled = false; btn.innerHTML = orig; } };
  row?.querySelector('.skr-action-status')?.remove();
  const fail = (why) => {
    if (!btn) return;
    restore();
    if (!current()) return;
    const note = document.createElement('div');
    note.className = 'skr-action-status';
    note.setAttribute('role', 'status');
    note.textContent = `Instruction unavailable: ${why}.`;
    row?.querySelector('.skr-head')?.after(note);
  };
  const toInstr = (d) => {
    if (!current()) return;
    const m = firstMatchIcHex(d);
    if (!m) { fail(d.ic_error || 'no recovered bytes for this kernel'); return; }
    if (!m.matched) { fail('no matching row has bytes'); return; }
    if (btn) { btn.disabled = true; btn.textContent = 'routing…'; }
    routeIcToInstruction(m.ic, rowArch, () => { restore(); return current(); }, fail);
  };
  const key = kernelKey(rowArch, kid);
  const cached = corpusState.kernelCache.get(key);
  if (cached) { toInstr(cached); return; }
  if (btn) { btn.disabled = true; btn.textContent = 'loading…'; }
  fetchJson('/api/kernel?id=' + kid + '&arch=' + encodeURIComponent(rowArch)).then(lifecycle.guard(d => {
      restore();
      if (!current()) return;
      if (!d || !d.ok) { fail(d?.error || 'kernel load failed'); return; }
      const raced = corpusState.kernelCache.get(key);
      if (raced) d = raced;
      corpusState.kernelCache.set(key, d);
      toInstr(d);
    })).catch(lifecycle.guard(err => fail(`kernel request failed: ${err.message}`)));
}
// `rowArch`: the arch of the row's kernel record when the button carries none.
function openLineInstr(btn, rowArch) {
  const ic = btn && btn.dataset.ic;
  if (!ic) return;
  const arch = btn.dataset.arch || rowArch || state.arch;
  const row = btn.closest('.search-kernel');
  const seq = lifecycle.advance('searchInstr'), archSeq = lifecycle.version('archSwitch'), searchSeq = lifecycle.version('corpus');
  const current = () => seq === lifecycle.version('searchInstr') && archSeq === lifecycle.version('archSwitch') && searchSeq === lifecycle.version('corpus')
    && state.view === 'search';
  row?.querySelector('.skr-action-status')?.remove();
  btn.classList.add('busy');
  routeIcToInstruction(ic, arch, () => { btn.classList.remove('busy'); return current(); }, why => {
    btn.classList.remove('busy');
    if (!current()) return;
    // With no corpus row to hold a note (the full-screen visualizer's ✚), X-ray opens the bits and says why.
    if (!row) { xrayNavigate(ic, arch); return; }
    const note = document.createElement('div');
    note.className = 'skr-action-status';
    note.setAttribute('role', 'status');
    note.textContent = `Instruction unavailable: ${why}.`;
    row?.querySelector('.skr-head')?.after(note);
  });
}

// A visualizer row's ✚ opens its bits in the Encoding Lab over Corpus Search, as a line's ↗ does (it used to
// open X-ray); an encoding this SM cannot route still opens in X-ray, which says why.
// The row's kernel record names its arch.
function bindXrayButtons() {
  lifecycle.listen(document, 'click', (e) => {
    const btn = e.target.closest && e.target.closest('.ks-xray-btn');
    if (!btn || !btn.dataset.ic) return;
    e.preventDefault();
    e.stopPropagation();
    const scroll = btn.closest('.ks-viz-scroll');
    const d = scroll ? kernelDataForScroll(scroll) : null;
    openLineInstr(btn, d && d.arch);
  }, true);  // capture: a ✚ inside a clickable row must not toggle the row
}

export { bindXrayButtons, initXrayView, openLineInstr, openSearchKernelInstr, renderCoverage,
  xrayApplyHashIc, xrayClear, xrayNavigate };
