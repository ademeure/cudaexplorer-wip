export const meta = {
  name: 'e0591-final',
  description: 'Assemble E0591: README head, consolidated E0590 erratum, wiki page updates, rates.json; each checked adversarially',
  phases: [{ title: 'Write', detail: 'head, erratum, 2 pages, rates.json' }, { title: 'Check', detail: 'adversarial fidelity/governance checks' }],
}
const SP = '<scratch>'
const T = `${SP}/tc5`
const WIKI = '<records>/wiki'
const R90 = `${WIKI}/experiments/E0590-tcgen05-inline-sass-microbench`
const R91 = `${WIKI}/experiments/E0591-tcgen05-gap-closure`
const SECS = (args && args.sections) || ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
const SECFILES = SECS.map(k => `${T}/wf/e0591_sec_${k}.json`).join(', ')
const CTX = `Context: tcgen05 microbenchmarks on B200 (sm_100a) and B300 (sm_103a) via KernelScope inline SASS + Modal KernelBox. Sealed parent record
E0590 (${R90}/README.md, ~4300 lines; grep, read relevant parts; called E0589 in older files). This round is follow-up record E0591
(${R91}/; called E0590 in package files: map "E0589"->E0590 and "E0590"->E0591 when reading package texts). The CHECKED section outputs
are ${SECFILES}: use field 'checked' (section_md, e0590_erratum, wiki_facts, still_open); 'draft' is superseded. Package results+reviews:
${T}/wf/e0591_<pkg>.json; package dirs ${T}/x_<pkg>/ (each will be copied into E0591 as x_<pkg>/). Governance: ${WIKI}/CLAUDE.md (provenance tag
on every number, e.g. [A:E0591 sm_100a@B200] / [A:E0591 sm_103a@B300] / [A:E0590 sm_100a@B200]; tri-state verdicts; law scores with misses
named; dense, factual, tables; no boilerplate; written for an LLM paying per token; wikilinks [[page]]). CPU only; no GPU/KernelBox/KernelScope;
do not write under <records> (return text; write scratch files only where told).`
const TXT = { type: 'object', properties: { md: { type: 'string' }, notes: { type: 'array', items: { type: 'string' } } }, required: ['md', 'notes'] }
const JOBS = {
  head: `Write the HEAD of the E0591 README (everything before the per-topic sections, which will follow as '## 1.' .. '## 8.' from the section
files). Contents: '# E0591 — tcgen05 gap closure: the open items of E0590, measured on B200 and B300'; Status SEALED 2026-10-13; an **Identity:**
paragraph (canonical E0591; this record and its parent were renumbered on 2026-10-12 before reaching main: parent E0589->E0590, this E0590->E0591;
inputs and package outputs written before that keep the old numbers — map them); Silicon (B200 sm_100a 148 SMs, B300 sm_103a 148 SMs, boards
from the package files; toolchain: ptxas CUDA 13.4 V13.4.92, build compiler.38855100_0, -O3 -lineinfo, from .note.nv.tkinfo of all 69 local cubins
= ${T}/final/e0590_toolchain.json — this settles E0590 §0.1's unknown toolchain); Brief and method (two-pass triage → triage_final.json, 16 packages
e0590_packages.json, GPU agent + independent CPU reviewer per package wf_gap.js, section writer + adversarial checker wf_sec.js, final assembly
wf_final.js; reviewer corrections win); a '## Headline results' list (5-15 bullets, the most important verdicts across all sections, each tagged and
pointing to its section); '## 0. GPU accounting' with a per-package table (billed GPU-s = sum of gpu_s in ${T}/x_<pkg>/gpu_ledger.jsonl, batches,
items, traps if known) and the session total from ${SP}/mcp/gpu_ledger_all.jsonl, AND the billing correction: modal_wait_s includes unbilled
Modal placement wait (batch timeline submit_to_placed_s vs placed_to_finished_s; KernelBox docs: Modal bills only while the machine is up);
over E0590's 229 batches modal_wait_s summed 9,530 s of which 4,832 s was placement wait and ~3,100 s machine run (script tools/gpu_audit.py) —
so the 'GPU busy 9,384 s for 11 s of kernels' statement made during the campaign overstated billed time ~3x; real per-item cost ~1-1.5 s
(worker spawn+layout+teardown), a trap ~2-3 s; harness lessons (staged cubin refs, salvage on_error, 16 buffers/item, 64 items/batch, lost
submissions on server restart) with the package that found each; '## 0.1 Record layout' (x_<pkg>/, wf/ (package results+reviews, section outputs),
maint_e0590/ etc. per ${T}/final/maint/files_to_add.json, tools/, triage_final.json, e0590_packages.json, rates.json); '## 9. Still open' = union
of the sections' still_open (deduplicated, grouped by topic) + the triage OVERFLOW items not taken up (from triage_final.json) + the
not_measurable list in one table (item, reason). Return md = head (through §0.1) and, in notes[0], the full '## 9. Still open' markdown.`,
  erratum: `Write the consolidated ERRATUM to append to the sealed E0590 README. Inputs: the record-maintenance draft ${T}/final/maint/erratum_maint.md
(already verified on CPU by its author; paths it cites as E0591 maint_e0590/, review_num2/, e0590_producers/ come from files_to_add.json), and every
section's checked e0590_erratum list. Output md = '## ERRATUM 2026-10-13 — corrections and extensions from E0591' with: a first line
'**Headline:** <one sentence: what changed in E0590's claims>'; a summary table (E0590 line, statement (short), verdict WRONG/IMPRECISE/EXTENDED/
RESOLVED-OPEN-ITEM, correction, evidence) ordered by E0590 line; then the maintenance sections (condensed but keeping every number and file);
evidence paths written relative to E0590's directory as ../E0591-tcgen05-gap-closure/<path>; tags [A:E0591 ...]. Verify each quote against
${R90}/README.md at its line (fix line numbers; drop entries whose quote is not in the sealed text). Deduplicate overlapping entries. Also return in
notes[0] a 2-4 line banner to insert directly under E0590's H1: '**ERRATUM (2026-10-13):** <headline> — see [ERRATUM](#erratum-2026-10-13--corrections-and-extensions-from-e0591) at the end.'`,
  page_isa: `Update the wiki page ${WIKI}/tcgen05-sass-isa.md (read it fully) with every wiki_facts entry whose page is 'tcgen05-sass-isa' from the
section files, and with every E0590 erratum correction that touches a statement on this page (grep the page for each corrected E0590 statement).
Revise in place (mutable page; never fork); replace superseded statements, keep both tags where an old number is superseded; add new traps to the
Traps table; keep all still-valid content and tags; link [[tcgen05-and-hmma-b200]] where costs are mentioned. Update the page's 'Linked from' /
sources line to cite E0591. Return the COMPLETE page as md, and in notes the list of changes.`,
  page_perf: `Update the wiki page ${WIKI}/tcgen05-and-hmma-b200.md (read it fully) with every wiki_facts entry whose page is 'tcgen05-and-hmma-b200'
from the section files, and every E0590 erratum correction that touches this page (2-CTA sparse rates, .ws legality, 1-CTA legality now measured
at every N, block-scaled sparse misses, commit arrival laws, multi-issuer/fairness corrections incl. the phase-flip bug, two-CTA contention, B300
laws/clock under load, UR WAR thresholds, STTM queue race, etc.). Revise in place; keep still-valid prior content and tags; update the
'NOT-EVALUATED' section (remove what E0591 settled, add what remains). Return the COMPLETE page as md, and in notes the list of changes.`,
  rates: `Build ${T}/final/e0591/rates.json for E0591 in the same format as ${R90}/rates.json (read its head and gen/build_rates.py there, and
<records>/wiki/tools/experiment_ladder.py classify()): one record per cycles-per-MMA rate that the E0591 section files PUBLISH, with
per_warp[].elapsed (per-rung measurements) and the ladder (reps/M) taken from the package result files (x_<pkg>/res*.json, summary*, ana*.json),
descriptive ids, experiment 'E0591', and the source file per record. Write the producer as ${T}/final/e0591/build_rates.py (python, reads only
x_<pkg> files under ${T}) and run it; then run experiment_ladder's classify() on every record and report counts. Return md = a short report
(records per package, REDERIVABLE count, any published rate you could not back with per-rung data, named).`,
}
const CHECK = {
  head: 'Check every number in this head against the ledgers (${T}/x_<pkg>/gpu_ledger.jsonl gpu_s sums, ${SP}/mcp/gpu_ledger_all.jsonl), ${T}/final/e0590_toolchain.json, the section files and the triage file; every headline bullet must match its section verdict exactly (no strengthening).',
  erratum: 'Open E0590 README at every cited line and confirm the quote is exact; confirm each verdict/correction is supported by the cited section or maintenance evidence (open the evidence files); confirm nothing in the erratum rewrites a claim more strongly than the evidence allows.',
  page_isa: 'Diff against the current page: no still-valid content or provenance tag lost; every new fact traceable to a section file wiki_fact or erratum entry; tags on every number; wikilinks resolve to existing pages (ls ${WIKI}).',
  page_perf: 'Diff against the current page: no still-valid content or provenance tag lost; every new fact traceable to a section file wiki_fact or erratum entry; tags on every number; NOT-EVALUATED section consistent with the sections; wikilinks resolve (ls ${WIKI}).',
  rates: 'Re-run ${T}/final/e0591/build_rates.py yourself, re-classify, and spot-check 10 records against the package raw/result files (slope of rung medians equals the published value); fix the producer if needed and re-run it.',
}
const out = await pipeline(Object.keys(JOBS),
  k => agent(`${CTX}\n\nTASK (${k}): ${JOBS[k]}`, { label: `write:${k}`, phase: 'Write', schema: TXT }),
  (w, k) => w && agent(`${CTX}\n\nYou are an ADVERSARIAL checker for the '${k}' output below. ${CHECK[k].replace(/\$\{T\}/g, T).replace(/\$\{SP\}/g, SP).replace(/\$\{WIKI\}/g, WIKI)}
Fix every problem directly and return the corrected output in the same schema (md complete; notes as in the task).\n\nTASK GIVEN TO THE WRITER:\n${JOBS[k]}\n\nWRITER OUTPUT md:\n${w.md}\n\nWRITER notes:\n${JSON.stringify(w.notes).slice(0, 60000)}`,
    { label: `check:${k}`, phase: 'Check', schema: TXT }).then(c => ({ key: k, draft: w, checked: c })))
return out.filter(Boolean)
