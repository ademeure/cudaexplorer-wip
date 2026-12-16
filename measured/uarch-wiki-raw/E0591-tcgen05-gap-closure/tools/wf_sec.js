export const meta = {
  name: 'e0591-section',
  description: 'Write one E0591 README section from reviewed package results, then adversarially check it against the raw data',
  phases: [{ title: 'Write', detail: 'section writer (reviews win)' }, { title: 'Check', detail: 'adversarial re-derivation + erratum quote check' }],
}
const SP = '<scratch>'
const R90 = '<records>/wiki/experiments/E0590-tcgen05-inline-sass-microbench'
const S = args
const pk = S.pkgs.map(p => `- ${p}: result+review ${SP}/tc5/wf/e0591_${p}.json (fields result.findings_md/open/files, review.verdicts/method_flaws/corrected_md); package dir ${SP}/tc5/x_${p}/ (ledger gpu_ledger.jsonl, raw/, res*/verdicts)`).join('\n')
const RULES = `Context: tcgen05 microbenchmarks on B200 (sm_100a) / B300 (sm_103a) via KernelScope inline SASS + Modal KernelBox. The sealed parent record is
E0590 (${R90}/README.md, ~4300 lines: grep it, read only relevant sections; it was called E0589 until today). This round is follow-up record E0591
(called E0590 in the package texts). NUMBER MAPPING for everything you read in package files: "E0589" means E0590, "E0590" means E0591.
Governance (<records>/wiki/CLAUDE.md): every number carries provenance — tag new results [A:E0591 sm_100a@B200] or [A:E0591 sm_103a@B300]
and cite the evidence file record-relative as \`x_<pkg>/<file>\` (each package dir will be copied into E0591 as x_<pkg>/); tri-state verdicts
CONFIRMED / REFUTED / NOT-EVALUATED; a law needs its a-priori score reported as hits/misses with misses named and, per rule 4d, the number of
DISCRIMINATING cells (cells where the law and its rivals predict differently) — say so when a score is inflated by non-discriminating cells;
rates need per-rung data in the cited file; dense, factual, tables for numbers, no boilerplate.
The independent review (review.verdicts, review.method_flaws, review.corrected_md) WINS over the agent's findings: drop or narrow every claim
the review marks WRONG/UNSUPPORTED exactly as the review says, and carry its method caveats where they limit a claim.
GPU accounting: do not repeat the agents' budget complaints or modal_wait_s figures (they include unbilled placement wait). Report each
package's billed GPU seconds = sum of 'gpu_s' in its gpu_ledger.jsonl (read it), plus items/batches/traps.
CPU only: no GPU/KernelBox/KernelScope calls. Do not write under <records>.`
const OUT = { type: 'object', properties: {
  section_md: { type: 'string', description: 'the complete README section (### headings inside one ## section titled as given)' },
  e0590_erratum: { type: 'array', items: { type: 'object', properties: {
    e0590_line: { type: 'integer' }, quoted: { type: 'string', description: 'exact text of the sealed E0590 README line(s) affected' },
    verdict: { type: 'string', enum: ['WRONG', 'IMPRECISE', 'EXTENDED', 'RESOLVED-OPEN-ITEM'] }, correction: { type: 'string' }, evidence: { type: 'string' } },
    required: ['e0590_line', 'quoted', 'verdict', 'correction', 'evidence'] } },
  wiki_facts: { type: 'array', items: { type: 'object', properties: { page: { type: 'string', enum: ['tcgen05-sass-isa', 'tcgen05-and-hmma-b200'] },
    fact: { type: 'string' }, replaces: { type: 'string' } }, required: ['page', 'fact', 'replaces'] } },
  still_open: { type: 'array', items: { type: 'string' } } },
  required: ['section_md', 'e0590_erratum', 'wiki_facts', 'still_open'] }
const w = await agent(`${RULES}

TASK: write E0591 README section "${S.title}" from these packages:
${pk}
${S.extra ? 'SPECIAL ATTENTION: ' + S.extra + '\n' : ''}Read both packages' result+review JSON fully, then the cited result/verdict files. Structure: one ### per package item (CORE n), each with what was
tested, design + controls, numbers (table), verdict, evidence file, and the review's limits. End with a ### Still open list. Also return:
(1) e0590_erratum: every statement of the sealed E0590 README that these results contradict (WRONG), narrow/broaden (IMPRECISE), extend
(EXTENDED, e.g. a rule shown on new cells), or settle (RESOLVED-OPEN-ITEM, a NOT-EVALUATED item now measured) — grep the E0590 README for the
statement and give its CURRENT line number and exact quoted text; (2) wiki_facts: facts that belong on the wiki pages tcgen05-sass-isa
(encodings, UR inputs, layouts, semantics, traps) or tcgen05-and-hmma-b200 (costs, latency, legality-for-performance), each with its tag inside
the fact text and the page statement it replaces ('' if new); (3) still_open.`, { label: `write:${S.key}`, phase: 'Write', schema: OUT })
if (!w) return null
const c = await agent(`${RULES}

You are an ADVERSARIAL checker of the draft E0591 section below (packages: ${S.pkgs.join(', ')}; inputs as listed):
${pk}
Do all of: (a) with your own python, re-derive from the raw/result files at least every number that appears in a table, every law score
(hits/misses, discriminating-cell count) and every trap code — fix any that do not reproduce; (b) confirm every claim the package review
marked WRONG/UNSUPPORTED is dropped or narrowed as the review says, and no claim is stronger than its design allows; (c) for every
e0590_erratum entry, open ${R90}/README.md at e0590_line and check the quote is exact and the line number current (fix it, or drop the entry if
the sealed text does not actually say that); (d) check tags/file citations exist (ls the cited files under ${SP}/tc5/x_<pkg>/), and that the
billed GPU seconds match the ledgers; (e) check wiki_facts carry tags and are supported by the section. Return the corrected outputs in the
same schema, plus nothing else.

DRAFT section_md:
${w.section_md}

DRAFT e0590_erratum:
${JSON.stringify(w.e0590_erratum, null, 1)}

DRAFT wiki_facts:
${JSON.stringify(w.wiki_facts, null, 1)}

DRAFT still_open:
${JSON.stringify(w.still_open, null, 1)}`, { label: `check:${S.key}`, phase: 'Check', schema: OUT })
return { key: S.key, title: S.title, pkgs: S.pkgs, draft: w, checked: c }
