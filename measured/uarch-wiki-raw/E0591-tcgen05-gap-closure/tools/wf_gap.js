export const meta = {
  name: 'e0590-gap-package',
  description: 'Measure one package of E0589 open items on GPU (args), then review it independently',
  phases: [{ title: 'Measure', detail: 'one GPU agent for the package' }, { title: 'Review', detail: 'CPU skeptic re-derives every claim' }],
}
const SP = '<scratch>'
const REC = '<records>/wiki/experiments/E0590-tcgen05-inline-sass-microbench'
const P = args
const dir = `${SP}/tc5/x_${P.key}`
const PRE = `You extend the tcgen05 microbenchmark campaign (sealed record E0590, formerly E0589, ${REC}; this round becomes follow-up record E0591). FIRST read
${SP}/tc5/HARNESS.md completely (tools, build flow, isolation rules, gotchas: 300-s volume expiry handled by run_batch inlining, ~40 MB batch
limit, admin-only disassembly, parity in bit 31, every UTCBAR arrives). The current knowledge is the E0590 README (${REC}/README.md, ~460 KB —
read only the sections relevant to your items via grep/offset) and the wiki pages <records>/wiki/tcgen05-sass-isa.md and
tcgen05-and-hmma-b200.md. Reuse existing instruments (paths below; copy into your own directory ${dir}/, never edit others' dirs; KernelScope
artifact names tc5x_${P.key}_<n>). Target GPU: ${P.gpu} (KernelBox gpu_type; KernelScope builds for B300 use gpu_type 'B300').
GPU BUDGET: ${P.budget || 90} Modal GPU-seconds for this whole package (enforced: ${dir}/gpu_budget_s; ALWAYS run your scripts with cwd = ${dir} so ./gpu_ledger.jsonl is yours; read the 'GPU-time efficiency' section of HARNESS.md first — the waste is ~0.75 s per item and ~10-15 s per batch call, the kernels themselves take microseconds, so pack many cells per item and use one or two large batches). Report your total from kbrun.gpu_spent() in the findings. Work in priority order (items in the order listed) and stop after ~60 minutes of wall-clock or when the budget is spent, listing what remains. Validate cfgs, images and expected values on CPU before each submit, and plan the whole package's GPU cells into as few batches as possible. Prefer cfg-only runs on existing built artifacts (seconds) over new builds (KernelScope builds take minutes); if you must build, build ONCE with every kernel you need in one source; batch many cells per submit (GPU runs take ~1 min each incl. queueing). Save every script, every raw run_batch return (json.dump),
result JSON (with per-rung ladder data for any rate), and a verdicts.json (claim, CONFIRMED/REFUTED/NOT-EVALUATED, file, cell) as you go.
Every claim names its file + cell; traps/hangs are findings (exact codes); risky cells one per item with short timeouts; design every value
test so it can fail (show a negative control) and every mapping test with unique values. Do not write under <records>.`
const OUT = { type: 'object', properties: { topic: { type: 'string' }, findings_md: { type: 'string' }, files: { type: 'array', items: { type: 'string' } },
  open: { type: 'array', items: { type: 'string' } } }, required: ['topic', 'findings_md', 'files', 'open'] }
const REVIEW = { type: 'object', properties: {
  verdicts: { type: 'array', items: { type: 'object', properties: { claim: { type: 'string' }, status: { type: 'string', enum: ['CONFIRMED', 'WRONG', 'UNSUPPORTED', 'NOT-CHECKABLE'] }, note: { type: 'string' } }, required: ['claim', 'status', 'note'] } },
  method_flaws: { type: 'array', items: { type: 'string' } }, corrected_md: { type: 'string' } }, required: ['verdicts', 'method_flaws', 'corrected_md'] }
const task = P.items ? `PACKAGE ${P.key}: ${P.title} (dir ${dir}).\nItems (each: what, why open, where stated, suggested approach):\n- ${P.items.join('\n- ')}\n\nInstruments to reuse: ${P.instruments}`
  : `PACKAGE ${P.key}: ${P.title} (dir ${dir}). Your items (each: what, why open, where stated, suggested approach) and the instruments to reuse are the fields 'items' and 'instruments' of the entry with key '${P.key}' in ${SP}/tc5/final/e0590_packages.json — read that entry first (python3 -c "import json;[print(json.dumps(p,indent=1)) for p in json.load(open('${SP}/tc5/final/e0590_packages.json')) if p['key']=='${P.key}']"). Section references (\u00a7) point into the E0589 README.`
const task2 = P.note ? `${task}\n\nNOTE FROM THE ORCHESTRATOR: ${P.note}` : task
const r = await agent(`${PRE}\n\n${task2}`, { label: `gpu4:${P.key}`, phase: 'Measure', schema: OUT })
if (!r) return null
const v = await agent(`You are a skeptical reviewer (CPU only: no GPU jobs, no KernelBox/KernelScope calls; write only under /tmp/review4_${P.key}).
Read ${SP}/tc5/HARNESS.md, then the agent's scripts and raw outputs in ${dir}/ (files: ${JSON.stringify(r.files).slice(0, 4000)}). For EVERY claim
below, re-derive it from the raw outputs with your own python and check the design could distinguish it from alternatives (uniform fills hiding a
mapping, gates that cannot fail, sentinel collisions, timing windows including setup, extrapolation beyond tested cells). Mark CONFIRMED/WRONG/
UNSUPPORTED/NOT-CHECKABLE, list method flaws, output corrected_md.\n\n${task2}\n\nFINDINGS:\n${r.findings_md}\n\nOPEN:\n${JSON.stringify(r.open)}`,
  { label: `review4:${P.key}`, phase: 'Review', schema: REVIEW })
return { key: P.key, result: r, review: v }
