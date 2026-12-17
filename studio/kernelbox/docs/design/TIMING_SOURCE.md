# Timing source: NVIDIA's contract first

`kbox sass lookup`, MCP `sass_lookup`, `sass_analyze` and `sass_reschedule`'s model answer from the timing law
(`sass-isa/timing/law.json` through `timing/resolve.py`, and `timing/contract.py` for one
exact pair), not from the older measured tables in `kerneltools/data/*.json` (called "the July
tables" below and in the code). The rule is that NVIDIA's contract is the answer, and a silicon
value below it is an observed lower bound, for an opt-in unsafe mode only. Three earlier table
answers are tombstoned (`TOMBSTONES`: T18, T26 and T31, described under the invariants below).

## The helper: `kerneltools.sassedit.timing_source`

The module is `studio/kerneltools/python/kerneltools/sassedit/timing_source.py`, and the law lives
in `sass-isa/timing/`.

| Call | Returns |
|---|---|
| `record(arch, opcode)` | the contract-first record of one form (mnemonic or one SASS line; guard and `;` ignored, register names read in either case). A private copy, memoized per (law digest, arch, text) |
| `compact(rec)` | the record as lookup output carries it (`timing`, below) |
| `merge_safe_stall(rec, table_value, table_basis)` | `{safe_stall, safe_stall_basis, safe_stall_source, fallback}`: the one rule for where a July table may still answer. Idempotent |
| `throughput(rec, table_stall)` | `{throughput_stall, throughput_source, fallback, law_unapplied}`: the law's cadence as a stall (ceil, 1..15), else the labelled table value unless tombstoned. A cadence that is not CONFIRMED / measured never lowers an untombstoned table stall: the table's stays, the law's in `law_unapplied` |
| `mma_cycles(rec)` | a warp MMA's `rows_0_7`, `rows_8_15`, `chain`, `to_mma_ab` (floors; None where NVIDIA's contract does not cover the row) and `observed` |
| `pair_need(arch, producer, consumer, reg=None, as_guard=False, exact=True)` | the row one read needs (below; `exact=False` leaves out `contract.pair`); None for a variable-latency or MMA producer, or no law |
| `pair_contract(arch, p, c, kind)` | `contract.pair`, memoized per floors identity (`contract_ident()`: each floor file's path and full stat, the positions file's sha256, the rule switches and the law digest; `record`, analyze's pair memo and its merged safe-stall memo key on it too); a private copy; None without the floors |
| `edge_contracts(arch, producer)`, `edge_window(arch, producer)` | the producer's STRONG edge contracts `[{consumer, kind, spacing, samples}]` (largest first) and their largest spacing; [] / None without the floors |
| `law_arches()`, `has_contract(arch)`, `law_roots(arch)` | the law's arches, whether it carries `_contract` (sm_120a today), the catalog roots |
| `TOMBSTONES`, `FALLBACK_LABEL`, `UNSAFE_NOTE`, `STATUSES` | the shared constants |

The resolver is the module `analyze._timing_resolver` loads (one per path per Session). The
first record in a process costs ~0.03 s, a warp MMA's first ~0.3 s (the contract floors).

## Rows

Every dependency spacing is a row:

| Field | Meaning |
|---|---|
| `field` | the law item: `raw_same`, `raw_cross`, `raw_far`, `raw_d0`, `raw_d1`, `raw_acc`, `pred_data`, `pred_guard`, `wide_bound`, `class_b_bound`, `<table>:<key>` (`lsu_pairs`, `half_pairs`, `class_b_pairs`, `raw_in`, `to_dmma`, `to_umov`), `pred_data_pair`, `pred_data_producer_pair`, `to_mma` |
| `spacing` | NVIDIA's contract in cycles, the answer. None: unknown |
| `spacing_source` | `law` path, `tier`, `samples` (NVIDIA reads), `samples_at_value`, `thin` (< 30 reads); or `reason` when None |
| `observed` | `{value, status, record, unsafe, note}`: the law's silicon value. `unsafe` when below `spacing`, with note "lower bound, unsafe mode only..." |
| `floor` | `max(spacing, observed)`: the least spacing a check accepts. Never below the contract |
| `status` | `contract` or `contract-unknown` |

A record holds `rows` (the form's own fields), `bounds` (a 64-bit or class-B end: any
unknown reader may be one) and `consumers` (the largest per-consumer table entry for this
producer). `safe_stall` = max over rows and bounds (and the cadence), so it keeps its
worst-consumer meaning (IADD3 6 on sm_120a, as before). A consumer above it is an
`exception`, listed with its own floor (IADD3 -> ATOMG data 14: NVIDIA never spaces it
lower; a warp MMA's A0 7). On a contract arch every STRONG edge contract above it
(`edge_contracts`: the producer's sig key into a consumer root, `root_any_position`, at least
STRONG_MIN_N reads, raised to the root's slowest STRONG position pool, `pos`; a guard read's
pool too: ISETP -> @P0 POPC 26 over ISETP's 13) is an exception too, field `edge:<kind>:<consumer root>` (CS2R -> STG 13
over CS2R's worst row 7), largest first; so is a STRONG pool over every consumer of a kind
(`producer_any_position`, the contract of a consumer root with too few reads of its own),
field `edge:<kind>:*` (RPCMOV -> any R reader 14). Record status: `contract` (safe_stall is a number),
`contract-unknown` (sm_100a, sm_103a, or an uncontracted worst row: safe_stall None),
`fixed-over-15` (a warp MMA), `variable` (the law times a release: a scoreboard covers the
result), `unknown` (the law names no spacing and no release: the July table answers, labelled
fallback; `resolve()` starts every form unfixed, so an untimed form is not "variable"),
`no-law`.

**Lookup output** (`service.lookup`, `kbox sass lookup --json`, MCP `sass_lookup`) keeps
every field it had and adds:

- `timing`: `compact(record)`: `schema` (`kbox-timing@1`), `source`
  (`sass-isa/timing/law.json@<digest> <arch>`), `status`, `safe_stall`, `spacing`,
  `observed`, `rows` (rows and bounds as `{spacing, observed, observed_status, floor, unsafe,
  contract}`, `contract` one string such as `forward.cross position n=188`), `exceptions`,
  `uncontracted`, `cadence`, `release`, `read_release`, `unsafe_note`, `status_note`
  (`STATUS_NOTES[status]`: what the status asks of the reader).
- `safe_stall`, `safe_stall_basis` from `merge_safe_stall`; new `safe_stall_source`
  (`contract`, `law`, `law+tables`, `tables`) and `fallback` (`FALLBACK_LABEL` or null). New
  basis value `contract-unknown`.
- `throughput_stall` from `throughput`; new `throughput_source` (`law` / `tables`).
- `dependent_latency_stall` = the record's worst floor where the law answers.
- `mma_result_cycles` from `mma_cycles`: HMMA.16816.F32 gives 28 / 28, chain 29 (was
  "interlocked"), to_mma_ab 29, and `observed` 20 / 28 / 1. An untyped spelling (`HMMA`,
  `QMMA`, `OMMA`: no accumulator type) has `chain` None: its forms' contracts differ (the bare
  law entry says 27, every typed F32 form 29), so only the typed form answers.
- `evidence` gains the record's `source`; `no_data` drops what the law now answers.

Text output prints, per row, `contract N (law path, n reads)` then `observed M (status)`,
marking an unsafe one "lower bound, unsafe mode only"; then `safe stall`, its source and
the exceptions. sm_100a and sm_103a say "contract unknown".

## Analyze floors (`find_hazards`, `_mma_hazard`, `control_advisories`, `safe_stall`)

On a law arch a read's need is `pair_need(...)["floor"]`. Where NVIDIA's STRONG contract
names the edge (`contract.pair`, source `root_any_position`: the producer's sig key into the
consumer's root) and the read is a register or a predicate read as data, that value is the
contract, raised where the same pool AT the read's position (`_role_pools`: contract.floors'
position tier pooled over the consumer root's spellings, at least STRONG_MIN_N reads; source
`root_position`) is slower. `root_any_position` pools the positions, so a slow position hid
under a fast one: IMAD -> IMAD was 2 (an IMAD.WIDE.U32 addend's high half, D2h1) where every A
read waits 4; LEA -> an STG address 5 (an STG.U8's data) where the address waits 9. The exact
spellings' position pools (contract.pair with `pos`) are too sparse to flag on: a 44-read pool
gives VIMNMX.U32 -> IADD.64 10 where ptxas emits 5 (held-out softmax7). A register read whose
position is unknown (no texts) takes the edge's slowest STRONG position. When the law gives the
arch a contract but contract.py's floors are missing (`SASS_SCHED_DATA` wrong), `record` and
`pair_need` raise `ContractFloorsUnavailable` rather than answer without the edges. The law's class keys (forward.same / cross, the class-B and 64-bit bounds, a pair
table entry's contract, which is its exemplar spelling's at its own position) are NVIDIA's
minimum over a class, "informational, never a per-edge default" (the law's `_contract`
semantics), and a class row's silicon value is its largest flip over the members: neither
raises the edge. A pair-table row's silicon value was measured on the edge and still sets the
floor above the contract (IMAD.WIDE's high half: contract 3, floor 5). The rows set aside are
listed in `superseded`. Without a STRONG edge contract (or for a guard read) the need is the
largest over the pair tables where they name the read, else the domain row (same / cross /
far) with the class-B, 64-bit and wide-producer bounds. On the repo's sm_120a kernels (204
kernels, 46k rows) this flags 8 reads where the July tables flagged 65; the class rows alone
flagged 96, every extra one ptxas's own spacing (LOP3.LUT -> ISETP.GT.U32.AND at 5 against
class_b_pairs' 8, MOV -> RET at 4 against forward.cross 5, 64-bit ends at 5 against
wide_bound's flip 6). A producer with no table latency (MOV, F2FP, CS2R, I2FP, I2I, VOTE,
FSETP) is checked. A UR destination (R2UR, UIADD3, UMOV) is checked in its own
namespace (UR4 is not R4): its readers need `pair_need(..., reg="UR<n>")`,
with the R rules for pairs and 64-bit halves (`operands.ur_dest_and_reads`), on an arch whose
law carries the contract. A warp MMA's D0/D1 need `raw_d0`'s floor
(28), D2/D3 `raw_d1`'s, the C chain `raw_acc`'s (29), A / B `to_mma` (29): a read at 20 is a
hazard whose detail names the contract and the observed lower bound. `pair_need` None
(variable producer) or no law: the July path, unchanged. The ISETP distance-1 window
(stalls 1-3) applies on sm_100a only (T31); elsewhere a guard read needs `pred_guard` (13,
14 after a 64-bit producer) and a data read `pred_data`. On sm_120a every predicate writer the
law times is scanned, carry-outs (IADD3, LEA, IMAD.HI) included, not only SETP ops and IADD.64,
and so are uniform predicates (UISETP, UPLOP3, UIADD3 carry-outs): an `@UP` guard needs
`upred_guard`, an operand read (`BRA.U !UP0`, USEL) is a data read and takes the edge's
contract (UISETP -> BRA.U 9 in NVIDIA's words). Predicate names parse in either case. Both
scans run at least to `edge_window` (the largest edge contract), so a read whose need is an
edge contract above the record's rows is reached. `safe_stall()` /
`safe_stall_basis()` return `merge_safe_stall` over their table answer, so analyze rows and
lookup agree.

## Reschedule (`reschedule.list_schedule`, `raw_need`, `dependent_latency`)

`kbox sass reschedule` / MCP `sass_reschedule` pick an instruction order with a list scheduler
before the scheduler of record fills the words. Its RAW gaps follow `find_hazards`' rule.
`raw_need(producer, consumer, regs, arch, table)` gives one edge's need,
`{need, basis, contract, observed, table}`. `table` is the July edge value (`arch_latency`,
`pair_latency`, and on sm_100a the half thresholds). For each register read, `ts.pair_need`'s
floor is the need where its status is `contract` (basis `contract`; the July value is ignored and
the need is never below the contract). Otherwise the need is `max(table, the law's floor)`
(basis `law+tables`, or `law` with no table): an inferred or one-warp value never lowers the July
default. An arch without the contract (sm_100a, sm_103a) keeps the July value (basis `tables`).
`list_schedule(..., needs=[])` logs every edge's labelled need.

`dependent_latency(text, arch)` is a producer's need for an unknown reader. On sm_120a it is the
record's `worst` floor where its status is `contract`. A root the July tables never timed is
admitted only if it is in `CONTRACT_ADMITTED` (MOV, CS2R, I2FP, IMNMX). Every other untimed root
keeps bailing a region until an sm_120a silicon A/B covers its UR / UP / P order edges: the
uniform ALU, R2UR, P2R, UP2UR, MOV64IUR, F2FP, I2I, VIMNMX and the rest. verify_emitted checks stalls and barriers, not a reorder's semantics. It is `max(table, worst)` for `contract-unknown`.
Elsewhere, and for a form the law times as variable (DADD: the July 15 stays), it is the July
latency; None bails the region as before. The region's final stall covers every read of a sink
register that the control flow after the region reaches within 34 cycles (`sink_flow`,
`_sink_needs`): its `raw_need`, less the pinned stalls on the way. The walk follows a direct
branch's target, and its fall-through when it may not be taken. It also follows a
WARPSYNC.COLLECTIVE label, and it walks past an EXIT that may not exit (`EXIT P0`). A loop back-edge into the region
meets every region reader. A transfer it cannot follow (BRX, CALL, RET) takes the producer's widest
contract window (`_unknown_window`: the record's exceptions included). A need above 15 leaves the
region unschedulable rather than under-spaced. Without `sink_flow`, `dependent_latency` answers.
For example, LEA -> STG address needs 9 (the contract), where the July table said 5.

## Invariants

These properties hold between the timing source, lookup, analyze and reschedule:

1. Every `law_roots(arch)` form on every law arch: lookup's `timing` equals
   `compact(record)`; lookup `safe_stall`, `safe_stall_basis` equal `merge_safe_stall` over
   the table answer; `analyze.safe_stall` equals lookup's.
2. Contract <= floors: lookup `safe_stall` >= every row and bound `spacing`; each exception
   `floor` >= its `spacing`; every STRONG edge contract, and every STRONG any-consumer pool
   (`edge:<kind>:*`, RPCMOV -> any R reader 14), above `safe_stall` is an exception; no form
   whose July table answers a latency and that `is_scoreboard_producer` calls fixed becomes
   basis `scoreboard`; `control_advisories` scans to a guard read's P.G / UP.G pool floor
   (ISETP -> `@P0` POPC 26, HSETP2 -> `@P0` IMAD 30, UPLOP3 -> `@UP0` UIMAD 20);
   `mma_result_cycles` >= the row contracts; `find_hazards` flags a
   read one cycle below `pair_need` floor and passes it at the floor, for the producers the July tables never timed and the MMA rows.
3. No lookup `safe_stall` rests on `observed` alone: status not `contract` means null or a
   labelled fallback.
4. Tombstones (`TOMBSTONES`): T18, lookup never shows `throughput_stall` 15 for STG, ATOMG or
   MEMBAR unless the law's cadence says so; T26, no kernelbox source or lookup reply names
   `latency_cy`; T31, ISETP -> `@P` BRA at distance 1, stall 2 gets a `predicate_understall`
   advisory on sm_120a and sm_103a, none on sm_100a.
5. `STRONG_MIN_N` equals `contract.STRONG_MIN_N`.

The MCP tools (`sass_lookup`, `sass_analyze`, `sass_reschedule`) and `kbox sass lookup` read the
same helper, so the MCP help topic `sass_edit` and the CLI agree with this page.
