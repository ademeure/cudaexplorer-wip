# The Timing law page

The viewer's **Timing law** page (More → Timing law, `#view:timing`) lists every
value of the per-arch timing law, `sass-isa/timing/law.json`, one row each. It
answers where a change to the law shows: most changes move a status, not a
predicted cycle, and the page makes the statuses visible. The ISA atlas links to it from its timing chip
("all values", see [ISA_ATLAS.md](ISA_ATLAS.md)), prefilled with the arch and the
opcode root; in the compact embed the link opens the viewer's page in a new tab.

## What serves it

| piece | file |
|---|---|
| the flattener: law → rows, snapshots, diffs | `sass-isa/timing/table.py` (stdlib; loads `resolve.py` beside it) |
| the endpoints | `GET /api/timing_law[?arch=sm_120a]`, `GET /api/timing_law_op?arch=&op=`, `sass-isa/viewer/server/timing_law.py` |
| the page | `sass-isa/viewer/timing_law.js`, `timing_law.css` |

The rows are served live from `law.json`: the endpoint reloads `table.py` and
`resolve.py` when either changes, reads `law.json` by its content on every
request (its digest, not its mtime, says whether it changed; the resolver reads
an immutable copy named by that content, since its cache is keyed by path and
mtime), and caches its answer by that digest and the identity of every other file it reads, so a law
commit shows on the next request. The answer carries every arch's summary
(silicon, row count, statuses), one arch's rows (the one asked for; without
`arch`, every arch's), the law digest, and a `stamp` of its inputs. A part that
does not read (an arch of a shape the flattener cannot read) says so in its
place; the rest is drawn. The page asks again whenever the reader comes back to
it and redraws when the stamp moved, so a new law shows without a reload.

The law copies (`table.law_file`, `table.held`) live in
`$TMPDIR/sass-isa-law-copies-<uid>/p<pid>-<start ms>/<sha24>.json`, one
directory per process. Both directories are made 0700 and checked on every
request (`rsi_core.private_tmp`), so a directory another user made first, or a
link, refuses. Where `$TMPDIR` is open to every user without the sticky bit (a
Modal container's `/tmp`), the root moves to `~/.cache/kg-private-tmp-<uid>/` (`rsi_core.private_tmp`). Every request checks its copy and writes it again when
it is missing (a `/tmp` cleaner, systemd-tmpfiles' 10-day age on `/tmp`), under
a temp name no other thread or process shares. A request holds its copy
(refcounted) while the resolver reads it; at most `LAW_KEEP` (4) copies no one
holds are kept, the most recently asked for, and the resolver's parse cache
forgets the ones removed. The first copy a process writes removes other
processes' directories untouched for `LAW_AGE_S` (2 days) and the plain files
earlier designs left in the root. Age is the only test: a pid check cannot
tell a live process in another pid namespace from a dead one. A copy the
resolver still fails to read fails the request loudly, and nothing built on it
is cached. A public `resolve.forget(path)` or a `law=` argument would let this
go; until then `table._forget` drops the resolver's private cache entry.

## The columns

- **Path**: the value's stable place in `law.json`, e.g. `forward.same`,
  `predicate.guard_readers.LDGSTS`, `forward.lsu_pairs.IADD3|LDG|address`,
  `pipe_map[LDS.128].cadence` (a pipe-map rule is named by its first form; its
  class is the grey line under it). Under it, the opcodes and forms the row
  names (its key, its rule's forms, the producers and consumers it was measured
  with); `class` marks a section-wide value that holds for every op of its
  class. Rows of `catalog[...]` come from `schemas/<arch>/pipes.json`: the
  resolver's pipe and rate for a form the pipe map does not name. They are not
  the law.
- **Value**: a number, a list (`5 / 6`: after a 32-bit producer, after a 64-bit
  one), a word, or `—`: nobody measured it, and no number stands in (a known
  unknown, a `-1` sentinel, a cadence of `0`, any value of unknown status, a
  catalog rate the resolver does not use); what the law writes is kept as
  secondary text ("the law writes 0").
- **Unit**: `cy`, `cy/op/SMSP`, `cy/op/SM`, `cy/op (one warp)`, `inst/SM/cy`, …
  A pipe-map rule's rates carry `resolve()`'s names and values: `busy` (the
  law's `cadence` field: how long the op holds each of its sub-pipes),
  `cadence` (busy over the sub-pipes a steered op spreads across: FFMA busy 2,
  cadence 1) and `peak` (4 SMSPs, 1 for a per-SM unit, x one op per cadence,
  inferred); a form with its own one-warp interval reads `warp_cadence`.
- **Status**, in the atlas's words: **CONFIRMED** (two rounds or more, positive
  and negative controls, a noise-shape round), **measured** (silicon without all
  of that), **inferred** (drawn from measured numbers by a stated rule, or a
  bound), **inherited** (copied from another arch by the pipe catalog),
  **NVIDIA** (NVIDIA's own minimum), **not measured**. The rules are the law's,
  as `resolve.py` and KernelScope's pipeline view apply them: a section's
  `_prov`; an item's own `status`; a key's own `_<key>_prov` (`_stages_prov`,
  `_sample_prov`); `_pairs_prov` and `_item_status` for the predicate pairs and
  producers; a guard reader at the section's status weakened by its own
  (`resolve.guard_read`); a `{form: status}` map (`measured_forms`,
  `rate_forms`, `units.uniform.raw_producers`) capping the value for that form.
  The noise gate is the law's own test (`test_timing_law._check_noise_gate`):
  the page shows the status the law claims, with the noise-shape rows it names
  as evidence, and keeps no second copy of the gate.
  `test_timing_table.py` holds the statuses to the gate's own
  enumeration (`test_timing_law._flip_values`).

  Where the page and the resolver read one value, the page shows the
  resolver's reading and keeps the law item's own as secondary text ("law item:
  CONFIRMED", "law: 1"): a row about one form (a per-form rate or pipe, a
  `units.tensor.forms` latency: `resolve(form)`'s `raw_d0` / `raw_d1` /
  `raw_acc`, a predicate producer's reads: `pred_result`, a pair's consumer
  position: `pair_readiness`) takes the resolver's value and status.

  A row shows the law item's own status, never as a claim for an opcode,
  producer or form the resolver weakens. Where the resolver speaks to a row, its
  answers are asked for each thing the row names, and every one that is not the
  row's own status is listed under the path as a **holds** line:
  a guard reader asks `resolve.guard_read(arch, reader, producer)` for each
  predicate producer the law names (`measured_producers` and those
  `guard_reader_measured` lists, and for LDGSTS each form it lists), as the
  atlas does (`BRA 13 cy CONFIRMED` · "holds: CONFIRMED after ISETP, FSETP ·
  measured (14 cy) after ISETP.S64 … · inferred after PLOP3, IADD3 …"); a
  pipe-map row asks `resolve(arch, form)` for each form the resolver routes to
  the rule (its own forms, its per-form tables, the pipe catalog's forms), for
  the field the row is (`units` → pipe, `cadence` → cadence, …): the `U*`
  rule's pipe is CONFIRMED for the forms timed with it, "CS2UR measured · UCLEA
  inferred …"; a half / class-B pair names each consumer position's cycles
  (`pair_readiness`: FSEL|DFMA 3 cy CONFIRMED at D0h0 · 1 cy measured at D1h0,
  D2h0), and its positions are rows of their own (`….by_role.<position>`); a
  raw_in source names what `resolve.mma_in` gives each MMA form's registers; a
  unit value (`units.xu.release`) is tagged with the forms the resolver gives it
  to, and names any it gives at another status. With an opcode filter, those
  rows show the resolver's statuses for exactly that opcode instead (`GET
  /api/timing_law_op`: CS2UR's `U*` rows read measured, LDGSTS's guard read
  "measured · inferred" by form, IMNMX's predicate reads inferred), marked "law
  item: <own status>", and the status chips count and filter by the same
  statuses. A row keyed by one form (`release.values.ATOMS`, a fixed override,
  a catalog pipe or rate) is the resolver's reading of that form. A row the
  filter admits only through a broader tag (`release.values.ATOMS` for
  ATOMS.ADD, `pipe_map[MUFU]` for F2F.F64 on sm_100a) shows the resolver's
  reading for the query where it gives the query that very value, and otherwise
  says whose value it shows ("for ATOMS, not ATOMS.ADD"); one admitted only
  through a more specific form (IMNMX.U32 for IMNMX) says so too ("for
  IMNMX.U32, not IMNMX"). When `/api/timing_law_op` fails, a banner says so,
  every row the resolver speaks to reads "not confirmed" (its own status stays
  as "law item: …"), the unit and class-wide values it would add are not listed,
  and the page asks again on the next filter change or visit.
- **Evidence**: the GPU, the date and the record (click the icon to copy the
  path); hover for how it was measured and the note; ▸ opens everything the law
  says (source, notes, noise rows, the load round, controls, spellings,
  producers, the section's note).
- **Rounds**: the item's `rounds`, `noise ×N` (the noise-shape rows that hold it)
  and `load` (it holds at 1-10 warps per SMSP and beside every hammer, in two
  rounds).

Filters: an opcode or path (a root finds its forms, `LDGSTS.E.BYPASS` finds rows
keyed `LDGSTS`, `U*` rules match `UIADD3`, the unit values the resolver gives
the opcode show with it; a path word matches at a segment: `guard`,
`lsu_pairs`), a toggle that adds the class-wide values that apply to the
opcode's class (every op: the issue model, the banks, the guard read; a fixed
pipe: the forwarding law; a branch: the divergent-if costs; an LSU op: shared
memory; the resolver decides by the opcode's pipe). A class value the resolver
reads (`forward.same` / `cross`: `raw_same` / `raw_cross`; the predicate law:
`pred_result`) shows its reading for exactly that opcode, and is left out where
the opcode has its own value (R2UR's override) or none (ISETP's RAW: a predicate
result); unfiltered, its holds line names every form the resolver reads
otherwise. A value `resolve()` never reads (the issue model, the banks, a unit's
dispatch or stages, the tensor WAR distances) says "not read by resolve()"; a
pipe-map rate no form of its rule reads says "no form reads this", and its tooltip
gives the rule's reason (each form has its own one-warp interval, `warp_cadence`).
A bubble timed with an immediate source only (`bubble_operand: imm`, QMUL4 on
sm_100a) is labelled "immediate source only" and read with an immediate source. Status chips (none pressed: all). The hash carries them:
`#arch:<sm>/view:timing/tla:<arch>/top:<opcode or path>/tst:<status,...>/tcl:1`;
a new arch is a Back-point, a filter edit replaces the entry. A page theme
toggle (◐) is remembered per browser (`timingLaw.theme`).

## Checks

- `test_timing_table.py`: statuses on known rows, the agreement with
  `_flip_values`, every holds line against `guard_read` / `resolve` /
  `pair_readiness` / `mma_in` and the status for one opcode (`op_status`), busy /
  cadence / peak against `resolve()`, no number for a value nobody measured, the
  tensor forms' and predicate producers' readings, unit tags and class-wide
  values, the catalog's variants, an override's destination, the noise gate and
  its control, the catalog's inherited rows, the control rows' roots against the
  atlas's, an old law shape and the diff of two versions.
- `test_api_timing_law.py`: the routes, one arch's rows and every summary,
  refusals, the cache and a law edit, an edit that keeps the mtime (with the
  resolver's own cache as the control) and the status for one opcode, over HTTP.
- `js_timing_law.mjs`: the hash parts, the matching and the filter.
  `js_atlas_timing.mjs`: the atlas link in the viewer and the embed.
