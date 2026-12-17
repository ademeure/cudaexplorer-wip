# Operand collection in the pipeline model

The register-file (RF) timing walk places each operand read by its operand position, its bank and the instruction that
consumes it, rather than by a count of reads per bank. One engine does the placement for both the standalone bank
analysis and the integrated SM Pipeline view, and the same placements drive the timing, the bank colours and the
collector fill diagram. The code is in `studio/kernelscope/src/lineinfo_split/`:

| Part | File |
|---|---|
| The placement engine and its feasibility proofs | `operand_collector.py` (`Collector`, `Operand`, `Read`, `Placement`) |
| The walk adapter shared by both timing paths, and the memoized replays | `operand_timing.py` (`Prefetch`, `LegacyPrefetch`, `_Transitions`, `region`) |
| Colours, tooltips and fills from the proofs | `pipebank.py` (`CLASSES`, `CLASS_INFO`, `WHY`) |
| Which architectures use it | `bank_law.json`, `overlap.operand_lookahead` (validated as 1 to 4 by `bankmodel.py`) |

The positioned model is on only where an architecture's bank law sets `overlap.operand_lookahead`. Today that is
`sm_103a`, with a lookahead of 2 instructions. Every other architecture keeps the older per-bank prefetch rule
(`LegacyPrefetch`).

## Visibility, collection and consumption are separate

A count of two reads in one bank loses what decides whether they can happen early. So each demand keeps its source
register, operand position (port), bank, reuse source and consuming instruction (`Operand`, `Read`). A physical
register named in two operands needs one RF read but occupies two operand entries, and the engine keeps both entry uses
even when the reads merge or a reuse hit removes one.

The engine tracks two times per instruction, because they move independently. The *visibility* time is when the
instruction may begin collecting, and the *consumption* time is when it consumes its operands and so frees its entries
for the next value. A bank stall can move consumption without moving visibility, and an encoded stall delays the
visibility of the instructions after it. A fixed window measured back from the consumer cannot express either.

The model, in normalized cycles of the consumer's coordinate (the RF drawing adds its own stage offset), is:

- one entry per operand position and bank, and one RF read per bank per cycle;
- a demand becomes visible when the instruction `lookahead` positions earlier first attempted collection, but no
  earlier than the previous instruction's visibility plus its encoded stall (`Collector._visible`);
- an entry is free one cycle after its previous consumer.

These are model coordinates. They do not claim which hardware stage samples the clock or where a physical latch sits.
An encoded gap is not equivalent to a bank-induced hold, which is why visibility and consumption stay separate.

## One placement engine, committed once

The pipeline walk applies its own issue, unit and barrier constraints and asks the collector to fit the row's demands
(`Collector.fit`). A fit is pure and reserves nothing. When a later unit or barrier constraint moves the row, the walk
fits again with the same `start`, so the row keeps its original visibility time (`Prefetch._plan` remembers each row's
first attempt). The final placement is committed exactly once (`Collector.commit`), and committing out of order or
twice raises.

The trace that the UI draws comes from those committed placements. For each RF read it records the register, the
ports, the bank, the read cycle, the cycle it is needed by, the release of the entry it lands in and the previous
consumers of that entry. The fill diagram uses these placements and does not rebuild its own approximation afterwards.

The standalone bank analysis and the SM Pipeline share the engine through `Prefetch`. Their answers may differ because
the pipeline also knows unit and barrier holds while the standalone analysis knows only encoded gaps, but never because
one of them dropped operand positions.

The standalone analysis replays regions many times to price each row's marginal cost, so `_Transitions` memoizes the
normalized timing transitions. Each cache miss runs the same `Prefetch` adapter as the integrated walk. Its state keeps
entry releases, recent visibility frames and the separate collector and legacy RF reservations, and drops only the old
register names and proof witnesses, which timing does not read. `region` also keeps whole-region answers by a digest
of everything they read, so an edit elsewhere in the listing does not re-time an unchanged region. The pipeline keeps
the full ledger that the colours and tooltips need.

A fixed-latency read-after-write is not turned into a hardware stall. An underscheduled consumer can read a wrong
value, which is a dependency diagnostic, not a timing one. Readiness only qualifies a prefetch proof (`pipebank.py`
checks each read's source readiness), and an unready source makes the result uncertain rather than inserting a delay.

## Special cases keep their old rule and stay uncertain

Some reads have no positioned representation yet, so they keep the measured legacy rule inside the same walk
(`Prefetch._compatibility`): reuse hits and the other reuse-cache cases, broadcasts and late reads, wide operands and
the two `IMAD.WIDE` half-rows, rows the model cannot decode, and fractional timing. Their RF reservations and entry uses
still go into the collector, so later clean rows see them, but they carry no register identity. Any proof that would
have to move such a read, or that depends on an entry history it shaped, answers `unknown`. A region boundary (a join,
a branch target, an unknown row) starts a fresh collector. Yield behaviour and other warps are outside the one-warp
model, so where another warp could use the intervening RF cycles the colour is uncertain too.

An unsupported case never gets the strongest red just because prefetch was not proven.

## Colour is a statement with a witness

A bank count is a demand, not a stall, because reads earlier in the stream can hide it. `pipebank.py` colours a bank
cell from the proofs that `Prefetch.place` asks of `Collector.feasibility` whenever a bank needs more than one read:

| Class | Colour | Evidence |
|---|---|---|
| `green_bank_free` | green | Every read was placed no later than the instruction's start, with the entry free and the source value ready. |
| `very_red` | very red | Within the modeled visibility window the reads do not fit, but with visibility relaxed a legal placement exists under the same entry and bank constraints, and its sources are ready. The tooltip also says whether four-instruction visibility would suffice. |
| `red` | maximum red | Even with visibility relaxed and earlier reads free to be rearranged, the entry releases and bank capacity cannot meet the collection time. The tooltip gives the conflicting demands, their previous consumers and the count of required reads against available bank cycles. |
| `yellow` | yellow | Decoding, readiness, timing, region or warp information is missing, so nothing is proven either way. |

The four-instruction check is a counterfactual for the reader, not a claim that the hardware has a four-instruction
window, so it is reported in the tooltip and never decides the colour.

`feasibility` is a bipartite matching of reads to bank cycles between each read's release and deadline, with earlier
committed reads allowed to move. A failed greedy fit is not enough for maximum red, because earlier reads might be
rearranged. A failed exhaustive matching is, and it yields a Hall-style certificate: the set of demands and the smaller
set of cycles they compete for. The search stops after a budget of 512 steps and then answers `unknown`, never an
unavoidable stall. The proof covers only the modeled straight-line history.

An unlimited-visibility matching can choose cycles before the listed region starts. Before it reports a feasible
alternative, `Prefetch._proof` repeats the matching with the region's first cycle as a lower bound
(`earliest_cycle`), and if no witness fits there it answers `unknown`. A failure caused by that extra bound is never a
maximum-red proof.
