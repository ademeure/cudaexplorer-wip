# Round-trip / "close-the-loop"  (`tools/roundtrip.py`)

Turn raw instruction **bytes** into an explicit, editable **representation** and
back into **EXACTLY the same bytes** — bit-for-bit, for every instruction.

This is the inverse companion to the decoder: the decoder reads bytes and the
schema and prints SASS; the round-trip harness additionally proves the mapping is
*lossless* and gives you a representation you can hand-edit and re-assemble.

```
bytes ─► repr (JSONL or human-editable text) ─► bytes        # always bit-identical
              ▲ edit here
```

## Why raw SASS alone cannot round-trip

`nvdisasm` (and our decoder's SASS output) is **lossy**: it never prints the
per-instruction **control / scheduling word** — the stall count, yield flag, and
the dependency/wait **barriers** the compiler uses to order execution. Those bits
(105–121 on sm_103a/Blackwell) are real and vary per instruction, so reassembling
from SASS text alone cannot recover them. Every round-trip form below therefore
carries that word **explicitly**.

Control-word layout (sm_103a, located empirically as the unclaimed bits that vary
across the real corpus; matches Volta+):

| bits     | field        | meaning                                          |
|----------|--------------|--------------------------------------------------|
| 105–108  | `stall`      | stall/wait cycles (0–15)                         |
| 109      | `yield`      | yield hint                                        |
| 110–112  | `wrbar`      | write/dependency-barrier index (7 = none)        |
| 113–115  | `rdbar`      | read-barrier index (7 = none)                    |
| 116–121  | `wait`       | 6-bit barrier-wait mask                           |
| 122–125  | `reuse`      | operand-reuse cache nibble (nvdisasm prints `.reuse`) |
| 126–127  | reserved     | carried verbatim                                 |

## How bit-exactness is guaranteed

Per **variant** we precompute a **template** = the bits that are constant across
every corpus instance of that variant (most of a 128-bit instruction: opcode,
reserved fields, default modifier bits). The per-instruction **payload** is then
just `ic XOR template` over the operand/modifier region — small, since most bits
match the template. Reassembly is `template XOR payload | control | reuse`, which
is exact **by construction** for ANY 128-bit input, including perturbed/random
bit patterns (proven by `--selftest`).

## The three representations

| form | flag | audience | editable | size |
|------|------|----------|----------|------|
| verbose JSONL  | `--jsonl`   | debugging / analysis (region masks) | n/a | ~459 B/inst |
| **compact JSONL** | `--compact` | machine / tooling | structured | ~106 B/inst |
| **human text**    | `--text`    | a person hand-editing | yes | ~128 B/inst |

All three are self-contained: a `_templates` header (JSONL) or `#T` header lines
(text) carry the per-variant templates, so the file alone reassembles.

---

## Usage

`<schema>` is a schema JSON, such as `schemas/sm_103a/schema.json`.
`[n]` = how many corpus instructions to process (default 20000).

### 1. Verify the loop closes (report only)
```
python3 tools/roundtrip.py <schema> 1000000
```
Prints the **bit-exact** rate (must be 100%) and the **residual-free** rate —
the fraction of instructions whose every operand/modifier bit is explained by a
schema field (so the rendered SASS + control word fully determine the bytes).
Residual-free % is a schema-completeness signal; the un-explained bit positions
it reports are exactly the remaining decode gaps.

### 2. Machine-readable JSONL  (bytes → repr → bytes)
```
python3 tools/roundtrip.py <schema> 20000 --compact out.jsonl     # emit (self-verifies)
python3 tools/roundtrip.py <schema> --assemble out.jsonl --out bytes.bin   # repr → bytes
```
Header line carries the templates; each subsequent line is one instruction:
```json
{"v":"2084.IMAD_R_R_I_R","c":[5,0,7,7,0],"x":"235000000011a357000","s":"IMAD.IADD R53, R26, 0x1, R53;"}
```
`v`=variant, `c`=`[stall,yield,wrbar,rdbar,wait]`, `u`=reuse nibble (omitted if 0),
`x`=body payload hex (omitted if 0), `s`=decoded SASS (human view; not used to
reassemble). `--assemble` reads such a file and writes 16-byte little-endian words.

### 3. Human-editable text  (the SASS-text round-trip)
```
python3 tools/roundtrip.py <schema> 20000 --text prog.sass               # emit
# ...edit prog.sass in your editor...
python3 tools/roundtrip.py <schema> --assemble-text prog.sass --out bytes.bin
```
Each instruction is one line, `;;`-separated fields:
```
IMAD.IADD R53, R26, 0x1, R53; ;; stall=5 yield=0 wrbar=- rdbar=- wait=0x00 reuse=0x0 ;; 2084.IMAD_R_R_I_R 235...7000 ;; ops: R53 R26 0x1
└─ SASS (read-only view) ──┘    └─ scheduling: EDITABLE ───────────────────────┘    └─ variant + body payload ┘   └─ operands: EDITABLE ┘
```
Two parts are **editable**, and your edits re-encode to the exact bytes:

1. **Scheduling** — the control word raw SASS drops: `stall=0-15`, `yield=0/1`,
   `wrbar`/`rdbar` = write/read dependency-barrier index (0–6, or `-` for none),
   `wait` = 6-bit barrier-wait mask, `reuse` = operand-reuse nibble. This is the
   metadata a human most wants to hand-tune (instruction scheduling) and literally
   cannot see in plain SASS.
2. **`ops:`** — the simple **register / immediate operands** in order (R, UR, P,
   UP, integer immediates). Change a value (e.g. `R53` → `R54`, `0x1` → `0x2`) and
   it is encoded into that operand's exact bit field on reassembly.
3. **`mods:`** — the dotted **modifiers** in bit order: dtype/shape modifier-groups
   and single-bit flags. Change a token to another value in its group's set (e.g.
   `U16x2` → `U32`), or toggle a flag (`-` ↔ its name). Editing is diff-based — only
   tokens you actually change are re-encoded, so reserved/empty (`-`) values stay
   exactly as they were.
4. **`addr:`** — the **address sub-operands** of a bracketed/descriptor operand, as
   `role=token` pairs (e.g. `addr: ur_bank=UR6 r_addr=R6 imm=0x2`). Change the base
   register or a plain immediate offset (`r_addr=R6` → `r_addr=R8`). Fields are
   matched positionally (the `role=` label is for you), and any sub whose bits
   overlap another editable field, or whose immediate is bit-scaled/offset, is left
   in the `payload` — so the loop stays bit-exact.

The leading SASS string is a **read-only rendered view** — edit the `scheduling`,
`ops:`, `mods:`, or `addr:` fields, not the SASS text.

### 4. Self-tests (proofs)
```
python3 tools/roundtrip.py <schema> 30000 --selftest            # bit-exact on PERTURBED inputs (≤4 random bit-flips)
python3 tools/roundtrip.py <schema> 20000 --selftest-textedit   # a SCHEDULING edit lands in the bytes, nothing else moves
python3 tools/roundtrip.py <schema> 20000 --selftest-opedit     # an OPERAND (register/immediate) edit lands exactly
python3 tools/roundtrip.py <schema> 20000 --selftest-modedit    # a MODIFIER (dtype/flag) edit lands exactly
python3 tools/roundtrip.py <schema> 20000 --selftest-addredit   # an ADDRESS sub-operand (base register) edit lands exactly
```
All must print 100.0000%.

### 5. Decode / verify ARBITRARY bytes (not corpus rows)

```sh
# bytes -> editable SASS text (one 32-hex-char LE IC per line; '-' = stdin)
python3 tools/roundtrip.py <schema> --decode-bytes ics.hex
# bytes -> compact JSONL
python3 tools/roundtrip.py <schema> --decode-bytes ics.hex --compact out.jsonl
# nvdisasm cross-check + 128-bit diff vs expected bytes (assembler acceptance test)
python3 tools/roundtrip.py <schema> --verify emitted.hex --expect expected.hex
```
`--verify` reports, per IC: whether `nvdisasm` accepts it, its decode, the schema's
decode, and (with `--expect`) the exact differing bit positions. It exits non-zero on
any illegal IC or byte mismatch — drop it into an assembler's test loop.

## Stable Python API

Downstream tools should import the `Codec` class, not the private `_helpers`:

```python
from roundtrip import Codec, ic_from_hex, ic_to_hex
c = Codec("schema.json")
r   = c.decode(ic)          # IC int -> reconstructable repr (carries the control word)
ic2 = c.assemble(r)         # repr -> IC int;  c.assemble(c.decode(ic)) == ic
row = c.decode_jsonl(ic)    # IC -> compact JSONL dict (the --compact row)
txt = c.sass(ic)            # IC -> decoded SASS string
v   = c.verify(ic)          # -> {legal, nvdisasm, schema, matches}
```
ICs are little-endian 128-bit ints; convert at the boundary with `ic_from_hex`/`ic_to_hex`.

## Scheduling defaults for a SYNTHESIZED instruction

When you *insert* a new instruction (no original bytes to preserve), you must choose
its control word (bits 105–121). The four sensible policies:

1. **Preserve an existing control word.** Editing an instruction in place keeps its
   original `[stall, yield, wrbar, rdbar, wait]` — the round-trip carries bits 105–127
   verbatim, so an operand/modifier edit never disturbs scheduling. Always prefer this
   when grafting from a real instruction.
2. **Valid independent default** (no dependency on neighbours). Set `wrbar=7` and
   `rdbar=7` (7 = *no* scoreboard barrier), `wait=0`, `yield=0`, and a non-zero
   `stall` (≥1; ptxas commonly uses ~5). **This is mandatory, not cosmetic:** an
   all-zero control word means "this op sets/waits on barrier 0", which some functional
   units reject — e.g. `NANOSLEEP` decodes only with `wrbar=rdbar=7` (the missing bits
   are exactly `[105,107,109–115]`). Use this for a freshly synthesized, independent
   instruction.
3. **Serialized conservative default.** To be safe at the cost of speed, fully serialize:
   a large `stall` and, if the new op produces/consumes a value the next op needs, set a
   real `wrbar`/`rdbar` and have the dependent op `wait` on it. Correct but slow; use
   when you cannot reason about the dependency.
4. **Predicted scheduling** (best perf) — **implemented** via the
   `tools/stall/sass_sched` Scheduler (see its README for modes, guarantees, and the
   artifact bundle). Both assemble surfaces expose it:

   ```sh
   python3 tools/sass_assemble.py --sched[=<mode>[,nobarriers]] <schema> '<SASS>' ...
   python3 tools/roundtrip.py <schema> --assemble-sass prog.sass --sched <mode>[,nobarriers] --out bytes.bin
   # API: sass_assemble.predict_schedule(ics, texts, mode="conservative")
   #      (want_barriers=True by default)
   ```

   After assembly, the whole sequence is fed to the scheduler, which fills the
   WHOLE control block: the predicted `stall`/`yield` (bits 105–109) **and** the
   generated scoreboard barriers — `wrtdb` (110–112), `readb` (113–115) and the
   `watdb` wait mask (116–121). Barrier filling is the default because a freshly
   assembled word carries `wrtdb=readb=7` / `watdb=0`: writing stall and yield
   alone shipped every variable-latency op (any load, any TMA, any
   transcendental) with **no** write scoreboard and its consumer with **no**
   wait — bytes that look scheduled and are silently under-synchronized. Any
   barrier bits already in the input are replaced, not merged: the generator
   plans against a barrier-free word, so a stale wait can never survive beside
   the fresh plan. `.reuse` (bit 109 as the reuse gate) is still preserved.

   Default mode is `conservative` (never spaces a dependency tighter than
   NVIDIA's tightest observed spacing); `exact` is best-effort ptxas bit-match.
   The hard encoding invariants (`stall=0` on an ordinary op and
   `(yield=1, stall>=12)` are illegal) plus the barrier field widths
   (`wrtdb`/`readb` 0–7, `watdb` 0–63) are asserted before any byte is written.
   Fail-loud: a missing artifact bundle (`~/stall_data` / `SASS_SCHED_DATA`) is
   an error, never a silent fallback to the static defaults; with `--sched`, a
   partially assembled sequence or a reported hazard writes no bytes.

   **Escape hatch — `--sched=<mode>,nobarriers`.** Restores the old
   stall+yield-only write for a caller that manages its own scoreboards (an
   editor patching into a kernel whose barrier indices are already assigned,
   for example). The scoreboard fields are left exactly as they came in, and
   the caller then owns every one of them. It is not a quiet mode: the
   scheduler verifies the untouched fields against the schedule it produced and
   each uncovered dependency is NAMED on stderr
   (`--sched=,nobarriers WARNING: N dependency/ies need a scoreboard that these
   bytes do NOT carry`). Exit status is unchanged, so read the warning.

`tools/sass_assemble.py` applies policy 2 for free-form assembly (policy 4 with
`--sched` / `SASS_ASSEMBLE_SCHED=1`); verify any synthesized instruction's bytes with
`--verify` before trusting them.

---

## Status

**Done (bit-exact today):** bytes ↔ JSONL ↔ bytes, and bytes ↔ human text ↔ bytes,
with **every common editable surface** exposed in the text form and re-encoded to
the exact bytes:

* the **scheduling word** (stall / yield / barriers / reuse — what raw SASS drops),
* the **register/immediate operands** (`ops:`),
* the **dotted modifiers** (`mods:` — dtype/shape groups + flags),
* the **address sub-operands** (`addr:` — base register + plain immediate offset).

Proven 100% bit-exact on the corpus, on perturbed/random bit patterns, and on each
edit type (the five `--selftest*` modes above).

The only bits not yet *text-editable* are bit-scaled/offset address immediates and
fields whose bit-windows overlap another exposed field — these are deliberately
left in the lossless `payload` so the loop stays bit-exact (they round-trip, just
aren't surfaced as a token). Everything a human typically wants to change —
scheduling, registers, immediates, dtype/modifiers, and address base registers —
is editable now.

### Known gaps & workarounds

- **Named value-table operands in free-form assembly** (`S2R R8, SR_CTAID.X`): the
  free-form assembler (`tools/sass_assemble.py`) does not yet *parse-and-encode* a bare
  value-table token from scratch (the tokens are dotted — `SR_CTAID.X` — and collide
  with modifier parsing). **Workaround that works today:** round-trip-graft — decode an
  existing instruction of that form with `Codec.decode`/`--decode-bytes`, edit the
  operands/scheduling you need, and `Codec.assemble` back. The value-table operand is
  carried bit-exactly in the payload, so the graft is lossless. (Native free-form
  encoding of value-table operands is future work; it is not needed for the round-trip.)
- **Label-aware branch text** (emit/accept labels, re-encode PC-relative branch
  immediates after insert/delete/reorder, emit an old→new offset provenance map): branch
  *targets* are PC-relative, so a single-IC decode shows the raw displacement, not a
  label. Label resolution + re-encoding is a larger editing-layer feature (it needs the
  surrounding kernel's instruction addresses) and is intentionally left to the cubin
  editor (`cudaparsers`), which owns kernel layout; this tool stays at the single-
  instruction bit-exact level. Tracked as future work.
