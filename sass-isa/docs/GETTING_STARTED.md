# Getting started with the SASS instruction tables

CUDA Explorer ships a machine-readable description of the SASS instruction encoding for seven
NVIDIA architectures, and the tools that use it: a decoder, an assembler, a bit-exact round-trip
codec, the ISA Viewer, and a scheduler for the control bits. This guide explains what SASS is and
why such a description matters, walks one real instruction through its `schema.json` entry bit by
bit, and then shows each tool with a command that works from a checkout. It ends with a map of
`sass-isa/` and a reading order.

Paths are relative to the repository root, except in the map of section 5.1, which is relative
to `sass-isa/`. Every command was run from the repository root on a Mac with no GPU and no CUDA
toolkit, except the ones marked as needing NVIDIA's tools.

## 1. SASS, nvdisasm, and why a machine-readable ISA

### 1.1 What SASS is

CUDA code compiles in two stages. `nvcc` emits PTX, a documented virtual assembly language that
stays compatible across GPU generations. `ptxas` (or the driver, at load time) then lowers the PTX
to SASS, the real machine code of one GPU generation. SASS is what the hardware runs, and on every
architecture this repository covers, one SASS instruction is a fixed 128-bit word.

NVIDIA does not document the SASS encoding. There is no official SASS assembler and no table of
fields. What NVIDIA does ship is `nvdisasm`, a disassembler that turns instruction bytes into text.
It is the only authoritative reader of the encoding, so it is the reference this project's tables
are checked against: when the tables and `nvdisasm` disagree about a word, the tables are wrong.

Here are two words that differ in two bits, assembled and decoded with this repository's own
`sass` tool (section 3.1 shows how to build it):

```console
$ sass=sass-isa/regen-rs/target/release/sass
$ schema=sass-isa/schemas/sm_103a/schema.json
$ "$sass" assemble "$schema" 'DFMA R4, R4, R6, R8;' 'DFMA.RZ R4, R4, R6, R8;'
000fc20000000008000000060404722b  DFMA_022B                         DFMA R4, R4, R6, R8;
000fc2000000c008000000060404722b  DFMA_022B                         DFMA.RZ R4, R4, R6, R8;
```

The first column is the 128-bit word as one hexadecimal number, most significant digit first.
`DFMA` is the double-precision fused multiply-add, `R4 = R4 * R6 + R8` in FP64. The only
difference between the two words is bits 78 and 79 (the `c` in `...c008...`), which select the
rounding mode: `.RZ` rounds toward zero. On a machine with the CUDA toolkit, writing both words as
16 little-endian bytes each to a file and running `nvdisasm --binary SM103a <file>` prints the same
two lines of text. That check needs Linux or Windows with the toolkit, so it was not run for this
guide.

### 1.2 Why a machine-readable description matters

A disassembler lets you read compiler output, but not write or rewrite it. Changing one
instruction in a hot loop below the `ptxas` level needs three things that only an exact,
machine-readable model of the encoding gives you:

- An assembler, to go from text to bytes bit-exactly. `sass-isa/tools/sass_assemble.py`, the
  Rust `sass` binary and `sass-isa/tools/roundtrip.py` do this, driven entirely by `schema.json`.
- The scheduling control word. Bits 105 to 121 of every instruction hold the stall count, the yield
  bit, and the scoreboard barriers and wait mask. On NVIDIA GPUs this scheduling is static, decided
  by the compiler, and `nvdisasm` never prints it. Section 2.6 describes the bits, and section 4
  the scheduler that fills them in.
- Field-level knowledge: which bit negates a source operand, which bits select `.RZ`, where the
  `.reuse` register-cache hint lives and what gates it. Each of these is a schema field you will
  see in section 2.

### 1.3 What this repository contains, and what it does not

The schemas in `sass-isa/schemas/<arch>/` are shipped data. The machinery that originally mined
them from `nvdisasm` is not part of CUDA Explorer, so this guide treats each `schema.json` as an
input. Where a number describes how well a schema agrees with `nvdisasm`, it comes from a shipped
file (for example `sass-isa/schemas/<arch>/corpus_attest.json`, section 2.7), not from a tool
you can run here.

Two rules follow from this:

1. `nvdisasm` is the reference. The assembler reads its output back by default (section 3.2), and
   a word the schema accepts but `nvdisasm` renders differently is a schema bug.
2. Do not hand-edit a `schema.json`. Each one is bound by SHA-256 to its sidecar files through
   `MANIFEST.json` (section 2.7), and the viewer turns off any capability whose file no longer
   matches the schema it decodes with.

## 2. The artifact: `schema.json`

Each architecture has one schema, `sass-isa/schemas/<arch>/schema.json`, for `sm_75`, `sm_80`,
`sm_89`, `sm_90a`, `sm_100a`, `sm_103a` and `sm_120a`. `sass-isa/schema.json` is a symbolic link
to the `sm_103a` schema, the default for tools that take no schema argument. The examples in this
section use `sm_103a`, which has 588 variants.

The top level of the `sm_103a` schema, pretty-printed (the file itself is compact JSON of about
50 MB):

```jsonc
{
  "_meta":            { "arch": "SM103a", "features": ["emit_when_selector@1", "silent_bits@1"] },
  "_modifier_order":  { "AL2P": ["O", "64", "96", "128"], ... },  // token order per mnemonic
  "arch":             "sm_103a",
  "control_code":     { "start": 105, "len": 23, "reuse": { "start": 122, "len": 4 } },
  "instr_width_bits": 128,
  "reg_type_short":   {},
  "variants":         { "DFMA_022B": { ... }, ... },               // the payload
  "_merged_variants": { "2446.SYNTH_C_R": { "into": "2446.SYNTH_RI_R" }, ... },
  "control_legality": { "format": "control-legality@1", ... }      // section 2.6
}
```

The payload is `variants`, one entry per instruction variant. A variant is one mnemonic in one
operand shape with one routing pattern. Most variant keys are the mnemonic followed by four hex
digits: the 12-bit primary opcode, plus `0x1000` when bit 91 is set. `DFMA_022B` is opcode
`0x22B` (555) with bit 91 clear. In `sm_103a`, 553 of the 588 keys follow this rule; the other 35
carry a suffix or an older spelling, such as `FFMA_1C23_MX81_1` or `549.IMUL_alias76_0225`. The
same mnemonic appears under several keys, one per operand shape, and `ins_key` names the shape:

| Variant key | `ins_key` | Form |
|---|---|---|
| `DFMA_022B` | `DFMA_R_R_R_R` | all registers |
| `DFMA_042B` | `DFMA_R_R_R_FI` | FP64 immediate addend |
| `DFMA_082B` | `DFMA_R_R_FI_R` | FP64 immediate multiplier |
| `DFMA_1C2B` | `DFMA_R_R_UR_R` | uniform-register multiplier |
| `DFMA_1E2B` | `DFMA_R_R_R_UR` | uniform-register addend |

Each form is a different opcode, because on this ISA the choice of operand kinds is folded into
the opcode bits. `_merged_variants` records variant keys that were folded into another, so that an
old key still resolves. `reg_type_short` is empty in the shipped schemas, so register kinds print
under their own names.

### 2.1 A real variant: `DFMA_022B`

The full entry, as `json.dumps(schema["variants"]["DFMA_022B"], indent=2)` prints it, with the
operand windows folded onto single lines:

```jsonc
{
  "base_name": "DFMA",
  "dtype_positions": 0,
  "ins_key": "DFMA_R_R_R_R",
  "modifier_groups": [
    { "id": "tangle_78_79", "role": "tangle_field", "bits": [[78, 1], [79, 1]],
      "compound": true, "faithful": true,
      "values": { "0": "", "1": "RM", "2": "RP", "3": "RZ" } }
  ],
  "modifier_order": [],
  "modifier_tokens": [],
  "opcode": { "len": 12, "role": "opcode", "start": 0, "value": 555 },
  "opcode_parts": [
    { "len": 12, "role": "opcode", "start": 0, "value": 555 },
    { "len": 1, "role": "opcode_bit_91", "start": 91, "value": 0 }
  ],
  "operands": [
    { "bits": [[16, 8]], "flags": [], "index": 0, "kind": "R", "modifier_group": null },
    { "bits": [[24, 8]], "flags": [{ "bit": 72, "name": "cNEG" }, { "bit": 73, "name": "cABS" }],
      "index": 1, "kind": "R", "modifier_group": null, "reuse_bit": 122 },
    { "bits": [[32, 8]], "flags": [{ "bit": 62, "name": "cABS" }, { "bit": 63, "name": "cNEG" }],
      "index": 2, "kind": "R", "modifier_group": null, "reuse_bit": 123 },
    { "bits": [[64, 8]], "flags": [{ "bit": 74, "name": "cABS" }, { "bit": 75, "name": "cNEG" }],
      "index": 3, "kind": "R", "modifier_group": null, "reuse_bit": 124 }
  ],
  "predicate": { "kind": "P", "len": 4, "start": 12 },
  "reuse_gate_bit": 109,
  "sample_disasm": "@P0 DFMA R1, R2, R3, R4 ;",
  "source_key": "DFMA_022B",
  "flags": null,
  "gold_rows": 293683
}
```

What each key means:

- `base_name` is the mnemonic as printed. `source_key` repeats the variant key.
- `modifier_groups` are multi-valued modifier fields. This one is the FP64 rounding mode, built
  from bits 78 and 79 (`bits` lists `[start, length]` windows, least significant first). Value 0
  prints nothing, because round-to-nearest-even is the default and `nvdisasm` omits it; 1, 2 and 3
  print `.RM`, `.RP` and `.RZ`. This is the field the section 1.1 example toggled. `compound` and
  `faithful` refine how the value maps to tokens; the decoder (section 2.3) is the place that
  defines them.
- `flags` holds single-bit modifiers at the instruction level, and is `null` here. DFMA's negate
  and absolute-value bits belong to its operands instead.
- `opcode` and `opcode_parts` are the routing pattern. `opcode_parts` lists `(start, len, value)`
  constraints that a word must satisfy to be this variant: the 12-bit opcode 555 at bit 0, and bit
  91 equal to 0. The uniform-register forms `DFMA_1C2B` and `DFMA_1E2B` require bit 91 to be 1.
- `operands[i].bits` lists the windows whose bits, concatenated, form the operand's value. All
  four DFMA operands are single 8-bit register numbers: the destination at bits 16 to 23 and the
  sources at 24 to 31, 32 to 39 and 64 to 71.
- `operands[i].kind` says what the value is and how it prints: `R` (general register), `UR`
  (uniform register), `P` and `UP` (predicates), `I` (integer immediate), `FI` (float immediate;
  `DFMA_042B` has `{"bits": [[32, 32]], "kind": "FI", ...}`), and bracketed kinds for memory
  addresses (section 2.5).
- `operands[i].flags` are single-bit decorations of one operand. `cNEG` prints a `-` before the
  operand and `cABS` wraps it in `|...|`. The pairs sit at different bits for each source (72 and
  73, 62 and 63, 74 and 75) and even in different orders, which is the kind of irregularity that
  defeats hand-written encoders.
- `reuse_bit` and `reuse_gate_bit` describe the register-reuse cache hint. Each source operand has
  a reuse bit (122, 123, 124), but `.reuse` is only printed when bit 109 is also set. Assembling
  `DFMA R4, R4.reuse, R6, R8;` sets both bit 122 and bit 109.
- `predicate` is the guard predicate at bits 12 to 15: three bits of register number and a negate
  bit. Value 7 is `PT` (always true) and prints nothing; other values print `@P0 `, `@!P3 ` and
  so on.
- `sample_disasm` is one rendering, for people reading the file.
- `gold_rows` counts how many instructions of the corpus behind the schema route to this variant.
  It is display-only and plays no part in routing.

Other variants use keys that `DFMA_022B` does not need: `reserved_bits` (windows that must hold a
fixed value), `constant_modifiers` and `conditional_modifiers` (tokens printed always, or under a
bit condition), `route_when` and `routing_disqualify` (extra routing conditions, section 2.4), and
`modifier_order` (a per-variant token order). Across `sm_103a`, 341 variants have `flags`, 229
have `reuse_gate_bit`, 150 have `route_when` and 44 have `reserved_bits`.

### 2.2 The 128 bits, mapped

Take the first word from section 1.1, `000fc20000000008000000060404722b`, and apply the variant
above. Each row was checked by shifting and masking the integer.

| Bits | Schema field | Value | Printed as |
|---|---|---|---|
| 0–11 | `opcode` (must be 555) | 555 | routes to `DFMA_022B`, prints `DFMA` |
| 12–15 | `predicate` | 7 | `PT`, prints nothing |
| 16–23 | `operands[0]` | 4 | `R4` (destination) |
| 24–31 | `operands[1]` | 4 | `R4` |
| 32–39 | `operands[2]` | 6 | `R6` |
| 62, 63 | `operands[2]` `cABS`, `cNEG` | 0, 0 | no bars, no `-` |
| 64–71 | `operands[3]` | 8 | `R8` |
| 72, 73 | `operands[1]` `cNEG`, `cABS` | 0, 0 | nothing |
| 74, 75 | `operands[3]` `cABS`, `cNEG` | 0, 0 | nothing |
| 78–79 | `modifier_groups[0]` | 0 | nothing (3 would print `.RZ`) |
| 91 | `opcode_parts[1]` (must be 0) | 0 | selects the register form |
| 105–108 | control word, stall | 1 | not printed |
| 109 | control word, yield; `reuse_gate_bit` | 0 | `.reuse` suppressed |
| 110–112 | control word, write barrier | 7 | none |
| 113–115 | control word, read barrier | 7 | none |
| 116–121 | control word, wait mask | 0 | waits on nothing |
| 122–124 | `reuse_bit`s | 0 | nothing |

Putting the printed pieces together in order (predicate, mnemonic, modifiers, operands) gives
`DFMA R4, R4, R6, R8`. The control bits hold the assembler's default schedule, a one-cycle stall
with no barriers, because text cannot express them.

### 2.3 How rendering works

Decoding is done by one engine, the Rust decoder in `sass-isa/regen-rs/crates/core/src/decoder.rs`
(with helpers under `decoder/`). The command-line `sass decode`, the Python module
`sass-isa/tools/schema_decode.py` and the viewer all call it; the Python module talks to a resident
`sass serve` process (`sass-isa/tools/sass_client.py`) and has no Python fallback. When you wonder
what a schema key means, the decoder source is the definition.

The decoder walks a variant's features in `nvdisasm`'s own output order. It prints the predicate
prefix, then the mnemonic, then the dotted modifiers, which it collects from
`constant_modifiers`, `modifier_groups`, `flags` and `conditional_modifiers` and sorts by the
variant's `modifier_order` or, failing that, the schema's `_modifier_order` table. Last come the
operands, where it handles everything `nvdisasm` does beyond looking up bits: dropping operands that
hold a sentinel value, formatting float immediates, rendering bracketed address operands, and the
prefix syntax `|R|`, `-R`, `!P` and `~R`.

### 2.4 How routing works: from bytes to a variant

Before a word can be rendered, the decoder must find its variant. The resolver in
`sass-isa/regen-rs/crates/core/src/resolver.rs` does this, and `sass-isa/tools/variant_resolve.py`
mirrors it in Python for code that edits a schema in memory. A variant is a candidate when:

1. the word's bits match its `opcode` and every `opcode_parts` constraint,
2. no `routing_disqualify` clause fires (a clause names a field and a value that rules the
   variant out), and
3. every `route_when` clause holds (a clause names a field and the set of values the variant
   owns).

Among the candidates, the resolver prefers the one with the fewest `reserved_bits` violations,
then the most specific match (the most bits constrained by `opcode_parts`), then the earliest in
the file. `gold_rows` takes no part, because ranking by how common a variant is routes unusual
bit patterns to the wrong sibling. Finally, the schema's `control_legality` table (section 2.6)
can veto the winner when its control bits name something that instruction cannot have.

### 2.5 Composite operands: `sub_operands`

DFMA's operands are flat. A memory operand is a bracketed expression with fields of its own. Here
is the address operand of `LDG_1981`, the global load that `LDG.E.64 R2, desc[UR4][R2.64+0x100];`
assembles to on `sm_103a`:

```jsonc
// variants["LDG_1981"].operands[2]
{
  "bits": [], "flags": [], "index": 2, "modifier_group": null,
  "kind": "desc[UR][RI]",
  "desc_mode_bit": { "bit": 76, "desc_value": 1 },
  "direct_ur_sentinel_renders": true,
  "sub_operands": [
    { "bits": [[24, 8]], "constant_post": ["U32"], "emit_bit_clear": 90, "kind": "R", "role": "r_addr" },
    { "bits": [[24, 8]], "constant_post": ["64"], "emit_bit_set": 90, "kind": "R", "role": "r_addr",
      "value_table": { "255": "???255" }, "value_table_when": [{ "bit": 76, "bit_equals": 0 }] },
    { "bits": [[32, 8]], "kind": "UR", "role": "ur_bank" },
    { "bits": [[40, 24]], "imm_signed": true, "kind": "I", "role": "imm" }
  ]
}
```

The operand renders as `desc[UR4][R2.64+0x100]`: a memory descriptor held in a uniform register
(`ur_bank`, bits 32 to 39), a base register (`r_addr`, bits 24 to 31), and a signed 24-bit offset
(`imm`, bits 40 to 63). The two `r_addr` entries share the same bits and differ in the suffix they
print: bit 90 set prints `.64`, clear prints `.U32`. `desc_mode_bit` says that bit 76 equal to 1
selects this descriptor form over the direct `[R+UR+imm]` form. In the assembled word
`000fc2000c1e1b000001000402027981`, the fields read opcode `0x981`, bit 91 = 1, `R2`, `UR4`,
offset `0x100`, bit 76 = 1 and bit 90 = 1. Sub-operand roles such as `r_addr`, `ur_bank` and `imm`
are stable names that the assembler keys on.

### 2.6 The scheduling control word

Bits 105 to 127 exist on every instruction, whatever its variant. The schema's `control_code`
gives only the extent (`start` 105, `len` 23) and the reuse window (`start` 122, `len` 4). The
named fields are fixed in `sass-isa/tools/rsi_core/ctrl.py`:

| Bits | Field | Meaning |
|---|---|---|
| 105–108 | `stall` | cycles to wait before issuing the next instruction (0 to 15) |
| 109 | `yield` | 1 means keep issuing from this warp; 0 lets the scheduler switch warps |
| 110–112 | write barrier | scoreboard (0 to 5) released when the result is written; 7 means none |
| 113–115 | read barrier | scoreboard released when the sources have been read; 7 means none |
| 116–121 | wait mask | scoreboards this instruction waits on, one bit each |
| 122–125 | reuse | per-source register-reuse cache hints |

Getting these wrong does not change what `nvdisasm` prints, but it can make a kernel read a
result before it exists or stall far longer than needed. Some combinations are illegal on every
architecture, for example yield set together with a stall of 0 or of 12 or more; the assembler
refuses them.

`control_legality` holds the per-variant rules about which control values an instruction may
carry, as `nvdisasm` enforces them: lists of variants that may not set a write barrier
(`no_write_barrier`) or a read barrier (`no_read_barrier`), classes of legal joint values
(`joint_classes`, `joint_class`, `joint_default`), and finer `split` rules where legality depends
on other bits. `sass-isa/regen-rs/crates/core/src/ctl_legality.rs` reads it, and the resolver uses
it to refuse such words. Per-variant control vocabularies for the assembler live beside the
schemas in `sass-isa/control_vocab/<arch>.json`.

The viewer's control-word readout (`sass-isa/viewer/ctrlword.mjs`) prints the fields as
`B<wait>:R<read>:W<write>:<yield>:S<stall>`, and shows `Y` when bit 109 is 0, meaning the warp may
yield.

### 2.7 What `_meta` and the manifests record

The shipped schemas carry almost no provenance inside the file. `_meta` holds the architecture
name in `nvdisasm`'s spelling and, on five of the seven architectures, a `features` list naming
the schema-format features the decoder must support (`emit_when_selector@1`, `silent_bits@1`).

The provenance lives in the manifests instead:

- `sass-isa/schemas/MANIFEST.json` (format `data-root@1`) lists each architecture with the
  SHA-256 of its own `MANIFEST.json`, and records that `sass-isa/schema.json` links to the
  `sm_103a` schema.
- `sass-isa/schemas/<arch>/MANIFEST.json` (format `data-arch@1`) gives, for every file in the
  folder, its size in bytes, its SHA-256 (and, for `.gz` files, the size and SHA-256 of the
  content), and a `binding`: the schema SHA-256, or corpus SHA-256, the file was made against. It
  also records the size and SHA-256 of the instruction corpus the schema was checked on
  (`inputs.corpus`) and `assembler_sha256`.

The agreement between a schema and `nvdisasm` is shipped as data in
`sass-isa/schemas/<arch>/corpus_attest.json`. Its `_meta` names the schema and corpus by SHA-256
and counts the corpus rows: for `sm_103a`, 36,485,748 rows in total, all but one routed to a
variant, and `rows_ok` (rows whose decode matched `nvdisasm`) equal to the total, with the one
unrouted row counted as a refusal `nvdisasm` agreed with. The rest of the file records, per
variant, which modifier tokens and values the corpus showed. The tool that produced this file
needs the corpus and `nvdisasm`, which this repository does not ship.

The other sidecars in each folder, such as `descriptions.json`, `pipes.json`, `witnesses.json`
and `silicon_legality.json`, feed the viewer and the assembler.
`sass-isa/viewer/docs/EVIDENCE.md` explains each one and the rules that bind it to the schema.

## 3. Using the tables

Five things consume a schema directly: the Rust `sass` binary, the Python decoder, the Python
assembler, the round-trip codec and the ISA Viewer. The Python tools all run on top of the Rust
engine, so build it first.

### 3.1 Build the engine

You need Rust from [rustup.rs](https://rustup.rs) and a C compiler. From the repository root:

```sh
make sass-native   # cargo build --release --locked of sass-isa/regen-rs, binary sass
```

The binary lands in `sass-isa/regen-rs/target/release/sass`, where the Python tools find it. To
use one built elsewhere, point `SASS_SERVE_BIN` at it. A release build of this binary took about
15 seconds on an Apple Silicon Mac. [docs/assembler.md](../../docs/assembler.md) covers the build
in more detail, together with `cuda-edit`, the cubin editor.

### 3.2 Decode and assemble from a terminal

`sass decode` takes the word as one big-endian hex number, and `sass assemble` takes text:

```console
$ "$sass" decode "$schema" 000fc200080000288000000c2c287c2b
fc200080000288000000c2c287c2b	DFMA_1C2B	DFMA R40, R44, -UR12, R40;
$ "$sass" assemble "$schema" 'DFMA R40, R44, -UR12, R40;'
000fc200080000288000000c2c287c2b  DFMA_1C2B                         DFMA R40, R44, -UR12, R40;
```

`decode` drops leading zeros. `sass serve --schema <schema>` loads a schema once and answers JSON
requests on standard input, one per line, which is how the Python tools and the viewer use it.
[docs/assembler.md](../../docs/assembler.md) shows its requests, including how to pass an explicit
control word.

The Python decoder takes a word in `cuobjdump` order, the two 64-bit halves with the low half
first (it detects the swapped order too):

```console
$ uv run sass-isa/tools/schema_decode.py sass-isa/schemas/sm_103a/schema.json 000000060404722b000fc20000000008
variant: DFMA_R_R_R_R
DFMA R4, R4, R6, R8;
```

The Python assembler, `sass-isa/tools/sass_assemble.py`, is fail-closed. It never returns bytes
whose decode differs from the text you asked for, and by default it also reads every word back
through `nvdisasm` and refuses on any difference, because a schema that is wrong about a field
still agrees with its own decoder. Without a CUDA toolkit that read-back is impossible, so it
refuses with `OracleUnavailableError`. `--no-oracle-verify` (or `SASS_ASSEMBLE_ORACLE_VERIFY=0`)
skips it, and the bytes are then checked against the schema only:

```console
$ uv run sass-isa/tools/sass_assemble.py --no-oracle-verify sass-isa/schemas/sm_103a/schema.json 'DFMA R40, R44, -UR12, R40'
000fc200080000288000000c2c287c2b  DFMA_1C2B                         DFMA R40, R44, -UR12, R40;
```

A refused line prints `FAIL:` with the reason each candidate variant was rejected, and
`--suggest` adds repairs verified with `nvdisasm` ([suggest.md](suggest.md)). The assembler also refuses encodings
that `silicon_legality.json` records as illegal unless you pass `--allow-illegal`.

### 3.3 Round trip: bytes to an editable form and back

`sass_assemble.py` starts from text. `sass-isa/tools/roundtrip.py` starts from bytes you already
have and gives them back bit-exactly after an edit. It splits the 128-bit word into four disjoint
regions and keeps each as a raw masked value: the bits the schema's fields claim, the control word
(bits 105 to 121), the reuse bits (122 to 125), and the residual, every other bit, which the schema
does not model. Because the four regions cover all 128 bits, reassembling a decoded word gives back
the same word by construction. The module is a library; its `Codec` class is the entry point:

```console
$ uv run python -c "
import sys; sys.path.insert(0, 'sass-isa/tools')
from roundtrip import Codec
ic = 0x000fc200080000288000000c2c287c2b
c = Codec('sass-isa/schemas/sm_103a/schema.json')
row = c.decode_jsonl(ic)
print(row['sass'], row['control'])
print('exact:', c.assemble(c.decode(ic)) == ic)"
DFMA R40, R44, -UR12, R40; {'stall': 1, 'yield': 0, 'wr_barrier': 7, 'rd_barrier': 7, 'wait_mask': 0}
exact: True
```

It also prints `[synthlib] SYNTH_ARCH unset -- defaulting SM103a (W8)` on standard error, which is
harmless here. `Codec.verify(ic)` compares the schema's text with `nvdisasm`'s and so needs the
CUDA toolkit. `ic_from_hex` and `ic_to_hex` convert to and from the 32-hex-digit little-endian
byte order that `nvdisasm --binary` reads. [roundtrip.md](roundtrip.md) documents the editable
forms.

Use `roundtrip.py` when you hold the original bytes, since it keeps the control word and the
residual bits. Use `sass_assemble.py` when the input is text you wrote, and supply the control
word yourself or let the scheduler fill it in (section 4).

### 3.4 The ISA Viewer

The ISA Viewer is the browser front end over the same tables:

```sh
uv run local.py --viewer                     # http://127.0.0.1:8765/
uv run local.py --viewer --sass sass-isa/regen-rs/target/release/sass
```

The first form browses every architecture's tables, the Instruction Atlas and Corpus Search with
no native tools. The second adds Decode and the SASS Static Check through the local `sass`
binary. The server does all decoding (`POST /api/decode` and `POST /api/assemble` run the same
engine), so the page always shows what the engine produces. The only bit decoding done in the
browser is the control-word readout from section 2.6. With the second form running, this request
returns the variant, the text and a list of fields with their bit windows:

```console
$ curl -s -X POST http://127.0.0.1:8765/api/decode -d '{"arch":"sm_103a","hex":"000fc200080000288000000c2c287c2b"}'
{"ok": true, "matched": true, "sass": "DFMA R40, R44, -UR12, R40;", "vk": "DFMA_1C2B", "ins_key": "DFMA_R_R_UR_R", ...}
```

[docs/local.md](../../docs/local.md) is the user guide, and [../viewer/README.md](../viewer/README.md)
the guide for people who change or host the viewer. [ISA_ATLAS.md](ISA_ATLAS.md) covers the
Instruction Atlas and the Encoding Lab, which needs the Linux IDE.

### 3.5 The Python interface

Code that builds on these tools should use these entry points, all in `sass-isa/tools/`:

| Module | Entry points | Does |
|---|---|---|
| `schema_decode.py` | `parse_cuobjdump_hex`, `find_variant`, `find_variant_key`, `decode_ic` | route and render a word |
| `sass_assemble.py` | `load(path)` or `SassAssembler(path)`, then `.assemble`, `.assemble_batch`, `.route`; `AssembleError` | text to word, fail-closed |
| `roundtrip.py` | `Codec(path)` with `.decode`, `.assemble`, `.decode_jsonl`, `.sass`, `.verify`; `ic_from_hex`, `ic_to_hex` | bit-exact round trip |
| `variant_resolve.py` | `build_resolver(schema)` | routing against a schema edited in memory |
| `stall/sass_sched/api.py` | `Scheduler`, `fill_cubin` | control words (section 4) |

For example, this decodes a word and assembles an instruction with an explicit control word:

```python
import json, sys
sys.path.insert(0, "sass-isa/tools")
from schema_decode import parse_cuobjdump_hex, find_variant, decode_ic
from sass_assemble import load

path = "sass-isa/schemas/sm_103a/schema.json"
schema = json.load(open(path))
ic = parse_cuobjdump_hex("000000060404722b000fc20000000008")
print(decode_ic(find_variant(schema, ic), ic))          # DFMA R4, R4, R6, R8;

asm = load(path)
r = asm.assemble("DFMA.RZ R4, R4, R6, R8;", oracle_verify=False,
                 control={"stall": 4, "yield": 0, "wr_barrier": 7, "rd_barrier": 7, "wait_mask": 0})
print(hex(r["ic"]), r["vk"], r["sass"])  # 0xfc8000000c008000000060404722b DFMA_022B DFMA.RZ R4, R4, R6, R8;
```

Before running an edited kernel, keep the unmodified one and compare outputs on the target GPU: a
word that encodes correctly can still be wrong to run.

## 4. The scheduler, in brief

Section 3 produces correct instruction bodies. Bits 105 to 121 decide whether the program is also
safe and fast. `sass-isa/tools/stall/` holds the scheduler, whose package is `sass_sched`, and
`scheduler/` at the repository root holds the measured tables it loads. `SASS_SCHED_DATA` points it
at another copy of those tables.

`sass_sched.api.Scheduler(arch, mode=...)` loads the tables once per architecture and fills in
stall, yield and, on request, the barriers and wait masks. The modes are presets:

- `nvidia_mimicry` is the default. It follows NVIDIA's own choices and raises a stall only where
  a measured floor requires it.
- `conservative` never spaces a register dependency tighter than the tightest spacing observed in
  NVIDIA's compiler output for that instruction pair, and checks every schedule before returning
  it.
- `exact` aims for a bit-for-bit match with `ptxas` and gives up that guarantee.
- `hardware` uses the measured silicon latency for fixed-latency reads, which may be below
  NVIDIA's choice.
- `ultraslow` puts a stall of 15 on every instruction, which is useful when debugging.

The entry points, from heaviest to lightest, are `fill_cubin(cubin_in, cubin_out)`, which
reschedules every kernel of a cubin and writes nothing if it finds a hazard;
`Scheduler.schedule_kernel(texts, his, words=...)`, which schedules one kernel in memory; and the
assembler's `--sched` flag. `--sched` needs the Rust scheduler library, which `make
sched-rs-native` builds (about 30 s on the same Mac):

```console
$ uv run sass-isa/tools/sass_assemble.py --no-oracle-verify --sched=conservative \
    sass-isa/schemas/sm_103a/schema.json 'DADD R4, R2, R2;' 'DMUL R6, R4, R4;' 'EXIT;'
sass_sched: fast-load sm_103a: tables built, rw_synth built
000e1e00000000020000000002047229  DADD_0229                         DADD R4, R2, R2;  ;; stall=15 yield=0 wrtdb=0 readb=7 watdb=0x00
001e6600000000000000000404067228  DMUL_0228                         DMUL R6, R4, R4;  ;; stall=3 yield=1 wrtdb=1 readb=7 watdb=0x01
000fee0003800000000000000000794d  EXIT_094D                         EXIT;  ;; stall=7 yield=1 wrtdb=7 readb=7 watdb=0x00
```

`DMUL` reads `R4`, which `DADD` writes. The scheduler tracks that dependency with a scoreboard: it
gives `DADD` write barrier 0 (`wrtdb=0`) and makes `DMUL` wait on scoreboard 0 (`watdb=0x01`). The
first run builds a cache of the tables ("tables built"), and later runs reuse it. `--sched` refuses
to schedule a sequence in which any line failed to assemble.

`fill_cubin` needs `cuobjdump` from the CUDA toolkit. To check that the tables in `scheduler/`
match their pinned hashes, run:

```console
$ uv run sass-isa/tools/stall/bundle_pins.py --check --data-dir scheduler
...
bundle_pins: 11 pinned, 0 bad (scheduler)
```

Two related pieces are restored on the `restore/isa-sched` branch and arrive with it: more tools
in `sass-isa/tools/stall/` (for example `lc_verify.py` and `gen_sm_config.py`), and the `sm-model`
crate in `sass-isa/regen-rs/crates/sm-model/`. `sm-model` is a cycle-level model of one SM: it
replays a scheduled program, one warp or many, through the issue logic, the pipes and a modelled
memory hierarchy, and reports cycles, IPC and per-pipe utilisation, with an optional
Chrome/Perfetto trace (`sm-model prog.json -o trace.json`). Its per-architecture settings are in
`crates/sm-model/configs/<arch>.json`.

## 5. Repository map and reading order

### 5.1 Map of `sass-isa/`

| Path | What lives there |
|---|---|
| `schemas/<arch>/` | the shipped tables: `schema.json`, its sidecars and `MANIFEST.json` |
| `schemas/MANIFEST.json` | the index of the per-architecture manifests |
| `schemas/xarch_verdicts.json`, `xarch_adjudication.json` | cross-architecture comparison data for the viewer |
| `schema.json` | a link to `schemas/sm_103a/schema.json` |
| `control_vocab/` | accepted control-word values per variant, used by the assembler |
| `regen-rs/` | the Rust engine: `crates/core` (decoder, resolver, control legality), `crates/sass` (text parser and assembler) and `crates/bin` (the `sass` binary) |
| `tools/` | the Python surface: decoder, assembler, round trip, routing, viewer helpers |
| `tools/rsi_core/` | shared Python helpers, including `ctrl.py` (the control-word layout) and the `nvdisasm` client |
| `tools/stall/` | the scheduler, package `sass_sched` |
| `sched_rs/` | the scheduler's Rust library (`make sched-rs-native`) |
| `native/` | other native helpers that the Python tools load (`make native-libs`) |
| `timing/` | the measured per-architecture timing law that the viewer and scheduler read |
| `viewer/` | the ISA Viewer: `serve.py`, `server/`, the page, and `docs/` |
| `docs/` | this guide and the other sass-isa documents |

At the repository root, `scheduler/` holds the scheduler's tables, `docs/assembler.md` and
`docs/local.md` are the user guides, and `docs/development.md` explains how to work on CUDA
Explorer. `make help` lists the build and test targets: `make test` runs the quick CPU checks and
`make extra-tests` the rest.

### 5.2 Reading order

1. This guide, sections 1 and 2, for the encoding and the schema.
2. [docs/assembler.md](../../docs/assembler.md), to build `sass` and `cuda-edit` and use them from
   a terminal.
3. [roundtrip.md](roundtrip.md), for the control word and the editable forms of an instruction.
4. [docs/local.md](../../docs/local.md) and [../viewer/README.md](../viewer/README.md), to run
   and change the viewer; then [ISA_ATLAS.md](ISA_ATLAS.md) and
   [../viewer/docs/EVIDENCE.md](../viewer/docs/EVIDENCE.md) for what it shows and where each
   fact comes from.
5. [suggest.md](suggest.md) and [ENGINE_TEMPLATE.md](ENGINE_TEMPLATE.md) when you use the
   assembler from a program.
6. `sass-isa/tools/stall/sass_sched/api.py` (the `Scheduler` and `fill_cubin` docstrings) when you
   touch scheduling.
