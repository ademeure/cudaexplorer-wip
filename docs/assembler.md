# Assemble and decode SASS without a GPU

`sass` turns a line of SASS into its 128-bit instruction word and back again, using the
instruction tables in this repository. `cuda-edit` takes a cubin apart and puts it back
together. Neither needs a CUDA toolkit, a driver, a GPU or a Modal account. The ISA Viewer
can also use the assembler [in your browser](local.md#assemble-in-the-offline-viewer).

## Which edits can I try?

The assembler has tables for the seven [supported architectures](../README.md#architecture-support),
and inline SASS in the IDE starts at `sm_80`. On Turing (`sm_75`) you can inspect code,
verify a schedule and make edits that keep the number of instructions and every control
field (bits 105–127). The cubin writers refuse other Turing edits, because schedule
changes there still need checking on hardware. Vera Rubin (`sm_107a`) has no table, so you
can compile and disassemble for it but not assemble.

A word that encodes correctly can still be wrong to run. Keep the unmodified kernel and
compare outputs on the target GPU before you time an edit.

## Build the tools once

You need Rust from [rustup.rs](https://rustup.rs) and a C/C++ compiler. On a Mac,
`xcode-select --install` gets you the compiler. Run these from the repository root while
you're online, so Cargo can fetch the locked dependencies.

```sh
cargo build --release --locked --manifest-path sass-isa/regen-rs/Cargo.toml --bin sass
cargo build --release --locked --manifest-path cudaparsers/Cargo.toml --bin cuda-edit
sass_bin=sass-isa/regen-rs/target/release/sass
edit_bin=cudaparsers/target/release/cuda-edit
schema=sass-isa/schemas/sm_89/schema.json
```

The rest of this guide uses those three variables, and works offline after the first
build. If you set `CARGO_TARGET_DIR`, the binaries are in its `release` folder instead.
With GNU Make, `make check-tools` builds both and runs the [table check](#check-all-seven-tables).
On Linux, if a Python loader asks for a native library, run the `make` target it names.

You don't need any of this to run the IDE, because the [Modal installer](modal.md) and the
[local launcher](local.md) build their own pinned copies.

## Read an instruction both ways

```sh
"$sass_bin" assemble "$schema" 'FFMA R0, R1, R2, R3;'
"$sass_bin" decode "$schema" 000fc200000000030000000201007223
```

The first prints the word, the instruction variant `FFMA_0223` and the text. The second
turns the word back into text, and may drop its leading zeros. Use the table for the GPU
you're targeting, because the same word can mean something else on another architecture.

Check the text that comes back, because the assembler fills in defaults. For example,
`FFMA R0, R1, R2;` encodes with `RZ` as the last operand. It encodes single instructions
and doesn't allocate registers, schedule or build a kernel.

A few bits never appear in the text, such as the memory descriptor of global loads and
stores on `sm_80` and `sm_89`, or the payload of a NaN immediate. When `decode` meets one
of these it warns you and names the hidden bits. Keep the original word, or edit in the
IDE, which keeps the descriptor. A word that matches nothing is marked `ERROR`, and the
command exits with status 1.

To change only the delay before the next instruction:

```sh
"$sass_bin" assemble "$schema" --stall 4 'FFMA R0, R1, R2, R3;'
"$sass_bin" assemble "$schema" --stall 4 --yield 'FFMA R0, R1, R2, R3;'
```

The words now start with `000fc8` and `000fe8`. Watch out if you also edit control words
in the IDE: `--yield` sets bit 109 to 1, but the IDE shows **Y** when that bit is 0,
meaning the warp may yield.

## Try a manual control word

`sass serve` reads one JSON request per line, so it loads the table only once. It reads
standard input and doesn't open a network port.

```sh
"$sass_bin" serve --schema "$schema" <<'END'
{"op":"caps"}
{"op":"asm","text":"FFMA R0, R1, R2, R3;"}
{"op":"asm","text":"FFMA R0, R1, R2, R3;","control":{"stall":4,"yield":0,"wr_barrier":7,"rd_barrier":7,"wait_mask":5},"reuse":0}
{"op":"dec","hex":"000fc200000000030000000201007223"}
{"op":"asm","text":"FFMA R0, R1, R2, R3;","control":{"stall":16}}
END
```

Check `ok` on every reply. `caps` lists the operations, and the first `asm` returns the
same word as before in `ic`. The second returns `005fc800000000030000000201007223`, which
the IDE shows as `{S4 Y W- R- B0,2}`: a four-cycle stall, no new barriers (7 means none)
and a wait on scoreboards 0 and 2 (mask 5). `dec` returns the text in `sass` and the
variant in `vk`. The last request fails, because the four-bit stall field can't hold 16.

In a real kernel, wait only on scoreboards that earlier instructions set. The
[scoreboard experiment](examples.md#read-a-scoreboard) walks through a whole sequence.

## Inspect a real cubin

This takes apart the small vector addition kernel from the Triton demo and rebuilds it in
a temporary folder. `--no-disasm` skips NVIDIA's disassembler.

```sh
src=studio/kernelscope/demos/starting/triton_dsl/sm_120a/bundle/kernel.cubin
work=$(mktemp -d)
"$edit_bin" dump "$src" "$work/dump" --no-disasm
"$edit_bin" list "$work/dump"
"$edit_bin" apply "$work/dump" "$work/copy.cubin"
cmp "$src" "$work/copy.cubin"
```

`list` shows `vadd_kernel`, and since nothing changed, `cmp` prints nothing. For real
edits, the [inline SASS examples](examples.md) in the IDE keep the reference and patched
versions side by side and check both the schedule and the result.

## Assemble a whole file and edit words as text

`sass` works on one instruction at a time. `roundtrip.py` works on files, and needs
Python 3.12 like the rest of the checkout:

```sh
rt=sass-isa/tools/roundtrip.py
printf 'FFMA R4, R8, R12, R16 ;\nIADD3 R10, R4, R6, RZ ;\nEXIT ;\n' > k.sass
python3 $rt "$schema" --assemble-sass k.sass --sched --out k.bin
```

`--sched` predicts the control words with the scheduler in `scheduler/`. Without it,
each line keeps the static control word or its own `;; stall=..` suffix. Then turn the
words into text you can edit and back into bytes:

```sh
python3 -c 'import sys; d=open("k.bin","rb").read(); print("\n".join(d[i:i+16].hex() for i in range(0,len(d),16)))' > k.hex
python3 $rt "$schema" --decode-bytes k.hex --text k.txt
python3 $rt "$schema" --assemble-text k.txt --out k2.bin
```

Each line of `k.txt` ends with `ops:`, `mods:` and `addr:` fields. Change a register or a
modifier there, not in the leading text, and `--assemble-text` re-encodes those bits.
`--compact` writes a smaller JSON Lines form that `--assemble` reads back, and
`--verify k.hex` checks every word with nvdisasm.

## More command-line tools

These read the files that ship with the checkout and run without a GPU.

| Command | What it answers |
|---|---|
| `python3 sass-isa/tools/isa_skim.py op FFMA --arch sm_100a` | An opcode's pipe, latency, modifiers and silicon notes. `line`, `pair`, `recipe` and `search` work too, and `--build` regenerates `skim.json` after a schema or timing change, which `--check` then confirms. |
| `python3 sass-isa/tools/stall/pair_stall.py --arch sm_103a --first 'FFMA R4, R8, R12, R16' --preset fma` | How many stall cycles one instruction needs before another, dependent or not, and which table sets each answer. |
| `python3 sass-isa/tools/stall/verify_barriers.py --cubin kernel.cubin` | Every scoreboard hazard in a cubin, with exit status 1 when one is blocking. This needs the CUDA toolkit's `cuobjdump`. `--selfcheck` shows each rule firing on a violation. |
| `python3 sass-isa/tools/explain_ic.py sm_103a <32 hex digits>` | Why a 128-bit word routes to its variant, and why every other candidate lost. |
| `python3 sass-isa/tools/sass_measured.py sm_103a MUFU` | The measured cadence and latency records in `measured/data/isa/`. |

The value trace needs Linux, the CUDA toolkit and a GPU. `sass_vtrace.py` records the
value every instruction writes in each lane, and `sass_workbench.py` edits a kernel,
runs both versions and shows the first instruction whose values differ.
`sass-isa/tools/workbench_test.sh` checks the whole chain. KernelScope's cross-validation
uses the same trace.

## Check all seven tables

```sh
python3 tests/tools.py --sass "$sass_bin" --cuda-edit "$edit_bin"
```

This round-trips an instruction on every architecture and checks the examples in this
guide, the byte-identical cubin copy and the tools' refusals. It needs only Python's
standard library and the two tools.

To compare against NVIDIA's own disassembly of the [Corpus Search](corpus.md) kernels, run
`make sass-native` and then `make extra-tests ARGS="extra-tests/isa/test_corpus_roundtrip.py"`.
Put `SASS_CORPUS=all` before `make` to check every word instead of a sample, which takes
under a minute.

## Check the scheduler files

The scheduler uses the measured tables in `scheduler/`. If something reports that they
don't match, check them:

```sh
python3 sass-isa/tools/stall/bundle_pins.py --check --data-dir scheduler
```

A clean checkout reports `0 bad`. Otherwise `git status --short -- scheduler` shows what
changed. If an installed IDE still complains, make sure `SASS_SCHED_DATA` doesn't point
at another checkout, then restart it or redeploy.

## Troubleshooting

If an instruction won't encode, check the architecture, operand types and modifiers. The
`asm` reply from `sass serve` lists the reasons each candidate was rejected.

**RULELESS R/W** means the scheduler can't tell exactly which registers an instruction
reads or writes. Keep the original kernel, and [report it](../CONTRIBUTING.md#report-a-problem)
with the architecture, the instruction, its 128-bit word and the message with its row number.

**UR-RANGE** means a uniform register above `UR79`. The assembler still encodes it, but we
measured `UR79` as the limit on `sm_100a`, `sm_103a` and `sm_120a`. Pick a register in
range that's free across the instructions involved.
