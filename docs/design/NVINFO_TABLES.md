# The .nv.info tables of code offsets, and how SASS edits keep them right

A function's `.nv.info.<function>` section holds attribute records, and about twenty kinds of record name
instructions by their byte offset in the function's code: every EXIT, every cooperative-group instruction, every
mbarrier instruction, a jump table's branch and targets, and so on. Any edit that moves code or changes what an
instruction is must keep these tables right, so every edit path either rewrites them or refuses. This page explains
what the tables hold, what each edit path does to them, and the gate that refuses an edit that would leave one wrong.
nvdisasm 13.5 also prints these entries as labels, which the listings hide (section 2).

| Concern | Where |
|---|---|
| What each table holds (Rust) | `cudaparsers/src/nvinfo.rs` (`offset_layout`, `refuses_move`, `code_move_refusal`) |
| How cuda-edit rewrites the tables | `cudaparsers/src/cubin/rewrite.rs` (`rewrite_kernel`, `coop_masks_after`) |
| The same layouts in Python, and the gate | `core/rsi_core/nvinfo_tables.py` (`LAYOUTS`, `NO_CODE_OFFSETS`, `check_cubin`, `check_replacement`) |
| Which tables only note facts, so their labels hide | `core/rsi_core/nvinfo_notes.py` (`NOTE_TABLES`, `note_offsets`, `without_note_labels`) |
| The editor's general checklist | [cudaparsers/EDITING.md](../../cudaparsers/EDITING.md) section 3 |

`cuda-edit nvinfo-layouts` prints the layouts the Rust side supports, which `nvinfo_tables.LAYOUTS` mirrors.

## 1. The tables

Each table is a sized record (format 4) of 32-bit words. Its layout says how many words make one entry and which of
them is the code offset. The other words describe the instruction at that offset.

| Attribute | Name | Entry |
|---|---|---|
| 0x1c | EXIT_INSTR_OFFSETS | offset |
| 0x28 | COOP_GROUP_INSTR_OFFSETS | offset, and 0x29 COOP_GROUP_MASK_REGIDS holds one word per entry in the same order |
| 0x31 | INT_WARP_WIDE_INSTR_OFFSETS | offset |
| 0x46 | SYSCALL_OFFSETS | offset |
| 0x65 | IGNOREOOB_CP_ASYNC_BULK_INSTR_OFFSETS | offset |
| 0x03, 0x1d, 0x25, 0x27, 0x2d, 0x3a | JUMPTABLE_RELOCS, S2RCTAID, LD_CACHEMOD, ATOM_SYS, ATOMF16_EMUL, COROUTINE_RESUME_ID | offset |
| 0x2e | ATOM16_EMUL_INSTR_REG_MAP | (offset, register map) |
| 0x44 | UNUSED_LOAD_BYTE_OFFSET | (offset, byte mask) |
| 0x55 | ANNOTATIONS | (kind, offset) |
| 0x39 | MBARRIER_INSTR_OFFSETS | (offset, three words about the mbarrier) |
| 0x40 | INSTR_REG_MAP | (offset, two words) |
| 0x34 | INDIRECT_BRANCH_TARGETS | (branch, reserved, n, n targets), and the targets are real branch targets |
| 0x6c | INSTR_OFFSETS | layout and meaning not known |

`nvinfo_tables.NO_CODE_OFFSETS` lists the 16-bit and sized attributes known to hold no code offset. Any other 16-bit
or sized attribute without a layout, INSTR_OFFSETS among them, is *unreadable* (`refuses_move`): it may list code
offsets that nobody can rewrite, so no code under it may move or change (section 4).

Two facts from a survey of the CUDA 13.5 compiler corpus shape the rules below.

- COOP_GROUP_MASK_REGIDS paired one to one with COOP_GROUP_INSTR_OFFSETS in all 318,046 surveyed functions that have
  both. So deleting a cooperative-group row must take its mask word with it, and a brand new cooperative-group row
  would need a mask word nobody can know.
- In a sample of 216 cubins, rows of one instruction carried the same describing words in 98% to 100% of each table's
  groups (COOP in 16,366 of 16,680 groups, MBARRIER in 4,832 of 4,902). The rest differ by context, such as an
  mbarrier's shared-memory address or a mask register, and a verbatim copy shares that context. That is why a verbatim
  copy may join its original's tables with the original's words.

The driver reads some of these tables at load time to apply hardware workarounds, and tools such as the debugger and
compute-sanitizer read them. What a wrong entry does on every architecture and launch mode is not known, so every path
keeps the tables right or refuses.

## 2. nvdisasm 13.5 prints table entries as labels

nvdisasm 13.4 printed every table entry as a number. 13.5 prints it as a label (`.word .L_x_4@srel`), so its listing
defines a label in front of every listed instruction. Nothing branches to such a label, so the listings hide it.
`NOTE_TABLES` holds the ten tables of section 1 that 13.5 labels and that only note facts: EXIT, COOP_GROUP,
INT_WARP_WIDE, SYSCALL, ATOM16_EMUL_INSTR_REG_MAP, MBARRIER, INSTR_REG_MAP, UNUSED_LOAD_BYTE_OFFSET, ANNOTATIONS and
IGNOREOOB_CP_ASYNC_BULK. INDIRECT_BRANCH_TARGETS and INSTR_OFFSETS are left out on purpose, because they may name a real
target. A label is hidden only when nothing else names it, so a branch target is never hidden.

There are two readers:

- **A whole listing** prints the tables, so `lineinfo_split.nvtools.note_labels`
  (`studio/kernelscope/src/lineinfo_split/nvtools_parse.py`) reads them from its text. A label that an operand, a
  `BRANCH_TARGETS` annotation, a function's `.size`, another table or a row of any other section mentions is kept. The
  SASS pane and the diff use this reader.
- **A code listing (`-c`)** prints no tables, so `nvinfo_notes.note_offsets` reads the cubin's bytes instead, taking
  only each record's offset word, and `nvinfo_notes.without_note_labels` drops a label line in front of such an offset
  that no other line of the listing names. Any word of another table counts as a possible target, so an offset that
  another table also lists keeps its label. KernelBox's compiled view (`studio/kernelbox/python/kernelbox/_compiled_view.py`)
  uses this filter, and the ISA viewer reads the offsets itself while it parses (`sass-isa/viewer/server/disasm.py`).

nvdisasm numbers a cubin's labels as one series, so a label's name can differ between two nvdisasm versions' listings
of the same cubin. Each listing reads right on its own, but a name copied from one version's listing may name another
row in the other's.

A note label pasted back into an editor is harmless. The whole-kernel text edit accepts a label alone on its line and
changes no byte for it (`studio/kerneltools/python/kerneltools/sassedit/textedit.py`), and the virtual-register editor
refuses a label on an instruction's line (`vsass_edit.py`, `_LABEL_THEN_CODE`), because its footprint parsers would
otherwise read that instruction as touching no register.

## 3. What cuda-edit rewrites

`cuda-edit apply` rewrites the tables from the edit's row map, which gives each output row's input offset or `new`
(`cudaparsers/src/toolchain/map_file.rs` parses it, and `cudaparsers/src/cubin/rewrite.rs` applies it).

- **Kept rows.** Every table entry moves with its row, and strided records keep their other words.
- **Deleted rows.** A deleted row's entries go, and its cooperative-group mask word goes with them
  (`coop_masks_after`).
- **Registered rows.** A new row registered with a plain list in the `.map` (for example `EXIT`) joins that list. Only
  stride-1 lists can be registered this way.
- **Copies.** A new row marked `COPYOF=<offset>` joins every table its original is in, with the original entry's words
  and mask word. A copy must be its original's instruction, but its bits may differ where the assembler re-encodes
  what nvdisasm hides or where a relative call is rebaked. So cuda-edit, which decodes nothing, refuses a copy of a
  listed row whose opcode (the low 12 bits of the word) differs from its original's, and the gate (section 4) refuses
  one whose kind differs. The editor marks the copies it makes, such as jump-table copies (`sassedit/jtcopy.py`),
  copied reconvergence regions (`sassedit/edits_copy_reconv.py`) and ktime's dual copy. SASS Trace's copies carry no
  marker, so they are not listed with their originals.
- **Size.** A record that would grow past the 65,535 bytes its 16-bit length field holds is refused.
- **Jump tables.** INDIRECT_BRANCH_TARGETS is regenerated, or the edit is refused.
- **Unreadable tables.** A code move under one is refused (`code_move_refusal`), and the message says to change
  instructions in place only.

New entries are appended after the kept ones, so a list may stop being in ascending order. Nothing in the tree is known
to rely on that order.

## 4. The gate

`rsi_core.nvinfo_tables.check_cubin` judges an edited cubin against its input, function by function, through the
edit's row map. It decodes the instructions with nvdisasm by *kind*, meaning the opcode with its modifiers and the
special registers it reads, such as `SHFL.BFLY` or `S2R SR_CTAID.X`. It refuses, in plain sentences, when:

- an entry is off an instruction boundary or past the code;
- a listed row now holds an instruction of another kind;
- a listed row whose entry carries describing words, or any cooperative-group row while the mask table exists, changed
  beyond its control bits. One change passes: a PC-relative target re-aimed at the row it named, in a function whose
  code no relocation patches (`_re_aimed_word`, `relocated`). nvdisasm must read the input and output words as the same
  text apart from that target, and the row map must place the input's target row exactly on the output's target, as
  happens to a listed `CALL.REL.NOINC` when rows go in between it and its callee;
- an entry was added for a row it did not come from, or dropped for a row that survived, unless the new row is a
  marked copy;
- a marked copy is not its original's kind, or is not listed exactly where its original is, with its words;
- an EXIT is missing from EXIT_INSTR_OFFSETS, or a listed row is no longer an EXIT. This holds for an EXIT written as a
  raw inline-SASS word too, so the inline-SASS patch registers one (`lineinfo_split/inline_sass/patch.py`,
  `_word_is_exit`, which also counts a never-taken `@!PT EXIT`);
- the mask words no longer pair with their cooperative-group rows;
- a jump table's targets did not follow their rows;
- anything moved or changed under an unreadable table.

nvcc lists only some instructions of most kinds (the SHFLs that came from cooperative groups, for example), so those
tables cannot be recomputed from the code alone. They are checked against the input's tables carried through the row
map. EXIT_INSTR_OFFSETS lists every EXIT, so it is checked against the code as well. For a whole-cubin replacement,
`check_replacement` checks that the result's own tables agree with its own code and that a table carried over unchanged
still fits. If the gate cannot judge, for example because nvdisasm fails or a section does not parse, it refuses and
says so.

Where it runs:

| Path | How the tables are kept | Gate |
|---|---|---|
| apply-project (text edits, inserts, deletes, recipes, inline SASS, ktime, the raw `apply` verb, `regflow_emit.apply_rewrites`) | cuda-edit, from the `.map` | `sassedit/apply_gates.py:nvinfo_table_gate` after every apply |
| `install-cubin` (a whole replacement cubin) | the replacement's own | `check_replacement` against the dump's input |
| In-place word writes (`sassedit/cubin.py:patch_words`, used by the reschedule and other control-bit writers) | words change in place, so no entry moves | `sassedit/cubin.py:check_tables` |
| Reschedule (`sassedit/reschedule.py`) | listed rows, jump-table targets included, keep their slots, and under an unreadable table every row does, which still allows a control-only refill | the same |
| ktime's dual copy and SASS Trace | `COPYOF` copies (ktime) or unmarked copies (SASS Trace) | apply-project, then `sasstrace/driver.py:check_tables_after_restore` after the compiler's words are put back |
| `sass-isa/tools/sass_vtrace.py`, `sass-isa/tools/sass_workbench.py` | cuda-edit | `check_cubin` against the input read before the apply |
| `sass-isa/tools/sass_edit.py` followed by a raw `cuda-edit apply` | cuda-edit | **ungated** |
