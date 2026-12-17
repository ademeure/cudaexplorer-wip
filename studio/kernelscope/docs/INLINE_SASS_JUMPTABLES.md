# Inline SASS beside a jump table (BRX)

A `switch`, or an if/else-if chain of four or more equality tests on one value, compiles to
`LDC Rt, c[0x2][Ri]` followed by `BRX Rt imm`. The branch goes to `pc + 16 + imm + entry`, where `entry` is
a word of `.nv.constant2.<fn>`. ptxas lists each BRX's targets (the case heads) in the function's
`EIATTR_INDIRECT_BRANCH_TARGETS` record. With that record, a function that holds a jump table can still take
a `__sass__` block, as long as the block stays clear of the table's rows. Without it, or when any link below
fails, the build refuses by name.

The code is `inline_sass/jumptables.py`. The matcher, the call analysis (`calls.py`), the regflow adapter
and the patch call it.

## 1. When a function with a BRX is accepted

Every condition must hold, or the build refuses by name.

| # | Condition | Where it is checked | Refusal |
|---|---|---|---|
| a | The record proves **every** indirect site: a record at each BRX's exact pc, each target an instruction of the function, and no record at a row that is not an indirect branch. It is all or none, so one unproven site leaves every site unproven. | `jumptables.sites` (text); regflow's `Program._resolve_branch_targets` and `liveness.apply_brx_overlay` (region facts) | `refused_function_shape`, each site listed with its reason and source line; `cfg_unresolved` from regflow |
| b | Each site is a BRX or BRXU word whose immediate has a verified layout on the cubin's arch (`kerneltools.sassedit.jumptables.brx_imm`, the layout that cuda-edit's table rewrite and the post-apply gate decode). JMX resolves for liveness, but its table cannot be rewritten; JMXU has no record form; JMP is not a table. | `jumptables.read` | `refused_function_shape`, with the reason in the blocker |
| c | No BRX row lies inside a marker loop region. | `jumptables.check_region` | `foreign_row_in_region` |
| d | No case head lies inside a marker loop region, the loop label included, because the region becomes new rows that no table can name. | `jumptables.check_region`; regflow's CFG with the overlay (`region._single_entry_cfg`) agrees | `multi_entry_region` |
| e | Every BRX and case head survives the patch as an original row (the dead-producer sweep keeps them). | the patch sweep's `keep` set (`jumptables.keep_rows`) | the apply refuses "jump-table target ... deleted or unmapped" |

The record is read with the one reader ktime uses, `ktime.plan.cubin_indirect_targets` (backed by
sass-isa's `regflow.brtargets`). It is attached to `FunctionRows.jump_tables` in `match_cubin`, only for
functions that have an indirect site. Text-level callers set it by hand, and `None` means "no record read",
so every site stays a blocker.

## 2. What each analysis does with it

- **UR constants** (`matcher._ur_constants`): a BRX row's successors are its proven case heads, plus its
  fallthrough when it may fall through. Without them, a case head reached only by the BRX would start from
  "nothing known", and one with another predecessor could keep a constant the BRX path does not have.
- **Single entry** (`region._single_entry_labels`): BRX and JMX are left out, because their text ends in an
  immediate (`BRX R2 -0xd0`) that would otherwise read as a direct target address. `check_region` does the
  jump-table half.
- **Liveness** (`regflow_edge.region_facts(branch_targets=)`): the record goes into regflow's `Program`, and
  `Liveness` adds the proven edges (`apply_brx_overlay`), which split blocks at mid-block case heads. regflow
  trusts the record as complete, so a record missing a case would hide that case's reads.
- **EXIT drains** (`regflow_edge.uniform_writes_pending(branch_targets=)`): read on the patched cubin's
  record, which cuda-edit remapped, with the same overlay, so a write pending at a BRX reaches every case
  head.

## 3. The edit and the gates

Inline SASS sends nothing extra. The recipe keeps every BRX and case head as an original row: the region
replacement only touches the marker loop, and the sweep keeps them. Then:

- `apply-project` reads the records from the dump's own cubin (`sassedit/plan.py:_cubin_jump_tables`; a
  workspace `.sass` record that disagrees with the EIATTR record refuses), lays them on the edited rows
  (`sched.landings_by_addr`, only for a BRX whose word is unchanged), and scopes them over each kernel's
  scheduler fill (`sched.jump_table_landings`).
- cuda-edit (`cudaparsers/src/jumptable.rs`) remaps `EIATTR_INDIRECT_BRANCH_TARGETS` and, when an edit moves
  a BRX and its targets by different amounts, rewrites the table run. It never changes the BRX word. It
  refuses a run found more than once, a truncated or zero-target record, a BRX with no record, a negative
  entry where the original had none, and a JMX or an unknown-arch word when a rewrite is needed.
- After the apply, `kerneltools/sassedit/jumptables.py` (`refuse_stale_tables`, `check`) decodes every BRX of
  the output and requires `pc + 16 + imm + entry == target` for each listed target. A stale table ("cuda-edit
  at PATH predates table regeneration"), an ambiguous pairing, an unpaired BRX or a lost record refuses.

`jumptables.explain_refusal` appends the inline SASS cause and fix to any of these refusals (from the edit,
from `apply-project`, and from `patch.classify_apply_error`). The usual fix is to put the block before the
switch or after its last case, so the BRX and its case heads move together and no table rewrite is needed.

## 4. Checking a change

A change to this path is checked end to end on the CPU (sm_120a, host only):

1. Write a kernel with a switch of four or more cases over `a[i]` and a `__sass__` block inside one case
   body, after a statement, so the table must be rewritten. Write a second kernel with the block before the
   switch, so the table moves uniformly.
2. Build with `lineinfo-split inline-sass k.cu --arch sm_120a -o out.cubin --json rep.json`.
3. `kerneltools.sassedit.jumptables.check(out, base)` returns `[]`, where `base` is the marked compile's
   cubin.
4. Disassemble both cubins with `nvdisasm`. For each BRX, read its table run, compute
   `pc + 16 + imm + entry` per entry, and require each landing row's text (and the next two rows) to equal
   the original case head's.
5. As a control, a block whose marker loop is a case head refuses `multi_entry_region`.

On a GPU, run the patched kernel and its `--safe-twin` reference on inputs that hit every case and the
default; the outputs must match bit for bit.

## 5. Limits

- Calls are a separate path ([INLINE_SASS_CALLS.md](INLINE_SASS_CALLS.md)), so a function with both a switch
  and a divide CALL needs both. A BRX inside a callee refuses there, because a landing inside a callee is
  not followed.
- The arch check needs `brx_imm` from `kerneltools.sassedit`. Without it, every BRX stays a blocker with that
  reason. It is an early, named refusal, and soundness rests on cuda-edit and the post-apply gate.
