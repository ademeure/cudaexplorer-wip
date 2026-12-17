# Inline-SASS demos

Eighteen kernels that show the `__sass__` features, from the basic case
to block-local control flow, plus two that need no SASS at all. Each file's
header comment says what it teaches and what to look at in the UI, and each
`.toml` beside it is the kernel's launch plan. The demos install on `sm_120a`
and `sm_103a`. `demo17` and `demo18` are CUDA-only, so they need no
inline-SASS patch.

Start with demo1. Read demo8 and demo14 for the two things people ask
about first: control flow inside a block, and why you would write SASS by
hand at all.

## Binders and values

| Demo | Shows |
|---|---|
| `demo1_alias.cu` | Alias binders: `in(y = a[i])`, `out(x = out0[i])`, `inout_32(w = out1[i])` — the load/store round trip lives in the header. Also carries an `else` reference clause. |
| `demo3_vregs.cu` | Virtual scratch registers: `V0` (single), `DV0` (aligned pair), `QV0` (aligned quad: members `QV0`, `QV0.y`, `QV0.z`, `QV0.w`), allocated from the provably free set. |
| `demo9_release.cu` | `!x` releases a binder's register in the middle of the block; the freed unit joins the scratch pool for a later `V*`. |
| `demo10_pred.cu` | Predicates: virtual `VP0`/`VP1`, guarded rows (`@VP0`, `@!VP1`), and rows that SET a predicate. Also why an `out` binder needs one unpredicated write. |
| `demo11_width.cu` | Widths: `in_64`, `in_128`, `in_2x128`; the part spellings `$v.0`, `$v.x`, `$w.lo`, `$w.hi`, `$p.64`; and a 128-bit `STG.E.128`. |

## Memory

| Demo | Shows |
|---|---|
| `demo2_desc_auto.cu` | `STG.E desc[AUTO][$p.64]` — the engine finds the memory descriptor, or materializes a fresh one when none is live. |
| `demo12_desc_zero.cu` | The same in a kernel with NO global traffic of its own: the engine materializes `LDCU.64 UR0, c[0x0][0x358]` from the measured per-arch table, and one pair serves a load AND a store in one block. |

## Control flow and instances

| Demo | Shows |
|---|---|
| `demo4_unroll.cu` | One block under `#pragma unroll` = four patched instances; source↔SASS maps 1:N. |
| `demo5_multiblock.cu` | Two blocks in one kernel (the second reads the first's out) + a hand-pinned control span `{S6 W- R- B-}`. |
| `demo8_branch.cu` | Block-local labels and branches: a forward `@P0 BRA skip`, a data-driven `loop:` with a back edge, and the same loop under `#pragma unroll` — four copies, four distances, no name collision. |

## Scheduling

| Demo | Shows |
|---|---|
| `demo13_sched.cu` | Hand scheduling: full control spans with a real scoreboard handshake (`W0` sets, `B0` waits), the `Y` yield field, and the `fence` option. |
| `demo15_conservative.cu` | `sched(conservative)`: the floor-backed mode, what it costs, and the rule that one build runs one mode. |

## Putting it together

| Demo | Shows |
|---|---|
| `demo6_kitchen_sink.cu` | Everything at once: a 256-bit `in_2x128`/`out_2x128` binder ($w.0..$w.7), an alias binder, raw `R42`, scratch `V0`, a pinned span, two blocks. |
| `demo7_else.cu` | The `else { plain CUDA }` reference clause: the file with each block replaced by its else is the kernel's reference, built when a compare asks for it, and `Compare vs ref` (from the header's ref chip) then compares the SASS against your stated semantics. |
| `demo14_fast_div.cu` | Why anyone wants this feature: a four-row divide (`MUFU.RCP` plus one Newton step) that picks its own accuracy point, per block, instead of taking the file's build flag. The `else` clause makes `vs ref` measure the trade on silicon. |
| `demo16_trace.cu` | Why is my block WRONG? Two blocks, one honest and one that adds where its `else` clause multiplies. Press `trace`: both programs run on one GPU with the same inputs, and the diff names the value — `c out of block 1: SASS 9.0 vs else 20.25`, with `r into block 1` equal on both sides. Also shows `__trace__(x, y)`, which a normal build compiles away to nothing. See [INLINE_SASS.md §15](../../docs/INLINE_SASS.md). |
| `demo17_trace_diff.cu` | `__trace_diff__(in(x), out(y)) { ... } else { ... }` — the same comparison with BOTH sides written in CUDA. Nothing is patched, so it needs no assembler and no particular GPU (`__sass__` wants sm_90+). Three blocks: `rsqrtf` vs `1/sqrtf`, `fmaf` vs `a*b + c`, and a control that must come back identical. A normal build ships the first body and drops the else. See [INLINE_SASS.md §16](../../docs/INLINE_SASS.md). |
| `demo18_clk.cu` | `__clk__(cycles, v) { ... }` times its body in plain CUDA: it reads the clock before and after and stores the cycles between, with no SASS to write. One warp times five dependent fused multiply-adds against five fast reciprocals; swap in `__frcp_rn` and compare the SASS the slower chain adds. |

To load one in the editor, open the serve, create a kernel with the
demo's name and paste the file. Or install all eighteen with the installer
described in [INSTALL.md](INSTALL.md).
