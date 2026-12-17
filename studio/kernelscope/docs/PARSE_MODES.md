# Parse modes: how the splitter reads a `.cu` file, and what each mode can see

The splitter (`studio/kernelscope/src/lineinfo_split/splitter.py`) needs an AST. libclang gives
it one in two ways. This page says what each way sees, where they still
differ, and which safety nets sit under both. The SASS-identity gate
(`extra-tests/kernelscope/test_ci_verify_llmc.py`, and `cli verify` for one file) is the judge of
every claim here. The statement counts below were measured with clang 21 on the 55 llm.c kernels
that `studio/kernelscope/scripts/ci_expect_llmc.txt` pins.

## The two modes

| | `cuda` (real headers) | `shim` (no toolkit headers) |
|---|---|---|
| Needs | a system libclang whose MAJOR version matches its clang resource dir, plus a CUDA toolkit | only the `clang` Python bindings and one libclang (the pip wheel is enough) |
| Front end | `-x cuda --cuda-device-only`, clang's `__clang_cuda_runtime_wrapper.h` over the real toolkit headers | `-x cuda --cuda-device-only -nocudainc`, one force-included stand-in header (`cuda_shim.py`) |
| Target | nvptx64, device pass | nvptx64, device pass |
| Who uses it | a serve whose host has a matching libclang; `auto` picks it when available | CI runners; hosts with no matching system clang; `LINEINFO_SPLIT_PARSE_MODE=shim` |
| llm.c gate, sm_89 | 55/55 identical, both stages | 55/55 identical, both stages |
| llm.c targets | 4265 statements: 2036 split, 2229 tracked, 0 skipped | 4269 statements: 2022 split, 2247 tracked, 0 skipped |

`clang_setup.resolve_parse_mode` picks the mode. `SplitResult.parse_mode`
records it. Every artifact carries it as `parse_mode`.

The two parses now produce the SAME split on llm.c, with one cosmetic
exception: a call declared in clang's own `__clang_cuda_*` headers (`expf`,
`fmaxf`, `__shfl_down_sync`) hoists into an `auto` temp in cuda mode and a
spelled-type temp in shim mode. That is deliberate: clang's compat headers
knowingly mis-declare some return types (`clock()` as `int`), so a spelled
type from them could lie. `auto` lets nvcc deduce
against the real declaration.

## What the shim stands in for

The shim header (`cuda_shim._SHIM_HEADER`) gives clang the STRUCTURE of device
code. Result types matter: a hoisted temp is declared with the type clang
deduces here, then nvcc compiles it against the real headers. A wrong type is
a semantic change and the SASS gate catches it — but only after the damage
(the file falls back to salvage). So the shim copies the real header where the
type is not obvious:

* **Execution-space qualifiers** expand to `annotate` attributes
  (`__lis_global__`, `__lis_cuda__`) or nothing. Object-like macros keep
  source offsets intact, and every function stays a HOST function for clang,
  so no host/device call checking gets in the way. (Real `device`/`host`
  attributes would make kernels "known emitted" and turn every glibc math
  call into a wrong-side error.)
* **Standard headers** the real `cuda_runtime.h` drags in: `stddef.h`,
  `stdint.h`, `string.h`, `stdio.h`, `stdlib.h`, `math.h`, `assert.h`,
  `float.h`, `limits.h`. llm.c uses `sqrtf`, `fmaxf`, `INFINITY`, `M_PI`,
  `memcpy`, `uintptr_t` without including anything, and without these each
  such statement would be an "undeclared identifier" and stay unsplit.
* **`min`/`max`**: the EXACT overload set of `crt/math_functions.h`.
  `min(int, unsigned)` returns `unsigned int` there. The old generic template
  returned `int`, which mis-typed one temp in `softmax_forward_kernel7` and
  produced the long-lived "toolkit selection difference" on the llm.c gate.
  It was never the toolkit.
* **cooperative_groups**: `thread_block`, `thread_block_tile<N>`,
  `coalesced_group`, `grid_group`, `tiled_partition`, `reduce`, scans,
  `plus/less/greater/bit_*`. `thread_rank()`/`size()`/`meta_group_*()` are
  `unsigned int` on blocks and tiles and `unsigned long long` on the grid, as
  in the real header; `reduce` returns `decltype(op(v, v))`.
* **half / bfloat16** arithmetic and comparison operators, `__hmul2` family,
  conversions; **atomics** as two-type templates (`atomicAdd(unsigned*, 1)`);
  `__syncwarp(unsigned = 0xffffffffu)`; `__align__(n)`;
  `__cvta_generic_to_shared` and friends; the `__ld*/__st*` cache-hint
  families.
* **`__syncthreads` is NOT declared** under the CUDA-language parse: clang
  makes it a target builtin there, and a user declaration turns every call
  into "no matching function" (host to device).

Stand-in headers: every name in `cuda_shim._STUB_HEADERS`
(`cuda_runtime.h`, `cooperative_groups/*.h`, `cub/cub.cuh`, `cublas_v2.h`,
…) resolves to the shim. cub and thrust have NO model in the shim: a cub
statement parses with an error and is tracked verbatim (statement-level
lineinfo only).

The shim directory is keyed by the header's content hash and the effective
uid (`$TMPDIR/lineinfo_split_shim_<fingerprint>-<euid>/`). Two package
versions on one host used to rewrite ONE fixed path back and forth, and each
parse saw whichever header landed last. Separate directories end that. The
directory is private (mode 0700, owned by the effective uid, not a symlink,
in a parent no other user can rename it out of), and
`core/rsi_core/private_tmp.py` refuses one that is not, because another local
user could otherwise plant headers there. It is checked again on
every use, so one a temp cleaner removed is written again, and a stand-in
another user made in its place is refused.

## Inline PTX

An `asm` statement is a split target in both modes (`_make_asm`). Rules:

* INPUT operands with register constraints (`"f"`, `"r"`, `"l"`, `"h"`,
  `"d"`, `"c"`) whose expression is a non-trivial scalar hoist into temps;
  the operand becomes `"f"(t12)`. Same left-to-right barrier rules as a call.
* Outputs (`"=f"`, `"+f"`), immediates (`"n"`), memory operands and clobbers
  stay verbatim. The asm string is never touched.
* Unknown operand shapes → the whole statement is tracked verbatim.

The shim parses as CUDA for the device (nvptx64), which is what makes this work in shim mode:
a host-C++ parse would validate asm constraints against x86 and reject `"=f"` outright.

## Safety nets under both modes

* **Missing `#include` → empty stand-in, re-parse**
  (`clang_setup.parse_with_missing_header_stand_ins`). A missing header is a
  FATAL diagnostic: clang keeps building the TU but suppresses every later
  diagnostic and degrades what follows. Measured: `omp.h` not found under
  the real-headers parse cost `matmul_backward_bias.cu` 26 split statements
  and left ONE note. Now the parser collects the `'X' file not found` names,
  writes empty stand-ins into a per-parse directory appended as the LAST
  `-I`, and re-parses (up to four rounds). The notes name every stand-in.
  Names with `..` or an absolute path are left alone.
* **Unknown GPU arch → nearest known arch + explicit `__CUDA_ARCH__`**
  (`clang_setup.gpu_arch_args`). clang 21 does not know `sm_103` or `sm_121`.
  An unknown `--cuda-gpu-arch` is an error the driver silently recovers from
  by running the HOST job, which gives no device AST at all. So both modes probe which archs the loaded libclang accepts and
  fall back to the nearest lower one with `-D__CUDA_ARCH__=<requested>`.
* **Parse error inside a statement → tracked verbatim, never dropped.** The
  statement gets a statement-level `Part` and a note that names the
  diagnostic (`line 18: statement left unsplit — parse error inside it (...)
  ; tracked verbatim (statement-level lineinfo only)`). Its SASS keeps a
  source anchor (see "the line map" below).
* **Kernel launches** (`k<<<g, b>>>(...)`) are host statements. Their
  diagnostics are counted separately and never gate a neighbour.
* **The SASS-identity gate** decides in the end. `split_verified` salvages a
  divergent file statement by statement; the llm.c gate pins the
  55-kernel inventory and a fingerprinted allowlist (`KNOWN_DIVERGENT`, which is
  empty).

## Real-headers (cuda) mode: CUDA 13 compatibility

`clang_setup._toolkit_compat_args` patches the gaps between clang's CUDA
wrapper and a CUDA 13 toolkit. Each fix is conditional on the toolkit
needing it:

* `-I <cuda>/include/cccl` — CUDA 13 moved libcu++/CCCL there.
* an empty `texture_fetch_functions.h` — CUDA 13 removed texture references;
  clang's wrapper still includes the header. Without it the parse hit a
  missing-include FATAL and cooperative_groups came back typed `int`.
* `-D_NV_RSQRT_SPECIFIER=` — a host inline's exception spec.
* `-include lis_sm32_missing.h` — clang's wrapper blocks
  `sm_32_intrinsics.h` and re-declares only some of its cache-hint
  loads/stores (clang 21: `__ldcg/__ldcs/__ldcv/__stwt`). The missing ones
  (`__ldca/__ldlu/__stcg/__stcs/__stwb`) are declared from the toolkit's own
  signatures, generated by diffing the two headers by NAME. llm.c writes
  every streaming store with `__stcs`; each was a "no matching function"
  that left its whole statement unsplit.

## The line map: statement-level lineinfo for everything

Every `SplitResult` and `TreeFile` carries `line_map`: for each physical line
of the split source, the original line it came from (`None` = verbatim
mirror). `pipeline.build_artifact` stamps every SASS row of a project file
with `src_line` (and `split_line` when they differ) and cross-checks the
part-less rows against the ORIGINAL compile's lineinfo
(`crosscheck_line_map`; the artifact note says "all agree" or names the
first disagreement). The web UI anchors a row with no sub-expression `Part`
to its original statement through this map, so an unsplit statement —
a parse-error statement, a tracked-only class-typed cg statement, a
`__syncthreads()` — shows its SASS rows on hover instead of nothing.

The line-level join works in both directions on EVERY anchored line, a line
that also holds a Part included. A multi-line statement the splitter keeps
verbatim (an `asm(...)`, a lambda) has one Part that covers all of its
lines, and `-lineinfo` reports SASS on the inner lines. Those rows are
part-less and anchored by `src_line`. In the web UI a Part wins only when it
starts on the hovered line; a Part that starts on another line is the
enclosing statement and does not own the rows on this line, so the line
key wins (app_source.js `srcTargetAt`). Hover or click a SASS row: the source line
lights and the editor scrolls to it. Hover or click the source line: its
rows light, and a windowed SASS pane paints and scrolls to the first one.
Rows inside a `__sass__` block follow the same rule.

## Running the checks

From the repository root, with the repository's venv:

```bash
# the llm.c gate in each mode (needs nvcc)
LINEINFO_SPLIT_PARSE_MODE=shim python -m pytest extra-tests/kernelscope/test_ci_verify_llmc.py
LINEINFO_SPLIT_PARSE_MODE=cuda python -m pytest extra-tests/kernelscope/test_ci_verify_llmc.py
# the quality meter in one mode (SPLITTER_QUALITY.md)
studio/kernelscope/scripts/splitq.py --parse-mode shim --json q.json studio/kernelscope/examples/llmc/dev_cuda/*.cu
```
