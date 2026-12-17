# The SASS composer's differential fuzzer

The composer (`kerneltools.compose`) links separately compiled functions into
one kernel and checks each link with a named refusal. Its tests are hand-written cases, so nothing hunted for the
inputs that break it. The fuzzer (`kerneltools.compose.fuzz`) does: it writes random synthetic components inside
the composer's function contract, composes them under random programs, and runs every composed kernel on a GPU
beside a reference that nvcc and ptxas built from the same source. The reference is never a reimplementation of
ours, so any difference in what the two kernels leave in memory is the composer's, unless ptxas disagrees with
itself on the same source (the outcome `toolchain`).

## A case

`gen.choose(seed)` draws every choice of a case into a plain dict (`case.json`), and `gen.render(choices)` writes
its files. `gen.VERSION` names the rendering, and each result row carries it, since one seed renders other files
under another version. Version 4 folded a call's last word into what its slot held, so the value a `__stcg` stored
there reached the arena; version 5, described here, folds every store of a slot word, makes the CTA meet after the
init call, and gives each warpgroup-3 warp its own init params for the template kernels (gen.py's `VERSION` lists
them all). Each feature carries its own seed, so the shrinker can drop one and render again with the others' code
unchanged.

| file | what it is |
|---|---|
| `shell.cu` | the kernel `fz_main`: 512 threads, warpgroups 0-2 at a random cap (136 to 160 registers) and warpgroup 3 at the rest of the register file, the shared header written at random offsets, then each kind of warp calls its placeholder |
| `runtime.cu` | `fz_pre` and `fz_post` (the CTA's queue of records, the glue barrier 15) and `fz_wpre` (each warpgroup-3 warp's own queue) |
| `u<k>.cu` | a template unit: one to three components with their helpers and `__constant__` data, and a template kernel `fz_t` that calls each from two sites (randomly a never-taken call site, or the fixtures' `MKC_CALL2`). It is built twice: `u<k>.cubin`, which the composer reads, and its twin `u<k>.twin.cubin`, built with the reference's flags and linked alone, which the GPU half runs beside it when a case differs |
| `spec.json` | program `main`: an optional call of an init component followed by post, so the CTA meets before the first record moves the header, then a loop of pre, exit_if, a dispatch on the record's selector (one to six entries, random selector values, an optional `others`) and post; program `wg3`: nothing, or a loop of `fz_wpre`, a per_warp exit_if and a per_warp dispatch |
| `ref_main.cu`, `ref_u<k>.cu` | the kernel `fz_ref`: the same entry, and the same programs written in CUDA over the same functions, each unit its own relocatable translation unit (`-rdc=true -maxrregcount=128`) linked by nvlink into `ref.cubin`. One whole-program build of every unit took ptxas over 120 s and 3.5 GB, or failed (C7600), on most cases |
| `arena.bin`, `launch.json` | the seeded bytes both kernels start from (the plan's records and queues, each record's params, input and output regions, and the init params of each CTA and of each warpgroup-3 warp, the latter read only by a template kernel), the grid (one to three CTAs), the regions a difference is reported in, and each template unit's two cubins (`templates`) |

A component's body is random features: integer and float math (float only through the explicitly rounded intrinsics,
so no contraction can differ between two compiles), MUFU and IEEE division, selects, divergent branches and loops
(BSSY/BSYNC), uniform branches and loops (uniform registers), switches with a different body per case (jump tables
in `c[0x2]`, `BRX`), `__constant__` reads (`c[0x3]`), shuffles, votes, `match`, `redux`, a shuffle under a partial
mask, shared memory behind named barriers (`bar.sync`, `bar.arrive` producers), shared atomics, an mbarrier round
trip, a warp's own shared memory behind `__syncwarp`, local arrays (dynamic indexing), a local array passed to a
helper by pointer (the local window), calls of helpers with arguments and results, nested, register pressure up to
spills, and global loads (`__ldcg`, `__ldg`, 128-bit) and stores (`__stcg`) of the arena. Each component writes
every value it computed to its own slots, and every store of a slot word folds what the word already holds (it
writes `word * MIX + value`, and `MIX` is odd, so the new word is a bijection of the old one). So each value stored
there reaches the arena, every `__stcg` and a callee's words under its caller's alike, and nothing either got
wrong can hide. Everything is deterministic: a component
reads only seeded bytes or what its own CTA or warp wrote before it, writes shared memory before reading it, and
reaches a barrier on every thread of its call or none. A record's input may be an earlier record's output, written
in the same launch, so the input is read only through coherent loads: what a non-coherent `__ldg`
(`LDG.E.CONSTANT`) returns of bytes the kernel wrote is undefined, so `__ldg` reads only the record's params, which
no kernel writes. Every dispatch entry (each selector of both tables, `others`, `init`) has a record that calls it,
put first in a queue when the random records missed it (`gen.runs` follows the programs), so every component of a
case runs on the GPU.

## The outcomes

`python -m kerneltools.compose.fuzz round OUT LO HI` renders, builds (nvcc 13.5, `-arch=sm_100a -O3 -lineinfo`)
and composes seeds `[LO, HI)`, one line each in `OUT/results.jsonl` with the compose's time and peak memory. The
compose either writes a verified cubin (`composed`) or refuses by name (`refused`, grouped by the refusal's words
without its particulars). Anything else is a finding: a traceback (`crash`), a compose past 300 s (`timeout`),
or one the 2 GiB cap killed (`cap`). A case nvcc cannot build, or builds only past 600 s, is the generator's bug
(`invalid`). A compose or an nvcc past its time is killed with its whole process group, so no ptxas or nvdisasm
outlives it, and each case's directory keeps its result line (`result.json`). About one case
in ten carries a deliberate contract breaker (a launch read, an `EXIT`, static shared memory), which the composer
must refuse by name, or a one-site template, which it must refuse or compose right: a function that takes nothing
from its template and bakes no return address composes from one site (two such cases did, and matched their
references on the GPU).

`python -m kerneltools.compose.fuzz.specfuzz OUT CASE...` mutates cases instead: a spec value turned into another
type or an out-of-range number, a key dropped or added, a cubin path aimed at a missing file, a directory, an empty,
truncated or bit-flipped copy, a host ELF or a cubin with other kernels, a symbol that names nothing, the kernel or
a helper. The composer's stages before any register reading (`spec.load`, `Source`, `Source.tree`) must pass or
refuse by name, so these need no scheduler bundle and run on any machine.

`python -m kerneltools.compose.fuzz.gpu OUT.jsonl CASE...` runs each composed case through the KernelBox boundary
(`rsi_core.mcp`, with `KBOX_MCP_URL` and `KBOX_MCP_TOKEN_FILE`), with `KBOX_MCP_PRIORITY=background`:
the reference and the composed kernel are two items of one `run_cubin_batch` call, each run twice from the seeded
arena, eight cases a call. It refuses a case whose `result.json` does not say it composed, since a refused build may
leave an unverified cubin behind. A reference that fails, differs from itself, or leaves a region one of its
calls writes (`launch.json` `runs`) as seeded makes the case `invalid`, since a component then never ran and its
`same` would check nothing. A composed kernel that differs from itself is `unstable`, which someone must read: a race
of the case's that the reference's timing hid is the generator's bug, any other the composer's. A composed kernel
that differs from its reference (`differs`, with the first differing words of each region) or whose run fails
(`failed`, in KernelBox's words: a trap, or a kernel still running after 5 s) is a finding: the composer verified a
kernel that is wrong. KernelBox replaces a worker whose context a trap or a timeout broke, so the next item runs.

Before a case that differs, failed or is unstable blames the composer, the GPU half asks whether ptxas agrees with
itself: it runs each template unit's kernel `fz_t` from both of the unit's builds on the case's arena, each twice.
When a unit's builds disagree (both ran stable and left other bytes, or only one of them ran), the case is
`toolchain`: ptxas compiled one source into two kernels that disagree, and the composer, which copies the
whole-program build's functions exactly, cannot be blamed for the difference. The row keeps the composed kernel's own
outcome (`composed_outcome`), its diff, and each unit's verdict (`templates`), and someone must still read it, since
a composer bug could sit beside the miscompile. A unit whose builds both fail, or one of which differs from itself,
tells nothing, so the case keeps its outcome. Seed 804 was the first such case: ptxas's whole-program compile of its template unit `u0.cu` split an mbarrier
wait loop so that the join read a predicate only the slow path writes, while the reference's relocatable compile of
the same source was right. The composer now refuses such a read by name, so seed 804 is refused and never reaches
the GPU half.

`python -m kerneltools.compose.fuzz shrink OUT CASE_DIR` shrinks a static finding by dropping choices (warpgroup
3, `others`, the init call, CTAs, records, table entries, units, features, values) while its signature holds.

## The regression set

`extra-tests/kerneltools/test_compose_fuzz.py` keeps a few seeds as ordinary tests. `fuzz_seeds.json` beside it pins
each seed to the digest of the files it renders (`run.digest`), its compose outcome and, for a composed seed, its
GPU outcome (`same`), so a `gen.py` change that renders a kept seed otherwise fails until the seed is composed again
and all three are recorded. Rendering, the spec's loading, the arena's layout and the fuzzer's own machinery run
without a GPU or a compiler. Composing needs nvcc 13.5, the toolchain and the scheduler bundle, and the GPU half
needs a KernelBox boundary whose GPU runs sm_100a (a B200). The same file also runs specfuzz's mutants of the
composer's own fixtures, and any mutant that raises instead of a named refusal fails it.

## What it found

Five campaigns in late 2026 composed several hundred seeds on a B200. Every composed kernel matched its reference
bit for bit, twice each, except seed 804, which was ptxas's miscompile described above. A compose took about 10 to
25 s and its largest process held about 1.5 GB. The fuzzer found these composer bugs, all since fixed or refused by
name: missing scheduler data ended in a traceback instead of a refusal; a refused build left its unverified cubin
behind; a program whose register pair landed on R8:R9 failed its schedule check; a shared or stack offset of 0
produced rows the assembler refused; a bad cubin path, cubin, symbol or placeholder raised instead of a named
refusal; and the mbarrier miscompile above. Two refusal classes take most of the coverage the composer gives up on
inputs that keep the contract: a call to code no symbol names (ptxas may copy a static helper once per call site and
name only the first copy), and a function that may read registers its template's setup writes.
