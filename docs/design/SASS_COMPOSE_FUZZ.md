# The SASS composer's differential fuzzer

The composer (`kerneltools.compose`, [SASS_COMPOSE.md](SASS_COMPOSE.md)) links separately compiled functions into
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
| `u<k>.cu` | a template unit: one to three components with their helpers and `__constant__` data, and a template kernel `fz_t` that calls each from two sites (randomly the never-taken site of SASS_COMPOSE.md section 3, or the fixtures' `MKC_CALL2`). It is built twice: `u<k>.cubin`, which the composer reads, and its twin `u<k>.twin.cubin`, built with the reference's flags and linked alone, which the GPU half runs beside it when a case differs |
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
refuse by name, so these need no scheduler bundle and run where the cpu tier runs.

`python -m kerneltools.compose.fuzz.gpu OUT.jsonl CASE...` runs each composed case through the KernelBox boundary
(`rsi_core.mcp`: the GPU tier's, or `KBOX_MCP_URL` and `KBOX_MCP_TOKEN_FILE`), with `KBOX_MCP_PRIORITY=background`:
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
tells nothing, so the case keeps its outcome. Seed 804 is the first such case: ptxas 13.5's whole-program
compile of its template unit `u0.cu` splits an mbarrier wait loop so that the join reads a predicate only the slow
path writes, so the wait's result comes from the caller's predicate, while the reference's relocatable compile of the
same source is right. The composer now refuses such a read by name (SASS_COMPOSE.md section 3.1), so seed 804 is
refused and never reaches the GPU half.

`python -m kerneltools.compose.fuzz shrink OUT CASE_DIR` shrinks a static finding by dropping choices (warpgroup
3, `others`, the init call, CTAs, records, table entries, units, features, values) while its signature holds.

## The regression set

`studio/kerneltools/tests/compose/test_fuzz.py` keeps a few seeds as ordinary tests. `fuzz_seeds.json` pins each
seed to the digest of the files it renders (`run.digest`) beside its outcome and, for a composed seed, its GPU
outcome (`same`; seed 804, ptxas's miscompile, was `toolchain` until the composer refused it), so a `gen.py` change that renders a kept seed
otherwise goes red in the cpu tier until the seed is composed again and all three are recorded. Rendering, the spec's
loading, the arena's layout, every dispatch entry's record, the loads' coherence, the stores' folding, and the
fuzzer's own machinery (a build of only the rendered units, the shrinker's steps, an nvcc past its time, the GPU
half's verdicts) run in the cpu tier. Composing needs the scheduler bundle, which the cpu tier hides, so each seed's
recorded outcome is checked in the corpus tier, as test_compose.py's links are. The GPU tier (`KG_LIVE=1` and a
named boundary whose GPU runs sm_100a, a B200) runs each composed seed beside its reference through KernelBox,
with a control that must differ. The cpu tier also runs specfuzz's mutants of the composer's own fixtures: any
mutant that raises fails the file, so a new crash is red at once, and each of the 24 that raised until it was
fixed must be refused with a refusal that names its bad value, cubin or symbol (`REFUSED_5576`).

## What it found

The first campaign (2026-11-28, the composer of that day, a B200) composed 300 cases, 150 of each of
rendering versions 1 and 2: 138 composed, 158 were refused by name and 4 did not build (ptxas C7600), with no crash,
timeout or cap hit. The 138 composed kernels matched their references bit for bit, twice each, but those renderings
checked less than that says: they read chained inputs through `__ldg` (the verifier counted 25 of the 138 matches
doing so, a latent flake), and 117 of their 618 composed components ran no call at all (`gen.runs` over each
`case.json`; `r13/s641` ran nothing). Rendering version 3 fixes both (section "A case"). A compose that composed
took 9.98 s at least, 13.12 s at the median, 18.61 s at p90 and 25.23 s at most; a refused one 5.36, 7.42, 10.37
and 18.35 s, since a refusal stops early. The largest process of a compose held 1,540 MB and its cgroup grew by
1,708 MB at most, against the 2 GiB cap of each case's slot. specfuzz ran 1,950 mutants. It filed these against the composer:

| issue | what |
|---|---|
| | with the scheduler bundle absent, `build` and `check` end in an `OSError` traceback |
| | a `build` whose checks refuse leaves the unverified cubin and its manifest at `OUT` |
| | a program whose own register pair lands on R8:R9 fails its schedule check, since its return to the shell rewrites R8 |
| | a shared or stack offset of 0 generates rows the assembler refuses (`[UR4+0x0]`, `[R1+0x0]`) |
| | a bad cubin path, cubin, symbol or placeholder raises instead of a named refusal (specfuzz); fixed, each now refused by name |
| | a call to code no symbol names is refused: ptxas may copy a static helper once per call site and name only the first copy (56 of the 300 cases, the largest refusal class) |
| | ptxas 13.5 miscompiles an mbarrier wait of seed 804's template unit, which the composer copied exactly, accepting the predicate read before any write that the miscompile leaves; it now refuses a read that both a try-wait's write and the function's entry value may reach (SASS_COMPOSE.md section 3.1) |

Two refusal classes take most of the coverage the composer gives up on contract-keeping input, so a campaign's
numbers should be read with them: the unnamed call above, and "may read ... before writing them, and every call of
it in its template comes after its kernel ... may have set some of them" (56 cases: 34 in templates of the older
`MKC_CALL2` form, whose functions must read nothing their setup writes, so a random component often breaks it, and
22 in templates of the never-taken-site form, whose cause nobody has read yet).

The second campaign (2026-11-28, rendering version 3, the same composer, a B200 through KernelBox) composed seeds
650-749: 43 composed, 53 were refused by name and 4 did not build (ptxas C7600), with no crash, timeout or cap hit,
and nothing new in either round. All 43 composed kernels matched their references bit for bit, each run twice, and
every one of the 691 regions their calls write changed, so every component ran. A compose that composed took
10.82 s at least, 14.60 s at the median, 18.86 s at p90 and 20.87 s at most; a refused one 5.81, 8.57, 10.83 and
13.74 s. The largest process held 1,563 MB and the cgroup grew by 1,741 MB at most. The unnamed call took 21
of the 100 cases, and the live-in class 17.

The third campaign (2026-11-28, rendering version 4, a later composer of that day, a B200 through
KernelBox) composed seeds 750-999: 110 composed, 134 were refused by name and 6 did not build (ptxas C7600), with no
crash, timeout or cap hit. 109 composed kernels matched their references bit for bit, and seed 804 differed, which
the GPU half of that version blamed on the composer. It is ptxas's, and version 5
calls it `toolchain`. A compose that composed took 9.72 s at least, 12.28 s at the median, 13.93 s at p90 and 59.34 s
at most (seed 750, the campaign's first compose, which took 10.82 s at version 5); a refused one 4.86, 6.71, 8.13
and 14.24 s. The largest process held 1,514 MB and the cgroup grew by 2,029 MB at most (seed 750 again), close to
the slot's 2 GiB cap. The unnamed call took 55 of the 250 cases, and the live-in class 50.

The fourth campaign (2026-11-28, rendering version 5, the same composer, a B200 through KernelBox) composed the same
seeds again, and every seed's compose outcome was the one it had at version 4: 110 composed, 134 refused by name
and 6 invalid (ptxas C7600), with no crash, timeout or cap hit, and the same two refusal classes (55 and 50 cases).
109 composed kernels matched their references bit for bit, each run twice, with every region their calls write
changed, and seed 804 was `toolchain`: its unit `u0.cu`'s two builds disagreed on its arena and its other two units'
agreed. Its shrunk case (two components, one mbarrier feature) was `toolchain` too, so no `differs` is left that is
not ptxas's. A wrong `__stcg` value made in the reference now differs from the composed kernel, for seed 718's only
store and for the first of two in one component of seed 945 (seed 699, whose component has two too, is refused at
version 5). A compose that composed took 10.07 s at least, 11.71 s at the median, 13.53 s at p90 and 16.37 s at
most; a refused one 5.06, 6.72, 7.77 and 12.69 s. A case's builds took 2.1 s at the median and 4.3 s at most, the
template units' twins included (1.5 and 5.8 s at version 4). The largest process held 1,554 MB and the cgroup grew
by 1,695 MB at most.

The fifth campaign (2026-11-28, rendering version 5, a composer whose programs take the
scheduler's least stalls, hold their base and selector and search in bursts, against the composer before it, a B200 through KernelBox) composed seeds 750-849 with both: every seed's outcome and signature were equal (44
composed, 54 refused by name, 2 invalid), and the new composer's 44 composed kernels matched their references bit
for bit, each run twice, but seed 804, `toolchain` as before. Composed again by a composer that settles the
stalls after the decoder's last work, each of the 44 kept its text and constant banks byte for byte, and its compose
peaked at 1,640 MB at most.

It also found its own bugs, which a fuzzer must rule out before it blames the composer: CTAs that shared one
init call's output slots raced, which the reference's timing hid and the composed kernel's did not (each CTA now
has its own init params, and each composed kernel runs twice); switches with a constant per case, which ptxas
turned into selects, so no case held a jump table until rendering version 2; and, found by its verification,
non-coherent loads of bytes written in the same launch and dispatch entries no record called, until version 3;
and a `__stcg` whose word the component's last store wrote over, so a reference
storing another value there still judged its composed kernel same (s718 on the B200), until version 4. Version 4
still had five more, fixed in version 5 and in the fuzzer's code: a component's second `__stcg`
still hid a wrong first one, and a caller's words wrote over its callee's (s229, s699); thread 0 rewrote the first
record's header while a slow warp's init call could still read it, so that init ran with the record's params; the
shrinker took a reduction equal to its case forever; a reused case directory linked a stale unit into the reference,
so a valid case was invalid; and one aggregate xfail for hid any new crash of specfuzz's mutants.
