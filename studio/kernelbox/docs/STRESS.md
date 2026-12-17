# The stress validator (`kernelbox.stress`)

Validate one cubin against another, bitwise, on the GPU, across an occupancy
and noise matrix. It runs once, after iterating, on a kept candidate, and
fails closed. It is the client side of the opt-in below-contract mode, where a
schedule may skip waits the hardware contract asks for; it validates ANY posture,
not only below-contract ones.

## What it does

For every (shape, input variant) it runs the reference build (repeat runs 2,
its own determinism) and then the candidate build against it, judged bitwise
ON THE DEVICE (`repeat.reference.item`). Any wrong word, any unstable run, any
failed launch, any unproven-noise shortfall, or two GPU uuids inside one call
-> the verdict is FAILED or REFUSED. A clean validation never clears the non-guaranteed
label: the record says `guaranteed: false` when the caller marks the candidate
below contract.

The candidate is compared against a REFERENCE that computes the right answer.
Two ways to get one:

- the `nvidia_mimicry` build of the same source with the below-contract spans
  dropped (the fill pads each chain pair to the contract), then the
  **ultrasafe** transform on top; or
- for an `nvidia_mimicry`/`exact`/ptxas candidate, `ultrasafe(the candidate)`.

## The five shapes

Occupancy is set by dynamic-shared-memory PADDING, never by changing the grid:
padding keeps the grid, inputs and outputs byte-identical across shapes, so one
reference per input judges every shape and nothing in the kernel changes. The
block is fixed (warp-specialized kernels validate only at their own block).

| Shape | What |
|---|---|
| `w1`, `w2`, `w4` | 1, 2, 4 warps per SMSP; pad the smem so exactly that many CTAs fit |
| `max` | no padding, the kernel's natural occupancy; NO noise (GB202 leaves no room at full occupancy) |
| `half_nz` | `floor(max/2)` cell CTAs beside PROVEN co-resident noise |

Identical launches deduplicate (a 1024-thread CTA makes w1=w2=w4=max one
launch). A shape unreachable at the fixed block, or grid-bound, is recorded.
Each shape's CTAs/SM is also MEASURED with an occupancy census (`occ_probe`),
not only modelled; the record carries both and flags a disagreement (the probe
has its own registers, so it over-counts a register-bound cell).

## The ultrasafe reference oracle

`ultrasafe(cubin, kernel)` is a cubin TRANSFORM, not a scheduler posture. For
every instruction it sets stall 15 with the yield encoding legal at stall >= 12
(`{S15 Y}`), waits on all six scoreboards (`0x3F`), clears every `.reuse` bit,
and KEEPS every write/read barrier and every instruction. It applies to any
build (ptxas, nvidia_mimicry, a kbox edit), needs no floor tables, and is gated by
the nvdisasm oracle. Limit: S15 covers a fixed-latency floor up to 15 per row,
so the INPUT must already meet floors above 15 (an nvidia_mimicry or ptxas build
does; a below-contract build does not).

## The record

`{kind, guaranteed, verdict, why, candidate_posture, reference_posture,
launches_per_shape, bound95 (= 3/n), shapes{...},
gpu{uuid,uuids,name,driver,sm_mhz,num_sms,sm_arch,launches_by_uuid,
per_call[{call,kind,uuid,name,sm_mhz,launches}]},
cubin_sha256, reference_sha256, law_digest, pairs, cost{gpu_s,wall_s,calls},
census, fixed_block, when, tool}`. `label(record)` is the one-line summary.
`validate` and `kbox climb validate` also keep it in KernelBox's verdict
store, keyed by the candidate's sha256 (`kerneltools.sassedit` `record_stress`),
where every lookup of those bytes shows it; it never makes them verified.

The **driver version** is `null` today: the server reports no driver field in
the run_cubin `gpu`/`clocks` block. Recording it needs a server that reports it.

## CLI

```
python -m kernelbox.stress validate --candidate C.cubin --kernel F \
    --reference R.cubin [--ref-kernel G] --grid G --block B [--smem S] \
    --args @spec.json [--launches N | --max-trust] [--shapes w1,w2,w4,max] \
    [--posture below_contract] [--reference-posture ...] [--json OUT] \
    [--boundary modal --gpu-type B300]
# exit 0 clean, 1 FAILED, 2 refused / could not run
```

**One GPU per call, not per record.** A shape takes several calls (a
128-launch probe, then calls sized to the 90 s budget), and on Modal every
call gets a fresh single-use container, so two calls may run on two GPUs. That
is allowed because every call is self-contained: each candidate is judged
against a reference run in the SAME call, and the shape's occupancy census
rides in every call, so no verdict compares results from two GPUs. Inside one
call every result must name one uuid (E0517), and every result must name the
arch and SM count the shapes were planned for; anything else refuses.
`gpu.uuid` is the GPU when every call ran on one, else `null`;
`gpu.uuids` is the set and `gpu.per_call` each call's uuid, name and SM clock.
`census.<shape>.per_call` names the GPU of each call's census; the headline is
the first call's, or the call that disagreed. `bound95` pools the launches of
every GPU (it bounds the build on the GPUs it ran on, not on each one);
`gpu.launches_by_uuid` says how they split. `--no-census` drops the occupancy
evidence on every GPU.

```
python -m kernelbox.stress ultrasafe IN.cubin -o OUT.cubin [--kernel K]

python -m kernelbox.stress controls [--json OUT]
# exit 0 only when every positive control FAILS and the negative passes
```

Launches: 2,000 per shape by default; `--max-trust` is 15,000 (final
releases). If n launches come back clean, the 95% bound on the per-launch
failure rate is 3/n.

## Controls

A check is not a check until it catches known-bad builds. The controls
(`kernelbox/stress/controls/`) are rebuilt in the current tree — candidate
with `--mode exact` (the pinned S1 spans ship), reference with the spans
dropped and `--mode nvidia_mimicry`, then ultrasafe:

- **c6k** — STG.E.128 whose data registers are overwritten by MOVs at S1,
  under load (1024-thread CTAs, 16 stores first). Correct at one warp, wrong
  under load: it shows why a one-warp matrix is not enough.
- **c7** — an FADD reads an MMA accumulator at S1 (the D -> ALU read is not
  interlocked).
- **chainf16** — an HMMA.16816.F16 accumulate chain at S1 (F16 accumulate
  needs 23 cycles, not interlocked).
- **chain16** (negative) — the F32 accumulate chain at S1 (interlocked on
  sm_120a): must pass.

## half_nz: why the cell is never padded beside the noise

The proven-noise plan gates each run so every noise CTA is resident before the cell and none leaves
before it ends, and counts the proven launches on the GPU. A noise CTA holds
its SM at the shared-memory carveout the noise launch chose, so a cell that
needs more shared memory (the smem PADDING the quiet shapes use) cannot be
seated beside it until the noise exits. On an RTX PRO 6000,
chain16 padded to 11,904 B beside 2 noise
CTAs/SM left 7 of 7 runs unproven (gate(1) always saw the noise gone, the
noise ran to its 100 ms cap); the same cell unpadded left only run 0
unproven, the known lazy-load run. So half_nz keeps the task's own shared
memory and picks the fewest noise CTAs that cap the cell at about half its
natural occupancy by threads, warps, registers and CTA slots (chain16: 3 noise
+ 6 cell CTAs per SM). A cell whose own dynamic smem needs a larger carveout
than the noise leaves still fails the proof, and the validator fails closed.

## Evidence (an RTX PRO 6000)

Controls (`controls --launches 200`): c6k, c7 and chainf16 FAILED, each caught
on all five shapes (128 of 128 launches wrong; c6k also 127 unstable); chain16
clean on all five. The c6k candidate built through inline SASS alone kept its
STG's read scoreboard and was clean everywhere, which is why the control uses
the `kbox sass control` edit: a control that is not the known-bad build proves
nothing.

chain16 (`sched(nvidia_mimicry+rows)` build vs ultrasafe of its nvidia_mimicry twin,
grid 2256 x 128, iters 256, 4 input variants), cost from the results'
`timings.repeat_s` (GPU) and the calls' wall time:

| Launches per shape | Verdict | GPU s | Wall s | Calls |
|---|---|---|---|---|
| 2,000 | clean, 95% bound 1.5e-3 | 26.8 | 34.7 | 10 |
| 15,000 | clean, 95% bound 2e-4 | 199.3 | 211.3 | 10 |

Per shape at 15,000: w1, w2, w4, max 31.3 GPU s each; half_nz 74.0 GPU s
(16,512 runs for 16,504 proven launches). iters 256, not 2,048: at 2,048 the
full-occupancy launch is ~10 ms and a 15K matrix is ~8x the cost for the same
interlock question. The census matched the model on every shape (1, 2, 4,
12, and 6 cells beside 3 noise CTAs on every SM).
