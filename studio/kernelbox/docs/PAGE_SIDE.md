# Page sides: the L2 side of any address, without changing allocation

On a GPU with two L2 sides every address belongs to one side, and an SM
reaches the far side measurably later than its own. `page_side` and
`side_hash` tell a kernel which side holds any byte of a buffer, measured on
the buffer it really uses. Nothing about how kernelbox allocates changes.

The model is cuda-side-boost's (the cuda-side-boost project,
`sideaware_alloc.cu`, `sideaware_kernel.cuh`): the side of an address is the
side of its 2 MiB physical page's first byte, flipped by the XOR parity of
some in-page address bits. cuda-side-boost remaps pages so that bit 21 of the
virtual address says the side. Here the kernel gets a table instead:

```cuda
// t: page_side of w (u8), h: side_hash (u32)
size_t page = ((size_t)addr - ((size_t)w & ~((size_t)(2 << 20) - 1))) >> 21;
int side = t[page] ^ (__popc((unsigned)(size_t)addr & h) & 1);
```

Owner: `kernelbox/pageside.py` (probe and classifiers),
`kernelbox/_page_side_run.py` (the run_cubin@1 and ncu_profile@1 seeds).
The MCP contract is `kbox_help('page_side')`, whose text lives in
[page_side.md](../python/kernelbox/mcp/help/page_side.md).

## The contract

`run_cubin@1`, on an output:

- `seed: {"fill": "page_side", "buffer": {"output": j}}` (or `{"input": j}`),
  spec `uint8;n=L`. `L = (bytes + 4 MiB - 2) // 2 MiB` (`pageside.table_len`):
  the most 2 MiB pages the target's bytes can touch at any alignment, because
  the length is fixed before the allocator picks the base. Byte `p` is the
  side (0 or 1) of page `p`, counted from `w_base & ~(2 MiB - 1)`. Bytes past
  the pages the buffer really spans are `0xFF`, which no side has. Any other
  `n` is refused.
- `seed: {"fill": "side_hash"}`, spec `uint32;n=1`: the mask of in-page
  address bits (4..20) whose XOR parity flips the side. One value per chip.

Both tables are read-only inputs. At the first result readback, `run_cubin@1`
checks every byte against the table measured for that allocation, even with
`return.mode = "none"`. A change fails the item before a repeat or benchmark
can restore the seed. The error names the table and its output index. The
measurement stays in `page_side` with `failed_after_measure: true`.

`ncu_profile@1` takes the same two forms on `buffers[i].seed`, the target by
name, with dwords derived (`ceil(L / 4)`, tail `0xFF`; side_hash 1 dword).

Every result carries a `page_side` block: `uuid`, `side_hash`,
`known_side_hash`, `chip_record`, `side_labels`, `calibration`, `num_sms`,
`sm_side` (each smid's side, relative labels unless calibrated), `margins`
(near and far cycles, the floors), `probe`, `timings`, and per table `buffers`
rows (`target`, `target_bytes`, `pages`, `table_len`, `base_in_page`,
`side0_pages`, `side1_pages`, `sha256`). `seeds[i].source` says `page_side`
or `side_hash`. A client refuses a result without the block.

## When it is measured

Pages belong to physical memory, so a table describes one allocation. The
evaluator measures after the session has allocated the buffers and before
anything launches: warm-up, benchmark, repeat and profile launches all come
later. The measured bytes become the table output's seed, so every reset to
the seeded state restores exactly them. The probe runs in the parent process,
which owns the buffers; the worker maps the same physical pages at the same
2 MiB phase, so page indices agree. Under NCU only the worker is profiled,
so the probe never appears in a profile.

## How it is measured

Every access is an `atom.add 0`: the L2 slice that owns the address executes
it, it returns the word, and it never changes it. The timed measurement is 32
dependent atomics after two untimed ones (the second cannot issue until the
first, possibly a DRAM miss, has returned, so the start clock never covers a
miss).

1. `ps_hash`: one block per SM, one SM at a time (a ticket queue; concurrent
   probes measure contention, not distance), times offset 0 and each offset
   `1 << 4 .. 1 << 20` of one 2 MiB scratch page (`cuMemCreate`, one physical
   page). Each SM's 18 latencies split at their largest gap into a near and a
   far group; the bits whose group differs from offset 0's are the mask.
   Every SM must find the same mask. SM 0's group defines label 0.
2. `ps_pages`: each SM first and last times 18 references in the scratch
   page (split by the parity of `offset & mask`, so under the same load as
   the probes), then takes probe addresses off a work queue. Per page: its
   first in-buffer word, the word with a mask bit flipped and with a non-mask
   bit flipped (rotating over pages, when they fit in the buffer); when no
   flipped word fits but the page's part of the buffer holds both parities of
   `addr & mask`, the first word of the other parity. Two passes:
   the first on the even smids, the second on the odd ones with the queue
   reversed, so two different SMs judge every address.
3. A probe at `x = (lat - near) / (far - near)` is near at `x <= 0.35`, far
   at `x >= 0.65`, unjudged between. Each address needs confident judgements
   from two different SMs, all agreeing (up to two extra passes for unjudged
   ones), and every
   probe of a page must give the same page byte under the mask: the check that
   the mask holds on this buffer's memory.

The hash is recorded per chip, keyed by the GPU UUID (never the product
name): in the process, and on disk under `KBOX_SIDE_HASH_CACHE`. A warm
process reuses it and measures only the pages. A new measurement that differs
from the record refuses and drops the record.

- `KBOX_SIDE_HASH_CACHE=<dir>` — where the per-chip side-hash record lives
  (default `~/.cache/kernelbox/side_hash`; `0`, `off` or empty keeps it in the
  process only). A cross-check, never a reason to fail a run.

## Labels

On a B200 or B300 whose driver has the locality API (CUDA 13.4 and later), the evaluator
makes a side0 and a side1 calibration buffer of 16 MiB each in its own process
on the two locality domains (`kernelbox.locality.alloc`, which reads each
chunk's domain back from the driver), and requires every probe of each to read
one relative side, opposite between the two. The labels then match
`place: side0/side1` and the `sm_side` map: `side_labels: "absolute"`.
Elsewhere side 0 is the side SM 0 sits on (`"relative"`): on a GPU with one
locality domain, an H100 included (`one_side`), and on a driver without the
13.4 API (`no_locality_api`). `calibration_note` says which.

The calibration path has no silicon test yet; its unit tests run on a
simulated GPU. Memory placed on one locality domain sits wholly on one side, so
a page_side table of a placed buffer refuses ("does not follow the chip's
hash"): every byte of it is the placement's side.

## Refusals

Never a guess. The item fails before its first launch, and the error envelope
carries `page_side.refused`:

- an arch without two L2 sides (`rsi_core.arches.L2_SIDE_ARCHES`: sm_90a,
  sm_100a and sm_103a); the MCP server refuses it before dispatch;
- a plan or warm step that does not say `clear_outputs: false` (or says
  `poison_clear`): a `when` decides at run time which step launches first,
  and a clear on it would zero the table after it was written. The default
  clear now keeps a seeded output, the table too (`kbox_help('plan')`), but
  the refusal still asks every step to say false, so no step can clear;
- a seed key other than `fill`/`buffer`; a target out of range or itself a
  table; a table that is not uint8 (page_side) or uint32 n=1 (side_hash); a
  page_side length other than `L`;
- an SM the hash probe never reached; an overall near/far margin under 15% or
  one SM's gap under 5% (the `sm_side` map's own floors: below them a group
  boundary is a noise boundary); SMs that disagree on the mask; a zero mask;
- a mask other than the known one for the board (`KNOWN_SIDE_HASHES`, matched
  on the driver's exact device name and, where one name covers two memory
  configurations, the HBM size), naming both; a mask other than the chip's
  record, naming both;
- a page holding fewer than 4 aligned bytes of the buffer (a 1-3 byte
  target, or a 1-3 byte tail past a page boundary): no 32-bit atomic can probe
  it inside the buffer;
- an address without confident judgements from two SMs after four passes;
  confident judgements that disagree; a page whose probes disagree under the
  mask;
- a probe whose device (the UUID
  of its CUDA context's device) is not the device the run reports (torch's
  device 0), checked before the probe and again on the result.

## Measured on silicon

The probe was run on B200, B300 and H100 80GB HBM3 boards, both as a plain
`run_cubin@1` payload through the MCP boundary
(`tools/page_side_check.py probe`, built by `pageside.build_probe_payload`)
and through the evaluator's own seed path (`page_side_check.py verify` and
`same`). These are the results that shaped the rules above.

- B200 and B300 share GB200's mask, `0x1EF000` (bits 12-16 and 18-20), and
  H100 80GB HBM3 measured `0xB3000`. Every page of every run followed the
  mask on all 17 single-bit flips. The hash costs 0.04-0.34 s once per
  process, and a 2 GiB buffer's 1024 pages take 15-35 ms to judge.
- Near and far probes sit around 310 and 720 cycles per atomic on B200 and
  B300, and around 300 and 510 on H100. The worst near probes reached
  x = 0.30 and the first far ones 0.744 on H100, so the 0.35 and 0.65
  judgement bounds keep a 0.05 margin to the H100 tails. H100 sometimes
  needs a third pass for a few probes inside the unjudged band.
- The RTX PRO 6000 (sm_120a) shows a 10% latency spread but no clean two-way
  split, so its arch is not in `L2_SIDE_ARCHES` and the evaluator refuses it
  before probing.
- A fresh process gets the same physical pages in the same order, so the same
  buffer size gives a byte-identical table across containers. Two items that
  share one arena page in a grouped session also measure identical tables.
- Verification kernels that time atomics to a side-0 and a side-1 address
  chosen from the table found their own SM's side equal to the probe's
  `sm_side` map on every SM (148 on B200 and B300, 132 on H100).
- A dependent L2 load chase is about 24% slower far than near on B200 and
  B300 and about 11% on H100. Reading DRAM only from the near side was
  13-38% faster than only from the far side on Blackwell in six of seven runs,
  but neither side-selected mode reached the plain half-and-half rate, which
  picking one chunk of each pair by side costs 5-15%.
- Under NCU only the profiled worker's kernel appears; the probe kernels run
  in the unprofiled parent.

A buffer placed on one locality domain sits wholly on one side, so its own
table refuses by design. Placement is checked instead by the driver's
read-back of each chunk's domain when it is made (`kernelbox.locality`).
