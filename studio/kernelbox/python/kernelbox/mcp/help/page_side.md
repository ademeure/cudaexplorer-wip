`page_side` / `side_hash`: which L2 side holds any address of a buffer,
without changing how the buffer is allocated.

GPUs with two L2 sides (H100/H200/GH200 sm_90a, B200 sm_100a, B300
sm_103a: capability `run_cubin_page_side` lists the arches) send every
address to one side, and an SM reaches the far side measurably later.
Two measured facts give the side of any byte of buffer `w`:

    page = (addr - (w_base & ~(2 MiB - 1))) >> 21
    side = page_side[page] ^ (__popc(addr & side_hash) & 1)

RUN_CUBIN. Two output seed forms:
- `{"fill": "page_side", "buffer": {"output": j}}` (or `{"input": j}`)
  on a `"uint8;n=<L>"` output. L is derived from buffer j's bytes, the
  most 2 MiB pages they can touch at any alignment:
  `L = (bytes + 4 MiB - 2) // 2 MiB`. Any other n is refused. Byte p is
  the side (0/1) of page p's first byte; bytes past the pages the buffer
  really spans are 0xFF.
- `{"fill": "side_hash"}` on a `"uint32;n=1"` output: the in-page
  address bits (4..20) whose XOR parity flips the side. One value per
  chip (measured: B200 and B300 0x1EF000, H100 80GB HBM3 0xB3000).

PROFILE_CUBIN. `buffers[i].seed` takes the same two forms, the target
by name: `{"fill": "page_side", "buffer": "w"}` with dwords =
ceil(L / 4) (tail 0xFF), and `{"fill": "side_hash"}` with dwords 1.

WHEN. The worker measures on THIS run's buffers after they are
allocated and before any launch (warm-up, benchmark, repeat, profile).
Pages belong to physical memory, so a table from another run describes
other memory. The bytes become the output's seed: every reset to the
seeded state (repeat, benchmark verify, l2_start warm) restores them.

HOW. Latency of `atom.add 0` (it never changes the word) from each SM:
a ticketed per-SM probe of one scratch page finds the hash (every SM
must find the same one), then every page of the buffer is probed in
two passes (even SMs, then odd SMs) against per-SM references taken
under the same load; every address needs agreeing judgements from two
SMs. Cost on B200/B300/H100: the hash 0.04-0.34 s once per process,
then 15-35 ms per GiB of buffer.

LABELS. On a B200 or B300 with the CUDA 13.4 locality API, two
calibration buffers placed on the side0 and side1 locality domains make
the labels those of `place: side0/side1` and the `sm_side` map
(`side_labels: "absolute"`). Elsewhere (an H100, an older driver) side 0
is the side SM 0 sits on (`"relative"`), and `calibration_note` says why.

RESULT. `page_side` = {kind: page_side@1, uuid, device_name, sm_arch,
side_hash, known_side_hash, chip_record, side_labels, calibration,
num_sms, sm_side (the per-smid side string, in the labels side_labels
names: relative, or absolute once calibrated), margins (near and
far cycles, floors), probe, timings, buffers: [{output, target,
target_bytes, pages, table_len, base_in_page, side0_pages,
side1_pages, sha256}], hash_outputs}. A client must refuse a result
without it. `seeds[i].source` is `page_side` / `side_hash`.

REFUSED (the item fails before its first launch; the error envelope
carries `page_side.refused`): an arch without two L2 sides; a plan or
warm step that does not say `clear_outputs: false` (the first step that
launches clears by default, and a clear would zero the table); an unknown
key in the seed; a target out of range or itself a table; a table that
is not uint8 / uint32 n=1; a length other than L; an SM the probe never
reached; a near/far margin under 15% (or one SM's gap under 5%); SMs
that disagree on the hash; a hash that is not the known one for the
board (KNOWN_SIDE_HASHES) or not the one recorded for this chip's UUID;
a page holding fewer than 4 aligned bytes of the buffer; an address
without confident judgements from two SMs; judgements that disagree; a
page whose probes disagree with the hash (memory placed on one locality
domain sits wholly on one side and does not follow it); a probe whose
device is not the run's device.
