profile_cubin / profile_cubin_batch (any tier) — Nsight Compute on ONE
pre-built cubin per item.

Before you call: check server_status capabilities.profile_cubin. It is
false on a deployment without NCU (the fast package ships none, and some
GPU hosts give no performance counters; capabilities.profile_unavailable
then says why). Any token tier may profile, except on a local-GPU
server whose ncu runs as root through sudo (KBOX_NCU_SUDO=1), where it
is admin-only. Without NCU, time the
kernel with run_cubin's benchmark, and find where the cycles go with
the ktime and sass_trace tools of a KernelScope serve's /mcp (a
per-warp wait timeline and per-lane register values: no hardware
counters, but they show stalls and access patterns). With NCU, the
KernelScope MCP tool profile {name, function, profile: "sections"}
profiles through this server and adds a per-instruction page
(profile_source {name, run_id}); its default profile "metrics" keeps
none, and "sections", "detailed", "full" and "full_no_pm" do.

Slow: NCU replays the kernel once per metric pass. The batch takes up to
capabilities.max_profile_cubin_batch_items (8) profile_cubin-shaped
items in one dispatch.

Where it runs on Modal: your default lane (server_status().your_posture).
A trusted caller's profile reuses a warm machine, which is cleaned up
after every call; anyone else's starts a fresh single-use machine, and so
does a trusted one whenever the server cannot vouch for that cleanup. The
reply's posture is the caller's either way: security.container says where
it ran ("warm_trusted_modal_gpu", with security.warm_cleanup, or
"single_use_restricted_modal_gpu"). The tools take no posture argument.

Item: cubins [one b64 cubin, or a staged {file, sha256} ref],
func_names [its symbol], buffers [{name, dwords, seed?, place?,
measured_on?}] (zero-filled, or seeded with exact bytes or a run_cubin
seed pattern; measured_on {fill, chip} names the chip of an sm_side map
sent as bytes, which is measured again when the profile lands on
another chip), args [buffer name | int | float | {scalar, value} |
{bytes} | {ptr, offset}], grid,
block, smem, launch_count (1), timeout_s, metrics (raw ncu names;
omit for the default set), setup [{func, grid, block, smem, args}]:
OTHER kernels of the same cubin launched UNprofiled, in order, before
the profiled one (device state a host seed cannot express, such as a
descriptor of device pointers; report.setup confirms they ran).
cooperative (bool, capability profile_cubin_cooperative): true
launches the profiled kernel cooperatively, as grid.sync() needs
(kbox_help('cooperative')); setup launches stay plain.
report.cooperative: true confirms it, and a result without it is
refused. The grid must be co-resident, or the launch fails with
CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE before anything runs. A
byte image (below) is refused with it (cooperative_param_bytes).

Byte image (capability profile_cubin_param_bytes): args may also hold
{bytes: b64} rows, copied verbatim, and {ptr: buffer, offset: n}
rows, that buffer's address plus n (0 <= n <= its size). A captured
parameter buffer replays as its gaps and its address fields, e.g.
  [{bytes: <blob[0:64]>}, {ptr: "a"}, {bytes: <blob[72:256]>},
   {ptr: "b", offset: 512}, {bytes: <blob[264:972]>}]
A CUtensorMap's address is bytes 0..7 of the map, so a map is just a
ptr row; no tma_desc row means the param-buffer ABI, with no
64-parameter cap (256 rows, 32764 bytes). With a bytes row present,
every row must start at its natural alignment (ptr: 8), since the
packer's padding would shift the rest of the image; a misaligned row
is refused. report.param_image {size, ptrs, bytes_rows} echoes it,
and a success without that echo is refused (ParamImageNotConfirmed).

Tensor maps (capability profile_cubin_tma_desc): args may hold
{tma_desc: {kind: "output", index: i, dtype, shape, box_shape,
strides?, elem_strides?, swizzle?, l2_promo?, oob_fill?, interleave?,
offset?}}, run_cubin's own launch-plan parameter: the worker encodes
the CUtensorMap against buffers[i] (plus offset) at launch. It takes
the kernelParams path (at most 64 args) and never shares a list with
a bytes row. report.tma_desc_maps echoes every map's {step, kind,
index, offset} as the worker's plan binds it (setup steps first), and a
success whose echo differs from the rows sent is refused
(TmaDescNotConfirmed).

Default metrics (summary name <- raw ncu name):
  duration_ns             gpu__time_duration.sum
  compute_sm_pct          sm__throughput...pct_of_peak_sustained_elapsed
  dram_pct                gpu__dram_throughput...pct_of_peak...
  achieved_occupancy_pct, l1_hit_pct, l2_hit_pct,
  registers_per_thread, waves_per_sm
  sm_cycles_active_min/avg/max  sm__cycles_active.{min,avg,max}:
                          max well above avg = a tail or an uneven
                          split the SM averages hide
  dram_bytes_read/write   dram__bytes_{read,write}.sum: judge
                          DRAM-boundness by the bytes DRAM moved, not
                          by the kernel's logical bytes. sm_120 (RTX
                          PRO 6000, GDDR7) has no such counters; there
                          the default set collects
                          fbpa__dram_{read,write}_bytes.sum instead,
                          and the summary names are the same.

A requested metric NCU gave no number for (the GPU lacks the counter,
or NCU reports it n/a) stays null in metrics and is named in
absent_metrics, a key present only when some counter came back empty.

The frame. Every result opens with summary_header, one line such as
  ncu kernel replay, 1 launch, metrics only | SM clock base
  (1.920 GHz measured) | cache_control all: caches flushed and
  invalidated before every replay pass
and report echoes each field as applied:
  clock_control  'none' (the default on Modal: clocks float as
                 unprofiled, and Modal refuses to change them),
                 'base' (the default elsewhere: NCU pins the SM
                 base clock) or 'boost'.
                 On another host that refuses to lock the clocks
                 (ncu: LockingClocksFailed), a
                 profile that named no control runs at 'none'
                 instead and says so in summary_header and
                 report.clock.fallback; a named 'base' or 'boost'
                 fails there with that error. The server remembers
                 a refusal per GPU type for an hour, so later such
                 profiles skip the locked attempt
                 (fallback.attempted false). On a GPU whose
                 clocks the host's admin fixed, the default runs at
                 'none' and report.clock.fixed names them; a named
                 'base' or 'boost' is refused, because it would move
                 them for every user of the GPU.
                 report.clock = {control, measured, ghz, reason?,
                 fallback?, lock_refused?, fixed?, held?}.
  measure_clock  default TRUE: also collects sm__cycles_elapsed.avg
                 so report.clock.ghz is measured, never assumed.
                 false = the old collection (the GHz stays null,
                 with the reason).
  cache_control  'all' (default) or 'none'; report.cache_control.
  replay_mode    'kernel', the only mode this runner supports;
                 report.replay_mode. application and app-range
                 relaunch the process per pass (this runner's worker
                 daemon is driven once by its host); range would time
                 the buffer seeding, setup launches and readback with
                 the kernel.
ncu_version names the Nsight Compute that took the profile, as
`ncu --version` printed it (2026.4.0.0), or null when it would not
say or the server predates the field.
A result whose report does not echo the cache_control and
replay_mode you asked for (the default frame included) is refused
(error_type ProfileFrameNotConfirmed), and so is a batch whose
backend returned more or fewer results than items
(ResultCountMismatch).

What NCU cannot see:
  * With cache_control 'all', NCU flushes and invalidates L1 and L2
    before EVERY replay pass, so every number describes a kernel that
    starts from an invalidated L2. Anything that depends on the L2
    state a kernel starts with in a real run (hits on the previous
    kernel's output, dirty lines a memset or an earlier write left
    behind) is invisible.
  * With cache_control 'none' and kernel replay, L2 holds the
    PREVIOUS replay pass's state (plus NCU's own save and restore of
    the kernel's memory), not the state before the first launch. The
    passes do not start alike, and none starts where a timed run does.
  * The clock is base unless you ask otherwise (B200: 1.12 GHz under
    NCU against about 1.85 GHz unprofiled). Quote report.clock.ghz;
    never divide by an assumed boost clock.
  * run_cubin's benchmark prepares L2 its own way (benchmark.l2_start,
    full-clean by default), so when the two instruments disagree about
    a memory-bound kernel, suspect the different start states before
    calling it noise. l2_start names both frames in one vocabulary:
    here 'invalidated' (= cache_control all) or 'none'
    (kbox_help('l2_start')); report.l2_start echoes it.

Sections and raw reports: profile 'full' (or basic, detailed, sol,
kbox, full_no_pm, roofline) collects NCU section sets (many more passes;
timeout_s defaults to 180 s), sections [names] adds sections.
'full_no_pm' is full without the PM sampling timelines (PmSampling and
the gr10x_UTCMMA ones), which grow with the kernel's run time and make
most of a long kernel's report: every other counter, SourceCounters
and WarpStateStats included.
return_report=true stores the report as an artifact (export:
artifact_read('<id>') pages the JSON; base64-decode
payload.ncu.report_b64, or payload.ncu.report_zlib_b64 then
zlib-inflate it; save it under the extension of payload.ncu.filename
(.ncu-rep or .ncu-repz), as Nsight refuses the wrong one;
report.export_hint says which);
on Modal, report_sink 'volume' is the only way a report over
~1.5 MB survives the result leg; report_compression 'zlib';
store_artifact=false keeps the bytes inline. metric_instances:
kbox_help('metric_instances').
Capabilities: server_status.capabilities.profile_cubin_* (sets,
clock_controls, cache_controls, replay_modes, report_sinks).
