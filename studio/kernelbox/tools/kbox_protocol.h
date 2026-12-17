#ifndef KBOX_PROTOCOL_H
#define KBOX_PROTOCOL_H

#include <stddef.h>
#include <stdint.h>

#include "kbox_protocol_gen.h"

// Request types, buffer limits, flags, capability bits, and launch-attribute codes are
// generated into kbox_protocol_gen.h from kbox_protocol_spec.json (tools/gen_protocol.py).
// ARENA_SETUP (1), 13 unused, LOAD (14), PHASED (15), STOP_BACKGROUND (16),
// READ_REPLICA (17), LAUNCH_ATTRS (18).

// LAUNCH_ATTRS structs (constants live in kbox_protocol_gen.h)
typedef struct {
    uint32_t mask;                  // WORKER_LA_* bits: which fields are set
    uint32_t preferred_cluster[3];
    uint32_t cluster_policy;        // CUclusterSchedulingPolicy 0..2
    uint32_t portable_mode;         // CUlaunchAttributePortableClusterMode 0..2
    uint32_t window_slot;           // g_ptrs index: input i is i, output i is num_inputs + i
    float    window_hit_ratio;      // 0..1
    uint64_t window_offset;         // bytes into the buffer
    uint64_t window_bytes;          // 0: to the buffer's end, capped at the device's maximum
    uint32_t window_hit_prop;       // CUaccessProperty 0..2
    uint32_t window_miss_prop;
    uint64_t persist_bytes;         // the set-aside asked for, capped at the device's maximum
    uint32_t smem_carveout;         // 0..100, a percentage of the maximum shared memory
    uint32_t reserved;
} worker_launch_attrs_t;
typedef struct {
    uint32_t error;                 // 0, or WORKER_LA_ERR_*
    uint32_t launches;              // launches that carried the set, since the SET
    uint32_t clustered_launches;    // of those, the launches with a cluster
    uint32_t cc;                    // compute capability, major * 10 + minor
    uint64_t window_bytes;          // the window's num_bytes as set
    uint64_t window_max;            // CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE
    uint64_t persist_bytes;         // the limit now (after a SET, or after a CLEAR's restore)
    uint64_t persist_max;           // CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE
    uint64_t persist_previous;      // the limit before the SET
    uint64_t features;              // WORKER_LA_FEATURE_* bits (0 from an older worker)
} worker_launch_attrs_report_t;
_Static_assert(sizeof(worker_launch_attrs_t) == 72, "worker_launch_attrs_t layout changed");
_Static_assert(sizeof(worker_launch_attrs_report_t) == 64,
               "worker_launch_attrs_report_t layout changed");

// Per-buffer placement (VERSION 5) and 6-arena side slabs (VERSION 21).
// Slot/flag constants are defined in kbox_protocol_gen.h.
// VERSION 15+: placed fd table follows the name table on every BIND_LAYOUT.
typedef struct {
    uint32_t name_idx;     // index into the name table
    uint16_t n_chunks;     // chunks of one copy, >= 1
    uint16_t n_copies;     // copies, one per GPU of the worker, >= 1
    uint64_t chunk_bytes;  // every chunk's size, a multiple of the granularity
} worker_placed_fd_t;
_Static_assert(sizeof(worker_placed_fd_t) == 16, "worker_placed_fd_t layout");

// Launch flags and globals/L2 constants (including WORKER_FLAG_ARENA_APPEND and
// WORKER_FLAG_ARENA_REPLACE) are generated into kbox_protocol_gen.h from kbox_protocol_spec.json.

// Python packs this struct directly with "<24IQ" (see _worker_proto.py _WORKER_CONFIG_FMT).
// Any layout change must update both sides and bump WORKER_PROTOCOL_VERSION.
//
// BUMP THE VERSION FOR ANY WIRE CHANGE, layout change or not. An old worker
// that still parses the message does the wrong thing SILENTLY: it ignores a
// flag it does not know, or it leaves unread payload bytes in the stream and
// desyncs. The bump fails the handshake instead. Each entry below names what
// an old worker would have done.
//
// CAPABILITIES: an optional request flag that an old worker would get wrong can ride a version
//   without a bump when the worker names it in the last word of its server hello (WORKER_CAP_*;
//   that word was 0 before) and the client sends the flag only to a worker that named it. An old
//   worker then gets the old requests, and a new worker serves an old client, which never sends the
//   flag. WORKER_CAP_ARENA_APPEND: a VERSION 21 worker without it would ignore
//   WORKER_FLAG_ARENA_APPEND, release its mapped in/out arenas and refuse the zero in/out sizes, so
//   the client gives such a worker a full ARENA_SETUP instead. WORKER_CAP_ARENA_REPLACE: a worker
//   without it would treat WORKER_FLAG_ARENA_REPLACE as a full setup and release all mapped
//   arenas, so the client gives such a worker a full RELEASE and ARENA_SETUP instead.
// A NEW REPLY STATUS rides a version without a bump, because a client that does not know it reads
//   any non-zero status as the failure it is. WORKER_STATUS_PAGEABLE_ACCESS (4): a full
//   ARENA_SETUP asked for a further GPU that the worker refuses because its driver says a kernel
//   reaches host memory (cu_device_memory_only). One whose driver does not answer is status 1.
// VERSION 22: the server hello grows to a length-framed 24 bytes with a 64-bit capability word, and
//   the new capabilities (launch attributes, carveout, batched SCM_RIGHTS, --fd socketpairs, the
//   embedded L2 fatbin) ride it. Every request, struct, flag and limit of 21 stayed, so 22 still
//   speaks 21 both ways, for a release swap's mixed pair: the worker answers a v21 hello with the v21
//   reply below, and a parent starts a worker without kbox_worker_protocol_mark on a socket path and
//   greets it with 21 (kernelbox/_worker_spawn.py). The next bump decides again whether that holds
//   (kbox_worker_daemon.c's _Static_assert).
// VERSION 21: six slab arenas (unplaced in/out plus optional side0/side1
//   in/out pairs). worker_setup_layout_t grows from 528 to 560 bytes with
//   side_arena_sizes[4], ARENA_SETUP sends one fd per non-zero arena size,
//   and non-placed offsets carry the side code (0/1/2) in bits [62:60]. An old
//   worker reads a 528-byte setup layout and 2 fds and desyncs immediately.
// VERSION 20: each connection starts with no timing window open and a kernel time of 0. The wire
//   is VERSION 19's, but an early build of VERSION 19 sent no report after a SYNC, so the client
//   would wait for four bytes that never come.
// VERSION 19: WORKER_FLAG_KERNEL_TIME. An old worker would ignore the bit, so the client would read
//   its RUN replies' 0 as no kernel time and wait for four bytes after a SYNC that never come.
// VERSION 18: a placed buffer's fd-table entry splits its chunk count into
//   n_chunks and n_copies (worker_placed_fd_t), so a multi-GPU session places
//   one copy per GPU. An old worker would read the pair as one huge chunk
//   count and fail the connection.
// VERSION 17: WORKER_REQ_ARENA_ATTACH (13) is gone with the mlop broker, and
//   every placed name must have an fd-table entry. An old worker would attach
//   a name without an entry from a broker by name, and a new client never
//   sends one, so the bump only keeps both sides' broker expectations equal.
// VERSION 16: a worker started with KBOX_WORKER_EXEC_SIDE makes its context
//   a green context on that locality domain's SMs (exec_side). An old worker
//   ignores the variable and runs on every SM while the result says one side.
// VERSION 15: BIND_LAYOUT carries an fd table after the name table
//   (worker_placed_fd_t), so a placed buffer made in the parent on a CUDA
//   locality domain reaches the worker as fds. An old worker leaves the
//   table and its fds in the stream and desyncs.
// VERSION 14: WORKER_REQ_READ_REPLICA (17) reads a byte range of one GPU's
//   copy of an output. An old worker answers "Unsupported request_type" with
//   an 8-byte status and none of the bytes the client then waits for.
// VERSION 13: each placed buffer named one broker allocation per selected
//   GPU (gone in VERSION 17 with the broker; VERSION 18 brings one copy per
//   GPU back through the fd table). A v12 worker read
//   only the first name and never mapped the helper replicas.
// VERSION 12: ARENA_SETUP n selects 1..8 devices. RUN and PHASED parameter
//   bytes contain one equally sized image per device. REPLICATE copies the
//   primary arenas before a RUN. An older worker would launch only GPU zero.
//   STOP_BACKGROUND (16) delivers a stop flag to every device's output copy.
// VERSION 11: WORKER_REQ_LOAD (14) loads a cubin into the module cache and
//   forces its named functions' code to load; WORKER_REQ_PHASED (15) runs a
//   whole phased measurement inside the worker and answers with a stream of
//   framed records instead of one 8-byte status (docs/design/
//   PHASED_TIMING.md §6.2). An old worker answers either request with
//   "Unsupported request_type" and leaves its payload (the LOAD names and
//   cubin, the PHASED steps) in the stream, so the next request desyncs, and
//   a PHASED caller would read its 8-byte status as a record header.
//   Within version 11, two dev-only PHASED header flags were added without a
//   bump: WORKER_PHASED_DEV_STALL and WORKER_PHASED_SIDE_MARKERS.
//   A v11 worker that predates a flag refuses the request loudly ("the header
//   is out of bounds"), and a parent that predates it never sets it, so
//   neither reads the other's longer payload or FINAL record.
// VERSION 10: the L2 sweep's loads carry an evict_last policy and a second
//   pass demotes their lines to evict_normal; L2_FLUSH_EVICT (bit 16)
//   asks a memset-only prep (full-dirty) to sweep first too. An old
//   worker's plain-load sweep and memsets leave every line a kernel loaded
//   evict_last in L2 (a 16 MiB evict_last read timed 4.9 us from
//   full-clean, 15.2 us cold), and it ignores bit 16.
// VERSION 9: L2_FLUSH_CLEAR_OUTPUTS / L2_FLUSH_POISON_OUTPUTS (bits 14-15)
//   clear the outputs inside the L2 prep, and the first RUN after
//   START_TIMING records the start right before its launch even with
//   NO_MEMSET. An old worker ignores the clear bits, so a benchmark whose
//   timed RUN goes out with NO_MEMSET runs on stale outputs, and it times
//   the START_TIMING-to-RUN gap of every NO_MEMSET run.
// VERSION 8: WORKER_FLAG_GLOBALS (bit 12) appends a globals block to a RUN
//   request and READ entries to its reply; WORKER_FLAG_BACKGROUND (bit 13)
//   launches on a second stream that WORKER_REQ_SYNC joins. An old
//   worker leaves the globals block in the stream and desyncs, launches a
//   "background" kernel on the main stream (serialized: the noise never
//   co-resides) and never re-zeroes a reused module's globals (a kernel
//   that reads its own slot before writing it looks racy).
// VERSION 7: the L2 read sweep (L2_FLUSH_CLEAN, L2_FLUSH_CLEAN_ONLY) reads
//   a dedicated buffer no kernel is handed, and a missing read kernel or
//   buffer fails the request. An old worker reads the scratch it hands to
//   kernels, so a "clean" L2 still holds kernel-visible lines, and it skips
//   the sweep silently when NVRTC fails. Same wire; the numbers differ.
// VERSION 6: WORKER_FLAG_COOPERATIVE (bit 11) — cooperative launch through
//   cuLaunchKernelEx + CU_LAUNCH_ATTRIBUTE_COOPERATIVE. An old worker
//   launches plainly, every this_grid().sync() becomes a no-op barrier, and
//   the kernel returns a plausible WRONG answer with no error anywhere.
// VERSION 5: the BIND_LAYOUT payload gained a trailing placed-buffer name
//   table ([uint32 n_names][n_names * 64B names], always present), and an
//   offset may carry WORKER_BUF_PLACED_BIT (per-buffer placement,
//   side0/side1/any/stripe per buffer, not per arena pair). An old worker
//   leaves the table bytes in the stream and desyncs.
// VERSION 4: WORKER_REQ_ARENA_ATTACH (named-arena attach from the mlop broker,
//   removed in VERSION 17; payload was two fixed 64-byte NUL-padded names
//   plus worker_setup_layout_t, no fds).
//   An old worker only discovers the unknown request after the name payload
//   has already desynced its stream.
// VERSION 3: WORKER_FLAG_POISON_CLEAR moved bit 8 -> 10, because bit 8 was
//   double-booked with L2_FLUSH_CLEAN. An old worker ignores the moved
//   poison bit, which lets a write-nothing kernel false-pass the all-zero
//   write-coverage recheck. The shutdown sentinel also requires
//   request_type == 0.
// VERSION 2: per-connection handshake.
// VERSION 1 (legacy): no handshake. A compile-time _Static_assert matched the
//   struct layout, but runtime build skew between Python and the C worker
//   still misaligned fields silently.
//
// Handshake on the wire (VERSION 22, immediately after accept() / connect()):
//   1. Client (Python) -> Server (C worker):
//      [4 bytes "KBOX"] [4 bytes le_uint32 client_protocol_version]
//   2. Server -> Client (worker_server_hello_t, 24 bytes length-framed):
//      [4 bytes "KBOX"] [4 bytes le_uint32 server_protocol_version]
//      [4 bytes le_uint32 status]    (0=ok, nonzero=version/magic mismatch)
//      [4 bytes le_uint32 hello_len] (sizeof(worker_server_hello_t) == 24)
//      [8 bytes le_uint64 capabilities] (WORKER_CAP_* bits; bit 0 = ARENA_APPEND, bit 1 = ARENA_REPLACE)
//   3. If status != 0: server closes the socket. Client raises
//      WorkerProtocolMismatchError with both versions named.
//   A v21 client's hello gets the v21 reply instead, 16 bytes: [4 bytes "KBOX"] [4 bytes 21]
//   [4 bytes status 0] [4 bytes le_uint32 capabilities, ARENA_APPEND and ARENA_REPLACE only].
typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t status;
    uint32_t hello_len;
    uint64_t capabilities;
} worker_server_hello_t;

_Static_assert(sizeof(worker_server_hello_t) == 24,
               "worker_server_hello_t layout changed — update Python _WORKER_SERVER_HELLO_FMT");

typedef struct {
    uint32_t dtype;
    uint32_t n;
    uint32_t is_cubin;
    uint32_t func_name_len;
    uint32_t kernel_data_len;
    uint32_t num_inputs;
    uint32_t num_outputs;
    uint32_t timeout_ms;
    uint32_t grid[3];
    uint32_t block[3];
    uint32_t smem_bytes;
    uint32_t _reserved[3];
    uint32_t request_type;
    uint32_t flags;
    uint32_t param_buffer_len;
    uint32_t scratch_mib;
    uint32_t scratch_zero_offset;
    uint32_t scratch_zero_bytes;
    size_t   chunk_size;
} worker_config_t;

_Static_assert(sizeof(worker_config_t) == 104,
               "worker_config_t layout changed — update Python _WORKER_CONFIG_FMT");

// Sent after worker_config_t for WORKER_REQ_ARENA_SETUP and
// WORKER_REQ_BIND_LAYOUT. ARENA_SETUP imports unplaced input/output arena FDs
// followed by an FD for each non-zero side_arena_sizes[k] entry; BIND_LAYOUT
// derives logical g_w.ptrs[] from arena slot encodings and byte offsets.
typedef struct {
    uint64_t input_arena_size;
    uint64_t output_arena_size;
    uint64_t side_arena_sizes[WORKER_SIDE_ARENA_COUNT];
    uint64_t input_offsets[MAX_BUFS];
    uint64_t input_sizes[MAX_BUFS];
    uint64_t output_offsets[MAX_BUFS];
    uint64_t output_sizes[MAX_BUFS];
} worker_setup_layout_t;

_Static_assert(sizeof(worker_setup_layout_t) == 560,
               "worker_setup_layout_t layout changed — update Python _WORKER_SETUP_LAYOUT_FMT");

// Graceful-shutdown sentinel lives in kbox_protocol_gen.h (WORKER_SHUTDOWN_N).

// ---- WORKER_REQ_LOAD (VERSION 11) ------------------------------------------
//
// Loads a cubin into the module cache that RUN uses, and forces the code of
// each named function to load with cuFuncLoad. Without it a module loads only
// inside a RUN, which also launches, and lazy loading (the driver's default)
// may defer a function's code to its first launch.
//
// Request: worker_config_t with request_type WORKER_REQ_LOAD, n = the number
// of function names (1..WORKER_LOAD_MAX_FUNCS), func_name_len = the bytes of
// the name table and kernel_data_len = the bytes of the cubin. The name table
// follows the config (n names, each ending in one NUL byte), then the cubin.
// Reply: the usual 8-byte status, whose elapsed field carries the host time
// the load took in ms, then n uint32 states in name order (WORKER_LOAD_*),
// on every path. Status 0 means the module loaded and every function was
// found and loaded without an error; the states still say whether
// cuFuncIsLoaded reports each one loaded.
#define WORKER_LOAD_MAX_FUNCS   32
#define WORKER_LOAD_UNLOADED    0   // cuFuncIsLoaded: not loaded
#define WORKER_LOAD_LOADED      1   // cuFuncIsLoaded: loaded
#define WORKER_LOAD_MISSING     2   // the module has no function of that name
#define WORKER_LOAD_FAILED      3   // the module, cuFuncLoad or cuFuncIsLoaded failed

// ---- WORKER_REQ_PHASED (VERSION 11) ----------------------------------------
//
// Runs one phased measurement inside the worker: R opening calibration
// markers, the idle kernel, M intervals of N launches of the plan with an
// event at every boundary, the final drain and R closing markers.
//
// Request: worker_config_t with request_type WORKER_REQ_PHASED,
// param_buffer_len = the bytes of the payload below, timeout_ms = the longest
// the worker waits for any progress (a boundary, trailing event or marker
// completing; the first wait also allows the idle kernel's length and every
// wait the pilot's time per launch; 0: no limit) and every other length 0.
// The worker needs a bound layout (BIND_LAYOUT) and every function in its
// module cache (a RUN or a LOAD put it there). The payload is:
//   worker_phased_header_t
//   worker_phased_idle_t                     (name_len 0: no idle kernel)
//   worker_phased_stall_t                    (only with WORKER_PHASED_DEV_STALL)
//   n_steps x worker_phased_step_t
//   the idle kernel's name                   (idle name_len bytes, no NUL)
//   for each step: its name, then its parameter buffer
//                                            (name_len, then param_len bytes)
//
// Reply: a stream of records, each a worker_phased_record_t header and
// `length` payload bytes, ending with exactly one FINAL or ERROR record (an
// ERROR with a context reset is followed by one RESET_DONE):
//   PROGRESS  worker_phased_progress_t, then n_boundaries boundary entries:
//             the boundaries completed since the last record and the counters
//             so far. One goes out whenever a boundary completes and at least
//             every 250 ms while trailing events complete, never more than
//             one per 10 ms, so the parent's deadline can renew per record.
//   FINAL     worker_phased_final_t (with the start gap and the dev stall's
//             echo), then the idle record
//             (WORKER_PHASED_IDLE_WORDS uint32), 2R worker_phased_marker_t
//             (R opening, then R closing), M + 1 worker_phased_boundary_t,
//             n_drain_times uint64 host times, n_possible_times
//             worker_phased_call_t and n_trailing_times
//             worker_phased_trailing_t, and with WORKER_PHASED_SIDE_MARKERS
//             M + 1 worker_phased_side_t last.
//   ERROR     worker_phased_error_t, written as soon as the failure is
//             known, so its reason always reaches the parent. Without a reset
//             it ends the reply. After a CUDA failure the worker then resets
//             its context (context_reset says so), which drops the bound
//             layout and the module cache, and waits for queued work on a GPU.
//   RESET_DONE worker_phased_reset_done_t, once that reset has ended, for
//             every reason but the worker's own timeout (whose parent kills
//             it). It ends the reply: the parent waits for it before it
//             reuses the worker, so no request races a reset, and stops the
//             worker by its pid when it misses its deadline.
//
// If a record write fails the parent is gone, and the worker exits.
#define WORKER_PHASED_REC_PROGRESS     1
#define WORKER_PHASED_REC_FINAL        2
#define WORKER_PHASED_REC_ERROR        3
#define WORKER_PHASED_REC_RESET_DONE   4

#define WORKER_PHASED_MAX_STEPS        256    // = launch_plan's plan step cap
#define WORKER_PHASED_MAX_INTERVALS    2000   // M; M + 1 boundary events
#define WORKER_PHASED_MAX_MARKERS      32     // R, before and again after
#define WORKER_PHASED_MAX_NAME         4096   // bytes of one function name, as RUN takes
#define WORKER_PHASED_TRAIL_RING       1024   // trailing events in flight
#define WORKER_PHASED_MAX_TRAILING_TIMES 4096 // kept, evenly decimated
#define WORKER_PHASED_MAX_EVENT_TIMES  1024   // drain and long-call times kept
// The phased buffer: device memory holding the idle kernel's record
// (kerneltools.gpu_state RECORD_WORDS), the calibration markers' %globaltimer
// reads (opening r at slot r, closing r at slot R + r) and, with
// WORKER_PHASED_SIDE_MARKERS, boundary k's side marker read at slot k of the
// boundary slots (M + 1 <= 2001 slots of 8 bytes from 1024).
#define WORKER_PHASED_BUF_BYTES        20480
#define WORKER_PHASED_IDLE_OFFSET      0
#define WORKER_PHASED_IDLE_WORDS       32
#define WORKER_PHASED_MARKER_OFFSET    128
#define WORKER_PHASED_BOUNDARY_OFFSET  1024
_Static_assert(WORKER_PHASED_MARKER_OFFSET + 2 * WORKER_PHASED_MAX_MARKERS * 8
               <= WORKER_PHASED_BOUNDARY_OFFSET
               && WORKER_PHASED_BOUNDARY_OFFSET + (WORKER_PHASED_MAX_INTERVALS + 1) * 8
               <= WORKER_PHASED_BUF_BYTES,
               "the phased buffer's slots overlap or overrun it");
// Two of the starvation check's constants (§6.4): a launch call longer than
// max(4 x the pilot's time per launch, WORKER_PHASED_LONG_CALL_MIN_NS) is a
// possible drain once the measured phase has started, and with
// WORKER_PHASED_SAMPLED_QUERIES a stream query follows any pause longer than
// WORKER_PHASED_PAUSE_NS.
#define WORKER_PHASED_LONG_CALL_MIN_NS 100000ull
// Generous caps on what a client may ask, so no deadline sum wraps and no
// request runs without end: the pilot's time per launch of the plan, the idle
// kernel's length (the dev caps' idle is 10 s), and M x N x steps launch calls.
#define WORKER_PHASED_MAX_PILOT_NS     10000000000ull
#define WORKER_PHASED_MAX_IDLE_NS      60000000000ull
#define WORKER_PHASED_MAX_LAUNCH_CALLS 1000000000ull
#define WORKER_PHASED_PAUSE_NS         2000ull

// worker_phased_header_t.flags: query the stream every K launches and after
// any pause longer than WORKER_PHASED_PAUSE_NS, instead of before every
// launch (§6.4's sampled_queries). FINAL echoes the flags it honoured.
#define WORKER_PHASED_SAMPLED_QUERIES  (1u << 0)
// A dev-only test hook (§13.2's controls; the parent sends it only for a
// server with phased_dev_caps): a worker_phased_stall_t follows the idle
// struct, and the launching thread sleeps once, either just before plan
// launch at_launch or right after the first launch call at or past it that
// lasted wait_ns or longer (a call that waited for queue space). FINAL echoes
// what ran.
#define WORKER_PHASED_DEV_STALL        (1u << 1)
// A dev-only boundary timer (M5b's A/B arm, docs/design/PHASED_TIMING.md §6.2
// as built in M5b; the parent sends it only for a server with
// phased_dev_caps): every boundary event of the measured phase, the start
// event's included, is timing-disabled, and a high-priority side stream waits
// on each one (cuStreamWaitEvent) and then runs kbox_marker, which writes
// %globaltimer into that boundary's slot of the phased buffer. The measured
// stream then holds no timing-enabled event. Each boundary's interval_ms and
// anchor_ms are NaN, and FINAL appends M + 1 worker_phased_side_t. The pilot
// and the anchor keep timing-enabled events.
#define WORKER_PHASED_SIDE_MARKERS     (1u << 2)
#define WORKER_PHASED_FLAGS (WORKER_PHASED_SAMPLED_QUERIES | WORKER_PHASED_DEV_STALL \
    | WORKER_PHASED_SIDE_MARKERS)
#define WORKER_PHASED_STALL_BEFORE     1u
#define WORKER_PHASED_STALL_AFTER_WAIT 2u
// the longest stall a request may ask, and the most a lead-sized one becomes
#define WORKER_PHASED_MAX_STALL_NS     10000000000ull

// worker_phased_step_t.flags: the RUN bits a step may carry. A step's clear
// runs before it only when it is not step 0 and has no NO_MEMSET, because a
// chained sample keeps the previous output for step 0
// (_launch_once(first_clear=False) in kernelbox/_session_bench.py).
#define WORKER_PHASED_STEP_FLAGS (WORKER_FLAG_NO_MEMSET | WORKER_FLAG_POISON_CLEAR \
    | WORKER_FLAG_COOPERATIVE | WORKER_FLAG_KERNEL_PARAMS | WORKER_FLAG_PASS_SCRATCH)

typedef struct {
    uint32_t n_steps;               // 1..WORKER_PHASED_MAX_STEPS
    uint32_t intervals;             // M: 1..WORKER_PHASED_MAX_INTERVALS
    uint32_t launches_per_interval; // N >= 1 launches of the plan per interval
    uint32_t trailing_every;        // K >= 1: a trailing event after every K-th launch
    uint32_t markers;               // R: 0..WORKER_PHASED_MAX_MARKERS
    uint32_t flags;                 // WORKER_PHASED_FLAGS
    uint64_t pilot_ns;              // the pilot's GPU time per launch of the plan
} worker_phased_header_t;

_Static_assert(sizeof(worker_phased_header_t) == 32,
               "worker_phased_header_t changed — update Python _PHASED_HEADER_FMT");

// The idle kernel: kerneltools.gpu_state's kbox_gpu_state, launched with the
// record pointer (the phased buffer's idle record) followed by these values,
// the order of its entry's parameters.
typedef struct {
    uint64_t func_hash;             // its module's FNV-1a hash in the cache
    uint32_t name_len;              // 0: no idle kernel
    uint32_t mode;                  // gpu_state MODE_CODES
    uint32_t grid[3];
    uint32_t block[3];
    uint64_t dur_ns;
    uint64_t win_ns;
    uint32_t sink;
    uint32_t _reserved;
} worker_phased_idle_t;

_Static_assert(sizeof(worker_phased_idle_t) == 64,
               "worker_phased_idle_t changed — update Python _PHASED_IDLE_FMT");

// The dev stall (WORKER_PHASED_DEV_STALL). With lead_x 0 it lasts stall_ns;
// otherwise it lasts the larger of stall_ns and lead_x x the lead at the
// stall x pilot_ns, at most max_ns: the lead (launches issued less those
// known complete) bounds the queued launches from above, so lead_x 2 empties
// the queue for certain. The worker's deadline grows by the most it can last.
typedef struct {
    uint64_t at_launch;             // the plan launch it goes before (launches issued then)
    uint64_t stall_ns;              // its length, at least; <= WORKER_PHASED_MAX_STALL_NS
    uint64_t max_ns;                // with lead_x: the most it lasts, >= stall_ns
    uint64_t wait_ns;               // AFTER_WAIT: a launch call at least this long waited
    uint32_t mode;                  // WORKER_PHASED_STALL_BEFORE or _AFTER_WAIT
    uint32_t lead_x;                // 0, or the multiple of the queued work it lasts
} worker_phased_stall_t;

_Static_assert(sizeof(worker_phased_stall_t) == 40,
               "worker_phased_stall_t changed — update Python _PHASED_STALL_FMT");

// One plan step, as a RUN carries it: the function by its cache hash, grid,
// block, shared memory, flags (WORKER_PHASED_STEP_FLAGS), the element count of
// the default argument list, the parameter buffer and the Triton scratch zero.
typedef struct {
    uint64_t func_hash;
    uint32_t name_len;              // 1..WORKER_PHASED_MAX_NAME
    uint32_t param_len;             // 0: the default argument list
    uint32_t grid[3];               // 0,0,0: sized as a RUN sizes it
    uint32_t block[3];              // 0,0,0: 256,1,1
    uint32_t smem_bytes;
    uint32_t flags;
    uint32_t n;
    uint32_t scratch_zero_offset;
    uint32_t scratch_zero_bytes;
    uint32_t _reserved;
} worker_phased_step_t;

_Static_assert(sizeof(worker_phased_step_t) == 64,
               "worker_phased_step_t changed — update Python _PHASED_STEP_FMT");

typedef struct {
    uint32_t type;                  // WORKER_PHASED_REC_*
    uint32_t length;                // payload bytes that follow
} worker_phased_record_t;

// The starvation check's counters (§6.4) and the two things §6.2 asks M3 to
// measure, the longest launch call and the longest time between records.
typedef struct {
    uint64_t launches_issued;       // launches of the plan issued
    uint64_t launches_complete;     // known complete, from the last trailing event seen
    uint64_t queries;               // stream queries made
    uint64_t drains;                // queries that found the stream finished
    uint64_t possible_drains;       // launch calls over the long-call threshold (for one
                                    // begun before the start event completed: its part
                                    // past the idle kernel's end) that no event recorded
                                    // before the call, still pending after it, clears
    uint64_t lead_checks;           // checks once a trailing event has completed
    int64_t  min_lead;              // launches; -1 before the first counted check
    uint64_t trailing_records;
    uint64_t trailing_skipped;      // the ring was full: skipped rather than wait
    uint64_t trailing_seen;
    uint64_t launch_calls;          // calls timed once the start event completed, one per
    uint64_t longest_call_ns;       // step per launch, and the longest of them
    uint64_t records;               // records sent before this one
    uint64_t longest_record_gap_ns;
    uint64_t prestart_calls;        // calls made before the start event completed: they wait
    uint64_t longest_prestart_call_ns;  // behind the idle kernel by design, and the longest is
                                    // the handover call (§6.3)
    uint64_t long_calls_busy;       // calls over the threshold that an event recorded before
                                    // the call, still pending after it, shows the GPU stayed
                                    // busy through: never a possible drain
    int64_t  max_lead;              // launches; -1 before the first counted check. Equal to
                                    // min_lead and K, every check read exactly K: the trailing
                                    // spacing exceeds the queue's time, and the lead is blind
} worker_phased_counters_t;

_Static_assert(sizeof(worker_phased_counters_t) == 144,
               "worker_phased_counters_t changed — update Python _PHASED_COUNTERS_FMT");

typedef struct {
    uint64_t host_ns;               // CLOCK_MONOTONIC when the record was written
    worker_phased_counters_t counters;
    uint32_t first_boundary;        // the index of the first entry that follows
    uint32_t n_boundaries;
} worker_phased_progress_t;

_Static_assert(sizeof(worker_phased_progress_t) == 160,
               "worker_phased_progress_t changed — update Python _PHASED_PROGRESS_FMT");

// Boundary k is the start event for k = 0 and the end of interval k after
// it. interval_ms is cuEventElapsedTime from the boundary before (from the
// anchor for k = 0), the interval's duration; anchor_ms only places the
// boundary on the host axis, because a float in ms has a 1 us step at 10 s.
// A failed elapsed time ends the request with an ERROR record and a context
// reset, as any CUDA failure does, so a FINAL never carries one.
typedef struct {
    float    interval_ms;
    float    anchor_ms;
    uint64_t issued_ns;             // CLOCK_MONOTONIC when the event was recorded
    uint64_t seen_ns;               // CLOCK_MONOTONIC when it was first seen complete
} worker_phased_boundary_t;

_Static_assert(sizeof(worker_phased_boundary_t) == 24,
               "worker_phased_boundary_t changed — update Python _PHASED_BOUNDARY_FMT");

// One calibration marker (§7.2): host clock reads around its launch and
// around its completion (a stream sync), and the %globaltimer it wrote.
typedef struct {
    uint64_t launch_before_ns;
    uint64_t launch_after_ns;
    uint64_t sync_before_ns;
    uint64_t sync_after_ns;
    uint64_t globaltimer_ns;
} worker_phased_marker_t;

_Static_assert(sizeof(worker_phased_marker_t) == 40,
               "worker_phased_marker_t changed — update Python _PHASED_MARKER_FMT");

typedef struct {
    uint64_t host_ns;               // when the call began
    uint64_t call_ns;               // how long it lasted
} worker_phased_call_t;

typedef struct {
    uint64_t launches_complete;     // launches issued when the event was recorded
    uint64_t seen_ns;               // when it was first seen complete
} worker_phased_trailing_t;

// Boundary k's side marker (WORKER_PHASED_SIDE_MARKERS): the %globaltimer its
// kbox_marker wrote on the side stream once boundary k's event had completed,
// when the side stream's wait was issued, and whether the event had already
// completed at a query just before that wait. Then the marker ran as soon as
// it was issued, late by the host's delay, rather than as the boundary passed.
typedef struct {
    uint64_t globaltimer_ns;
    uint64_t issued_ns;             // CLOCK_MONOTONIC just before the event query and the wait
    uint32_t event_done_before;     // 1: the event had completed before the wait was issued
    uint32_t _reserved;
} worker_phased_side_t;

_Static_assert(sizeof(worker_phased_side_t) == 24,
               "worker_phased_side_t changed — update Python _PHASED_SIDE_FMT");

typedef struct {
    uint32_t intervals;             // the request's M, N, step count, K and R
    uint32_t launches_per_interval;
    uint32_t n_steps;
    uint32_t trailing_every;
    uint32_t markers;
    uint32_t flags;                 // the WORKER_PHASED_* flags honoured
    uint32_t has_idle;
    uint32_t n_boundaries;          // M + 1
    uint32_t n_drain_times;         // the first WORKER_PHASED_MAX_EVENT_TIMES drains
    uint32_t n_possible_times;      // and long calls; the counters hold the totals
    uint32_t n_trailing_times;
    uint32_t trailing_stride;       // one kept per this many trailing events seen
    uint64_t pilot_ns;
    uint64_t long_call_ns;          // the threshold the long-call rule used
    uint64_t request_ns;            // CLOCK_MONOTONIC when the request was read
    uint64_t anchor_issued_ns;      // when the anchor event was recorded
    uint64_t start_seen_ns;         // when the start event was first seen complete
    uint64_t loop_end_ns;           // when every launch and boundary was issued
    uint64_t drain_end_ns;          // when the last boundary was seen complete
    uint64_t longest_call_launch;   // the launch whose timed call was longest
    worker_phased_counters_t counters;
    // The start gap (§6.4 as built): the GPU was idle before the first measured
    // launch, which is never a drain. Only the first launch's query, made once the
    // start event has completed, proves it, by finding the stream finished. This
    // field is the first launch call's return less the start event's record (0
    // without a start gap); the parent subtracts where the start event ran from
    // that return, which bounds the dry time from above and never includes the
    // idle kernel's own run. (A long first call is only a possible start gap; see
    // the fields at the end. The first call is never a drain or a possible drain.)
    uint64_t start_gap_bound_ns;
    uint32_t start_gap;
    // The dev stall's echo (WORKER_PHASED_DEV_STALL); zeros when none ran.
    uint32_t stall_fired;           // 1: it ran
    uint64_t stall_launch;          // the plan launches issued before it
    uint64_t stall_t0_ns;           // CLOCK_MONOTONIC when it began
    uint64_t stall_ns;              // how long it lasted, measured
    uint64_t stall_asked_ns;        // how long it was to last, after the lead sizing
    uint64_t stall_prev_call_ns;    // the launch call that returned just before it
    int64_t  stall_lead;            // the lead when it began; -1 before any lead check
    // The handover as measured, never computed
    // from the anchor's record time plus idle_ms.
    uint64_t start_gap_query_ns;    // the query that proved the start gap began; 0: none
    uint64_t possible_start_gap_t0_ns;   // a possible start gap: the first launch call
    uint64_t possible_start_gap_call_ns; // lasted past the threshold, and by its end the
                                         // start event had completed, with no query
                                         // before it that proved a start gap
    uint64_t start_record_query_ns; // just before the start event's record, the stream
    uint64_t start_record_end_ns;   // query; and when that record call returned
    uint32_t possible_start_gap;    // 1: the call above
    uint32_t idle_pending_at_start; // 1: the idle kernel was still running at that query
} worker_phased_final_t;

_Static_assert(sizeof(worker_phased_final_t) == 368,
               "worker_phased_final_t changed — update Python _PHASED_FINAL_FMT");

#define WORKER_PHASED_ERR_REQUEST   1   // the payload is malformed or out of bounds
#define WORKER_PHASED_ERR_NOT_BOUND 2   // no BIND_LAYOUT before it
#define WORKER_PHASED_ERR_CACHE     3   // a function is not in the module cache
#define WORKER_PHASED_ERR_STEP      4   // a step cannot launch as a RUN would
#define WORKER_PHASED_ERR_MARKER    5   // the marker kernel is unavailable
#define WORKER_PHASED_ERR_RESOURCE  6   // the phased buffer or an event could not be made
#define WORKER_PHASED_ERR_LAUNCH    7   // a launch or memset call failed
#define WORKER_PHASED_ERR_STREAM    8   // the stream or an event reported a failure
#define WORKER_PHASED_ERR_TIMEOUT   9   // no progress within timeout_ms
#define WORKER_PHASED_NONE          0xFFFFFFFFu   // no step or interval

typedef struct {
    int32_t  cuda_status;           // the CUresult, 0 when no CUDA call failed
    uint32_t reason;                // WORKER_PHASED_ERR_*
    uint32_t step;                  // the failing step, or WORKER_PHASED_NONE
    uint32_t interval;              // the interval being issued, or WORKER_PHASED_NONE
    uint64_t launch;                // launches of the plan issued before it
    uint32_t context_reset;         // 1: the worker resets its context next
    uint32_t reserved;              // 0 (the reset's length comes in RESET_DONE)
    char     message[96];           // NUL-terminated
} worker_phased_error_t;

typedef struct {
    uint32_t ok;                    // 1: the context reset succeeded; 0: the worker exits
    uint32_t reset_us;              // how long the reset took
} worker_phased_reset_done_t;

_Static_assert(sizeof(worker_phased_reset_done_t) == 8,
               "worker_phased_reset_done_t changed — update Python _PHASED_RESET_DONE_FMT");
_Static_assert(sizeof(worker_phased_error_t) == 128,
               "worker_phased_error_t changed — update Python _PHASED_ERROR_FMT");

#endif
