#ifndef WORKER_STATE_H
#define WORKER_STATE_H

/* _GNU_SOURCE must come before any system header: glibc exposes
 * `struct ucred` from <sys/socket.h> only with GNU extensions on, and a
 * builder with strict defaults fails on "storage size of '_peer' isn't
 * known". Without it the SO_PEERCRED hardening silently drops out. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "cuda_check.h"
#include "ipc.h"
#include "kbox_protocol.h"
#include "va.h"
#include "vmm.h"
#include "multigpu.h"

#include <cuda.h>
#include <nvrtc.h>
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

/* Caps on the client-supplied length fields of worker_config_t. Without
 * them a client sends func_name_len = UINT32_MAX, malloc(UINT32_MAX + 1)
 * wraps to 0, and ipc_recv_bytes overflows the heap. Each cap is large
 * enough for real use and small enough to make that wrap impossible. */
#define WORKER_MAX_FUNC_NAME_LEN     4096U
#define WORKER_MAX_KERNEL_DATA_LEN   (64U * 1024U * 1024U)   /* 64 MiB */
#define WORKER_MAX_PARAM_BUFFER_LEN  (64U * 1024U * 1024U)   /* 64 MiB */
#define WORKER_MAX_CHUNK_SIZE        (16ULL * 1024U * 1024U * 1024U) /* 16 GiB */

#define CACHE_SIZE 64
#define FNV_OFFSET 0xcbf29ce484222325ULL
#define FNV_PRIME  0x100000001b3ULL

#define MAX_EVENT_POOL 4096

/* The kernel time's ring of event pairs (worker_sync.c, kernel_pair_reserve) */
#define KERNEL_PAIRS 4096

/* How long a release waits for a stream to go idle before it refuses. */
#define RELEASE_IDLE_MS 5000

/* Typed status for placed_release() and persistent_release(): keeps "background
 * stream still running" distinct from an unmap/release failure. */
typedef enum {
    KBOX_RELEASE_OK = 0,
    KBOX_RELEASE_BUSY = 1,
    KBOX_RELEASE_DETACH_FAILED = 2
} kbox_release_rc_t;

#define FIT_NO_CARVEOUT 0xFFFFFFFFu

typedef struct {
    uint64_t hash;
    CUmodule module;
    CUfunction func;      /* cached GetFunction result */
    char func_name[128];  /* function name for func, its first 127 bytes */
    size_t func_name_len; /* the whole name's length and hash, so a longer */
    uint64_t func_name_hash;  /* name never matches its 127-byte prefix */
    uint32_t lru_tick;    /* higher = more recently used */
    int valid;
} cache_entry_t;

/* shape: cluster w, h, d, block x, y, z, dynamic shared memory, and the launch attributes'
 * carveout (FIT_NO_CARVEOUT without one) */
typedef struct {
    CUfunction func;
    unsigned shape[8];
    int n;
    int pending;
} exec_fit_t;

typedef struct {
    /* Cubin module/function LRU cache + fast-path handle */
    cache_entry_t cache[CACHE_SIZE];
    uint32_t lru_clock;
    CUfunction last_func;  /* reused when kernel_data_len == 0 */
    /* last_func's module, so an eviction recognises the fast-path handle's
     * module by it rather than by the entry's func. */
    CUmodule last_func_module;

    /* VMM arenas, bound buffer slots, and placed locality-domain mappings */
    CUmemGenericAllocationHandle handles[WORKER_ARENA_COUNT];
    CUdeviceptr arena_ptrs[WORKER_ARENA_COUNT];
    size_t arena_sizes[WORKER_ARENA_COUNT];
    unsigned char arena_unmapped[WORKER_ARENA_COUNT];
    CUdeviceptr ptrs[MAX_BUFS * 2];
    size_t buf_sizes[MAX_BUFS * 2];
    int count;
    int num_inputs;
    int num_outputs;
    int active;
    /* Placed buffers the parent made on a CUDA locality domain (protocol v15):
     * local_va[i] != 0 marks slot i of ptrs as this worker's mapping of the
     * chunks it imported from the parent's fds. Unmapped (the parent keeps the
     * memory) on the next BIND_LAYOUT and on RELEASE. On several GPUs the mapping
     * is multigpu.c's (mgpu_place, one copy per GPU) and local_size[i] is 0. */
    CUdeviceptr local_va[MAX_BUFS * 2];
    size_t local_size[MAX_BUFS * 2];
    /* Detach/release calls that failed, ever: a mapping that would not detach
     * may still be live, so BIND_LAYOUT and RELEASE answer an error from then
     * on and the parent kills this process before it frees anything. */
    int detach_failures;

    /* Streams and START/END_TIMING window state */
    CUstream stream;
    CUstream bg_stream;  /* WORKER_FLAG_BACKGROUND launches (protocol v8) */
    CUevent timing_start;
    CUevent timing_end;
    int timing_active;
    /* exec_side fits: a START_TIMING window is open until its END_TIMING (whether or not that
     * syncs); while it is, no request writes a cluster fit, and END_TIMING writes them all. */
    int timing_window;

    /* The kernel time (worker_sync.c, kernel_time_report): the ring of event pairs, made once
     * per context; the oldest pair not summed yet and the count of pairs not summed yet; the
     * pair of the launch being made, or -1; whether an open window times its RUNs; the RUNs of
     * the last such window not counted yet; the ms summed and not reported yet; and the
     * launches and windows not timed since the last report. */
    CUevent kernel_ev[KERNEL_PAIRS][2];
    int pair_first;
    int pair_count;
    int pair_slot;
    int window_timed;
    int timing_runs;
    double kernel_ms;
    uint32_t kernel_untimed;

    /* Scratch and L2 eviction / marker kernel state */
    CUdeviceptr scratch_alloc_base;
    CUdeviceptr scratch_ptr;
    size_t scratch_alloc_size;
    /* The read sweep's own buffer. No kernel is ever handed it, so the clean
     * lines it leaves in L2 are lines no kernel can hit. Twice the device L2
     * (at least 256 MiB): one pass evicts everything else. */
    CUdeviceptr l2_read_base;
    size_t l2_read_size;
    CUmodule l2_read_module;
    CUfunction l2_read_func;
    CUfunction l2_demote_func;
    /* The calibration marker (protocol v11, PHASED): one thread writes %globaltimer
     * into the phased buffer. It lives in the L2 helpers' module, so the NVRTC
     * build that runs before the socket appears builds it too. */
    CUfunction marker_func;
    /* NVRTC could not build the sweep for this context: every cold prep answers
     * status 1 without compiling again. Only the NVRTC steps set it (the same
     * source for the same arch fails the same way); a module load or entry lookup
     * depends on the context and is tried again on the next prep. scratch_release
     * (a context reset) clears it, so a failure never outlives the context. */
    int l2_read_failed;

    /* TIME_LAUNCH event pool — pre-allocated pairs of CUevents grown on
       demand. Each per-launch TIME_LAUNCH records the next pair (start,end)
       around its cuLaunchKernel WITHOUT synchronizing the stream. A later
       DRAIN_EVENTS command does one cuStreamSynchronize then reads all
       pending pairs via cuEventElapsedTime and returns the floats to
       Python in one bulk response. */
    CUevent event_pool[MAX_EVENT_POOL * 2];
    int event_pool_alloc;
    int event_count;

    /* PHASED's own device state (protocol v11), created on first use and kept
     * until a context reset destroys it with the rest (phased_release): the
     * phased buffer, the anchor event, up to M + 1 timing-enabled boundary events
     * and a ring of trailing events that are only ever queried, so they are made
     * with CU_EVENT_DISABLE_TIMING, as is the idle kernel's end event. */
    CUdeviceptr phased_buf;
    CUevent phased_anchor;
    CUevent phased_idle_end;
    CUevent phased_bound[WORKER_PHASED_MAX_INTERVALS + 1];
    int phased_bound_alloc;
    CUevent phased_trail[WORKER_PHASED_TRAIL_RING];
    int phased_trail_alloc;
    /* WORKER_PHASED_SIDE_MARKERS: the measured phase's boundary events made
     * timing-disabled, and the high-priority stream whose kbox_marker launches
     * write each boundary's %globaltimer once it has passed. Made on first use,
     * kept, and released with the others. */
    CUevent phased_bound_nt[WORKER_PHASED_MAX_INTERVALS + 1];
    int phased_bound_nt_alloc;
    CUstream phased_side;
    /* the boundary events the request in progress records: phased_bound, or
     * phased_bound_nt with side markers */
    CUevent *phased_bev;

    /* exec_side cluster occupancy cache and fits log fd */
    /* Raised when cluster_fit asks the driver (no answer kept yet), so the RUN that opened a
     * START_TIMING window can move the window's start past that query (timing_window_past_query). */
    int fit_asked;
    exec_fit_t *fits;
    int fits_count;
    int fits_cap;
    /* "<--sock>.fits", which the parent makes (mode 0600) before it spawns an exec_side worker and
     * empties at the start of each run item; -1 when there is none. Each flush writes every cluster
     * shape launched on the domain since the last one, before the reply that ends its request, so an
     * item's file names each shape the item launched (kbox_help('exec_side')); the parent reads each
     * shape once. */
    int fits_fd;

    /* WORKER_REQ_LAUNCH_ATTRS (kbox_protocol.h): the set every launch of the
     * client's kernels carries until a CLEAR. la_off is raised around the
     * worker's own kernels (the PHASED idle kernel), which never carry it. */
    worker_launch_attrs_t la;
    uint32_t la_launches;
    uint32_t la_clustered;
    int la_off;
    int la_limit_saved;       /* the SET changed the persisting limit */
    size_t la_limit_prev;
    int la_l2_touched;        /* a window or a set-aside was set */
    /* The functions whose CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT the set changed, put
     * back to the driver's choice at CLEAR (worker_launch_attrs.c says why). */
    CUfunction *la_carve_funcs;
    size_t la_carve_n;
    size_t la_carve_cap;
    /* A function that kept its carveout raises la_carve_failed, so the next la_clear makes the
     * worker exit, as for the persisting L2, and no later item inherits the split. */
    int la_carve_failed;

    /* Process lifecycle */
    /* --parent-pid: the session that spawned this worker (0: none). A worker
     * whose parent died (SIGTERM skips its atexit stop, SIGKILL, a crash) ends
     * its kernel and exits instead of holding its context until a deadline. */
    pid_t parent_pid;
    volatile sig_atomic_t shutdown;
    /* the listening socket's path, for the exit a dead parent takes */
    char sock_path[256];
} worker_state_t;

extern worker_state_t g_w;

/* kbox_worker_daemon.c (wire framing helpers) */
void send_status(int sock, uint32_t status, float elapsed_ms);
void send_status_pad(int sock, uint32_t status, float elapsed_ms, size_t pad);
int drain_socket_bytes(int sock, uint64_t len);

/* worker_cache.c */
uint64_t fnv1a(const void *data, size_t len);
cache_entry_t *cache_find(uint64_t hash);
void cache_insert(uint64_t hash, CUmodule module);
void cache_clear(void);
CUfunction cache_get_func(uint64_t hash, const char *func_name);
CUfunction cache_peek_func(uint64_t hash, const char *func_name);
cache_entry_t *cache_load(const char *kernel_data, size_t kernel_data_len);
int load_and_get_func(const char *kernel_data, size_t kernel_data_len,
                      const char *func_name, CUfunction *out_func);
CUmodule module_of_func(CUfunction f);

/* worker_arena.c */
int handle_arena_setup(int sock, worker_config_t *cfg, CUdevice dev);
int handle_bind_layout(int sock, worker_config_t *cfg, CUdevice dev);
int placed_release(void);
int persistent_release(void);
int handle_release(int sock);
int context_reset(CUdevice dev, CUcontext *ctx_ptr);

/* worker_uvm.c: after every context the worker makes, whether the driver says, for every
 * /dev/nvidia-uvm file the worker holds, that no kernel reaches its pageable host memory: 1 (with a
 * start line when `say`); else 0 when a file says one does, and -1 when the driver does not answer
 * or no initialised file is found although one was initialised through the worker's ioctl(), each
 * after one refusal line on stderr. 1 under cu_pageable_allowed. */
int worker_host_memory_off(int say);

/* worker_l2.c */
int ensure_l2_read_kernel(CUdevice dev);
int ensure_scratch(uint32_t min_mib);
int ensure_l2_read_buffer(CUdevice dev);
void scratch_zero_and_free(void);
void scratch_release(void);
void scratch_drop_without_sync(void);
int l2_evict_sweep(CUdevice dev);
int handle_l2_flush(int sock, worker_config_t *cfg, CUdevice dev);

/* worker_launch_attrs.c */
void cluster_dims_of(CUfunction func, int *cw, int *ch, int *cd);
CUresult launch_maybe_cluster(
        CUfunction func, unsigned gx, unsigned gy, unsigned gz,
        unsigned bx, unsigned by, unsigned bz, unsigned smem,
        CUstream stream, void **kernel_params, void **extra,
        int cooperative);
CUresult launch_with_cluster(
        CUfunction func, unsigned gx, unsigned gy, unsigned gz,
        unsigned bx, unsigned by, unsigned bz, unsigned smem,
        CUstream stream, void **kernel_params, void **extra,
        int cooperative, int cw, int ch, int cd);
void la_carveout_reset(void);
void la_carveout_drop(void);
int la_disconnect(CUdevice dev, CUcontext *ctx_ptr);
int handle_launch_attrs(int sock, const worker_config_t *cfg, CUdevice dev,
                        CUcontext *ctx_ptr);
void exec_fits_open(const char *sock_path);
void exec_fits_open_path(const char *path);
void exec_fits_forget(void);
void exec_fits_flush(void);
void exec_fits_drop(void);
CUresult cluster_fit_ahead(CUfunction func, unsigned gx, unsigned gy, unsigned gz,
                           unsigned bx, unsigned by, unsigned bz, unsigned smem,
                           CUstream stream, int cooperative);
int timing_window_open(void);
void timing_window_past_query(int opened);

/* worker_sync.c */
int parent_gone(void);
CUresult stream_idle_within(CUstream st, uint32_t timeout_ms);
int wait_stream(CUstream st, uint32_t timeout_ms, CUdevice dev, CUcontext *ctx_ptr);
uint32_t wait_status(int rc);
int sync_stream(uint32_t timeout_ms, CUdevice dev, CUcontext *ctx_ptr);
int sync_all_streams(uint32_t timeout_ms, CUdevice dev, CUcontext *ctx_ptr);
int handle_sync(int sock, worker_config_t *cfg, CUdevice dev, CUcontext *ctx_ptr);
int handle_stop_background(int sock, const worker_config_t *cfg,
                           CUdevice dev, CUcontext *ctx_ptr);
int handle_read_replica(int sock, const worker_config_t *cfg,
                        CUdevice dev, CUcontext *ctx_ptr);
float timing_get_elapsed(void);
void kernel_pairs_sum(int all_done);
void kernel_pair_reserve(int timed);
void kernel_pair_open(void);
void kernel_pair_close(CUresult launch_rc);
void window_drop(void);
float kernel_time_report(void);
void timing_new_client(void);
void kernel_pairs_destroy(void);
int handle_start_timing(int sock, worker_config_t *cfg, CUdevice dev, CUcontext *ctx_ptr);
int handle_end_timing(int sock, worker_config_t *cfg, CUdevice dev, CUcontext *ctx_ptr);
CUresult release_streams_idle(uint32_t timeout_ms);
int handle_drain_events(int sock, worker_config_t *cfg, CUdevice dev, CUcontext *ctx_ptr);
int handle_profile_control(int sock, worker_config_t *cfg,
                           CUdevice dev, CUcontext *ctx_ptr, int enable);

/* worker_run.c */
int handle_run(int sock, worker_config_t *cfg, CUdevice dev, CUcontext *ctx_ptr);

/* worker_phased.c */
void phased_release(void);
void phased_drop_without_sync(void);
int handle_load(int sock, worker_config_t *cfg);
int handle_phased(int sock, worker_config_t *cfg, CUdevice dev, CUcontext *ctx_ptr);

#endif /* WORKER_STATE_H */
