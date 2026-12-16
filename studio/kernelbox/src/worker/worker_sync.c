#include "worker_state.h"

#include <cudaProfiler.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(__i386__)
#define KBOX_CPU_PAUSE() __builtin_ia32_pause()
#elif defined(__aarch64__) || defined(__arm__)
#define KBOX_CPU_PAUSE() __asm__ __volatile__("yield" ::: "memory")
#else
#define KBOX_CPU_PAUSE() ((void)0)
#endif

int parent_gone(void) {
    return g_w.parent_pid > 0 && kill(g_w.parent_pid, 0) != 0 && errno == ESRCH;
}

static int64_t elapsed_ns_since(struct timespec t0) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (int64_t)(now.tv_sec - t0.tv_sec) * 1000000000LL +
           (int64_t)(now.tv_nsec - t0.tv_nsec);
}

/* Is ``st`` idle within ``timeout_ms``? CUDA_SUCCESS = yes; else the
 * CUresult that stopped the wait (CUDA_ERROR_NOT_READY at the deadline).
 * A bounded poll, never cuStreamSynchronize: a background kernel that
 * polls a flag nobody sets would block forever. No context reset either:
 * the parent kills this process instead. */
CUresult stream_idle_within(CUstream st, uint32_t timeout_ms) {
    if (!st) return CUDA_SUCCESS;
    struct timespec t0;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (;;) {
        CUresult qr = cuStreamQuery(st);
        if (qr != CUDA_ERROR_NOT_READY) return qr;
        int64_t elapsed_ms = elapsed_ns_since(t0) / 1000000LL;
        if (elapsed_ms >= (int64_t)timeout_ms) return qr;
        struct timespec sl = {0, 100 * 1000};  /* 100 us */
        nanosleep(&sl, NULL);
    }
}

/* wait_stream's deadline-bounded poll (timeout_ms 0: no deadline, for a session worker). Returns 0
 * once cuStreamQuery stops answering NOT_READY, with its answer in *qr_out (CUDA_SUCCESS or the
 * stream's error, which wait_stream handles); WORKER_STATUS_TIMEOUT at the deadline, after a
 * context reset; or -1 when that reset fails. A dead parent makes the worker exit here. */
static int wait_stream_poll(CUstream st, uint32_t timeout_ms, CUdevice dev,
                            CUcontext *ctx_ptr, CUresult *qr_out) {
    struct timespec t0;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    /* timeout_ms 0 here: a session worker's unbounded wait */
    const int64_t budget_ns = timeout_ms
        ? (int64_t)timeout_ms * 1000000LL : INT64_MAX;
    /* Busy-poll first. A short kernel (the repeat path launches
       one 10-50 us kernel per RUN) finishes long before the first
       100 us nanosleep returns; the sleep alone made a launch cost
       ~200 us on B300 (timer slack, wake-up). Spinning for up to
       WAIT_SPIN_NS keeps one core busy for at most that long per
       RUN and answers a short kernel within a few microseconds. */
    const int64_t WAIT_SPIN_NS = 2000000LL;  /* 2 ms */
    CUresult qr = CUDA_ERROR_NOT_READY;
    for (;;) {
        int64_t elapsed_ns = elapsed_ns_since(t0);
        if (elapsed_ns >= WAIT_SPIN_NS || elapsed_ns >= budget_ns)
            break;
        qr = cuStreamQuery(st);
        if (qr != CUDA_ERROR_NOT_READY) break;
        KBOX_CPU_PAUSE();
    }
    int64_t parent_check_ns = 1000000000LL;   /* once a second */
    while (qr == CUDA_ERROR_NOT_READY) {
        /* Signed arithmetic: when the poll crosses a second boundary
           now.tv_nsec < t0.tv_nsec, so the nsec term is negative. The
           prior unsigned cast turned that into a huge value and fired a
           spurious timeout (-> needless context reset). */
        int64_t elapsed_ns = elapsed_ns_since(t0);
        if (elapsed_ns >= parent_check_ns) {
            parent_check_ns = elapsed_ns + 1000000000LL;
            if (parent_gone()) {
                /* Nobody is left to answer, and a context reset
                   can wait on a kernel that never yields (a
                   tight clock64 loop kept it busy past 4 s on
                   the B300). Exit instead: the driver tears
                   down a dead process's context and its kernel,
                   as it does for the watchdog's SIGKILL. */
                fprintf(stderr, "[worker] Parent %d is gone mid-launch, "
                        "exiting\n", (int)g_w.parent_pid);
                if (g_w.sock_path[0]) unlink(g_w.sock_path);
                _exit(3);
            }
        }
        if (elapsed_ns >= budget_ns
            /* once more: a worker descheduled after a NOT_READY wakes past the
               deadline, and a fault meanwhile must not read as a timeout (#1802) */
            && (qr = cuStreamQuery(st)) == CUDA_ERROR_NOT_READY) {
            fprintf(stderr,
                    "[worker] Stream sync timeout after %u ms\n",
                    timeout_ms);
            /* Timeout — poison the context so the next command
               restarts fresh instead of inheriting a stuck stream. */
            if (context_reset(dev, ctx_ptr) != 0) return -1;
            return WORKER_STATUS_TIMEOUT;
        }
        if (qr != CUDA_ERROR_NOT_READY) break;
        struct timespec sl = {0, 100 * 1000};  /* 100 μs */
        nanosleep(&sl, NULL);
        qr = cuStreamQuery(st);
    }
    *qr_out = qr;
    return 0;
}

int wait_stream(CUstream st, uint32_t timeout_ms, CUdevice dev, CUcontext *ctx_ptr) {
    if (!st) return 0;

    CUresult qr = CUDA_ERROR_NOT_READY;

    /* Short spin for sub-microsecond completions (most common). */
    for (int spin = 0; spin < 100; spin++) {
        qr = cuStreamQuery(st);
        if (qr != CUDA_ERROR_NOT_READY) break;
        KBOX_CPU_PAUSE();
    }

    if (qr == CUDA_ERROR_NOT_READY) {
        if (timeout_ms == 0 && g_w.parent_pid <= 0) {
            /* Legacy unbounded path — caller explicitly opted out of
               the deadline, block indefinitely. A session worker (one
               with a --parent-pid) polls instead, below, with no
               deadline: a blocking synchronize could never notice its
               parent die. */
            qr = cuStreamSynchronize(st);
        } else {
            int prc = wait_stream_poll(st, timeout_ms, dev, ctx_ptr, &qr);
            if (prc != 0) return prc;
        }
    }

    if (qr == CUDA_SUCCESS) {
        /* cuStreamQuery does NOT drain the device printf FIFO. Both
           completion paths above can report success while the driver has
           yet to format kernel printf output to stdout; it then surfaces
           at some LATER driver call, after the caller has read our reply
           and taken its capture (measured ~1 s late on B300). A
           synchronize on an already-idle stream costs microseconds and
           does the drain. stdout is unbuffered (setvbuf in main), so the
           bytes reach the pipe before the reply goes out. */
        qr = cuStreamSynchronize(st);
        if (qr == CUDA_SUCCESS)
            return 0;
    }

    const char *name = NULL;
    cuGetErrorName(qr, &name);
    /* numeric code too: the QuickRunCUDA compat CLI relays it as the
     * legacy "error = NNN" harness contract */
    fprintf(stderr, "[worker] Stream failure: %s (%d)\n",
            name ? name : "?", (int)qr);

    if (context_reset(dev, ctx_ptr) != 0)
        return -1;
    return 1;
}

/* The reply status of a failed stream wait: its own for a missed deadline, else 1. */
uint32_t wait_status(int rc) {
    return rc == WORKER_STATUS_TIMEOUT ? WORKER_STATUS_TIMEOUT : 1;
}

/* The worker's kernel time (docs/BATCH_ENVELOPE_TIMING.md, gpu_active_s): kernel execution plus
 * launch latency. It rides in the replies of requests that set WORKER_FLAG_KERNEL_TIME: a
 * synchronous RUN's float, and the four bytes after the reply of a SYNC or of an END_TIMING that
 * syncs (kernel_time_report).
 *
 * Each foreground RUN that sets the flag, outside a START_TIMING window, is timed by an event pair
 * recorded right around its driver launch call, from a ring of KERNEL_PAIRS whose events are made
 * once per context. The GPU completes the start event before it starts the kernel, so a pair
 * measures the kernel plus its launch latency: about 10 us a launch on an L4 (2026-12-02). A
 * wait on g_w.stream sums the pairs, and a full ring sums the ones finished
 * without waiting. A window times its own RUNs instead: once it is closed and a wait has finished
 * it, its elapsed time is added (window_settle). A window read while still open (a SYNC before
 * its END_TIMING) stops timing them: its RUNs so far go untimed, and the later ones get pairs.
 * What cannot be timed (a ring full of unfinished pairs, an event that cannot be made or read, a
 * window dropped before it was read, a negative elapsed time, a TIME_LAUNCH RUN) counts in
 * g_w.kernel_untimed, so the report says unknown rather than too little. Background RUNs add
 * nothing. Each connection starts the count over (timing_new_client). */

/* Pair i's time into g_w.kernel_ms, or untimed. */
static void kernel_pair_sum(int i) {
    float ms = 0;
    if (kbox_cu_event_elapsed_time(&ms, g_w.kernel_ev[i][0], g_w.kernel_ev[i][1]) == CUDA_SUCCESS && ms >= 0)
        g_w.kernel_ms += ms;
    else
        g_w.kernel_untimed++;
}

/* Sum the recorded pairs, oldest first: every one after a wait on g_w.stream has finished them
 * (all_done), else only those whose end has passed, without waiting. */
void kernel_pairs_sum(int all_done) {
    while (g_w.pair_count > 0) {
        int i = g_w.pair_first;
        if (!all_done && cuEventQuery(g_w.kernel_ev[i][1]) != CUDA_SUCCESS)
            break;
        kernel_pair_sum(i);
        g_w.pair_first = (i + 1) % KERNEL_PAIRS;
        g_w.pair_count--;
    }
    if (g_w.pair_count == 0)
        g_w.pair_first = 0;             /* start over at the events made first */
}

/* Before a RUN's launch: the pair for it when it is `timed` (a foreground RUN outside a window). */
void kernel_pair_reserve(int timed) {
    g_w.pair_slot = -1;
    if (!timed)
        return;
    if (g_w.pair_count == KERNEL_PAIRS)
        kernel_pairs_sum(0);
    if (g_w.pair_count == KERNEL_PAIRS) {   /* every pair still running: the last resort */
        g_w.kernel_untimed++;
        return;
    }
    int i = (g_w.pair_first + g_w.pair_count) % KERNEL_PAIRS;
    for (int k = 0; k < 2; k++)
        if (!g_w.kernel_ev[i][k] && cuEventCreate(&g_w.kernel_ev[i][k], CU_EVENT_DEFAULT) != CUDA_SUCCESS) {
            g_w.kernel_ev[i][k] = NULL;
            g_w.kernel_untimed++;
            return;
        }
    g_w.pair_slot = i;
}

/* Right before the driver's launch call (launch_with_cluster), after the launch's own host calls:
 * the pair's start, so the pair holds no host work, only the kernel and its launch latency. */
void kernel_pair_open(void) {
    if (g_w.pair_slot >= 0 && cuEventRecord(g_w.kernel_ev[g_w.pair_slot][0], g_w.stream) != CUDA_SUCCESS) {
        g_w.kernel_untimed++;
        g_w.pair_slot = -1;
    }
}

/* After the launch: the pair's end. A launch that failed ran nothing, so its pair is dropped. */
void kernel_pair_close(CUresult launch_rc) {
    int i = g_w.pair_slot;
    g_w.pair_slot = -1;
    if (i < 0 || launch_rc != CUDA_SUCCESS)
        return;
    if (cuEventRecord(g_w.kernel_ev[i][1], g_w.stream) != CUDA_SUCCESS) {
        g_w.kernel_untimed++;
        return;
    }
    g_w.pair_count++;
}

/* After a wait on g_w.stream: a closed window's elapsed time, once. */
static void window_settle(void) {
    if (g_w.timing_runs == 0 || g_w.window_timed)
        return;
    float ms = 0;
    if (g_w.timing_active == 2 && g_w.timing_start && g_w.timing_end
            && kbox_cu_event_elapsed_time(&ms, g_w.timing_start, g_w.timing_end) == CUDA_SUCCESS && ms >= 0)
        g_w.kernel_ms += ms;
    else                                /* a missing event or a stale window: never a number */
        g_w.kernel_untimed++;
    g_w.timing_runs = 0;
}

/* A window whose RUNs can no longer be counted (started again, read while open, or released
 * before a wait finished it): they go untimed. */
void window_drop(void) {
    if (g_w.timing_runs)
        g_w.kernel_untimed++;
    g_w.timing_runs = 0;
}

/* At every wait on g_w.stream that finished: the pairs and a closed window. */
static void kernel_time_settle(void) {
    kernel_pairs_sum(1);
    window_settle();
}

/* The kernel time since the last report, for a reply that carries it: its ms, or -1 when a launch
 * or window in it went untimed. Both totals start over. */
float kernel_time_report(void) {
    float report = g_w.kernel_untimed ? -1.0f : (float)g_w.kernel_ms;
    g_w.kernel_ms = 0;
    g_w.kernel_untimed = 0;
    return report;
}

/* After a new client's handshake: no START_TIMING window is open, and the kernel-time count
 * starts at 0. What the last client left (a pooled worker's earlier session, say) is dropped:
 * its unreported time with its pending pairs, and a window it left open, whose held-back fits
 * the next request drops (exec_fits_drop). */
void timing_new_client(void) {
    g_w.timing_active = 0;
    g_w.timing_window = 0;
    g_w.pair_first = g_w.pair_count = 0;
    g_w.window_timed = 0;
    g_w.timing_runs = 0;
    g_w.kernel_ms = 0;
    g_w.kernel_untimed = 0;
}

/* With the context: its events go, and a new context makes them again. */
void kernel_pairs_destroy(void) {
    for (int i = 0; i < KERNEL_PAIRS; i++)
        for (int k = 0; k < 2; k++)
            if (g_w.kernel_ev[i][k]) {
                cuEventDestroy(g_w.kernel_ev[i][k]);
                g_w.kernel_ev[i][k] = NULL;
            }
}

/* A synchronous RUN waits for the MAIN stream only: a background kernel
 * launched beside it keeps running (that is the point of it). */
int sync_stream(uint32_t timeout_ms, CUdevice dev, CUcontext *ctx_ptr) {
    int rc = wait_stream(g_w.stream, timeout_ms, dev, ctx_ptr);
    if (rc == 0)
        kernel_time_settle();
    if (rc == 0 && mgpu_wait(0) != CUDA_SUCCESS) return 1;
    return rc;
}

/* WORKER_REQ_SYNC joins BOTH streams: the client stops its background
 * kernel (a flag it polls) and then asks for this. */
int sync_all_streams(uint32_t timeout_ms, CUdevice dev, CUcontext *ctx_ptr) {
    int rc = wait_stream(g_w.stream, timeout_ms, dev, ctx_ptr);
    if (rc != 0) return rc;
    kernel_time_settle();
    rc = wait_stream(g_w.bg_stream, timeout_ms, dev, ctx_ptr);
    if (rc == 0 && mgpu_sync() != CUDA_SUCCESS) return 1;
    return rc;
}

int handle_stop_background(int sock, const worker_config_t *cfg,
                           CUdevice dev, CUcontext *ctx_ptr) {
    if (!g_w.active || cfg->n >= (uint32_t)g_w.num_outputs) {
        send_status(sock, 1, 0);
        return 1;
    }
    int idx = g_w.num_inputs + (int)cfg->n;
    if (!g_w.stream) cuStreamCreate(&g_w.stream, 0);
    CUresult rc = cuMemsetD8Async(g_w.ptrs[idx], 1, g_w.buf_sizes[idx], g_w.stream);
    if (rc == CUDA_SUCCESS)
        rc = mgpu_clear(g_w.ptrs[idx], g_w.buf_sizes[idx], 1, 0);
    /* Background streams may poll these bytes indefinitely, so join only
       the main streams that deliver the flag. */
    int status = rc == CUDA_SUCCESS ? sync_stream(cfg->timeout_ms, dev, ctx_ptr) : 1;
    send_status(sock, status != 0, 0);
    return status;
}

/* WORKER_REQ_READ_REPLICA (v14): one byte range of output n's copy on GPU
 * grid[0]. These return -1, and the worker exits: a count past the cap,
 * because the client would wait for bytes this reply cannot frame; a zero
 * count, a malformed request that no client sends; and a failed stream wait
 * whose context reset failed too, after the padded status 1. Every other
 * refusal answers status 1 with the zeros the client reads. */
int handle_read_replica(int sock, const worker_config_t *cfg,
                        CUdevice dev, CUcontext *ctx_ptr) {
    size_t bytes = cfg->grid[1];
    if (bytes == 0 || bytes > WORKER_MAX_REPLICA_READ) {
        fprintf(stderr, "[worker] READ_REPLICA of %zu bytes is outside 1..%u\n",
                bytes, WORKER_MAX_REPLICA_READ);
        send_status(sock, 1, 0);
        return -1;
    }
    int gpu = (int)cfg->grid[0];
    size_t off = cfg->chunk_size;
    int idx = g_w.num_inputs + (int)cfg->n;
    /* unsigned compare: a field past INT_MAX is no negative GPU index */
    if (!g_w.active || cfg->n >= (uint32_t)g_w.num_outputs || cfg->grid[0] >= (uint32_t)mgpu_count()
            || off > g_w.buf_sizes[idx] || bytes > g_w.buf_sizes[idx] - off) {
        send_status_pad(sock, 1, 0, bytes);
        return 1;
    }
    if (!g_w.stream) cuStreamCreate(&g_w.stream, 0);
    /* The launches before this read are joined first: the primary stream,
     * then the helpers' foreground streams. A background stream is left
     * running, as SYNC without its stop would. */
    int status = sync_stream(cfg->timeout_ms, dev, ctx_ptr);
    if (status == 0 && (cfg->flags & WORKER_FLAG_REPLICATE) && mgpu_copy() != CUDA_SUCCESS)
        status = 1;
    char *host = status == 0 ? malloc(bytes) : NULL;
    if (status == 0 && !host) status = 1;
    if (status == 0) {
        CUdeviceptr at = g_w.ptrs[idx] + (CUdeviceptr)gpu * MGPU_STRIDE + off;
        CUresult rc = cuMemcpyDtoH(host, at, bytes);
        if (rc != CUDA_SUCCESS) {
            const char *name = NULL;
            cuGetErrorName(rc, &name);
            fprintf(stderr, "[worker] READ_REPLICA of output %u on GPU %d: %s\n",
                    cfg->n, gpu, name ? name : "unknown");
            status = 1;
        }
    }
    if (status != 0) {
        free(host);
        send_status_pad(sock, 1, 0, bytes);
        /* -1: the context reset failed, so the worker exits, as every other handler's does */
        return status == -1 ? -1 : 1;
    }
    send_status(sock, 0, 0);
    int sent = ipc_send_bytes(sock, host, bytes);
    free(host);
    return sent == 0 ? 0 : -3;
}

static int timing_read_elapsed(float *ms_out) {
    float elapsed_ms = 0.0f;
    int rc = 0;
    if (g_w.window_timed) {             /* read while open: its RUNs so far can never be counted, */
        window_drop();                  /* and its later ones get their own pairs */
        g_w.window_timed = 0;
    }
    if (g_w.timing_active == 2 && g_w.timing_start && g_w.timing_end) {
        if (kbox_cu_event_elapsed_time(&elapsed_ms, g_w.timing_start, g_w.timing_end) != CUDA_SUCCESS)
            rc = -1;
        g_w.timing_active = 0;
    }
    *ms_out = elapsed_ms;
    return rc;
}

float timing_get_elapsed(void) {
    float elapsed_ms = 0.0f;
    (void)timing_read_elapsed(&elapsed_ms);
    return elapsed_ms;
}

/* The four bytes after the reply of a SYNC, or of an END_TIMING that syncs, that sets
 * WORKER_FLAG_KERNEL_TIME: the kernel-time report (le float). An error reply carries four zero
 * bytes in its place, so the client never desyncs. */
static void send_kernel_time(int sock) {
    float report = kernel_time_report();
    ipc_send_bytes(sock, &report, sizeof(report));
}

int handle_sync(int sock, worker_config_t *cfg, CUdevice dev, CUcontext *ctx_ptr) {
    int report = (cfg->flags & WORKER_FLAG_KERNEL_TIME) != 0;
    int rc = sync_all_streams(cfg->timeout_ms, dev, ctx_ptr);
    if (rc == -1) {
        send_status_pad(sock, 1, 0, report ? 4 : 0);
        return -1;
    }
    if (rc != 0) {
        send_status_pad(sock, wait_status(rc), 0, report ? 4 : 0);
        return 1;
    }
    float elapsed_ms = 0.0f;
    if (timing_read_elapsed(&elapsed_ms) != 0) {
        send_status_pad(sock, 1, 0, report ? 4 : 0);
        return 1;
    }
    send_status(sock, 0, elapsed_ms);
    if (report)
        send_kernel_time(sock);
    return 0;
}

int handle_start_timing(int sock, worker_config_t *cfg, CUdevice dev, CUcontext *ctx_ptr) {
    if (!g_w.stream)
        cuStreamCreate(&g_w.stream, 0);

    if (cfg->flags & WORKER_FLAG_SYNC) {
        int rc = sync_stream(cfg->timeout_ms, dev, ctx_ptr);
        if (rc != 0) {
            send_status(sock, wait_status(rc), 0);
            return rc;
        }
    }

    if (!g_w.timing_start)
        cuEventCreate(&g_w.timing_start, CU_EVENT_DEFAULT);
    /* the window before, unless it was counted: its events are about to be recorded again */
    window_settle();
    window_drop();
    cuEventRecord(g_w.timing_start, g_w.stream);
    g_w.timing_active = 1;
    g_w.timing_window = 1;
    g_w.window_timed = 1;
    send_status(sock, 0, 0);
    return 0;
}

int handle_end_timing(int sock, worker_config_t *cfg, CUdevice dev, CUcontext *ctx_ptr) {
    if (!g_w.stream)
        cuStreamCreate(&g_w.stream, 0);

    if (!g_w.timing_end)
        cuEventCreate(&g_w.timing_end, CU_EVENT_DEFAULT);
    cuEventRecord(g_w.timing_end, g_w.stream);
    if (g_w.timing_active >= 1)
        g_w.timing_active = 2;
    exec_fits_flush();                  /* the window's fits, after its end event */
    g_w.timing_window = 0;
    g_w.window_timed = 0;               /* its RUNs are counted at the next wait (window_settle) */

    float elapsed_ms = 0;
    if (cfg->flags & WORKER_FLAG_SYNC) {
        int report = (cfg->flags & WORKER_FLAG_KERNEL_TIME) != 0;
        int rc = sync_stream(cfg->timeout_ms, dev, ctx_ptr);
        if (rc != 0) {
            send_status_pad(sock, wait_status(rc), 0, report ? 4 : 0);
            return rc;
        }
        if (timing_read_elapsed(&elapsed_ms) != 0) {
            send_status_pad(sock, 1, 0, report ? 4 : 0);
            return 1;
        }
        send_status(sock, 0, elapsed_ms);
        if (report)
            send_kernel_time(sock);
        return 0;
    }

    send_status(sock, 0, elapsed_ms);
    return 0;
}

/* Are both streams idle (a background kernel included)? CUDA_SUCCESS =
 * yes; else the CUresult that stopped the wait (see stream_idle_within). */
CUresult release_streams_idle(uint32_t timeout_ms) {
    CUresult qr = stream_idle_within(g_w.stream, timeout_ms);
    if (qr != CUDA_SUCCESS) return qr;
    return stream_idle_within(g_w.bg_stream, timeout_ms);
}

static void send_drain_error(int sock, uint32_t status, uint32_t expected) {
    float zero_f = 0.0f;
    ipc_send_bytes(sock, &status, sizeof(status));
    ipc_send_bytes(sock, &zero_f, sizeof(zero_f));
    if (expected == 0) return;
    float *pad = (float *)calloc(expected, sizeof(float));
    if (pad) {
        ipc_send_bytes(sock, pad, sizeof(float) * expected);
        free(pad);
    } else {
        for (uint32_t i = 0; i < expected; i++)
            ipc_send_bytes(sock, &zero_f, sizeof(zero_f));
    }
}

int handle_drain_events(int sock, worker_config_t *cfg, CUdevice dev, CUcontext *ctx_ptr) {
    /* Protocol: `cfg->n` carries `expected_count` = how many float32
       elapsed values the client is prepared to read. The response
       payload is ALWAYS exactly `expected_count * 4` bytes (zero-padded
       on error or count mismatch) so the client's `recv_extra` budget
       matches the wire format unconditionally. The status byte and the
       elapsed_ms=actual_count float in the header let the client tell
       success from a zero-padded failure. */
    uint32_t expected = cfg->n;
    int n = g_w.event_count;

    /* A legitimate drain never expects more than the event pool can hold.
       Reject an over-large count up front instead of calloc()'ing (and
       writing) up to expected*4 bytes — a protocol-level DoS footgun. */
    if (expected > MAX_EVENT_POOL) {
        /* Protocol violation: a conformant client never asks for more than the
           pool can hold. We will NOT emit the contractual expected_count*4 byte
           payload here (that's the DoS we're avoiding), so the socket framing is
           now inconsistent — return -1, which EXITS the daemon (main() treats
           rc<0 other than -2/-3 as fatal; there is no close-connection-only
           code), rather than leave a payload-expecting client blocked on a
           read that never comes. A full respawn is acceptable for a
           protocol-violating client. */
        fprintf(stderr,
                "[worker] DRAIN expected_count %u exceeds MAX_EVENT_POOL %d — "
                "closing connection\n", expected, MAX_EVENT_POOL);
        uint32_t status = 1;
        float zero_f = 0.0f;
        ipc_send_bytes(sock, &status, sizeof(status));
        ipc_send_bytes(sock, &zero_f, sizeof(zero_f));
        return -1;
    }

    /* Single bulk synchronize covers ALL pending TIME_LAUNCH pairs. */
    int rc = sync_stream(cfg->timeout_ms, dev, ctx_ptr);

    /* Always reset the pool counter so future batches start clean.
       On sync error the previously-pooled event handles are still
       valid (cuEventRecord can be re-called), so we keep the allocated
       CUevent objects; we just forget about the old contents. */
    g_w.event_count = 0;

    if (rc != 0) {
        send_drain_error(sock, wait_status(rc), expected);
        return rc == -1 ? -1 : 1;
    }

    /* Compute all elapsed values BEFORE sending the reply header so an OOM or
     * cuEventElapsedTime error never lands behind status=0. */
    float *payload = NULL;
    int report = (n < (int)expected) ? n : (int)expected;
    int timed_ok = 1;
    if (expected > 0) {
        payload = (float *)calloc(expected, sizeof(float));
        if (!payload) {
            timed_ok = 0;
        } else {
            for (int i = 0; i < report; i++) {
                CUresult erc = kbox_cu_event_elapsed_time(&payload[i],
                                                          g_w.event_pool[i * 2],
                                                          g_w.event_pool[i * 2 + 1]);
                if (erc != CUDA_SUCCESS) {
                    const char *name = NULL;
                    cuGetErrorName(erc, &name);
                    fprintf(stderr, "[worker] DRAIN_EVENTS elapsed failed at pair %d: %s\n",
                            i, name ? name : "?");
                    timed_ok = 0;
                    break;
                }
            }
        }
    }

    if (!timed_ok) {
        free(payload);
        send_drain_error(sock, 1, expected);
        return 1;
    }

    uint32_t status = 0;
    float count_f = (float)n;
    ipc_send_bytes(sock, &status, sizeof(status));
    ipc_send_bytes(sock, &count_f, sizeof(count_f));
    if (expected > 0) {
        ipc_send_bytes(sock, payload, sizeof(float) * expected);
        free(payload);
    }
    return 0;
}

int handle_profile_control(int sock, worker_config_t *cfg,
                           CUdevice dev, CUcontext *ctx_ptr,
                           int enable) {
    if (!ctx_ptr || !*ctx_ptr) {
        fprintf(stderr, "[worker] profiler control requested without CUDA context\n");
        send_status(sock, 1, 0);
        return 1;
    }
    cuCtxSetCurrent(*ctx_ptr);
    if (cfg->flags & WORKER_FLAG_SYNC) {
        int rc = sync_stream(cfg->timeout_ms, dev, ctx_ptr);
        if (rc != 0) {
            send_status(sock, wait_status(rc), 0);
            return rc;
        }
    }
    CUresult err = enable ? cuProfilerStart() : cuProfilerStop();
    if (err != CUDA_SUCCESS) {
        const char *name = NULL;
        cuGetErrorName(err, &name);
        fprintf(stderr, "[worker] cuProfiler%s failed: %s\n",
                enable ? "Start" : "Stop", name ? name : "?");
        send_status(sock, 1, 0);
        return 1;
    }
    send_status(sock, 0, 0);
    return 0;
}
