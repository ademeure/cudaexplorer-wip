#include "worker_state.h"
#include "kparams.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* ---- WORKER_REQ_LOAD and WORKER_REQ_PHASED (protocol v11) ------------------
 * docs/design/PHASED_TIMING.md §6.2 is the contract; kbox_protocol.h has the
 * wire layout. Host times are CLOCK_MONOTONIC, the clock Python's
 * time.monotonic reads, so the parent can put them on its own axis. */

static uint64_t mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void load_reply(int sock, uint32_t status, float ms, const uint32_t *states, uint32_t n) {
    send_status(sock, status, ms);
    if (n) ipc_send_bytes(sock, states, (size_t)n * sizeof(uint32_t));
}

static void phased_drop_events(void) {
    for (int i = 0; i < g_w.phased_bound_alloc; i++) {
        if (g_w.phased_bound[i]) cuEventDestroy(g_w.phased_bound[i]);
        g_w.phased_bound[i] = NULL;
    }
    g_w.phased_bound_alloc = 0;
    for (int i = 0; i < g_w.phased_bound_nt_alloc; i++) {
        if (g_w.phased_bound_nt[i]) cuEventDestroy(g_w.phased_bound_nt[i]);
        g_w.phased_bound_nt[i] = NULL;
    }
    g_w.phased_bound_nt_alloc = 0;
    g_w.phased_bev = g_w.phased_bound;
    if (g_w.phased_side) {
        cuStreamDestroy(g_w.phased_side);
        g_w.phased_side = NULL;
    }
    for (int i = 0; i < g_w.phased_trail_alloc; i++) {
        if (g_w.phased_trail[i]) cuEventDestroy(g_w.phased_trail[i]);
        g_w.phased_trail[i] = NULL;
    }
    g_w.phased_trail_alloc = 0;
    if (g_w.phased_anchor) {
        cuEventDestroy(g_w.phased_anchor);
        g_w.phased_anchor = NULL;
    }
    if (g_w.phased_idle_end) {
        cuEventDestroy(g_w.phased_idle_end);
        g_w.phased_idle_end = NULL;
    }
}

/* Destroy PHASED's events and buffer; a later PHASED request creates them
 * again. Called before the context they belong to is destroyed. */
void phased_release(void) {
    phased_drop_events();
    if (g_w.phased_buf) {
        /* Zeroed first, as the scratch is (scratch_zero_and_free): its records hold a run's
         * timings. Every stream of every GPU is waited for first, so a NO_SYNC run's kernel
         * cannot write a record after the clear. Best effort after a fault, when the context is
         * about to be destroyed. */
        if (cuCtxSynchronize() == CUDA_SUCCESS && mgpu_sync() == CUDA_SUCCESS
                && cuMemsetD8(g_w.phased_buf, 0, WORKER_PHASED_BUF_BYTES) == CUDA_SUCCESS)
            (void)cuCtxSynchronize();
        cuMemFree(g_w.phased_buf);
        g_w.phased_buf = 0;
    }
}

void phased_drop_without_sync(void) {
    /* context_reset() destroys the possibly faulted context right after this:
     * release host/event handles we can drop locally and clear phased_buf
     * without synchronizing or calling cuMemsetD8/cuMemFree on the dead context. */
    phased_drop_events();
    g_w.phased_buf = 0;
}

/* LOAD: put a cubin in the module cache RUN uses and force each named
 * function's code to load, so no later launch waits for a lazy load (the
 * driver defers a function's code to its first launch by default). The reply
 * is the status and one state per name on every path that knows the count. */
int handle_load(int sock, worker_config_t *cfg) {
    uint32_t n = cfg->n;
    uint64_t payload = (uint64_t)cfg->func_name_len + cfg->kernel_data_len;
    if (n > WORKER_LOAD_MAX_FUNCS) {
        /* The client then expects more states than a LOAD may name, and this
         * worker will not write a count it refuses to trust, so the stream
         * cannot stay framed: exit, as DRAIN does for an over-large count. */
        fprintf(stderr, "[worker] LOAD: %u function names, at most %d\n",
                n, WORKER_LOAD_MAX_FUNCS);
        send_status(sock, 1, 0);
        return -1;
    }
    uint32_t states[WORKER_LOAD_MAX_FUNCS];
    for (uint32_t i = 0; i < n; i++) states[i] = WORKER_LOAD_FAILED;
    char *names = malloc((size_t)cfg->func_name_len + 1);
    char *data = malloc((size_t)cfg->kernel_data_len + 1);
    if (!names || !data) {
        free(names); free(data);
        if (drain_socket_bytes(sock, payload) != 0) return -3;
        load_reply(sock, 1, 0, states, n);
        return 1;
    }
    if (ipc_recv_bytes(sock, names, cfg->func_name_len) != 0 ||
        ipc_recv_bytes(sock, data, cfg->kernel_data_len) != 0) {
        free(names); free(data);
        return -3;
    }
    names[cfg->func_name_len] = '\0';
    data[cfg->kernel_data_len] = '\0';

    /* The table holds exactly n names, each ending in one NUL byte. */
    const char *name_at[WORKER_LOAD_MAX_FUNCS];
    uint32_t found = 0;
    size_t pos = 0;
    int bad = (n == 0 || cfg->kernel_data_len == 0);
    while (!bad && pos < cfg->func_name_len) {
        size_t len = strnlen(names + pos, cfg->func_name_len - pos);
        if (len == 0 || pos + len >= cfg->func_name_len || found >= n) {
            bad = 1;
            break;
        }
        name_at[found++] = names + pos;
        pos += len + 1;
    }
    if (found != n) bad = 1;
    if (bad)
        fprintf(stderr, "[worker] LOAD: the name table does not hold %u names "
                "(or the cubin is empty)\n", n);

    uint64_t t0 = mono_ns();
    if (!bad) {
        cache_entry_t *e = cache_load(data, cfg->kernel_data_len);
        if (!e) {
            bad = 1;
        } else {
            uint64_t hash = e->hash;
            for (uint32_t i = 0; i < n; i++) {
                CUfunction f = cache_peek_func(hash, name_at[i]);
                if (!f) {
                    fprintf(stderr, "[worker] LOAD: function '%s' not found\n", name_at[i]);
                    states[i] = WORKER_LOAD_MISSING;
                    bad = 1;
                    continue;
                }
                CUfunctionLoadingState st = CU_FUNCTION_LOADING_STATE_UNLOADED;
                CUresult rc = kbox_cu_func_load(f);
                if (rc == CUDA_SUCCESS)
                    rc = kbox_cu_func_is_loaded(&st, f);
                if (rc != CUDA_SUCCESS) {
                    const char *name = NULL;
                    cuGetErrorName(rc, &name);
                    fprintf(stderr, "[worker] LOAD: loading '%s' failed: %s\n",
                            name_at[i], name ? name : "?");
                    states[i] = WORKER_LOAD_FAILED;
                    bad = 1;
                    continue;
                }
                states[i] = (st == CU_FUNCTION_LOADING_STATE_LOADED)
                    ? WORKER_LOAD_LOADED : WORKER_LOAD_UNLOADED;
            }
        }
    }
    float ms = (float)((double)(mono_ns() - t0) / 1e6);
    free(names);
    free(data);
    load_reply(sock, bad ? 1 : 0, ms, states, n);
    return bad ? 1 : 0;
}

/* One plan step, resolved once for a whole PHASED request: the function, its
 * launch shape and cluster, and its argument list, which points into the
 * request's payload (a parameter buffer) or at the bound buffers. */
typedef struct {
    CUfunction func;
    unsigned gx, gy, gz, bx, by, bz, smem;
    int cw, ch, cd, cooperative;
    int clear;                      /* clear the outputs before it (never step 0) */
    unsigned char clear_byte;
    uint32_t zero_offset, zero_words;   /* the Triton scratch zero; 0 words: none */
    unsigned int n_val;
    size_t param_size;
    void *args[WORKER_MAX_KERNEL_PARAMS];
    void **kernel_params;
    char *multi_params;
    size_t multi_bytes;
    int multi_kernel_params;
    void *extra[5];
    void **extra_p;
} phased_step_t;

_Static_assert(MAX_BUFS * 2 + 2 <= WORKER_MAX_KERNEL_PARAMS,
               "the default argument list must fit phased_step_t.args");

/* One request's bookkeeping. It is large (the boundaries and the kept
 * trailing times), so it lives in static storage and is zeroed per request. */
typedef struct {
    worker_phased_counters_t c;
    worker_phased_boundary_t bnd[WORKER_PHASED_MAX_INTERVALS + 1];
    uint32_t bnd_recorded, bnd_seen, bnd_sent;
    worker_phased_marker_t markers[2 * WORKER_PHASED_MAX_MARKERS];
    uint64_t drain_ns[WORKER_PHASED_MAX_EVENT_TIMES];
    uint32_t n_drain;
    worker_phased_call_t possible[WORKER_PHASED_MAX_EVENT_TIMES];
    uint32_t n_possible;
    worker_phased_trailing_t trail[WORKER_PHASED_MAX_TRAILING_TIMES];
    uint32_t n_trail;
    uint64_t trail_stride;
    uint64_t ring_launch[WORKER_PHASED_TRAIL_RING];
    uint32_t ring_head, ring_pending;
    uint64_t trail_seen_since_record;
    uint64_t request_ns, anchor_issued_ns, start_seen_ns, loop_end_ns, drain_end_ns;
    uint64_t longest_call_launch, long_call_ns, pilot_ns, idle_ns, budget_ns;
    uint64_t last_record_ns, last_progress_ns, next_parent_ns;
    int start_seen;
    /* the start gap and the handover as measured (worker_phased_final_t) */
    uint32_t start_gap, possible_start_gap, idle_pending_at_start;
    uint64_t start_gap_bound_ns, start_gap_query_ns;
    uint64_t possible_start_gap_t0_ns, possible_start_gap_call_ns;
    uint64_t start_record_query_ns, start_record_end_ns;
    /* the dev stall's echo */
    uint32_t stall_fired;
    uint64_t stall_launch, stall_t0_ns, stall_ns, stall_asked_ns, stall_prev_call_ns;
    int64_t stall_lead;
    /* side markers (WORKER_PHASED_SIDE_MARKERS): on, and each boundary's */
    int side;
    worker_phased_side_t side_rec[WORKER_PHASED_MAX_INTERVALS + 1];
} phased_run_t;

typedef struct {
    worker_phased_header_t h;
    worker_phased_idle_t idle;
    worker_phased_stall_t st;
    CUfunction idle_func;
    int side;
    int stall_on;
} phased_ctx_t;

static phased_run_t g_pr;
static phased_step_t g_phased_steps[WORKER_PHASED_MAX_STEPS];
static worker_phased_step_t g_phased_wire[WORKER_PHASED_MAX_STEPS];
static uint32_t g_phased_name_off[WORKER_PHASED_MAX_STEPS];

/* The phased buffer and the events, made on first use and kept. With side
 * markers (side) the boundary events are the timing-disabled set, and the
 * side stream is made at the context's greatest stream priority, so its
 * markers run as soon as their boundary has passed. */
static CUresult phased_ensure(uint32_t intervals, int side) {
    CUresult rc;
    if (!g_w.phased_buf) {
        rc = cuMemAlloc(&g_w.phased_buf, WORKER_PHASED_BUF_BYTES);
        if (rc != CUDA_SUCCESS) { g_w.phased_buf = 0; return rc; }
    }
    if (!g_w.phased_anchor) {
        rc = cuEventCreate(&g_w.phased_anchor, CU_EVENT_DEFAULT);
        if (rc != CUDA_SUCCESS) { g_w.phased_anchor = NULL; return rc; }
    }
    if (!g_w.phased_idle_end) {
        rc = cuEventCreate(&g_w.phased_idle_end, CU_EVENT_DISABLE_TIMING);
        if (rc != CUDA_SUCCESS) { g_w.phased_idle_end = NULL; return rc; }
    }
    while (!side && g_w.phased_bound_alloc < (int)intervals + 1) {
        rc = cuEventCreate(&g_w.phased_bound[g_w.phased_bound_alloc], CU_EVENT_DEFAULT);
        if (rc != CUDA_SUCCESS) { g_w.phased_bound[g_w.phased_bound_alloc] = NULL; return rc; }
        g_w.phased_bound_alloc++;
    }
    while (side && g_w.phased_bound_nt_alloc < (int)intervals + 1) {
        rc = cuEventCreate(&g_w.phased_bound_nt[g_w.phased_bound_nt_alloc],
                           CU_EVENT_DISABLE_TIMING);
        if (rc != CUDA_SUCCESS) {
            g_w.phased_bound_nt[g_w.phased_bound_nt_alloc] = NULL;
            return rc;
        }
        g_w.phased_bound_nt_alloc++;
    }
    if (side && !g_w.phased_side) {
        int least = 0, greatest = 0;
        rc = cuCtxGetStreamPriorityRange(&least, &greatest);
        if (rc != CUDA_SUCCESS) return rc;
        rc = cuStreamCreateWithPriority(&g_w.phased_side, CU_STREAM_NON_BLOCKING, greatest);
        if (rc != CUDA_SUCCESS) { g_w.phased_side = NULL; return rc; }
    }
    while (g_w.phased_trail_alloc < WORKER_PHASED_TRAIL_RING) {
        rc = cuEventCreate(&g_w.phased_trail[g_w.phased_trail_alloc], CU_EVENT_DISABLE_TIMING);
        if (rc != CUDA_SUCCESS) { g_w.phased_trail[g_w.phased_trail_alloc] = NULL; return rc; }
        g_w.phased_trail_alloc++;
    }
    return CUDA_SUCCESS;
}

/* Resolve one step with the checks handle_run makes before a launch, once
 * for the whole request. Returns 0, or a WORKER_PHASED_ERR_* with *why. */
static uint32_t phased_resolve_step(phased_step_t *ps, const worker_phased_step_t *ws,
                                    uint32_t index, const char *name, char *params,
                                    const char **why) {
    worker_phased_step_t local = *ws;
    ws = &local;
    memset(ps, 0, sizeof(*ps));
    uint32_t flags = ws->flags;
    if (flags & ~(uint32_t)WORKER_PHASED_STEP_FLAGS) {
        *why = "a step carries a flag a phased launch cannot honour";
        return WORKER_PHASED_ERR_STEP;
    }
    ps->func = cache_peek_func(ws->func_hash, name);
    if (!ps->func) {
        fprintf(stderr, "[worker] PHASED: cache miss for hash=%016llx func='%s'\n",
                (unsigned long long)ws->func_hash, name);
        *why = "a step's function is not in the module cache (a RUN or LOAD puts it there)";
        return WORKER_PHASED_ERR_CACHE;
    }
    if ((flags & WORKER_FLAG_PASS_SCRATCH) && !g_w.scratch_ptr) {
        *why = "a step passes the scratch pointer but no scratch allocation exists";
        return WORKER_PHASED_ERR_STEP;
    }
    if (ws->scratch_zero_bytes > 0 && g_w.scratch_ptr) {
        /* the same bounds handle_run checks, in size_t so the round-up cannot wrap */
        size_t span = ((size_t)ws->scratch_zero_bytes + 3u) & ~(size_t)3u;
        size_t used = (size_t)(g_w.scratch_ptr - g_w.scratch_alloc_base);
        size_t usable = (g_w.scratch_alloc_size > used) ? (g_w.scratch_alloc_size - used) : 0;
        size_t off = (size_t)ws->scratch_zero_offset;
        if (off > usable || span > usable - off) {
            *why = "a step's scratch zero is out of the scratch allocation";
            return WORKER_PHASED_ERR_STEP;
        }
        ps->zero_offset = ws->scratch_zero_offset;
        ps->zero_words = (uint32_t)(span / 4);
    }
    int cooperative = (flags & WORKER_FLAG_COOPERATIVE) != 0;
    if (mgpu_count() > 1) {
        if (ws->param_len % mgpu_count()) {
            *why = "multi-GPU needs one parameter image per device";
            return WORKER_PHASED_ERR_STEP;
        }
        local.param_len /= mgpu_count();
    }
    ps->multi_params = params;
    ps->multi_bytes = ws->param_len;
    ps->multi_kernel_params = (flags & WORKER_FLAG_KERNEL_PARAMS) != 0;
    unsigned gx = ws->grid[0], gy = ws->grid[1], gz = ws->grid[2];
    unsigned bx = ws->block[0] ? ws->block[0] : 256;
    unsigned by = ws->block[1] ? ws->block[1] : 1;
    unsigned bz = ws->block[2] ? ws->block[2] : 1;
    if (flags & WORKER_FLAG_KERNEL_PARAMS) {
        uint32_t num = 0;
        const char *kwhy = NULL;
        if (kbox_kparams_parse(ps->func, params, ws->param_len,
                               WORKER_MAX_KERNEL_PARAMS, ps->args, &num, &kwhy) != CUDA_SUCCESS) {
            *why = kwhy ? kwhy : "KERNEL_PARAMS: invalid parameter buffer";
            return WORKER_PHASED_ERR_STEP;
        }
        for (int dev_i = 1; dev_i < mgpu_count(); dev_i++) {
            const char *hwhy = NULL;
            if (kbox_kparams_parse(ps->func, params + (size_t)dev_i * ws->param_len,
                                   ws->param_len, WORKER_MAX_KERNEL_PARAMS,
                                   NULL, NULL, &hwhy) != CUDA_SUCCESS) {
                *why = hwhy ? hwhy : "KERNEL_PARAMS: invalid helper parameter buffer";
                return WORKER_PHASED_ERR_STEP;
            }
        }
        (void)num;
        ps->kernel_params = ps->args;
        if (gx == 0) { gx = 1; gy = 1; gz = 1; }
    } else if (ws->param_len > 0) {
        if (cooperative) {
            *why = "COOPERATIVE with the param-buffer ABI (the driver rejects `extra` "
                   "for cooperative kernels)";
            return WORKER_PHASED_ERR_STEP;
        }
        ps->param_size = ws->param_len;
        ps->extra[0] = CU_LAUNCH_PARAM_BUFFER_POINTER;
        ps->extra[1] = params;
        ps->extra[2] = CU_LAUNCH_PARAM_BUFFER_SIZE;
        ps->extra[3] = &ps->param_size;
        ps->extra[4] = CU_LAUNCH_PARAM_END;
        ps->extra_p = ps->extra;
        if (gx == 0) { gx = 1; gy = 1; gz = 1; }
    } else {
        int ai = 0;
        ps->n_val = ws->n;
        if ((flags & WORKER_FLAG_PASS_SCRATCH) && g_w.scratch_ptr)
            ps->args[ai++] = &g_w.scratch_ptr;
        for (int i = 0; i < g_w.count; i++)
            ps->args[ai++] = &g_w.ptrs[i];
        ps->args[ai++] = &ps->n_val;
        ps->kernel_params = ps->args;
        if (gx == 0) { gx = (ps->n_val + bx - 1) / bx; gy = 1; gz = 1; }
    }
    /* the >48 KB dynamic shared memory opt-in is set per function after every
       step is resolved (phased_setup), because it is the function's, not the step's */
    cluster_dims_of(ps->func, &ps->cw, &ps->ch, &ps->cd);
    ps->gx = gx; ps->gy = gy; ps->gz = gz;
    ps->bx = bx; ps->by = by; ps->bz = bz;
    ps->smem = ws->smem_bytes;
    ps->cooperative = cooperative;
    /* A chained sample keeps the previous output for step 0 and clears before
     * a later step whose clear is set (_launch_once(first_clear=False)). */
    ps->clear = index > 0 && !(flags & WORKER_FLAG_NO_MEMSET);
    ps->clear_byte = (flags & WORKER_FLAG_POISON_CLEAR) ? 0xFFu : 0x00u;
    return 0;
}

/* Queue one step as a chained sample queues it: the output clear, the Triton
 * scratch zero, then the launch, all on the main stream. */
static CUresult phased_issue_step(phased_step_t *ps) {
    CUresult rc;
    if (mgpu_count() > 1 && (ps->clear || ps->zero_words)) {
        rc = mgpu_barrier(g_w.stream);
        if (rc != CUDA_SUCCESS) return rc;
    }
    if (ps->clear) {
        for (int i = 0; i < g_w.num_outputs; i++) {
            int idx = g_w.num_inputs + i;
            rc = cuMemsetD8Async(g_w.ptrs[idx], ps->clear_byte, g_w.buf_sizes[idx], g_w.stream);
            if (rc == CUDA_SUCCESS) rc = mgpu_clear(g_w.ptrs[idx], g_w.buf_sizes[idx], ps->clear_byte, 0);
            if (rc != CUDA_SUCCESS) return rc;
        }
    }
    if (ps->zero_words) {
        rc = cuMemsetD32Async(g_w.scratch_ptr + ps->zero_offset, 0, ps->zero_words, g_w.stream);
        if (rc == CUDA_SUCCESS)
            rc = mgpu_clear(g_w.scratch_ptr + ps->zero_offset, (size_t)ps->zero_words * 4, 0, 0);
        if (rc != CUDA_SUCCESS) return rc;
    }
    if (mgpu_count() > 1 && (ps->clear || ps->zero_words)) {
        rc = cuStreamSynchronize(g_w.stream);
        if (rc == CUDA_SUCCESS) rc = mgpu_wait(0);
        if (rc != CUDA_SUCCESS) return rc;
    }
    rc = mgpu_helpers(ps->func, ps->gx, ps->gy, ps->gz, ps->bx, ps->by, ps->bz,
                      ps->smem, ps->multi_params, ps->multi_bytes,
                      ps->multi_kernel_params, ps->cooperative, 0);
    if (rc != CUDA_SUCCESS) return rc;
    return launch_with_cluster(ps->func, ps->gx, ps->gy, ps->gz, ps->bx, ps->by, ps->bz,
                               ps->smem, g_w.stream, ps->kernel_params, ps->extra_p,
                               ps->cooperative, ps->cw, ps->ch, ps->cd);
}

/* Write part of a record. A failed write means the parent is gone (it reads
 * every record as it comes), so the worker exits, as it does when the parent
 * dies mid-launch; the driver tears down its context and queued work. */
static void phased_write(int sock, const void *buf, size_t len) {
    if (len == 0) return;
    if (ipc_send_bytes(sock, buf, len) != 0) {
        fprintf(stderr, "[worker] PHASED: a record write failed, so the parent is gone; "
                "exiting\n");
        if (g_w.sock_path[0]) unlink(g_w.sock_path);
        _exit(3);
    }
}

static void phased_record_header(int sock, uint32_t type, size_t len) {
    worker_phased_record_t h = { type, (uint32_t)len };
    phased_write(sock, &h, sizeof(h));
}

/* The longest time between two records, measured as the next one goes out. */
static void phased_note_gap(phased_run_t *pr, uint64_t now) {
    if (pr->c.records && now - pr->last_record_ns > pr->c.longest_record_gap_ns)
        pr->c.longest_record_gap_ns = now - pr->last_record_ns;
}

static void phased_progress(int sock, phased_run_t *pr, uint64_t now) {
    phased_note_gap(pr, now);
    uint32_t n = pr->bnd_seen - pr->bnd_sent;
    worker_phased_progress_t p;
    memset(&p, 0, sizeof(p));
    p.host_ns = now;
    p.counters = pr->c;
    p.first_boundary = pr->bnd_sent;
    p.n_boundaries = n;
    phased_record_header(sock, WORKER_PHASED_REC_PROGRESS,
                         sizeof(p) + (size_t)n * sizeof(worker_phased_boundary_t));
    phased_write(sock, &p, sizeof(p));
    phased_write(sock, &pr->bnd[pr->bnd_sent], (size_t)n * sizeof(worker_phased_boundary_t));
    pr->bnd_sent = pr->bnd_seen;
    pr->c.records++;
    pr->last_record_ns = now;
    pr->trail_seen_since_record = 0;
}

/* A PROGRESS record whenever a boundary has completed, and at least every
 * 250 ms while trailing events complete, never more than one per 10 ms: each
 * record renews the parent's deadline, and nothing completing sends nothing,
 * so a hung kernel still runs into that deadline. */
static void phased_maybe_progress(int sock, phased_run_t *pr, uint64_t now) {
    uint64_t since = pr->c.records ? now - pr->last_record_ns : UINT64_MAX;
    if (since < 10000000ull) return;
    if (pr->bnd_seen > pr->bnd_sent
            || (pr->trail_seen_since_record && since >= 250000000ull))
        phased_progress(sock, pr, now);
}

/* Keep at most WORKER_PHASED_MAX_TRAILING_TIMES trailing completion times,
 * evenly decimated: when the store fills, every other kept time goes and the
 * stride doubles, so the kept ones are always every stride-th seen. */
static void phased_keep_trailing(phased_run_t *pr, uint64_t index, uint64_t launches,
                                 uint64_t now) {
    if (index % pr->trail_stride) return;
    if (pr->n_trail == WORKER_PHASED_MAX_TRAILING_TIMES) {
        for (uint32_t i = 0; i < WORKER_PHASED_MAX_TRAILING_TIMES / 2; i++)
            pr->trail[i] = pr->trail[2 * i];
        pr->n_trail = WORKER_PHASED_MAX_TRAILING_TIMES / 2;
        pr->trail_stride *= 2;
        if (index % pr->trail_stride) return;
    }
    pr->trail[pr->n_trail].launches_complete = launches;
    pr->trail[pr->n_trail].seen_ns = now;
    pr->n_trail++;
}

/* Poll the boundary events, then the ring's oldest trailing events, never
 * blocking. Events on one stream complete in order, so each poll stops at
 * the first one still pending, and once a boundary is seen every trailing
 * event before it is seen in the same call. */
static CUresult phased_poll(phased_run_t *pr, uint64_t now) {
    while (pr->bnd_seen < pr->bnd_recorded) {
        uint32_t k = pr->bnd_seen;
        CUresult q = cuEventQuery(g_w.phased_bev[k]);
        if (q == CUDA_ERROR_NOT_READY) break;
        if (q != CUDA_SUCCESS) return q;
        worker_phased_boundary_t *b = &pr->bnd[k];
        if (pr->side) {
            /* timing-disabled: the side markers time the boundaries, read back
               at FINAL, and the event only says the boundary has passed */
            b->interval_ms = NAN;
            b->anchor_ms = NAN;
        } else {
            /* durations from consecutive events, never from differences of
               anchor-relative times (a float in ms steps 1 us at 10 s). Every
               event before this one has completed (one stream, in order), so a
               failed elapsed time is a CUDA failure: ERROR, then a reset. */
            float ms = NAN;
            CUresult er = kbox_cu_event_elapsed_time(&ms, k ? g_w.phased_bound[k - 1]
                                                            : g_w.phased_anchor,
                                                     g_w.phased_bound[k]);
            if (er != CUDA_SUCCESS) return er;
            b->interval_ms = ms;
            ms = NAN;
            er = kbox_cu_event_elapsed_time(&ms, g_w.phased_anchor, g_w.phased_bound[k]);
            if (er != CUDA_SUCCESS) return er;
            b->anchor_ms = ms;
        }
        b->seen_ns = now;
        if (k == 0 && !pr->start_seen) {
            pr->start_seen = 1;
            pr->start_seen_ns = now;
        }
        pr->bnd_seen = k + 1;
        pr->last_progress_ns = now;
    }
    while (pr->ring_pending) {
        uint32_t slot = pr->ring_head;
        CUresult q = cuEventQuery(g_w.phased_trail[slot]);
        if (q == CUDA_ERROR_NOT_READY) break;
        if (q != CUDA_SUCCESS) return q;
        uint64_t launches = pr->ring_launch[slot];
        phased_keep_trailing(pr, pr->c.trailing_seen, launches, now);
        pr->c.trailing_seen++;
        pr->c.launches_complete = launches;
        pr->trail_seen_since_record++;
        pr->ring_head = (slot + 1) % WORKER_PHASED_TRAIL_RING;
        pr->ring_pending--;
        pr->last_progress_ns = now;
    }
    return CUDA_SUCCESS;
}

/* a + b, held at UINT64_MAX rather than wrapping */
static uint64_t sat_add_u64(uint64_t a, uint64_t b) {
    return a > UINT64_MAX - b ? UINT64_MAX : a + b;
}

/* The worker's own deadline: no progress within timeout_ms plus the pilot's
 * time per launch, plus the idle kernel's length until the start event is
 * seen. It sits past the parent's, so the parent's kill normally comes first. */
static int phased_overdue(const phased_run_t *pr, uint64_t now) {
    if (!pr->budget_ns || now <= pr->last_progress_ns) return 0;
    uint64_t allow = sat_add_u64(pr->budget_ns, pr->start_seen ? 0 : pr->idle_ns);
    return now - pr->last_progress_ns > allow;
}

/* Once a second: a parent that died without closing its socket (SIGKILL)
 * would leave this loop running to its end; exit as wait_stream does. */
static void phased_check_parent(phased_run_t *pr, uint64_t now) {
    if (now < pr->next_parent_ns) return;
    pr->next_parent_ns = now + 1000000000ull;
    if (parent_gone()) {
        fprintf(stderr, "[worker] Parent %d is gone mid-PHASED, exiting\n",
                (int)g_w.parent_pid);
        if (g_w.sock_path[0]) unlink(g_w.sock_path);
        _exit(3);
    }
}

/* Wait for stream s to go idle with a bounded poll (never a blocking
 * synchronize, which could not see the deadline or the parent's death);
 * CUDA_ERROR_NOT_READY means the deadline passed. */
static CUresult phased_wait_stream(phased_run_t *pr, CUstream s, uint64_t *done_ns) {
    uint64_t t0 = mono_ns();
    for (;;) {
        CUresult q = cuStreamQuery(s);
        uint64_t now = mono_ns();
        if (q == CUDA_SUCCESS) {
            *done_ns = now;
            pr->last_progress_ns = now;
            return q;
        }
        if (q != CUDA_ERROR_NOT_READY) return q;
        if (phased_overdue(pr, now)) return CUDA_ERROR_NOT_READY;
        phased_check_parent(pr, now);
        if (now - t0 > 2000000ull) {          /* spin 2 ms, then poll every 100 us */
            struct timespec sl = {0, 100 * 1000};
            nanosleep(&sl, NULL);
        }
    }
}

/* the measured stream idle (phased_wait_stream) */
static CUresult phased_wait_idle(phased_run_t *pr, uint64_t *done_ns) {
    return phased_wait_stream(pr, g_w.stream, done_ns);
}

/* Boundary k's side marker (WORKER_PHASED_SIDE_MARKERS), issued once its
 * timing-disabled event is recorded on the measured stream: the side stream
 * waits on that event and then runs kbox_marker into boundary k's slot, so the
 * marker writes %globaltimer as soon as the boundary has passed and the
 * measured stream itself carries no timing work. A query just before the wait
 * says whether the event had already completed: then the marker ran as soon as
 * it was issued, late by the host's delay, rather than as the boundary passed. */
static CUresult phased_side_marker(phased_run_t *pr, uint32_t k) {
    worker_phased_side_t *sd = &pr->side_rec[k];
    sd->issued_ns = mono_ns();
    CUresult rc = cuEventQuery(g_w.phased_bev[k]);
    if (rc == CUDA_SUCCESS)
        sd->event_done_before = 1;
    else if (rc != CUDA_ERROR_NOT_READY)
        return rc;
    rc = cuStreamWaitEvent(g_w.phased_side, g_w.phased_bev[k], 0);
    if (rc != CUDA_SUCCESS)
        return rc;
    CUdeviceptr p = g_w.phased_buf + WORKER_PHASED_BOUNDARY_OFFSET + (CUdeviceptr)k * 8;
    void *args[] = { &p };
    return cuLaunchKernel(g_w.marker_func, 1, 1, 1, 1, 1, 1, 0, g_w.phased_side, args, NULL);
}

/* One calibration marker (§7.2): its %globaltimer lies inside the host
 * bracket from launch_before_ns to sync_after_ns. */
static CUresult phased_marker(phased_run_t *pr, uint32_t slot, worker_phased_marker_t *m,
                              uint32_t *reason) {
    CUdeviceptr p = g_w.phased_buf + WORKER_PHASED_MARKER_OFFSET + (CUdeviceptr)slot * 8;
    void *args[] = { &p };
    m->launch_before_ns = mono_ns();
    CUresult rc = cuLaunchKernel(g_w.marker_func, 1, 1, 1, 1, 1, 1, 0, g_w.stream, args, NULL);
    m->launch_after_ns = mono_ns();
    if (rc != CUDA_SUCCESS) {
        *reason = WORKER_PHASED_ERR_LAUNCH;
        return rc;
    }
    m->sync_before_ns = mono_ns();
    rc = phased_wait_idle(pr, &m->sync_after_ns);
    if (rc != CUDA_SUCCESS)
        *reason = (rc == CUDA_ERROR_NOT_READY) ? WORKER_PHASED_ERR_TIMEOUT
                                               : WORKER_PHASED_ERR_STREAM;
    return rc;
}

/* a x b, held at UINT64_MAX rather than wrapping */
static uint64_t sat_mul_u64(uint64_t a, uint64_t b) {
    return (a && b > UINT64_MAX / a) ? UINT64_MAX : a * b;
}

/* The dev stall (WORKER_PHASED_DEV_STALL, §13.2's controls): the launching
 * thread sleeps once, after the previous launch call returned and before the
 * next query, so a stall longer than the queued work leaves the GPU idle and
 * the next query counts a drain. Its length is stall_ns, or with lead_x the
 * larger of that and lead_x x the lead x the pilot's time per launch, held
 * to max_ns. It spins its last 200 us, so a 10 us stall lasts 10 us. */
static void phased_stall(phased_run_t *pr, const worker_phased_stall_t *st,
                         uint64_t prev_call_ns) {
    int64_t lead = pr->c.lead_checks
        ? (int64_t)(pr->c.launches_issued - pr->c.launches_complete) : -1;
    uint64_t want = st->stall_ns;
    if (st->lead_x && lead > 0) {
        uint64_t sized = sat_mul_u64(sat_mul_u64(st->lead_x, (uint64_t)lead), pr->pilot_ns);
        if (sized > want) want = sized;
        if (want > st->max_ns) want = st->max_ns;
    }
    pr->stall_fired = 1;
    pr->stall_launch = pr->c.launches_issued;
    pr->stall_prev_call_ns = prev_call_ns;
    pr->stall_lead = lead;
    pr->stall_asked_ns = want;
    uint64_t t0 = mono_ns(), end = sat_add_u64(t0, want);
    pr->stall_t0_ns = t0;
    for (;;) {
        uint64_t now = mono_ns();
        if (now >= end) break;
        if (end - now > 200000ull) {
            uint64_t nap = end - now - 200000ull;
            struct timespec sl = {(time_t)(nap / 1000000000ull), (long)(nap % 1000000000ull)};
            nanosleep(&sl, NULL);
        }
    }
    pr->stall_ns = mono_ns() - t0;
}

/* End the request with an ERROR record. After a CUDA failure (reset) the
 * context is reset next, as after a failed stream wait, which drops the
 * bound layout, the module cache and PHASED's events, and a RESET_DONE record
 * follows. The stderr line uses the words the parent's hint matchers read
 * ("Launch failed:", "Stream failure:", _drain_worker_stderr). */
static int phased_fail(int sock, CUdevice dev, CUcontext *ctx_ptr, uint32_t reason,
                       CUresult rc, uint32_t step, uint32_t interval, uint64_t launch,
                       int reset, const char *what) {
    worker_phased_error_t e;
    memset(&e, 0, sizeof(e));
    const char *name = NULL;
    if (rc != CUDA_SUCCESS)
        cuGetErrorName(rc, &name);
    e.cuda_status = (int32_t)rc;
    e.reason = reason;
    e.step = step;
    e.interval = interval;
    e.launch = launch;
    e.context_reset = reset ? 1u : 0u;
    if (name)
        snprintf(e.message, sizeof(e.message), "%s: %s", what, name);
    else
        snprintf(e.message, sizeof(e.message), "%s", what);
    if (reason == WORKER_PHASED_ERR_LAUNCH)
        fprintf(stderr, "[worker] Launch failed: %s (%d) [PHASED: %s]\n",
                name ? name : "?", (int)rc, what);
    else if (reason == WORKER_PHASED_ERR_STREAM)
        fprintf(stderr, "[worker] Stream failure: %s (%d) [PHASED: %s]\n",
                name ? name : "?", (int)rc, what);
    else if (reason == WORKER_PHASED_ERR_TIMEOUT)
        fprintf(stderr, "[worker] Stream sync timeout [PHASED: %s]\n", what);
    else
        fprintf(stderr, "[worker] PHASED refused: %s\n", e.message);
    /* The ERROR goes out first, so its reason reaches the parent whatever the
     * reset then costs: a reset waits for queued work (cuMemFree synchronizes,
     * cuCtxDestroy waits for running kernels), and with the reset first a
     * failure with more queued than one record's deadline reached the parent
     * as a timeout, its reason lost. RESET_DONE then
     * says the reset has ended, and the parent waits for it before it reuses
     * the worker, so its next request never races the reset.
     * A timeout sends no RESET_DONE, because the parent kills the
     * worker. */
    phased_record_header(sock, WORKER_PHASED_REC_ERROR, sizeof(e));
    phased_write(sock, &e, sizeof(e));
    if (!reset)
        return 1;
    uint64_t r0 = mono_ns();
    int rr = context_reset(dev, ctx_ptr);
    if (reason != WORKER_PHASED_ERR_TIMEOUT) {
        worker_phased_reset_done_t done;
        uint64_t took = (mono_ns() - r0) / 1000u;
        done.ok = rr == 0 ? 1u : 0u;
        done.reset_us = took > 0xFFFFFFFFull ? 0xFFFFFFFFu : (uint32_t)took;
        phased_record_header(sock, WORKER_PHASED_REC_RESET_DONE, sizeof(done));
        phased_write(sock, &done, sizeof(done));
    }
    return rr != 0 ? -1 : 1;
}

/* A call (or a query and a record timed as one) over the long-call threshold:
 * the GPU may have run dry inside it, so it counts as a possible drain, unless
 * an event recorded before the call is still pending after it. Then the GPU had
 * work queued from before the call through its end, and never ran dry inside
 * it (counted as long_calls_busy). The real driver's queue holds about a
 * thousand launches, so a call can wait milliseconds for queue space with
 * milliseconds of work still queued (the first real-driver smoke, 10-19). The
 * newest trailing event and the newest of the `bnd_before` boundaries recorded
 * before the call opened are the latest such events: a boundary recorded inside
 * the window was queued after the stall it would hide, so it proves nothing
 * (else the last boundary could clear its own stall). */
static void phased_possible_drain(phased_run_t *pr, uint64_t host_ns, uint64_t call_ns,
                                  uint32_t bnd_before) {
    if (pr->ring_pending > 0) {
        uint32_t slot = (pr->ring_head + pr->ring_pending - 1) % WORKER_PHASED_TRAIL_RING;
        if (cuEventQuery(g_w.phased_trail[slot]) == CUDA_ERROR_NOT_READY) {
            pr->c.long_calls_busy++;
            return;
        }
    }
    if (bnd_before > 0
            && cuEventQuery(g_w.phased_bev[bnd_before - 1]) == CUDA_ERROR_NOT_READY) {
        pr->c.long_calls_busy++;
        return;
    }
    pr->c.possible_drains++;
    if (pr->n_possible < WORKER_PHASED_MAX_EVENT_TIMES) {
        pr->possible[pr->n_possible].host_ns = host_ns;
        pr->possible[pr->n_possible].call_ns = call_ns;
        pr->n_possible++;
    }
}

#define PHASED_FAIL(reason, rc, step, interval, reset, what) \
    return phased_fail(sock, dev, ctx_ptr, (reason), (rc), (step), (interval), \
                       pr->c.launches_issued, (reset), (what))
#define PHASED_NO WORKER_PHASED_NONE

static int phased_setup(int sock, const worker_config_t *cfg, CUdevice dev,
                        CUcontext *ctx_ptr, phased_run_t *pr, phased_ctx_t *pc,
                        char *payload, uint32_t len) {
    memset(pc, 0, sizeof(*pc));
    uint64_t off = sizeof(pc->h) + sizeof(pc->idle);
    if (len < off)
        PHASED_FAIL(WORKER_PHASED_ERR_REQUEST, CUDA_SUCCESS, PHASED_NO, PHASED_NO, 0,
                    "the payload is shorter than its header");
    memcpy(&pc->h, payload, sizeof(pc->h));
    memcpy(&pc->idle, payload + sizeof(pc->h), sizeof(pc->idle));
    if (pc->h.n_steps < 1 || pc->h.n_steps > WORKER_PHASED_MAX_STEPS || pc->h.intervals < 1
            || pc->h.intervals > WORKER_PHASED_MAX_INTERVALS || pc->h.launches_per_interval < 1
            || pc->h.trailing_every < 1 || pc->h.markers > WORKER_PHASED_MAX_MARKERS
            || (pc->h.flags & ~WORKER_PHASED_FLAGS))
        PHASED_FAIL(WORKER_PHASED_ERR_REQUEST, CUDA_SUCCESS, PHASED_NO, PHASED_NO, 0,
                    "the header is out of bounds (steps, M, N, K, R or flags)");
    /* side markers time the measured phase's boundaries (M5b's dev arm) */
    pc->side = (pc->h.flags & WORKER_PHASED_SIDE_MARKERS) != 0;
    pr->side = pc->side;
    g_w.phased_bev = pc->side ? g_w.phased_bound_nt : g_w.phased_bound;
    if (pc->h.pilot_ns > WORKER_PHASED_MAX_PILOT_NS
            || (uint64_t)pc->h.intervals * pc->h.launches_per_interval * pc->h.n_steps
               > WORKER_PHASED_MAX_LAUNCH_CALLS)
        PHASED_FAIL(WORKER_PHASED_ERR_REQUEST, CUDA_SUCCESS, PHASED_NO, PHASED_NO, 0,
                    "the pilot time or the launch calls (M x N x steps) exceed the worker's caps");
    pc->stall_on = (pc->h.flags & WORKER_PHASED_DEV_STALL) != 0;
    if (pc->stall_on) {
        if ((uint64_t)len < off + sizeof(pc->st))
            PHASED_FAIL(WORKER_PHASED_ERR_REQUEST, CUDA_SUCCESS, PHASED_NO, PHASED_NO, 0,
                        "the payload is shorter than its dev stall");
        memcpy(&pc->st, payload + off, sizeof(pc->st));
        off += sizeof(pc->st);
        if (!pc->st.lead_x || pc->st.max_ns < pc->st.stall_ns)
            pc->st.max_ns = pc->st.stall_ns;
        if ((pc->st.mode != WORKER_PHASED_STALL_BEFORE
                    && pc->st.mode != WORKER_PHASED_STALL_AFTER_WAIT)
                || pc->st.stall_ns > WORKER_PHASED_MAX_STALL_NS
                || pc->st.max_ns > WORKER_PHASED_MAX_STALL_NS
                || pc->st.wait_ns > WORKER_PHASED_MAX_PILOT_NS || pc->st.lead_x > 1000)
            PHASED_FAIL(WORKER_PHASED_ERR_REQUEST, CUDA_SUCCESS, PHASED_NO, PHASED_NO, 0,
                        "the dev stall is out of bounds (mode, length, cap, wait or lead_x)");
    }
    if ((uint64_t)len < off + (uint64_t)pc->h.n_steps * sizeof(worker_phased_step_t))
        PHASED_FAIL(WORKER_PHASED_ERR_REQUEST, CUDA_SUCCESS, PHASED_NO, PHASED_NO, 0,
                    "the payload is shorter than its step records");
    memcpy(g_phased_wire, payload + off, (size_t)pc->h.n_steps * sizeof(worker_phased_step_t));
    off += (uint64_t)pc->h.n_steps * sizeof(worker_phased_step_t);
    if (pc->idle.name_len > WORKER_PHASED_MAX_NAME || off + pc->idle.name_len > len)
        PHASED_FAIL(WORKER_PHASED_ERR_REQUEST, CUDA_SUCCESS, PHASED_NO, PHASED_NO, 0,
                    "the idle kernel's name is out of bounds");
    uint64_t idle_name_off = off;
    off += pc->idle.name_len;
    for (uint32_t s = 0; s < pc->h.n_steps; s++) {
        const worker_phased_step_t *ws = &g_phased_wire[s];
        if (ws->name_len < 1 || ws->name_len > WORKER_PHASED_MAX_NAME
                || off + ws->name_len + (uint64_t)ws->param_len > len)
            PHASED_FAIL(WORKER_PHASED_ERR_REQUEST, CUDA_SUCCESS, s, PHASED_NO, 0,
                        "a step's name or parameters run out of bounds");
        g_phased_name_off[s] = (uint32_t)off;
        off += ws->name_len + (uint64_t)ws->param_len;
    }
    if (off != len)
        PHASED_FAIL(WORKER_PHASED_ERR_REQUEST, CUDA_SUCCESS, PHASED_NO, PHASED_NO, 0,
                    "the payload has bytes past its last step");
    if (!g_w.active)
        PHASED_FAIL(WORKER_PHASED_ERR_NOT_BOUND, CUDA_SUCCESS, PHASED_NO, PHASED_NO, 0,
                    "PHASED needs a bound layout (BIND_LAYOUT) first");

    char name[WORKER_PHASED_MAX_NAME + 1];
    if (pc->idle.name_len) {
        memcpy(name, payload + idle_name_off, pc->idle.name_len);
        name[pc->idle.name_len] = '\0';
        if (!pc->idle.dur_ns || !pc->idle.grid[0] || !pc->idle.grid[1] || !pc->idle.grid[2]
                || !pc->idle.block[0] || !pc->idle.block[1] || !pc->idle.block[2])
            PHASED_FAIL(WORKER_PHASED_ERR_REQUEST, CUDA_SUCCESS, PHASED_NO, PHASED_NO, 0,
                        "the idle kernel needs a length, a grid and a block");
        if (pc->idle.dur_ns > WORKER_PHASED_MAX_IDLE_NS)
            PHASED_FAIL(WORKER_PHASED_ERR_REQUEST, CUDA_SUCCESS, PHASED_NO, PHASED_NO, 0,
                        "the idle kernel's length exceeds the worker's cap");
        pc->idle_func = cache_peek_func(pc->idle.func_hash, name);
        if (!pc->idle_func)
            PHASED_FAIL(WORKER_PHASED_ERR_CACHE, CUDA_SUCCESS, PHASED_NO, PHASED_NO, 0,
                        "the idle kernel is not in the module cache (LOAD it first)");
    }
    /* step 1: resolve each step's function, cluster and parameters once */
    for (uint32_t s = 0; s < pc->h.n_steps; s++) {
        const worker_phased_step_t *ws = &g_phased_wire[s];
        memcpy(name, payload + g_phased_name_off[s], ws->name_len);
        name[ws->name_len] = '\0';
        const char *why = "";
        uint32_t r = phased_resolve_step(&g_phased_steps[s], ws, s, name,
                                         payload + g_phased_name_off[s] + ws->name_len, &why);
        if (r)
            PHASED_FAIL(r, CUDA_SUCCESS, s, PHASED_NO, 0, why);
    }
    /* The dynamic shared memory opt-in is a function-wide attribute, so two
     * steps of one function (96 KiB, then 64 KiB) must not leave it at the
     * last step's size: each function gets the largest any of its steps needs,
     * once, as handle_run opts in before its launch. */
    for (uint32_t s = 0; s < pc->h.n_steps; s++) {
        CUfunction f = g_phased_steps[s].func;
        unsigned most = 0;
        int first = 1;
        for (uint32_t t = 0; t < pc->h.n_steps; t++) {
            if (g_phased_steps[t].func != f) continue;
            if (t < s) { first = 0; break; }
            if (g_phased_steps[t].smem > most) most = g_phased_steps[t].smem;
        }
        if (first)
            kbox_smem_opt_in(f, most);
    }
    if ((pc->h.markers || pc->side) && (ensure_l2_read_kernel(dev) != 0 || !g_w.marker_func))
        PHASED_FAIL(WORKER_PHASED_ERR_MARKER, CUDA_SUCCESS, PHASED_NO, PHASED_NO, 0,
                    "the marker kernel is unavailable (its NVRTC build failed)");
    CUresult cr = CUDA_SUCCESS;
    if (!g_w.stream)
        cr = cuStreamCreate(&g_w.stream, 0);
    if (cr == CUDA_SUCCESS)
        cr = phased_ensure(pc->h.intervals, pc->side);
    if (cr != CUDA_SUCCESS)
        PHASED_FAIL(WORKER_PHASED_ERR_RESOURCE, cr, PHASED_NO, PHASED_NO, 1,
                    "making the stream, the phased buffer or its events failed");
    /* each clustered step's fit and co-residency are asked before any call is timed */
    for (uint32_t s = 0; s < pc->h.n_steps; s++) {
        const phased_step_t *ps = &g_phased_steps[s];
        cr = cluster_fit_ahead(ps->func, ps->gx, ps->gy, ps->gz, ps->bx, ps->by, ps->bz,
                               ps->smem, g_w.stream, ps->cooperative);
        if (cr != CUDA_SUCCESS)
            PHASED_FAIL(WORKER_PHASED_ERR_LAUNCH, cr, s, PHASED_NO, 0,
                        "the step's thread-block cluster does not fit the green context");
    }
    if (!g_w.timing_window)             /* before the first timed call; in a window, END_TIMING */
        exec_fits_flush();

    pr->pilot_ns = pc->h.pilot_ns;
    pr->long_call_ns = 4 * pc->h.pilot_ns;      /* the pilot is capped, so no wrap */
    if (pr->long_call_ns < WORKER_PHASED_LONG_CALL_MIN_NS)
        pr->long_call_ns = WORKER_PHASED_LONG_CALL_MIN_NS;
    pr->idle_ns = pc->idle_func ? pc->idle.dur_ns : 0;
    pr->budget_ns = cfg->timeout_ms
        ? sat_add_u64((uint64_t)cfg->timeout_ms * 1000000ull, pc->h.pilot_ns) : 0;
    /* a dev stall holds back all progress for as long as it lasts */
    if (pr->budget_ns && pc->stall_on)
        pr->budget_ns = sat_add_u64(pr->budget_ns, pc->st.max_ns);
    pr->stall_lead = -1;
    return 0;
}

static int phased_warmup(int sock, CUdevice dev, CUcontext *ctx_ptr,
                         phased_run_t *pr, const phased_ctx_t *pc) {
    /* step 2: R opening markers, the buffer zeroed first */
    uint32_t reason = 0;
    CUresult cr = cuMemsetD8Async(g_w.phased_buf, 0, WORKER_PHASED_BUF_BYTES, g_w.stream);
    if (cr != CUDA_SUCCESS)
        PHASED_FAIL(WORKER_PHASED_ERR_LAUNCH, cr, PHASED_NO, PHASED_NO, 1,
                    "zeroing the phased buffer failed");
    for (uint32_t r = 0; r < pc->h.markers; r++) {
        cr = phased_marker(pr, r, &pr->markers[r], &reason);
        if (cr != CUDA_SUCCESS)
            PHASED_FAIL(reason, reason == WORKER_PHASED_ERR_TIMEOUT ? CUDA_SUCCESS : cr,
                        PHASED_NO, PHASED_NO, 1, "an opening marker failed");
    }

    /* step 3: zero the idle record, the anchor, the idle kernel, the start
     * event, queued in one burst with the first launches behind them */
    cr = cuMemsetD8Async(g_w.phased_buf + WORKER_PHASED_IDLE_OFFSET, 0,
                         WORKER_PHASED_IDLE_WORDS * 4, g_w.stream);
    if (cr != CUDA_SUCCESS)
        PHASED_FAIL(WORKER_PHASED_ERR_LAUNCH, cr, PHASED_NO, PHASED_NO, 1,
                    "zeroing the idle record failed");
    pr->anchor_issued_ns = mono_ns();
    cr = cuEventRecord(g_w.phased_anchor, g_w.stream);
    if (cr != CUDA_SUCCESS)
        PHASED_FAIL(WORKER_PHASED_ERR_LAUNCH, cr, PHASED_NO, PHASED_NO, 1,
                    "recording the anchor event failed");
    if (pc->idle_func) {
        /* kbox_gpu_state(rec, dur_ns, win_ns, mode, sink), its record in the buffer */
        CUdeviceptr rec = g_w.phased_buf + WORKER_PHASED_IDLE_OFFSET;
        uint64_t dur = pc->idle.dur_ns, win = pc->idle.win_ns;
        uint32_t mode = pc->idle.mode, sink = pc->idle.sink;
        void *iargs[] = { &rec, &dur, &win, &mode, &sink };
        g_w.la_off = 1; /* the worker's own kernel: never the client's launch attributes */
        cr = launch_maybe_cluster(pc->idle_func, pc->idle.grid[0], pc->idle.grid[1],
                                  pc->idle.grid[2], pc->idle.block[0], pc->idle.block[1],
                                  pc->idle.block[2], 0, g_w.stream, iargs, NULL, 0);
        g_w.la_off = 0;
        if (cr != CUDA_SUCCESS)
            PHASED_FAIL(WORKER_PHASED_ERR_LAUNCH, cr, PHASED_NO, PHASED_NO, 1,
                        "launching the idle kernel failed");
    }
    /* Is the idle kernel, the stream's last item, still running just before the
     * start event is recorded? Then the start event waits behind it (and its
     * end event) and completes as it ends. If not, the start event completes as
     * it reaches the GPU, inside its record call's bracket, which the parent
     * then maps it from. It is measured here,
     * never computed from the anchor's record time plus idle_ms, which a
     * host delay before the start event's record moves.
     */
    pr->start_record_query_ns = mono_ns();
    if (pc->idle_func) {
        CUresult qi = cuStreamQuery(g_w.stream);
        if (qi == CUDA_ERROR_NOT_READY) {
            pr->idle_pending_at_start = 1;
        } else if (qi == CUDA_SUCCESS) {
            /* The idle kernel ended before the start event was recorded, so the
             * GPU has been idle since its end: a start gap, proven by this query.
             * Recording the start event makes the stream pending again, so the
             * first launch's own query may never run;
             * if it does, it only proves the gap later. */
            pr->start_gap = 1;
            pr->start_gap_query_ns = pr->start_record_query_ns;
        } else {
            PHASED_FAIL(WORKER_PHASED_ERR_STREAM, qi, PHASED_NO, PHASED_NO, 1,
                        "the stream reported a failure before the start event");
        }
        /* The idle kernel's end event, recorded behind it while the query above
         * found it running, completes as it ends: the first launch call queries
         * it, which proves a start gap even when the idle kernel ended inside
         * the start event's record call, when the start event itself still reads
         * NOT_READY for its few microseconds of submission latency.
         * It is recorded after the query, because an
         * event recorded on a stream already finished makes the query read
         * pending for that latency. That leaves one window: the idle kernel
         * ending between the query and this event reaching the stream. A window
         * longer than the long-call threshold's floor is a possible start gap,
         * whatever the threshold, because it may have left the GPU dry for about
         * its length. Nothing here knows when the idle kernel ended, so the
         * parent clears the window when the globaltimer fit places that end after
         * it. */
        if (pr->idle_pending_at_start) {
            cr = cuEventRecord(g_w.phased_idle_end, g_w.stream);
            if (cr != CUDA_SUCCESS)
                PHASED_FAIL(WORKER_PHASED_ERR_LAUNCH, cr, PHASED_NO, PHASED_NO, 1,
                            "recording the idle kernel's end event failed");
            uint64_t span_end = mono_ns();
            if (span_end - pr->start_record_query_ns > WORKER_PHASED_LONG_CALL_MIN_NS) {
                pr->possible_start_gap = 1;
                pr->possible_start_gap_t0_ns = pr->start_record_query_ns;
                pr->possible_start_gap_call_ns = span_end - pr->start_record_query_ns;
            }
        }
    }
    pr->bnd[0].issued_ns = mono_ns();
    cr = cuEventRecord(g_w.phased_bev[0], g_w.stream);
    if (cr != CUDA_SUCCESS)
        PHASED_FAIL(WORKER_PHASED_ERR_LAUNCH, cr, PHASED_NO, PHASED_NO, 1,
                    "recording the start event failed");
    pr->start_record_end_ns = mono_ns();
    pr->bnd_recorded = 1;
    /* Side markers: the start event's marker. With an idle kernel it goes out
     * right after the first launch call (in the loop below), so the handover's
     * host window, from the query before the start event's record through the
     * first launch call, holds the same calls as under events. With none the
     * GPU is idle here and the start event completes as it reaches the GPU;
     * this marker, issued at once and before the first launch call, runs a
     * launch latency later, so interval 0 holds the lead-in from there. */
    if (pc->side && !pc->idle_func) {
        cr = phased_side_marker(pr, 0);
        if (cr != CUDA_SUCCESS)
            PHASED_FAIL(WORKER_PHASED_ERR_LAUNCH, cr, PHASED_NO, PHASED_NO, 1,
                        "issuing the start event's side marker failed");
    }
    return 0;
}

static int phased_measure_step_call(int sock, CUdevice dev, CUcontext *ctx_ptr,
                                    phased_run_t *pr, const phased_ctx_t *pc,
                                    uint32_t iv, uint32_t s, uint32_t K,
                                    uint32_t until_trailing, int sampled,
                                    uint64_t *last_return, uint64_t *last_call_ns) {
    /* Part 1: nothing was queued since the previous launch call
     * returned, so a finished stream means the GPU ran dry in that
     * pause. Before the first call there is no previous one, but the
     * start event opens the measured phase: the first launch is
     * queried once that event has completed. With an idle kernel the
     * start event is still pending then (it waits behind the idle
     * kernel), so nothing counts. With idle_ms 0 the query sees
     * whether the GPU went idle before the first launch was queued,
     * which it often did not: the start event waits behind the idle
     * record's memset. That first query's finding is
     * the start gap, reported apart and never a drain: a drain is the
     * queue running dry after the first measured launch was queued.
     * The call's time t0 is taken before the query, so a stall after the
     * query read the stream and before the call starts is inside the
     * timed call. */
    /* the dev stall: before launch at_launch, or right after the
     * first call at or past it that waited for queue space; either
     * way it falls between two launch calls, before this call's
     * query, which then sees whether the queue ran dry */
    if (pc->stall_on && !pr->stall_fired && pr->c.launches_issued >= pc->st.at_launch
            && ((pc->st.mode == WORKER_PHASED_STALL_BEFORE && s == 0)
                || (pc->st.mode == WORKER_PHASED_STALL_AFTER_WAIT && *last_return
                    && *last_call_ns >= pc->st.wait_ns)))
        phased_stall(pr, &pc->st, *last_call_ns);
    uint64_t t0 = mono_ns();
    int first_call = (*last_return == 0);
    if (first_call && pr->idle_pending_at_start) {
        /* the idle kernel's end event: complete means the idle kernel
         * ended before the first launch was queued, a start gap */
        uint64_t te = mono_ns();
        CUresult qe = cuEventQuery(g_w.phased_idle_end);
        if (qe == CUDA_SUCCESS) {
            pr->start_gap = 1;
            pr->start_gap_query_ns = te;
        } else if (qe != CUDA_ERROR_NOT_READY) {
            PHASED_FAIL(WORKER_PHASED_ERR_STREAM, qe, s, iv, 1,
                        "the idle kernel's end event reported a failure");
        }
    }
    if (first_call) {
        CUresult q0 = cuEventQuery(g_w.phased_bev[0]);
        if (q0 == CUDA_SUCCESS) {
            if (!pr->start_seen) {
                pr->start_seen = 1;
                pr->start_seen_ns = mono_ns();
            }
        } else if (q0 != CUDA_ERROR_NOT_READY) {
            PHASED_FAIL(WORKER_PHASED_ERR_STREAM, q0, s, iv, 1,
                        "the start event reported a failure");
        }
    }
    if (*last_return || (first_call && pr->start_seen)) {
        int query = 1;
        if (sampled && !first_call) {
            query = (s == 0 && until_trailing == K)
                || t0 - *last_return > WORKER_PHASED_PAUSE_NS;
        }
        if (query) {
            pr->c.queries++;
            uint64_t tq = mono_ns();
            CUresult q = cuStreamQuery(g_w.stream);
            if (q == CUDA_SUCCESS && first_call) {
                /* a proof of a start gap, like the query before
                 * the start event's record: the stream was found
                 * finished before the first launch was queued, so
                 * the GPU was idle at least from the idle kernel's
                 * end to this query */
                pr->start_gap = 1;
                pr->start_gap_query_ns = tq;
            } else if (q == CUDA_SUCCESS) {
                pr->c.drains++;
                if (pr->n_drain < WORKER_PHASED_MAX_EVENT_TIMES)
                    pr->drain_ns[pr->n_drain++] = mono_ns();
            } else if (q != CUDA_ERROR_NOT_READY) {
                PHASED_FAIL(WORKER_PHASED_ERR_STREAM, q, s, iv, 1,
                            "the stream reported a failure before a launch");
            }
        }
    }
    /* Part 2 starts once the start event completed: until then
     * the calls wait behind the idle kernel on purpose. */
    if (!pr->start_seen) {
        CUresult q = cuEventQuery(g_w.phased_bev[0]);
        if (q == CUDA_SUCCESS) {
            pr->start_seen = 1;
            pr->start_seen_ns = mono_ns();
        } else if (q != CUDA_ERROR_NOT_READY) {
            PHASED_FAIL(WORKER_PHASED_ERR_STREAM, q, s, iv, 1,
                        "the start event reported a failure");
        }
    }
    /* The first launch call is the lead-in (§6.4): judged as the start
     * gap, proven or possible, and never as a drain or a possible
     * drain, whichever side of it the start event completed
     * on. */
    int started = pr->start_seen;
    int long_rule = started && !first_call;
    CUresult lr = phased_issue_step(&g_phased_steps[s]);
    uint64_t t1 = mono_ns();
    if (first_call && pr->start_gap)
        pr->start_gap_bound_ns = t1 - pr->bnd[0].issued_ns;
    *last_return = t1;
    uint64_t d = t1 - t0;
    *last_call_ns = d;
    if (!started) {
        /* Calls before the start event completed wait behind the idle
         * kernel by design; they are counted apart, and the longest
         * is the handover call §6.3 asks to measure. */
        pr->c.prestart_calls++;
        if (d > pr->c.longest_prestart_call_ns)
            pr->c.longest_prestart_call_ns = d;
    }
    /* With an idle kernel, a call outside the long-call rule is checked
     * once it passes the threshold's floor: only the idle kernel's rest
     * and the launches before the call were queued, so a stall shorter
     * than the threshold can outlast them.
     * Its verdict still needs the start event to have completed by
     * its end, which shows the idle kernel ended. */
    int handover = pr->idle_pending_at_start
        && d > WORKER_PHASED_LONG_CALL_MIN_NS;
    if (!long_rule && lr == CUDA_SUCCESS && (d > pr->long_call_ns || handover)
            && !(first_call && pr->start_gap)) {
        /* A long call outside the long-call rule (the first call, or one
         * that began before the start event was seen complete and may
         * wait behind the idle kernel by design), past the threshold or,
         * with an idle kernel, its floor. If the start event
         * completed by its end, the GPU may have gone idle inside it.
         * When the idle kernel ended is never computed from the anchor's
         * record time plus idle_ms, which a delayed idle launch moves:
         * the first call is a possible start
         * gap with its length, never a drain (a query before it that
         * found the stream finished has already proven the start gap),
         * and a later one goes to the long-call rule, whose busy proof
         * asks whether an event recorded before the call is still
         * pending after it. */
        int done = pr->start_seen;
        if (!done) {
            CUresult qs = cuEventQuery(g_w.phased_bev[0]);
            if (qs == CUDA_SUCCESS) {
                pr->start_seen = 1;
                pr->start_seen_ns = t1;
                done = 1;
            } else if (qs != CUDA_ERROR_NOT_READY) {
                PHASED_FAIL(WORKER_PHASED_ERR_STREAM, qs, s, iv, 1,
                            "the start event reported a failure");
            }
        }
        if (done && first_call) {
            /* The first call's own record replaces the window's: the
             * parent clears a window that the fit places before the idle
             * kernel's end, and that must not erase a gap inside this
             * call. */
            pr->possible_start_gap = 1;
            pr->possible_start_gap_t0_ns = t0;
            pr->possible_start_gap_call_ns = d;
        } else if (done && !first_call) {
            phased_possible_drain(pr, t0, d, pr->bnd_recorded);
        }
    }
    if (long_rule) {
        /* The longest call and its count cover the same calls as the
         * rule: those behind the idle kernel wait for it by design,
         * so they would only measure idle_ms. */
        pr->c.launch_calls++;
        if (d > pr->c.longest_call_ns) {
            pr->c.longest_call_ns = d;
            pr->longest_call_launch = pr->c.launches_issued;
        }
        if (d > pr->long_call_ns)
            phased_possible_drain(pr, t0, d, pr->bnd_recorded);
    }
    if (lr != CUDA_SUCCESS)
        PHASED_FAIL(WORKER_PHASED_ERR_LAUNCH, lr, s, iv, 1, "a step's launch failed");
    /* the start event's side marker, behind an idle kernel: after
     * every check of the first call, so none of them moves */
    if (first_call && pc->side && pc->idle_func) {
        CUresult cr = phased_side_marker(pr, 0);
        if (cr != CUDA_SUCCESS)
            PHASED_FAIL(WORKER_PHASED_ERR_LAUNCH, cr, s, iv, 1,
                        "issuing the start event's side marker failed");
    }
    return 0;
}

static int phased_measure_trailing(int sock, CUdevice dev, CUcontext *ctx_ptr,
                                   phased_run_t *pr, uint32_t iv) {
    /* Part 3: every K launches, poll the oldest pending events,
     * take the lead, then record the next trailing event, or skip
     * it and count the skip when the whole ring is still pending. */
    uint64_t now = mono_ns();
    CUresult q = phased_poll(pr, now);
    if (q != CUDA_SUCCESS)
        PHASED_FAIL(WORKER_PHASED_ERR_STREAM, q, PHASED_NO, iv, 1,
                    "an event reported a failure");
    /* The lead counts only once a trailing event has completed:
     * before that, launches_complete is 0 and the lead is the
     * launches issued, K at the first check, whatever the
     * queue. From then on the lead is at
     * least K, and K means the GPU had reached the newest
     * trailing event: the queue was within K launches of dry. */
    int64_t lead = (int64_t)(pr->c.launches_issued - pr->c.launches_complete);
    if (pr->c.trailing_seen > 0) {
        pr->c.lead_checks++;
        if (pr->c.min_lead < 0 || lead < pr->c.min_lead)
            pr->c.min_lead = lead;
        if (lead > pr->c.max_lead)
            pr->c.max_lead = lead;
    }
    if (pr->ring_pending < WORKER_PHASED_TRAIL_RING) {
        uint32_t slot = (pr->ring_head + pr->ring_pending) % WORKER_PHASED_TRAIL_RING;
        q = cuEventRecord(g_w.phased_trail[slot], g_w.stream);
        if (q != CUDA_SUCCESS)
            PHASED_FAIL(WORKER_PHASED_ERR_LAUNCH, q, PHASED_NO, iv, 1,
                        "recording a trailing event failed");
        pr->ring_launch[slot] = pr->c.launches_issued;
        pr->ring_pending++;
        pr->c.trailing_records++;
    } else {
        pr->c.trailing_skipped++;
    }
    phased_maybe_progress(sock, pr, now);
    if (phased_overdue(pr, now))
        PHASED_FAIL(WORKER_PHASED_ERR_TIMEOUT, CUDA_SUCCESS, PHASED_NO, iv, 1,
                    "nothing completed within the worker's deadline");
    phased_check_parent(pr, now);
    return 0;
}

static int phased_measure_boundary(int sock, CUdevice dev, CUcontext *ctx_ptr,
                                   phased_run_t *pr, const phased_ctx_t *pc,
                                   uint32_t iv, uint32_t M) {
    /* The interval's end event, and when it was issued. The last one has no
     * launch after it whose query would see a stall since the last call
     * returned (Part 3 may have run in between), so the stream is queried
     * first, as Part 1 does, and the query and the record are timed as one
     * call. */
    uint64_t tb0 = mono_ns();
    uint32_t bnd_before = pr->bnd_recorded;
    int last = (iv + 1 == M);
    if (last) {
        pr->c.queries++;
        CUresult q = cuStreamQuery(g_w.stream);
        if (q == CUDA_SUCCESS) {
            pr->c.drains++;
            if (pr->n_drain < WORKER_PHASED_MAX_EVENT_TIMES)
                pr->drain_ns[pr->n_drain++] = mono_ns();
        } else if (q != CUDA_ERROR_NOT_READY) {
            PHASED_FAIL(WORKER_PHASED_ERR_STREAM, q, PHASED_NO, iv, 1,
                        "the stream reported a failure before the last boundary");
        }
    }
    pr->bnd[iv + 1].issued_ns = mono_ns();
    CUresult cr = cuEventRecord(g_w.phased_bev[iv + 1], g_w.stream);
    if (cr != CUDA_SUCCESS)
        PHASED_FAIL(WORKER_PHASED_ERR_LAUNCH, cr, PHASED_NO, iv, 1,
                    "recording a boundary event failed");
    pr->bnd_recorded = iv + 2;
    if (last) {
        uint64_t tb1 = mono_ns();
        if (tb1 - tb0 > pr->long_call_ns)
            phased_possible_drain(pr, tb0, tb1 - tb0, bnd_before);
    }
    /* its side marker goes out after the timed span, which stays the query
     * and the record alone */
    if (pc->side) {
        cr = phased_side_marker(pr, iv + 1);
        if (cr != CUDA_SUCCESS)
            PHASED_FAIL(WORKER_PHASED_ERR_LAUNCH, cr, PHASED_NO, iv, 1,
                        "issuing a boundary's side marker failed");
    }
    uint64_t now = mono_ns();
    cr = phased_poll(pr, now);
    if (cr != CUDA_SUCCESS)
        PHASED_FAIL(WORKER_PHASED_ERR_STREAM, cr, PHASED_NO, iv, 1,
                    "an event reported a failure");
    phased_maybe_progress(sock, pr, now);
    return 0;
}

static int phased_measure(int sock, CUdevice dev, CUcontext *ctx_ptr,
                          phased_run_t *pr, const phased_ctx_t *pc) {
    /* steps 4 and 5: the launch loop, with the starvation check of §6.4 */
    const uint32_t M = pc->h.intervals, N = pc->h.launches_per_interval;
    const uint32_t S = pc->h.n_steps, K = pc->h.trailing_every;
    const int sampled = (pc->h.flags & WORKER_PHASED_SAMPLED_QUERIES) != 0;
    uint64_t last_return = 0;       /* 0 until the first launch call returned */
    uint64_t last_call_ns = 0;      /* how long the previous launch call lasted */
    uint32_t until_trailing = K;

    for (uint32_t iv = 0; iv < M; iv++) {
        for (uint32_t j = 0; j < N; j++) {
            for (uint32_t s = 0; s < S; s++) {
                int rc = phased_measure_step_call(sock, dev, ctx_ptr, pr, pc, iv, s, K,
                                                  until_trailing, sampled,
                                                  &last_return, &last_call_ns);
                if (rc != 0) return rc;
            }
            pr->c.launches_issued++;
            if (--until_trailing == 0) {
                until_trailing = K;
                int rc = phased_measure_trailing(sock, dev, ctx_ptr, pr, iv);
                if (rc != 0) return rc;
            }
        }
        int brc = phased_measure_boundary(sock, dev, ctx_ptr, pr, pc, iv, M);
        if (brc != 0) return brc;
    }
    pr->loop_end_ns = mono_ns();

    /* step 6: the final drain, a poll loop with 1 ms sleeps, never one
     * blocking wait, so records keep coming */
    for (;;) {
        uint64_t now = mono_ns();
        CUresult cr = phased_poll(pr, now);
        if (cr != CUDA_SUCCESS)
            PHASED_FAIL(WORKER_PHASED_ERR_STREAM, cr, PHASED_NO, PHASED_NO, 1,
                        "an event reported a failure in the final drain");
        if (pr->bnd_seen == M + 1)
            break;
        phased_maybe_progress(sock, pr, now);
        if (phased_overdue(pr, now))
            PHASED_FAIL(WORKER_PHASED_ERR_TIMEOUT, CUDA_SUCCESS, PHASED_NO, PHASED_NO, 1,
                        "nothing completed within the worker's deadline");
        phased_check_parent(pr, now);
        struct timespec sl = {0, 1000 * 1000};
        nanosleep(&sl, NULL);
    }
    pr->drain_end_ns = pr->bnd[M].seen_ns;
    /* the side markers run once their boundaries have passed: wait for the
     * last of them before the closing markers and the read-back */
    if (pc->side) {
        uint64_t done = 0;
        CUresult cr = phased_wait_stream(pr, g_w.phased_side, &done);
        if (cr != CUDA_SUCCESS)
            PHASED_FAIL(cr == CUDA_ERROR_NOT_READY ? WORKER_PHASED_ERR_TIMEOUT
                                                   : WORKER_PHASED_ERR_STREAM,
                        cr == CUDA_ERROR_NOT_READY ? CUDA_SUCCESS : cr, PHASED_NO, PHASED_NO, 1,
                        "the side markers did not finish");
    }
    return 0;
}

static int phased_teardown(int sock, CUdevice dev, CUcontext *ctx_ptr,
                           phased_run_t *pr, const phased_ctx_t *pc) {
    /* step 7: R closing markers, then the buffer back and the FINAL record */
    const uint32_t M = pc->h.intervals;
    uint32_t reason = 0;
    CUresult cr;
    for (uint32_t r = 0; r < pc->h.markers; r++) {
        cr = phased_marker(pr, pc->h.markers + r, &pr->markers[pc->h.markers + r], &reason);
        if (cr != CUDA_SUCCESS)
            PHASED_FAIL(reason, reason == WORKER_PHASED_ERR_TIMEOUT ? CUDA_SUCCESS : cr,
                        PHASED_NO, PHASED_NO, 1, "a closing marker failed");
    }
    /* static: the buffer holds the side markers' slots too, 20 KiB */
    static uint32_t host[WORKER_PHASED_BUF_BYTES / 4];
    cr = cuMemcpyDtoH(host, g_w.phased_buf, WORKER_PHASED_BUF_BYTES);
    if (cr != CUDA_SUCCESS)
        PHASED_FAIL(WORKER_PHASED_ERR_STREAM, cr, PHASED_NO, PHASED_NO, 1,
                    "reading the phased buffer back failed");
    for (uint32_t r = 0; r < 2 * pc->h.markers; r++)
        memcpy(&pr->markers[r].globaltimer_ns,
               (const char *)host + WORKER_PHASED_MARKER_OFFSET + (size_t)r * 8, 8);
    for (uint32_t k = 0; pc->side && k <= M; k++)
        memcpy(&pr->side_rec[k].globaltimer_ns,
               (const char *)host + WORKER_PHASED_BOUNDARY_OFFSET + (size_t)k * 8, 8);

    uint64_t now = mono_ns();
    phased_note_gap(pr, now);
    worker_phased_final_t f;
    memset(&f, 0, sizeof(f));
    f.intervals = M;
    f.launches_per_interval = pc->h.launches_per_interval;
    f.n_steps = pc->h.n_steps;
    f.trailing_every = pc->h.trailing_every;
    f.markers = pc->h.markers;
    f.flags = pc->h.flags;
    f.has_idle = pc->idle_func != NULL;
    f.n_boundaries = M + 1;
    f.n_drain_times = pr->n_drain;
    f.n_possible_times = pr->n_possible;
    f.n_trailing_times = pr->n_trail;
    f.trailing_stride = (uint32_t)pr->trail_stride;
    f.pilot_ns = pc->h.pilot_ns;
    f.long_call_ns = pr->long_call_ns;
    f.request_ns = pr->request_ns;
    f.anchor_issued_ns = pr->anchor_issued_ns;
    f.start_seen_ns = pr->start_seen_ns;
    f.loop_end_ns = pr->loop_end_ns;
    f.drain_end_ns = pr->drain_end_ns;
    f.longest_call_launch = pr->longest_call_launch;
    f.counters = pr->c;
    f.start_gap = pr->start_gap;
    f.start_gap_bound_ns = pr->start_gap_bound_ns;
    f.start_gap_query_ns = pr->start_gap_query_ns;
    f.possible_start_gap = pr->possible_start_gap;
    f.possible_start_gap_t0_ns = pr->possible_start_gap_t0_ns;
    f.possible_start_gap_call_ns = pr->possible_start_gap_call_ns;
    f.start_record_query_ns = pr->start_record_query_ns;
    f.start_record_end_ns = pr->start_record_end_ns;
    f.idle_pending_at_start = pr->idle_pending_at_start;
    f.stall_fired = pr->stall_fired;
    f.stall_launch = pr->stall_launch;
    f.stall_t0_ns = pr->stall_t0_ns;
    f.stall_ns = pr->stall_ns;
    f.stall_asked_ns = pr->stall_asked_ns;
    f.stall_prev_call_ns = pr->stall_prev_call_ns;
    f.stall_lead = pr->stall_lead;
    size_t n_mark = 2 * (size_t)pc->h.markers;
    size_t total = sizeof(f) + WORKER_PHASED_IDLE_WORDS * 4
        + n_mark * sizeof(worker_phased_marker_t)
        + (size_t)(M + 1) * sizeof(worker_phased_boundary_t)
        + (size_t)pr->n_drain * sizeof(uint64_t)
        + (size_t)pr->n_possible * sizeof(worker_phased_call_t)
        + (size_t)pr->n_trail * sizeof(worker_phased_trailing_t)
        + (pc->side ? (size_t)(M + 1) * sizeof(worker_phased_side_t) : 0);
    cr = mgpu_wait(0);
    if (cr != CUDA_SUCCESS)
        PHASED_FAIL(WORKER_PHASED_ERR_LAUNCH, cr, PHASED_NO, PHASED_NO, 1,
                    "helper completion failed after the GPU zero timing interval");
    phased_record_header(sock, WORKER_PHASED_REC_FINAL, total);
    phased_write(sock, &f, sizeof(f));
    phased_write(sock, (const char *)host + WORKER_PHASED_IDLE_OFFSET,
                 WORKER_PHASED_IDLE_WORDS * 4);
    phased_write(sock, pr->markers, n_mark * sizeof(worker_phased_marker_t));
    phased_write(sock, pr->bnd, (size_t)(M + 1) * sizeof(worker_phased_boundary_t));
    phased_write(sock, pr->drain_ns, (size_t)pr->n_drain * sizeof(uint64_t));
    phased_write(sock, pr->possible, (size_t)pr->n_possible * sizeof(worker_phased_call_t));
    phased_write(sock, pr->trail, (size_t)pr->n_trail * sizeof(worker_phased_trailing_t));
    if (pc->side)
        phased_write(sock, pr->side_rec, (size_t)(M + 1) * sizeof(worker_phased_side_t));
    return 0;
}

#undef PHASED_FAIL
#undef PHASED_NO

/* The request after its payload is read: parse, resolve, then §6.2 steps
 * 1-7. Any CUDA failure from the first queued work on ends with an ERROR
 * record and a context reset. */
static int phased_run(int sock, worker_config_t *cfg, CUdevice dev, CUcontext *ctx_ptr,
                      phased_run_t *pr, char *payload, uint32_t len) {
    phased_ctx_t pc;
    int rc = phased_setup(sock, cfg, dev, ctx_ptr, pr, &pc, payload, len);
    if (rc != 0) return rc;
    rc = phased_warmup(sock, dev, ctx_ptr, pr, &pc);
    if (rc != 0) return rc;
    rc = phased_measure(sock, dev, ctx_ptr, pr, &pc);
    if (rc != 0) return rc;
    return phased_teardown(sock, dev, ctx_ptr, pr, &pc);
}

/* PHASED: read the whole payload first, so every refusal after it leaves the
 * stream framed, then run it (phased_run). */
int handle_phased(int sock, worker_config_t *cfg, CUdevice dev, CUcontext *ctx_ptr) {
    phased_run_t *pr = &g_pr;
    memset(pr, 0, sizeof(*pr));
    pr->request_ns = mono_ns();
    pr->last_progress_ns = pr->request_ns;
    pr->next_parent_ns = pr->request_ns + 1000000000ull;
    pr->trail_stride = 1;
    pr->c.min_lead = -1;
    pr->c.max_lead = -1;
    uint64_t other = (uint64_t)cfg->func_name_len + cfg->kernel_data_len;
    uint32_t len = cfg->param_buffer_len;
    if (other) {
        if (drain_socket_bytes(sock, other + len) != 0) return -3;
        return phased_fail(sock, dev, ctx_ptr, WORKER_PHASED_ERR_REQUEST, CUDA_SUCCESS,
                           WORKER_PHASED_NONE, WORKER_PHASED_NONE, 0, 0,
                           "PHASED carries only its payload (param_buffer_len)");
    }
    char *payload = malloc(len ? len : 1);
    if (!payload) {
        if (drain_socket_bytes(sock, len) != 0) return -3;
        return phased_fail(sock, dev, ctx_ptr, WORKER_PHASED_ERR_RESOURCE, CUDA_SUCCESS,
                           WORKER_PHASED_NONE, WORKER_PHASED_NONE, 0, 0,
                           "no host memory for the payload");
    }
    if (len && ipc_recv_bytes(sock, payload, len) != 0) {
        free(payload);
        return -3;
    }
    if (mgpu_count() > 1 && mgpu_copy() != CUDA_SUCCESS) {
        free(payload);
        return phased_fail(sock, dev, ctx_ptr, WORKER_PHASED_ERR_RESOURCE, CUDA_SUCCESS,
                           WORKER_PHASED_NONE, WORKER_PHASED_NONE, 0, 0,
                           "multi-GPU buffer replication failed");
    }
    int rc = phased_run(sock, cfg, dev, ctx_ptr, pr, payload, len);
    free(payload);
    return rc;
}
