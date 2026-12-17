#include "worker_state.h"
#include "kparams.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* One entry of the v8 globals block (kbox_protocol.h, WORKER_FLAG_GLOBALS). */
typedef struct {
    char name[WORKER_MAX_GLOBAL_NAME + 1];
    uint32_t op;
    uint32_t nbytes;
    char *data;          /* WRITE payload, else NULL */
    CUdeviceptr ptr;     /* resolved before the launch */
    size_t size;
} run_global_t;

static void free_globals(run_global_t *gl, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        free(gl[i].data);
        gl[i].data = NULL;
    }
}

/* Read the globals block. Returns 0 with *count and *read_total filled;
 * -1 on a framing error (the stream is unusable then: the caller exits
 * the daemon, as for every other framing fault). *count always says how
 * many entries hold a malloc'd payload. */
static int recv_globals_block(int sock, run_global_t *gl, uint32_t *count, size_t *read_total) {
    uint32_t n = 0;
    *count = 0;
    *read_total = 0;
    if (ipc_recv_bytes(sock, &n, sizeof(n)) != 0) return -1;
    if (n > WORKER_MAX_GLOBALS) {
        fprintf(stderr, "[worker] GLOBALS: count=%u > %d\n", n, WORKER_MAX_GLOBALS);
        return -1;
    }
    for (uint32_t i = 0; i < n; i++) {
        uint32_t hdr[3];
        if (ipc_recv_bytes(sock, hdr, sizeof(hdr)) != 0) return -1;
        uint32_t name_len = hdr[0], op = hdr[1], nbytes = hdr[2];
        if (name_len == 0 || name_len > WORKER_MAX_GLOBAL_NAME ||
            op > WORKER_GLOBAL_READ || nbytes > WORKER_MAX_GLOBAL_BYTES) {
            fprintf(stderr, "[worker] GLOBALS[%u]: bad entry (name_len=%u op=%u "
                            "nbytes=%u)\n", i, name_len, op, nbytes);
            return -1;
        }
        run_global_t *g = &gl[i];
        memset(g, 0, sizeof(*g));
        if (ipc_recv_bytes(sock, g->name, name_len) != 0) return -1;
        g->name[name_len] = '\0';
        g->op = op;
        g->nbytes = nbytes;
        *count = i + 1;
        if (op == WORKER_GLOBAL_WRITE && nbytes > 0) {
            g->data = malloc(nbytes);
            if (!g->data || ipc_recv_bytes(sock, g->data, nbytes) != 0) return -1;
        }
        if (op == WORKER_GLOBAL_READ) *read_total += nbytes;
    }
    return 0;
}

static int drain_run_tail_error(int sock, uint32_t param_buffer_len, int has_globals,
                                run_global_t *gl, uint32_t *ngl, size_t *read_total) {
    int drained = drain_socket_bytes(sock, param_buffer_len);
    if (drained == 0 && has_globals)
        drained = recv_globals_block(sock, gl, ngl, read_total);
    free_globals(gl, *ngl);
    send_status_pad(sock, 1, 0, drained == 0 ? *read_total : 0);
    return drained == 0 ? 1 : -3;
}

static int run_resolve_func(int sock, const worker_config_t *cfg, int has_globals,
                            run_global_t *gl, uint32_t *ngl, size_t *read_total,
                            CUfunction *out_func) {
    if (cfg->func_name_len == 0 && cfg->kernel_data_len == 0 && g_w.last_func) {
        /* Fastest path: same kernel as last call — no recv, no lookup */
        *out_func = g_w.last_func;
        return 0;
    }

    char *func_name = malloc(cfg->func_name_len + 1);
    if (!func_name) {
        send_status(sock, 1, 0);
        return -1;
    }
    if (cfg->func_name_len > 0 &&
        ipc_recv_bytes(sock, func_name, cfg->func_name_len) != 0) {
        free(func_name);
        send_status(sock, 1, 0);
        return -1;
    }
    func_name[cfg->func_name_len] = '\0';

    CUfunction func = NULL;
    if (cfg->kernel_data_len > 0) {
        /* Full cubin sent — load and cache */
        char *kernel_data = malloc(cfg->kernel_data_len + 1);
        if (!kernel_data) {
            free(func_name);
            send_status(sock, 1, 0);
            return -1;
        }
        if (ipc_recv_bytes(sock, kernel_data, cfg->kernel_data_len) != 0) {
            free(func_name);
            free(kernel_data);
            send_status(sock, 1, 0);
            return -1;
        }
        kernel_data[cfg->kernel_data_len] = '\0';
        if (load_and_get_func(kernel_data, cfg->kernel_data_len,
                              func_name, &func) != 0) {
            /* Load failed: drop the fast-path handle so a subsequent
               zero-length RUN for this (optimistically-cached) cubin hits
               a clean cache-miss error instead of launching the previous
               kernel on this request's buffers. */
            g_w.last_func = NULL;
            g_w.last_func_module = NULL;
            free(func_name);
            free(kernel_data);
            return drain_run_tail_error(sock, cfg->param_buffer_len, has_globals,
                                        gl, ngl, read_total);
        }
        free(kernel_data);
    } else {
        /* No cubin — hash is in _reserved[0..1], look up in cache */
        uint64_t hash;
        memcpy(&hash, cfg->_reserved, sizeof(hash));
        func = cache_get_func(hash, func_name);
        if (!func) {
            fprintf(stderr, "[worker] Cache miss for hash=%016llx func='%s'\n",
                    (unsigned long long)hash, func_name);
            free(func_name);
            return drain_run_tail_error(sock, cfg->param_buffer_len, has_globals,
                                        gl, ngl, read_total);
        }
    }
    free(func_name);
    g_w.last_func = func;
    g_w.last_func_module = module_of_func(func);
    *out_func = func;
    return 0;
}

static int run_apply_globals(int sock, CUfunction func, CUstream stream,
                             int background, run_global_t *gl, uint32_t ngl,
                             size_t read_total) {
    if (ngl == 0)
        return 0;

    CUmodule mod = module_of_func(func);
    if (!mod) {
        fprintf(stderr, "[worker] GLOBALS: no module for the launched function\n");
        free_globals(gl, ngl);
        send_status_pad(sock, 1, 0, read_total);
        return 1;
    }
    for (uint32_t i = 0; i < ngl; i++) {
        run_global_t *g = &gl[i];
        CUresult gr = cuModuleGetGlobal(&g->ptr, &g->size, mod, g->name);
        if (gr != CUDA_SUCCESS) {
            const char *name = NULL;
            cuGetErrorName(gr, &name);
            fprintf(stderr, "[worker] GLOBALS: symbol '%s' not found: %s\n",
                    g->name, name ? name : "?");
            free_globals(gl, ngl);
            send_status_pad(sock, 1, 0, read_total);
            return 1;
        }
        if ((g->op == WORKER_GLOBAL_WRITE || g->op == WORKER_GLOBAL_READ)
                && g->nbytes > g->size) {
            fprintf(stderr, "[worker] GLOBALS: '%s' is %zu bytes, op asks %u\n",
                    g->name, g->size, g->nbytes);
            free_globals(gl, ngl);
            send_status_pad(sock, 1, 0, read_total);
            return 1;
        }
        CUresult wr = CUDA_SUCCESS;
        if (g->op == WORKER_GLOBAL_ZERO)
            wr = cuMemsetD8Async(g->ptr, 0, g->size, stream);
        else if (g->op == WORKER_GLOBAL_WRITE && g->nbytes > 0)
            wr = cuMemcpyHtoDAsync(g->ptr, g->data, g->nbytes, stream);
        if (wr == CUDA_SUCCESS && g->op != WORKER_GLOBAL_READ)
            wr = mgpu_global(mod, g->name, g->data, g->nbytes,
                             g->op == WORKER_GLOBAL_ZERO, background);
        if (wr != CUDA_SUCCESS) {
            const char *name = NULL;
            cuGetErrorName(wr, &name);
            fprintf(stderr, "[worker] GLOBALS: '%s' op %u failed: %s\n",
                    g->name, g->op, name ? name : "?");
            free_globals(gl, ngl);
            send_status_pad(sock, 1, 0, read_total);
            return 1;
        }
    }
    /* a pageable HtoDAsync stages the host bytes before it returns, so the
       payloads can go now; the stream order puts the copy before the launch */
    free_globals(gl, ngl);
    return 0;
}

static int run_prepare_buffers(int sock, worker_config_t *cfg, uint32_t flags,
                               int has_globals, CUfunction func,
                               run_global_t *gl, uint32_t ngl,
                               size_t read_total, CUstream *out_stream,
                               int *out_timed) {
    int time_launch = (flags & WORKER_FLAG_TIME_LAUNCH) != 0;
    int background = (flags & WORKER_FLAG_BACKGROUND) != 0;

    if (mgpu_count() > 1) {
        if (cfg->param_buffer_len % mgpu_count()) {
            fprintf(stderr, "[worker] multi-GPU requires one parameter image per device\n");
            free_globals(gl, ngl);
            send_status_pad(sock, 1, 0, read_total);
            return 1;
        }
        cfg->param_buffer_len /= mgpu_count();
        if ((flags & WORKER_FLAG_REPLICATE) && mgpu_copy() != CUDA_SUCCESS) {
            free_globals(gl, ngl);
            send_status_pad(sock, 1, 0, read_total);
            return 1;
        }
    }
    /* Only a RUN that asks for the kernel time is counted, and a synchronous one's reply float
     * carries it (kernel_time_report): timed by its own event pair (g_w.kernel_ev), or inside a
     * window by the window; a TIME_LAUNCH kernel by neither, so the report says unknown. A
     * client with KBOX_TIME_SPLIT=0 never asks, and its RUNs record no pair. */
    int report = (flags & WORKER_FLAG_KERNEL_TIME) != 0;
    int counted = report && !background && !time_launch;
    *out_timed = counted && !g_w.window_timed;
    if (counted && g_w.window_timed)
        g_w.timing_runs++;
    if (report && time_launch)
        g_w.kernel_untimed++;

    /* A READ needs the launch to have finished on THIS request. */
    if (read_total > 0 && (background || time_launch || (flags & WORKER_FLAG_NO_SYNC))) {
        fprintf(stderr, "[worker] GLOBALS: a READ needs a synchronous RUN "
                        "(no BACKGROUND / TIME_LAUNCH / NO_SYNC) — rejecting\n");
        free_globals(gl, ngl);
        send_status_pad(sock, 1, 0, read_total);
        return 1;
    }
    if (background && time_launch) {
        fprintf(stderr, "[worker] BACKGROUND with TIME_LAUNCH — rejecting\n");
        free_globals(gl, ngl);
        send_status_pad(sock, 1, 0, read_total);
        return 1;
    }

    /* The kernel was compiled expecting a leading scratch argument; launching
     * without it would shift every arg one slot and corrupt through the first
     * input's pointer. Reject loudly instead (bind_layout now fails when the
     * scratch alloc fails, so this is a second line of defense). */
    if ((flags & WORKER_FLAG_PASS_SCRATCH) && !g_w.scratch_ptr) {
        fprintf(stderr, "[worker] PASS_SCRATCH requested but no scratch "
                        "allocation exists — rejecting launch\n");
        free_globals(gl, ngl);
        send_status_pad(sock, 1, 0, read_total);
        return 1;
    }
    if (!g_w.stream)
        cuStreamCreate(&g_w.stream, 0);
    if (background && !g_w.bg_stream)
        cuStreamCreate(&g_w.bg_stream, CU_STREAM_NON_BLOCKING);
    CUstream stream = background ? g_w.bg_stream : g_w.stream;
    *out_stream = stream;

    /* A peer may still write into these buffers after GPU zero has finished.
       Finish the previous foreground launches before any new setup writes. */
    if (mgpu_count() > 1 && (!(flags & WORKER_FLAG_NO_MEMSET) ||
        cfg->scratch_zero_bytes || has_globals) && mgpu_barrier(g_w.stream) != CUDA_SUCCESS) {
        free_globals(gl, ngl);
        send_status_pad(sock, 1, 0, read_total);
        return 1;
    }

    if (!(flags & WORKER_FLAG_NO_MEMSET)) {
        // Normal clear is 0 (accumulation kernels read their zero-init output).
        // WORKER_FLAG_POISON_CLEAR fills 0xFF instead (NaN for floats, -1/max for
        // ints) for the eval's write-coverage recheck of an all-zero-expected
        // output: a kernel that writes nothing leaves the poison and is caught.
        unsigned char clear_byte =
            (flags & WORKER_FLAG_POISON_CLEAR) ? 0xFFu : 0x00u;
        for (int i = 0; i < g_w.num_outputs; i++) {
            int idx = g_w.num_inputs + i;
            CUdeviceptr out_ptr = g_w.ptrs[idx];
            cuMemsetD8Async(out_ptr, clear_byte, g_w.buf_sizes[idx], g_w.stream);
            if (mgpu_clear(out_ptr, g_w.buf_sizes[idx], clear_byte, 0) != CUDA_SUCCESS) {
                free_globals(gl, ngl);
                send_status_pad(sock, 1, 0, read_total);
                return 1;
            }
        }
    }

    if (cfg->scratch_zero_bytes > 0 && g_w.scratch_ptr) {
        /* Round the byte count up to a whole 4-byte word in size_t. Doing the
           +3 in uint32 would wrap for scratch_zero_bytes near UINT32_MAX and
           yield zero_span==0 (wrongly accepted, zeroing nothing). */
        size_t zero_span = ((size_t)cfg->scratch_zero_bytes + 3u) & ~(size_t)3u;
        uint32_t zero_u32 = (uint32_t)(zero_span / 4);
        /* Bounds-check the wire-supplied offset/length against the usable
           scratch region [g_w.scratch_ptr, g_w.scratch_alloc_base+g_w.scratch_alloc_size).
           Without this a buggy/malicious same-UID client could memset outside the
           allocation (illegal address or adjacent-mapping corruption). */
        size_t used = (size_t)(g_w.scratch_ptr - g_w.scratch_alloc_base);
        size_t usable = (g_w.scratch_alloc_size > used) ? (g_w.scratch_alloc_size - used) : 0;
        size_t off = (size_t)cfg->scratch_zero_offset;
        if (off > usable || zero_span > usable - off) {
            fprintf(stderr,
                    "[worker] scratch_zero out of bounds: offset=%u bytes=%u "
                    "usable=%zu — rejecting\n",
                    cfg->scratch_zero_offset, cfg->scratch_zero_bytes, usable);
            free_globals(gl, ngl);
            send_status_pad(sock, 1, 0, read_total);
            return 1;
        }
        cuMemsetD32Async(g_w.scratch_ptr + cfg->scratch_zero_offset, 0, zero_u32, g_w.stream);
        if (mgpu_clear(g_w.scratch_ptr + cfg->scratch_zero_offset, zero_span, 0, 0) != CUDA_SUCCESS) {
            free_globals(gl, ngl);
            send_status_pad(sock, 1, 0, read_total);
            return 1;
        }
    }

    /* v8 globals: resolve every symbol in the launched function's module,
       then zero / write BEFORE the launch, on the launch stream (the write
       is a synchronous HtoD, ordered before the launch). Reads happen after
       the sync below. An unknown symbol or an over-long write is a request
       error: the stream is framed, so reply and keep serving. */
    int grc = run_apply_globals(sock, func, stream, background, gl, ngl, read_total);
    if (grc != 0)
        return grc;

    /* Every replica's initialization must finish before a peer can read it. */
    if (mgpu_count() > 1 && (!(flags & WORKER_FLAG_NO_MEMSET)
            || cfg->scratch_zero_bytes || ngl)) {
        CUresult ready = cuStreamSynchronize(g_w.stream);
        if (ready == CUDA_SUCCESS) ready = mgpu_wait(0);
        if (ready != CUDA_SUCCESS) {
            send_status_pad(sock, 1, 0, read_total);
            return 1;
        }
    }
    return 0;
}

static int run_alloc_time_events(int sock, size_t read_total,
                                 CUevent *ev_start, CUevent *ev_end) {
    if (g_w.event_count >= MAX_EVENT_POOL) {
        fprintf(stderr, "[worker] TIME_LAUNCH pool exhausted (MAX_EVENT_POOL=%d) — "
                        "drain it before queuing more.\n", MAX_EVENT_POOL);
        send_status_pad(sock, 1, 0, read_total);
        return 1;
    }
    int idx = g_w.event_count * 2;
    /* Grow pool lazily so sessions that never use TIME_LAUNCH pay no cost. */
    while (g_w.event_pool_alloc <= idx + 1) {
        CUresult ev_err = cuEventCreate(
            &g_w.event_pool[g_w.event_pool_alloc], CU_EVENT_DEFAULT);
        if (ev_err != CUDA_SUCCESS) {
            /* Don't advance the pool count past a failed handle, or later
               cuEventRecord/cuEventElapsedTime would use a NULL/invalid
               event and report bogus timings. */
            g_w.event_pool[g_w.event_pool_alloc] = NULL;
            fprintf(stderr,
                    "[worker] cuEventCreate failed growing TIME_LAUNCH pool\n");
            send_status_pad(sock, 1, 0, read_total);
            return 1;
        }
        g_w.event_pool_alloc++;
    }
    *ev_start = g_w.event_pool[idx];
    *ev_end = g_w.event_pool[idx + 1];
    g_w.event_count++;
    return 0;
}

static int run_launch(int sock, const worker_config_t *cfg, uint32_t flags,
                      CUfunction func, CUstream stream, char *param_buf,
                      size_t read_total, int timed) {
    int time_launch = (flags & WORKER_FLAG_TIME_LAUNCH) != 0;
    int background = (flags & WORKER_FLAG_BACKGROUND) != 0;
    int cooperative = (flags & WORKER_FLAG_COOPERATIVE) != 0;

    /* The first run after start_timing records the start HERE, after every
       harness step of this request (output clear, scratch zero, globals) and
       right before the launch: none of that setup is timed, and neither is
       the gap between the START_TIMING and RUN messages (a NO_MEMSET run used
       to keep START_TIMING's early event and time that gap). Later runs of a
       multi-step benchmark keep their memsets inside the window: realistic
       pipeline overhead between kernels. A first occupancy query below moves
       the start past itself (timing_window_past_query). */
    int opened_window = timing_window_open();
    g_w.fit_asked = 0;

    unsigned int gx = cfg->grid[0];
    unsigned int gy = cfg->grid[1];
    unsigned int gz = cfg->grid[2];
    unsigned int bx = cfg->block[0] ? cfg->block[0] : 256;
    unsigned int by = cfg->block[1] ? cfg->block[1] : 1;
    unsigned int bz = cfg->block[2] ? cfg->block[2] : 1;

    /* Opt into dynamic shared memory past the 48 KB default (kbox_smem_opt_in): the
       Hopper/Blackwell large-smem carveout. */
    kbox_smem_opt_in(func, cfg->smem_bytes);

    void *kp_args[WORKER_MAX_KERNEL_PARAMS] = {0};
    void *def_args[MAX_BUFS * 2 + 2];
    unsigned int n_val = cfg->n;
    size_t param_size = cfg->param_buffer_len;
    void *extra_buf[5] = {
        CU_LAUNCH_PARAM_BUFFER_POINTER, param_buf,
        CU_LAUNCH_PARAM_BUFFER_SIZE, &param_size,
        CU_LAUNCH_PARAM_END
    };
    void **launch_args = NULL;
    void **launch_extra = NULL;
    int coop_check = cooperative;

    if (param_buf && (flags & WORKER_FLAG_KERNEL_PARAMS)) {
        uint32_t num_params = 0;
        const char *why = NULL;
        CUresult prc = kbox_kparams_parse(
            func, param_buf, cfg->param_buffer_len,
            WORKER_MAX_KERNEL_PARAMS, kp_args, &num_params, &why);
        if (prc != CUDA_SUCCESS) {
            fprintf(stderr, "[worker] KERNEL_PARAMS rejected: %s (len=%u)\n",
                    why ? why : "invalid", cfg->param_buffer_len);
            free(param_buf);
            send_status_pad(sock, 1, 0, read_total);
            return 1;
        }
        (void)num_params;
        if (gx == 0) { gx = 1; gy = 1; gz = 1; }
        launch_args = kp_args;
    } else if (param_buf) {
        /* The param-buffer ABI cannot carry a cooperative launch: the driver
         * returns CUDA_ERROR_INVALID_VALUE when `extra` is used for a
         * cooperative kernel. Python already refuses this pair with a clear
         * message; refuse it here too so a hand-rolled client gets the CAUSE
         * instead of a bare INVALID_VALUE. The request was fully read, so the
         * stream stays in sync — reply with an error status and keep serving
         * (same style as the other in-handler rejects). */
        if (cooperative) {
            fprintf(stderr, "[worker] Launch failed: COOPERATIVE with the "
                            "param-buffer ABI — a cooperative launch needs "
                            "WORKER_FLAG_KERNEL_PARAMS (the driver rejects "
                            "`extra` for cooperative kernels)\n");
            free(param_buf);
            send_status_pad(sock, 1, 0, read_total);
            return 1;
        }
        if (gx == 0) { gx = 1; gy = 1; gz = 1; }
        launch_extra = extra_buf;
        coop_check = 0;
    } else {
        int ai = 0;
        if ((flags & WORKER_FLAG_PASS_SCRATCH) && g_w.scratch_ptr)
            def_args[ai++] = &g_w.scratch_ptr;
        for (int i = 0; i < g_w.count; i++)
            def_args[ai++] = &g_w.ptrs[i];
        def_args[ai++] = &n_val;
        if (gx == 0) {
            gx = (n_val + bx - 1) / bx;
            gy = 1;
            gz = 1;
        }
        launch_args = def_args;
    }

    CUresult fit_rc = cluster_fit_ahead(func, gx, gy, gz, bx, by, bz, cfg->smem_bytes,
                                        stream, coop_check);
    timing_window_past_query(opened_window);
    if (fit_rc != CUDA_SUCCESS) {
        free(param_buf);
        send_status_pad(sock, 1, 0, read_total);
        return mgpu_poisoned() ? -1 : 1;
    }
    /* TIME_LAUNCH: reserve event pair BEFORE mgpu_helpers() launches helpers so an
       event exhaustion or cuEventCreate error never runs helpers on GPU >= 1. */
    CUevent ev_start = NULL, ev_end = NULL;
    if (time_launch && run_alloc_time_events(sock, read_total, &ev_start, &ev_end) != 0) {
        free(param_buf);
        return 1;
    }
    /* a grid the check refused launches on no GPU, helpers included */
    CUresult launch_rc = mgpu_helpers(
        func, gx, gy, gz, bx, by, bz, cfg->smem_bytes, param_buf, cfg->param_buffer_len,
        (flags & WORKER_FLAG_KERNEL_PARAMS) != 0, cooperative, background);
    if (launch_rc != CUDA_SUCCESS) {
        if (time_launch && g_w.event_count > 0)
            g_w.event_count--;
        free(param_buf);
        send_status_pad(sock, 1, 0, read_total);
        return mgpu_poisoned() ? -1 : 1;
    }
    if (time_launch) cuEventRecord(ev_start, g_w.stream);
    kernel_pair_reserve(timed);
    launch_rc = launch_maybe_cluster(
        func, gx, gy, gz, bx, by, bz, cfg->smem_bytes, stream,
        launch_args, launch_extra, coop_check);
    if (time_launch) cuEventRecord(ev_end, g_w.stream);
    kernel_pair_close(launch_rc);

    free(param_buf);

    if (launch_rc != CUDA_SUCCESS) {
        if (time_launch && g_w.event_count > 0)
            g_w.event_count--;
        const char *name = NULL;
        cuGetErrorName(launch_rc, &name);
        fprintf(stderr, "[worker] Launch failed: %s (%d)\n",
                name ? name : "?", (int)launch_rc);
        send_status_pad(sock, 1, 0, read_total);
        return 1;
    }
    if (!g_w.timing_window)             /* inside a START_TIMING window, END_TIMING writes them */
        exec_fits_flush();              /* after the launch and its end event, before the reply */
    return 0;
}

static int run_collect_outputs(int sock, const worker_config_t *cfg,
                               CUdevice dev, CUcontext *ctx_ptr,
                               uint32_t flags, const run_global_t *gl,
                               uint32_t ngl, size_t read_total) {
    if (flags & (WORKER_FLAG_BACKGROUND | WORKER_FLAG_TIME_LAUNCH | WORKER_FLAG_NO_SYNC)) {
        /* BACKGROUND: queued on the background stream; next SYNC or sync RUN joins it.
         * TIME_LAUNCH: events queued around the launch; elapsed drained by DRAIN_EVENTS. */
        send_status(sock, 0, 0);
        return 0;
    }
    int report = (flags & WORKER_FLAG_KERNEL_TIME) != 0;

    int rc = sync_stream(cfg->timeout_ms, dev, ctx_ptr);
    if (rc == -1) {
        send_status_pad(sock, 1, 0, read_total);
        return -1;
    }
    if (rc != 0) {
        send_status_pad(sock, wait_status(rc), 0, read_total);
        return 1;
    }

    if (read_total > 0) {
        /* Every READ into one host buffer first: a failed copy must still
           answer with a full-length (error) reply. */
        char *rd = malloc(read_total);
        if (!rd) { send_status_pad(sock, 1, 0, read_total); return 1; }
        size_t off = 0;
        for (uint32_t i = 0; i < ngl; i++) {
            const run_global_t *g = &gl[i];
            if (g->op != WORKER_GLOBAL_READ || g->nbytes == 0) continue;
            CUresult rr = cuMemcpyDtoH(rd + off, g->ptr, g->nbytes);
            if (rr != CUDA_SUCCESS) {
                const char *name = NULL;
                cuGetErrorName(rr, &name);
                fprintf(stderr, "[worker] GLOBALS: read of '%s' failed: %s\n",
                        g->name, name ? name : "?");
                free(rd);
                send_status_pad(sock, 1, 0, read_total);
                return 1;
            }
            off += g->nbytes;
        }
        send_status(sock, 0, report ? kernel_time_report() : 0);
        ipc_send_bytes(sock, rd, read_total);
        free(rd);
        return 0;
    }

    send_status(sock, 0, report ? kernel_time_report() : 0);
    return 0;
}

int handle_run(int sock, worker_config_t *cfg, CUdevice dev, CUcontext *ctx_ptr) {
    if (!g_w.active) {
        fprintf(stderr, "[worker] RUN without prior SETUP\n");
        int drained = drain_socket_bytes(sock,
                (uint64_t)cfg->func_name_len + cfg->kernel_data_len +
                cfg->param_buffer_len);
        /* a globals block may follow; its length is unknown here, so a
         * v8 RUN before SETUP cannot keep the stream: exit like a framing
         * fault (the parent respawns the worker) */
        if (cfg->flags & WORKER_FLAG_GLOBALS) { send_status(sock, 1, 0); return -1; }
        send_status(sock, 1, 0);
        return drained == 0 ? 1 : -3;
    }

    CUfunction func = NULL;
    char *param_buf = NULL;
    run_global_t gl[WORKER_MAX_GLOBALS];
    uint32_t ngl = 0;
    size_t read_total = 0;
    uint32_t flags = cfg->flags;
    /* the bytes after the param buffer that an early error must still eat */
    int has_globals = (flags & WORKER_FLAG_GLOBALS) != 0;

    int rrc = run_resolve_func(sock, cfg, has_globals, gl, &ngl, &read_total, &func);
    if (rrc != 0)
        return rrc;

    if (cfg->param_buffer_len > 0) {
        param_buf = malloc(cfg->param_buffer_len);
        if (!param_buf || ipc_recv_bytes(sock, param_buf, cfg->param_buffer_len) != 0) {
            free(param_buf);
            send_status(sock, 1, 0);
            return -1;
        }
    }

    /* v8 globals block: read it in full FIRST so every later error reply
     * can pad to read_total and the stream stays framed. */
    if (has_globals) {
        if (recv_globals_block(sock, gl, &ngl, &read_total) != 0) {
            free_globals(gl, ngl);
            free(param_buf);
            send_status(sock, 1, 0);
            return -1;
        }
    }

    CUstream stream = NULL;
    int timed = 0;
    int prc = run_prepare_buffers(sock, cfg, flags, has_globals, func,
                                  gl, ngl, read_total, &stream, &timed);
    if (prc != 0) {
        free(param_buf);
        return prc;
    }

    int lrc = run_launch(sock, cfg, flags, func, stream, param_buf, read_total, timed);
    if (lrc != 0)
        return lrc;

    return run_collect_outputs(sock, cfg, dev, ctx_ptr, flags, gl, ngl, read_total);
}
