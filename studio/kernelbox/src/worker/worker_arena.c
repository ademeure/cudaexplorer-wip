#include "worker_state.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <unistd.h>

/* The fd table of one BIND_LAYOUT (protocol v15): its entries and, per
 * entry, where its chunks' fds start in fds[]. */
typedef struct {
    uint32_t n;
    worker_placed_fd_t e[WORKER_MAX_PLACED];
    uint32_t first_fd[WORKER_MAX_PLACED];
    uint32_t n_fds;
    int fds[WORKER_MAX_PLACED_FDS];
} placed_fd_table_t;

static int bind_layout_tables(int sock, worker_config_t *cfg, CUdevice dev,
                              worker_setup_layout_t *layout,
                              uint32_t n_names, const placed_fd_table_t *ft);

static int check_stream_or_fault(CUresult r, const char *what) {
    if (r == CUDA_SUCCESS)
        return KBOX_RELEASE_OK;
    if (r == CUDA_ERROR_NOT_READY)
        return KBOX_RELEASE_BUSY;
    const char *name = NULL;
    cuGetErrorName(r, &name);
    fprintf(stderr, "[worker] %s failed (%s); detach unsafe\n",
            what, name ? name : "?");
    g_w.detach_failures++;
    return KBOX_RELEASE_DETACH_FAILED;
}

static int unmap_placed_slots(void) {
    int bad = 0;
    for (int i = 0; i < MAX_BUFS * 2; i++) {
        if (!g_w.local_va[i]) continue;
        if (g_w.local_size[i] && (cuMemUnmap(g_w.local_va[i], g_w.local_size[i]) != CUDA_SUCCESS
                || cuMemAddressFree(g_w.local_va[i], g_w.local_size[i]) != CUDA_SUCCESS))
            bad++;
        g_w.local_va[i] = 0;
        g_w.local_size[i] = 0;
    }
    if (mgpu_unplace() != CUDA_SUCCESS) bad++;   /* the multi-GPU copies, all at once */
    g_w.detach_failures += bad;
    return bad ? KBOX_RELEASE_DETACH_FAILED : KBOX_RELEASE_OK;
}

/* Unmap every placed buffer (placed_release, below). It synchronizes the
 * stream FIRST: async launches (NO_SYNC / TIME_LAUNCH) may
 * still be writing through these mappings when a rebind or release arrives,
 * and unmapping under them, followed by the parent freeing the memory, would
 * hand the pages to a new allocation mid-write. An idle stream makes this a
 * no-op-cost sync. */
int placed_release(void) {
    int any = 0;
    for (int i = 0; i < MAX_BUFS * 2; i++)
        if (g_w.local_va[i]) { any = 1; break; }
    if (!any && !mgpu_placed()) return KBOX_RELEASE_OK;
    /* Wait on both primary and helper streams with bounded timeout before unmapping:
     * a hung foreground/background kernel returns KBOX_RELEASE_BUSY, while a driver fault
     * increments detach_failures and returns KBOX_RELEASE_DETACH_FAILED. */
    int rc = check_stream_or_fault(stream_idle_within(g_w.stream, RELEASE_IDLE_MS),
                                   "foreground stream check");
    if (rc != KBOX_RELEASE_OK) {
        if (rc == KBOX_RELEASE_BUSY)
            fprintf(stderr, "[worker] placed buffers not detached: the "
                    "foreground stream is still running\n");
        return rc;
    }
    rc = check_stream_or_fault(stream_idle_within(g_w.bg_stream, RELEASE_IDLE_MS),
                               "background stream check");
    if (rc != KBOX_RELEASE_OK) {
        if (rc == KBOX_RELEASE_BUSY)
            fprintf(stderr, "[worker] placed buffers not detached: the "
                    "background stream is still running\n");
        return rc;
    }
    rc = check_stream_or_fault(mgpu_streams_idle(RELEASE_IDLE_MS), "multi-GPU stream check");
    if (rc != KBOX_RELEASE_OK) return rc;
    return unmap_placed_slots();
}

/* One arena slot, released as persistent_release releases each: retains unmapped
 * pointers and unreleased handles on failure, tracking single-GPU partial unmap state
 * separately so an address-free retry does not re-unmap an already-unmapped range. */
static void release_arena_slot(int i, int *bad_out) {
    int bad = 0;
    if (g_w.arena_ptrs[i]) {
        /* With several GPUs each helper holds a replica of this arena, an allocation of
         * this worker's own (mgpu_map), which mgpu_zero clears whole before it is
         * released; the primary's part is the parent's arena, which the parent zeroes
         * when it frees it (_worker_spawn._zero_before_free). */
        if (mgpu_count() > 1) {
            (void)mgpu_zero(i, 1);
            if (mgpu_unmap(i) != 0) {
                bad++;
            } else {
                g_w.arena_ptrs[i] = 0;
                g_w.arena_sizes[i] = 0;
            }
        } else {
            if (!g_w.arena_unmapped[i]) {
                CUresult ur = cuMemUnmap(g_w.arena_ptrs[i], g_w.arena_sizes[i]);
                if (ur != CUDA_SUCCESS) {
                    CU_WARN(ur, "cuMemUnmap failed");
                    bad++;
                } else {
                    g_w.arena_unmapped[i] = 1;
                }
            }
            if (g_w.arena_unmapped[i]) {
                CUresult fr = cuMemAddressFree(g_w.arena_ptrs[i], g_w.arena_sizes[i]);
                if (fr != CUDA_SUCCESS) {
                    CU_WARN(fr, "cuMemAddressFree failed");
                    bad++;
                } else {
                    g_w.arena_ptrs[i] = 0;
                    g_w.arena_sizes[i] = 0;
                    g_w.arena_unmapped[i] = 0;
                }
            }
        }
        if (g_w.handles[i]) {
            if (cuMemRelease(g_w.handles[i]) != CUDA_SUCCESS)
                bad++;
            else
                g_w.handles[i] = (CUmemGenericAllocationHandle)0;
        }
    } else if (g_w.handles[i]) {
        /* Handle was imported or retained after failed unmap — release it directly. */
        if (cuMemRelease(g_w.handles[i]) != CUDA_SUCCESS)
            bad++;
        else
            g_w.handles[i] = (CUmemGenericAllocationHandle)0;
    }
    if (bad_out) *bad_out += bad;
}

/* Returns KBOX_RELEASE_OK (every mapping gone), KBOX_RELEASE_BUSY (stream busy), or
 * KBOX_RELEASE_DETACH_FAILED (unmap/release failed); RELEASE reports non-OK as an error so
 * the parent stops this process before freeing memory. */
int persistent_release(void) {
    int bad = 0;
    int placed_bad = 0;
    int stream_rc = check_stream_or_fault(release_streams_idle(RELEASE_IDLE_MS),
                                          "release stream check");
    if (stream_rc != KBOX_RELEASE_OK)
        return stream_rc;
    if (mgpu_count() > 1) {
        stream_rc = check_stream_or_fault(mgpu_streams_idle(RELEASE_IDLE_MS),
                                          "multi-GPU stream check");
        if (stream_rc != KBOX_RELEASE_OK)
            return stream_rc;
    }
    int placed_rc = placed_release();
    if (placed_rc == KBOX_RELEASE_BUSY)
        return KBOX_RELEASE_BUSY;
    if (placed_rc == KBOX_RELEASE_DETACH_FAILED)
        bad = placed_bad = 1;

    mgpu_sync();
    if (g_w.stream) {
        cuStreamDestroy(g_w.stream);
        g_w.stream = NULL;
    }
    if (g_w.bg_stream) {
        cuStreamDestroy(g_w.bg_stream);
        g_w.bg_stream = NULL;
    }
    if (g_w.timing_start) {
        cuEventDestroy(g_w.timing_start);
        g_w.timing_start = NULL;
    }
    if (g_w.timing_end) {
        cuEventDestroy(g_w.timing_end);
        g_w.timing_end = NULL;
    }
    window_drop();
    g_w.timing_active = 0;
    g_w.timing_window = 0;
    g_w.window_timed = 0;
    /* with the stream: the finished pairs are summed, the rest go untimed; the events stay */
    kernel_pairs_sum(0);
    g_w.kernel_untimed += (uint32_t)g_w.pair_count;
    g_w.pair_first = g_w.pair_count = 0;

    int has_any = g_w.active;
    for (int i = 0; !has_any && i < WORKER_ARENA_COUNT; i++) {
        if (g_w.arena_ptrs[i] || g_w.handles[i])
            has_any = 1;
    }
    if (!has_any) return bad ? KBOX_RELEASE_DETACH_FAILED : KBOX_RELEASE_OK;   /* placed only */
    for (int i = 0; i < WORKER_ARENA_COUNT; i++)
        release_arena_slot(i, &bad);
    memset(g_w.ptrs, 0, sizeof(g_w.ptrs));
    memset(g_w.buf_sizes, 0, sizeof(g_w.buf_sizes));
    g_w.count = 0;
    g_w.num_inputs = 0;
    g_w.num_outputs = 0;
    g_w.active = 0;
    g_w.detach_failures += bad - placed_bad;
    return bad ? KBOX_RELEASE_DETACH_FAILED : KBOX_RELEASE_OK;
}

int context_reset(CUdevice dev, CUcontext *ctx_ptr) {
    if (mgpu_count() > 1) {
        fprintf(stderr, "[worker] multi-GPU context fault requires a fresh worker\n");
        return -1;
    }
    /* Tear down context-local streams, events, scratch and phased state, then destroy the old
     * context FIRST so no running foreground/background kernel can access placed/arena mappings
     * before unmapping them below. */
    if (g_w.stream) {
        cuStreamDestroy(g_w.stream);
        g_w.stream = NULL;
    }
    if (g_w.bg_stream) {
        cuStreamDestroy(g_w.bg_stream);
        g_w.bg_stream = NULL;
    }
    if (g_w.timing_start) {
        cuEventDestroy(g_w.timing_start);
        g_w.timing_start = NULL;
    }
    if (g_w.timing_end) {
        cuEventDestroy(g_w.timing_end);
        g_w.timing_end = NULL;
    }
    window_drop();
    g_w.timing_active = 0;
    g_w.timing_window = 0;
    g_w.window_timed = 0;
    kernel_pairs_sum(0);
    g_w.kernel_untimed += (uint32_t)g_w.pair_count;
    g_w.pair_first = g_w.pair_count = 0;

    scratch_drop_without_sync();
    phased_drop_without_sync();
    /* Pooled TIME_LAUNCH events were created against the OLD context;
     * destroying the context invalidates them.  Drop the pool before
     * cuCtxDestroy so later TIME_LAUNCH calls allocate fresh events on
     * the NEW context (the lazy-grow loop at handle_dispatch only adds
     * events when ``g_w.event_pool_alloc <= idx + 1``).  Ignore destroy
     * errors — the events are about to die with the context anyway. */
    for (int i = 0; i < g_w.event_pool_alloc; i++) {
        if (g_w.event_pool[i]) {
            cuEventDestroy(g_w.event_pool[i]);
            g_w.event_pool[i] = NULL;
        }
    }
    g_w.event_pool_alloc = 0;
    g_w.event_count = 0;
    kernel_pairs_destroy();
    CUresult drc = cu_destroy_context(*ctx_ptr); /* a green context (exec_side) by cuGreenCtxDestroy */
    *ctx_ptr = NULL;
    if (drc != CUDA_SUCCESS) {
        const char *name = NULL;
        cuGetErrorName(drc, &name);
        fprintf(stderr, "[worker] context_reset: cu_destroy_context failed: %s\n",
                name ? name : "?");
        g_w.detach_failures++;
        return -1;
    }
    cache_clear();                      /* forgets the cluster fits too */
    if (cu_init_device(0, &dev, ctx_ptr) != 0) {
        fprintf(stderr, "[worker] Failed to recreate CUDA context\n");
        *ctx_ptr = NULL;
        return -1;
    }
    /* The new context is the worker's too, so the driver is asked again about every UVM file. A refusal ends
     * the worker as a failed cu_init_device does, with the same line (the session's _CONTEXT_LOST). */
    if (worker_host_memory_off(0) != 1) {
        cu_destroy_context(*ctx_ptr);
        fprintf(stderr, "[worker] Failed to recreate CUDA context\n");
        *ctx_ptr = NULL;
        return -1;
    }
    /* Now the old context and its kernels are gone; safely detach placed and arena mappings. */
    unmap_placed_slots();
    int bad = 0;
    for (int i = 0; i < WORKER_ARENA_COUNT; i++)
        release_arena_slot(i, &bad);
    memset(g_w.ptrs, 0, sizeof(g_w.ptrs));
    memset(g_w.buf_sizes, 0, sizeof(g_w.buf_sizes));
    g_w.count = 0;
    g_w.num_inputs = 0;
    g_w.num_outputs = 0;
    g_w.active = 0;
    g_w.detach_failures += bad;
    if (g_w.detach_failures) {
        fprintf(stderr, "[worker] context_reset incomplete: %d detach(es) failed\n",
                g_w.detach_failures);
        return -1;
    }
    return 0;
}

static int recv_setup_layout(int sock, worker_setup_layout_t *layout) {
    if (ipc_recv_bytes(sock, layout, sizeof(*layout)) != 0) {
        send_status(sock, 1, 0);
        return -1;
    }
    return 0;
}

static int slot_granularity(CUdevice dev, int slot, size_t *gran_out) {
    size_t dev_gran = 0;
    if (vmm_get_granularity(dev, &dev_gran) != 0 || dev_gran == 0)
        return -1;
    if (slot < WORKER_ARENA_S0_IN) {
        *gran_out = dev_gran;
        return 0;
    }
    CUmemAllocationProp prop;
    memset(&prop, 0, sizeof(prop));
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN;
    prop.location.localized.deviceId = (unsigned char)dev;
    prop.location.localized.localityDomainId = (unsigned int)((slot - WORKER_ARENA_S0_IN) / 2);
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    size_t dom_gran = 0;
    CU_CHECK_ERR(cuMemGetAllocationGranularity(
        &dom_gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM), -1);
    *gran_out = dom_gran > dev_gran ? dom_gran : dev_gran;
    return 0;
}

static void close_fds_array(int *fds, int n) {
    for (int j = 0; j < n; j++) {
        if (fds[j] >= 0) {
            close(fds[j]);
            fds[j] = -1;
        }
    }
}

static void release_added_slots(const int added[WORKER_ARENA_COUNT]) {
    int bad = 0;
    for (int i = 0; i < WORKER_ARENA_COUNT; i++) {
        if (added[i])
            release_arena_slot(i, &bad);
    }
    g_w.detach_failures += bad;
}

/* Handles this request imported and never mapped. A failed release counts in g_w.detach_failures, as a
 * failed unmap does, so the worker maps nothing more beside memory it could not free. */
static void release_handle_array(CUmemGenericAllocationHandle handles[WORKER_ARENA_COUNT]) {
    for (int i = 0; i < WORKER_ARENA_COUNT; i++) {
        if (handles[i]) {
            if (cuMemRelease(handles[i]) != CUDA_SUCCESS) g_w.detach_failures++;
            handles[i] = (CUmemGenericAllocationHandle)0;
        }
    }
}

static void cleanup_arena_setup(int partial, const int added[WORKER_ARENA_COUNT]) {
    if (partial)
        release_added_slots(added);
    else
        persistent_release();
}

int handle_arena_setup(int sock, worker_config_t *cfg, CUdevice dev) {
    worker_setup_layout_t layout;
    if (recv_setup_layout(sock, &layout) != 0)
        return -1;

    uint64_t raw_sizes[WORKER_ARENA_COUNT] = {
        layout.input_arena_size,
        layout.output_arena_size,
        layout.side_arena_sizes[0],
        layout.side_arena_sizes[1],
        layout.side_arena_sizes[2],
        layout.side_arena_sizes[3],
    };

    /* Drain ALL SCM_RIGHTS FDs sent by the parent BEFORE returning any refusal status so the
     * parent reliably receives status 1 instead of racing into EPIPE. */
    int fds[WORKER_ARENA_COUNT];
    int slots[WORKER_ARENA_COUNT];
    int recv_fds[WORKER_ARENA_COUNT];
    size_t n_need = 0;
    for (int i = 0; i < WORKER_ARENA_COUNT; i++) {
        fds[i] = -1;
        recv_fds[i] = -1;
        if (raw_sizes[i] != 0)
            slots[n_need++] = i;
    }
    if (n_need > 0 && ipc_recv_fds(sock, recv_fds, n_need) != 0) {
        send_status(sock, 1, 0);
        return -1;
    }
    for (size_t k = 0; k < n_need; k++)
        fds[slots[k]] = recv_fds[k];

    if (cfg->func_name_len > WORKER_MAX_FUNC_NAME_LEN ||
        cfg->kernel_data_len > WORKER_MAX_KERNEL_DATA_LEN ||
        cfg->param_buffer_len > WORKER_MAX_PARAM_BUFFER_LEN ||
        cfg->chunk_size > WORKER_MAX_CHUNK_SIZE) {
        fprintf(stderr, "[worker] ARENA_SETUP refused: config length exceeds max\n");
        close_fds_array(fds, WORKER_ARENA_COUNT);
        send_status(sock, 1, 0);
        return 1;
    }

    /* A full setup releases all arenas first; ARENA_APPEND and ARENA_REPLACE keep primary arenas
     * and any untouched side slots. Either is refused once a detach has failed, because the worker
     * still holds what it could not free and must not map more beside it. */
    int append = (cfg->flags & WORKER_FLAG_ARENA_APPEND) != 0;
    int replace = (cfg->flags & WORKER_FLAG_ARENA_REPLACE) != 0;
    if (append && replace) {
        close_fds_array(fds, WORKER_ARENA_COUNT);
        send_status(sock, 1, 0);
        return 1;
    }
    int partial = append || replace;
    if (!partial) {
        CUresult idle = release_streams_idle(RELEASE_IDLE_MS);
        if (idle != CUDA_SUCCESS) {
            const char *name = NULL;
            cuGetErrorName(idle, &name);
            fprintf(stderr, "[worker] ARENA_SETUP refused: a stream is not idle (%s after up to %d ms); "
                    "the worker exits\n", name ? name : "?", RELEASE_IDLE_MS);
            close_fds_array(fds, WORKER_ARENA_COUNT);
            send_status(sock, 1, 0);
            if (g_w.sock_path[0]) unlink(g_w.sock_path);
            _exit(3);
        }
    }
    int rel_rc = partial ? KBOX_RELEASE_OK : persistent_release();
    if (rel_rc == KBOX_RELEASE_BUSY) {
        fprintf(stderr, "[worker] ARENA_SETUP refused: background stream still busy\n");
        close_fds_array(fds, WORKER_ARENA_COUNT);
        send_status(sock, 1, 0);
        return 1;
    }
    if (rel_rc != KBOX_RELEASE_OK || g_w.detach_failures) {
        fprintf(stderr, "[worker] ARENA_SETUP refused: %d detach(es) failed\n",
                g_w.detach_failures);
        close_fds_array(fds, WORKER_ARENA_COUNT);
        send_status(sock, 1, 0);
        return -1;
    }

    if (partial) {
        int any_side = 0;
        if (raw_sizes[WORKER_ARENA_IN] != 0 || raw_sizes[WORKER_ARENA_OUT] != 0) {
            close_fds_array(fds, WORKER_ARENA_COUNT);
            send_status(sock, 1, 0);
            return 1;
        }
        for (int i = WORKER_ARENA_S0_IN; i < WORKER_ARENA_COUNT; i++) {
            if (raw_sizes[i] > WORKER_MAX_CHUNK_SIZE) {
                close_fds_array(fds, WORKER_ARENA_COUNT);
                send_status(sock, 1, 0);
                return 1;
            }
            if (raw_sizes[i] > 0) any_side = 1;
        }
        if (!any_side) {
            close_fds_array(fds, WORKER_ARENA_COUNT);
            send_status(sock, 1, 0);
            return 1;
        }
    } else {
        if (raw_sizes[WORKER_ARENA_IN] == 0 || raw_sizes[WORKER_ARENA_OUT] == 0 ||
            raw_sizes[WORKER_ARENA_IN] > WORKER_MAX_CHUNK_SIZE ||
            raw_sizes[WORKER_ARENA_OUT] > WORKER_MAX_CHUNK_SIZE) {
            close_fds_array(fds, WORKER_ARENA_COUNT);
            send_status(sock, 1, 0);
            return 1;
        }
        for (int i = WORKER_ARENA_S0_IN; i < WORKER_ARENA_COUNT; i++) {
            if (raw_sizes[i] > WORKER_MAX_CHUNK_SIZE) {
                close_fds_array(fds, WORKER_ARENA_COUNT);
                send_status(sock, 1, 0);
                return 1;
            }
        }
    }

    int wanted = cfg->n ? (int)cfg->n : 1;
    if (wanted > 1 && cu_exec_side_active()) {
        fprintf(stderr, "[worker] exec_side runs on one GPU's locality domain; a %d-GPU layout "
                "needs a full-GPU worker\n", wanted);
        close_fds_array(fds, WORKER_ARENA_COUNT);
        send_status(sock, 1, 0);
        return 1;
    }
    if (partial) {
        if (!g_w.arena_ptrs[WORKER_ARENA_IN] || !g_w.arena_ptrs[WORKER_ARENA_OUT]
                || wanted != mgpu_count()) {
            close_fds_array(fds, WORKER_ARENA_COUNT);
            send_status(sock, 1, 0);
            return 1;
        }
        if (append) {
            for (int i = WORKER_ARENA_S0_IN; i < WORKER_ARENA_COUNT; i++) {
                if (raw_sizes[i] > 0 && (g_w.arena_ptrs[i] || g_w.handles[i])) {
                    fprintf(stderr, "[worker] ARENA_APPEND slot %d is already mapped\n", i);
                    close_fds_array(fds, WORKER_ARENA_COUNT);
                    send_status(sock, 1, 0);
                    return 1;
                }
            }
        }
    } else {
        if (wanted != mgpu_count()) {
            cache_clear();
            scratch_release();
            /* The scratch goes only now, after the check above: when its unmap fails, the worker
             * must not configure the GPUs or map new arenas beside what it could not free. */
            if (g_w.detach_failures) {
                fprintf(stderr, "[worker] ARENA_SETUP refused: %d detach(es) failed\n",
                        g_w.detach_failures);
                close_fds_array(fds, WORKER_ARENA_COUNT);
                send_status(sock, 1, 0);
                return -1;
            }
        }
        CUresult configured = mgpu_configure(wanted);
        if (configured != CUDA_SUCCESS) {
            close_fds_array(fds, WORKER_ARENA_COUNT);
            /* a further GPU whose driver says a kernel reaches host memory gets its own status, as
             * the first gets its own exit code at the start, so the caller raises the same error for
             * it and offers no retry. Any other failure is status 1, one whose driver does not answer
             * that question included, which the worker's own line names */
            send_status(sock, configured == MGPU_DEVICE_REFUSED ? WORKER_STATUS_PAGEABLE_ACCESS : 1, 0);
            return 1;
        }
        /* each further GPU's context is the worker's, so the driver is asked again about every UVM file.
         * A worker whose kernels could reach its host memory serves nothing more, with the statuses above */
        int host_off = worker_host_memory_off(0);
        if (host_off != 1) {
            close_fds_array(fds, WORKER_ARENA_COUNT);
            send_status(sock, host_off == 0 ? WORKER_STATUS_PAGEABLE_ACCESS : 1, 0);
            return -1;
        }
    }

    /* Validate and import all incoming arena handles before detaching any existing side slot
     * during ARENA_REPLACE, so a wrong granularity, size or domain refuses with the live mappings
     * intact. An fd that fails to import, or a mapping that fails after the detach, ends the worker
     * (-1), as a failed full setup does; the parent then frees its slabs only after the worker's
     * death, and never to the pool. */
    size_t grans[WORKER_ARENA_COUNT] = {0};
    size_t sizes[WORKER_ARENA_COUNT] = {0};
    CUmemGenericAllocationHandle new_handles[WORKER_ARENA_COUNT] = {0};
    int added[WORKER_ARENA_COUNT] = {0};
    for (int i = 0; i < WORKER_ARENA_COUNT; i++) {
        if (raw_sizes[i] == 0) continue;
        if (slot_granularity(dev, i, &grans[i]) != 0 || grans[i] == 0) {
            close_fds_array(fds, WORKER_ARENA_COUNT);
            release_handle_array(new_handles);
            cleanup_arena_setup(partial, added);
            send_status(sock, 1, 0);
            return 1;
        }
        sizes[i] = vmm_round_up((size_t)raw_sizes[i], grans[i]);
        if (sizes[i] == 0 || sizes[i] > WORKER_MAX_CHUNK_SIZE) {
            close_fds_array(fds, WORKER_ARENA_COUNT);
            release_handle_array(new_handles);
            cleanup_arena_setup(partial, added);
            send_status(sock, 1, 0);
            return 1;
        }
        if (vmm_import_from_fd(fds[i], &new_handles[i]) != 0) {
            close_fds_array(fds, WORKER_ARENA_COUNT);
            release_handle_array(new_handles);
            cleanup_arena_setup(partial, added);
            send_status(sock, 1, 0);
            return -1;
        }
        close(fds[i]);
        fds[i] = -1;

        if (i >= WORKER_ARENA_S0_IN) {
            int expected_dom = (i - WORKER_ARENA_S0_IN) / 2;
            CUmemAllocationProp hprop;
            memset(&hprop, 0, sizeof(hprop));
            if (cuMemGetAllocationPropertiesFromHandle(&hprop, new_handles[i]) == CUDA_SUCCESS) {
                if (hprop.location.type == CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN) {
                    if ((int)hprop.location.localized.deviceId != (int)dev
                            || (int)hprop.location.localized.localityDomainId != expected_dom) {
                        fprintf(stderr, "[worker] side arena slot %d: handle is on GPU %u domain %u, "
                                "expected GPU %d domain %d\n", i,
                                (unsigned)hprop.location.localized.deviceId,
                                (unsigned)hprop.location.localized.localityDomainId,
                                (int)dev, expected_dom);
                        close_fds_array(fds, WORKER_ARENA_COUNT);
                        release_handle_array(new_handles);
                        cleanup_arena_setup(partial, added);
                        send_status(sock, 1, 0);
                        return 1;
                    }
                } else if (hprop.location.type == CU_MEM_LOCATION_TYPE_DEVICE
                           && hprop.location.id != (int)dev) {
                    fprintf(stderr, "[worker] side arena slot %d: handle is on GPU %d, expected %d\n",
                            i, hprop.location.id, (int)dev);
                    close_fds_array(fds, WORKER_ARENA_COUNT);
                    release_handle_array(new_handles);
                    cleanup_arena_setup(partial, added);
                    send_status(sock, 1, 0);
                    return 1;
                }
            }
        }
    }

    if (replace) {
        int replacing_any = 0;
        for (int i = WORKER_ARENA_S0_IN; i < WORKER_ARENA_COUNT; i++) {
            if (raw_sizes[i] > 0 && (g_w.arena_ptrs[i] || g_w.handles[i])) {
                replacing_any = 1;
                break;
            }
        }
        if (replacing_any) {
            /* Both streams idle within RELEASE's bound, as RELEASE asks: a launch that hangs refuses
             * the replace with every mapping kept, rather than hang the worker in a stream sync. */
            CUresult idle = release_streams_idle(RELEASE_IDLE_MS);
            if (idle != CUDA_SUCCESS || mgpu_background_ready() != CUDA_SUCCESS) {
                const char *name = NULL;
                if (idle != CUDA_SUCCESS) cuGetErrorName(idle, &name);
                fprintf(stderr, "[worker] ARENA_REPLACE refused: a stream is not idle (%s after up to "
                        "%d ms); mappings kept\n", name ? name : "a helper GPU's background stream",
                        RELEASE_IDLE_MS);
                release_handle_array(new_handles);
                send_status(sock, 1, 0);
                return 1;
            }
            if (mgpu_wait(0) != CUDA_SUCCESS) {
                release_handle_array(new_handles);
                send_status(sock, 1, 0);
                return 1;
            }
            memset(g_w.ptrs, 0, sizeof(g_w.ptrs));
            memset(g_w.buf_sizes, 0, sizeof(g_w.buf_sizes));
            g_w.count = 0;
            g_w.num_inputs = 0;
            g_w.num_outputs = 0;
            g_w.active = 0;
            int detach_bad = 0;
            for (int i = WORKER_ARENA_S0_IN; i < WORKER_ARENA_COUNT; i++) {
                if (raw_sizes[i] > 0 && (g_w.arena_ptrs[i] || g_w.handles[i]))
                    release_arena_slot(i, &detach_bad);
            }
            g_w.detach_failures += detach_bad;
            if (g_w.detach_failures) {
                release_handle_array(new_handles);
                fprintf(stderr, "[worker] ARENA_REPLACE refused: %d detach(es) failed\n",
                        g_w.detach_failures);
                send_status(sock, 1, 0);
                return -1;
            }
        }
    }

    for (int i = 0; i < WORKER_ARENA_COUNT; i++) {
        if (raw_sizes[i] == 0) continue;
        g_w.handles[i] = new_handles[i];
        new_handles[i] = (CUmemGenericAllocationHandle)0;
        added[i] = 1;

        CUdeviceptr hint = mgpu_count() > 1
            ? 0
            : VA_BASE_ADDR + (CUdeviceptr)i * WORKER_MAX_CHUNK_SIZE;
        int read_only = 0;
        g_w.arena_ptrs[i] = mgpu_count() > 1
            ? mgpu_map(i, g_w.handles[i], sizes[i], hint)
            : vmm_map_aligned(g_w.handles[i], sizes[i], grans[i], hint, dev, read_only);
        if (g_w.arena_ptrs[i]) {
            g_w.arena_sizes[i] = sizes[i];
            g_w.arena_unmapped[i] = 0;
        }
        g_w.detach_failures += mgpu_count() > 1
            ? mgpu_take_detach_failures()
            : vmm_take_detach_failures();
        if (!g_w.arena_ptrs[i] || g_w.detach_failures) {
            if (g_w.arena_ptrs[i]) {
                int rel_bad = 0;
                release_arena_slot(i, &rel_bad);
                g_w.detach_failures += rel_bad;
            } else if (cuMemRelease(g_w.handles[i]) != CUDA_SUCCESS) {
                g_w.detach_failures++;
            } else {
                g_w.handles[i] = (CUmemGenericAllocationHandle)0;
            }
            release_handle_array(new_handles);
            cleanup_arena_setup(partial, added);
            send_status(sock, 1, 0);
            return -1;
        }
    }

    ensure_l2_read_kernel(dev);
    send_status(sock, 0, 0);
    return 0;
}

/* Full-shape BIND_LAYOUT error reply: the client reads status AND the VA
 * payload in one send_recv(recv_extra=...) call, so an error on a HEALTHY
 * daemon must keep the contractual shape (status + (total+1)*8 zero bytes)
 * or the client blocks, times out, and force-kills the daemon. */
static void send_bind_error_full(int sock, int total) {
    g_w.active = 0;
    send_status(sock, 1, 0);
    CUdeviceptr zero_va = 0;
    for (int zi = 0; zi < total + 1; zi++)
        ipc_send_bytes(sock, &zero_va, sizeof(zero_va));
}

/* Map the copies of one placed buffer on a multi-GPU worker (mgpu_place): GPU
 * i's copy at va + i * MGPU_STRIDE, every GPU allowed to read and write each. */
static int bind_local_copies(uint32_t slot, uint64_t sz, const worker_placed_fd_t *e,
                             const int *fds, size_t align) {
    CUmemGenericAllocationHandle h[WORKER_MAX_PLACED_FDS] = {0};
    uint32_t n = (uint32_t)e->n_chunks * e->n_copies, got = 0;
    CUdeviceptr va = 0;
    int wrong_gpu = 0;
    for (; got < n; got++) {
        if (vmm_import_from_fd(fds[got], &h[got]) != 0) break;
        /* The parent made copy i on its GPU i and the worker maps it for its
         * GPU i: the two must number the GPUs alike (CUDA_VISIBLE_DEVICES,
         * CUDA_DEVICE_ORDER), or GPU i would run on another GPU's copy while
         * the echo says it is placed. The driver's record of the chunk says
         * which GPU it is on: as a locality domain's deviceId, or, should the
         * import report a plain device location, as its id. */
        CUmemAllocationProp prop;
        memset(&prop, 0, sizeof(prop));
        int gpu = (int)(got / e->n_chunks), on = -1;
        if (cuMemGetAllocationPropertiesFromHandle(&prop, h[got]) == CUDA_SUCCESS) {
            if (prop.location.type == CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN)
                on = (int)prop.location.localized.deviceId;
            else if (prop.location.type == CU_MEM_LOCATION_TYPE_DEVICE)
                on = prop.location.id;
        }
        if (on != gpu) {
            fprintf(stderr, "[worker] placed slot %u: the copy for GPU %d is on GPU %d "
                    "(location type %d): the parent and the worker number the GPUs "
                    "differently\n", slot, gpu, on, (int)prop.location.type);
            wrong_gpu = 1;
            got++;
            break;
        }
    }
    if (n > 0 && got == n && !wrong_gpu) va = mgpu_place(h, e->n_chunks, (size_t)e->chunk_bytes, align);
    int release_failed = 0;
    for (uint32_t k = 0; k < got; k++) {
        CUresult rel = cuMemRelease(h[k]);   /* a mapping keeps the memory */
        if (rel != CUDA_SUCCESS) {
            CU_WARN(rel, "cuMemRelease(placed slot %u copy %u)", slot, k);
            g_w.detach_failures++;
            release_failed = 1;
        }
    }
    if (!va || release_failed) {
        if (mgpu_placed() && mgpu_unplace() != CUDA_SUCCESS)
            g_w.detach_failures++;
        fprintf(stderr, "[worker] placed slot %u: its %u copies did not map%s\n", slot,
                (unsigned)e->n_copies, release_failed ? " (handle release failed)" : "");
        return -1;
    }
    g_w.local_va[slot] = va;
    g_w.local_size[slot] = 0;          /* mgpu_unplace unmaps it */
    g_w.ptrs[slot] = va;
    g_w.buf_sizes[slot] = (size_t)sz;
    return 0;
}

/* Map one placed buffer the parent made on a locality domain: import every
 * chunk's fd and map the chunks back to back in a new VA range. A multi-GPU
 * worker maps one copy per GPU instead (bind_local_copies). */
static int bind_local(uint32_t slot, uint64_t sz, const worker_placed_fd_t *e,
                      const int *fds, CUdevice dev) {
    if (e->n_copies != (uint32_t)mgpu_count()) {
        fprintf(stderr, "[worker] placed slot %u: %u copies for a %d-GPU worker; "
                "a placed buffer needs one copy per GPU\n", slot,
                (unsigned)e->n_copies, mgpu_count());
        return -1;
    }
    size_t gran = 0;
    if (vmm_get_granularity(dev, &gran) != 0 || gran == 0) return -1;
    /* the chunk's own granularity is the locality domain's, which the driver
     * checks in cuMemMap; only the arithmetic is checked here */
    if (e->chunk_bytes == 0 || e->chunk_bytes > UINT64_MAX / e->n_chunks
            || sz > (uint64_t)e->n_chunks * e->chunk_bytes) {
        fprintf(stderr, "[worker] placed slot %u: bad chunks (%u x %llu "
                "bytes for %llu)\n", slot, e->n_chunks,
                (unsigned long long)e->chunk_bytes, (unsigned long long)sz);
        return -1;
    }
    size_t total = (size_t)e->n_chunks * (size_t)e->chunk_bytes;
    /* Each chunk maps at va + k * chunk_bytes, and the driver wants every
     * mapping aligned to the chunk's own granularity, which is the locality
     * domain's and may exceed the device's. That granularity is a power of
     * two dividing chunk_bytes, so the largest power of two dividing
     * chunk_bytes covers it. */
    size_t align = (size_t)(e->chunk_bytes & (~e->chunk_bytes + 1));
    if (align < gran) align = gran;
    if (mgpu_count() > 1) return bind_local_copies(slot, sz, e, fds, align);
    CUdeviceptr va = 0;
    CU_CHECK_ERR(cuMemAddressReserve(&va, total, align, 0, 0), -1);
    size_t mapped = 0;
    for (uint32_t k = 0; k < e->n_chunks; k++) {
        CUmemGenericAllocationHandle h;
        if (vmm_import_from_fd(fds[k], &h) != 0) goto fail;
        CUresult r = cuMemMap(va + mapped, (size_t)e->chunk_bytes, 0, h, 0);
        if (r == CUDA_SUCCESS)
            mapped += (size_t)e->chunk_bytes;
        CUresult rel = cuMemRelease(h);   /* the mapping keeps the memory */
        if (rel != CUDA_SUCCESS) {
            CU_WARN(rel, "cuMemRelease(placed slot %u chunk %u)", slot, k);
            g_w.detach_failures++;
            goto fail;
        }
        if (r != CUDA_SUCCESS) {
            CU_WARN(r, "cuMemMap(placed slot %u chunk %u)", slot, k);
            goto fail;
        }
    }
    CUmemAccessDesc access;
    memset(&access, 0, sizeof(access));
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = (int)dev;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (cuMemSetAccess(va, total, &access, 1) != CUDA_SUCCESS) goto fail;
    g_w.local_va[slot] = va;
    g_w.local_size[slot] = total;
    g_w.ptrs[slot] = va;
    g_w.buf_sizes[slot] = (size_t)sz;
    return 0;
fail:
    if (mapped && cuMemUnmap(va, mapped) != CUDA_SUCCESS)
        g_w.detach_failures++;
    if (va && cuMemAddressFree(va, total) != CUDA_SUCCESS)
        g_w.detach_failures++;
    return -1;
}

/* Resolve one PLACED buffer slot: offset low bits index the appended name
 * table (protocol v5), and the fd-table entry of that name (v15) carries the
 * chunks of the buffer the parent made on a locality domain. A name with no
 * entry fails the bind. */
static int bind_placed(uint32_t slot, uint64_t off, uint64_t sz,
                       uint32_t n_names, const placed_fd_table_t *ft,
                       CUdevice dev) {
    uint64_t nidx = off & 0xFFFFFFFFull;
    if (nidx >= (uint64_t)n_names || sz == 0) {
        fprintf(stderr, "[worker] placed slot %u: bad name index %llu "
                "(n_names=%u, sz=%llu)\n", slot,
                (unsigned long long)nidx, n_names, (unsigned long long)sz);
        return -1;
    }
    for (uint32_t i = 0; i < ft->n; i++)
        if (ft->e[i].name_idx == nidx)
            return bind_local(slot, sz, &ft->e[i], ft->fds + ft->first_fd[i], dev);
    fprintf(stderr, "[worker] placed slot %u: name %llu has no fd-table entry\n",
            slot, (unsigned long long)nidx);
    return -1;
}

/* v15: the fd table follows the name table on every BIND_LAYOUT (n may be
 * 0): its entries, then one SCM_RIGHTS fd per chunk. All of it is read
 * before any reply; a count that cannot be trusted fails the connection. */
static int recv_placed_fd_table(int sock, uint32_t n_names, placed_fd_table_t *ft) {
    ft->n = ft->n_fds = 0;
    /* up to WORKER_MAX_PLACED_FDS are held at once, past systemd's soft limit of
     * 1024 beside CUDA's own: raise the soft limit to the hard one, once */
    static int fd_limit_raised = 0;
    if (!fd_limit_raised) {
        struct rlimit rl;
        fd_limit_raised = 1;
        if (getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur < rl.rlim_max) {
            rl.rlim_cur = rl.rlim_max;
            setrlimit(RLIMIT_NOFILE, &rl);
        }
    }
    if (ipc_recv_bytes(sock, &ft->n, sizeof(ft->n)) != 0) return -1;
    if (ft->n > n_names) { ft->n = 0; return -1; }
    if (ft->n && ipc_recv_bytes(sock, ft->e, (size_t)ft->n * sizeof(ft->e[0])) != 0) {
        ft->n = 0;
        return -1;
    }
    uint32_t want = 0;
    for (uint32_t i = 0; i < ft->n; i++) {
        uint32_t fds = (uint32_t)ft->e[i].n_chunks * ft->e[i].n_copies;
        if (fds == 0 || ft->e[i].name_idx >= n_names
                || fds > WORKER_MAX_PLACED_FDS - want) {
            ft->n = 0;
            return -1;
        }
        ft->first_fd[i] = want;
        want += fds;
    }
    if (want > 0) {
        if (ipc_recv_fds(sock, ft->fds, want) != 0) {
            ft->n_fds = 0;
            return -1;
        }
        ft->n_fds = want;
    }
    return 0;
}

static void close_placed_fds(placed_fd_table_t *ft) {
    for (uint32_t k = 0; k < ft->n_fds; k++) close(ft->fds[k]);
    ft->n_fds = 0;
}

int handle_bind_layout(int sock, worker_config_t *cfg, CUdevice dev) {
    worker_setup_layout_t layout;
    if (recv_setup_layout(sock, &layout) != 0)
        return -1;

    /* v5: the placed-buffer name table follows the layout on EVERY
     * BIND_LAYOUT (n_names may be 0). Consume it before any error reply so
     * a failure can never desync the connection's framing. The names only
     * identify the buffers to the parent: the fd table maps them. */
    uint32_t n_names = 0;
    static char pnames[WORKER_MAX_PLACED][WORKER_ARENA_NAME_LEN];
    if (ipc_recv_bytes(sock, &n_names, sizeof(n_names)) != 0)
        return -1;
    if (n_names > WORKER_MAX_PLACED) {
        /* Count is untrustworthy, so the stream position is too:
         * fail the connection rather than guess. */
        send_status(sock, 1, 0);
        return -1;
    }
    if (n_names > 0) {
        if (ipc_recv_bytes(sock, pnames,
                           (size_t)n_names * WORKER_ARENA_NAME_LEN) != 0)
            return -1;
    }
    static placed_fd_table_t ft;
    if (recv_placed_fd_table(sock, n_names, &ft) != 0) {
        close_placed_fds(&ft);
        return -1;
    }
    int rc = bind_layout_tables(sock, cfg, dev, &layout, n_names, &ft);
    close_placed_fds(&ft);   /* imported or unused: the parent keeps the memory */
    return rc;
}

static int decode_arena_slot(uint64_t off, int is_output, int *slot_out, uint64_t *byte_off_out) {
    uint64_t side = (off & WORKER_BUF_SIDE_MASK) >> WORKER_BUF_SIDE_SHIFT;
    if (side > WORKER_BUF_SIDE_1)
        return -1;
    *slot_out = (int)(side * 2ULL) + (is_output ? 1 : 0);
    *byte_off_out = off & WORKER_BUF_OFFSET_MASK;
    return 0;
}

static int bind_layout_tables(int sock, worker_config_t *cfg, CUdevice dev,
                              worker_setup_layout_t *layout_in,
                              uint32_t n_names, const placed_fd_table_t *ft) {
    worker_setup_layout_t layout = *layout_in;
    int total = (int)(cfg->num_inputs + cfg->num_outputs);
    if (cfg->num_inputs > MAX_BUFS ||
        cfg->num_outputs > MAX_BUFS) {
        /* total is untrustworthy here so the full-shape reply is
         * impossible; the bare status makes the client time out and
         * force-kill us — acceptable for a client-side counting bug. */
        send_status(sock, 1, 0);
        return 1;
    }

    if (!g_w.arena_ptrs[0] || !g_w.arena_ptrs[1]) {
        /* Healthy daemon, recoverable client error: keep the full
         * contractual reply shape. */
        send_bind_error_full(sock, total);
        return 1;
    }

    /* A rebind replaces the whole binding: unmap the previous placed
     * buffers before mapping the new set. The parent frees a placed buffer
     * only AFTER the bind reply, so the unmap here always precedes the free;
     * an unmap that failed (now or before) fails the bind, so the parent
     * does not free them. */
    if (placed_release() != 0 || g_w.detach_failures) {
        fprintf(stderr, "[worker] BIND_LAYOUT refused: %d placed "
                "detach(es) failed; mappings may be live\n", g_w.detach_failures);
        send_bind_error_full(sock, total);
        return 1;
    }
    memset(g_w.ptrs, 0, sizeof(g_w.ptrs));
    memset(g_w.buf_sizes, 0, sizeof(g_w.buf_sizes));
    /* Bounds-check ``off + sz`` without integer overflow.  Both are
     * uint64_t coming straight off the wire; ``off + sz`` can wrap.
     * Use the equivalent overflow-safe form so attacker-controlled
     * offsets cannot pass the check. */
    for (uint32_t i = 0; i < cfg->num_inputs; i++) {
        uint64_t off = layout.input_offsets[i];
        uint64_t sz = layout.input_sizes[i];
        if (off & WORKER_BUF_PLACED_BIT) {
            if (bind_placed(i, off, sz, n_names, ft, dev) != 0) {
                placed_release();
                send_bind_error_full(sock, total);
                return 1;
            }
            continue;
        }
        int slot = 0;
        uint64_t byte_off = 0;
        if (decode_arena_slot(off, 0, &slot, &byte_off) != 0
                || !g_w.arena_ptrs[slot]) {
            placed_release();
            send_bind_error_full(sock, total);
            return 1;
        }
        uint64_t arena_sz = g_w.arena_sizes[slot];
        if (byte_off > arena_sz || sz > arena_sz - byte_off) {
            placed_release();
            send_bind_error_full(sock, total);
            return 1;
        }
        g_w.ptrs[i] = g_w.arena_ptrs[slot] + (CUdeviceptr)byte_off;
        g_w.buf_sizes[i] = (size_t)sz;
    }
    for (uint32_t i = 0; i < cfg->num_outputs; i++) {
        uint64_t off = layout.output_offsets[i];
        uint64_t sz = layout.output_sizes[i];
        uint32_t idx = cfg->num_inputs + i;
        if (off & WORKER_BUF_PLACED_BIT) {
            if (bind_placed(idx, off, sz, n_names, ft, dev) != 0) {
                placed_release();
                send_bind_error_full(sock, total);
                return 1;
            }
            continue;
        }
        int slot = 0;
        uint64_t byte_off = 0;
        if (decode_arena_slot(off, 1, &slot, &byte_off) != 0
                || !g_w.arena_ptrs[slot]) {
            placed_release();
            send_bind_error_full(sock, total);
            return 1;
        }
        uint64_t arena_sz = g_w.arena_sizes[slot];
        if (byte_off > arena_sz || sz > arena_sz - byte_off) {
            placed_release();
            send_bind_error_full(sock, total);
            return 1;
        }
        g_w.ptrs[idx] = g_w.arena_ptrs[slot] + (CUdeviceptr)byte_off;
        g_w.buf_sizes[idx] = (size_t)sz;
    }

    g_w.count = total;
    g_w.num_inputs = (int)cfg->num_inputs;
    g_w.num_outputs = (int)cfg->num_outputs;
    g_w.active = 1;

    if (ensure_scratch(cfg->scratch_mib) != 0) {
        if (cfg->scratch_mib > 0 || g_w.detach_failures > 0) {
            /* The kernel's argument list depends on this allocation
             * (WORKER_FLAG_PASS_SCRATCH prepends the scratch pointer): a
             * missing scratch must be a loud BIND failure, never a warning —
             * otherwise the launch path would silently shift every kernel
             * arg by one slot.
             * The client reads status AND the VA payload in one
             * send_recv(recv_extra=...) call, so the error reply must keep
             * the full contractual shape (status + total*8 + 8 zero bytes) —
             * a bare status would block the client on the extra read,
             * time out, and force-kill a healthy daemon. Also un-claim the
             * layout: a failed bind must not leave g_w.active set. */
            fprintf(stderr,
                    "[worker] scratch alloc failed (scratch_mib=%u) — "
                    "failing BIND_LAYOUT\n", cfg->scratch_mib);
            placed_release();
            memset(g_w.ptrs, 0, sizeof(g_w.ptrs));
            memset(g_w.buf_sizes, 0, sizeof(g_w.buf_sizes));
            g_w.count = 0;
            g_w.num_inputs = 0;
            g_w.num_outputs = 0;
            g_w.active = 0;
            send_bind_error_full(sock, total);
            return 1;
        }
        fprintf(stderr, "[worker] Warning: scratch alloc failed\n");
    }
    ensure_l2_read_kernel(dev);

    send_status(sock, 0, 0);
    ipc_send_bytes(sock, g_w.ptrs, (size_t)total * sizeof(CUdeviceptr));
    ipc_send_bytes(sock, &g_w.scratch_ptr, sizeof(CUdeviceptr));
    return 0;
}

/* RELEASE answers success only when every launch on both streams has
 * finished AND every mapping was detached: the parent frees on that answer. Anything else is status 1
 * with the mappings left in place; the parent then kills this process
 * before it frees (_session_run.py _release_persistent). */
int handle_release(int sock) {
    CUresult idle = release_streams_idle(RELEASE_IDLE_MS);
    if (idle != CUDA_SUCCESS) {
        const char *name = NULL;
        cuGetErrorName(idle, &name);
        fprintf(stderr, "[worker] RELEASE refused: a stream is not idle "
                "(%s after up to %d ms); mappings kept\n",
                name ? name : "?", RELEASE_IDLE_MS);
        send_status(sock, 1, 0);
        return 0;
    }
    int rel_rc = persistent_release();
    g_w.event_count = 0;   /* forget any pooled TIME_LAUNCH events */
    if (rel_rc != KBOX_RELEASE_OK || g_w.detach_failures)
        fprintf(stderr, "[worker] RELEASE: rc=%d detach_failures=%d\n",
                rel_rc, g_w.detach_failures);
    send_status(sock, (rel_rc != KBOX_RELEASE_OK || g_w.detach_failures) ? 1 : 0, 0);
    return 0;
}
