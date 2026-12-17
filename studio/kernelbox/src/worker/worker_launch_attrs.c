#include "worker_state.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static CUresult cluster_fit(CUfunction func, unsigned gx, unsigned gy, unsigned gz,
                            unsigned bx, unsigned by, unsigned bz, unsigned smem,
                            CUstream stream, unsigned cw, unsigned ch, unsigned cd,
                            int *n_out, exec_fit_t **fit_out);
static CUresult exec_side_cluster_fit(CUfunction func, unsigned gx, unsigned gy, unsigned gz,
                                      unsigned bx, unsigned by, unsigned bz, unsigned smem,
                                      CUstream stream, unsigned cw, unsigned ch, unsigned cd);
static CUresult cluster_coresidency_check(CUfunction func, unsigned gx, unsigned gy, unsigned gz,
                                          unsigned bx, unsigned by, unsigned bz, unsigned smem,
                                          CUstream stream, unsigned cw, unsigned ch, unsigned cd);

/* The function's required cluster dimensions. A RUN reads them per launch;
 * PHASED reads them once per step for the whole request. */
void cluster_dims_of(CUfunction func, int *cw, int *ch, int *cd) {
    *cw = *ch = *cd = 0;
    cuFuncGetAttribute(cw, CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH, func);
    cuFuncGetAttribute(ch, CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT, func);
    cuFuncGetAttribute(cd, CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH, func);
    int clustered = (*cw > 1 || *ch > 1 || *cd > 1);
    if (clustered && (long)*cw * (*ch < 1 ? 1 : *ch) * (*cd < 1 ? 1 : *cd) > 8) {
        /* A cluster larger than the portable maximum (8) is refused by the
         * driver unless the function opts in. The opt-in only ALLOWS the
         * size the cubin already requires; it changes nothing for portable
         * clusters. Needed for the 16-CTA-cluster GPC map. */
        cuFuncSetAttribute(func,
                           CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED,
                           1);
    }
}

/* Launch, transparently using a thread-block cluster when the kernel requires
 * one, and cooperatively when the caller asks for it. A kernel compiled with
 * __cluster_dims__(W,H,D) (W*H*D > 1) reports REQUIRED_CLUSTER_* and CANNOT be
 * launched with plain cuLaunchKernel — it hangs/faults. Query the requirement
 * and route those through cuLaunchKernelEx with the matching cluster
 * dimension; everything else takes the unchanged cuLaunchKernel path. The grid
 * must be a multiple of the cluster dims (the plan is responsible for that).
 * Cheap: 3 attribute reads per launch.
 *
 * `cooperative` (WORKER_FLAG_COOPERATIVE, protocol v6) adds
 * CU_LAUNCH_ATTRIBUTE_COOPERATIVE, which is what makes a
 * cooperative_groups::this_grid().sync() a real grid barrier. The two
 * attributes COMPOSE: a clustered cooperative kernel gets both on the same
 * launch config. A cooperative grid that cannot co-reside on the device fails
 * with CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE, which the caller sees. */
CUresult launch_maybe_cluster(
        CUfunction func, unsigned gx, unsigned gy, unsigned gz,
        unsigned bx, unsigned by, unsigned bz, unsigned smem,
        CUstream stream, void **kernel_params, void **extra,
        int cooperative) {
    int cw = 0, ch = 0, cd = 0;
    cluster_dims_of(func, &cw, &ch, &cd);
    return launch_with_cluster(func, gx, gy, gz, bx, by, bz, smem, stream,
                               kernel_params, extra, cooperative, cw, ch, cd);
}

/* -> CUDA_SUCCESS, or the error that fails the launch by name: a carveout the function does not
 * carry would let NCU's replay profile the driver's split under a result that says otherwise. */
static CUresult la_carveout_func(CUfunction f) {
    for (size_t i = 0; i < g_w.la_carve_n; i++)
        if (g_w.la_carve_funcs[i] == f) return CUDA_SUCCESS;
    if (g_w.la_carve_n == g_w.la_carve_cap) {
        size_t cap = g_w.la_carve_cap ? 2 * g_w.la_carve_cap : 16;
        CUfunction *p = realloc(g_w.la_carve_funcs, cap * sizeof *p);
        if (!p) {
            fprintf(stderr, "[worker] Launch failed: no memory to track the function's "
                            "shared-memory carveout (smem_carveout_unset)\n");
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        g_w.la_carve_funcs = p;
        g_w.la_carve_cap = cap;
    }
    CUresult cr = cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                                     (int)g_w.la.smem_carveout);
    if (cr != CUDA_SUCCESS) {
        fprintf(stderr, "[worker] Launch failed: the driver refused the function's shared-memory "
                        "carveout %u (CUresult %d, smem_carveout_unset)\n",
                g_w.la.smem_carveout, (int)cr);
        return cr;
    }
    g_w.la_carve_funcs[g_w.la_carve_n++] = f;
    return CUDA_SUCCESS;
}

void la_carveout_reset(void) {
    for (size_t i = 0; i < g_w.la_carve_n; i++) {
        CUresult cr = cuFuncSetAttribute(g_w.la_carve_funcs[i],
                                         CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                                         CU_SHAREDMEM_CARVEOUT_DEFAULT);
        if (cr != CUDA_SUCCESS) {
            fprintf(stderr, "[worker] launch attributes: a function's shared-memory carveout was "
                            "not put back to the driver's choice (CUresult %d)\n", (int)cr);
            g_w.la_carve_failed = 1;
        }
    }
    g_w.la_carve_n = 0;
}

/* after a context reset every function is gone, and the carveouts with them */
void la_carveout_drop(void) {
    g_w.la_carve_n = 0;
    g_w.la_carve_failed = 0;
}

/* Append the active set to `attrs` (room for 5 more). A preferred cluster that
 * is not a multiple of the launch's cluster is refused here, by name, because
 * the cluster may come from the cubin rather than from the client. */
static CUresult la_append(CUlaunchAttribute *attrs, unsigned *n, int clustered,
                          int cw, int ch, int cd) {
    uint32_t m = g_w.la.mask;
    if (clustered && (m & WORKER_LA_PREFERRED_CLUSTER)) {
        unsigned x = g_w.la.preferred_cluster[0], y = g_w.la.preferred_cluster[1],
                 z = g_w.la.preferred_cluster[2];
        unsigned rx = (unsigned)(cw < 1 ? 1 : cw), ry = (unsigned)(ch < 1 ? 1 : ch),
                 rz = (unsigned)(cd < 1 ? 1 : cd);
        if (!x || !y || x % rx || y % ry || z != rz) {
            fprintf(stderr, "[worker] Launch failed: preferred_cluster [%u, %u, %u] is not a "
                            "multiple of the launch's cluster [%u, %u, %u] in x and y with "
                            "the same z (preferred_cluster_not_multiple)\n",
                    x, y, z, rx, ry, rz);
            return CUDA_ERROR_INVALID_VALUE;
        }
        attrs[*n].id = CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION;
        attrs[*n].value.preferredClusterDim.x = x;
        attrs[*n].value.preferredClusterDim.y = y;
        attrs[*n].value.preferredClusterDim.z = z;
        (*n)++;
    }
    if (clustered && (m & WORKER_LA_CLUSTER_POLICY)) {
        attrs[*n].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE;
        attrs[*n].value.clusterSchedulingPolicyPreference =
            (CUclusterSchedulingPolicy)g_w.la.cluster_policy;
        (*n)++;
    }
    if (clustered && (m & WORKER_LA_PORTABLE_MODE)) {
        attrs[*n].id = CU_LAUNCH_ATTRIBUTE_PORTABLE_CLUSTER_SIZE_MODE;
        attrs[*n].value.portableClusterSizeMode =
            (CUlaunchAttributePortableClusterMode)g_w.la.portable_mode;
        (*n)++;
    }
    if (m & WORKER_LA_L2_WINDOW) {
        uint32_t s = g_w.la.window_slot;
        if ((int)s >= g_w.count || !g_w.ptrs[s] ||
            g_w.la.window_offset + g_w.la.window_bytes > g_w.buf_sizes[s]) {
            fprintf(stderr, "[worker] Launch failed: the L2 window's buffer (slot %u) is no "
                            "longer bound at its size (l2_window_buffer)\n", s);
            return CUDA_ERROR_INVALID_VALUE;
        }
        attrs[*n].id = CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW;
        attrs[*n].value.accessPolicyWindow.base_ptr =
            (void *)(uintptr_t)(g_w.ptrs[s] + (CUdeviceptr)g_w.la.window_offset);
        attrs[*n].value.accessPolicyWindow.num_bytes = (size_t)g_w.la.window_bytes;
        attrs[*n].value.accessPolicyWindow.hitRatio = g_w.la.window_hit_ratio;
        attrs[*n].value.accessPolicyWindow.hitProp = (CUaccessProperty)g_w.la.window_hit_prop;
        attrs[*n].value.accessPolicyWindow.missProp = (CUaccessProperty)g_w.la.window_miss_prop;
        (*n)++;
    }
    if (m & WORKER_LA_SMEM_CARVEOUT) {
        /* a preference the driver may override; it takes precedence over the function's
         * CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT and lasts for this launch only */
        attrs[*n].id = CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT;
        attrs[*n].value.sharedMemCarveout = g_w.la.smem_carveout;
        (*n)++;
    }
    return CUDA_SUCCESS;
}

static void la_report(worker_launch_attrs_report_t *r, CUdevice dev) {
    int major = 0, minor = 0, wmax = 0, pmax = 0;
    size_t now = 0;
    cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
    cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    cuDeviceGetAttribute(&wmax, CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE, dev);
    cuDeviceGetAttribute(&pmax, CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE, dev);
    cuCtxGetLimit(&now, CU_LIMIT_PERSISTING_L2_CACHE_SIZE);
    r->cc = (uint32_t)(major * 10 + minor);
    r->window_max = (uint64_t)(wmax < 0 ? 0 : wmax);
    r->persist_max = (uint64_t)(pmax < 0 ? 0 : pmax);
    r->persist_bytes = (uint64_t)now;
    r->persist_previous = (uint64_t)(g_w.la_limit_saved ? g_w.la_limit_prev : now);
    r->launches = g_w.la_launches;
    r->clustered_launches = g_w.la_clustered;
    r->window_bytes = (g_w.la.mask & WORKER_LA_L2_WINDOW) ? g_w.la.window_bytes : 0;
    r->features = WORKER_LA_FEATURE_CARVEOUT;
}

/* CLEAR: wait for the streams, then reset what a SET changed. The set itself
 * is always dropped. -> 0 when clean, or -1 when the persisting L2 could not
 * be put back (the streams did not finish, or the reset or the limit restore
 * failed): the caller replies WORKER_STATUS_LAUNCH_ATTRS and the worker exits,
 * so the session respawns a clean one. */
static int la_clear(uint32_t timeout_ms, CUdevice dev, CUcontext *ctx_ptr) {
    int out = 0;
    if (g_w.la_l2_touched) {
        int rc = sync_all_streams(timeout_ms, dev, ctx_ptr);
        CUresult cr = CUDA_ERROR_NOT_READY;
        if (rc == 0) {
            cr = cuCtxResetPersistingL2Cache();
            if (cr == CUDA_SUCCESS && g_w.la_limit_saved)
                cr = cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, g_w.la_limit_prev);
        }
        if (cr != CUDA_SUCCESS) {
            fprintf(stderr, "[worker] launch attributes: the persisting L2 lines and limit "
                            "were not reset (%s, CUresult %d); the worker exits so the next "
                            "session starts clean\n",
                    rc ? "the streams did not finish" : "the reset failed", (int)cr);
            out = -1;
        }
    }
    la_carveout_reset();
    if (g_w.la_carve_failed) {
        fprintf(stderr, "[worker] the worker exits so the next session starts clean\n");
        g_w.la_carve_failed = 0;
        out = -1;
    }
    memset(&g_w.la, 0, sizeof(g_w.la));
    g_w.la_limit_saved = 0;
    g_w.la_l2_touched = 0;
    g_w.la_launches = g_w.la_clustered = 0;
    return out;
}

/* A client that disconnects leaves no launch attributes behind. -> 0, or -1
 * when the persisting L2 could not be restored and the worker must exit. */
int la_disconnect(CUdevice dev, CUcontext *ctx_ptr) {
    if (!g_w.la.mask && !g_w.la_l2_touched && !g_w.la_limit_saved) return 0;
    return la_clear(10000, dev, ctx_ptr);
}

int handle_launch_attrs(int sock, const worker_config_t *cfg, CUdevice dev,
                        CUcontext *ctx_ptr) {
    worker_launch_attrs_report_t rep;
    memset(&rep, 0, sizeof(rep));
    if (cfg->n == 0) {
        if (cfg->flags & WORKER_LA_FLAG_REPORT) la_report(&rep, dev);
        int cleared = la_clear(cfg->timeout_ms, dev, ctx_ptr);
        if (cleared) {
            memset(&rep, 0, sizeof(rep));
        } else if (cfg->flags & WORKER_LA_FLAG_REPORT) {
            size_t now = 0;
            cuCtxGetLimit(&now, CU_LIMIT_PERSISTING_L2_CACHE_SIZE);
            rep.persist_bytes = (uint64_t)now;
        }
        send_status(sock, cleared ? WORKER_STATUS_LAUNCH_ATTRS : 0, 0);
        if (cfg->flags & WORKER_LA_FLAG_REPORT) ipc_send_bytes(sock, &rep, sizeof(rep));
        return cleared ? -1 : 0;
    }
    if (cfg->n != sizeof(worker_launch_attrs_t) && cfg->n != WORKER_LA_SET_V1_BYTES) {
        fprintf(stderr, "[worker] LAUNCH_ATTRS payload of %u bytes, not %zu or %u\n",
                cfg->n, sizeof(worker_launch_attrs_t), WORKER_LA_SET_V1_BYTES);
        if (cfg->n > (1u << 20) || drain_socket_bytes(sock, cfg->n) != 0) {
            send_status(sock, 1, 0);
            return -1;
        }
        send_status(sock, 1, 0);
        return 1;
    }
    worker_launch_attrs_t la;
    memset(&la, 0, sizeof(la));     /* a WORKER_LA_SET_V1_BYTES SET leaves smem_carveout 0 */
    if (ipc_recv_bytes(sock, &la, cfg->n) != 0) return -3;
    /* a SET replaces any earlier one, which is cleared first */
    if (la_clear(cfg->timeout_ms, dev, ctx_ptr) != 0) {
        send_status(sock, WORKER_STATUS_LAUNCH_ATTRS, 0);
        ipc_send_bytes(sock, &rep, sizeof(rep));
        return -1;
    }
    la_report(&rep, dev);
    uint32_t err = 0;
    const uint32_t cl = WORKER_LA_PREFERRED_CLUSTER | WORKER_LA_CLUSTER_POLICY |
                        WORKER_LA_PORTABLE_MODE;
    const uint32_t l2 = WORKER_LA_L2_WINDOW | WORKER_LA_L2_PERSIST;
    if ((la.mask & ~(cl | l2 | WORKER_LA_WINDOW_CAP | WORKER_LA_SMEM_CARVEOUT)) ||
        ((la.mask & WORKER_LA_SMEM_CARVEOUT) && cfg->n != sizeof(worker_launch_attrs_t)) ||
        ((la.mask & WORKER_LA_WINDOW_CAP) && !(la.mask & WORKER_LA_L2_WINDOW))) {
        err = WORKER_LA_ERR_BAD_VALUE;
    } else if ((la.mask & l2) && cu_exec_side_active()) {
        err = WORKER_LA_ERR_EXEC_SIDE;
    } else if (mgpu_count() > 1) {
        err = WORKER_LA_ERR_MULTI_GPU;
    } else if (((la.mask & cl) && rep.cc < 90) ||
               ((la.mask & WORKER_LA_PREFERRED_CLUSTER) && rep.cc < 100)) {
        err = WORKER_LA_ERR_ARCH;
    } else if (la.cluster_policy > CU_CLUSTER_SCHEDULING_POLICY_LOAD_BALANCING ||
               la.portable_mode > CU_LAUNCH_PORTABLE_CLUSTER_MODE_ALLOW_NON_PORTABLE ||
               la.window_hit_prop > CU_ACCESS_PROPERTY_PERSISTING ||
               la.window_miss_prop > CU_ACCESS_PROPERTY_STREAMING ||
               la.smem_carveout > 100 ||
               !(la.window_hit_ratio >= 0.0f && la.window_hit_ratio <= 1.0f)) {
        err = WORKER_LA_ERR_BAD_VALUE;
    } else if ((la.mask & l2) && rep.persist_max == 0) {
        err = WORKER_LA_ERR_NO_L2_CONTROL;
    }
    if (!err && (la.mask & WORKER_LA_L2_WINDOW)) {
        uint32_t s = la.window_slot;
        if ((int)s >= g_w.count || !g_w.ptrs[s]) {
            err = WORKER_LA_ERR_BUFFER;
        } else if (la.window_offset >= g_w.buf_sizes[s]) {
            err = WORKER_LA_ERR_WINDOW_RANGE;
        } else {
            uint64_t room = g_w.buf_sizes[s] - la.window_offset;
            if (la.window_bytes == 0) {
                la.window_bytes = room < rep.window_max ? room : rep.window_max;
            } else if (la.window_bytes > room) {
                err = WORKER_LA_ERR_WINDOW_RANGE;
            } else if (la.window_bytes > rep.window_max) {
                if (la.mask & WORKER_LA_WINDOW_CAP) la.window_bytes = rep.window_max;
                else err = WORKER_LA_ERR_WINDOW_MAX;
            }
        }
    }
    if (!err && (la.mask & WORKER_LA_L2_PERSIST)) {
        size_t prev = 0;
        cuCtxGetLimit(&prev, CU_LIMIT_PERSISTING_L2_CACHE_SIZE);
        size_t want = (size_t)(la.persist_bytes < rep.persist_max ? la.persist_bytes
                                                                  : rep.persist_max);
        CUresult cr = cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, want);
        if (cr != CUDA_SUCCESS) {
            fprintf(stderr, "[worker] cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, %zu) "
                            "failed (CUresult %d)\n", want, (int)cr);
            err = WORKER_LA_ERR_PERSIST_LIMIT;
        } else {
            g_w.la_limit_prev = prev;
            g_w.la_limit_saved = 1;
        }
    }
    if (err) {
        if (g_w.la_limit_saved)
            cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, g_w.la_limit_prev);
        g_w.la_limit_saved = 0;
        rep.error = err;
        send_status(sock, 1, 0);
        ipc_send_bytes(sock, &rep, sizeof(rep));
        return 1;
    }
    g_w.la = la;
    g_w.la_l2_touched = (la.mask & l2) != 0;
    size_t now = 0;
    cuCtxGetLimit(&now, CU_LIMIT_PERSISTING_L2_CACHE_SIZE);
    rep.persist_bytes = (uint64_t)now;
    rep.persist_previous = (uint64_t)(g_w.la_limit_saved ? g_w.la_limit_prev : now);
    rep.window_bytes = (la.mask & WORKER_LA_L2_WINDOW) ? la.window_bytes : 0;
    send_status(sock, 0, 0);
    ipc_send_bytes(sock, &rep, sizeof(rep));
    return 0;
}

void exec_fits_forget(void) { g_w.fits_count = 0; }

/* Write each pending fit (see exec_fit_t). */
void exec_fits_flush(void) {
    for (int i = 0; i < g_w.fits_count; i++) {
        exec_fit_t *f = &g_w.fits[i];
        if (!f->pending)
            continue;
        f->pending = 0;
        if (g_w.fits_fd < 0)
            continue;
        char line[200];
        const unsigned *sh = f->shape;
        int len = snprintf(line, sizeof line, "cluster %ux%ux%u block %ux%ux%u smem %u "
                           "max_active_clusters %d sm_count %u\n", sh[0], sh[1], sh[2], sh[3],
                           sh[4], sh[5], sh[6], f->n, cu_exec_side_sm_count());
        if (len > 0 && write(g_w.fits_fd, line, (size_t)len) != len)
            fprintf(stderr, "[worker] exec_side: writing a cluster fit to the fits file failed\n");
    }
}

/* Fits pending from an earlier request outside a window are not this request's. */
void exec_fits_drop(void) {
    for (int i = 0; i < g_w.fits_count; i++)
        g_w.fits[i].pending = 0;
}

/* exec_side: open an explicit fits path or "<sock>.fits" for appending, when the parent made it. */
void exec_fits_open_path(const char *path) {
    if (!path || !*path)
        return;
    g_w.fits_fd = open(path, O_WRONLY | O_APPEND | O_NOFOLLOW | O_CLOEXEC);
    if (g_w.fits_fd < 0)
        fprintf(stderr, "[worker] exec_side: no cluster fits file (%s), so a result cannot "
                "name its cluster fits\n", strerror(errno));
}

void exec_fits_open(const char *sock_path) {
    char path[300];
    if (snprintf(path, sizeof path, "%s.fits", sock_path) >= (int)sizeof path)
        return;
    exec_fits_open_path(path);
}

/* exec_side: whether the launch's thread-block cluster fits the green context's SMs, asked of the
 * driver inside that context (cuOccupancyMaxActiveClusters with the launch's grid, block, dynamic
 * shared memory and stream) on the first launch of each function and shape, then kept (g_w.fits),
 * so a timed launch carries no query. 0 clusters, or a query the driver refuses, refuses the
 * launch by name (exec_side_cluster, with the cluster's dims and the context's SM count) on every
 * launch that tries it. Each fit a request uses is written to the fits file once that request's
 * launches and timing events are queued (exec_fits_flush), so each item's result names exactly
 * the fits its launches used. */
static CUresult exec_side_cluster_fit(CUfunction func, unsigned gx, unsigned gy, unsigned gz,
                                      unsigned bx, unsigned by, unsigned bz, unsigned smem,
                                      CUstream stream, unsigned cw, unsigned ch, unsigned cd) {
    int n = 0;
    exec_fit_t *fit = NULL;
    CUresult r = cluster_fit(func, gx, gy, gz, bx, by, bz, smem, stream, cw, ch, cd, &n, &fit);
    if ((r == CUDA_ERROR_OUT_OF_MEMORY && n > 0) || n < 0)
        return r;
    if (r != CUDA_SUCCESS || n <= 0) {
        const char *name = NULL;
        if (r != CUDA_SUCCESS)
            cuGetErrorName(r, &name);
        fprintf(stderr, "[worker] exec_side_cluster: a %ux%ux%u thread-block cluster (block "
                "%ux%ux%u, %u bytes of dynamic shared memory) does not fit the green context's "
                "%u SMs: cuOccupancyMaxActiveClusters %s%s\n", cw, ch, cd, bx, by, bz, smem,
                cu_exec_side_sm_count(), r != CUDA_SUCCESS ? "failed with " : "answered 0",
                r != CUDA_SUCCESS ? (name ? name : "an unknown error") : "");
        return r != CUDA_SUCCESS ? r : CUDA_ERROR_NOT_SUPPORTED;
    }
    fit->pending = 1;                   /* exec_fits_flush writes it outside any timed span */
    return CUDA_SUCCESS;
}

/* How many clusters of this function and shape the context holds at once, asked of the driver
 * (cuOccupancyMaxActiveClusters with the launch's grid, block, dynamic shared memory and stream)
 * on the first launch of each function and shape and then kept in g_w.fits, so a timed launch carries
 * no query -> the driver's status, *n_out (0 when the query failed or answered 0) and the kept
 * fit (NULL unless the answer was above 0). */
static CUresult cluster_fit(CUfunction func, unsigned gx, unsigned gy, unsigned gz,
                            unsigned bx, unsigned by, unsigned bz, unsigned smem, CUstream stream,
                            unsigned cw, unsigned ch, unsigned cd, int *n_out, exec_fit_t **fit_out) {
    /* the launch attributes' carveout, which the launch sets on the function, changes how many
     * clusters fit: it is set first, and the kept
     * answer is the answer for it */
    unsigned carveout = FIT_NO_CARVEOUT;
    if ((g_w.la.mask & WORKER_LA_SMEM_CARVEOUT) && !g_w.la_off) {
        CUresult cr = la_carveout_func(func);
        if (cr != CUDA_SUCCESS) {
            *n_out = -1;                /* la_carveout_func named the failure (smem_carveout_unset) */
            *fit_out = NULL;
            return cr;
        }
        carveout = g_w.la.smem_carveout;
    }
    unsigned shape[8] = {cw, ch, cd, bx, by, bz, smem, carveout};
    exec_fit_t *fit = NULL;
    for (int i = 0; i < g_w.fits_count && !fit; i++) {
        if (g_w.fits[i].func == func && memcmp(g_w.fits[i].shape, shape, sizeof shape) == 0)
            fit = &g_w.fits[i];
    }
    CUresult r = CUDA_SUCCESS;
    int n = fit ? fit->n : 0;
    if (!fit) {
        CUlaunchAttribute attr;
        memset(&attr, 0, sizeof attr);
        attr.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
        attr.value.clusterDim.x = cw;
        attr.value.clusterDim.y = ch;
        attr.value.clusterDim.z = cd;
        CUlaunchConfig cfg;
        memset(&cfg, 0, sizeof cfg);
        cfg.gridDimX = gx; cfg.gridDimY = gy; cfg.gridDimZ = gz;
        cfg.blockDimX = bx; cfg.blockDimY = by; cfg.blockDimZ = bz;
        cfg.sharedMemBytes = smem;
        cfg.hStream = stream;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        g_w.fit_asked = 1;
        r = kbox_cu_occupancy_max_active_clusters(&n, func, &cfg);
        if (r == CUDA_SUCCESS && n > 0) {
            if (g_w.fits_count == g_w.fits_cap) {
                int cap = g_w.fits_cap ? 2 * g_w.fits_cap : 16;
                exec_fit_t *grown = realloc(g_w.fits, (size_t)cap * sizeof *grown);
                if (!grown) {
                    *n_out = n;
                    *fit_out = NULL;
                    return CUDA_ERROR_OUT_OF_MEMORY;
                }
                g_w.fits = grown;
                g_w.fits_cap = cap;
            }
            fit = &g_w.fits[g_w.fits_count++];
            fit->func = func;
            memcpy(fit->shape, shape, sizeof shape);
            fit->n = n;
            fit->pending = 0;
        }
    }
    *n_out = r == CUDA_SUCCESS ? n : 0;
    *fit_out = fit;
    return r;
}

/* A cooperative launch of a thread-block cluster grid needs every cluster resident at once: a
 * kernel whose clusters wait on each other hangs when the grid has more than the GPU (or the green
 * context) holds, as a 9-cluster-of-16 grid did on a B200. The count comes from cluster_fit, kept
 * per function and shape; more clusters than it, or a query the driver refuses, refuses the launch
 * by name (cluster_coresidency) before it starts. */
static CUresult cluster_coresidency_check(CUfunction func, unsigned gx, unsigned gy, unsigned gz,
                                          unsigned bx, unsigned by, unsigned bz, unsigned smem,
                                          CUstream stream, unsigned cw, unsigned ch, unsigned cd) {
    int n = 0;
    exec_fit_t *fit = NULL;
    CUresult r = cluster_fit(func, gx, gy, gz, bx, by, bz, smem, stream, cw, ch, cd, &n, &fit);
    if (n < 0)
        return r;                       /* the carveout failed, and la_carveout_func said so */
    unsigned long long clusters = (unsigned long long)(gx / cw) * (gy / ch) * (gz / cd);
    if (r == CUDA_SUCCESS && (unsigned long long)n >= clusters)
        return CUDA_SUCCESS;
    const char *where = cu_exec_side_active() ? "the green context" : "the GPU";
    if (r == CUDA_SUCCESS) {
        fprintf(stderr, "[worker] cluster_coresidency: a cooperative grid of %llu clusters of "
                "%ux%ux%u (block %ux%ux%u, %u bytes of dynamic shared memory) needs every cluster "
                "resident at once, and %s holds at most %d (cuOccupancyMaxActiveClusters)\n",
                clusters, cw, ch, cd, bx, by, bz, smem, where, n);
    } else {
        const char *name = NULL;
        cuGetErrorName(r, &name);
        fprintf(stderr, "[worker] cluster_coresidency: a cooperative grid of %llu clusters of "
                "%ux%ux%u (block %ux%ux%u, %u bytes of dynamic shared memory) needs every cluster "
                "resident at once, and cuOccupancyMaxActiveClusters failed with %s on %s\n",
                clusters, cw, ch, cd, bx, by, bz, smem, name ? name : "an unknown error", where);
    }
    return r != CUDA_SUCCESS ? r : CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE;
}

/* The cluster checks of a launch (exec_side's fit, and a cooperative grid's co-residency), made
 * before the caller starts timing it (a TIME_LAUNCH event, a phased run's first call), so the timed
 * launch finds the answers kept, its fit's line written, and carries no host query. */
CUresult cluster_fit_ahead(CUfunction func, unsigned gx, unsigned gy, unsigned gz,
                           unsigned bx, unsigned by, unsigned bz, unsigned smem,
                           CUstream stream, int cooperative) {
    int cw = 0, ch = 0, cd = 0;
    if (!cu_exec_side_active() && !cooperative)
        return CUDA_SUCCESS;
    cluster_dims_of(func, &cw, &ch, &cd);
    if (cw <= 1 && ch <= 1 && cd <= 1)
        return CUDA_SUCCESS;
    unsigned w = (unsigned)(cw < 1 ? 1 : cw), h = (unsigned)(ch < 1 ? 1 : ch),
             d = (unsigned)(cd < 1 ? 1 : cd);
    CUresult r = cu_exec_side_active()
        ? exec_side_cluster_fit(func, gx, gy, gz, bx, by, bz, smem, stream, w, h, d)
        : CUDA_SUCCESS;
    if (r == CUDA_SUCCESS && cooperative)
        r = cluster_coresidency_check(func, gx, gy, gz, bx, by, bz, smem, stream, w, h, d);
    return r;
}

/* The first RUN after START_TIMING records the window's start (see the RUN handler) -> 1 when
 * this call opened the window. */
int timing_window_open(void) {
    if (g_w.timing_active == 1 && g_w.timing_start) {
        cuEventRecord(g_w.timing_start, g_w.stream);
        g_w.timing_active = 2;
        return 1;
    }
    return 0;
}

/* A RUN that opened the window records its start again after a first occupancy query, so the
 * query is not timed; a kept answer, every
 * launch after the first of a function and shape, leaves the start where it always was. A first
 * query by a later RUN of the same window (a shape no launch before the window used) stays inside
 * it, as that launch's other first-launch costs do: the benchmark loop's warmup launches every
 * step before any window opens. */
void timing_window_past_query(int opened) {
    if (opened && g_w.fit_asked)
        cuEventRecord(g_w.timing_start, g_w.stream);
}

CUresult launch_with_cluster(
        CUfunction func, unsigned gx, unsigned gy, unsigned gz,
        unsigned bx, unsigned by, unsigned bz, unsigned smem,
        CUstream stream, void **kernel_params, void **extra,
        int cooperative, int cw, int ch, int cd) {
    int clustered = (cw > 1 || ch > 1 || cd > 1);
    if (clustered && cu_exec_side_active()) {
        CUresult fr = exec_side_cluster_fit(func, gx, gy, gz, bx, by, bz, smem, stream,
                                             (unsigned)(cw < 1 ? 1 : cw),
                                             (unsigned)(ch < 1 ? 1 : ch),
                                             (unsigned)(cd < 1 ? 1 : cd));
        if (fr != CUDA_SUCCESS)
            return fr;
    }
    if (clustered && cooperative) {
        CUresult fr = cluster_coresidency_check(func, gx, gy, gz, bx, by, bz, smem, stream,
                                                 (unsigned)(cw < 1 ? 1 : cw),
                                                 (unsigned)(ch < 1 ? 1 : ch),
                                                 (unsigned)(cd < 1 ? 1 : cd));
        if (fr != CUDA_SUCCESS)
            return fr;
    }
    int with_la = g_w.la.mask != 0 && !g_w.la_off;
    if (!clustered && !cooperative && !with_la) {
        kernel_pair_open();
        return cuLaunchKernel(func, gx, gy, gz, bx, by, bz,
                              smem, stream, kernel_params, extra);
    }
    CUlaunchAttribute attrs[7];
    memset(attrs, 0, sizeof(attrs));
    unsigned n_attrs = 0;
    if (with_la) {
        CUresult lr = la_append(attrs, &n_attrs, clustered, cw, ch, cd);
        if (lr != CUDA_SUCCESS) return lr;
        if (g_w.la.mask & WORKER_LA_SMEM_CARVEOUT) {
            lr = la_carveout_func(func);
            if (lr != CUDA_SUCCESS) return lr;
        }
        const uint32_t *pc = g_w.la.preferred_cluster;
        if (clustered && (g_w.la.mask & WORKER_LA_PREFERRED_CLUSTER) &&
            pc[0] * pc[1] * pc[2] > 8 &&
            !((g_w.la.mask & WORKER_LA_PORTABLE_MODE) &&
              g_w.la.portable_mode == CU_LAUNCH_PORTABLE_CLUSTER_MODE_REQUIRE_PORTABLE)) {
            /* a preferred cluster above the portable 8 blocks needs the opt-in, as a
             * cubin's own non-portable cluster does; require_portable refuses it. It is
             * never taken back: a leftover opt-in only allows a later launch more, never
             * changes what it runs */
            cuFuncSetAttribute(func, CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1);
        }
    }
    if (clustered) {
        attrs[n_attrs].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
        attrs[n_attrs].value.clusterDim.x = (unsigned)(cw < 1 ? 1 : cw);
        attrs[n_attrs].value.clusterDim.y = (unsigned)(ch < 1 ? 1 : ch);
        attrs[n_attrs].value.clusterDim.z = (unsigned)(cd < 1 ? 1 : cd);
        n_attrs++;
    }
    if (cooperative) {
        attrs[n_attrs].id = CU_LAUNCH_ATTRIBUTE_COOPERATIVE;
        attrs[n_attrs].value.cooperative = 1;
        n_attrs++;
    }
    CUlaunchConfig lcfg;
    memset(&lcfg, 0, sizeof(lcfg));
    lcfg.gridDimX = gx; lcfg.gridDimY = gy; lcfg.gridDimZ = gz;
    lcfg.blockDimX = bx; lcfg.blockDimY = by; lcfg.blockDimZ = bz;
    lcfg.sharedMemBytes = smem;
    lcfg.hStream = stream;
    lcfg.attrs = attrs;
    lcfg.numAttrs = n_attrs;
    kernel_pair_open();
    CUresult lr = kbox_cu_launch_kernel_ex(&lcfg, func, kernel_params, extra);
    if (with_la && lr == CUDA_SUCCESS) {
        g_w.la_launches++;
        if (clustered) g_w.la_clustered++;
    }
    return lr;
}
