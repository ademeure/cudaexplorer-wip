#include "worker_state.h"
#include "worker_l2_fatbin.h"

#include <stdio.h>
#include <stdlib.h>

/* CUDA C source and multi-arch SASS fatbin for l2_read / l2_demote / kbox_marker
 * live in worker_l2_fatbin.h (generated from python/kernelbox/worker_l2.cu via
 * `python -m kernelbox._fatbins`). ensure_l2_read_kernel loads the embedded
 * fatbin first (zero NVRTC startup latency) and falls back to NVRTC only on
 * architectures without a matching cubin (e.g. CUDA_ERROR_NO_BINARY_FOR_GPU). */
int ensure_l2_read_kernel(CUdevice dev) {
    if (g_w.l2_read_func) return 0;
    if (g_w.l2_read_failed) return -1;

    CUresult err = cuModuleLoadData(&g_w.l2_read_module, g_worker_l2_fatbin);
    if (err != CUDA_SUCCESS) {
        if (err != CUDA_ERROR_NO_BINARY_FOR_GPU
                && err != CUDA_ERROR_UNSUPPORTED_PTX_VERSION) {
            const char *name = NULL;
            cuGetErrorName(err, &name);
            fprintf(stderr, "[worker] l2_read embedded fatbin load failed: %s "
                    "(tried again on the next prep)\n", name ? name : "?");
            g_w.l2_read_module = NULL;
            return -1;
        }
        g_w.l2_read_module = NULL;

        /* Fallback: compile g_l2_read_src via NVRTC for the active device architecture. */
        int major = 0, minor = 0;
        if (cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) != CUDA_SUCCESS
                || cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) != CUDA_SUCCESS
                || major <= 0) {
            fprintf(stderr, "[worker] l2_read device compute capability query failed\n");
            return -1;
        }
        char arch_opt[64];
        snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=sm_%d%d", major, minor);

        nvrtcProgram prog;
        nvrtcResult nrc = nvrtcCreateProgram(&prog, g_l2_read_src, "l2_read.cu",
                                             0, NULL, NULL);
        if (nrc != NVRTC_SUCCESS) {
            fprintf(stderr, "[worker] nvrtcCreateProgram failed: %s\n",
                    nvrtcGetErrorString(nrc));
            g_w.l2_read_failed = 1;
            return -1;
        }
        const char *opts[] = { arch_opt };
        nrc = nvrtcCompileProgram(prog, 1, opts);
        if (nrc != NVRTC_SUCCESS) {
            size_t log_sz = 0;
            nvrtcGetProgramLogSize(prog, &log_sz);
            if (log_sz > 1) {
                char *log = malloc(log_sz);
                if (log) {
                    nvrtcGetProgramLog(prog, log);
                    fprintf(stderr, "[worker] l2_read compile log:\n%s\n", log);
                    free(log);
                }
            }
            nvrtcDestroyProgram(&prog);
            g_w.l2_read_failed = 1;
            return -1;
        }
        size_t bin_sz = 0;
        nrc = nvrtcGetCUBINSize(prog, &bin_sz);
        if (nrc != NVRTC_SUCCESS || bin_sz == 0) {
            nvrtcDestroyProgram(&prog);
            return -1;
        }
        char *bin = malloc(bin_sz);
        if (!bin) { nvrtcDestroyProgram(&prog); return -1; }   /* host memory: retried */
        nrc = nvrtcGetCUBIN(prog, bin);
        nvrtcDestroyProgram(&prog);
        if (nrc != NVRTC_SUCCESS) {
            free(bin);
            return -1;
        }

        err = cuModuleLoadData(&g_w.l2_read_module, bin);
        free(bin);
        if (err != CUDA_SUCCESS) {
            const char *name = NULL;
            cuGetErrorName(err, &name);
            fprintf(stderr, "[worker] l2_read cuModuleLoadData failed: %s "
                    "(tried again on the next prep)\n", name ? name : "?");
            g_w.l2_read_module = NULL;
            return -1;
        }
    }
    err = cuModuleGetFunction(&g_w.l2_read_func, g_w.l2_read_module, "l2_read");
    if (err == CUDA_SUCCESS)
        err = cuModuleGetFunction(&g_w.l2_demote_func, g_w.l2_read_module, "l2_demote");
    if (err == CUDA_SUCCESS)
        err = cuModuleGetFunction(&g_w.marker_func, g_w.l2_read_module, "kbox_marker");
    if (err != CUDA_SUCCESS) {
        fprintf(stderr, "[worker] l2_read/l2_demote/kbox_marker entry not found\n");
        cuModuleUnload(g_w.l2_read_module);
        g_w.l2_read_module = NULL;
        g_w.l2_read_func = NULL;
        g_w.l2_demote_func = NULL;
        g_w.marker_func = NULL;
        return -1;
    }
    /* Load the marker's code now: its first launch is otherwise the measured
     * request's first opening marker (the pilot sends none), whose bracket
     * would then hold the lazy load and pull the %globaltimer fit.
     * A failure only leaves the load lazy. */
    (void)kbox_cu_func_load(g_w.marker_func);
    return 0;
}

/* Zero the scratch on every GPU, then release it, so the device memory it gives back keeps
 * nothing of the runs that used it until the driver hands it out again
 * (docs/design/LOW_RETENTION.md 6 change 4); its map zeroes it when it is allocated too. With
 * several GPUs the scratch is mapped on each (mgpu_scratch: the primary's part at the base, each
 * helper's MGPU_STRIDE further on), and mgpu_zero clears the whole mapped size of every part,
 * the padding up to the allocation granularity included, after synchronizing every GPU's
 * context. Only a run on several GPUs shows that every device's pages then read as zeros; the
 * fake-driver tests (one fake GPU, and two) check the lengths and addresses the clears are
 * given. Best effort: after a fault the context cannot run the clears, and its destroy follows.
 * The release is batch 5's own (mgpu_unmap or cuMemFree). */
void scratch_zero_and_free(void) {
    if (!g_w.scratch_alloc_base) return;
    if (mgpu_count() > 1) {
        (void)mgpu_zero(MGPU_SCRATCH_SLOT, 0);
        if (mgpu_unmap(MGPU_SCRATCH_SLOT) != 0)
            g_w.detach_failures++;
    } else {
        if (cuCtxSynchronize() == CUDA_SUCCESS
                && cuMemsetD8(g_w.scratch_alloc_base, 0, g_w.scratch_alloc_size) == CUDA_SUCCESS)
            (void)cuCtxSynchronize();
        cuMemFree(g_w.scratch_alloc_base);
    }
    g_w.scratch_alloc_base = 0;
    g_w.scratch_ptr = 0;
    g_w.scratch_alloc_size = 0;
}

int ensure_scratch(uint32_t min_mib) {
    size_t min_bytes = (size_t)(min_mib > 256 ? min_mib : 256) * 1024 * 1024;
    size_t gap_pages = 256;
    size_t page_size = 64 * 1024;
    size_t need = min_bytes + gap_pages * page_size;
    if (g_w.scratch_alloc_base && g_w.scratch_alloc_size >= need)
        return 0;

    scratch_zero_and_free();
    if (g_w.detach_failures > 0)
        return -1;

    CUresult err;
    if (mgpu_count() > 1) {
        g_w.scratch_alloc_base = mgpu_scratch(need);
        if (!g_w.scratch_alloc_base)
            g_w.detach_failures += mgpu_take_detach_failures();
        err = g_w.scratch_alloc_base ? CUDA_SUCCESS : CUDA_ERROR_OUT_OF_MEMORY;
    } else err = cuMemAlloc(&g_w.scratch_alloc_base, need);
    if (err != CUDA_SUCCESS) {
        const char *name = NULL;
        cuGetErrorName(err, &name);
        fprintf(stderr, "[worker] scratch alloc failed: %s\n", name ? name : "?");
        return -1;
    }

    unsigned int rval = 0;
    FILE *urand = fopen("/dev/urandom", "r");
    if (urand && fread(&rval, sizeof(rval), 1, urand) == 1) {
        fclose(urand);
    } else {
        if (urand) fclose(urand);
        rval = (unsigned int)(uintptr_t)&rval ^ 0xA5A5A5A5u;
    }
    size_t offset_pages = 1 + (rval % (gap_pages - 1));
    size_t offset = offset_pages * page_size;

    g_w.scratch_alloc_size = need;
    g_w.scratch_ptr = g_w.scratch_alloc_base + offset;
    err = cuMemsetD32(g_w.scratch_alloc_base, 0, need / 4);
    if (err != CUDA_SUCCESS) {
        const char *name = NULL;
        cuGetErrorName(err, &name);
        fprintf(stderr, "[worker] scratch zero failed: %s\n", name ? name : "?");
        scratch_zero_and_free();
        return -1;
    }
    return 0;
}

int ensure_l2_read_buffer(CUdevice dev) {
    if (g_w.l2_read_base) return 0;
    int l2_bytes = 0;
    cuDeviceGetAttribute(&l2_bytes, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, dev);
    size_t need = (size_t)256 * 1024 * 1024;
    if (l2_bytes > 0 && (size_t)l2_bytes * 2 > need)
        need = (size_t)l2_bytes * 2;
    need = (need + 0xFFFF) & ~(size_t)0xFFFF;
    CUresult err = cuMemAlloc(&g_w.l2_read_base, need);
    if (err != CUDA_SUCCESS) {
        const char *name = NULL;
        cuGetErrorName(err, &name);
        fprintf(stderr, "[worker] l2 read buffer alloc failed: %s\n", name ? name : "?");
        g_w.l2_read_base = 0;
        return -1;
    }
    /* back the pages once; the sweep only reads them afterwards */
    err = cuMemsetD32(g_w.l2_read_base, 0x5A5A5A5Au, need / 4);
    if (err != CUDA_SUCCESS) {
        const char *name = NULL;
        cuGetErrorName(err, &name);
        fprintf(stderr, "[worker] l2 read buffer fill failed: %s\n", name ? name : "?");
        cuMemFree(g_w.l2_read_base);
        g_w.l2_read_base = 0;
        return -1;
    }
    g_w.l2_read_size = need;
    return 0;
}

void scratch_release(void) {
    scratch_zero_and_free();
    if (g_w.l2_read_base) {
        cuMemFree(g_w.l2_read_base);
        g_w.l2_read_base = 0;
        g_w.l2_read_size = 0;
    }
    if (g_w.l2_read_module) {
        cuModuleUnload(g_w.l2_read_module);
        g_w.l2_read_module = NULL;
        g_w.l2_read_func = NULL;
        g_w.l2_demote_func = NULL;
        g_w.marker_func = NULL;
    }
    /* a new context compiles the sweep again: a failed build is never
       permanent (the prep refuses meanwhile, see g_w.l2_read_failed) */
    g_w.l2_read_failed = 0;
}

void scratch_drop_without_sync(void) {
    /* context_reset() destroys a possibly faulted context right after this:
     * never synchronize or touch device memory on the broken context. */
    g_w.scratch_alloc_base = 0;
    g_w.scratch_ptr = 0;
    g_w.scratch_alloc_size = 0;
    g_w.l2_read_base = 0;
    g_w.l2_read_size = 0;
    g_w.l2_read_module = NULL;
    g_w.l2_read_func = NULL;
    g_w.l2_demote_func = NULL;
    g_w.marker_func = NULL;
    g_w.l2_read_failed = 0;
}

/* Read a buffer no kernel is handed, with evict_last loads so they displace
 * every line a kernel left (evict_last ones too), then demote those loads'
 * lines to evict_normal so they hold no L2 against the timed launch (see
 * g_l2_read_src). A missing kernel or buffer is an error, never a silently
 * skipped sweep. Enqueued on g_w.stream; the caller answers. */
int l2_evict_sweep(CUdevice dev) {
    if (ensure_l2_read_kernel(dev) != 0 || ensure_l2_read_buffer(dev) != 0)
        return -1;
    uint32_t read_u32 = (uint32_t)(g_w.l2_read_size / 4);
    void *args[] = { &g_w.l2_read_base, &read_u32 };
    if (cuLaunchKernel(g_w.l2_read_func, 2048, 1, 1, 256, 1, 1,
                       0, g_w.stream, args, NULL) != CUDA_SUCCESS)
        return -1;
    if (cuLaunchKernel(g_w.l2_demote_func, 2048, 1, 1, 256, 1, 1,
                       0, g_w.stream, args, NULL) != CUDA_SUCCESS)
        return -1;
    return 0;
}

int handle_l2_flush(int sock, worker_config_t *cfg, CUdevice dev) {
    uint32_t count = cfg->n;
    uint32_t value = cfg->smem_bytes;
    uint32_t flags = cfg->flags;

    if (!g_w.scratch_alloc_base && ensure_scratch(0) != 0) {
        send_status(sock, 1, 0);
        return 1;
    }
    if (!g_w.stream && cuStreamCreate(&g_w.stream, 0) != CUDA_SUCCESS) {
        send_status(sock, 1, 0);
        return 1;
    }
    if (mgpu_barrier(g_w.stream) != CUDA_SUCCESS) {
        send_status(sock, 1, 0); return 1;
    }

    /* Clear the bound outputs FIRST, as a RUN without WORKER_FLAG_NO_MEMSET
       would (0x00, or 0xFF for poison), so the read sweep below evicts their
       dirty lines and the timed launch (sent with NO_MEMSET) does not pay
       their write-back. Clearing them in the RUN, after this sweep, left a
       128 MiB output's zero lines dirty in L2 and cost a copy 17% on B300. */
    if (flags & L2_FLUSH_CLEAR_OUTPUTS) {
        unsigned char clear_byte =
            (flags & L2_FLUSH_POISON_OUTPUTS) ? 0xFFu : 0x00u;
        for (int i = 0; i < g_w.num_outputs; i++) {
            int idx = g_w.num_inputs + i;
            if (cuMemsetD8Async(g_w.ptrs[idx], clear_byte, g_w.buf_sizes[idx], g_w.stream) != CUDA_SUCCESS) {
                send_status(sock, 1, 0); return 1;
            }
            if (mgpu_clear(g_w.ptrs[idx], g_w.buf_sizes[idx], clear_byte, 0) != CUDA_SUCCESS) {
                send_status(sock, 1, 0); return 1;
            }
        }
    }

    size_t num_u32 = g_w.scratch_alloc_size / 4;
    int sweep = (flags & (L2_FLUSH_CLEAN | L2_FLUSH_CLEAN_ONLY)) != 0;

    /* full-dirty (L2_FLUSH_EVICT, no CLEAN flag) sweeps too, BEFORE its
       memsets: the memset writes displace plain lines but not evict_last
       ones (a 16 MiB evict_last read timed 6.1 us from full-dirty,
       22.5 us plain), and they do displace the demoted sweep lines. The
       memsets still leave L2 full of dirty scratch lines, as before. A
       memset-only request without the bit (zero_scratch) stays a memset. */
    if (!sweep && (flags & L2_FLUSH_EVICT) && l2_evict_sweep(dev) != 0) {
        send_status(sock, 1, 0);
        return 1;
    }

    if (!(flags & L2_FLUSH_CLEAN_ONLY)) {
        for (uint32_t i = 0; i < count; i++) {
            uint32_t fill = (i < count - 1)
                ? (0xA5A5A5A5u ^ (i * 0x13579BDFu))
                : value;
            if (cuMemsetD32Async(g_w.scratch_alloc_base, fill, num_u32, g_w.stream) != CUDA_SUCCESS) {
                send_status(sock, 1, 0); return 1;
            }
            if (mgpu_fill32(g_w.scratch_alloc_base, num_u32, fill) != CUDA_SUCCESS) {
                send_status(sock, 1, 0); return 1;
            }
        }
    }

    /* full-clean: the sweep evicts the memset's dirty scratch lines and
       anything a kernel left, evict_last lines included, and leaves L2
       holding clean, demoted lines no kernel can hit. */
    if (sweep && l2_evict_sweep(dev) != 0) {
        send_status(sock, 1, 0);
        return 1;
    }

    if (mgpu_count() > 1) {
        CUresult ready = cuStreamSynchronize(g_w.stream);
        if (ready == CUDA_SUCCESS) ready = mgpu_wait(0);
        if (ready != CUDA_SUCCESS) { send_status(sock, 1, 0); return 1; }
    }
    send_status(sock, 0, 0);
    return 0;
}
