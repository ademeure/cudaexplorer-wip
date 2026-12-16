/* Replicated VMM arenas and helper launches in one CUDA worker process. */
#include "multigpu.h"
#include "cuda_check.h"
#include "kbox_protocol.h"
#include "kparams.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

_Static_assert(MGPU_SCRATCH_SLOT == WORKER_ARENA_COUNT,
               "MGPU_SCRATCH_SLOT must sit past the worker arena slots");
_Static_assert(MGPU_ARENA_SLOTS == WORKER_ARENA_COUNT + 1,
               "MGPU_ARENA_SLOTS must cover all worker arenas plus scratch");

static int count = 1;
static int mgpu_faulted = 0;
static int detach_failures = 0;
static CUcontext contexts[MGPU_MAX_DEVICES];
static CUstream streams[MGPU_MAX_DEVICES][2];
static struct {
    CUdeviceptr base;
    size_t size, reserved;
    CUmemGenericAllocationHandle handles[MGPU_MAX_DEVICES];
    unsigned char mapped_gpu[MGPU_MAX_DEVICES];
    int mapped;
} arenas[MGPU_ARENA_SLOTS];

typedef struct module_record {
    CUmodule primary, helpers[MGPU_MAX_DEVICES];
    struct module_record *next;
} module_record;
typedef struct function_record {
    CUfunction primary, helpers[MGPU_MAX_DEVICES];
    CUmodule module;
    struct function_record *next;
} function_record;
static module_record *modules;
static function_record *functions;

/* One placed buffer the parent made on a locality domain of every GPU: GPU i's copy at
 * base + i * MGPU_STRIDE, as for the arenas, each copy ``chunks`` chunks back to back. ``mapped``
 * counts the chunks mapped so far, GPU-major, so a failed map is undone by mgpu_unplace. */
typedef struct placed_record {
    CUdeviceptr base;
    size_t chunk, copy_bytes, reserved;
    unsigned chunks, mapped;
    struct placed_record *next;
} placed_record;
static placed_record *placed;

static CUresult report(CUresult rc, const char *op, int device) {
    if (rc != CUDA_SUCCESS) {
        const char *name = NULL;
        cuGetErrorName(rc, &name);
        fprintf(stderr, "[worker] multi-GPU %s on GPU %d: %s\n", op, device, name ? name : "unknown");
    }
    return rc;
}
static CUresult primary(void) {
    CUresult r = cuCtxSetCurrent(contexts[0]);
    if (r != CUDA_SUCCESS) mgpu_faulted = 1;
    return r;
}
int mgpu_count(void) { return count; }
int mgpu_poisoned(void) { return mgpu_faulted; }
int mgpu_take_detach_failures(void) {
    int n = detach_failures;
    detach_failures = 0;
    return n;
}

CUresult mgpu_background_ready(void) {
    CUresult rc = CUDA_SUCCESS;
    for (int i = 1; i < count; ++i) {
        CUresult sc = cuCtxSetCurrent(contexts[i]);
        if (sc != CUDA_SUCCESS) {
            if (rc == CUDA_SUCCESS) rc = sc;
            break;
        }
        rc = cuStreamQuery(streams[i][1]);
        if (rc != CUDA_SUCCESS) break;
    }
    if (count > 1) {
        CUresult prc = primary();
        if (prc != CUDA_SUCCESS && rc == CUDA_SUCCESS) rc = prc;
    }
    return rc;
}

/* Bounded wait for all helper foreground+background streams: returns CUDA_SUCCESS,
 * CUDA_ERROR_NOT_READY if a helper is still busy past timeout_ms, or a driver fault. */
CUresult mgpu_streams_idle(uint32_t timeout_ms) {
    if (count <= 1) return CUDA_SUCCESS;
    struct timespec t0, now;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int64_t budget_ns = (int64_t)timeout_ms * 1000000LL;
    CUresult rc = CUDA_SUCCESS;
    for (;;) {
        rc = CUDA_SUCCESS;
        for (int i = 1; i < count; ++i) {
            CUresult sc = cuCtxSetCurrent(contexts[i]);
            if (sc != CUDA_SUCCESS) {
                rc = sc;
                break;
            }
            for (int j = 0; j < 2; ++j) {
                rc = cuStreamQuery(streams[i][j]);
                if (rc != CUDA_SUCCESS) break;
            }
            if (rc != CUDA_SUCCESS) break;
        }
        if (rc != CUDA_ERROR_NOT_READY) break;
        clock_gettime(CLOCK_MONOTONIC, &now);
        int64_t elapsed_ns = (int64_t)(now.tv_sec - t0.tv_sec) * 1000000000LL
                             + (now.tv_nsec - t0.tv_nsec);
        if (elapsed_ns >= budget_ns) break;
        struct timespec sl = {0, 100 * 1000};
        nanosleep(&sl, NULL);
    }
    CUresult prc = primary();
    if (prc != CUDA_SUCCESS && rc == CUDA_SUCCESS) rc = prc;
    return rc;
}

/* Unmap every placed copy and free its reservation -> the first failure. The memory stays the
 * parent's: it frees it after the bind or release reply. The caller first joins foreground work
 * and refuses a live background stream (placed_release in the worker). */
CUresult mgpu_unplace(void) {
    CUresult result = CUDA_SUCCESS, rc;
    while (placed) {
        placed_record *p = placed;
        placed = p->next;
        for (unsigned n = 0; n < p->mapped; ++n) {
            rc = cuMemUnmap(p->base + (n / p->chunks) * MGPU_STRIDE + (n % p->chunks) * p->chunk,
                            p->chunk);
            if (rc != CUDA_SUCCESS && result == CUDA_SUCCESS) result = report(rc, "unmap placed copy", (int)(n / p->chunks));
        }
        if (p->base) {
            rc = cuMemAddressFree(p->base, p->reserved);
            if (rc != CUDA_SUCCESS && result == CUDA_SUCCESS) result = report(rc, "free placed reservation", 0);
        }
        free(p);
    }
    return result;
}

int mgpu_placed(void) { return placed != NULL; }

/* Map one placed buffer's copies: ``handles`` holds count * chunks handles, GPU-major, the
 * parent's chunks of the copy on each GPU's own locality domain. GPU i's copy maps at
 * base + i * MGPU_STRIDE, the offset every helper launch adds to a buffer pointer, and every GPU
 * of the session may read and write every copy, as the replicated arenas allow. The handles stay
 * the caller's to release (a mapping keeps its memory). -> the base, or 0; a partial mapping
 * stays on the record list for mgpu_unplace, whose checked cleanup counts a failed unmap. */
CUdeviceptr mgpu_place(const CUmemGenericAllocationHandle *handles, unsigned chunks, size_t chunk_bytes,
                       size_t alignment) {
    if (count < 2 || !chunks || !chunk_bytes || !alignment || (alignment & (alignment - 1))
            || MGPU_STRIDE % alignment || chunk_bytes % alignment
            || chunk_bytes > MGPU_STRIDE / chunks) {
        fprintf(stderr, "[worker] multi-GPU placed copy of %u x %zu bytes cannot map at the "
                "%llu-byte stride\n", chunks, chunk_bytes, (unsigned long long)MGPU_STRIDE);
        return 0;
    }
    placed_record *p = calloc(1, sizeof(*p));
    if (!p) return 0;
    p->chunk = chunk_bytes;
    p->chunks = chunks;
    p->copy_bytes = chunk_bytes * chunks;
    p->reserved = (count - 1) * MGPU_STRIDE + p->copy_bytes;
    p->next = placed;
    placed = p;
    CUmemAccessDesc access[MGPU_MAX_DEVICES] = {0};
    for (int i = 0; i < count; ++i) {
        access[i].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access[i].location.id = i;
        access[i].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    }
    CUresult rc = cuMemAddressReserve(&p->base, p->reserved, alignment, 0, 0);
    if (rc != CUDA_SUCCESS) {
        p->base = 0;
        report(rc, "reserve placed copies", 0);
        return 0;
    }
    for (int i = 0; i < count; ++i) {
        for (unsigned c = 0; c < chunks; ++c) {
            CUdeviceptr at = p->base + i * MGPU_STRIDE + c * chunk_bytes;
            rc = cuMemMap(at, chunk_bytes, 0, handles[(size_t)i * chunks + c], 0);
            if (rc != CUDA_SUCCESS) { report(rc, "map placed copy", i); return 0; }
            p->mapped++;
        }
        rc = cuMemSetAccess(p->base + i * MGPU_STRIDE, p->copy_bytes, access, count);
        if (rc != CUDA_SUCCESS) { report(rc, "placed copy access", i); return 0; }
    }
    return p->base;
}

CUresult mgpu_wait(int background) {
    CUresult result = CUDA_SUCCESS;
    for (int i = 1; i < count; ++i) {
        CUresult sc = cuCtxSetCurrent(contexts[i]);
        if (sc != CUDA_SUCCESS) {
            if (result == CUDA_SUCCESS) result = report(sc, "set context", i);
            continue;
        }
        CUresult rc = cuStreamSynchronize(streams[i][background]);
        if (rc != CUDA_SUCCESS) result = report(rc, "synchronize", i);
    }
    if (count > 1) {
        CUresult prc = primary();
        if (prc != CUDA_SUCCESS && result == CUDA_SUCCESS)
            result = report(prc, "restore primary context", 0);
    }
    return result;
}

CUresult mgpu_sync(void) {
    CUresult result = CUDA_SUCCESS;
    for (int i = 1; i < count; ++i) {
        CUresult sc = cuCtxSetCurrent(contexts[i]);
        if (sc != CUDA_SUCCESS) {
            if (result == CUDA_SUCCESS) result = report(sc, "set context", i);
            continue;
        }
        for (int j = 0; j < 2; ++j) {
            CUresult rc = cuStreamSynchronize(streams[i][j]);
            if (rc != CUDA_SUCCESS) result = report(rc, "synchronize", i);
        }
    }
    if (count > 1) {
        CUresult prc = primary();
        if (prc != CUDA_SUCCESS && result == CUDA_SUCCESS)
            result = report(prc, "restore primary context", 0);
    }
    return result;
}

CUresult mgpu_barrier(CUstream primary_stream) {
    if (count == 1) return CUDA_SUCCESS;
    CUresult rc = cuStreamSynchronize(primary_stream);
    return rc == CUDA_SUCCESS ? mgpu_wait(0) : rc;
}

CUresult mgpu_configure(int wanted) {
    if (wanted < 1 || wanted > MGPU_MAX_DEVICES) return CUDA_ERROR_INVALID_VALUE;
    CUcontext ctx;
    cuCtxGetCurrent(&ctx);
    if (wanted == count && (wanted == 1 || contexts[0] == ctx)) return CUDA_SUCCESS;
    if (modules || functions || placed) return CUDA_ERROR_INVALID_VALUE;
    mgpu_sync();
    for (int i = 1; i < count; ++i) {
        cuCtxSetCurrent(contexts[i]);
        cuStreamDestroy(streams[i][0]);
        cuStreamDestroy(streams[i][1]);
        cuCtxDestroy(contexts[i]);
    }
    memset(contexts, 0, sizeof(contexts));
    memset(streams, 0, sizeof(streams));
    count = 1;
    contexts[0] = ctx;
    primary();
    int available = 0;
    CUresult rc = cuDeviceGetCount(&available);
    if (rc != CUDA_SUCCESS || wanted > available) {
        fprintf(stderr, "[worker] multi-GPU requested %d devices, only %d visible\n", wanted, available);
        return CUDA_ERROR_NO_DEVICE;
    }
    for (int i = 0; i < wanted; ++i) {
        int vmm = 0;
        cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED, i);
        if (!vmm) return report(CUDA_ERROR_NOT_SUPPORTED, "VMM unavailable", i);
        /* each further device gets a context of this worker's, so each is checked as the first was */
        CUresult read_rc = CUDA_SUCCESS;
        if (i && !cu_device_memory_only(i, &read_rc))   /* which said why */
            return read_rc == CUDA_SUCCESS ? MGPU_DEVICE_REFUSED : read_rc;
        for (int j = 0; j < wanted; ++j) if (i != j) {
            int peer = 0;
            cuDeviceCanAccessPeer(&peer, i, j);
            if (!peer) return report(CUDA_ERROR_PEER_ACCESS_UNSUPPORTED, "peer access unavailable", i);
        }
    }
    for (int i = 1; i < wanted; ++i) {
        rc = kbox_cu_ctx_create(&contexts[i], i);
        if (rc != CUDA_SUCCESS) break;
        count = i + 1;
        rc = cuStreamCreate(&streams[i][0], CU_STREAM_NON_BLOCKING);
        if (rc == CUDA_SUCCESS) rc = cuStreamCreate(&streams[i][1], CU_STREAM_NON_BLOCKING);
        if (rc != CUDA_SUCCESS) break;
    }
    primary();
    if (rc != CUDA_SUCCESS) {
        for (int i = 1; i < wanted; ++i) if (contexts[i]) {
            cuCtxSetCurrent(contexts[i]);
            if (streams[i][0]) cuStreamDestroy(streams[i][0]);
            if (streams[i][1]) cuStreamDestroy(streams[i][1]);
            cuCtxDestroy(contexts[i]);
            contexts[i] = NULL;
            streams[i][0] = streams[i][1] = NULL;
        }
        count = 1;
        primary();
    }
    return report(rc, "configure", 0);
}

/* Zero every part of a slot that its release gives back, so freed device memory keeps nothing of
 * a run (docs/design/LOW_RETENTION.md 6 change 4): the whole mapped size of each GPU's part,
 * the padding up to the allocation granularity included, because a kernel that wrote past its
 * range may have left bytes there. ``owned_only`` skips a part mapped from a handle the caller
 * passed in (an arena's primary part, the parent's, which the parent zeroes when it frees it).
 * A kernel on any GPU may write any GPU's part (each copy is reachable at its stride), and a
 * NO_SYNC run may still be running when a release comes, so every context, the primary's
 * included, is synchronized before any part is cleared, and every one again after the clears.
 * A context that cannot be synchronized (a device fault) leaves the slot uncleared.
 * -> the first failure. */
static CUresult sync_every_context(const char *when) {
    CUresult result = CUDA_SUCCESS;
    for (int i = 0; i < count; ++i) {
        cuCtxSetCurrent(contexts[i]);
        CUresult rc = cuCtxSynchronize();
        if (rc != CUDA_SUCCESS && result == CUDA_SUCCESS) result = report(rc, when, i);
    }
    return result;
}

CUresult mgpu_zero(int slot, int owned_only) {
    if (!arenas[slot].base) return CUDA_SUCCESS;
    CUresult result = sync_every_context("synchronize before zeroing");
    if (result == CUDA_SUCCESS) {
        for (int i = 0; i < arenas[slot].mapped; ++i) {
            if (owned_only && !arenas[slot].handles[i]) continue;
            cuCtxSetCurrent(contexts[i]);
            CUresult rc = cuMemsetD8(arenas[slot].base + i * MGPU_STRIDE, 0, arenas[slot].size);
            if (rc != CUDA_SUCCESS && result == CUDA_SUCCESS) result = report(rc, "zero before release", i);
        }
        CUresult rc = sync_every_context("synchronize after zeroing");
        if (result == CUDA_SUCCESS) result = rc;
    }
    if (count > 1) primary();
    return result;
}

int mgpu_unmap(int slot) {
    if (slot < 0 || slot >= MGPU_ARENA_SLOTS) return 0;
    int has_handles = 0;
    int has_mapped = 0;
    for (int i = 0; i < MGPU_MAX_DEVICES; ++i) {
        if (arenas[slot].handles[i]) has_handles = 1;
        if (arenas[slot].mapped_gpu[i]) has_mapped = 1;
    }
    if (!arenas[slot].base && !has_handles && !has_mapped) return 0;
    int rc = 0;
    if (mgpu_sync() != CUDA_SUCCESS) rc = -1;
    if (arenas[slot].base) {
        int remaining = 0;
        for (int i = 0; i < arenas[slot].mapped; ++i) {
            if (!arenas[slot].mapped_gpu[i]) continue;
            CUresult r = cuMemUnmap(arenas[slot].base + i * MGPU_STRIDE, arenas[slot].size);
            if (r != CUDA_SUCCESS) {
                report(r, "unmap replicated arena", i);
                rc = -1;
                remaining = 1;
            } else {
                arenas[slot].mapped_gpu[i] = 0;
            }
        }
        if (!remaining) {
            arenas[slot].mapped = 0;
            CUresult fr = cuMemAddressFree(arenas[slot].base, arenas[slot].reserved);
            if (fr != CUDA_SUCCESS) {
                report(fr, "free replicated arena", slot);
                rc = -1;
            } else {
                arenas[slot].base = 0;
                arenas[slot].size = 0;
                arenas[slot].reserved = 0;
            }
        }
    }
    for (int i = 0; i < MGPU_MAX_DEVICES; ++i) {
        if (arenas[slot].handles[i]) {
            CUresult r = cuMemRelease(arenas[slot].handles[i]);
            if (r != CUDA_SUCCESS) {
                report(r, "release replicated arena handle", i);
                rc = -1;
            } else {
                arenas[slot].handles[i] = 0;
            }
        }
    }
    return rc;
}

static int arena_slot_domain(int slot) {
    if (slot >= WORKER_ARENA_S0_IN && slot < WORKER_ARENA_COUNT)
        return (slot - WORKER_ARENA_S0_IN) / 2;
    return -1;
}

static void fill_arena_prop(CUmemAllocationProp *prop, int device, int domain) {
    memset(prop, 0, sizeof(*prop));
    prop->type = CU_MEM_ALLOCATION_TYPE_PINNED;
    if (domain >= 0) {
        prop->location.type = CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN;
        prop->location.localized.deviceId = (unsigned char)device;
        prop->location.localized.localityDomainId = (unsigned int)domain;
    } else {
        prop->location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop->location.id = device;
    }
}

CUdeviceptr mgpu_map(int slot, CUmemGenericAllocationHandle handle, size_t size, CUdeviceptr hint) {
    if (slot < 0 || slot >= MGPU_ARENA_SLOTS) return 0;
    if (mgpu_unmap(slot) != 0) return 0;
    int domain = arena_slot_domain(slot);
    CUresult rc;
    if (domain >= 0 && handle) {
        CUmemAllocationProp hprop;
        memset(&hprop, 0, sizeof(hprop));
        rc = cuMemGetAllocationPropertiesFromHandle(&hprop, handle);
        if (rc != CUDA_SUCCESS) {
            report(rc, "inspect primary side arena", 0);
            return 0;
        }
        int on_gpu = -1;
        if (hprop.location.type == CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN) {
            on_gpu = (int)hprop.location.localized.deviceId;
            if ((int)hprop.location.localized.localityDomainId != domain) {
                fprintf(stderr, "[worker] multi-GPU slot %d: primary handle sits on domain %u, "
                        "expected %d\n", slot,
                        (unsigned)hprop.location.localized.localityDomainId, domain);
                return 0;
            }
        } else if (hprop.location.type == CU_MEM_LOCATION_TYPE_DEVICE) {
            on_gpu = hprop.location.id;
        }
        if (on_gpu != 0) {
            fprintf(stderr, "[worker] multi-GPU slot %d: primary handle is on GPU %d, expected 0\n",
                    slot, on_gpu);
            return 0;
        }
    }
    CUmemAccessDesc access[MGPU_MAX_DEVICES] = {0};
    size_t alignment = 0;
    for (int i = 0; i < count; ++i) {
        CUmemAllocationProp dev_prop;
        fill_arena_prop(&dev_prop, i, -1);
        size_t granularity = 0;
        rc = cuMemGetAllocationGranularity(&granularity, &dev_prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
        if (rc == CUDA_SUCCESS && domain >= 0) {
            CUmemAllocationProp dom_prop;
            size_t dom_gran = 0;
            fill_arena_prop(&dom_prop, i, domain);
            rc = cuMemGetAllocationGranularity(&dom_gran, &dom_prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
            if (rc == CUDA_SUCCESS && dom_gran > granularity)
                granularity = dom_gran;
        }
        if (rc != CUDA_SUCCESS || granularity == 0 || size % granularity) {
            report(rc == CUDA_SUCCESS ? CUDA_ERROR_INVALID_VALUE : rc, "arena granularity", i);
            return 0;
        }
        if (granularity > alignment) alignment = granularity;
        access[i].location = dev_prop.location;
        access[i].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    }
    arenas[slot].size = size;
    arenas[slot].reserved = (count - 1) * MGPU_STRIDE + size;
    rc = cuMemAddressReserve(&arenas[slot].base, arenas[slot].reserved, alignment, hint, 0);
    if (rc != CUDA_SUCCESS) goto failed;
    for (int i = 0; i < count; ++i) {
        CUmemGenericAllocationHandle h = handle;
        if (i || !handle) {
            CUmemAllocationProp prop;
            fill_arena_prop(&prop, i, domain);
            rc = cuMemCreate(&h, size, &prop, 0);
            if (rc != CUDA_SUCCESS) goto failed;
            arenas[slot].handles[i] = h;
        }
        CUdeviceptr at = arenas[slot].base + i * MGPU_STRIDE;
        rc = cuMemMap(at, size, 0, h, 0);
        if (rc != CUDA_SUCCESS) goto failed;
        arenas[slot].mapped_gpu[i] = 1;
        arenas[slot].mapped++;
        rc = cuMemSetAccess(at, size, access, count);
        if (rc != CUDA_SUCCESS) goto failed;
        if (domain >= 0 && i > 0) {
            int got_dom = -1;
            cuCtxSetCurrent(contexts[i]);
            rc = cuPointerGetAttribute(&got_dom, CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL, at);
            primary();
            if (rc != CUDA_SUCCESS || got_dom != domain) {
                if (rc == CUDA_SUCCESS) {
                    fprintf(stderr, "[worker] multi-GPU slot %d on GPU %d: asked for locality "
                            "domain %d, reports %d\n", slot, i, domain, got_dom);
                    rc = CUDA_ERROR_INVALID_VALUE;
                }
                goto failed;
            }
        }
        if (i || !handle) {
            rc = cuMemsetD8(at, 0, size);
            if (rc != CUDA_SUCCESS) goto failed;
        }
    }
    return arenas[slot].base;
failed:
    report(rc, "map replicated arena", slot);
    if (mgpu_unmap(slot) != 0) {
        detach_failures++;
        fprintf(stderr, "[worker] multi-GPU slot %d: cleanup after map failure left mappings active\n", slot);
    }
    return 0;
}

CUdeviceptr mgpu_scratch(size_t size) {
    size_t alignment = 1;
    for (int i = 0; i < count; ++i) {
        CUmemAllocationProp prop = {0};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = i;
        size_t granularity;
        CUresult rc = cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
        if (rc != CUDA_SUCCESS || !granularity || MGPU_STRIDE % granularity) {
            report(rc == CUDA_SUCCESS ? CUDA_ERROR_NOT_SUPPORTED : rc, "scratch granularity", i);
            return 0;
        }
        if (granularity > alignment) alignment = granularity;
    }
    if (size > SIZE_MAX - (alignment - 1)) return 0;
    return mgpu_map(MGPU_SCRATCH_SLOT, 0, (size + alignment - 1) / alignment * alignment, 0);
}

CUresult mgpu_copy(void) {
    CUresult rc = mgpu_sync();
    if (rc != CUDA_SUCCESS) return rc;
    for (int a = 0; a < MGPU_ARENA_SLOTS; ++a) if (arenas[a].base) {
        for (int i = 1; i < count; ++i) {
            rc = cuMemcpyDtoD(arenas[a].base + i * MGPU_STRIDE, arenas[a].base, arenas[a].size);
            if (rc != CUDA_SUCCESS) return report(rc, "replicate initial bytes", i);
        }
    }
    /* GPU 0's copy of a placed buffer holds the bytes the parent copied in */
    for (placed_record *p = placed; p; p = p->next) {
        for (int i = 1; i < count; ++i) {
            rc = cuMemcpyDtoD(p->base + i * MGPU_STRIDE, p->base, p->copy_bytes);
            if (rc != CUDA_SUCCESS) return report(rc, "replicate placed bytes", i);
        }
    }
    /* DtoD copies enqueue on the primary default stream. Helper streams are
       nonblocking, so host completion must precede the first helper launch. */
    return report(cuStreamSynchronize(NULL), "finish initial copies", 0);
}

static module_record *find_module(CUmodule module) {
    for (module_record *m = modules; m; m = m->next) if (m->primary == module) return m;
    return NULL;
}

void mgpu_forget(CUmodule module) {
    if (count == 1) return;
    mgpu_sync();
    for (function_record **p = &functions; *p;) {
        function_record *f = *p;
        if (f->module == module) { *p = f->next; free(f); } else p = &f->next;
    }
    for (module_record **p = &modules; *p; p = &(*p)->next) if ((*p)->primary == module) {
        module_record *m = *p;
        *p = m->next;
        for (int i = 1; i < count; ++i) if (m->helpers[i]) {
            cuCtxSetCurrent(contexts[i]);
            cuModuleUnload(m->helpers[i]);
        }
        free(m);
        break;
    }
    primary();
}

CUresult mgpu_module(CUmodule module, const void *image) {
    if (count == 1) return CUDA_SUCCESS;
    module_record *m = calloc(1, sizeof(*m));
    if (!m) return CUDA_ERROR_OUT_OF_MEMORY;
    m->primary = module;
    m->next = modules; modules = m;
    CUresult rc = CUDA_SUCCESS;
    for (int i = 1; i < count; ++i) {
        cuCtxSetCurrent(contexts[i]);
        rc = cuModuleLoadData(&m->helpers[i], image);
        if (rc != CUDA_SUCCESS) break;
    }
    primary();
    if (rc != CUDA_SUCCESS) mgpu_forget(module);
    return report(rc, "load helper module", 0);
}

CUresult mgpu_function(CUmodule module, CUfunction function, const char *name) {
    if (count == 1) return CUDA_SUCCESS;
    for (function_record *f = functions; f; f = f->next)
        if (f->primary == function) return CUDA_SUCCESS;
    module_record *m = find_module(module);
    if (!m) return CUDA_ERROR_NOT_FOUND;
    function_record *f = calloc(1, sizeof(*f));
    if (!f) return CUDA_ERROR_OUT_OF_MEMORY;
    f->primary = function; f->module = module;
    CUresult rc = CUDA_SUCCESS;
    for (int i = 1; i < count; ++i) {
        cuCtxSetCurrent(contexts[i]);
        rc = cuModuleGetFunction(&f->helpers[i], m->helpers[i], name);
        if (rc == CUDA_SUCCESS) rc = kbox_cu_func_load(f->helpers[i]);
        if (rc != CUDA_SUCCESS) break;
    }
    primary();
    if (rc != CUDA_SUCCESS) free(f);
    else { f->next = functions; functions = f; }
    return report(rc, "resolve helper function", 0);
}

CUresult mgpu_clear(CUdeviceptr ptr, size_t bytes, unsigned char value, int background) {
    if (count == 1) return CUDA_SUCCESS;
    CUresult rc = CUDA_SUCCESS;
    for (int i = 1; i < count; ++i) {
        cuCtxSetCurrent(contexts[i]);
        rc = cuMemsetD8Async(ptr + i * MGPU_STRIDE, value, bytes, streams[i][background]);
        if (rc != CUDA_SUCCESS) break;
    }
    primary();
    return rc;
}

CUresult mgpu_fill32(CUdeviceptr ptr, size_t words, unsigned value) {
    CUresult rc = CUDA_SUCCESS;
    for (int i = 1; i < count; ++i) {
        cuCtxSetCurrent(contexts[i]);
        rc = cuMemsetD32Async(ptr + i * MGPU_STRIDE, value, words, streams[i][0]);
        if (rc != CUDA_SUCCESS) break;
    }
    if (count > 1) primary();
    return rc;
}

CUresult mgpu_global(CUmodule module, const char *name, const void *data, size_t bytes, int zero, int background) {
    if (count == 1) return CUDA_SUCCESS;
    module_record *m = find_module(module);
    if (!m) return CUDA_ERROR_NOT_FOUND;
    CUresult rc = CUDA_SUCCESS;
    for (int i = 1; i < count; ++i) {
        CUdeviceptr ptr; size_t size;
        cuCtxSetCurrent(contexts[i]);
        rc = cuModuleGetGlobal(&ptr, &size, m->helpers[i], name);
        if (rc == CUDA_SUCCESS) rc = zero ? cuMemsetD8Async(ptr, 0, size, streams[i][background])
            : cuMemcpyHtoDAsync(ptr, data, bytes, streams[i][background]);
        if (rc != CUDA_SUCCESS) break;
    }
    primary();
    return rc;
}

CUresult mgpu_helpers(CUfunction function, unsigned gx, unsigned gy, unsigned gz,
                      unsigned bx, unsigned by, unsigned bz, unsigned smem,
                      const char *params, size_t bytes, int kernel_params,
                      int cooperative, int background) {
    if (count == 1) return CUDA_SUCCESS;
    function_record *f = functions;
    while (f && f->primary != function) f = f->next;
    if (!f || (!params && bytes)) return CUDA_ERROR_INVALID_VALUE;
    if (kernel_params && bytes) {
        for (int i = 1; i < count; ++i) {
            const char *why = NULL;
            CUresult vrc = kbox_kparams_parse(
                f->primary, params + (size_t)i * bytes, bytes, 64, NULL, NULL, &why);
            if (vrc != CUDA_SUCCESS) {
                if (why) fprintf(stderr, "[worker] multi-GPU helper %d param check: %s\n", i, why);
                return vrc;
            }
        }
    }
    CUresult rc = CUDA_SUCCESS;
    int launched_until = 1;
    for (int i = 1; i < count; ++i) {
        const char *p = bytes ? params + (size_t)i * bytes : NULL;
        void *args[64] = {0}, **argp = NULL;
        void *extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, (void *)p,
                         CU_LAUNCH_PARAM_BUFFER_SIZE, &bytes, CU_LAUNCH_PARAM_END};
        void **extrap = bytes ? extra : NULL;
        if (kernel_params && bytes) {
            uint32_t n;
            memcpy(&n, p, 4);
            for (uint32_t j = 0; j < n; ++j) {
                uint32_t off;
                memcpy(&off, p + 4 + j * 4, 4);
                args[j] = (void *)(p + 4 + (size_t)n * 4 + off);
            }
            argp = args;
            extrap = NULL;
        }
        rc = cuCtxSetCurrent(contexts[i]);
        if (rc != CUDA_SUCCESS) break;
        kbox_smem_opt_in(f->helpers[i], smem);
        int cw = 0, ch = 0, cd = 0;
        cuFuncGetAttribute(&cw, CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH, f->helpers[i]);
        cuFuncGetAttribute(&ch, CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT, f->helpers[i]);
        cuFuncGetAttribute(&cd, CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH, f->helpers[i]);
        CUlaunchAttribute attrs[2] = {0}; unsigned nattrs = 0;
        if (cw > 1 || ch > 1 || cd > 1) {
            if (cw * (ch ? ch : 1) * (cd ? cd : 1) > 8)
                cuFuncSetAttribute(f->helpers[i], CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1);
            attrs[nattrs].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
            attrs[nattrs].value.clusterDim.x = cw ? cw : 1;
            attrs[nattrs].value.clusterDim.y = ch ? ch : 1;
            attrs[nattrs++].value.clusterDim.z = cd ? cd : 1;
        }
        if (cooperative) {
            attrs[nattrs].id = CU_LAUNCH_ATTRIBUTE_COOPERATIVE;
            attrs[nattrs++].value.cooperative = 1;
        }
        CUlaunchConfig cfg = {0};
        cfg.gridDimX = gx; cfg.gridDimY = gy; cfg.gridDimZ = gz;
        cfg.blockDimX = bx; cfg.blockDimY = by; cfg.blockDimZ = bz;
        cfg.sharedMemBytes = smem; cfg.hStream = streams[i][background];
        cfg.attrs = attrs; cfg.numAttrs = nattrs;
        rc = kbox_cu_launch_kernel_ex(&cfg, f->helpers[i], argp, extrap);
        if (rc != CUDA_SUCCESS) break;
        launched_until = i + 1;
    }
    if (rc != CUDA_SUCCESS && launched_until > 1)
        mgpu_faulted = 1;
    CUresult prc = primary();
    if (prc != CUDA_SUCCESS && rc == CUDA_SUCCESS)
        rc = prc;
    return report(rc, "launch helper", 0);
}
