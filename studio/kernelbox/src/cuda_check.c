/* CUDA device initialization: cuInit + cuDeviceGet + cuCtxCreate in one
 * call, with error reporting. Under KBOX_WORKER_EXEC_SIDE the context is a green context on one
 * locality domain's SMs instead (exec_side, kbox_help('exec_side')). */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "cuda_check.h"
#include <dlfcn.h>
#include <string.h>

#if defined(CUDA_VERSION) && CUDA_VERSION >= 13040
/* CUDA 13.5's CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_SUPPLEMENTAL_SMS (R620), not in the 13.4
 * headers: the group also takes the domain's supplemental SMs (76 and 72 on a B200, not 70). */
#define EXEC_SIDE_SUPPLEMENTAL_SMS (1u << 2)
/* CUDA 13.5's CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID_ANY (R620), not in the 13.4 headers:
 * the group takes every domain's guaranteed SMs (140 on a B200). */
#define EXEC_SIDE_DOMAIN_ANY (~0u)
/* The first driver API with the supplemental flag and the any domain. */
#define EXEC_SIDE_SUPPLEMENTAL_API 13050

/* What KBOX_WORKER_EXEC_SIDE asks for (kernelbox/locality.py exec_side_env). */
typedef struct {
    unsigned domain;        /* a domain, or EXEC_SIDE_DOMAIN_ANY */
    int supplemental;
    unsigned sm_count;      /* the split's smCount; 0 discovers every SM of the domain */
    unsigned coschedule;    /* the split's coscheduledSmCount; 0 is the driver's default */
} exec_side_t;

typedef CUresult (*get_dev_resource_fn)(CUdevice, CUdevResource *, CUdevResourceType);
typedef CUresult (*sm_split_fn)(CUdevResource *, unsigned, const CUdevResource *, CUdevResource *,
                                unsigned, CU_DEV_SM_RESOURCE_GROUP_PARAMS *);
typedef CUresult (*gen_desc_fn)(CUdevResourceDesc *, CUdevResource *, unsigned);
typedef CUresult (*green_create_fn)(CUgreenCtx *, CUdevResourceDesc, CUdevice, unsigned);
typedef CUresult (*ctx_from_green_fn)(CUcontext *, CUgreenCtx);
typedef CUresult (*green_destroy_fn)(CUgreenCtx);

/* The green context this process made, which cu_destroy_context destroys with
 * cuGreenCtxDestroy: cuCtxDestroy must never see a context from cuCtxFromGreenCtx. */
static CUgreenCtx g_green;
static green_destroy_fn g_green_destroy;
static unsigned g_green_sms;
#endif

/* Resolve cuGetProcAddress dynamically so the worker binary imports neither cuGetProcAddress_v2
 * (CUDA 12.0+) nor newer CUDA driver symbols at load time under -Wl,-z,now. */
static CUresult kbox_cu_get_proc_address(const char *symbol, void **pfn, int cuda_api_ver,
                                         cuuint64_t flags, CUdriverProcAddressQueryResult *q) {
    typedef CUresult (*proc_v2_fn)(const char *, void **, int, cuuint64_t,
                                   CUdriverProcAddressQueryResult *);
    typedef CUresult (*proc_v1_fn)(const char *, void **, int, cuuint64_t);
    static void *fn_v2 = NULL;
    static void *fn_v1 = NULL;
    static int checked = 0;
    if (!checked) {
        fn_v2 = dlsym(RTLD_DEFAULT, "cuGetProcAddress_v2");
        if (!fn_v2)
            fn_v1 = dlsym(RTLD_DEFAULT, "cuGetProcAddress");
        checked = 1;
    }
    if (fn_v2)
        return ((proc_v2_fn)(uintptr_t)fn_v2)(symbol, pfn, cuda_api_ver, flags, q);
    if (fn_v1) {
        CUresult r = ((proc_v1_fn)(uintptr_t)fn_v1)(symbol, pfn, cuda_api_ver, flags);
        if (q)
            *q = (r == CUDA_SUCCESS && *pfn) ? CU_GET_PROC_ADDRESS_SUCCESS
                                             : CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
        return r;
    }
    *pfn = NULL;
    if (q)
        *q = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    return CUDA_ERROR_NOT_FOUND;
}

#if defined(CUDA_VERSION) && CUDA_VERSION >= 13040
/* Resolved through cuGetProcAddress, never linked, so the worker still loads on a driver
 * without green contexts. */
static int resolve(const char *name, void **fn) {
    CUdriverProcAddressQueryResult q = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    CUresult r = kbox_cu_get_proc_address(name, fn, 13040, CU_GET_PROC_ADDRESS_DEFAULT, &q);
    if (r != CUDA_SUCCESS || q != CU_GET_PROC_ADDRESS_SUCCESS || !*fn) {
        fprintf(stderr, "[worker] exec_side: this driver has no %s (cuGetProcAddress %d, query "
                "%d); a green context needs the CUDA 13.4 API\n", name, (int)r, (int)q);
        return -1;
    }
    return 0;
}

/* A decimal number of at most `max` at *p -> 0 with *p past it, or -1. */
static int parse_uint(const char **p, unsigned long max, unsigned *out) {
    char *end = NULL;
    if (**p < '0' || **p > '9')
        return -1;
    unsigned long n = strtoul(*p, &end, 10);
    if (n > max)
        return -1;
    *out = (unsigned)n;
    *p = end;
    return 0;
}

/* KBOX_WORKER_EXEC_SIDE: "<domain>|any[+supplemental][,sm_count=N][,coschedule=N]" -> 0, or -1
 * when malformed. */
static int parse_exec_side(const char *v, exec_side_t *out) {
    memset(out, 0, sizeof *out);
    const char *p = v;
    if (strncmp(p, "any", 3) == 0) {
        out->domain = EXEC_SIDE_DOMAIN_ANY;
        p += 3;
    } else if (parse_uint(&p, 7, &out->domain) != 0) {
        return -1;
    }
    if (strncmp(p, "+supplemental", 13) == 0) {
        out->supplemental = 1;
        p += 13;
    }
    if (strncmp(p, ",sm_count=", 10) == 0) {
        p += 10;
        if (parse_uint(&p, 4096, &out->sm_count) != 0 || out->sm_count == 0)
            return -1;
    }
    if (strncmp(p, ",coschedule=", 12) == 0) {
        p += 12;
        if (parse_uint(&p, 4096, &out->coschedule) != 0 || out->coschedule == 0)
            return -1;
    }
    return *p == '\0' ? 0 : -1;
}

/* A green context on one locality domain's SMs, made current -> 0, or -1 having said why. */
static int green_context(CUdevice dev, const char *spec, CUcontext *ctx_out) {
    exec_side_t want;
    if (parse_exec_side(spec, &want) != 0) {
        fprintf(stderr, "[worker] exec_side: KBOX_WORKER_EXEC_SIDE=%s is not <domain> or "
                "<domain>+supplemental (or any), with ,sm_count=N and ,coschedule=N\n", spec);
        return -1;
    }
    int any = want.domain == EXEC_SIDE_DOMAIN_ANY;
    unsigned domain = want.domain;
    int domains = 0;
    CU_CHECK_ERR(cuDeviceGetAttribute(&domains, CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT, dev), -1);
    if (any ? domains < 2 : (int)domain >= domains) {
        char what[16];
        if (any)
            snprintf(what, sizeof what, "any");
        else
            snprintf(what, sizeof what, "%u", domain);
        fprintf(stderr, "[worker] exec_side: locality domain %s asked, but this GPU has %d\n",
                what, domains);
        return -1;
    }
    if (any && want.supplemental) {
        fprintf(stderr, "[worker] exec_side: the any domain takes no supplemental SMs\n");
        return -1;
    }
    if (want.supplemental || any) {
        int api = 0;
        CU_CHECK_ERR(cuDriverGetVersion(&api), -1);
        if (api < EXEC_SIDE_SUPPLEMENTAL_API) {
            fprintf(stderr, "[worker] exec_side: the %s need driver API %d (R620), and this "
                    "driver is %d\n", any ? "any domain's SMs" : "supplemental SMs",
                    EXEC_SIDE_SUPPLEMENTAL_API, api);
            return -1;
        }
    }
    get_dev_resource_fn get_resource;
    sm_split_fn split;
    gen_desc_fn gen_desc;
    green_create_fn green_create;
    ctx_from_green_fn from_green;
    green_destroy_fn green_destroy;
    if (resolve("cuDeviceGetDevResource", (void **)&get_resource)
            || resolve("cuDevSmResourceSplit", (void **)&split)
            || resolve("cuDevResourceGenerateDesc", (void **)&gen_desc)
            || resolve("cuGreenCtxCreate", (void **)&green_create)
            || resolve("cuCtxFromGreenCtx", (void **)&from_green)
            || resolve("cuGreenCtxDestroy", (void **)&green_destroy))
        return -1;
    CUdevResource all, group, rest;
    memset(&all, 0, sizeof all);
    memset(&group, 0, sizeof group);
    memset(&rest, 0, sizeof rest);
    CU_CHECK_ERR(get_resource(dev, &all, CU_DEV_RESOURCE_TYPE_SM), -1);
    CU_DEV_SM_RESOURCE_GROUP_PARAMS params;
    memset(&params, 0, sizeof params);
    params.flags = CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID
                   | (want.supplemental ? EXEC_SIDE_SUPPLEMENTAL_SMS : 0);
    params.localityDomainId = domain;
    params.smCount = want.sm_count;        /* 0: every SM of the domain */
    params.coscheduledSmCount = want.coschedule;
    CU_CHECK_ERR(split(&group, 1, &all, &rest, 0, &params), -1);
    if (group.sm.smCount == 0) {
        fprintf(stderr, "[worker] exec_side: locality domain %s split to no SMs\n", spec);
        return -1;
    }
    CUdevResourceDesc desc;
    CU_CHECK_ERR(gen_desc(&desc, &group, 1), -1);
    CUgreenCtx green;
    CU_CHECK_ERR(green_create(&green, desc, dev, CU_GREEN_CTX_DEFAULT_STREAM), -1);
    CUcontext ctx;
    CUresult r = from_green(&ctx, green);
    if (r == CUDA_SUCCESS)
        r = cuCtxSetCurrent(ctx);
    if (r != CUDA_SUCCESS) {
        CU_WARN(r, "[worker] exec_side: the green context on locality domain %s is unusable",
                spec);
        green_destroy(green);
        return -1;
    }
    g_green = green;
    g_green_destroy = green_destroy;
    g_green_sms = group.sm.smCount;
    *ctx_out = ctx;
    if (any)
        fprintf(stderr, "[worker] exec_side: a green context on every locality domain, %u SMs\n",
                group.sm.smCount);
    else
        fprintf(stderr, "[worker] exec_side: a green context on locality domain %u, %u SMs%s\n",
                domain, group.sm.smCount,
                want.supplemental ? " (with the supplemental SMs)" : "");
    return 0;
}

int cu_exec_side_active(void) { return g_green != NULL; }

unsigned cu_exec_side_sm_count(void) { return g_green ? g_green_sms : 0; }

CUresult cu_destroy_context(CUcontext ctx) {
    if (g_green) {
        CUresult rc = g_green_destroy(g_green);
        g_green = NULL;
        return rc;
    }
    if (ctx)
        return cuCtxDestroy(ctx);
    return CUDA_SUCCESS;
}
#else
static int green_context(CUdevice dev, const char *spec, CUcontext *ctx_out) {
    (void)dev;
    (void)ctx_out;
    fprintf(stderr, "[worker] exec_side: built against CUDA < 13.4 headers; "
            "KBOX_WORKER_EXEC_SIDE=%s requires CUDA >= 13.4\n", spec);
    return -1;
}

int cu_exec_side_active(void) { return 0; }

unsigned cu_exec_side_sm_count(void) { return 0; }
#endif

#if !(defined(CUDA_VERSION) && CUDA_VERSION >= 13040)
CUresult cu_destroy_context(CUcontext ctx) {
    if (ctx)
        return cuCtxDestroy(ctx);
    return CUDA_SUCCESS;
}
#endif

char cu_hmm_switch_said[256] =
    "no UVM_INITIALIZE call reached the worker's own ioctl(), so it could not turn that off for itself";

int cu_pageable_allowed(void) {
    const char *allowed = getenv("KBOX_WORKER_PAGEABLE_ACCESS");
    return allowed && strcmp(allowed, "allow") == 0;
}

int cu_device_memory_only(CUdevice dev, CUresult *read_rc) {
    int pageable = 0;
    CUresult rc = cuDeviceGetAttribute(&pageable, CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS, dev);
    *read_rc = rc;
    if (rc == CUDA_SUCCESS && !pageable)
        return 1;
    if (cu_pageable_allowed())
        return 1;
    /* The spawner and the session tell each refusal by the words up to the colon (_worker_spawn.py,
     * _session_worker.py). The first code is said only of a driver that answered, because its
     * readers take it to mean that HMM is on. */
    if (rc == CUDA_SUCCESS) {
        fprintf(stderr, "[worker] refused, pageable_host_memory: the driver of GPU %d lets a kernel "
                "read and write the worker's pageable host memory (pageable memory access, HMM), and "
                "%s. A worker starts only where a kernel reaches device memory alone. Load nvidia_uvm "
                "with uvm_disable_hmm=1, or set KBOX_WORKER_PAGEABLE_ACCESS=allow on a box that runs "
                "only its owner's kernels.\n", (int)dev, cu_hmm_switch_said);
        return 0;
    }
    const char *name = NULL;
    cuGetErrorName(rc, &name);
    fprintf(stderr, "[worker] pageable_access_unknown: the driver of GPU %d does not say whether a "
            "kernel reaches the worker's pageable host memory (%s), and a worker starts only where a "
            "kernel reaches device memory alone. It starts here once the driver answers that a kernel "
            "does not, or with KBOX_WORKER_PAGEABLE_ACCESS=allow on a box that runs only its owner's "
            "kernels.\n", (int)dev, name ? name : "?");
    return 0;
}

int cu_init_device(int ordinal, CUdevice *dev_out, CUcontext *ctx_out) {
    CU_CHECK_ERR(cuInit(0), -1);

    int count = 0;
    CU_CHECK_ERR(cuDeviceGetCount(&count), -1);
    if (ordinal < 0 || ordinal >= count) {
        fprintf(stderr, "cu_init_device: ordinal %d out of range (have %d devices)\n",
                ordinal, count);
        return -1;
    }

    CUdevice dev;
    CU_CHECK_ERR(cuDeviceGet(&dev, ordinal), -1);
    CUresult read_rc = CUDA_SUCCESS;
    if (!cu_device_memory_only(dev, &read_rc))
        return read_rc == CUDA_SUCCESS ? CU_INIT_PAGEABLE_ACCESS : -1;

    CUcontext ctx;
    const char *exec_side = getenv("KBOX_WORKER_EXEC_SIDE");
    if (exec_side && *exec_side) {
        if (green_context(dev, exec_side, &ctx) != 0)
            return -1;
    } else {
        CU_CHECK_ERR(kbox_cu_ctx_create(&ctx, dev), -1);
    }

    *dev_out = dev;
    *ctx_out = ctx;
    return 0;
}

void *kbox_cu_resolve_cached(const char *proc_name, const char *dlsym_name, int cuda_api_ver,
                             void **slot, int *checked) {
    if (*checked)
        return *slot;
    void *fn = NULL;
    const char *sym = dlsym_name ? dlsym_name : proc_name;
    char wrap_name[128];
    if (snprintf(wrap_name, sizeof(wrap_name), "__wrap_%s", sym) < (int)sizeof(wrap_name))
        fn = dlsym(RTLD_DEFAULT, wrap_name);
    if (!fn) {
        CUdriverProcAddressQueryResult q = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
        CUresult r = kbox_cu_get_proc_address(proc_name, &fn, cuda_api_ver,
                                              CU_GET_PROC_ADDRESS_DEFAULT, &q);
        if (r != CUDA_SUCCESS || q != CU_GET_PROC_ADDRESS_SUCCESS || !fn)
            fn = dlsym(RTLD_DEFAULT, sym);
    }
    *slot = fn;
    *checked = 1;
    return fn;
}

typedef CUresult (*kbox_cu_ctx_create_v4_fn)(CUcontext *, CUctxCreateParams *, unsigned, CUdevice);
typedef CUresult (*kbox_cu_ctx_create_v2_fn)(CUcontext *, unsigned, CUdevice);
typedef CUresult (*kbox_cu_func_load_fn)(CUfunction);
typedef CUresult (*kbox_cu_func_is_loaded_fn)(CUfunctionLoadingState *, CUfunction);
typedef CUresult (*kbox_cu_occ_clusters_fn)(int *, CUfunction, const CUlaunchConfig *);
typedef CUresult (*kbox_cu_launch_ex_fn)(const CUlaunchConfig *, CUfunction, void **, void **);
typedef CUresult (*kbox_cu_event_elapsed_fn)(float *, CUevent, CUevent);

CUresult kbox_cu_event_elapsed_time(float *ms, CUevent start, CUevent end) {
    static void *slot_v2 = NULL;
    static int checked_v2 = 0;
    kbox_cu_event_elapsed_fn fn = (kbox_cu_event_elapsed_fn)(uintptr_t)kbox_cu_resolve_cached(
        "cuEventElapsedTime", "cuEventElapsedTime_v2", 12080, &slot_v2, &checked_v2);
    if (!fn) {
        static void *slot_v1 = NULL;
        static int checked_v1 = 0;
        fn = (kbox_cu_event_elapsed_fn)(uintptr_t)kbox_cu_resolve_cached(
            "cuEventElapsedTime", "cuEventElapsedTime", 3020, &slot_v1, &checked_v1);
    }
    return fn ? fn(ms, start, end) : CUDA_ERROR_NOT_SUPPORTED;
}

CUresult kbox_cu_ctx_create(CUcontext *ctx_out, CUdevice dev) {
    static void *slot_v4 = NULL;
    static int checked_v4 = 0;
    kbox_cu_ctx_create_v4_fn fn_v4 =
        (kbox_cu_ctx_create_v4_fn)(uintptr_t)kbox_cu_resolve_cached(
            "cuCtxCreate", "cuCtxCreate_v4", 12050, &slot_v4, &checked_v4);
    if (fn_v4) {
        CUctxCreateParams params;
        memset(&params, 0, sizeof(params));
        return fn_v4(ctx_out, &params, 0, dev);
    }
    static void *slot_v2 = NULL;
    static int checked_v2 = 0;
    kbox_cu_ctx_create_v2_fn fn_v2 =
        (kbox_cu_ctx_create_v2_fn)(uintptr_t)kbox_cu_resolve_cached(
            "cuCtxCreate", "cuCtxCreate_v2", 3020, &slot_v2, &checked_v2);
    if (fn_v2)
        return fn_v2(ctx_out, 0, dev);
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult kbox_cu_func_load(CUfunction f) {
    static void *slot = NULL;
    static int checked = 0;
    kbox_cu_func_load_fn fn = (kbox_cu_func_load_fn)(uintptr_t)kbox_cu_resolve_cached(
        "cuFuncLoad", NULL, 12040, &slot, &checked);
    return fn ? fn(f) : CUDA_ERROR_NOT_SUPPORTED;
}

CUresult kbox_cu_func_is_loaded(CUfunctionLoadingState *state, CUfunction f) {
    static void *slot = NULL;
    static int checked = 0;
    kbox_cu_func_is_loaded_fn fn = (kbox_cu_func_is_loaded_fn)(uintptr_t)kbox_cu_resolve_cached(
        "cuFuncIsLoaded", NULL, 12040, &slot, &checked);
    if (!fn) {
        if (state)
            *state = CU_FUNCTION_LOADING_STATE_UNLOADED;
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    return fn(state, f);
}

CUresult kbox_cu_occupancy_max_active_clusters(int *num_clusters, CUfunction f,
                                               const CUlaunchConfig *cfg) {
    static void *slot = NULL;
    static int checked = 0;
    kbox_cu_occ_clusters_fn fn = (kbox_cu_occ_clusters_fn)(uintptr_t)kbox_cu_resolve_cached(
        "cuOccupancyMaxActiveClusters", NULL, 11080, &slot, &checked);
    return fn ? fn(num_clusters, f, cfg) : CUDA_ERROR_NOT_SUPPORTED;
}

CUresult kbox_cu_launch_kernel_ex(const CUlaunchConfig *cfg, CUfunction f,
                                  void **kernel_params, void **extra) {
    static void *slot = NULL;
    static int checked = 0;
    kbox_cu_launch_ex_fn fn = (kbox_cu_launch_ex_fn)(uintptr_t)kbox_cu_resolve_cached(
        "cuLaunchKernelEx", NULL, 12000, &slot, &checked);
    return fn ? fn(cfg, f, kernel_params, extra) : CUDA_ERROR_NOT_SUPPORTED;
}

int cu_mem_info(size_t *free_out, size_t *total_out) {
    CU_CHECK_ERR(cuMemGetInfo(free_out, total_out), -1);
    return 0;
}
