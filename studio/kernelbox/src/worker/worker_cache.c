#include "worker_state.h"

#include <stdio.h>
#include <string.h>

uint64_t fnv1a(const void *data, size_t len) {
    uint64_t h = FNV_OFFSET;
    const unsigned char *p = data;
    for (size_t i = 0; i < len; i++) {
        h ^= p[i];
        h *= FNV_PRIME;
    }
    return h;
}

/* LRU cache: linear scan is fine for 64 entries.
 * The 64-bit FNV-1a hash is a module's whole identity: a sent cubin whose hash
 * matches a cached entry is not loaded, and a hash-only RUN takes the entry it
 * names. Two different cubins with equal hashes would therefore run the cached
 * one. FNV-1a is not collision-resistant, but only cubins built on purpose to
 * collide can hit this, and each worker serves one session, which could launch
 * any kernel it likes anyway, so this is an accepted limit, not a bug. */
cache_entry_t *cache_find(uint64_t hash) {
    for (int i = 0; i < CACHE_SIZE; i++) {
        if (g_w.cache[i].valid && g_w.cache[i].hash == hash) {
            g_w.cache[i].lru_tick = ++g_w.lru_clock;
            return &g_w.cache[i];
        }
    }
    return NULL;
}

static cache_entry_t *cache_evict_slot(void) {
    /* Find empty slot or LRU entry */
    int lru_idx = 0;
    uint32_t lru_min = UINT32_MAX;
    for (int i = 0; i < CACHE_SIZE; i++) {
        if (!g_w.cache[i].valid) return &g_w.cache[i];
        if (g_w.cache[i].lru_tick < lru_min) {
            lru_min = g_w.cache[i].lru_tick;
            lru_idx = i;
        }
    }
    cache_entry_t *e = &g_w.cache[lru_idx];
    /* Invalidate the fast-path handle if it belonged to the module we are
       about to unload, so a later zero-length RUN cannot reuse a stale func. */
    if (g_w.last_func && (e->func == g_w.last_func || e->module == g_w.last_func_module)) {
        g_w.last_func = NULL;
        g_w.last_func_module = NULL;
    }
    mgpu_forget(e->module);
    la_carveout_reset();                /* before its functions go */
    cuModuleUnload(e->module);
    exec_fits_forget();                 /* a later module may reuse its function handles */
    e->valid = 0;
    e->func = NULL;
    return e;
}

void cache_insert(uint64_t hash, CUmodule module) {
    cache_entry_t *e = cache_find(hash);
    if (e) {
        /* Already cached (shouldn't happen normally, but handle it) */
        if (e->module != module) {
            if (g_w.last_func && e->module == g_w.last_func_module) {
                g_w.last_func = NULL;
                g_w.last_func_module = NULL;
            }
            mgpu_forget(e->module);
            la_carveout_reset();
            cuModuleUnload(e->module);
            exec_fits_forget();
            e->module = module;
            e->func = NULL;
            e->func_name[0] = '\0';
            e->func_name_len = 0;
        }
        return;
    }
    e = cache_evict_slot();
    e->hash = hash;
    e->module = module;
    e->func = NULL;
    e->func_name[0] = '\0';
    e->func_name_len = 0;
    e->lru_tick = ++g_w.lru_clock;
    e->valid = 1;
}

void cache_clear(void) {
    exec_fits_forget();
    /* every function goes with its module (or went with the context, after a reset), and a call
     * on a handle of a destroyed context is not safe, so the list is dropped unseen */
    la_carveout_drop();
    for (int i = 0; i < CACHE_SIZE; i++) {
        if (g_w.cache[i].valid) {
            mgpu_forget(g_w.cache[i].module);
            cuModuleUnload(g_w.cache[i].module);
            g_w.cache[i].valid = 0;
            g_w.cache[i].func = NULL;
        }
    }
    g_w.lru_clock = 0;
    /* Every module is gone, so the zero-length fast-path handle is now dangling.
       context_reset() calls this after cuCtxDestroy — leaving g_w.last_func set
       would let a subsequent fast-path RUN launch a CUfunction from a destroyed
       context (or, after a plain cache flush, an unloaded module). */
    g_w.last_func = NULL;
    g_w.last_func_module = NULL;
}

/* Is the entry's cached function this name's? The entry keeps the name's
 * first 127 bytes, so the length and a hash of the whole name are compared
 * too: a name longer than 127 bytes must not match another that equals its
 * prefix. */
static int cache_func_is(const cache_entry_t *e, const char *func_name) {
    if (!e->func)
        return 0;
    size_t n = strlen(func_name);
    return n == e->func_name_len
        && strncmp(e->func_name, func_name, sizeof(e->func_name) - 1) == 0
        && (n < sizeof(e->func_name) || fnv1a(func_name, n) == e->func_name_hash);
}

static void cache_func_keep(cache_entry_t *e, CUfunction f, const char *func_name) {
    e->func = f;
    strncpy(e->func_name, func_name, sizeof(e->func_name) - 1);
    e->func_name[sizeof(e->func_name) - 1] = '\0';
    e->func_name_len = strlen(func_name);
    e->func_name_hash = fnv1a(func_name, e->func_name_len);
}

/* Look up by hash only (cubin already cached). Returns CUfunction or NULL. */
CUfunction cache_get_func(uint64_t hash, const char *func_name) {
    cache_entry_t *e = cache_find(hash);
    if (!e) return NULL;
    /* If func cached and name matches, skip cuModuleGetFunction */
    if (cache_func_is(e, func_name))
        return e->func;
    CUfunction f = NULL;
    if (cuModuleGetFunction(&f, e->module, func_name) != CUDA_SUCCESS)
        return NULL;
    if (mgpu_function(e->module, f, func_name) != CUDA_SUCCESS) return NULL;
    cache_func_keep(e, f, func_name);
    return f;
}

/* A function of a cached module for LOAD and PHASED, which leave the entry's
 * own cached function (RUN's) as RUN set it: a later RUN then behaves exactly as
 * it would have without them, its fast path and module_of_func included. */
CUfunction cache_peek_func(uint64_t hash, const char *func_name) {
    cache_entry_t *e = cache_find(hash);
    if (!e) return NULL;
    if (cache_func_is(e, func_name))
        return e->func;
    CUfunction f = NULL;
    if (cuModuleGetFunction(&f, e->module, func_name) != CUDA_SUCCESS)
        return NULL;
    if (mgpu_function(e->module, f, func_name) != CUDA_SUCCESS) return NULL;
    return f;
}

/* ── An image's extent ─────────────────────────────────────────────────────
 * cuModuleLoadData takes no length: it reads an ELF or a fatbin by the offsets inside it. So an
 * image is loaded only when every table, section, segment and fatbin entry it names lies inside
 * the len bytes received. Text is PTX, read up to the NUL every receive adds after the image.
 * Each check compares a size with what is left, so no sum can wrap.
 * Not checked: a NOBITS section, whose size is memory and not file bytes; the content of a
 * compressed fatbin entry; and indices and offsets inside sections other than the section names
 * (symbols, relocations, .nv.info records). */

static uint16_t rd16(const unsigned char *p) { return (uint16_t)(p[0] | (p[1] << 8)); }
static uint32_t rd32(const unsigned char *p) { return (uint32_t)rd16(p) | ((uint32_t)rd16(p + 2) << 16); }
static uint64_t rd64(const unsigned char *p) { return (uint64_t)rd32(p) | ((uint64_t)rd32(p + 4) << 32); }

/* Whether [off, off + size) lies inside [0, len); an empty span holds no byte to read. */
static int span_fits(uint64_t off, uint64_t size, uint64_t len) {
    return size == 0 || (off <= len && size <= len - off);
}

#define FATBIN_MAGIC 0xBA55ED50u          /* cudaparsers/src/fatbin.rs */
#define FATBIN_WRAPPER_MAGIC 0x466243B1u
#define OLD_FAT_BINARY_MAGIC 0x1EE55A01u  /* __cudaFatCudaBinary, the fat binary of old toolkits */
#define FATBIN_MAX_ENTRIES 65536u
#define FATBIN_COMPRESSED (0x2000u | 0x8000u)   /* LZ4, ZSTD */
#define ELF_SHT_NOBITS 8u
#define ELF_SHN_XINDEX 0xffffu                 /* e_shstrndx kept in section 0's sh_link */
#define ELF_PN_XNUM 0xffffu                    /* e_phnum kept in section 0's sh_info */

/* NULL when the ELF64 image at p fits len bytes, else why not.
 * The extended forms keep the section count, the section-name index or the program header count
 * in section 0 instead of the ELF header. They are refused, because a loader that takes the
 * header's own value would read tables this check never bounded, and no cubin has the 65,280 or
 * more sections or the 65,535 or more program headers that need them. */
static const char *elf_fits(const unsigned char *p, uint64_t len) {
    if (len < 64) return "an ELF shorter than its 64-byte header";
    if (memcmp(p, "\x7f" "ELF", 4) != 0) return "an ELF that does not start with the ELF magic";
    if (p[4] != 2 || p[5] != 1) return "an ELF that is not 64-bit little-endian";
    uint64_t phoff = rd64(p + 0x20), shoff = rd64(p + 0x28);
    uint64_t phnum = rd16(p + 0x38), shnum = rd16(p + 0x3c), shstrndx = rd16(p + 0x3e);
    if (shnum == 0 && shoff == 0) return "an ELF with no section table";
    if (shnum == 0) return "an ELF with an extended section count";
    if (shstrndx == ELF_SHN_XINDEX) return "an ELF with an extended section-name index";
    if (phnum == ELF_PN_XNUM) return "an ELF with an extended program header count";

    if (rd16(p + 0x3a) != 64) return "an ELF whose section header size is not 64";
    if (shoff > len || shnum > (len - shoff) / 64) return "an ELF whose section table runs past the image";
    if (shstrndx >= shnum) return "an ELF whose section-name table is none of its sections";
    /* Each section's name is read from the section-name table, so that table must lie inside the
     * image whatever its type says, and each name must start inside it. A name that runs past the
     * table's end still stops at the NUL every receive adds after the image. */
    const unsigned char *names = p + shoff + shstrndx * 64;
    uint64_t names_size = rd64(names + 0x20);
    if (!span_fits(rd64(names + 0x18), names_size, len))
        return "an ELF whose section-name table runs past the image";
    for (uint64_t i = 0; i < shnum; i++) {
        const unsigned char *sh = p + shoff + i * 64;
        if (rd32(sh) >= names_size) return "an ELF with a section name past its section-name table";
        if (rd32(sh + 4) != ELF_SHT_NOBITS && !span_fits(rd64(sh + 0x18), rd64(sh + 0x20), len))
            return "an ELF with a section past the image";
    }

    if (phnum) {
        if (rd16(p + 0x36) != 56) return "an ELF whose program header size is not 56";
        if (phoff > len || phnum > (len - phoff) / 56) return "an ELF whose program headers run past the image";
        for (uint64_t i = 0; i < phnum; i++) {
            const unsigned char *ph = p + phoff + i * 56;
            if (!span_fits(rd64(ph + 0x08), rd64(ph + 0x20), len))
                return "an ELF with a segment past the image";
        }
    }
    return NULL;
}

/* NULL when the fatbin at p fits len bytes, else why not. */
static const char *fatbin_fits(const unsigned char *p, uint64_t len) {
    if (len < 16) return "a fatbin shorter than its 16-byte header";
    uint64_t hsize = rd16(p + 6), fat = rd64(p + 8);
    if (hsize < 16 || hsize > len || fat > len - hsize) return "a fatbin whose entries run past the image";
    uint64_t at = hsize, end = hsize + fat;
    for (uint32_t n = 0; at < end; n++) {
        if (n == FATBIN_MAX_ENTRIES) return "a fatbin with too many entries";
        if (end - at < 0x40) return "a fatbin entry header past the fatbin";
        const unsigned char *e = p + at;
        uint64_t ehsize = rd32(e + 4), padded = rd32(e + 8), compressed = rd32(e + 0x10);
        uint64_t flags = rd64(e + 0x28);
        if (ehsize < 0x40) return "a fatbin entry header shorter than 64 bytes";
        if (ehsize > end - at || padded > end - at - ehsize) return "a fatbin entry past the fatbin";
        /* The u32 at 0x10 is a length for every entry, compressed or not, as cudaparsers'
         * scan_entries reads it: when it is set, it must fit the entry's slot. */
        if (compressed > padded) return "a fatbin entry whose compressed size is larger than its slot";
        if (rd16(e) == 2 && !(flags & FATBIN_COMPRESSED)) {   /* an ELF entry, stored whole */
            const char *why = elf_fits(e + ehsize, padded);
            if (why) return why;
        }
        at += ehsize + padded;
    }
    return NULL;
}

/* NULL when cuModuleLoadData may read the image at p, else why not. */
static const char *image_fits(const unsigned char *p, size_t len) {
    if (len >= 4 && memcmp(p, "\x7f" "ELF", 4) == 0) return elf_fits(p, len);
    if (len >= 4 && rd32(p) == FATBIN_MAGIC) return fatbin_fits(p, len);
    if (len >= 4 && rd32(p) == FATBIN_WRAPPER_MAGIC)
        return "a fatbin wrapper, which names its fatbin by address; send the fatbin itself";
    if (len >= 4 && rd32(p) == OLD_FAT_BINARY_MAGIC)
        return "an old-style fat binary, which names its parts by address; send a cubin or a fatbin";
    return NULL;
}

/* The cache entry of a cubin, loading and inserting it on a miss (RUN and
 * LOAD share this, so both fill the one cache). NULL when the load failed,
 * or when the image names bytes it does not hold (image_fits). */
cache_entry_t *cache_load(const char *kernel_data, size_t kernel_data_len) {
    uint64_t hash = fnv1a(kernel_data, kernel_data_len);
    cache_entry_t *e = cache_find(hash);
    if (!e) {
        const char *why = image_fits((const unsigned char *)kernel_data, kernel_data_len);
        if (why) {
            fprintf(stderr, "[worker] refused an image of %zu bytes: %s\n", kernel_data_len, why);
            return NULL;
        }
        CUmodule module = NULL;
        CUresult err = cuModuleLoadData(&module, kernel_data);
        if (err != CUDA_SUCCESS) {
            const char *name = NULL;
            cuGetErrorName(err, &name);
            fprintf(stderr, "[worker] cuModuleLoadData failed: %s\n", name ? name : "?");
            return NULL;
        }
        if (mgpu_module(module, kernel_data) != CUDA_SUCCESS) {
            cuModuleUnload(module);
            return NULL;
        }
        cache_insert(hash, module);
        e = cache_find(hash);
    }
    return e;
}

int load_and_get_func(const char *kernel_data,
                      size_t kernel_data_len,
                      const char *func_name,
                      CUfunction *out_func) {
    cache_entry_t *e = cache_load(kernel_data, kernel_data_len);
    if (!e)
        return -1;

    /* Check func cache */
    if (cache_func_is(e, func_name)) {
        *out_func = e->func;
        return 0;
    }

    if (cuModuleGetFunction(out_func, e->module, func_name) != CUDA_SUCCESS) {
        fprintf(stderr, "[worker] Function '%s' not found\n", func_name);
        return -1;
    }
    if (mgpu_function(e->module, *out_func, func_name) != CUDA_SUCCESS) return -1;
    cache_func_keep(e, *out_func, func_name);
    return 0;
}

/* The module a cached function belongs to (cuModuleGetGlobal needs it). */
CUmodule module_of_func(CUfunction f) {
    for (int i = 0; i < CACHE_SIZE; i++)
        if (g_w.cache[i].valid && g_w.cache[i].func == f) return g_w.cache[i].module;
    return NULL;
}
