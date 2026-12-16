/* The worker turns the driver's HMM off for its own process, and runs a kernel only once the driver confirms it
 * (SECURITY.md, "Kernels and the host's memory").
 *
 * With HMM on, which NVIDIA's open kernel modules turn on wherever Linux supports it, a kernel can read and write
 * every page of the process that runs it, so a person's kernel could take over the worker. NVIDIA's driver takes
 * per-process flags in the UVM_INITIALIZE ioctl that libcuda sends on /dev/nvidia-uvm, and one of them turns pageable
 * access off for that file's address space. libcuda chooses the flags and offers no way to set them, so the worker
 * defines ioctl() and exports it (-Wl,--export-dynamic-symbol=ioctl): libcuda's call reaches this definition first,
 * which adds the bit and passes the call on. After every context it makes, the worker then asks the driver about
 * every /dev/nvidia-uvm file it holds (worker_host_memory_off) and refuses to go on unless each one that is
 * initialised says pageable access is off.
 *
 * The bit, by the nvidia_uvm module's version, as NVIDIA's open-gpu-kernel-modules defines it in
 * kernel-open/nvidia-uvm/uvm_types.h at every branch from 530.30.02 to 621.73.04:
 *   530 to 595  UVM_INIT_FLAGS_DISABLE_HMM, 0x1 (the driver knows the flags 0x3)
 *   610 on      UVM_INIT_FLAGS_DISABLE_PAGEABLE_ACCESS, 0x4 (there 0x1 only stops pageable migrations)
 * No release from 596 to 609 exists. Any other version, an unreadable one and every build but x86-64 get no bit. On
 * a Grace system (ATS, aarch64) the bit makes the driver refuse to register the GPU (uvm_va_space.c), which would
 * turn the worker's named refusal there into a failed start. Without a bit, the check decides, as it does
 * everywhere: on a driver with HMM off every file says 0 anyway, and with it on the worker refuses.
 *
 * Builds against the fake driver (tests/phased_fake/fakecuda.c) define KBOX_UVM_FAKE, and then a file of the fake's
 * own stands for /dev/nvidia-uvm and for the module's version, and the fake answers the UVM ioctls made on it. No
 * real build defines it. */
#include "worker_state.h"

#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

/* From open-gpu-kernel-modules kernel-open/: nvidia-uvm/uvm_linux_ioctl.h (UVM_INITIALIZE), nvidia-uvm/uvm_ioctl.h
 * (UVM_PAGEABLE_MEM_ACCESS is UVM_IOCTL_BASE(39), which is 39 on Linux) and common/inc/nvstatuscodes.h, the same in
 * every release from 530 to 621. A UVM ioctl returns 0 and puts the driver's status in rm_status. */
#define UVM_INITIALIZE 0x30000001ul
#define UVM_PAGEABLE_MEM_ACCESS 39ul
#define NV_ERR_ILLEGAL_ACTION 0x16u     /* the file is not initialised yet */
#define NV_ERR_INVALID_ARGUMENT 0x1fu   /* a flag this driver does not know; the driver resets the file */
typedef struct { uint64_t flags; uint32_t rm_status; } uvm_initialize_params_t;
typedef struct { uint8_t pageable_mem_access; uint32_t rm_status; } uvm_pageable_mem_access_params_t;

static const char UVM_DEV[] = "/dev/nvidia-uvm";

#ifdef KBOX_UVM_FAKE
const char *fake_uvm_path(const char *path);
int fake_uvm_ioctl(int fd, unsigned long request, void *arg);
#define UVM_PATH(path) fake_uvm_path(path)
#define next_ioctl fake_uvm_ioctl
#else
#define UVM_PATH(path) (path)
/* The ioctl() this definition hides: libc's, or that of a tool put in front of it. */
static int next_ioctl(int fd, unsigned long request, void *arg) {
    static int (*next)(int, unsigned long, ...);
    int (*fn)(int, unsigned long, ...) = __atomic_load_n(&next, __ATOMIC_ACQUIRE);
    if (!fn) {
        fn = (int (*)(int, unsigned long, ...))dlsym(RTLD_NEXT, "ioctl");
        if (!fn)
            return (int)syscall(SYS_ioctl, fd, request, arg);
        __atomic_store_n(&next, fn, __ATOMIC_RELEASE);
    }
    return fn(fd, request, arg);
}
#endif

/* Whether `fd` is a /dev/nvidia-uvm file: the same device, through any node of it, or the same file. */
static int is_uvm(int fd) {
    struct stat dev, st;
    if (stat(UVM_PATH(UVM_DEV), &dev) != 0 || fstat(fd, &st) != 0)
        return 0;
    if (S_ISCHR(dev.st_mode))
        return S_ISCHR(st.st_mode) && st.st_rdev == dev.st_rdev;
    return st.st_dev == dev.st_dev && st.st_ino == dev.st_ino;
}

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static int g_chosen;                    /* whether g_bit is decided, at the first UVM_INITIALIZE */
static uint64_t g_bit;                  /* the bit every UVM_INITIALIZE of this process gets, 0 for none */
static char g_no_bit[200];              /* why g_bit is 0, where it is */
static char g_version[32];              /* nvidia_uvm's version, "" where it could not be read */
#define PASSED_MAX 16
static int g_passed[PASSED_MAX];        /* the files the driver initialised through ioctl() below */
static uint64_t g_passed_bit[PASSED_MAX];   /* the bit each of them holds: g_bit, or 0 where the driver refused it */
static int g_n_passed;

/* The bit for this driver, or 0 with g_no_bit saying why */
static uint64_t choose_bit(void) {
#if defined(__x86_64__)
    static const char UVM_VERSION[] = "/sys/module/nvidia_uvm/version";
    FILE *f = fopen(UVM_PATH(UVM_VERSION), "re");
    if (!f) {
        snprintf(g_no_bit, sizeof g_no_bit, "the worker could not turn that off for itself, because it could not "
                 "read nvidia_uvm's version from %s (%s)", UVM_VERSION, strerror(errno));
        return 0;
    }
    if (!fgets(g_version, sizeof g_version, f))
        g_version[0] = 0;
    fclose(f);
    g_version[strcspn(g_version, " \n")] = 0;
    int major = atoi(g_version);
    uint64_t bit = major >= 530 && major <= 595 ? 0x1 : major >= 610 ? 0x4 : 0;
    if (!bit)
        snprintf(g_no_bit, sizeof g_no_bit, "the worker could not turn that off for itself, because it knows no "
                 "switch for nvidia_uvm %s (it knows 530 to 595 and 610 on)", g_version);
    return bit;
#else
    snprintf(g_no_bit, sizeof g_no_bit, "the worker sets no switch of its own on this architecture, where a GPU can "
             "also reach host memory through ATS (Grace), which no switch turns off");
    return 0;
#endif
}

/* Why the switch did not hold for the file the driver initialised as g_passed[i], into `out` */
static void passed_said(int i, char *out, size_t size) {
    if (g_passed_bit[i])
        snprintf(out, size, "the worker's own switch (UVM_INITIALIZE bit %#llx for nvidia_uvm %s) did not turn that "
                 "off", (unsigned long long)g_passed_bit[i], g_version);
    else if (g_bit)
        snprintf(out, size, "nvidia_uvm %s refused the worker's own switch (UVM_INITIALIZE bit %#llx)", g_version,
                 (unsigned long long)g_bit);
    else
        snprintf(out, size, "%s", g_no_bit);
}

/* libcuda's ioctl() calls reach this one first. All but UVM_INITIALIZE on /dev/nvidia-uvm go on unchanged. That one
 * gets this process's bit, and libcuda sees its own flags back. A driver that refuses the call with the bit resets
 * the file, so that call is made again as libcuda made it: CUDA then starts where HMM is off, and
 * worker_host_memory_off refuses wherever it is on. A later file still gets the bit, since the driver may have
 * refused that one call for another reason (flags that differ from the file's first initialise). */
int ioctl(int fd, unsigned long request, ...) {
    va_list args;
    va_start(args, request);
    void *arg = va_arg(args, void *);   /* the third argument, read whatever the request, as glibc's ioctl() does */
    va_end(args);
    if (request != UVM_INITIALIZE || !arg || !is_uvm(fd))
        return next_ioctl(fd, request, arg);
    pthread_mutex_lock(&g_lock);
    if (!g_chosen) {
        g_bit = choose_bit();
        g_chosen = 1;
    }
    uvm_initialize_params_t *p = arg;
    uint64_t asked = p->flags, held = g_bit;
    p->flags = asked | held;
    int rc = next_ioctl(fd, request, arg);
    if (held && rc == 0 && p->rm_status == NV_ERR_INVALID_ARGUMENT) {
        held = 0;
        p->flags = asked;
        rc = next_ioctl(fd, request, arg);
    }
    if (rc == 0 && p->rm_status == 0 && g_n_passed < PASSED_MAX) {
        g_passed_bit[g_n_passed] = held;
        g_passed[g_n_passed++] = fd;
        if (g_n_passed == 1)            /* the device attribute follows the process's first file (cuda_check.c) */
            passed_said(0, cu_hmm_switch_said, sizeof cu_hmm_switch_said);
    }
    p->flags = asked;
    pthread_mutex_unlock(&g_lock);
    return rc;
}

/* Why the switch did not hold for the file `fd`, for the refusal that names it */
static const char *file_said(int fd) {
    static char said[256];
    for (int i = 0; i < g_n_passed; i++)
        if (g_passed[i] == fd) {
            passed_said(i, said, sizeof said);
            return said;
        }
    return g_chosen ? "that file was initialised without passing the worker's own ioctl(), so its switch never "
                      "reached it"
                    : cu_hmm_switch_said;
}

int worker_host_memory_off(int say) {
    int open_fd = -1, initialised = 0;
    char unknown[160] = "";
    DIR *d = opendir("/proc/self/fd");
    if (!d)
        snprintf(unknown, sizeof unknown, "/proc/self/fd could not be listed: %s", strerror(errno));
    for (struct dirent *e; d && (e = readdir(d));) {
        int fd = atoi(e->d_name);
        if (e->d_name[0] == '.' || fd == dirfd(d) || !is_uvm(fd))
            continue;
        uvm_pageable_mem_access_params_t q = {0, 0};
        int rc = next_ioctl(fd, UVM_PAGEABLE_MEM_ACCESS, &q);
        if (rc == 0 && q.rm_status == NV_ERR_ILLEGAL_ACTION)
            continue;                   /* never initialised: its first UVM_INITIALIZE passes ioctl() above */
        if (rc != 0)
            snprintf(unknown, sizeof unknown, "its /dev/nvidia-uvm file %d answered UVM_PAGEABLE_MEM_ACCESS with "
                     "%s", fd, strerror(errno));
        else if (q.rm_status)
            snprintf(unknown, sizeof unknown, "its /dev/nvidia-uvm file %d answered UVM_PAGEABLE_MEM_ACCESS with "
                     "status %#x", fd, q.rm_status);
        else if (q.pageable_mem_access && open_fd < 0)
            open_fd = fd;
        initialised += rc == 0 && !q.rm_status;
    }
    if (d)
        closedir(d);
    /* A file the driver initialised through ioctl() above must still be found. Where none was (a host without
     * nvidia_uvm, such as WSL2's), no file holds the driver's HMM, and cu_device_memory_only's read decides. */
    if (open_fd < 0 && !unknown[0] && !initialised && g_n_passed)
        snprintf(unknown, sizeof unknown, "none of the %d /dev/nvidia-uvm files initialised through the worker's "
                 "ioctl() was found among its open files", g_n_passed);
    if (open_fd < 0 && !unknown[0]) {
        char brief[96] = "no switch";   /* what the switch did, for the start line */
        int held = 0;
        for (int i = 0; i < g_n_passed; i++)
            held += g_passed_bit[i] != 0;
        if (held)
            snprintf(brief, sizeof brief, "UVM_INITIALIZE bit %#llx for nvidia_uvm %s", (unsigned long long)g_bit,
                     g_version);
        else if (g_bit && g_n_passed)
            snprintf(brief, sizeof brief, "no switch: nvidia_uvm %s refused bit %#llx", g_version,
                     (unsigned long long)g_bit);
        if (say && initialised)
            fprintf(stderr, "[worker] starting: the driver says no kernel reaches the worker's host memory, on %d "
                    "UVM file%s (%s)\n", initialised, initialised == 1 ? "" : "s", brief);
        else if (say)
            fprintf(stderr, "[worker] starting: the worker holds no initialised /dev/nvidia-uvm file, so the "
                    "driver's HMM reaches none of its memory\n");
        return 1;
    }
    if (cu_pageable_allowed())
        return 1;
    /* The spawner and the session tell each refusal by the words up to the colon (_worker_spawn.py,
     * _session_worker.py), as for cu_device_memory_only's. */
    if (open_fd >= 0) {
        fprintf(stderr, "[worker] refused, pageable_host_memory: the driver lets a kernel read and write the "
                "worker's pageable host memory (pageable memory access, HMM) through its /dev/nvidia-uvm file %d, "
                "and %s. A worker runs a kernel only where a kernel reaches device memory alone. Load nvidia_uvm "
                "with uvm_disable_hmm=1, or set KBOX_WORKER_PAGEABLE_ACCESS=allow on a box that runs only its "
                "owner's kernels.\n", open_fd, file_said(open_fd));
        return 0;
    }
    fprintf(stderr, "[worker] pageable_access_unknown: the driver does not say whether a kernel reaches the "
            "worker's pageable host memory (%s), and a worker runs a kernel only where a kernel reaches device "
            "memory alone. It runs one here once the driver answers that a kernel does not, or with "
            "KBOX_WORKER_PAGEABLE_ACCESS=allow on a box that runs only its owner's kernels.\n", unknown);
    return -1;
}
