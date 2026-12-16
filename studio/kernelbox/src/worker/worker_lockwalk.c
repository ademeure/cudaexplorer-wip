/* The way to NCU's lock file inside a confined worker.
 *
 * NCU's library in the worker takes a lock file when a profile begins, after the worker's rule set holds (confine.c).
 * From NCU 2026.4 on it reaches the file by opening each folder of its path in turn, from "/" down, so that no link can
 * lead it elsewhere. It opens each one for reading, though it lists none, and the rule set refuses that for every folder
 * above the profile's run folder. A Landlock rule on "/" would let the worker list every folder of the machine, so no
 * rule grants it.
 *
 * The worker defines open() and openat(), as it defines ioctl() for libcuda (worker_uvm.c). NCU 2026.4's library
 * (libcuda-injection.so) opens "/" with the first and each folder below it with the second. The worker also defines
 * open64() and openat64(), the names the same two calls have in code built for 64-bit file offsets. They need no export
 * flag: libc defines them too, so the linker exports the worker's own by itself.
 *
 * Where a folder above this profile's own lock folder was refused, they open it again as a bare handle (O_PATH). Such a
 * handle can be passed on to openat(), and it can neither read nor list the folder. This gives the worker nothing new:
 * the rule set never governed O_PATH, so any code here could already make one, and the kernel checks every file opened
 * through it as before. A caller that wanted to list such a folder is refused when it lists, not when it opens.
 *
 * Every other open goes on unchanged, and only a worker started with KBOX_WORKER_LOCK_DIR, which the exec wrapper sets
 * for a confined NCU profile alone, ever opens anything twice. What the calls need is looked up once, just before
 * main(), because dlsym() takes the loader's lock, which a thread or a forked child that only opens a file must not wait
 * for. A library's own start-up code may open files before that. It gets the plain system call, and no second try. */
#undef _FORTIFY_SOURCE                  /* its fcntl.h defines these calls itself */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

typedef int open_fn(const char *, int, ...);
typedef int openat_fn(int, const char *, int, ...);

/* Set once by look_up(), and read only after g_looked_up says so, because a library may have started a thread by then.
 * The functions are the definitions that the worker's hide: libc's, or those of a tool loaded in front of it. */
static open_fn *g_next_open, *g_next_open64;
static openat_fn *g_next_openat, *g_next_openat64;
static char g_lock_folder[PATH_MAX];    /* KBOX_WORKER_LOCK_DIR at the worker's start, "" where it is unset */
static atomic_bool g_looked_up;

__attribute__((constructor)) static void look_up(void) {
    const char *folder = getenv("KBOX_WORKER_LOCK_DIR");
    if (folder && folder[0] == '/' && strlen(folder) < sizeof g_lock_folder)
        memcpy(g_lock_folder, folder, strlen(folder) + 1);
    g_next_open = (open_fn *)dlsym(RTLD_NEXT, "open");
    g_next_open64 = (open_fn *)dlsym(RTLD_NEXT, "open64");
    g_next_openat = (openat_fn *)dlsym(RTLD_NEXT, "openat");
    g_next_openat64 = (openat_fn *)dlsym(RTLD_NEXT, "openat64");
    atomic_store(&g_looked_up, g_next_open && g_next_open64 && g_next_openat && g_next_openat64);
}

/* Whether the folder `fd` opens lies above this profile's lock folder, by its real path */
static int is_above_lock_folder(int fd) {
    char link[64], path[PATH_MAX];
    snprintf(link, sizeof link, "/proc/self/fd/%d", fd);
    ssize_t n = readlink(link, path, sizeof path - 1);
    if (n <= 0)
        return 0;
    path[n] = '\0';
    return strcmp(path, "/") == 0 || (strncmp(g_lock_folder, path, (size_t)n) == 0 && g_lock_folder[n] == '/');
}

/* What the caller gets for an open that returned `fd`: the same, or a bare handle where a folder on the way to the
 * lock was refused */
static int or_bare_handle(int fd, int dir, const char *path, int flags) {
    if (fd >= 0 || errno != EACCES || !g_lock_folder[0] || !(flags & O_DIRECTORY)
        || (flags & (O_PATH | O_CREAT | O_ACCMODE)) != O_RDONLY)
        return fd;
    int bare = (int)syscall(SYS_openat, dir, path, O_PATH | O_DIRECTORY | (flags & (O_NOFOLLOW | O_CLOEXEC)), 0);
    if (bare >= 0 && is_above_lock_folder(bare))
        return bare;
    if (bare >= 0)
        close(bare);
    errno = EACCES;
    return -1;
}

/* Reads the mode into `mode`, which a caller passes only where the call may create a file */
#define READ_MODE(flags, mode)                                                 \
    if (((flags) & O_CREAT) || ((flags) & O_TMPFILE) == O_TMPFILE) {           \
        va_list args;                                                          \
        va_start(args, flags);                                                 \
        mode = va_arg(args, mode_t);                                           \
        va_end(args);                                                          \
    }

#define DEFINE_OPEN(name)                                                      \
    int name(const char *path, int flags, ...) {                               \
        mode_t mode = 0;                                                       \
        READ_MODE(flags, mode)                                                 \
        if (!atomic_load(&g_looked_up))                                        \
            return (int)syscall(SYS_openat, AT_FDCWD, path, flags, mode);      \
        return or_bare_handle(g_next_##name(path, flags, mode), AT_FDCWD, path, flags); \
    }

#define DEFINE_OPENAT(name)                                                    \
    int name(int dir, const char *path, int flags, ...) {                      \
        mode_t mode = 0;                                                       \
        READ_MODE(flags, mode)                                                 \
        if (!atomic_load(&g_looked_up))                                        \
            return (int)syscall(SYS_openat, dir, path, flags, mode);           \
        return or_bare_handle(g_next_##name(dir, path, flags, mode), dir, path, flags); \
    }

DEFINE_OPEN(open)
DEFINE_OPEN(open64)
DEFINE_OPENAT(openat)
DEFINE_OPENAT(openat64)
