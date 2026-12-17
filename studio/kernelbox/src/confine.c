/* The worker's Landlock rule set and system call filter, applied once the worker is ready to serve, and the
 * exec wrapper that puts NCU or compute-sanitizer, and the worker it starts, under a rule set before the tool
 * starts (kbox_confine_exec).
 *
 * Every client's kernel runs in this process, and so does any host code a request makes it run (a
 * module load, the driver's work for a launch). From the moment the worker is ready, the rule set
 * leaves it the files the CUDA driver needs after that moment and nothing else:
 *   - read, write and device ioctl on every /dev entry whose name starts with "nvidia", because a
 *     context reset (worker_arena.c context_reset) and a helper-GPU context (multigpu.c) open the
 *     device nodes again;
 *   - read and write on /dev/null, and read on /dev/urandom (worker_l2.c ensure_scratch);
 *   - read beneath /usr, /lib, /lib64, /etc, /proc and /sys, beneath CUDA_HOME, and beneath the folder
 *     of every file the worker has mapped executable (its own binary, libcuda, libnvrtc), so the
 *     driver's topology reads and its later library loads (the PTX JIT library, NVRTC's builtins)
 *     keep working wherever those libraries are installed;
 *   - read and write beneath CUDA_MPS_PIPE_DIRECTORY, the empty private folder the spawner names unless
 *     the host named its own MPS folder;
 *   - read, write and create beneath the folder of CUDA_COREDUMP_FILE, only when that is set;
 *   - read beneath KBOX_WORKER_TOOL_DIR, the private run folder the exec wrapper sets for a worker under
 *     a tool. Only an NCU profile gets KBOX_WORKER_LOCK_DIR, where the library in the worker may also
 *     write, make and remove lock files. The worker cannot rewrite the tool's other files or replace its
 *     socket. Landlock does not govern a chmod, so it can still change an entry's mode there.
 * Nothing else may be opened, listed, made, removed, renamed, linked or executed, no TCP port may be
 * bound or connected, no signal may be sent to a process outside the worker, and no abstract UNIX
 * socket outside it may be reached. Landlock does not govern an O_PATH open, whose handle can neither read
 * nor list, and NCU's library gets such handles on the way to its lock (worker_lockwalk.c). A grant never holds the server's home folder, /tmp or the server's
 * TMPDIR. A worker under a tool has its run folder for HOME and TMPDIR, so the wrapper keeps the server's
 * values in KBOX_SERVER_HOME and KBOX_SERVER_TMPDIR, with "none" for each unset or empty value. Descriptors
 * the worker opened before this point (its socket, the fits file, the driver's own) and those its parent
 * sends later (the arenas) keep the rights they were opened with.
 *
 * Right after the rule set applies, a seccomp filter makes every thread of the worker unable to make a
 * socket or a socket pair, connect, bind or listen, or use io_uring, whose requests can make and connect
 * a socket without those calls: each fails with EPERM. The rule set leaves a UNIX socket reached by its
 * path, every UDP socket and a socket pair open, and a ready worker needs none of them. The sockets it
 * already holds keep working: it accepts its parent's connection on its listening socket, and receives
 * its arenas and sends its replies with recvmsg and sendmsg, which the filter leaves open.
 *
 * KBOX_WORKER_CONFINE says how, by exact word (kernelbox/_worker_ipc.py _confine_word):
 *   off       nothing changes, and nothing is printed;
 *   on        the default: the rule set where the kernel has Landlock version 6 or later (Linux 6.12),
 *             then the filter. Where the rule set cannot be applied, one stderr line says so and the
 *             worker goes on unconfined, as on Modal, whose sandbox has no Landlock; where every thread
 *             was refused from version 8, or only the filter cannot be installed, the worker serves with
 *             what applied, and its one confined line says what did not;
 *   required  the rule set on every thread, which needs Landlock version 8, and the filter, or the
 *             worker does not start (KBOX_EXIT_CONFINE_REFUSED).
 * Under "on", if the worker cannot grant access to ncu's lock folder, it says why and omits just
 * that grant. Nothing is enforced until landlock_restrict_self succeeds.
 * Below version 8 only this thread and the threads it starts later are confined. From version 8
 * (LANDLOCK_RESTRICT_SELF_TSYNC) the threads the driver started at cuInit are confined too.
 *
 * A worker under NCU or compute-sanitizer gets the same word, and a second, outer layer. The spawner starts
 * the tool through this binary's exec wrapper, `kbox_worker_daemon --confine-exec RUN_DIR ... -- TOOL...`
 * (kbox_confine_exec), which applies a rule set to itself and then execs the tool, so the tool and the
 * worker it starts hold that rule set from their first instruction. Its grants are the worker's, with
 * execute added beneath /usr, /lib, /lib64, /bin, CUDA_HOME, the code folders and the tool's install
 * folder, the listing of every folder beneath /dev (the worker lists /dev again to build its own rule set
 * inside this one), everything but executing in the run folder (the tool's TMPDIR, HOME and working folder,
 * which holds the worker's socket), and files written in the report folders the spawner names. Both layers
 * open ncu's lock folder, RUN_DIR/nvidia/nsight_compute, without following a link (add_lock_folder).
 * The spawner makes it for this profile alone. ncu opens its mode to everyone, so RUN_DIR's 0700 keeps
 * other Unix users out, and their own rule sets keep other workers out. Once the layer holds, the wrapper
 * leaves an empty file, RUN_DIR/.kbox-confined (CONFINED_MARK), by which the spawner knows that ncu wrote
 * its own logs in the run folder alone. A server whose TMPDIR or HOME lies beneath /dev gets no outer layer,
 * and its line says why. The outer layer has no system
 * call filter, because each tool's front end and the library it injects into the worker reach each other
 * over a socket as they start. Once the worker is ready it applies its own rule set and filter inside the
 * outer layer, as every worker does. It can then write neither the report nor anything in the run folder
 * outside ncu's lock folder. Under "required" the wrapper starts no tool without the outer layer
 * (KBOX_EXIT_CONFINE_REFUSED). Under "on" it says once that it goes on without it and gives the worker
 * "off", so the worker says nothing more of it. A tool without the outer layer keeps its own OOM
 * score, none of the --env settings, which only a confined tool needs, and the TMPDIR, HOME and working
 * folder it was started with. The one thing that cannot be put back is no-new-privileges where
 * landlock_restrict_self fails right after it, for any reason (apply_rule_set). */
#define _GNU_SOURCE
#include "confine.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

/* The kernel's values (include/uapi/linux/landlock.h and linux/prctl.h), defined here when the headers
 * the worker builds with are older than the kernel it runs on. The system call numbers are the same on
 * every architecture. */
#ifndef __NR_landlock_create_ruleset
#define __NR_landlock_create_ruleset 444
#endif
#ifndef __NR_landlock_add_rule
#define __NR_landlock_add_rule 445
#endif
#ifndef __NR_landlock_restrict_self
#define __NR_landlock_restrict_self 446
#endif
#ifndef __NR_io_uring_setup
#define __NR_io_uring_setup 425
#define __NR_io_uring_enter 426
#define __NR_io_uring_register 427
#endif
#ifndef __NR_openat2
#define __NR_openat2 437
#endif
#ifndef PR_SET_NO_NEW_PRIVS
#define PR_SET_NO_NEW_PRIVS 38
#endif
#ifndef LANDLOCK_CREATE_RULESET_VERSION
#define LANDLOCK_CREATE_RULESET_VERSION (1U << 0)
#endif
#ifndef LANDLOCK_RESTRICT_SELF_TSYNC
#define LANDLOCK_RESTRICT_SELF_TSYNC (1U << 3)          /* version 8 */
#endif
#ifndef LANDLOCK_ACCESS_FS_EXECUTE                      /* version 1: bits 0 to 12 */
#define LANDLOCK_ACCESS_FS_EXECUTE (1ULL << 0)
#define LANDLOCK_ACCESS_FS_WRITE_FILE (1ULL << 1)
#define LANDLOCK_ACCESS_FS_READ_FILE (1ULL << 2)
#define LANDLOCK_ACCESS_FS_READ_DIR (1ULL << 3)
#define LANDLOCK_ACCESS_FS_REMOVE_DIR (1ULL << 4)
#define LANDLOCK_ACCESS_FS_REMOVE_FILE (1ULL << 5)
#define LANDLOCK_ACCESS_FS_MAKE_CHAR (1ULL << 6)
#define LANDLOCK_ACCESS_FS_MAKE_DIR (1ULL << 7)
#define LANDLOCK_ACCESS_FS_MAKE_REG (1ULL << 8)
#define LANDLOCK_ACCESS_FS_MAKE_SOCK (1ULL << 9)
#define LANDLOCK_ACCESS_FS_MAKE_FIFO (1ULL << 10)
#define LANDLOCK_ACCESS_FS_MAKE_BLOCK (1ULL << 11)
#define LANDLOCK_ACCESS_FS_MAKE_SYM (1ULL << 12)
#endif
#ifndef LANDLOCK_ACCESS_FS_REFER
#define LANDLOCK_ACCESS_FS_REFER (1ULL << 13)           /* version 2 */
#endif
#ifndef LANDLOCK_ACCESS_FS_TRUNCATE
#define LANDLOCK_ACCESS_FS_TRUNCATE (1ULL << 14)        /* version 3 */
#endif
#ifndef LANDLOCK_ACCESS_FS_IOCTL_DEV
#define LANDLOCK_ACCESS_FS_IOCTL_DEV (1ULL << 15)       /* version 5 */
#endif
#ifndef LANDLOCK_ACCESS_NET_BIND_TCP                    /* version 4 */
#define LANDLOCK_ACCESS_NET_BIND_TCP (1ULL << 0)
#define LANDLOCK_ACCESS_NET_CONNECT_TCP (1ULL << 1)
#endif
#ifndef LANDLOCK_SCOPE_ABSTRACT_UNIX_SOCKET             /* version 6 */
#define LANDLOCK_SCOPE_ABSTRACT_UNIX_SOCKET (1ULL << 0)
#define LANDLOCK_SCOPE_SIGNAL (1ULL << 1)
#endif
/* LANDLOCK_RULE_PATH_BENEATH, an enum in linux/landlock.h, so no #ifndef can see it */
#define RULE_PATH_BENEATH 1

/* The rule set is applied only from version 6, and every file right of versions 1 to 8 is one of
 * bits 0 to 15 (versions 6 to 8 added none), so it handles all 16: each is refused unless a rule
 * grants it. A right a later version adds is not handled, as it would not be on an older kernel. */
#define MIN_ABI 6
/* "required" confines every thread, the ones the CUDA driver started at cuInit included, which
 * landlock_restrict_self does from version 8 (LANDLOCK_RESTRICT_SELF_TSYNC) */
#define REQUIRED_ABI 8
#define HANDLED_FS ((1ULL << 16) - 1)
#define HANDLED_NET (LANDLOCK_ACCESS_NET_BIND_TCP | LANDLOCK_ACCESS_NET_CONNECT_TCP)
#define HANDLED_SCOPES (LANDLOCK_SCOPE_ABSTRACT_UNIX_SOCKET | LANDLOCK_SCOPE_SIGNAL)

#define READ_TREE (LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_READ_DIR)
/* the code folders of the exec wrapper's outer layer, from which its tool starts programs (ncu's launcher
 * script, the worker) */
#define READ_EXEC (READ_TREE | LANDLOCK_ACCESS_FS_EXECUTE)
#define DEVICE (LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_WRITE_FILE | LANDLOCK_ACCESS_FS_IOCTL_DEV)
/* files written beneath a folder: a coredump's folder, a tool's report folder */
#define WRITE_FILES (READ_TREE | LANDLOCK_ACCESS_FS_WRITE_FILE | LANDLOCK_ACCESS_FS_MAKE_REG | \
                     LANDLOCK_ACCESS_FS_TRUNCATE | LANDLOCK_ACCESS_FS_REMOVE_FILE)
/* ncu's lock folder: lock files read, written, made and removed, as ncu does there unconfined; no folder, link or
 * socket is made there */
#define LOCKS (READ_TREE | LANDLOCK_ACCESS_FS_WRITE_FILE | LANDLOCK_ACCESS_FS_MAKE_REG | \
               LANDLOCK_ACCESS_FS_TRUNCATE | LANDLOCK_ACCESS_FS_REMOVE_FILE)
/* a tool's run folder in the outer layer: everything a program does in a temporary folder of its own, but
 * executing, device ioctls and making device nodes; the worker's own rule set gives it READ_TREE there */
#define RUN_FOLDER (HANDLED_FS & ~(LANDLOCK_ACCESS_FS_EXECUTE | LANDLOCK_ACCESS_FS_IOCTL_DEV | \
                                   LANDLOCK_ACCESS_FS_MAKE_CHAR | LANDLOCK_ACCESS_FS_MAKE_BLOCK))
/* the rights a rule on a file (not a folder) may carry; the kernel refuses any other there */
#define FILE_RIGHTS (LANDLOCK_ACCESS_FS_EXECUTE | LANDLOCK_ACCESS_FS_WRITE_FILE | \
                     LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_TRUNCATE | LANDLOCK_ACCESS_FS_IOCTL_DEV)

/* The architecture the filter's system call numbers belong to (linux/audit.h); a machine with none
 * here gets no filter, which "required" refuses and "on" says. */
#if defined(__x86_64__)
#define FILTER_ARCH AUDIT_ARCH_X86_64
#elif defined(__aarch64__)
#define FILTER_ARCH AUDIT_ARCH_AARCH64
#endif

/* struct landlock_ruleset_attr and struct landlock_path_beneath_attr, by our own names, because headers
 * older than version 6 have no ``scoped`` field */
struct kbox_ruleset_attr {
    uint64_t handled_access_fs;
    uint64_t handled_access_net;
    uint64_t scoped;
};
struct kbox_path_beneath {
    uint64_t allowed_access;
    int32_t parent_fd;
} __attribute__((packed));
/* struct open_how and RESOLVE_NO_SYMLINKS (linux/openat2.h), by our own names, for headers older than openat2 */
struct kbox_open_how {
    uint64_t flags, mode, resolve;
};
#define KBOX_RESOLVE_NO_SYMLINKS 0x04
/* The empty file the exec wrapper leaves in its run folder once the outer layer holds (_worker_spawn._CONFINED_MARK) */
#define CONFINED_MARK ".kbox-confined"

struct confine {
    int ruleset;
    long abi;                          /* the kernel's Landlock version */
    int every_thread;                  /* the rule set holds every thread (version 8), not only this one */
    char tsync_said[96];               /* why "on" was refused every thread, for the confined line */
    /* the real paths no grant may hold; "" when unset or missing */
    char home[PATH_MAX], tmp[PATH_MAX], tmpdir[PATH_MAX];
    char why[512];                     /* why the rule set or the filter could not be applied */
};

/* What the exec wrapper's outer layer grants beyond the worker's rule set, and the settings only a tool under
 * it gets (kbox_confine_exec). */
#define TOOL_MAX_FOLDERS 8
struct tool_grants {
    const char *exec_folders[TOOL_MAX_FOLDERS];     /* read and execute beneath: /bin, the tool's install */
    const char *write_folders[TOOL_MAX_FOLDERS];    /* files written beneath: the report or log folder */
    const char *lock_folder;                        /* ncu's lock folder (LOCKS, add_lock_folder), or NULL */
    char *env[TOOL_MAX_FOLDERS];                    /* NAME=VALUE, set only once the outer layer holds */
    int n_exec, n_write, n_env;
};

/* The noun of the one line that says a rule set was not applied: the worker's own, or the outer layer of
 * the exec wrapper, which holds the tool and the worker it starts. */
static const char WORKER[] = "worker", TOOL_RUN[] = "NCU or compute-sanitizer run";

__attribute__((format(printf, 2, 3)))
static int say_why(struct confine *c, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(c->why, sizeof c->why, fmt, ap);
    va_end(ap);
    return -1;
}

static void real_or_empty(const char *path, char *out) {
    if (!path || path[0] != '/' || !realpath(path, out))
        out[0] = '\0';
}

/* Use the value the exec wrapper kept, including "none". If the tool drops ``server_name`` altogether,
 * falling back to ``name`` makes add_path refuse the grant on the run folder. */
static const char *server_folder(const char *server_name, const char *name) {
    const char *kept = getenv(server_name);
    return kept ? kept : getenv(name);
}

/* Whether ``root`` is ``path`` or a folder above it. */
static int holds(const char *root, const char *path) {
    size_t n = strlen(root);
    return path[0] && strncmp(root, path, n) == 0 && (path[n] == '\0' || path[n] == '/');
}

/* An optional grant can be omitted only when the path is missing. */
static int missing(void) {
    return errno == ENOENT || errno == ENOTDIR;
}

/* Grant ``want`` beneath the file ``fd`` opens (O_PATH), whose real path is ``real``, or on it alone when it
 * is not a folder (then only the rights a file rule may carry), and close ``fd``. -> 0, or -1 with c->why set. */
static int add_rule(struct confine *c, int fd, const char *real, uint64_t want) {
    struct stat st;
    if (fstat(fd, &st) != 0) {
        int err = errno;
        close(fd);
        return say_why(c, "fstat failed (%s) for %s", strerror(err), real);
    }
    struct kbox_path_beneath rule = {
        .allowed_access = S_ISDIR(st.st_mode) ? want : (want & FILE_RIGHTS),
        .parent_fd = fd,
    };
    long rc = syscall(__NR_landlock_add_rule, c->ruleset, RULE_PATH_BENEATH, &rule, 0);
    int err = errno;
    close(fd);
    if (rc != 0)
        return say_why(c, "landlock_add_rule failed (%s) for %s", strerror(err), real);
    return 0;
}

/* Under "required" a folder named by --exec-dir must still be a folder when we open it. Optional
 * paths may be absent. A rule on a file grants only the rights a file may carry. */
static int add_path(struct confine *c, const char *path, uint64_t want, int need_dir) {
    char real[PATH_MAX];
    const char *flag = need_dir ? "--exec-dir " : "";
    if (!path || path[0] != '/')
        return need_dir ? say_why(c, "--exec-dir needs an absolute folder path") : 0;
    if (!realpath(path, real))
        return !need_dir && missing() ? 0 : say_why(c, "realpath failed (%s) for %s%s", strerror(errno), flag, path);
    const char *blocked = strcmp(real, "/") == 0 ? "/" : holds(real, c->home) ? "HOME" :
                          holds(real, c->tmp) ? "/tmp" : holds(real, c->tmpdir) ? "TMPDIR" : NULL;
    if (blocked)
        return say_why(c, "a grant would reach %s through %s%s", blocked, flag, path);
    int fd = open(real, O_PATH | O_CLOEXEC | (need_dir ? O_DIRECTORY : 0));
    if (fd < 0)
        return !need_dir && missing() ? 0 : say_why(c, "open failed (%s) for %s%s", strerror(errno), flag, real);
    return add_rule(c, fd, real, want);
}

static int add_beneath(struct confine *c, const char *path, uint64_t want) {
    return add_path(c, path, want, 0);
}

/* The wrapper and the worker each check ncu's private lock folder. The worker must never grant LOCKS on
 * the run folder itself. Open the checked path without following even a link put there after realpath. */
static int add_lock_folder(struct confine *c, const char *path) {
    char real[PATH_MAX], run[PATH_MAX];
    if (!path)
        return 0;
    if (path[0] != '/')
        return say_why(c, "ncu's lock folder needs an absolute path, got %s", path);
    if (!realpath(path, real))
        return say_why(c, "realpath failed (%s) for ncu's lock folder %s", strerror(errno), path);
    if (strcmp(real, path) != 0)
        return say_why(c, "ncu's lock folder is reached through a link from %s to %s", path, real);
    if (holds(real, c->home) || holds(real, c->tmp) || holds(real, c->tmpdir))
        return say_why(c, "ncu's lock folder would reach HOME, /tmp or TMPDIR through %s", real);
    real_or_empty(getenv("KBOX_WORKER_TOOL_DIR"), run);
    if (!run[0] || !holds(run, real) || strcmp(run, real) == 0)
        return say_why(c, "ncu's lock folder %s must be inside KBOX_WORKER_TOOL_DIR", real);
    struct kbox_open_how how = {O_PATH | O_DIRECTORY | O_CLOEXEC, 0, KBOX_RESOLVE_NO_SYMLINKS};
    int fd = (int)syscall(__NR_openat2, AT_FDCWD, real, &how, sizeof how);
    if (fd < 0 && (errno == ENOSYS || errno == EPERM))
        return say_why(c, "the kernel or its sandbox refused openat2 (%s) for ncu's lock folder %s",
                       strerror(errno), real);
    if (fd < 0)
        return say_why(c, "openat2 without following links failed (%s) for ncu's lock folder %s",
                       strerror(errno), real);
    return add_rule(c, fd, real, LOCKS);
}

/* ``code`` beneath the folder of every regular file this process has mapped executable: its own binary,
 * the dynamic loader, libc, libcuda and libnvrtc. Those folders hold what the driver and NVRTC load later
 * (libnvidia-ptxjitcompiler beside libcuda, libnvrtc-builtins beside libnvrtc), wherever they are
 * installed: on a self-host install, the release's bin and cuda/lib64. */
static int add_code_folders(struct confine *c, uint64_t code) {
    FILE *maps = fopen("/proc/self/maps", "re");
    if (!maps)
        return say_why(c, "/proc/self/maps could not be read (%s)", strerror(errno));
    char line[PATH_MAX + 128], last[sizeof line];
    last[0] = '\0';
    int rc = 0;
    while (rc == 0 && fgets(line, sizeof line, maps)) {
        /* "<start>-<end> <perms> <offset> <dev> <inode>   <path>" */
        char perms[8];
        int path_at = 0;
        if (sscanf(line, "%*s %7s %*s %*s %*s %n", perms, &path_at) < 1 || path_at == 0
            || !strchr(perms, 'x'))
            continue;
        char *path = line + path_at;
        path[strcspn(path, "\n")] = '\0';
        struct stat st;
        if (path[0] != '/' || strstr(path, " (deleted)"))
            continue;
        if (stat(path, &st) != 0) {
            if (missing())
                continue;               /* replaced on disk since it was mapped */
            rc = say_why(c, "stat failed (%s) for %s", strerror(errno), path);
            break;
        }
        if (!S_ISREG(st.st_mode))
            continue;
        char *slash = strrchr(path, '/');
        if (slash == path)
            continue;                  /* a file right under "/" */
        *slash = '\0';
        if (strcmp(path, last) == 0)
            continue;                  /* the same library's next mapping */
        memcpy(last, path, strlen(path) + 1);
        rc = add_beneath(c, path, code);
    }
    fclose(maps);
    return rc;
}

/* Read, write and device ioctl on every /dev entry whose name starts with "nvidia": nvidiactl,
 * nvidia-uvm, one node per GPU, and folders such as nvidia-caps, which also get READ_DIR. */
static int add_nvidia_nodes(struct confine *c) {
    DIR *dev = opendir("/dev");
    if (!dev)
        return say_why(c, "/dev could not be listed (%s)", strerror(errno));
    int rc = 0;
    struct dirent *e;
    while (rc == 0 && (e = readdir(dev)) != NULL) {
        if (strncmp(e->d_name, "nvidia", 6) != 0)
            continue;
        char path[PATH_MAX];
        snprintf(path, sizeof path, "/dev/%s", e->d_name);
        rc = add_beneath(c, path, DEVICE | LANDLOCK_ACCESS_FS_READ_DIR);
    }
    closedir(dev);
    return rc;
}

/* Files written beneath the folder of CUDA_COREDUMP_FILE, when a run asked for a coredump. */
static int add_coredump_folder(struct confine *c) {
    const char *core = getenv("CUDA_COREDUMP_FILE");
    if (!core || core[0] != '/')
        return 0;
    char folder[PATH_MAX];
    if (strlen(core) >= sizeof folder)
        return say_why(c, "CUDA_COREDUMP_FILE is longer than %d bytes", PATH_MAX - 1);
    memcpy(folder, core, strlen(core) + 1);
    char *slash = strrchr(folder, '/');
    if (slash == folder)
        return 0;
    *slash = '\0';
    return add_beneath(c, folder, WRITE_FILES);
}

/* Every rule of the rule set (the list at the top of this file), and with ``tool`` the exec wrapper's
 * outer layer: execute beneath the code folders, the run folder whole, the listing of the folders beneath /dev,
 * and the tool's own folders. -> 0, or -1 with c->why set. */
static int add_grants(struct confine *c, const struct tool_grants *tool, int required) {
    uint64_t code = tool ? READ_EXEC : READ_TREE;
    static const char *const code_roots[] = {"/usr", "/lib", "/lib64"};
    static const char *const read_roots[] = {"/etc", "/proc", "/sys"};
    for (size_t i = 0; i < sizeof code_roots / sizeof code_roots[0]; i++)
        if (add_beneath(c, code_roots[i], code) != 0)
            return -1;
    for (size_t i = 0; i < sizeof read_roots / sizeof read_roots[0]; i++)
        if (add_beneath(c, read_roots[i], READ_TREE) != 0)
            return -1;
    if (add_beneath(c, getenv("CUDA_HOME"), code) != 0
        || add_code_folders(c, code) != 0
        || add_nvidia_nodes(c) != 0
        || add_beneath(c, "/dev/null", LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_WRITE_FILE) != 0
        || add_beneath(c, "/dev/urandom", LANDLOCK_ACCESS_FS_READ_FILE) != 0
        || add_beneath(c, getenv("CUDA_MPS_PIPE_DIRECTORY"), READ_TREE | LANDLOCK_ACCESS_FS_WRITE_FILE) != 0
        || add_beneath(c, getenv("KBOX_WORKER_TOOL_DIR"), tool ? RUN_FOLDER : READ_TREE) != 0
        || add_coredump_folder(c) != 0)
        return -1;
    if (!tool) {
        if (add_lock_folder(c, getenv("KBOX_WORKER_LOCK_DIR")) != 0) {
            if (required)
                return -1;
            fprintf(stderr, "[worker] skipping ncu's lock grant (KBOX_WORKER_CONFINE=on): %s\n", c->why);
        }
        return 0;
    }
    /* names only, and no file beneath /dev opens by it: add_nvidia_nodes lists /dev again when the worker
     * builds its own rule set inside this one, and a right on each entry does not list the folder above it.
     * Such a grant may not hold the server's TMPDIR or home folder either, so a server with one beneath /dev
     * (TMPDIR=/dev/shm/...) gets a line that names it. */
    const char *name = holds("/dev", c->tmpdir) ? "TMPDIR" : holds("/dev", c->home) ? "HOME" : NULL;
    if (name)
        return say_why(c, "the server's %s, %s, lies beneath /dev, whose folders the outer layer lets the tool and "
                       "its worker list (the worker lists /dev to build its own rule set inside it); a %s outside "
                       "/dev lets the run start", name, name[0] == 'T' ? c->tmpdir : c->home, name);
    if (add_beneath(c, "/dev", LANDLOCK_ACCESS_FS_READ_DIR) != 0)
        return -1;
    /* The wrapper supplies /bin in the first slot. Only the caller's --exec-dir folders are required. */
    for (int i = 0; i < tool->n_exec; i++)
        if (add_path(c, tool->exec_folders[i], READ_EXEC, required && i > 0) != 0)
            return -1;
    for (int i = 0; i < tool->n_write; i++)
        if (add_beneath(c, tool->write_folders[i], WRITE_FILES) != 0)
            return -1;
    return add_lock_folder(c, tool->lock_folder);
}

/* Make the rule set (add_grants, with ``tool`` for the exec wrapper's outer layer), set no-new-privileges
 * and restrict this process to it: every thread from version 8, which "required" insists on, else this
 * thread and the threads it starts later. -> 0, or -1 with c->why set, and then nothing is enforced. */
static int apply_rule_set(struct confine *c, int required, const struct tool_grants *tool) {
    memset(c, 0, sizeof *c);
    c->ruleset = -1;
    /* each argument of these calls in the kernel's own type, which tests/phased_fake/fakelandlock.c reads */
    c->abi = syscall(__NR_landlock_create_ruleset, (const void *)NULL, (size_t)0,
                     (unsigned int)LANDLOCK_CREATE_RULESET_VERSION);
    if (c->abi < 0)
        return say_why(c, "this kernel offers no Landlock (landlock_create_ruleset said: %s)", strerror(errno));
    /* "required" first, so that its line names the version it needs on any older kernel */
    if (required && c->abi < REQUIRED_ABI)
        return say_why(c, "this kernel's Landlock is version %ld, and KBOX_WORKER_CONFINE=required needs version "
                       "%d, which confines the threads the CUDA driver started too (Linux 7.0 has it)",
                       c->abi, REQUIRED_ABI);
    if (c->abi < MIN_ABI)
        return say_why(c, "this kernel's Landlock is version %ld, and the rule set needs version %d (Linux 6.12)",
                       c->abi, MIN_ABI);

    real_or_empty(server_folder("KBOX_SERVER_HOME", "HOME"), c->home);
    real_or_empty("/tmp", c->tmp);
    real_or_empty(server_folder("KBOX_SERVER_TMPDIR", "TMPDIR"), c->tmpdir);
    struct kbox_ruleset_attr attr = {HANDLED_FS, HANDLED_NET, HANDLED_SCOPES};
    c->ruleset = (int)syscall(__NR_landlock_create_ruleset, (const void *)&attr, sizeof attr, (unsigned int)0);
    if (c->ruleset < 0)
        return say_why(c, "landlock_create_ruleset said: %s", strerror(errno));
    int rc = add_grants(c, tool, required);
    /* no-new-privileges only once the rule set is whole, right before landlock_restrict_self, which needs it,
     * so a process that goes on unconfined is as it was. It cannot be unset, so the one case where it is not:
     * landlock_restrict_self fails right after it, for any reason (past the kernel's 16 layers, say), and a
     * process under "on" goes on unconfined with no-new-privileges set. */
    if (rc == 0 && prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0)
        rc = say_why(c, "prctl(PR_SET_NO_NEW_PRIVS) said: %s", strerror(errno));
    if (rc == 0 && c->abi >= 8) {
        /* every thread from version 8, which "required" insists on */
        c->every_thread = syscall(__NR_landlock_restrict_self, c->ruleset, LANDLOCK_RESTRICT_SELF_TSYNC) == 0;
        if (!c->every_thread && required)
            rc = say_why(c, "landlock_restrict_self said: %s", strerror(errno));
        else if (!c->every_thread)
            snprintf(c->tsync_said, sizeof c->tsync_said, "; every thread was refused: %s", strerror(errno));
    }
    /* below version 8, or where "on" was refused every thread: this thread and the threads it starts later */
    if (rc == 0 && !c->every_thread && syscall(__NR_landlock_restrict_self, c->ruleset, 0) != 0)
        rc = say_why(c, "landlock_restrict_self said: %s", strerror(errno));
    close(c->ruleset);
    return rc;
}

/* Two steps of the filter's program: the system call numbered ``nr`` fails with EPERM. */
#define REFUSE(nr) BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, (nr), 0, 1), \
                   BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM)

/* Install the system call filter (the paragraph at the top of this file) on every thread of the worker
 * (SECCOMP_FILTER_FLAG_TSYNC: every thread, or none). A call made for another architecture, or on x86_64
 * an x32 call, fails with EPERM too, and every other call goes through. It needs no-new-privileges,
 * which the rule set has set already. -> 0, or -1 with c->why set. */
static int install_filter(struct confine *c) {
#ifdef FILTER_ARCH
    struct sock_filter program[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, arch)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, FILTER_ARCH, 1, 0),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM),
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr)),
#ifdef __x86_64__
        BPF_JUMP(BPF_JMP | BPF_JGE | BPF_K, 0x40000000, 0, 1),         /* an x32 call (__X32_SYSCALL_BIT) */
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM),
#endif
        REFUSE(__NR_socket), REFUSE(__NR_socketpair), REFUSE(__NR_connect), REFUSE(__NR_bind),
        REFUSE(__NR_listen), REFUSE(__NR_io_uring_setup), REFUSE(__NR_io_uring_enter),
        REFUSE(__NR_io_uring_register),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
    };
    struct sock_fprog prog = {(unsigned short)(sizeof program / sizeof program[0]), program};
    long rc = syscall(__NR_seccomp, (unsigned int)SECCOMP_SET_MODE_FILTER, (unsigned int)SECCOMP_FILTER_FLAG_TSYNC,
                      (void *)&prog);
    if (rc < 0)
        return say_why(c, "its system call filter did not install (seccomp said: %s)", strerror(errno));
    /* a thread that cannot take the filter makes the call return its thread id, and no thread has it */
    if (rc > 0)
        return say_why(c, "its system call filter did not install: thread %ld could not take it with the "
                       "others", rc);
    return 0;
#else
    return say_why(c, "its system call filter has no system call numbers for this machine");
#endif
}

/* The one line of a ``what`` (WORKER or TOOL_RUN) that goes on unconfined ("on"), or that does not start
 * ("required"), -> 0 or -1 for its caller to return. The refusal's prefix is the spawner's
 * CONFINE_REFUSED_SAID. */
static int not_confined(int required, const char *why, const char *what) {
    if (required) {
        fprintf(stderr, "[worker] refused, confinement_unavailable: %s, %s; KBOX_WORKER_CONFINE=required "
                "starts no %s without its Landlock rule set\n",
                what == TOOL_RUN ? "outer layer" : "worker rule set", why, what);
        return -1;
    }
    fprintf(stderr, "[worker] not confined: %s; the %s goes on without its Landlock rule set "
            "(KBOX_WORKER_CONFINE=on)\n", why, what);
    return 0;
}

int kbox_confine_worker(void) {
    const char *word = getenv("KBOX_WORKER_CONFINE");
    if (word && strcmp(word, "off") == 0)
        return 0;
    int required = word && strcmp(word, "required") == 0;

    static struct confine c;           /* three PATH_MAX buffers: kept off the stack */
    if (apply_rule_set(&c, required, NULL) != 0)
        return not_confined(required, c.why, WORKER);
    /* the filter only where the rule set applied, so "off", Modal and a worker that goes on unconfined are
     * as they were */
    char filter_said[sizeof c.why + 64] = " and its system call filter";
    if (install_filter(&c) != 0) {
        if (required) {
            fprintf(stderr, "[worker] refused, confinement_unavailable: %s; KBOX_WORKER_CONFINE=required "
                    "starts no worker without its system call filter\n", c.why);
            return -1;
        }
        snprintf(filter_said, sizeof filter_said, ", but %s (KBOX_WORKER_CONFINE=on)", c.why);
    }
    fprintf(stderr, "[worker] confined by its Landlock rule set (version %ld, %s%s)%s\n", c.abi,
            c.every_thread ? "every thread" : "this thread and the threads it starts", c.tsync_said, filter_said);
    return 0;
}

/* Keep the server's folder before the wrapper points ``name`` at the run folder. A tool may drop empty
 * values when it starts the worker, so keep "none" when the server had no folder. It is not an absolute
 * path, so real_or_empty leaves the folder empty. */
static void keep_server_folder(const char *server_name, const char *name) {
    const char *value = getenv(name);
    setenv(server_name, value && *value ? value : "none", 1);
}

/* Raise this process's OOM score to at least ``min_score`` through ``fd``, its oom_score_adj opened for writing
 * before the outer layer, which lets nothing beneath /proc be opened for writing; the score is read by path,
 * which the layer allows. A refused write keeps the score, as kbox_raise_oom_score_adj does. */
static void raise_oom_score(int fd, int min_score) {
    char now[32] = "", text[16];
    int rd = open("/proc/self/oom_score_adj", O_RDONLY | O_CLOEXEC);
    ssize_t got = rd >= 0 ? read(rd, now, sizeof now - 1) : -1;
    if (rd >= 0)
        close(rd);
    if (got > 0 && atol(now) >= min_score)
        return;
    int n = snprintf(text, sizeof text, "%d", min_score);
    ssize_t wrote = write(fd, text, (size_t)n);
    (void)wrote;
}

int kbox_confine_exec(int argc, char **argv) {
    /* A worker goes first at the memory cap, and the worker under the tool could not raise its own score
     * inside the outer layer, which lets nothing be opened for writing beneath /proc: so the wrapper opens its own
     * oom_score_adj before the layer and raises the score through it only once the layer holds, and the tool and
     * its worker inherit it. A tool started without the layer keeps the score it was started with. */
    int oom = open("/proc/self/oom_score_adj", O_WRONLY | O_CLOEXEC);
    static struct tool_grants tool;
    tool.exec_folders[tool.n_exec++] = "/bin";     /* /bin/sh where /bin is a folder of its own, not /usr/bin */
    int i = 3;
    for (; i + 1 < argc && strcmp(argv[i], "--") != 0; i += 2) {
        const char *flag = argv[i], *value = argv[i + 1];
        if (strcmp(flag, "--exec-dir") == 0 && tool.n_exec < TOOL_MAX_FOLDERS)
            tool.exec_folders[tool.n_exec++] = value;
        else if (strcmp(flag, "--write-dir") == 0 && tool.n_write < TOOL_MAX_FOLDERS)
            tool.write_folders[tool.n_write++] = value;
        else if (strcmp(flag, "--lock-dir") == 0)
            tool.lock_folder = value;
        else if (strcmp(flag, "--env") == 0 && tool.n_env < TOOL_MAX_FOLDERS && value[0] != '='
                 && strchr(value, '='))
            tool.env[tool.n_env++] = argv[i + 1];
        else
            break;
    }
    if (argc < 3 || argv[2][0] != '/' || i + 1 >= argc || strcmp(argv[i], "--") != 0) {
        fprintf(stderr, "[worker] usage: kbox_worker_daemon --confine-exec RUN_DIR [--exec-dir DIR]... "
                "[--write-dir DIR]... [--lock-dir DIR] [--env NAME=VALUE]... -- COMMAND...\n");
        return 2;
    }
    const char *run_folder = argv[2];
    char **command = argv + i + 1;

    keep_server_folder("KBOX_SERVER_HOME", "HOME");
    keep_server_folder("KBOX_SERVER_TMPDIR", "TMPDIR");
    setenv("KBOX_WORKER_TOOL_DIR", run_folder, 1);
    const char *word = getenv("KBOX_WORKER_CONFINE");
    int confined = 0;
    if (!word || strcmp(word, "off") != 0) {
        int required = word && strcmp(word, "required") == 0;
        static struct confine c;       /* three PATH_MAX buffers: kept off the stack */
        confined = apply_rule_set(&c, required, &tool) == 0;
        if (confined)
            fprintf(stderr, "[worker] the %s is confined by its outer Landlock rule set (version %ld)\n",
                    TOOL_RUN, c.abi);
        else if (not_confined(required, c.why, TOOL_RUN) != 0)
            return KBOX_EXIT_CONFINE_REFUSED;
    }
    if (!confined) {
        /* The tool starts as it would without the wrapper (its one line is said under "on"), and the worker it
         * starts gets "off", so it says nothing more of it. */
        unsetenv("KBOX_WORKER_TOOL_DIR");
        unsetenv("KBOX_WORKER_LOCK_DIR");
        unsetenv("KBOX_SERVER_HOME");
        unsetenv("KBOX_SERVER_TMPDIR");
        setenv("KBOX_WORKER_CONFINE", "off", 1);
    } else {
        if (oom >= 0)
            raise_oom_score(oom, 500);
        for (int k = 0; k < tool.n_env; k++)
            putenv(tool.env[k]);       /* an argv string, which lives until the exec below copies it */
        if (!tool.lock_folder)
            unsetenv("KBOX_WORKER_LOCK_DIR");
        else if (setenv("KBOX_WORKER_LOCK_DIR", tool.lock_folder, 1) != 0) {
            fprintf(stderr, "[worker] --confine-exec could not pass ncu's lock folder %s (%s)\n",
                    tool.lock_folder, strerror(errno));
            return 1;
        }
        if (setenv("TMPDIR", run_folder, 1) != 0 || setenv("HOME", run_folder, 1) != 0 || chdir(run_folder) != 0) {
            fprintf(stderr, "[worker] --confine-exec could not enter its run folder (%s)\n", strerror(errno));
            return 1;
        }
        /* The mark by which the spawner knows that ncu writes its own logs in the run folder alone, its TMPDIR
         * (_worker_spawn._keep_ncu_own_logs). Without it, as for a tool started without the layer, the spawner
         * copies what logs the run folder holds and reads the server's temp folder too, so a mark that could not
         * be made loses no log; ncu_capture may then also read another profile's log in that temp folder. */
        int mark = open(CONFINED_MARK, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (mark >= 0)
            close(mark);
    }
    execvp(command[0], command);
    fprintf(stderr, "[worker] --confine-exec could not start %s (%s)\n", command[0], strerror(errno));
    return 127;
}
