// nvdisasm_warm — a drop-in `nvdisasm` that routes `--binary` decodes through a
// warm fork-server daemon (see nvfs.c), so the ~160ms arch-table build is paid
// once per (oracle identity, arch, flag-set) instead of every call. Point
// $NVDISASM at this binary. Wire protocol: nvfs_proto.h.
//
// Daemons are keyed by a fingerprint over the FULL flag set AND the oracle's
// identity — realpath+size+mtime of the real nvdisasm, realpath+size+mtime of
// nvfs.so, and NVFS_PROTO_VERSION — and are warmed with those exact flags. A
// `--base-address 0x4000000` probe gets its own daemon that decodes at that
// base (the solver's PC-relative detection decodes every blob at two bases;
// keying on arch alone would silently drop the flag and neuter the probe),
// and switching CUDA/nvdisasm versions or rebuilding the shim can never reuse
// a daemon warmed on the old binary. A call whose shape the wrapper cannot
// fully account for (e.g. an unknown flag whose value would be mistaken for
// the input file — two non-flag candidates) execs the real nvdisasm instead
// of guessing, as does any call that names an options file, whose contents
// the key cannot see.
//
// The input path is realpath'd CLIENT-SIDE before it is sent: the daemon
// runs from /, never from a client's cwd, and answers a relative path with
// ERR (nvfs.c parse()), which would send every call cold. A dead daemon (crashed, killed, stale
// after reboot) is detected at connect() and repaired: its socket/.ready
// residue is removed — under the spawn lock, after a re-verified connect
// failure, so a stalled client never unlinks a concurrently respawned daemon —
// and the daemon respawned once; a second failure — and any "ERR ..."
// transport response — falls back to the real nvdisasm.
//
// Config (env):
//   NVFS_REAL_NVDISASM  real nvdisasm (default /usr/local/cuda/bin/nvdisasm)
//   NVFS_SO             compiled nvfs.so (LD_PRELOAD shim); required to warm
//   NVFS_PREFORK        hot worker reserve (default 80; 0 = fork on demand)
//   NVFS_PRETOUCH_MB    prepared private heap per hot worker (default 16 MiB)
//   NVFS_REFILL_CONCURRENCY  simultaneous background preparations (default 2)
//   NVFS_REFILL_LOW_WATER    ready-worker threshold for urgent refill (default 16)
//   NVFS_WAIT_FULL      wait for the complete reserve (proactive prewarm only)
//   NVFS_REQUIRE_WARM   disable cold fallback (proactive prewarm only)
//   NVFS_NO_SPAWN       use only a daemon that is already running: never start, repair or retire one
//                       (a smoke check run outside the serve that owns the daemons)
//   NVFS_CLIENT_TIMEOUT_MS  how long the client waits on a daemon that does not answer (default
//                       20 s; not in the daemon key)
//   NVFS_IDLE_EXIT_S    the daemon's idle exit (nvfs.c; default 3600 s, also for 0;
//                       not in the daemon key)
//   XDG_CACHE_HOME|HOME where the per-daemon socket lives: $XDG_CACHE_HOME/cudaexplorer, else
//                       $HOME/.cache/cudaexplorer, else /tmp/cudaexplorer-<uid>
// Any non-`--binary` call (e.g. --version) and any failure exec the real
// nvdisasm — this wrapper can never change results, only make them faster.
#define _GNU_SOURCE
#if defined(__linux__) && !defined(_FORTIFY_SOURCE)
#define _FORTIFY_SOURCE 2
#endif
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdint.h>
#include <sys/file.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <signal.h>
#include <time.h>

#include "nvfs_proto.h"

static char **g_argv;

static const char *real_nvdisasm(void) {
    const char *real = getenv("NVFS_REAL_NVDISASM");
    if (!real || !*real) real = "/usr/local/cuda/bin/nvdisasm";
    return real;
}

/* Explicit prewarm must be able to distinguish a real hot reserve from the
   normal correctness-preserving cold fallback. Ordinary calls never set this
   and remain fail-open. */
static int require_warm(void) {
    const char *required = getenv("NVFS_REQUIRE_WARM");
    return required && *required && strcmp(required, "0");
}

/* A caller that must never start a daemon (a check run from another session, whose daemon would
   land in that session's cgroup and serve the owner's calls from there) uses only a running one. */
static int no_spawn(void) {
    const char *v = getenv("NVFS_NO_SPAWN");
    return v && *v && strcmp(v, "0");
}

static void run_real(void);

/* A NVFS_NO_SPAWN caller found no ready daemon: cold, or under NVFS_REQUIRE_WARM a clear failure. */
static void no_daemon(void) {
    if (require_warm()) dprintf(2, "nvdisasm_warm: no daemon is running for this shape (NVFS_NO_SPAWN)\n");
    run_real();
}

static void run_real(void) {
    if (require_warm()) {
        dprintf(2, "nvdisasm_warm: hot reserve unavailable\n");
        _exit(125);
    }
    /* argv[0] is the real binary's: nvdisasm names itself by it in each error line, and a caller
       reads "nvdisasm error" as its illegal-instruction verdict */
    g_argv[0] = (char *)real_nvdisasm();
    execv(real_nvdisasm(), g_argv);
    perror("nvdisasm_warm: execv real nvdisasm");
    _exit(127);
}

/* A sandbox whose seccomp refuses socket, bind or connect (the KernelScope ephemeral jail's does)
   can never reach a daemon, and a daemon it starts can never bind. Such a call runs cold at once
   and says why on one stderr line, rather than waiting 5 s for a daemon that cannot start or
   repairing a socket it never reached. The line names no "nvdisasm error", which callers read as
   nvdisasm's own verdict. */
static void say(const char *fmt, ...);

static void cold_because(const char *what, int err) {
    say("nvdisasm_warm: running cold: %s (%s)\n", what, strerror(err));
    run_real();
}

/* One stderr line, written with SIGPIPE ignored: a caller that closed its stderr still gets
   nvdisasm's answer, and the real nvdisasm then runs with the caller's own disposition. */
static void say(const char *fmt, ...) {
    struct sigaction ign, old;
    memset(&ign, 0, sizeof ign);
    ign.sa_handler = SIG_IGN;
    int saved = !sigaction(SIGPIPE, &ign, &old);
    va_list ap;
    va_start(ap, fmt);
    vdprintf(2, fmt, ap);
    va_end(ap);
    if (saved) sigaction(SIGPIPE, &old, NULL);
}

/* A connect error that says this caller may not reach any socket, not that the daemon is gone. */
static int connect_refused(int err) {
    return err == EPERM || err == EACCES || err == ENOSYS;
}

/* Whether a daemon started from here could serve this caller: a socket bound and listening at
   <sock>.b<pid>, as the daemon's must be, then connected to once as every later call must, and
   removed again. A sandbox that refuses only connect would otherwise start daemons nobody here can
   reach, each living until its idle exit. It runs under the spawn lock, so callers that share the
   cache dir never probe one path at once. Returns 0, or the errno of the failure with `*what`
   naming the call. A path too long for sun_path is not probed; the ready wait still sees a daemon
   that exits. */
static int socket_probe(const char *sock, const char **what) {
    struct sockaddr_un pa;
    memset(&pa, 0, sizeof pa);
    pa.sun_family = AF_UNIX;
    int n = snprintf(pa.sun_path, sizeof pa.sun_path, "%s.b%d", sock, (int)getpid());
    if (n < 0 || n >= (int)sizeof pa.sun_path) return 0;
    int ps = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (ps < 0) {
        int err = errno;
        *what = connect_refused(err) ? "socket() is refused here" : "socket() failed here";
        return err;
    }
    unlink(pa.sun_path);
    if (bind(ps, (struct sockaddr *)&pa, sizeof pa) != 0) {
        int err = errno;
        close(ps);
        if (err == EADDRINUSE) return 0;   /* another caller's probe, not a refusal */
        *what = connect_refused(err) ? "bind() is refused here, so no fork-server daemon can start"
                                     : "bind() failed here, so no fork-server daemon can start";
        return err;
    }
    int err = 0;
    if (listen(ps, 1) != 0) {
        err = errno;
        *what = connect_refused(err) ? "listen() is refused here, so no fork-server daemon can start"
                                     : "listen() failed here, so no fork-server daemon can start";
    } else {
        int pc = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (pc < 0) {
            err = errno;
            *what = "no client socket can be made here";
        } else {
            if (connect(pc, (struct sockaddr *)&pa, sizeof pa) != 0 && connect_refused(errno)) {
                err = errno;   /* any other failure is left to the ready wait and the real connect */
                *what = "connect() is refused here, so no fork-server daemon could be reached";
            }
            close(pc);
        }
    }
    close(ps);
    unlink(pa.sun_path);
    return err;
}

/* Whether the daemon this call forked has exited, so its .ready will never come: 1 with its
   status in *status, or 2 when a caller that ignores SIGCHLD had it reaped already and the status
   is gone with it. */
static int daemon_gone(pid_t pid, int *status) {
    pid_t w = waitpid(pid, status, WNOHANG);
    if (w == pid) return 1;
    return w < 0 && errno == ECHILD && kill(pid, 0) != 0 && errno == ESRCH ? 2 : 0;
}

/* Close every fd >= 3 in the daemon child before it execs. The daemon
   (setsid) lives until its idle exit, an hour by default, so any fd it
   inherits stays open that long. A caller run as `flock <lock> <cmd>` holds that lock on an
   fd without CLOEXEC; a daemon that kept the fd kept the lock, and every
   later job queued on it for hours (2026-09-23). The same goes for this
   wrapper's own spawn lock and any pipe the caller holds open. The daemon
   needs nothing above fd 2: it creates its socket itself after exec, from
   NVFS_SOCKET. */
/* The daemon outlives its starter and serves every later client, so it must
   not name the starter's scratch: a test leg's TMPDIR and SYNTH_TMP are
   deleted when the leg ends, and a sweep that spares every directory a live
   process names would keep them for the daemon's whole life. The child
   drops the temp variables and the sass-isa test reaper's RSI_REAP_SESSION
   ("<pid>:<SYNTH_TMP>"); nvdisasm reads none of them. Every other variable
   passes through as the cold path would see it: guessing which values name
   scratch dropped loader paths the cold path keeps. */
static void drop_starter_scratch(void) {
    static const char *const names[] = {"TMPDIR", "TMP", "TEMP", "SYNTH_TMP",
                                        "RSI_REAP_SESSION"};
    for (size_t k = 0; k < sizeof names / sizeof *names; k++)
        unsetenv(names[k]);
}

static void close_fds_from_3(void) {
#ifdef SYS_close_range
    if (syscall(SYS_close_range, 3U, ~0U, 0U) == 0) return;
#endif
    long max = sysconf(_SC_OPEN_MAX);
    if (max < 0 || max > (1L << 20)) max = 1L << 20;
    for (long fd = 3; fd < max; fd++) close((int)fd);
}

static void cat_to(const char *path, int fd) {
    int f = open(path, O_RDONLY);
    if (f < 0) return;
    char buf[1 << 16];
    for (;;) {
        ssize_t n = read(f, buf, sizeof buf);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        ssize_t off = 0;
        while (off < n) {
            ssize_t w = write(fd, buf + off, (size_t)(n - off));
            if (w < 0) {
                if (errno == EINTR) continue;
                close(f);
                return;
            }
            if (w == 0) {
                close(f);
                return;
            }
            off += w;
        }
    }
    close(f);
}

/* flags known to take a SEPARATE value argument — their value must not be
   mistaken for the input file. Anything else that doesn't start with '-' is
   an input-file candidate; more than one candidate -> run_real (no guessing). */
static int takes_value(const char *a) {
    return !strcmp(a, "--binary") || !strcmp(a, "-b")
        || !strcmp(a, "--base-address");
}

/* nvdisasm's one file-taking flag. The daemon key holds flag strings, not
   the file's contents, and a relative name would open from the daemon's
   cwd (/), so a call that names an options file decodes cold. */
static int options_file(const char *a) {
    return !strcmp(a, "--options-file") || !strncmp(a, "--options-file=", 15)
        || !strcmp(a, "-optf") || !strncmp(a, "-optf=", 6);
}

/* A client socket whose connect, send and reads give up after NVFS_CLIENT_TIMEOUT_MS: on Linux an
   AF_UNIX connect to a full backlog waits under SO_SNDTIMEO, and the reply read under SO_RCVTIMEO. */
/* A daemon that accepted this call and then said nothing within the client bound is stopped (or
   too loaded to serve), and every later call would wait the same bound on it. Its socket is
   retired, so the next call starts a fresh daemon; the stopped one keeps its listening fd, answers
   what it already accepted if it resumes, and leaves at its idle exit, which removes only a socket
   that is still its own. Under the spawn lock, without waiting for it (whoever holds it is
   replacing the daemon already), and only while the path still names the socket this call reached,
   so a fresh daemon's socket is never removed. */
/* One socket file, not just one inode number: a socket made later can be given a freed number. */
static int same_socket(const struct stat *a, const struct stat *b) {
    return a->st_dev == b->st_dev && a->st_ino == b->st_ino
           && a->st_ctim.tv_sec == b->st_ctim.tv_sec && a->st_ctim.tv_nsec == b->st_ctim.tv_nsec;
}

static void retire_stuck(const char *sock, const char *ready, const char *full,
                         const struct stat *reached) {
    char lock[PATH_MAX + 40];
    int ln = snprintf(lock, sizeof lock, "%s.lock", sock);
    if (ln < 0 || ln >= (int)sizeof lock) return;
    int lf = open(lock, O_CREAT | O_RDWR, 0600);
    if (lf < 0) return;
    if (flock(lf, LOCK_EX | LOCK_NB) == 0) {
        struct stat now;
        if (!stat(sock, &now) && same_socket(&now, reached)) {
            unlink(sock);
            unlink(ready);
            unlink(full);
        }
        flock(lf, LOCK_UN);
    }
    close(lf);
}

static int client_timeout_ms(void) {
    int ms = nvfs_env_uint("NVFS_CLIENT_TIMEOUT_MS", NVFS_DEFAULT_CLIENT_TIMEOUT_MS,
                           NVFS_MAX_CLIENT_TIMEOUT_MS);
    return ms < NVFS_MIN_CLIENT_TIMEOUT_MS ? NVFS_MIN_CLIENT_TIMEOUT_MS : ms;
}

static int client_socket(void) {
    int c = socket(AF_UNIX, SOCK_STREAM, 0);
    if (c < 0) return c;
    int ms = client_timeout_ms();
    struct timeval tv = {ms / 1000, (ms % 1000) * 1000};
    if (setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv)
        || setsockopt(c, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv)) {
        close(c);      /* an unbounded wait is not allowed: the caller goes cold */
        return -1;
    }
    return c;
}

/* Test-only stall point (tests/test_forkserver.py, which compiles with
   -DNVFS_TEST_HOOKS): with NVFS_TEST_REPAIR_HOLD=<path> set, block between a
   failed connect and the repair until <path> disappears — makes the "client
   descheduled inside the repair window" schedule reproducible. Production
   builds (build.sh, no define) contain no hook code at all. */
#ifdef NVFS_TEST_HOOKS
static void test_hook_repair_hold(void) {
    const char *hold = getenv("NVFS_TEST_REPAIR_HOLD");
    if (!hold || !*hold) return;
    while (access(hold, F_OK) == 0) {
        struct timespec ts = {0, 5000000};   /* 5ms */
        nanosleep(&ts, 0);
    }
}
/* With NVFS_TEST_SEND_HOLD=<path> set, a connected client makes <path>.held
   and waits while <path> exists before it sends its request. */
static void test_hook_send_hold(void) {
    const char *hold = getenv("NVFS_TEST_SEND_HOLD");
    char held[PATH_MAX + 8];
    if (!hold || !*hold || snprintf(held, sizeof held, "%s.held", hold) >= (int)sizeof held)
        return;
    close(open(held, O_CREAT | O_WRONLY, 0600));
    while (access(hold, F_OK) == 0) {
        struct timespec ts = {0, 5000000};   /* 5ms */
        nanosleep(&ts, 0);
    }
}
#else
static void test_hook_repair_hold(void) {}
static void test_hook_send_hold(void) {}
#endif

/* What build.sh makes each binary from. A binary older than one of these
   beside it is a build of other code, which build.sh remakes. Builds made
   before the idle exit started daemons that never left (on 2026-10-15 some
   were 41 h old, each holding its starter's systemd scope open), so a stale
   shim or wrapper decodes cold, and under NVFS_REQUIRE_WARM says why. A build
   with no sources beside it is taken as it is. */
static const char *const shim_sources[] = {"nvfs.c", "nvfs_proto.h", 0};
static const char *const wrapper_sources[] = {"nvdisasm_warm.c", "nvfs_proto.h", 0};

static void refuse_stale_build(const char *bin, const struct stat *built,
                               const char *const *sources) {
    const char *slash = strrchr(bin, '/');
    if (!slash) return;
    for (; *sources; sources++) {
        char src[PATH_MAX + 32];
        struct stat st;
        if (snprintf(src, sizeof src, "%.*s/%s", (int)(slash - bin), bin, *sources)
                >= (int)sizeof src || stat(src, &st))
            continue;
        if (st.st_mtim.tv_sec > built->st_mtim.tv_sec
                || (st.st_mtim.tv_sec == built->st_mtim.tv_sec
                    && st.st_mtim.tv_nsec > built->st_mtim.tv_nsec)) {
            if (require_warm())
                dprintf(2, "nvdisasm_warm: %s is older than %s: rebuild with build.sh\n",
                        bin, src);
            run_real();
        }
    }
}

/* .ready is the daemon's handshake: it must contain OUR protocol version.
   Missing/empty/other content = absent, stale, or incompatible daemon. */
static int ready_ok(const char *ready) {
    FILE *f = fopen(ready, "r");
    if (!f) return 0;
    int v = -1;
    int ok = (fscanf(f, "%d", &v) == 1 && v == NVFS_PROTO_VERSION);
    fclose(f);
    return ok;
}

static int wait_for_new_full(
        const char *full, int old_valid, const struct stat *old, int timeout_ms) {
    for (int elapsed = 0; elapsed < timeout_ms; elapsed++) {
        struct stat now;
        if (ready_ok(full) && !stat(full, &now)
                && (!old_valid
                    || now.st_dev != old->st_dev
                    || now.st_ino != old->st_ino
                    || now.st_mtim.tv_sec != old->st_mtim.tv_sec
                    || now.st_mtim.tv_nsec != old->st_mtim.tv_nsec)) {
            return 1;
        }
        struct timespec ts = {0, 1000000};  // 1ms
        nanosleep(&ts, 0);
    }
    return 0;
}

int main(int argc, char **argv) {
    g_argv = argv;
    umask(0077);  // daemon sockets, handshakes, and request output stay user-private
    const char *arch = 0, *infile = 0;
    int has_binary = 0, infile_i = -1, candidates = 0;
    unsigned long long fp = 1469598103934665603ULL;   /* FNV-1a over flags + oracle identity */
#define FP(s) do { for (const char *p_ = (s); *p_; p_++) { fp ^= (unsigned char)*p_; fp *= 1099511628211ULL; } fp ^= 0x1f; fp *= 1099511628211ULL; } while (0)
    for (int i = 1; i < argc; i++) {
        if (options_file(argv[i])) run_real();
        if (!strcmp(argv[i], "--binary") || !strcmp(argv[i], "-b")) {
            has_binary = 1;
            FP("--binary");
            if (i + 1 < argc) { arch = argv[++i]; FP(arch); }
        } else if (!strncmp(argv[i], "--binary=", 9)) {
            /* Rust uses "<file> --binary SMxx" while Python uses
               "--binary=SMxx <file>". They are semantically identical and
               intentionally share one hot daemon instead of doubling memory. */
            has_binary = 1;
            arch = argv[i] + 9;
            FP("--binary");
            FP(arch);
        } else if (takes_value(argv[i])) {
            FP(argv[i]);
            if (i + 1 < argc) { FP(argv[i + 1]); i++; }
        } else if (argv[i][0] == '-') {
            FP(argv[i]);                       /* value-less flag: warmed as-is */
        } else {
            candidates++;
            if (infile_i < 0) { infile = argv[i]; infile_i = i; }
        }
    }
    const char *so = getenv("NVFS_SO");
    if (!has_binary || !arch || !infile || candidates != 1 || !so || !*so)
        run_real();

    /* the daemon's cwd is NOT ours (it runs from /): resolve the input
       CLIENT-SIDE. The daemon refuses a relative path (ERR), and the call
       would go cold. */
    static char rin[PATH_MAX];
    if (!realpath(infile, rin)) run_real();   /* incl. nonexistent input: real error text */

    /* fold the ORACLE'S IDENTITY into the daemon key: realpath+size+mtime of
       the real nvdisasm and of the shim, plus the protocol version. Two
       different oracle binaries (or shim builds) can never share a daemon. */
    static char rreal[PATH_MAX], rso[PATH_MAX];
    struct stat st_nv, st_so;
    if (!realpath(real_nvdisasm(), rreal) || stat(rreal, &st_nv)) run_real();
    if (!realpath(so, rso) || stat(rso, &st_so)) run_real();
    refuse_stale_build(rso, &st_so, shim_sources);
    static char self[PATH_MAX];
    struct stat st_self;
    if (realpath("/proc/self/exe", self) && !stat(self, &st_self))
        refuse_stale_build(self, &st_self, wrapper_sources);
    char id[PATH_MAX + 128];
    snprintf(id, sizeof id, "%s|%lld|%lld.%09ld", rreal,
             (long long)st_nv.st_size, (long long)st_nv.st_mtim.tv_sec, st_nv.st_mtim.tv_nsec);
    FP(id);
    snprintf(id, sizeof id, "%s|%lld|%lld.%09ld|proto%d", rso,
             (long long)st_so.st_size, (long long)st_so.st_mtim.tv_sec, st_so.st_mtim.tv_nsec,
             NVFS_PROTO_VERSION);
    FP(id);
    /* Performance policy does not change oracle answers, but it must still be
       part of daemon selection: an explicit 0/custom setting must not silently
       reuse whichever reserve configuration happened to start first. */
    int prefork = nvfs_env_uint(
        "NVFS_PREFORK", NVFS_DEFAULT_PREFORK, NVFS_MAX_PREFORK);
    int pretouch = nvfs_env_uint(
        "NVFS_PRETOUCH_MB", NVFS_DEFAULT_PRETOUCH_MB, NVFS_MAX_PRETOUCH_MB);
    int refill = nvfs_env_uint(
        "NVFS_REFILL_CONCURRENCY", NVFS_DEFAULT_REFILL_CONCURRENCY,
        NVFS_MAX_REFILL_CONCURRENCY);
    int low_water = nvfs_env_uint(
        "NVFS_REFILL_LOW_WATER", NVFS_DEFAULT_REFILL_LOW_WATER,
        NVFS_MAX_REFILL_LOW_WATER);
    if (prefork) {
        if (refill < 1) refill = 1;
        if (refill > prefork) refill = prefork;
        if (low_water > prefork) low_water = prefork;
    } else {
        refill = 0;
        low_water = 0;
    }
    int wait_full = prefork && nvfs_env_uint("NVFS_WAIT_FULL", 0, 1);
    snprintf(id, sizeof id,
             "prefork=%d|pretouch_mb=%d|refill=%d|low_water=%d",
             prefork, pretouch, refill, low_water);
    FP(id);
#undef FP

    const char *base = getenv("XDG_CACHE_HOME");
    const char *home = getenv("HOME");
    char basedir[1600], cachetmp[1700];
    if (base && *base) {
        if (base[0] != '/') run_real();
        int bn = snprintf(basedir, sizeof basedir, "%s", base);
        if (bn < 0 || bn >= (int)sizeof basedir) run_real();
        mkdir(basedir, 0700);
        int cn = snprintf(cachetmp, sizeof cachetmp, "%s/cudaexplorer", basedir);
        if (cn < 0 || cn >= (int)sizeof cachetmp) run_real();
    } else if (home && *home) {
        if (home[0] != '/') run_real();
        int bn = snprintf(basedir, sizeof basedir, "%s/.cache", home);
        if (bn < 0 || bn >= (int)sizeof basedir) run_real();
        mkdir(basedir, 0700);
        int cn = snprintf(cachetmp, sizeof cachetmp, "%s/cudaexplorer", basedir);
        if (cn < 0 || cn >= (int)sizeof cachetmp) run_real();
    } else {
        int cn = snprintf(cachetmp, sizeof cachetmp, "/tmp/cudaexplorer-%lu", (unsigned long)geteuid());
        if (cn < 0 || cn >= (int)sizeof cachetmp) run_real();
    }
    mkdir(cachetmp, 0700);
    static char cache[PATH_MAX];
    struct stat st_cache;
    if (!realpath(cachetmp, cache)
            || stat(cache, &st_cache) != 0
            || !S_ISDIR(st_cache.st_mode)
            || st_cache.st_uid != geteuid()
            || (st_cache.st_mode & S_IWOTH))
        run_real();  /* relative XDG_CACHE_HOME or untrusted owner/mode would desync or hijack paths */

    /* short hashed basename (identity is all in fp) + explicit sun_path guard:
       a socket path that would truncate must fall back cold, never bind/connect
       a silently-shortened (colliding) name. */
    char sock[PATH_MAX + 32], ready[PATH_MAX + 40], full[PATH_MAX + 40];
    int sn = snprintf(sock, sizeof sock, "%s/nvfs_%016llx.sock", cache, fp);
    int rdn = snprintf(ready, sizeof ready, "%s.ready", sock);
    int fln = snprintf(full, sizeof full, "%s.full", sock);
    if (sn < 0 || sn >= (int)sizeof sock
            || rdn < 0 || rdn >= (int)sizeof ready
            || fln < 0 || fln >= (int)sizeof full)
        run_real();
    struct sockaddr_un sa;
    if (strlen(sock) >= sizeof sa.sun_path) run_real();

    int c = -1;
    struct stat pre_st;      /* the socket each connect is about to reach, for retire_stuck */
    int pre_ok = 0;
    for (int attempt = 0; attempt < 2 && c < 0; attempt++) {
        if (!ready_ok(ready)) {
            if (no_spawn()) no_daemon();
            if (argc > 255) run_real();  /* never spawn a daemon with truncated argv */
            char lock[PATH_MAX + 40];
            int lkn = snprintf(lock, sizeof lock, "%s.lock", sock);
            if (lkn < 0 || lkn >= (int)sizeof lock) run_real();
            int lf = open(lock, O_CREAT | O_RDWR, 0600);
            if (lf < 0 || flock(lf, LOCK_EX) != 0) {
                if (lf >= 0) close(lf);
                run_real();  /* repair without serialization is unsafe */
            }
            if (!ready_ok(ready)) {  // still absent/stale under the lock -> start daemon
                if (no_spawn()) {    /* it went away between the checks (retired, idle exit) */
                    flock(lf, LOCK_UN);
                    close(lf);
                    no_daemon();
                }
                const char *what = 0;
                int perr = socket_probe(sock, &what);
                if (perr) {          /* before any marker is touched: nothing to undo */
                    flock(lf, LOCK_UN);
                    close(lf);
                    cold_because(what, perr);
                }
                unlink(ready);       // an old-version handshake must not satisfy the wait below
                unlink(full);
                char warm[PATH_MAX + 40];
                int wn = snprintf(warm, sizeof warm, "%s.warm", sock);
                if (wn < 0 || wn >= (int)sizeof warm) {
                    flock(lf, LOCK_UN);
                    close(lf);
                    run_real();
                }
                int wf = open(warm, O_CREAT | O_WRONLY | O_TRUNC, 0600);
                unsigned char s[16] = {0x23,0x02,0x09,0x0a,0x0b,0,0,0,0,0,0,0,0,0,0,0};
                if (wf < 0 || write(wf, s, 16) != 16) {
                    if (wf >= 0) close(wf);
                    flock(lf, LOCK_UN);
                    close(lf);
                    run_real();
                }
                close(wf);
                pid_t pid = fork();
                if (pid == 0) {
                    setsid();
                    /* The daemon must not name its starter's scratch
                       (drop_starter_scratch), and its cwd is scratch too, so
                       it starts in /. Every path the daemon uses is absolute:
                       the sentinel and outputs sit beside the socket, clients
                       realpath inputs, and the shim is preloaded by an
                       absolute path. */
                    /* LD_PRELOAD splits at spaces, so a link is kept as
                       given (a space-free link to a path with a space still
                       loads). An absolute NVFS_SO goes as is; a relative one
                       would not resolve from /, so it is made absolute from
                       our cwd without resolving links; rso if that fails. */
                    static char pre[PATH_MAX * 2];
                    const char *preload = so;
                    if (so[0] != '/') {
                        char cwd[PATH_MAX];
                        preload = rso;
                        if (getcwd(cwd, sizeof cwd)
                                && strlen(cwd) + strlen(so) + 2 <= sizeof pre) {
                            strcpy(pre, cwd);
                            strcat(pre, "/");
                            strcat(pre, so);
                            preload = pre;
                        }
                    }
                    drop_starter_scratch();
                    (void)!chdir("/");
                    setenv("PWD", "/", 1);   /* PWD names the cwd; OLDPWD a past one */
                    unsetenv("OLDPWD");
                    setenv("LD_PRELOAD", preload, 1);
                    setenv("NVFS_SENTINEL", warm, 1);
                    setenv("NVFS_SOCKET", sock, 1);
                    int dn = open("/dev/null", O_RDWR);
                    if (dn < 0) _exit(127);
                    dup2(dn, 0); dup2(dn, 1); dup2(dn, 2);
                    close_fds_from_3();   /* also closes dn and lf */
                    /* warm with the caller's EXACT flags (input file swapped for
                       the warm sentinel) — the daemon must decode with the same
                       base-address/options its clients will ask for */
                    char *a[256];
                    int an = 0;
                    a[an++] = (char *)rreal;
                    for (int i = 1; i < argc && an < 255; i++)
                        a[an++] = (i == infile_i) ? warm : argv[i];
                    a[an] = 0;
                    execv(rreal, a);
                    _exit(127);
                }
                int st = 0, gone = 0;
                if (pid > 0)
                    for (int t = 0; t < 5000 && access(ready, F_OK) != 0; t++) {
                        int how = daemon_gone(pid, &st);
                        if (how) {           /* it failed to bind or publish: done */
                            gone = access(ready, F_OK) != 0 ? how : 0;
                            break;
                        }
                        struct timespec ts = {0, 1000000};  // 1ms
                        nanosleep(&ts, 0);
                    }
                if (gone) {
                    flock(lf, LOCK_UN);
                    close(lf);
                    if (gone == 2)
                        say("nvdisasm_warm: running cold: the fork-server daemon exited before it "
                            "was ready (its status is gone: SIGCHLD is ignored)\n");
                    else if (WIFSIGNALED(st))
                        say("nvdisasm_warm: running cold: the fork-server daemon was killed by "
                            "signal %d before it was ready\n", WTERMSIG(st));
                    else
                        say("nvdisasm_warm: running cold: the fork-server daemon exited (status "
                            "%d) before it was ready\n", WIFEXITED(st) ? WEXITSTATUS(st) : -1);
                    run_real();
                }
                /* pid < 0 (fork failed): fall through -> ready stays bad -> run_real */
            }
            flock(lf, LOCK_UN);
            close(lf);
        }
        if (!ready_ok(ready)) run_real();

        c = client_socket();
        if (c < 0) cold_because("no client socket can be made here", errno);
        memset(&sa, 0, sizeof sa);
        sa.sun_family = AF_UNIX;
        memcpy(sa.sun_path, sock, strlen(sock) + 1);   /* fits: guarded above */
        pre_ok = !stat(sock, &pre_st);
        if (connect(c, (struct sockaddr *)&sa, sizeof sa) == 0) break;
        int cerr = errno;
        close(c);
        c = -1;
        /* refused here, not dead there: the daemon's socket is never this caller's to repair */
        if (connect_refused(cerr)) cold_because("connect() is refused here", cerr);
        /* dead daemon behind a live-looking .ready (crashed, killed, reboot
           residue): clear it and respawn ONCE; a second failure goes cold.
           The unlinks run ONLY under the spawn lock and ONLY after a fresh
           connect() re-fails there: between our failed connect and here a
           concurrent client may already have repaired (respawned) the daemon,
           and an unguarded unlink would orphan that fresh daemon, unreachable
           until its idle exit. Spawners hold this same
           lock until .ready exists (socket already bound), so the locked
           retry is decisive. */
        if (no_spawn()) {     /* a dead daemon is its owner's to repair */
            if (require_warm()) dprintf(2, "nvdisasm_warm: the daemon for this shape does not answer (NVFS_NO_SPAWN)\n");
            run_real();
        }
        test_hook_repair_hold();
        {
            char lock[PATH_MAX + 40];
            int lkn = snprintf(lock, sizeof lock, "%s.lock", sock);
            if (lkn < 0 || lkn >= (int)sizeof lock) run_real();
            int lf = open(lock, O_CREAT | O_RDWR, 0600);
            if (lf < 0 || flock(lf, LOCK_EX) != 0) {
                if (lf >= 0) close(lf);
                run_real();  /* never unlink a socket without owning its lock */
            }
            c = client_socket();
            int serr = errno;
            pre_ok = !stat(sock, &pre_st);
            if (c < 0) {   /* nothing was reached, so nothing is known to be dead */
                flock(lf, LOCK_UN);
                close(lf);
                cold_because("no client socket can be made here", serr);
            }
            if (connect(c, (struct sockaddr *)&sa, sizeof sa) == 0) {
                flock(lf, LOCK_UN);
                close(lf);
                break;   /* repaired by someone else while we stalled: use it */
            }
            int rerr = errno;
            close(c);
            c = -1;
            if (connect_refused(rerr)) {   /* as above: never unlink what we could not reach */
                flock(lf, LOCK_UN);
                close(lf);
                cold_because("connect() is refused here", rerr);
            }
            unlink(sock);
            unlink(ready);
            unlink(full);
            flock(lf, LOCK_UN);
            close(lf);
        }
    }
    if (c < 0) run_real();
    /* the socket this call reached: the path named the same inode just before and just after the
       connect, so a socket a retire and a respawn put there in between is never taken for it */
    struct stat conn_st;
    int conn_known = pre_ok && !stat(sock, &conn_st) && same_socket(&conn_st, &pre_st);

    /* The pid alone is not unique: wrappers in two pid namespaces (sandboxes) that share the
       cache dir can have the same pid, and one would read the other's output. */
    unsigned long long nonce = 0;
    if (getrandom(&nonce, sizeof nonce, GRND_NONBLOCK) != (ssize_t)sizeof nonce)
        nonce = (unsigned long long)(uintptr_t)&nonce ^ (unsigned long long)time(NULL);
    char outp[PATH_MAX + 64], errp[PATH_MAX + 64];
    int on = snprintf(outp, sizeof outp, "%s.o.%d.%llx", sock, getpid(), nonce);
    int en = snprintf(errp, sizeof errp, "%s.e.%d.%llx", sock, getpid(), nonce);
    if (on < 0 || on >= (int)sizeof outp || en < 0 || en >= (int)sizeof errp) {
        close(c);
        run_real();
    }
    char req[NVFS_REQ_MAX];
    int rn = snprintf(req, sizeof req, NVFS_REQ_FMT, rin, outp, errp);
    if (rn < 0 || rn >= (int)sizeof req) { close(c); run_real(); }  // never send a truncated request
    struct stat old_full;
    int old_full_valid = wait_full && !stat(full, &old_full);
    /* MSG_NOSIGNAL: a daemon that gave up waiting for this request (its request
       deadline: we were descheduled after connect) has closed the connection,
       and the send must fail into the cold path, not kill us with SIGPIPE. */
    test_hook_send_hold();
    if (send(c, req, (size_t)rn, MSG_NOSIGNAL) != (ssize_t)rn) { close(c); run_real(); }
    char rb[64];
    /* A stop and continue of this client (Ctrl-Z, a cgroup freeze) ends a read that has a timeout
       with EINTR on Linux, and the daemon may still be decoding, so the read goes on for what is left
       of the bound, never a fresh one; past it, a read that does not wait takes a reply already
       there (one that came while this client was stopped included) and ends the wait. */
    int total = 0, bound = client_timeout_ms();
    int stuck = 0;
    struct timespec t0, now;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    while (total < (int)sizeof rb - 1) {
        int r = read(c, rb + total, (size_t)((int)sizeof rb - 1 - total));
        if (r > 0) {
            total += r;
            if (memchr(rb, '\n', (size_t)total)) break;
            continue;
        }
        if (r == 0) break;
        if (errno != EINTR) {
            if (errno == EAGAIN || errno == EWOULDBLOCK) stuck = 1;
            break;
        }
        clock_gettime(CLOCK_MONOTONIC, &now);
        long left = bound - ((now.tv_sec - t0.tv_sec) * 1000L + (now.tv_nsec - t0.tv_nsec) / 1000000L);
        if (left < 1) {      /* EAGAIN when nothing came: the bound has passed */
            r = recv(c, rb + total, (size_t)((int)sizeof rb - 1 - total), MSG_DONTWAIT);
            if (r > 0) total += r;
            else if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) stuck = 1;
            break;
        }
        struct timeval tv = {left / 1000, (left % 1000) * 1000};
        if (setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv)) {
            errno = EIO;     /* an unbounded wait is not allowed: go cold, retire nothing */
            total = 0;
            break;
        }
    }
    int n = total;
    close(c);
    if (n <= 0) {
        /* no reply: the daemon died, or is stopped past the client bound. A worker that resumes
           later finds this client gone and removes the files it made (nvfs.c report_rc). */
        unlink(outp);
        unlink(errp);
        if (stuck && conn_known && !no_spawn()) retire_stuck(sock, ready, full, &conn_st);
        run_real();
    }
    rb[n] = 0;
    /* "ERR ..." (or any non-numeric response) is a transport/infra failure:
       the request was NOT decoded — go cold instead of fabricating rc/output. */
    if (!strncmp(rb, NVFS_RSP_ERR_PREFIX, strlen(NVFS_RSP_ERR_PREFIX))) {
        unlink(outp);
        unlink(errp);
        run_real();
    }
    char *rend = NULL;
    errno = 0;
    long rval = strtol(rb, &rend, 10);
    if (errno == ERANGE || rend == rb || (*rend != '\n' && *rend != '\0')
            || rval < INT_MIN || rval > INT_MAX) {
        unlink(outp);
        unlink(errp);
        run_real();
    }
    int rc = (int)rval;
    cat_to(outp, 1);
    cat_to(errp, 2);
    unlink(outp);
    unlink(errp);
    /* Proactive prewarm asks for a restored reserve, not merely one successful
       decode. A replacement creates .full with a new inode after this request
       has consumed its worker; a stale pre-request marker cannot satisfy it. */
    if (wait_full
            && !wait_for_new_full(full, old_full_valid, &old_full, 30000)) {
        dprintf(2, "nvdisasm_warm: hot reserve did not become full\n");
        return rc ? rc : 125;
    }
    return rc;
}
