// nvdisasm fork-server (LD_PRELOAD). See README.md.
//
// nvdisasm --binary rebuilds ~39MB of arch decode tables in the heap every
// process (~160ms, pure CPU, input-independent). It fopen's the input twice —
// read #1 builds tables, then re-opens for a self-contained decode pass. This
// shim turns that re-open into an AFL-style fork-server: tables build ONCE.
// Socket mode then pre-forks a hot reserve (80 workers by default).  Each idle
// worker privately prepares 16 MiB of allocator backing before accepting one
// request, so both fork and the decode pass's ~10 MiB of minor-fault/COW work
// happen before the request's latency clock.  A worker returns its request file
// from fopen (with stdout/stderr redirected), decodes once, and exits; the warm
// parent replenishes the reserve.
//
// Wire protocol: nvfs_proto.h (the ONE definition; the Python client parses it
// too). Infra failures (fork/freopen/bad request) are reported as explicit
// "ERR ..." responses — NEVER as a fabricated rc — so clients can fall back
// cold instead of persisting a false oracle verdict.
//
// Two backends, chosen at the warm parent's fopen #2:
//   PIPE (default): request FD env NVFS_REQ_FD -> "<in>\t<out>\t<err>\n",
//     response FD env NVFS_RSP_FD <- "<rc>\n" | "ERR <what>\n". Single
//     in-process client. Leaves at EOF or after NVFS_IDLE_EXIT_S idle.
//   SOCKET (env NVFS_SOCKET=<path>): listen on a UNIX socket; each connection
//     sends "<in>\t<out>\t<err>\n" and reads "<rc>\n" | "ERR <what>\n".
//     Concurrent clients are served by a preforked hot reserve.  The parent
//     publishes "<path>.ready" after its first fully prepared worker and
//     "<path>.full" whenever the entire reserve is prepared and idle. Workers
//     report their own exit code over the connection; the parent reaps them.
//     Refill prepares at most two concurrently while >16 workers remain ready,
//     then becomes uncapped below that latency-reserve low-water mark.
//
// Socket reserve config:
//   NVFS_PREFORK       worker count (default 80, 0 restores fork-on-demand)
//   NVFS_PRETOUCH_MB   private allocator preparation per worker (default 16)
//   NVFS_REFILL_CONCURRENCY  maximum simultaneous replacement preps (default 2)
//   NVFS_REFILL_LOW_WATER    ready workers that trigger uncapped refill (default 16)
//   NVFS_IDLE_EXIT_S   seconds without a request before the daemon leaves, in
//                      both modes (default 3600, also for 0; see idle_exit_ms)
#define _GNU_SOURCE
#if defined(__linux__) && !defined(_FORTIFY_SOURCE)
#define _FORTIFY_SOURCE 2
#endif
#include <stdint.h>
#include <stdio.h>
#include <dlfcn.h>
#include <string.h>
#include <stdlib.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <unistd.h>
#include <signal.h>
#include <time.h>
#include <poll.h>
#include <sys/file.h>
#include <sys/prctl.h>
#include <sys/signalfd.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <sys/socket.h>
#include <sys/un.h>

#include "nvfs_proto.h"

#if NVFS_DEFAULT_IDLE_EXIT_S < 1 || NVFS_DEFAULT_IDLE_EXIT_S > NVFS_MAX_IDLE_EXIT_S
#error "NVFS_DEFAULT_IDLE_EXIT_S must be 1..NVFS_MAX_IDLE_EXIT_S seconds"
#endif

/* Every client sends its one request line right after connect(). One that
   sent nothing held the on-demand parent, or a reserve worker and with it the
   idle clock, for as long as it kept the connection open: a request must
   arrive whole within this. */
#ifndef NVFS_REQ_TIMEOUT_MS
#define NVFS_REQ_TIMEOUT_MS 10000
#endif
/* A reserve none of whose workers reports ready by then gives up (exit 3). */
#ifndef NVFS_STARTUP_TIMEOUT_MS
#define NVFS_STARTUP_TIMEOUT_MS 30000
#endif

static int cnt = 0, is_child = 0, worker_conn = -1;
static char child_req[NVFS_REQ_MAX];   // >= any request line, so never truncated
// the request's output files, which a worker whose client is gone removes (report_rc)
static char child_out[NVFS_REQ_MAX], child_err[NVFS_REQ_MAX];
static FILE *(*real_fopen)(const char *, const char *) = 0;
static void (*real_exit)(int) __attribute__((noreturn)) = 0;

// split "<in>\t<out>\t<err>\n" (NVFS_REQ_FMT) in place; returns 0 on success
static int parse(char *line, char **in, char **out, char **err) {
    char *t1 = strchr(line, '\t'); if (!t1) return -1; *t1 = 0;
    char *t2 = strchr(t1 + 1, '\t'); if (!t2) return -1; *t2 = 0;
    if (strchr(t2 + 1, '\t')) return -1;
    char *nl = strchr(t2 + 1, '\n');
    if (!nl || nl[1] || !line[0] || !t1[1] || !t2[1]) return -1;
    *nl = 0;
    // v2 is path-based and daemon cwd-independent: every path is absolute.
    if (line[0] != '/' || t1[1] != '/' || t2[1] != '/') return -1;
    *in = line; *out = t1 + 1; *err = t2 + 1;
    return 0;
}

static long long monotonic_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) return 0;
    return (long long)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

/* SOCK_STREAM preserves bytes, not writes. Read exactly one newline-framed
   request; reject EOF/oversize/NVFS_REQ_TIMEOUT_MS instead of parsing a
   fragmented prefix. */
static int read_request(int fd, char *line) {
    size_t used = 0;
    long long deadline = monotonic_ms() + NVFS_REQ_TIMEOUT_MS;
    while (used < NVFS_REQ_MAX - 1) {
        long long left = deadline - monotonic_ms();
        struct pollfd p = {.fd = fd, .events = POLLIN};
        int r = left > 0 ? poll(&p, 1, (int)left) : 0;
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return -1;
        ssize_t n = read(fd, line + used, NVFS_REQ_MAX - 1 - used);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return -1;
        used += (size_t)n;
        line[used] = 0;
        char *nl = memchr(line, '\n', used);
        if (nl) return nl == line + used - 1 ? 0 : -1;
    }
    return -1;
}

// explicit transport/infra failure — the client must go cold, never cache this.
// MSG_NOSIGNAL: a client that hung up before its answer took the on-demand
// parent down with SIGPIPE (Opus, nvfs-idle review), and the daemon with it.
static int write_all_fd(int fd, const char *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(fd, buf + off, len - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        off += (size_t)w;
    }
    return 0;
}

static void infra_err(int conn, int rspfd, const char *what) {
    char b[128];
    int n = snprintf(b, sizeof b, NVFS_RSP_ERR_PREFIX "%s\n", what);
    if (n <= 0) return;
    if (n > (int)sizeof b - 1) n = (int)sizeof b - 1;
    if (conn >= 0) {
        size_t off = 0;
        while (off < (size_t)n) {
            ssize_t w = send(conn, b + off, (size_t)n - off, MSG_NOSIGNAL);
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) break;
            off += (size_t)w;
        }
    } else if (rspfd >= 0) {
        (void)write_all_fd(rspfd, b, (size_t)n);
    }
}

/* nvdisasm's legal singleton decode pass grows/touches roughly 10 MiB after
   the fork.  Prepare reusable allocator backing in each idle child so those
   faults and COW copies happen before it advertises READY.

   A tiny live allocation above the freed page blocks prevents glibc from
   trimming the prepared span without changing global mallopt policy.  Blocks
   are zero-filled (not poisoned) so allocator preparation cannot expose a new
   nonzero stale-byte pattern to proprietary code.  The guard is intentionally
   retained for this one-shot worker.  Allocation failure is a performance
   degradation, never an oracle failure. */
static int prepare_worker_heap(int mb) {
    if (mb <= 0) return 1;
    long page_l = sysconf(_SC_PAGESIZE);
    size_t page = page_l > 0 ? (size_t)page_l : 4096;
    size_t bytes = (size_t)mb * 1024 * 1024;
    size_t n = bytes / page;
    if (!n) return 1;
    void **blocks = calloc(n, sizeof(*blocks));
    if (!blocks) return 0;
    size_t made = 0;
    for (; made < n; made++) {
        blocks[made] = malloc(page);
        if (!blocks[made]) break;
        memset(blocks[made], 0, page);
        __asm__ __volatile__("" : : "r"(blocks[made]) : "memory");
    }
    /* Allocated while every page block is still live, so this guard sits
       above their span and keeps the coalesced free region below it resident. */
    int complete = made == n;
    volatile unsigned char *guard = malloc(64);
    if (guard) *guard = 0;
    while (made) free(blocks[--made]);
    free(blocks);
    (void)guard;
    return guard != NULL && complete;
}

/* child: redirect + return the request input FILE*; parent: NULL with
   *forked=1; fork() failure: NULL with *forked=0 (caller reports ERR). A
   child whose freopen fails reports ERR itself (socket) or exits
   NVFS_EXIT_FREOPEN for the pipe parent to map — it never decodes into the
   daemon's own stdout and never lets rc=0 stand for a decode that went
   nowhere. */
static FILE *fork_worker(const char *in, const char *out, const char *err,
                         const char *mode, int conn, int *forked, pid_t *out_pid) {
    pid_t pid = fork();
    if (pid < 0) { *forked = 0; return NULL; }
    *forked = 1;
    if (out_pid) *out_pid = pid;
    if (pid != 0) return NULL;  // parent
    is_child = 1;
    worker_conn = conn;
    snprintf(child_req, sizeof child_req, "%s", in);
    snprintf(child_out, sizeof child_out, "%s", out);
    snprintf(child_err, sizeof child_err, "%s", err);
    if (!freopen(out, "w", stdout) || !freopen(err, "w", stderr)) {
        infra_err(conn, -1, "freopen");
        worker_conn = -1;
        _exit(NVFS_EXIT_FREOPEN);   // _exit: skips the exit() rc-report hook
    }
    return real_fopen(child_req, mode);
}

static int parse_fd_env(const char *name) {
    const char *s = getenv(name);
    if (!s || !*s || *s < '0' || *s > '9') return -1;
    char *end = NULL;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno || end == s || *end || v <= 2 || v > INT_MAX) return -1;
    return (int)v;
}

static int idle_exit_ms(void);

/* rsi_core.nvdisasm starts pipe daemons only on a shim that holds this string
   (_PIPE_IDLE_MARK), so it never uses a build from before the idle exit below,
   whose daemons would wait for a request for good. */
static const char pipe_idle_mark[] __attribute__((used)) = "nvfs-pipe-idle-exit";

/* A pipe daemon leaves at EOF, and after NVFS_IDLE_EXIT_S seconds without a
   request, so one its client stopped using holds no memory. reqf's buffer is
   empty whenever this waits, since the client sends a request only after it
   has read the answer to the last one. */
static FILE *serve_pipe(const char *mode) {
    int reqfd = parse_fd_env("NVFS_REQ_FD"), rspfd = parse_fd_env("NVFS_RSP_FD");
    if (reqfd <= 2 || rspfd <= 2 || reqfd == rspfd) real_exit(3);
    FILE *reqf = fdopen(reqfd, "r");
    if (!reqf) real_exit(3);
    char line[NVFS_REQ_MAX], *in, *out, *err;
    int idle_ms = idle_exit_ms();
    for (;;) {
        struct pollfd p = {.fd = reqfd, .events = POLLIN};
        int r;
        do r = poll(&p, 1, idle_ms); while (r < 0 && errno == EINTR);
        if (r == 0 || !fgets(line, sizeof line, reqf)) break;
        if (parse(line, &in, &out, &err)) { infra_err(-1, rspfd, "bad request"); continue; }
        int forked;
        pid_t child_pid = -1;
        FILE *f = fork_worker(in, out, err, mode, -1, &forked, &child_pid);
        if (is_child) {
            fclose(reqf);
            if (rspfd != reqfd) close(rspfd);
            return f;          // child: decode, or NULL as nvdisasm's own fopen
        }
        if (!forked) { infra_err(-1, rspfd, "fork"); continue; }
        int st = 0;                      // parent (single client -> serial ok)
        pid_t w;
        do w = waitpid(child_pid, &st, 0); while (w < 0 && errno == EINTR);
        if (w < 0) { infra_err(-1, rspfd, "waitpid"); continue; }
        if (WIFEXITED(st)) {
            int rc = WEXITSTATUS(st);
            if (rc == NVFS_EXIT_FREOPEN) infra_err(-1, rspfd, "freopen");
            else dprintf(rspfd, "%d\n", rc);
        } else if (WIFSIGNALED(st)) {
            dprintf(rspfd, "%d\n", -WTERMSIG(st));  // subprocess-style parity
        } else {
            infra_err(-1, rspfd, "wait");
        }
    }
    real_exit(0);
}

static int peer_is_ours(int c) {
    struct ucred cred;
    socklen_t n = sizeof cred;
    return getsockopt(c, SOL_SOCKET, SO_PEERCRED, &cred, &n) == 0
        && n == sizeof cred && cred.uid == geteuid();
}

/* The socket file bind_socket() made: leave_socket() removes only that one. */
static struct stat bound_sock;

static int bind_socket(const char *path) {
    int ls = socket(AF_UNIX, SOCK_STREAM, 0);
    if (ls < 0) return -1;
    struct sockaddr_un a; memset(&a, 0, sizeof a); a.sun_family = AF_UNIX;
    if (strlen(path) >= sizeof a.sun_path) { close(ls); return -1; }
    memcpy(a.sun_path, path, strlen(path) + 1);
    unlink(path);
    /* the mode is set before listen: no client reaches the socket before its ctime is final, which
       the client's same_socket() compares */
    mode_t old_mask = umask(0177);
    int bind_rc = bind(ls, (struct sockaddr *)&a, sizeof a);
    int bind_err = errno;
    umask(old_mask);
    if (bind_rc) {
        errno = bind_err;
        close(ls);
        return -1;
    }
    (void)chmod(path, 0600);
    if (listen(ls, 256)) {
        close(ls);
        return -1;
    }
    (void)lstat(path, &bound_sock);
    return ls;
}

/* Handshakes are replaced atomically: a client sees either no marker or one
   complete protocol-version line, never a just-created empty file. */
static int publish_marker(const char *path, const char *suffix) {
    char marker[4200], tmp[4250], body[32];
    if (snprintf(marker, sizeof marker, "%s%s", path, suffix) >= (int)sizeof marker)
        return -1;
    if (snprintf(tmp, sizeof tmp, "%s.tmp.%d", marker, getpid()) >= (int)sizeof tmp)
        return -1;
    int fd = open(tmp, O_CREAT | O_WRONLY | O_TRUNC, 0600);
    if (fd < 0) return -1;
    int n = snprintf(body, sizeof body, "%d\n", NVFS_PROTO_VERSION);
    int write_ok = (n > 0 && write_all_fd(fd, body, (size_t)n) == 0);
    int saved = errno;
    if (close(fd) || !write_ok || rename(tmp, marker)) {
        if (!write_ok) errno = saved;
        unlink(tmp);
        return -1;
    }
    return 0;
}

static void remove_marker(const char *path, const char *suffix) {
    char marker[4200];
    if (snprintf(marker, sizeof marker, "%s%s", path, suffix) < (int)sizeof marker)
        unlink(marker);
}

/* Idle exit. A daemon outlives the job that started it, so after
   NVFS_IDLE_EXIT_S seconds without a request it leaves. 0 is the default, not
   "never": a daemon that never leaves keeps its starter's systemd scope alive
   until someone kills it. shutdown(SHUT_RD) on the listener refuses every
   later connect (nvdisasm_warm repairs a refused connect by respawning) and
   keeps the connects already queued acceptable; accept() fails once that
   queue is dry, so every queued request is answered before the daemon
   leaves. */
static int idle_exit_ms(void) {
    int s = nvfs_env_uint("NVFS_IDLE_EXIT_S", NVFS_DEFAULT_IDLE_EXIT_S,
                          NVFS_MAX_IDLE_EXIT_S);
    return 1000 * (s ? s : NVFS_DEFAULT_IDLE_EXIT_S);
}

/* Test-only stall point (tests/test_forkserver.py, -DNVFS_TEST_HOOKS): with
   NVFS_TEST_IDLE_HOLD=<path> set, an idle exit that has decided to leave makes
   <path>.held and waits while <path> exists, before it refuses connects. */
#ifdef NVFS_TEST_HOOKS
static void test_hook_idle_hold(void) {
    const char *hold = getenv("NVFS_TEST_IDLE_HOLD");
    char held[4200];
    if (!hold || !*hold || snprintf(held, sizeof held, "%s.held", hold) >= (int)sizeof held)
        return;
    close(open(held, O_CREAT | O_WRONLY, 0600));
    while (access(hold, F_OK) == 0) {
        struct timespec ts = {0, 5000000};   /* 5ms */
        nanosleep(&ts, 0);
    }
}
/* With NVFS_TEST_WORKER_HOLD=<path> set, a reserve worker waits while <path>
   exists before it reports ready. */
static void test_hook_worker_hold(void) {
    const char *hold = getenv("NVFS_TEST_WORKER_HOLD");
    while (hold && *hold && access(hold, F_OK) == 0) {
        struct timespec ts = {0, 5000000};   /* 5ms */
        nanosleep(&ts, 0);
    }
}
#else
static void test_hook_idle_hold(void) {}
static void test_hook_worker_hold(void) {}
#endif

/* Leave once the queue is dry. The socket and its handshakes go under the
   clients' spawn lock, and only while the path still names this daemon's
   socket: a respawned daemon owns them otherwise. */
static void __attribute__((noreturn)) leave_socket(const char *path) {
    char lock[4200];
    struct stat now;
    int lf = snprintf(lock, sizeof lock, "%s.lock", path) < (int)sizeof lock
        ? open(lock, O_CREAT | O_RDWR | O_CLOEXEC, 0600) : -1;
    if (lf >= 0 && !flock(lf, LOCK_EX) && !lstat(path, &now)
            && now.st_dev == bound_sock.st_dev && now.st_ino == bound_sock.st_ino) {
        unlink(path);
        remove_marker(path, ".ready");
        remove_marker(path, ".full");
    }
    real_exit(0);                        // exit drops the lock
}

/* One accepted connection, answered by a fresh fork of this warm template.
   The worker (is_child) gets the request's FILE* (NULL when its input cannot
   be opened, as nvdisasm's own fopen would); the parent gets NULL, with the
   connection handed to the worker or refused. */
static FILE *serve_conn(int c, const char *mode) {
    char line[NVFS_REQ_MAX], *in, *out, *err;
    int forked = 1;
    if (!peer_is_ours(c)) infra_err(c, -1, "peer uid");
    else if (read_request(c, line) || parse(line, &in, &out, &err)) infra_err(c, -1, "bad request");
    else {
        FILE *f = fork_worker(in, out, err, mode, c, &forked, NULL);
        if (is_child) return f;          // worker: keep c, decode; rc via exit hook
        if (!forked) infra_err(c, -1, "fork");
    }
    close(c);
    return NULL;
}

static FILE *serve_socket_ondemand(const char *path, const char *mode) {
    signal(SIGCHLD, SIG_IGN);            // auto-reap workers -> concurrent, no zombies
    remove_marker(path, ".ready");
    remove_marker(path, ".full");
    int ls = bind_socket(path);
    if (ls < 0) real_exit(3);
    if (publish_marker(path, ".ready") || publish_marker(path, ".full")) real_exit(3);
    int idle_ms = idle_exit_ms(), closing = 0;
    for (;;) {
        if (!closing) {
            struct pollfd p = {.fd = ls, .events = POLLIN};
            int r = poll(&p, 1, idle_ms);
            if (r == 0) {
                test_hook_idle_hold();
                closing = !shutdown(ls, SHUT_RD);
            }
            if (r < 0 || (r == 0 && !closing)) continue;
        }
        int c = accept(ls, 0, 0);
        if (c < 0) {
            if (closing && errno != EINTR) leave_socket(path);   // the queue is dry
            continue;
        }
        FILE *f = serve_conn(c, mode);
        if (is_child) { close(ls); return f; }
    }
}

enum worker_state {
    WORKER_EMPTY = 0,
    WORKER_STARTING,
    WORKER_READY,
    WORKER_ACTIVE,
};

enum worker_event_kind {
    WORKER_EVENT_READY = 'R',
    WORKER_EVENT_CLAIMED = 'C',
};

struct worker_event {
    pid_t pid;
    uint64_t cookie;
    unsigned char kind;
};

struct worker_slot {
    pid_t pid;
    uint64_t cookie;
    enum worker_state state;
};

static int worker_event_send(int fd, uint64_t cookie, unsigned char kind) {
    struct worker_event event;
    memset(&event, 0, sizeof event);
    event.pid = getpid();
    event.cookie = cookie;
    event.kind = kind;
    ssize_t n;
    do n = send(fd, &event, sizeof event, 0); while (n < 0 && errno == EINTR);
    return n == (ssize_t)sizeof event ? 0 : -1;
}

/* One pristine worker forked from the post-table-build parent. It privately
   prepares allocator backing, acknowledges readiness, then accepts and decodes
   exactly one request. PR_SET_PDEATHSIG plus the getppid recheck closes the
   parent-death race: idle children never outlive/orphan the daemon. */
static FILE *prefork_worker(int ls, const char *mode, pid_t parent,
                            int event_fd, uint64_t cookie, int pretouch_mb) {
    if (prctl(PR_SET_PDEATHSIG, SIGKILL) || getppid() != parent) _exit(122);
    if (!prepare_worker_heap(pretouch_mb)) _exit(123);
    test_hook_worker_hold();
    if (worker_event_send(event_fd, cookie, WORKER_EVENT_READY)) _exit(123);
    int c;
    do c = accept(ls, 0, 0); while (c < 0 && errno == EINTR);
    if (c < 0) _exit(124);
    if (worker_event_send(event_fd, cookie, WORKER_EVENT_CLAIMED)) {
        close(c);
        _exit(124);
    }
    close(event_fd);
    close(ls);
    if (!peer_is_ours(c)) {
        infra_err(c, -1, "peer uid");
        close(c);
        _exit(125);
    }
    char line[NVFS_REQ_MAX], *in, *out, *err;
    if (read_request(c, line) || parse(line, &in, &out, &err)) {
        infra_err(c, -1, "bad request");
        close(c);
        _exit(126);
    }
    is_child = 1;
    worker_conn = c;
    snprintf(child_req, sizeof child_req, "%s", in);
    snprintf(child_out, sizeof child_out, "%s", out);
    snprintf(child_err, sizeof child_err, "%s", err);
    if (!freopen(out, "w", stdout) || !freopen(err, "w", stderr)) {
        infra_err(c, -1, "freopen");
        worker_conn = -1;
        _exit(NVFS_EXIT_FREOPEN);
    }
    return real_fopen(child_req, mode);
}

static int slot_count(struct worker_slot *slots, int workers,
                      enum worker_state state) {
    int count = 0;
    for (int i = 0; i < workers; i++)
        count += state == WORKER_EMPTY
            ? slots[i].state != WORKER_EMPTY : slots[i].state == state;
    return count;
}

static struct worker_slot *slot_by_pid(
        struct worker_slot *slots, int workers, pid_t pid, uint64_t cookie) {
    for (int i = 0; i < workers; i++)
        if (slots[i].pid == pid && slots[i].cookie == cookie) return &slots[i];
    return NULL;
}

static struct worker_slot *empty_slot(struct worker_slot *slots, int workers) {
    for (int i = 0; i < workers; i++)
        if (slots[i].state == WORKER_EMPTY) return &slots[i];
    return NULL;
}

static pid_t start_prefork_worker(
        int ls, const char *mode, pid_t parent, int event_parent_fd,
        int event_child_fd, int sigfd, const sigset_t *sigmask,
        uint64_t cookie, int pretouch_mb, FILE **child_file) {
    pid_t pid = fork();
    if (pid != 0) return pid;
    close(event_parent_fd);
    close(sigfd);
    (void)sigprocmask(SIG_UNBLOCK, sigmask, NULL);
    *child_file = prefork_worker(
        ls, mode, parent, event_child_fd, cookie, pretouch_mb);
    return 0;
}

static FILE *serve_socket_prefork(const char *path, const char *mode,
                                  int workers, int pretouch_mb, int refill_cap,
                                  int refill_low_water) {
    /* SIGCHLD is consumed through signalfd so preparation events and exits are
       supervised in one poll loop. Reset an inherited explicit SIG_IGN first,
       otherwise Linux auto-reaps children before waitpid can account for them.
       This is Linux-specific, like PDEATHSIG. */
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = SIG_DFL;
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGCHLD, &sa, NULL)) real_exit(3);
    sigset_t sigmask;
    sigemptyset(&sigmask);
    sigaddset(&sigmask, SIGCHLD);
    if (sigprocmask(SIG_BLOCK, &sigmask, NULL)) real_exit(3);
    int sigfd = signalfd(-1, &sigmask, SFD_CLOEXEC | SFD_NONBLOCK);
    if (sigfd < 0) real_exit(3);

    remove_marker(path, ".ready");
    remove_marker(path, ".full");
    int ls = bind_socket(path);
    if (ls < 0) real_exit(3);
    int events[2];
    if (socketpair(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0, events)) real_exit(3);
    int flags = fcntl(events[0], F_GETFL);
    if (flags < 0 || fcntl(events[0], F_SETFL, flags | O_NONBLOCK)) real_exit(3);

    struct worker_slot *slots = calloc((size_t)workers, sizeof *slots);
    if (!slots) real_exit(3);
    pid_t parent = getpid();
    uint64_t next_cookie = 1;
    int ready_published = 0, full_published = 0;
    int backoff_ms = 10;
    long long next_retry_ms = 0;
    long long startup_deadline_ms = monotonic_ms() + NVFS_STARTUP_TIMEOUT_MS;
    /* The idle clock runs from the last claim or the last busy worker's exit.
       Once closing (connects refused), refill stops and every worker leaves:
       a ready one takes a queued request or fails accept(), and an active one
       finishes its request, since PDEATHSIG would kill it with the parent. */
    int idle_ms = idle_exit_ms(), closing = 0;
    long long busy_ms = monotonic_ms();

    /* Fixed total capacity bounds active+idle memory. Startup may prepare the
       entire reserve in parallel. Steady refill is capped while the ready
       reserve is healthy, then becomes urgent/uncapped at the low-water mark. */
    for (;;) {
        int busy = 0;
        /* Apply every framed worker event before reaping: a READY+CLAIMED
           worker can exit before the parent next runs, and its datagrams retain
           the state transition needed to remove a stale .full marker. */
        for (;;) {
            struct worker_event event;
            ssize_t n = recv(events[0], &event, sizeof event, MSG_DONTWAIT);
            if (n < 0 && errno == EINTR) continue;
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) break;
            if (n != (ssize_t)sizeof event) {
                if (n < 0) real_exit(3);
                continue;
            }
            struct worker_slot *slot =
                slot_by_pid(slots, workers, event.pid, event.cookie);
            if (!slot) continue;          // delayed event from a reaped worker
            if (event.kind == WORKER_EVENT_READY
                    && slot->state == WORKER_STARTING) {
                slot->state = WORKER_READY;
                backoff_ms = 10;          // readiness, not fork(), proves recovery
                next_retry_ms = 0;
            } else if (event.kind == WORKER_EVENT_CLAIMED
                    && slot->state == WORKER_READY) {
                slot->state = WORKER_ACTIVE;
                busy = 1;
            }
        }

        struct signalfd_siginfo si;
        while (read(sigfd, &si, sizeof si) == (ssize_t)sizeof si) {}
        for (;;) {
            int status;
            pid_t dead = waitpid(-1, &status, WNOHANG);
            if (dead <= 0) break;
            struct worker_slot *slot = slot_by_pid(slots, workers, dead, 0);
            if (!slot) {
                /* Cookies are not available from waitpid; PID is sufficient
                   while a live slot owns it and PID reuse cannot precede reap. */
                for (int i = 0; i < workers; i++)
                    if (slots[i].pid == dead) { slot = &slots[i]; break; }
            }
            if (!slot) continue;
            busy |= slot->state == WORKER_ACTIVE;
            if (slot->state == WORKER_STARTING) {
                long long now = monotonic_ms();
                if (next_retry_ms <= now) next_retry_ms = now + backoff_ms;
                if (backoff_ms < 1000) {
                    backoff_ms *= 2;
                    if (backoff_ms > 1000) backoff_ms = 1000;
                }
            }
            memset(slot, 0, sizeof *slot);
        }

        int ready = slot_count(slots, workers, WORKER_READY);
        int starting = slot_count(slots, workers, WORKER_STARTING);
        int active = slot_count(slots, workers, WORKER_ACTIVE);
        if (!ready_published && ready > 0) {
            if (publish_marker(path, ".ready")) real_exit(3);
            ready_published = 1;
        }
        /* Once closing, the handshakes are leave_socket()'s: a daemon a client
           respawned meanwhile may own the path's markers. */
        if (!closing && ready == workers && starting == 0 && active == 0) {
            if (!full_published) {
                if (publish_marker(path, ".full")) real_exit(3);
                full_published = 1;
            }
        } else if (!closing && full_published) {
            remove_marker(path, ".full");
            full_published = 0;
        }

        long long now = monotonic_ms();
        if (!ready_published && now >= startup_deadline_ms) real_exit(3);
        int live = ready + starting + active;
        if (busy || active) busy_ms = now;
        if (closing && !live) {
            /* every worker is gone: answer what is still queued, then leave */
            for (;;) {
                int c = accept(ls, 0, 0);
                if (c < 0 && errno == EINTR) continue;
                if (c < 0) leave_socket(path);
                FILE *f = serve_conn(c, mode);
                if (is_child) { close(ls); return f; }
            }
        }
        if (!closing && ready_published && now - busy_ms >= idle_ms) {
            test_hook_idle_hold();
            if (!shutdown(ls, SHUT_RD)) { closing = 1; continue; }
            busy_ms = now;               // not closed: try again a period later
        }
        int start_cap = !ready_published || ready <= refill_low_water
            ? workers : refill_cap;
        while (!closing && live < workers && starting < start_cap
                && (!next_retry_ms || now >= next_retry_ms)) {
            struct worker_slot *slot = empty_slot(slots, workers);
            if (!slot) real_exit(3);
            uint64_t cookie = next_cookie++;
            FILE *child_file = NULL;
            pid_t pid = start_prefork_worker(
                ls, mode, parent, events[0], events[1], sigfd, &sigmask,
                cookie, pretouch_mb, &child_file);
            if (pid == 0) return child_file;
            if (pid < 0) {
                next_retry_ms = now + backoff_ms;
                if (backoff_ms < 1000) {
                    backoff_ms *= 2;
                    if (backoff_ms > 1000) backoff_ms = 1000;
                }
                break;
            }
            slot->pid = pid;
            slot->cookie = cookie;
            slot->state = WORKER_STARTING;
            live++;
            starting++;
        }

        now = monotonic_ms();
        int timeout = -1;
        if (next_retry_ms) {
            long long remaining = next_retry_ms - now;
            timeout = remaining <= 0 ? 0 : remaining > 1000 ? 1000 : (int)remaining;
        }
        if (!closing && ready_published) {
            long long idle_left = busy_ms + idle_ms - now;
            if (idle_left < 0) idle_left = 0;
            if (timeout < 0 || idle_left < timeout) timeout = (int)idle_left;
        }
        /* workers that never report ready would otherwise hold this poll
           forever: the deadline is checked only when the loop wakes */
        if (!ready_published) {
            long long startup_left = startup_deadline_ms - now;
            if (startup_left < 0) startup_left = 0;
            if (timeout < 0 || startup_left < timeout) timeout = (int)startup_left;
        }
        struct pollfd pfds[2] = {
            {.fd = events[0], .events = POLLIN},
            {.fd = sigfd, .events = POLLIN},
        };
        int polled;
        do polled = poll(pfds, 2, timeout); while (polled < 0 && errno == EINTR);
        if (polled < 0) real_exit(3);
    }
}

static FILE *serve_socket(const char *path, const char *mode) {
    int workers = nvfs_env_uint("NVFS_PREFORK", NVFS_DEFAULT_PREFORK, NVFS_MAX_PREFORK);
    int pretouch = nvfs_env_uint(
        "NVFS_PRETOUCH_MB", NVFS_DEFAULT_PRETOUCH_MB, NVFS_MAX_PRETOUCH_MB);
    if (!workers) return serve_socket_ondemand(path, mode);
    int refill = nvfs_env_uint(
        "NVFS_REFILL_CONCURRENCY", NVFS_DEFAULT_REFILL_CONCURRENCY,
        NVFS_MAX_REFILL_CONCURRENCY);
    if (refill < 1) refill = 1;
    if (refill > workers) refill = workers;
    int low_water = nvfs_env_uint(
        "NVFS_REFILL_LOW_WATER", NVFS_DEFAULT_REFILL_LOW_WATER,
        NVFS_MAX_REFILL_LOW_WATER);
    if (low_water > workers) low_water = workers;
    return serve_socket_prefork(
        path, mode, workers, pretouch, refill, low_water);
}

FILE *fopen(const char *path, const char *mode) {
    if (!real_fopen) real_fopen = dlsym(RTLD_NEXT, "fopen");
    if (!real_exit) real_exit = dlsym(RTLD_NEXT, "exit");
    if (!real_fopen) _exit(127);
    if (!real_exit) _exit(127);
    if (!path) return real_fopen(path, mode);
    const char *sent = getenv("NVFS_SENTINEL");
    if (!(sent && strstr(path, sent))) return real_fopen(path, mode);
    if (is_child) return real_fopen(child_req, mode);
    cnt++;
    if (cnt < 2) return real_fopen(path, mode);   // warm read #1 -> tables build ONCE
    const char *sock = getenv("NVFS_SOCKET");
    return (sock && *sock) ? serve_socket(sock, mode) : serve_pipe(mode);
}

// A socket worker reports its exit code back over the connection before dying.
// nvdisasm mostly RETURNS from main (so __libc_start_main's internal exit() is
// NOT interposable) — hence we wrap main via __libc_start_main below AND keep an
// exit() hook, covering both exit paths.
static void report_rc(int code) {
    if (is_child && worker_conn >= 0) {
        fflush(NULL);  // flush the redirected stdout/stderr before signalling done
        char b[16];
        int n = snprintf(b, sizeof b, "%d\n", code);
        // a gone client is no reason to die, but it reads nothing: it gave up on a daemon that
        // was stopped (frozen, a snapshot restored) and ran nvdisasm itself, so nothing else
        // removes the files this worker made after the client's own unlink
        if (n <= 0 || n >= (int)sizeof b || send(worker_conn, b, (size_t)n, MSG_NOSIGNAL) != (ssize_t)n) {
            unlink(child_out);
            unlink(child_err);
        }
        close(worker_conn);
        worker_conn = -1;
    }
}

void exit(int code) {
    if (!real_exit) real_exit = dlsym(RTLD_NEXT, "exit");
    if (!real_exit) _exit(code);
    report_rc(code);
    real_exit(code);
}

static int (*real_main)(int, char **, char **);

static int wrap_main(int argc, char **argv, char **envp) {
    int r = real_main(argc, argv, envp);  // in a worker this returns post-decode
    report_rc(r);
    return r;
}

int __libc_start_main(int (*main)(int, char **, char **), int argc, char **argv,
                      void (*init)(void), void (*fini)(void),
                      void (*rtld_fini)(void), void *stack_end) {
    real_main = main;
    int (*real_lsm)(int (*)(int, char **, char **), int, char **, void (*)(void),
                    void (*)(void), void (*)(void), void *) =
        dlsym(RTLD_NEXT, "__libc_start_main");
    if (!real_lsm) _exit(127);
    return real_lsm(wrap_main, argc, argv, init, fini, rtld_fini, stack_end);
}
