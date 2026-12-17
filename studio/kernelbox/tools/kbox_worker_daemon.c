// kbox_worker_daemon — private iterate-mode CUDA worker.
//
// The Python iterate runtime owns allocation/compilation state and talks to
// this daemon over a Unix socket. The daemon imports VMM handles from the
// manager side, keeps them mapped across launches, and executes kernels in a
// crash-contained CUDA context.

#include "worker_state.h"
#include "oom.h"
#include "confine.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

worker_state_t g_w = {
    .phased_bev = g_w.phased_bound,
    .fits_fd = -1,
    .pair_slot = -1,
};

/* A release swap can pair this worker with a parent from before protocol 22, or a parent from
 * after it with a worker from before, and such a pair runs the old way and
 * never fails. Protocol 22 kept every request, struct, flag and limit of protocol 21 and grew only
 * the hello, so a v21 parent's hello gets the v21 reply below. The parent reads this mark from the
 * binary before it starts one (kernelbox/_worker_spawn.py, _speaks_v21_only): a kbox worker without
 * it is a v21 worker, which it starts on a socket path and greets with the v21 hello. */
#define KBOX_MARK_STR2(x) #x
#define KBOX_MARK_STR(x) KBOX_MARK_STR2(x)
__attribute__((used)) static const char kbox_worker_protocol_mark[] =
    "kbox-worker-protocol=" KBOX_MARK_STR(WORKER_PROTOCOL_VERSION);
/* The server lets a person's kernel run on a GPU whose driver has HMM on only through a worker that
 * turns it off for itself and refuses otherwise (src/worker/worker_uvm.c). It reads this mark from the
 * binary (_worker_spawn.py, _worker_marks), so a worker built before the switch is never trusted with one. */
__attribute__((used)) static const char kbox_worker_hmm_switch_mark[] = "kbox-worker-hmm-switch=1";
#define WORKER_PROTOCOL_V21 21u
_Static_assert(WORKER_PROTOCOL_VERSION == 22,
               "a protocol bump decides again whether the v21 hello below still holds (kbox_protocol.h, VERSION 22)");

void send_status(int sock, uint32_t status, float elapsed_ms) {
    ipc_send_bytes(sock, &status, sizeof(status));
    ipc_send_bytes(sock, &elapsed_ms, sizeof(elapsed_ms));
}

/* Status + elapsed, then `pad` zero bytes. A RUN that promised `pad` bytes
 * of global reads answers with exactly that many bytes on EVERY path, or
 * the client's recv desyncs. pad == 0 is the plain send_status. */
void send_status_pad(int sock, uint32_t status, float elapsed_ms, size_t pad) {
    send_status(sock, status, elapsed_ms);
    if (pad == 0) return;
    char zeros[4096];
    memset(zeros, 0, sizeof(zeros));
    while (pad > 0) {
        size_t chunk = pad > sizeof(zeros) ? sizeof(zeros) : pad;
        ipc_send_bytes(sock, zeros, chunk);
        pad -= chunk;
    }
}

/* Read and discard exactly `len` bytes from the socket. Recoverable RUN error
 * paths must consume every payload segment the client has already sent
 * (func_name / cubin / params) before returning 1, or the leftover bytes are
 * parsed as the next request's worker_config_t on this connection. Returns 0
 * on success, -3 on EOF/error — the file's clean-disconnect code (matches
 * the NOOP drain), NOT -1: a client that hung up mid-payload should cost a
 * connection close, not a whole-daemon exit (cubin cache + VMM arenas). */
int drain_socket_bytes(int sock, uint64_t len) {
    char buf[4096];
    while (len > 0) {
        size_t chunk = len > sizeof(buf) ? sizeof(buf) : (size_t)len;
        if (ipc_recv_bytes(sock, buf, (uint32_t)chunk) != 0)
            return -3;
        len -= chunk;
    }
    return 0;
}

/* Per-connection version handshake.
 *
 * Read the client's 8-byte hello, validate magic + version, send the
 * 16-byte server response. Returns 0 on success, -1 on any failure
 * (in which case the caller should close the socket).
 *
 * On version mismatch we still SEND the server hello with a non-zero
 * status field so the client can see the worker's version and
 * include both numbers in its error. Without that the client only
 * sees a connection drop and can't diagnose.
 */
static int handle_handshake(int sock, uint64_t capabilities) {
    uint32_t client_hello[2];
    if (ipc_recv_bytes(sock, client_hello, sizeof(client_hello)) != 0) {
        fprintf(stderr,
                "[worker] handshake: client disconnected before hello\n");
        return -1;
    }
    worker_server_hello_t server_hello;
    memset(&server_hello, 0, sizeof(server_hello));
    server_hello.magic = WORKER_HELLO_MAGIC;
    server_hello.version = WORKER_PROTOCOL_VERSION;
    server_hello.hello_len = WORKER_SERVER_HELLO_LEN;
    server_hello.capabilities = capabilities;

    if (client_hello[0] != WORKER_HELLO_MAGIC) {
        fprintf(stderr,
                "[worker] handshake: bad magic 0x%08x (expected 0x%08x — "
                "either a stale Python client without hello support OR a "
                "wrong-protocol peer)\n",
                client_hello[0], WORKER_HELLO_MAGIC);
        server_hello.status = 1;  /* bad magic */
        ipc_send_bytes(sock, &server_hello, sizeof(server_hello));
        return -1;
    }
    if (client_hello[1] == WORKER_PROTOCOL_V21) {
        /* the v21 reply: magic, version, status, then the 32-bit capability word with the two
         * bits a v21 parent knows; it never asks for anything protocol 22 added */
        uint32_t v21_hello[4] = {
            WORKER_HELLO_MAGIC, WORKER_PROTOCOL_V21, 0,
            (uint32_t)(capabilities & (WORKER_CAP_ARENA_APPEND | WORKER_CAP_ARENA_REPLACE)),
        };
        if (ipc_send_bytes(sock, v21_hello, sizeof(v21_hello)) != 0) {
            fprintf(stderr, "[worker] handshake: send v21 hello failed\n");
            return -1;
        }
        return 0;
    }
    if (client_hello[1] != WORKER_PROTOCOL_VERSION) {
        fprintf(stderr,
                "[worker] handshake: protocol version mismatch — "
                "client=%u, worker=%u. Rebuild kernelbox/tools/ "
                "(`make tools`) to match.\n",
                client_hello[1], WORKER_PROTOCOL_VERSION);
        server_hello.status = 2;  /* version mismatch */
        ipc_send_bytes(sock, &server_hello, sizeof(server_hello));
        return -1;
    }
    server_hello.status = 0;  /* ok */
    if (ipc_send_bytes(sock, &server_hello, sizeof(server_hello)) != 0) {
        fprintf(stderr,
                "[worker] handshake: send hello failed\n");
        return -1;
    }
    return 0;
}

/* Returns: 0 = success, -1 = fatal error, -2 = shutdown, -3 = client disconnected */
static int handle_request(int sock, CUdevice dev, CUcontext *ctx_ptr, uint32_t *out_cmd) {
    worker_config_t cfg;
    if (ipc_recv_bytes(sock, &cfg, sizeof(cfg)) != 0)
        return -3;  /* client disconnected or recv error */
    if (out_cmd)
        *out_cmd = cfg.request_type;

    /* Shutdown sentinel is recognized ONLY with request_type == 0 (no valid
     * request id is 0; Python's shutdown packet packs request_type=0). Without
     * the request_type gate, a BIND_LAYOUT or fast-path RUN for a kernel whose
     * element count happens to be exactly 0xDEAD (57005) would silently kill
     * the daemon instead of executing. */
    if (cfg.request_type == 0 && cfg.n == WORKER_SHUTDOWN_N &&
        cfg.func_name_len == 0 && cfg.kernel_data_len == 0)
        return -2;

    /* Reject oversized length fields before any malloc.
     * `malloc(cfg->func_name_len + 1)` with UINT32_MAX wraps to
     * malloc(0), then
     * ipc_recv_bytes(..., UINT32_MAX) heap-overflows. Cap at
     * values large enough for real use, small enough that
     * arithmetic overflow is impossible. Send an error status,
     * then return -1 — which EXITS the daemon (main() treats
     * rc<0 other than -2/-3 as fatal), dropping the cubin cache
     * and VMM mappings. That blast radius is deliberate: the
     * unread payload would desync this connection's framing, and
     * a fresh respawned worker is cheaper than a poisoned stream.
     */
    if (cfg.request_type != WORKER_REQ_ARENA_SETUP &&
        (cfg.func_name_len > WORKER_MAX_FUNC_NAME_LEN ||
         cfg.kernel_data_len > WORKER_MAX_KERNEL_DATA_LEN ||
         cfg.param_buffer_len > WORKER_MAX_PARAM_BUFFER_LEN ||
         cfg.chunk_size > WORKER_MAX_CHUNK_SIZE)) {
        fprintf(stderr,
                "[worker] oversized length fields "
                "(func_name_len=%u, kernel_data_len=%u, "
                "param_buffer_len=%u, chunk_size=%llu) — refusing\n",
                cfg.func_name_len, cfg.kernel_data_len,
                cfg.param_buffer_len,
                (unsigned long long)cfg.chunk_size);
        send_status(sock, 1, 0);
        return -1;
    }

    /* A fit still pending from an earlier request (a phased run's own launches, a launch that
     * failed) is not this request's; inside a START_TIMING window END_TIMING writes them. */
    if (!g_w.timing_window)
        exec_fits_drop();
    switch (cfg.request_type) {
    case WORKER_REQ_ARENA_SETUP:
        return handle_arena_setup(sock, &cfg, dev);
    case WORKER_REQ_BIND_LAYOUT:
        return handle_bind_layout(sock, &cfg, dev);
    case WORKER_REQ_RUN:
        return handle_run(sock, &cfg, dev, ctx_ptr);
    case WORKER_REQ_RELEASE:
        return handle_release(sock);
    case WORKER_REQ_SYNC:
        return handle_sync(sock, &cfg, dev, ctx_ptr);
    case WORKER_REQ_START_TIMING:
        return handle_start_timing(sock, &cfg, dev, ctx_ptr);
    case WORKER_REQ_END_TIMING:
        return handle_end_timing(sock, &cfg, dev, ctx_ptr);
    case WORKER_REQ_L2_FLUSH:
        return handle_l2_flush(sock, &cfg, dev);
    case WORKER_REQ_DRAIN_EVENTS:
        return handle_drain_events(sock, &cfg, dev, ctx_ptr);
    case WORKER_REQ_PROFILE_START:
        return handle_profile_control(sock, &cfg, dev, ctx_ptr, 1);
    case WORKER_REQ_PROFILE_STOP:
        return handle_profile_control(sock, &cfg, dev, ctx_ptr, 0);
    case WORKER_REQ_LOAD:
        return handle_load(sock, &cfg);
    case WORKER_REQ_PHASED:
        return handle_phased(sock, &cfg, dev, ctx_ptr);
    case WORKER_REQ_STOP_BACKGROUND:
        return handle_stop_background(sock, &cfg, dev, ctx_ptr);
    case WORKER_REQ_READ_REPLICA:
        return handle_read_replica(sock, &cfg, dev, ctx_ptr);
    case WORKER_REQ_LAUNCH_ATTRS:
        return handle_launch_attrs(sock, &cfg, dev, ctx_ptr);
    case WORKER_REQ_NOOP:
        if (cfg.n > 0 && drain_socket_bytes(sock, cfg.n) != 0)
            return -3;
        send_status(sock, 0, 0);
        return 0;
    default:
        fprintf(stderr, "[worker] Unsupported request_type=%u\n", cfg.request_type);
        send_status(sock, 1, 0);
        return 1;
    }
}

static void sig_handler(int sig) {
    (void)sig;
    g_w.shutdown = 1;
}

/* Wait for POLLIN on `fd`, waking every <= 2s when --parent-pid is active and expiring at
 * `idle_timeout` s. Returns 1 if `fd` is readable/closed, 0 on idle/parent-gone/shutdown, -1 error. */
static int poll_wait_fd(int fd, int idle_timeout) {
    const int64_t idle_limit_ms = (idle_timeout > 0) ? (int64_t)idle_timeout * 1000LL : INT64_MAX;
    int64_t idle_ms = 0;
    while (!g_w.shutdown) {
        if (parent_gone()) {
            fprintf(stderr, "[worker] Parent %d is gone, exiting\n", (int)g_w.parent_pid);
            return 0;
        }
        int64_t wait_ms = idle_limit_ms - idle_ms;
        if (wait_ms <= 0) {
            fprintf(stderr, "[worker] Idle timeout\n");
            return 0;
        }
        if (g_w.parent_pid > 0 && wait_ms > 2000)
            wait_ms = 2000;
        if (wait_ms > INT_MAX)
            wait_ms = INT_MAX;
        struct pollfd pfd = { .fd = fd, .events = POLLIN };
        int pr = poll(&pfd, 1, (int)wait_ms);
        if (pr == 0) {
            if (idle_timeout > 0)
                idle_ms += wait_ms;
            if (idle_timeout > 0 && idle_ms >= idle_limit_ms) {
                fprintf(stderr, "[worker] Idle timeout\n");
                return 0;
            }
            continue;
        }
        if (pr < 0) {
            if (errno == EINTR) continue;
            perror("poll");
            return -1;
        }
        return 1;
    }
    return 0;
}

static int daemon_abort_check(void) {
    return g_w.shutdown || parent_gone();
}

static int serve_client(int client, CUdevice dev, CUcontext *ctx_ptr,
                        int idle_timeout, int check_idle_per_req) {
    if (check_idle_per_req && poll_wait_fd(client, idle_timeout) <= 0) {
        close(client);
        return -2;
    }
    uint64_t caps = (WORKER_CAP_ARENA_APPEND
                     | WORKER_CAP_ARENA_REPLACE
                     | WORKER_CAP_LAUNCH_ATTRS
                     | WORKER_CAP_SMEM_CARVEOUT
                     | WORKER_CAP_BATCH_SCM_RIGHTS
                     | WORKER_CAP_EMBEDDED_L2_FATBIN);
    if (check_idle_per_req)
        caps |= WORKER_CAP_SOCKETPAIR_FD;
    /* Version handshake BEFORE any request processing. */
    if (handle_handshake(client, caps) != 0) {
        close(client);
        return -3;
    }
    timing_new_client();

    int rc = 0;
    int idle_armed = check_idle_per_req;
    int ipc_idle_armed = (idle_timeout > 0);
    while (rc >= 0 && !g_w.shutdown) {
        if (idle_armed && poll_wait_fd(client, idle_timeout) <= 0) {
            rc = -2;
            break;
        }
        uint32_t cmd = 0;
        rc = handle_request(client, dev, ctx_ptr, &cmd);
        /* Keep idle expiry armed while the reserve worker sits pre-checkout (NOOP / ARENA_SETUP);
         * disarm both per-request poll AND ipc_wait_readable idle timeout once a checked-out
         * session sends real work (including recoverable status errors) so pauses between
         * requests never drop the session. */
        if (rc >= 0 && cmd != WORKER_REQ_ARENA_SETUP && cmd != WORKER_REQ_NOOP) {
            idle_armed = 0;
            if (ipc_idle_armed) {
                ipc_idle_armed = 0;
                ipc_set_wait_policy(daemon_abort_check, 0);
            }
        }
    }
    close(client);
    if (rc == -3 && la_disconnect(dev, ctx_ptr) != 0)
        rc = -1;  /* the persisting L2 or a carveout stayed set: exit, so a clean worker respawns */
    return rc;
}

static int parse_long_arg(const char *flag, const char *arg, long min_val, long max_val, long *out) {
    if (!arg || !*arg) {
        fprintf(stderr, "[worker] %s requires a value\n", flag);
        return -1;
    }
    char *end = NULL;
    errno = 0;
    long val = strtol(arg, &end, 10);
    if (errno != 0 || !end || *end != '\0' || val < min_val || val > max_val) {
        fprintf(stderr, "[worker] Invalid %s value: %s\n", flag, arg);
        return -1;
    }
    *out = val;
    return 0;
}

int main(int argc, char **argv) {
    /* The exec wrapper of a worker under NCU or compute-sanitizer (confine.c kbox_confine_exec): the outer
     * layer of the rule set, then the tool in this process's place. */
    if (argc > 1 && strcmp(argv[1], "--confine-exec") == 0)
        return kbox_confine_exec(argc, argv);
    /* Kernel printf output is formatted by the CUDA driver onto THIS
       process's stdout. When the parent captures it (a pipe), block
       buffering would hold the lines in stdio until the buffer fills or
       exit — and the daemon is long-lived and killed without a flush.
       The daemon itself never prints to stdout, so unbuffered costs
       nothing. (The FIFO-drain ordering is sync_stream's job.) */
    setvbuf(stdout, NULL, _IONBF, 0);
    int idle_timeout = 3600;
    int sock_fd = -1;
    int saw_fd = 0;
    int saw_sock = 0;
    char sock_path[256];
    char fits_path_arg[4096] = "";
    snprintf(sock_path, sizeof(sock_path), "/tmp/kbox_worker_%d.sock", (int)getuid());

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--idle-timeout") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[worker] --idle-timeout requires a value\n");
                return 1;
            }
            /* 0 or less means no idle limit, as the spawner's idle deadline reads it */
            long val = 0;
            if (parse_long_arg("--idle-timeout", argv[++i], INT_MIN, INT_MAX, &val) != 0)
                return 1;
            idle_timeout = (int)val;
        } else if (strcmp(argv[i], "--sock") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[worker] --sock requires a path\n");
                return 1;
            }
            saw_sock = 1;
            if (snprintf(sock_path, sizeof(sock_path), "%s", argv[++i]) >= (int)sizeof(sock_path)) {
                fprintf(stderr, "[worker] --sock path too long\n");
                return 1;
            }
        } else if (strcmp(argv[i], "--fd") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[worker] --fd requires a descriptor\n");
                return 1;
            }
            saw_fd = 1;
            long val = 0;
            if (parse_long_arg("--fd", argv[++i], 3, INT_MAX, &val) != 0)
                return 1;
            sock_fd = (int)val;
        } else if (strcmp(argv[i], "--fits-path") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[worker] --fits-path requires a path\n");
                return 1;
            }
            if (snprintf(fits_path_arg, sizeof(fits_path_arg), "%s", argv[++i])
                    >= (int)sizeof(fits_path_arg)) {
                fprintf(stderr, "[worker] --fits-path too long\n");
                return 1;
            }
        } else if (strcmp(argv[i], "--parent-pid") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[worker] --parent-pid requires a pid\n");
                return 1;
            }
            long val = 0;  /* 0: no parent to watch */
            if (parse_long_arg("--parent-pid", argv[++i], 0, INT_MAX, &val) != 0)
                return 1;
            g_w.parent_pid = (pid_t)val;
        }
    }
    if (saw_fd && saw_sock && sock_path[0]) {
        fprintf(stderr, "[worker] --fd and --sock are mutually exclusive\n");
        return 1;
    }
    if (!saw_fd && !sock_path[0]) {
        fprintf(stderr, "[worker] --sock path cannot be empty without --fd\n");
        return 1;
    }
    if (sock_fd >= 0) {
        int stype = 0, sdom = 0, saccept = 0;
        socklen_t slen = sizeof(stype);
        if (getsockopt(sock_fd, SOL_SOCKET, SO_TYPE, &stype, &slen) != 0 || stype != SOCK_STREAM) {
            fprintf(stderr, "[worker] --fd %d is not a stream socket (%s)\n",
                    sock_fd, strerror(errno ? errno : EINVAL));
            return 1;
        }
        slen = sizeof(sdom);
        if (getsockopt(sock_fd, SOL_SOCKET, SO_DOMAIN, &sdom, &slen) != 0 || sdom != AF_UNIX) {
            fprintf(stderr, "[worker] --fd %d is not an AF_UNIX socket\n", sock_fd);
            return 1;
        }
        slen = sizeof(saccept);
        if (getsockopt(sock_fd, SOL_SOCKET, SO_ACCEPTCONN, &saccept, &slen) == 0 && saccept != 0) {
            fprintf(stderr, "[worker] --fd %d must be a connected socketpair, not a listening socket\n",
                    sock_fd);
            return 1;
        }
        struct sockaddr_un peer_un;
        socklen_t peer_len = sizeof(peer_un);
        if (getpeername(sock_fd, (struct sockaddr *)&peer_un, &peer_len) != 0) {
            fprintf(stderr, "[worker] --fd %d must be a connected socketpair\n", sock_fd);
            return 1;
        }
        (void)fcntl(sock_fd, F_SETFD, FD_CLOEXEC);
        int fl = fcntl(sock_fd, F_GETFL, 0);
        if (fl >= 0 && (fl & O_NONBLOCK))
            (void)fcntl(sock_fd, F_SETFL, fl & ~O_NONBLOCK);
        g_w.sock_path[0] = '\0';
        sock_path[0] = '\0';
    } else {
        snprintf(g_w.sock_path, sizeof(g_w.sock_path), "%s", sock_path);
    }
    ipc_set_wait_policy(daemon_abort_check,
                        (idle_timeout > 0) ? (int64_t)idle_timeout * 1000LL : 0);

    /* Authorized-peer uid. Normally the ONLY uid allowed to
     * connect is our own (see the peer uid check below). The NCU profiling path
     * deliberately runs this daemon as root (`sudo ncu <daemon>`) so the
     * profiler can read GPU performance counters, while the PARENT stays
     * non-root — so "peer uid == our uid" would refuse the very process
     * that spawned us, and the mode-0600 root-owned socket would be
     * unconnectable by it anyway (that is exactly the ERR path a root
     * daemon gives: PermissionError [Errno 13] on connect()).
     *
     * KBOX_WORKER_PEER_UID names the single uid we serve instead. The
     * security property is UNCHANGED — still exactly one authorized uid,
     * still mode 0600, still SO_PEERCRED-verified; it is merely no longer
     * hardcoded to ours. Honored ONLY when we are root: a non-root daemon
     * handing its socket to a different uid would be a pure weakening, and
     * the chown would fail regardless. Malformed values fail CLOSED (we
     * keep our own uid) rather than defaulting to something permissive. */
    uid_t authorized_uid = getuid();
    if (geteuid() == 0) {
        const char *_pu = getenv("KBOX_WORKER_PEER_UID");
        if (_pu && *_pu) {
            char *_end = NULL;
            errno = 0;
            unsigned long _v = strtoul(_pu, &_end, 10);
            if (errno == 0 && _end && *_end == '\0' && _v <= 0xFFFFFFFFUL
                && (uid_t)_v != (uid_t)-1) {
                authorized_uid = (uid_t)_v;
                fprintf(stderr, "[worker] root daemon; authorized peer uid=%d\n",
                        (int)authorized_uid);
            } else {
                fprintf(stderr, "[worker] ignoring malformed "
                        "KBOX_WORKER_PEER_UID=%s (keeping uid=%d)\n",
                        _pu, (int)authorized_uid);
            }
        }
    }

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = sig_handler;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);
    kbox_raise_oom_score_adj(500);

    CUdevice dev = 0;
    CUcontext ctx = NULL;
    /* Stage lines before the socket exists: a worker that misses the parent's ready
     * budget, or is stuck past SIGKILL, shows how far it got in the refusal's stderr. */
    fprintf(stderr, "[worker] starting: CUDA init and context (pid %d)\n", getpid());
    int init_rc = cu_init_device(0, &dev, &ctx);
    if (init_rc == CU_INIT_PAGEABLE_ACCESS)
        return KBOX_EXIT_PAGEABLE_ACCESS;       /* refused, and said why (cu_device_memory_only) */
    if (init_rc != 0) {
        fprintf(stderr, "[worker] Failed to initialize CUDA\n");
        return 1;
    }
    /* the driver's own answer for every UVM file the worker holds, now that its context exists */
    int host_off = worker_host_memory_off(1);
    if (host_off != 1) {
        cu_destroy_context(ctx);
        return host_off == 0 ? KBOX_EXIT_PAGEABLE_ACCESS : 1;   /* refused, and said why */
    }
    if (cu_exec_side_active()) {
        if (fits_path_arg[0])
            exec_fits_open_path(fits_path_arg);
        else if (sock_path[0])
            exec_fits_open(sock_path);
    }

    /* Every first layout already compiles this helper. Do it before the
     * ready socket appears so a reserved clean worker finishes NVRTC off
     * the next run's critical path (~190 ms on B300). This loads code only;
     * no user buffers or scratch allocations are retained between runs.
     * Keep the existing lazy/failure handling for resets and unsupported GPUs. */
    /* worded so the CUDA hint matchers never read it as a compile failure */
    fprintf(stderr, "[worker] starting: L2 read helper\n");
    ensure_l2_read_kernel(dev);

    int listen_fd = -1;
    if (sock_fd >= 0) {
        /* From here on the worker serves, so it confines itself first (confine.c) */
        if (kbox_confine_worker() != 0) {
            cu_destroy_context(ctx);
            return KBOX_EXIT_CONFINE_REFUSED;
        }
        fprintf(stderr, "[worker] Ready on inherited fd %d (idle %ds, pid %d)\n",
                sock_fd, idle_timeout, getpid());
        int rc = serve_client(sock_fd, dev, &ctx, idle_timeout, 1);
        if (rc == -2)
            fprintf(stderr, "[worker] Shutdown requested\n");
        else if (!ctx || (rc < 0 && rc != -3))
            fprintf(stderr, "[worker] Fatal worker error, exiting\n");
    } else {
        struct sockaddr_un addr;
        memset(&addr, 0, sizeof(addr));
        addr.sun_family = AF_UNIX;
        if (strlen(sock_path) >= sizeof(addr.sun_path)) {
            fprintf(stderr, "[worker] Socket path too long: %s\n", sock_path);
            cu_destroy_context(ctx);
            return 1;
        }
        strncpy(addr.sun_path, sock_path, sizeof(addr.sun_path) - 1);

        unlink(sock_path);
        listen_fd = socket(AF_UNIX, SOCK_STREAM, 0);
        if (listen_fd < 0) {
            perror("socket");
            cu_destroy_context(ctx);
            return 1;
        }

        /* Restrict the UDS file mode so only the owning uid can connect. */
        mode_t _prev_umask = umask(0077);
        if (bind(listen_fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
            perror("bind");
            umask(_prev_umask);
            close(listen_fd);
            cu_destroy_context(ctx);
            return 1;
        }
        umask(_prev_umask);
        (void)chmod(sock_path, 0600);
        if (authorized_uid != getuid()) {
            if (chown(sock_path, authorized_uid, (gid_t)-1) != 0) {
                fprintf(stderr, "[worker] chown(%s -> uid %d) failed: %s — the "
                        "parent will not be able to connect\n",
                        sock_path, (int)authorized_uid, strerror(errno));
            }
        }
        if (listen(listen_fd, 4) < 0) {
            perror("listen");
            close(listen_fd);
            unlink(sock_path);
            cu_destroy_context(ctx);
            return 1;
        }
        /* The socket exists, so the worker confines itself before it accepts anyone (confine.c).
         * Once confined it can no longer remove the socket file: the parent's unlink_worker_files
         * removes it when the worker ends. */
        if (kbox_confine_worker() != 0) {
            close(listen_fd);
            unlink(sock_path);
            cu_destroy_context(ctx);
            return KBOX_EXIT_CONFINE_REFUSED;
        }

        fprintf(stderr, "[worker] Listening on %s (idle %ds, pid %d)\n",
                sock_path, idle_timeout, getpid());

        while (!g_w.shutdown) {
            int pr = poll_wait_fd(listen_fd, idle_timeout);
            if (pr <= 0)
                break;

            int client = accept(listen_fd, NULL, NULL);
            if (client < 0) {
                if (errno == EINTR) continue;
                perror("accept");
                continue;
            }

            /* Peer uid check. */
#ifdef SO_PEERCRED
            {
                struct ucred _peer;
                socklen_t _peer_len = sizeof(_peer);
                if (getsockopt(client, SOL_SOCKET, SO_PEERCRED,
                               &_peer, &_peer_len) != 0) {
                    fprintf(stderr,
                            "[worker] SO_PEERCRED getsockopt failed: %s — "
                            "refusing connection\n", strerror(errno));
                    close(client);
                    continue;
                }
                if (_peer.uid != authorized_uid) {
                    fprintf(stderr,
                            "[worker] refusing peer uid=%d (authorized uid=%d, "
                            "daemon uid=%d)\n",
                            (int)_peer.uid, (int)authorized_uid, (int)getuid());
                    close(client);
                    continue;
                }
            }
#else
            fprintf(stderr,
                    "[worker] SO_PEERCRED unsupported — refusing connection "
                    "(CRITICAL Wave 303: peer identity cannot be verified)\n");
            close(client);
            continue;
#endif

            ipc_set_wait_policy(daemon_abort_check,
                                (idle_timeout > 0) ? (int64_t)idle_timeout * 1000LL : 0);
            int rc = serve_client(client, dev, &ctx, idle_timeout, 0);
            if (rc == -3) continue;  /* clean client disconnect, accept next */
            if (rc == -2) {
                fprintf(stderr, "[worker] Shutdown requested\n");
                break;
            }
            if (!ctx || rc < 0) {
                fprintf(stderr, "[worker] Fatal worker error, exiting\n");
                break;
            }
        }
    }

    if (ctx) {
        persistent_release();
        scratch_release();
        phased_release();
        cache_clear();
        cu_destroy_context(ctx);
    }
    if (listen_fd >= 0)
        close(listen_fd);
    if (sock_path[0])
        unlink(sock_path);              /* refused once confined; the parent removes it then */
    fprintf(stderr, "[worker] Stopped\n");
    return 0;
}
