// nvfs wire protocol — the ONE definition (see README.md).
//
// Included by BOTH C sides (nvfs.c daemon/shim, nvdisasm_warm.c client). The
// regen-rs client (sass-isa/regen-rs/crates/probe/src/nvfs.rs) restates
// NVFS_PROTO_VERSION and the reserve defaults: change them there too.
//
// Request: ONE line, three tab-separated ABSOLUTE paths (NVFS_REQ_FMT):
//     "<in>\t<out>\t<err>\n"
// Clients MUST absolutize/realpath <in> before sending — the daemon runs from
// /, never from the client's cwd, and rejects a relative path (ERR).
//
// Response: ONE line, one of:
//     "<rc>\n"        the worker's exit status — a REAL oracle result
//                     (negative = killed by that signal, subprocess-style)
//     "ERR <what>\n"  transport/infra failure — the request was NOT decoded.
//                     Callers MUST treat this as "fork-server unavailable":
//                     never an oracle verdict, never written to any cache.
#ifndef NVFS_PROTO_H
#define NVFS_PROTO_H

#include <errno.h>
#include <stdlib.h>

// Bump on ANY wire/handshake change. The socket daemon writes this number
// into its "<sock>.ready" handshake file and nvdisasm_warm folds it into the
// socket fingerprint AND verifies the .ready content — a client never talks
// to a daemon speaking another version (empty/old .ready = stale daemon).
#define NVFS_PROTO_VERSION 2

#define NVFS_REQ_FMT "%s\t%s\t%s\n"
#define NVFS_REQ_MAX 8192

#define NVFS_RSP_ERR_PREFIX "ERR "

// Worker exit code reserved for "freopen(out|err) failed" — the worker could
// not redirect its output, so decoding did not happen where the client will
// look. The pipe-mode parent maps it to an ERR response; the socket-mode
// worker reports ERR itself. Real nvdisasm exits 0/1, never this.
#define NVFS_EXIT_FREOPEN 121

// Shared socket hot-reserve policy. Runtime env can lower/disable these;
// nvdisasm_warm fingerprints the normalized values into the daemon key.
#define NVFS_DEFAULT_PREFORK 80
#define NVFS_DEFAULT_PRETOUCH_MB 16
#define NVFS_DEFAULT_REFILL_CONCURRENCY 2
#define NVFS_DEFAULT_REFILL_LOW_WATER 16
#define NVFS_MAX_PREFORK 256
#define NVFS_MAX_PRETOUCH_MB 128
#define NVFS_MAX_REFILL_CONCURRENCY 256
#define NVFS_MAX_REFILL_LOW_WATER 256

// A socket daemon leaves after NVFS_IDLE_EXIT_S seconds without a request;
// unset, 0 or not a number is the default. There is no "never": a daemon that
// never leaves holds its starter's systemd scope open until it is killed, and
// no caller needs one. Lifecycle only, so not in the daemon key: the value the
// daemon started with holds. A build may name its own default
// (-DNVFS_DEFAULT_IDLE_EXIT_S=2, tests/test_forkserver.py).
#ifndef NVFS_DEFAULT_IDLE_EXIT_S
#define NVFS_DEFAULT_IDLE_EXIT_S 3600
#endif
#define NVFS_MAX_IDLE_EXIT_S 604800

// How long a client waits on the daemon's socket (a connect, the request's send, the reply) before it
// gives up and runs the real nvdisasm itself, so a daemon that is alive but stopped (frozen, a snapshot
// restored without it running) never hangs a call. A call that timed out on its reply retires that
// socket, so only it pays the bound; one whose connect waited too (a full backlog) pays it twice before
// the daemon is replaced. NVFS_CLIENT_TIMEOUT_MS overrides it; the answer is the same either way, so it
// is not in the daemon key.
#define NVFS_DEFAULT_CLIENT_TIMEOUT_MS 20000
#define NVFS_MIN_CLIENT_TIMEOUT_MS 50
#define NVFS_MAX_CLIENT_TIMEOUT_MS 600000

static inline int nvfs_env_uint(const char *name, int fallback, int limit) {
    const char *s = getenv(name);
    if (!s || !*s || *s < '0' || *s > '9') return fallback;
    char *end = NULL;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno == ERANGE) return limit;
    if (errno != 0 || end == s || *end || v < 0) return fallback;
    if (v > limit) v = limit;
    return (int)v;
}

#endif
