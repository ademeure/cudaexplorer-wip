#ifndef KERNELBOX_IPC_H
#define KERNELBOX_IPC_H
/* Unix-domain socket primitives: socket pairs, SCM_RIGHTS fd passing,
 * and blocking byte-stream I/O. */

#include <stddef.h>
#include <stdint.h>

#include "kbox_protocol_gen.h"

// Optional poll policy checked while waiting for incoming IPC bytes/FDs:
// `abort_cb` (checked every <= 2 s) aborts immediately on non-zero return, and
// `idle_timeout_ms > 0` aborts stalled reads past the idle budget.
void ipc_set_wait_policy(int (*abort_cb)(void), int64_t idle_timeout_ms);

// 0 on success.
int ipc_socketpair(int fds[2]);

// Pass one or up to count fds over a Unix socket (batched in chunks of IPC_FD_BATCH_MAX). 0 on success.
int ipc_send_fds(int socket, const int *fds, size_t count);
int ipc_send_fd(int socket, int fd_to_send);

// Receive count passed fds (or one fd). Closed and -1 returned if any step fails.
int ipc_recv_fds(int socket, int *out_fds, size_t count);
int ipc_recv_fd(int socket);

// Send exactly len bytes; blocks, and handles partial writes. 0 on success.
int ipc_send_bytes(int socket, const void *buf, size_t len);

// Receive exactly len bytes; blocks, and handles partial reads. 0 on success.
int ipc_recv_bytes(int socket, void *buf, size_t len);

#endif // KERNELBOX_IPC_H
