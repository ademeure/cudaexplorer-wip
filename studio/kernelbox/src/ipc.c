/* ipc.c — Unix domain socket IPC primitives.
 * Provides socket pairs, file descriptor passing (SCM_RIGHTS), and
 * reliable byte-stream send/recv for manager-worker communication. */
#include "ipc.h"
#include <sys/socket.h>
#include <sys/un.h>
#include <poll.h>
#include <string.h>
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <unistd.h>

static int (*g_ipc_abort_cb)(void) = NULL;
static int64_t g_ipc_idle_timeout_ms = 0;

void ipc_set_wait_policy(int (*abort_cb)(void), int64_t idle_timeout_ms) {
    g_ipc_abort_cb = abort_cb;
    g_ipc_idle_timeout_ms = idle_timeout_ms;
}

static int ipc_wait_readable(int socket) {
    if (!g_ipc_abort_cb && g_ipc_idle_timeout_ms <= 0)
        return 0;
    int64_t idle_ms = 0;
    for (;;) {
        if (g_ipc_abort_cb && g_ipc_abort_cb())
            return -1;
        int64_t step_ms = 2000;
        if (g_ipc_idle_timeout_ms > 0) {
            int64_t rem = g_ipc_idle_timeout_ms - idle_ms;
            if (rem <= 0)
                return -1;
            if (rem < step_ms)
                step_ms = rem;
        }
        struct pollfd pfd = { .fd = socket, .events = POLLIN };
        int pr = poll(&pfd, 1, (int)step_ms);
        if (pr > 0)
            return 0;
        if (pr == 0) {
            if (g_ipc_idle_timeout_ms > 0)
                idle_ms += step_ms;
            continue;
        }
        if (errno == EINTR)
            continue;
        perror("ipc_wait_readable: poll");
        return -1;
    }
}

int ipc_socketpair(int fds[2]) {
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) < 0) {
        perror("socketpair");
        return -1;
    }
    return 0;
}

int ipc_send_fds(int socket, const int *fds, size_t count) {
    if (count == 0)
        return 0;
    if (!fds)
        return -1;

    size_t offset = 0;
    while (offset < count) {
        size_t batch = count - offset;
        if (batch > IPC_FD_BATCH_MAX)
            batch = IPC_FD_BATCH_MAX;

        char dummy = 'F';
        struct iovec iov = { .iov_base = &dummy, .iov_len = 1 };

        union {
            struct cmsghdr hdr;
            char buf[CMSG_SPACE(sizeof(int) * IPC_FD_BATCH_MAX)];
        } cmsg_buf;
        memset(&cmsg_buf, 0, sizeof(cmsg_buf));

        struct msghdr msg;
        memset(&msg, 0, sizeof(msg));
        msg.msg_iov = &iov;
        msg.msg_iovlen = 1;
        msg.msg_control = cmsg_buf.buf;
        msg.msg_controllen = CMSG_SPACE(batch * sizeof(int));

        struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg);
        cmsg->cmsg_level = SOL_SOCKET;
        cmsg->cmsg_type = SCM_RIGHTS;
        cmsg->cmsg_len = CMSG_LEN(batch * sizeof(int));
        memcpy(CMSG_DATA(cmsg), fds + offset, batch * sizeof(int));

        for (;;) {
            if (sendmsg(socket, &msg, 0) < 0) {
                if (errno == EINTR) continue;
                perror("ipc_send_fds: sendmsg");
                return -1;
            }
            break;
        }
        offset += batch;
    }
    return 0;
}

int ipc_send_fd(int socket, int fd_to_send) {
    return ipc_send_fds(socket, &fd_to_send, 1);
}

static void ipc_close_scm_fds(struct msghdr *msg) {
    for (struct cmsghdr *cm = CMSG_FIRSTHDR(msg); cm != NULL; cm = CMSG_NXTHDR(msg, cm)) {
        if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS
                && cm->cmsg_len >= CMSG_LEN(0)) {
            size_t payload = (size_t)cm->cmsg_len - CMSG_LEN(0);
            size_t nfds = payload / sizeof(int);
            for (size_t i = 0; i < nfds; i++) {
                int rfd = -1;
                memcpy(&rfd, CMSG_DATA(cm) + i * sizeof(int), sizeof(int));
                if (rfd >= 0) close(rfd);
            }
        }
    }
}

int ipc_recv_fds(int socket, int *out_fds, size_t count) {
    if (count == 0)
        return 0;
    if (!out_fds)
        return -1;
    for (size_t i = 0; i < count; i++)
        out_fds[i] = -1;

    int recv_flags = 0;
#ifdef MSG_CMSG_CLOEXEC
    recv_flags = MSG_CMSG_CLOEXEC;
#endif

    size_t received = 0;
    while (received < count) {
        char dummy;
        struct iovec iov = { .iov_base = &dummy, .iov_len = 1 };

        union {
            struct cmsghdr hdr;
            char buf[CMSG_SPACE(sizeof(int) * IPC_FD_BATCH_MAX)];
        } cmsg_buf;
        struct msghdr msg;
        ssize_t n;
        for (;;) {
            if (ipc_wait_readable(socket) != 0)
                goto fail;
            memset(&cmsg_buf, 0, sizeof(cmsg_buf));
            memset(&msg, 0, sizeof(msg));
            msg.msg_iov = &iov;
            msg.msg_iovlen = 1;
            msg.msg_control = cmsg_buf.buf;
            msg.msg_controllen = sizeof(cmsg_buf.buf);
            n = recvmsg(socket, &msg, recv_flags);
            if (n < 0) {
                if (errno == EINTR) continue;
                perror("ipc_recv_fds: recvmsg");
                goto fail;
            }
            break;
        }
        if (n == 0) {
            fprintf(stderr, "ipc_recv_fds: connection closed\n");
            goto fail;
        }
        if (msg.msg_flags & MSG_CTRUNC) {
            fprintf(stderr, "ipc_recv_fds: truncated control message\n");
            ipc_close_scm_fds(&msg);
            goto fail;
        }

        struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg);
        if (!cmsg || cmsg->cmsg_level != SOL_SOCKET || cmsg->cmsg_type != SCM_RIGHTS
                || cmsg->cmsg_len < CMSG_LEN(sizeof(int))
                || ((size_t)cmsg->cmsg_len - CMSG_LEN(0)) % sizeof(int) != 0) {
            fprintf(stderr, "ipc_recv_fds: invalid control message\n");
            ipc_close_scm_fds(&msg);
            goto fail;
        }
        for (struct cmsghdr *extra = CMSG_NXTHDR(&msg, cmsg); extra != NULL;
             extra = CMSG_NXTHDR(&msg, extra)) {
            if (extra->cmsg_level == SOL_SOCKET && extra->cmsg_type == SCM_RIGHTS) {
                fprintf(stderr, "ipc_recv_fds: unexpected extra control message\n");
                ipc_close_scm_fds(&msg);
                goto fail;
            }
        }

        size_t nfds = ((size_t)cmsg->cmsg_len - CMSG_LEN(0)) / sizeof(int);
        if (nfds == 0 || nfds > IPC_FD_BATCH_MAX || nfds > count - received) {
            fprintf(stderr, "ipc_recv_fds: unexpected fd batch size %zu (remaining %zu)\n",
                    nfds, count - received);
            ipc_close_scm_fds(&msg);
            goto fail;
        }
        for (size_t i = 0; i < nfds; i++) {
            int fd = -1;
            memcpy(&fd, CMSG_DATA(cmsg) + i * sizeof(int), sizeof(int));
            if (fd < 0) {
                ipc_close_scm_fds(&msg);
                goto fail;
            }
            out_fds[received + i] = fd;
        }
        received += nfds;
    }
    return 0;

fail:
    for (size_t i = 0; i < received; i++) {
        if (out_fds[i] >= 0) {
            close(out_fds[i]);
            out_fds[i] = -1;
        }
    }
    return -1;
}

int ipc_recv_fd(int socket) {
    int fd = -1;
    return ipc_recv_fds(socket, &fd, 1) == 0 ? fd : -1;
}

int ipc_send_bytes(int socket, const void *buf, size_t len) {
    const char *p = buf;
    size_t remaining = len;
    while (remaining > 0) {
        ssize_t n = write(socket, p, remaining);
        if (n < 0) {
            if (errno == EINTR) continue;
            perror("ipc_send_bytes");
            return -1;
        }
        p += n;
        remaining -= n;
    }
    return 0;
}

int ipc_recv_bytes(int socket, void *buf, size_t len) {
    char *p = buf;
    size_t remaining = len;
    while (remaining > 0) {
        if (ipc_wait_readable(socket) != 0)
            return -1;
        ssize_t n = read(socket, p, remaining);
        if (n < 0) {
            if (errno == EINTR) continue;
            perror("ipc_recv_bytes");
            return -1;
        }
        if (n == 0) {
            fprintf(stderr, "ipc_recv_bytes: connection closed (%zu bytes remaining)\n",
                    remaining);
            return -1;
        }
        p += n;
        remaining -= n;
    }
    return 0;
}
