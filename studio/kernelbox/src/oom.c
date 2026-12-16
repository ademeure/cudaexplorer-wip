#include "oom.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int kbox_raise_oom_score_adj_path(const char *path, int min_score) {
    if (!path || !*path)
        return -1;
    char cur[32] = {0};
    int fd = open(path, O_RDONLY);
    if (fd < 0)
        return -1;
    ssize_t got = 0;
    do {
        got = read(fd, cur, sizeof(cur) - 1);
    } while (got < 0 && errno == EINTR);
    close(fd);
    if (got > 0) {
        cur[got] = '\0';
        char *end = NULL;
        errno = 0;
        long val = strtol(cur, &end, 10);
        if (errno == 0 && end != cur && val >= (long)min_score)
            return 0;
    }

    char buf[32];
    int n = snprintf(buf, sizeof(buf), "%d", min_score);
    if (n <= 0 || (size_t)n >= sizeof(buf))
        return -1;
    fd = open(path, O_WRONLY | O_TRUNC);
    if (fd < 0 && errno == EINVAL)
        fd = open(path, O_WRONLY);
    if (fd < 0)
        return -1;
    size_t written = 0;
    while (written < (size_t)n) {
        ssize_t w = write(fd, buf + written, (size_t)n - written);
        if (w < 0) {
            if (errno == EINTR)
                continue;
            close(fd);
            return -1;
        }
        written += (size_t)w;
    }
    close(fd);
    return 0;
}

void kbox_raise_oom_score_adj(int min_score) {
    (void)kbox_raise_oom_score_adj_path("/proc/self/oom_score_adj", min_score);
}
