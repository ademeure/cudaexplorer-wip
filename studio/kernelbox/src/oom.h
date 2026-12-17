#ifndef KERNELBOX_OOM_H
#define KERNELBOX_OOM_H

/* Raise the process's OOM killer score at ``path`` to at least ``min_score``.
 * Only ever raises an existing score (an unprivileged process may lower or raise
 * within limits, and launchers pre-set OOM_SCORE_ADJ = 800). Returns 0 if already
 * >= min_score or raised successfully, -1 if the proc entry could not be read or written. */
int kbox_raise_oom_score_adj_path(const char *path, int min_score);

/* Convenience wrapper for /proc/self/oom_score_adj. */
void kbox_raise_oom_score_adj(int min_score);

#endif /* KERNELBOX_OOM_H */
