"""Compute scheduler prediction features."""

def yld_vec(ctrls, i, n):
    """Raw neighbour yield bits (i-2, i-1, i+1, i+2), -1 out of range: they split
    the paged-KV slack cells with zero contradictions."""
    return tuple(ctrls[i + d][1] if 0 <= i + d < n else -1
                 for d in (-2, -1, 1, 2))

def wait_slack_bucket(ctrls, preds, i, n):
    """Cycles from issue(i) to its first wait-mask consumer, bucketed <=20 (0)
    or >20/none (1); -1 when i sets no write barrier."""
    wb = ctrls[i][2]
    if wb == 7:
        return -1
    slack = 1
    for j in range(i + 1, min(n, i + 64)):
        if ctrls[j][4] & (1 << wb):
            return 0 if slack <= 20 else 1
        if ctrls[j][2] == wb or ctrls[j][3] == wb:
            return 1  # barrier re-allocated before any waiter
        slack += preds[j]
        if slack > 20:
            return 1
    return 1
