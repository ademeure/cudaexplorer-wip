"""Reference: DeepSeek-V3 noaux_tc routing (sigmoid scoring, score
correction bias, n_group 8, topk_group 4, top_k 8, normalized weights times
routed_scaling_factor). Scores and group sums in float32, as the kernel
computes them, so the chosen experts and their order are exact."""
import numpy as np

E, G, TG, K = 256, 8, 4, 8


def moe_router_topk(args, p):
    logits, bias, _, _, T, rsf = args
    x = logits.reshape(T, E).astype(np.float32)
    with np.errstate(over="ignore"):
        s = (np.float32(1) / (np.float32(1) + np.exp(-x))).astype(np.float32)
    sb = (s + bias.astype(np.float32)[None, :]).astype(np.float32)
    top2 = np.sort(sb.reshape(T, G, E // G), axis=2)[:, :, -2:]
    gs = (top2[:, :, 1] + top2[:, :, 0]).astype(np.float32)
    gidx = np.broadcast_to(np.arange(G), (T, G))
    gorder = np.lexsort((gidx, -gs), axis=1)[:, :TG]
    keep = np.zeros((T, G), dtype=bool)
    np.put_along_axis(keep, gorder, True, axis=1)
    cand = np.where(np.repeat(keep, E // G, axis=1), sb, -np.inf)
    eidx = np.broadcast_to(np.arange(E), (T, E))
    ids = np.lexsort((eidx, -cand), axis=1)[:, :K]
    w = np.take_along_axis(s, ids, axis=1).astype(np.float64)
    w = w / (w.sum(axis=1, keepdims=True) + 1e-20) * rsf
    return [ids.astype(np.int32).reshape(-1), w.reshape(-1)]
