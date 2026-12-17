"""The saxpy reference: out = a * x + y, in float64."""
import numpy as np


def saxpy(args, p):
    x, y, _out, a, n = args
    return (np.float64(a) * x.astype(np.float64) + y.astype(np.float64))[:n]
