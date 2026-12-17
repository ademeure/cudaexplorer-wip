"""Reference: the transpose."""
import numpy as np


def transpose_bf16(args, p):
    x, _, R, C = args
    return [x.reshape(R, C).T.reshape(-1)]
