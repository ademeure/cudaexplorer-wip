"""Runnable demos for numscope.

CPU candidates with deliberate textbook flaws stand in for a CUDA kernel's output, so
the tool runs without a GPU. python -m numscope.examples out.html writes a report.
"""

from __future__ import annotations

import sys

import numpy as np

from numscope import profile_binary, profile_op, save_html


def sloppy_exp(xs: np.ndarray) -> np.ndarray:
    """A flawed fp32 exp: a truncated 1/ln2 (ULP error growing with |x|), premature
    overflow past 80 (spurious inf) and a NaN glitch in a narrow band.
    """
    x = xs.astype(np.float32)
    log2e = np.float32(1.4426)  # truncated (true value 1.44269504...)
    with np.errstate(over="ignore", invalid="ignore"):
        y = np.exp2(x * log2e).astype(np.float32)
    y = np.where(x > np.float32(80.0), np.float32(np.inf), y)        # premature overflow
    y = np.where((x > np.float32(-3.5)) & (x < np.float32(-3.4)),
                 np.float32(np.nan), y)                              # NaN glitch band
    return y.astype(np.float64)


def naive_log1p(xs: np.ndarray) -> np.ndarray:
    """log1p(x) as log(1 + x) in fp32: catastrophic cancellation for |x| << 1."""
    x = xs.astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log(np.float32(1.0) + x).astype(np.float64)


def demo_log1p_report(n: int = 6000, seed: int = 0):
    return profile_op("log1p", naive_log1p, "float32", sample_n=n, seed=seed)


def demo_exp_report(n: int = 6000, seed: int = 0):
    return profile_op("exp", sloppy_exp, "float32", sample_n=n, seed=seed)


def naive_hypot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """hypot as sqrt(a*a + b*b) in fp32: a*a overflows for |a|
    >~ 1.8e19, so the plane's corners become spurious inf.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        af, bf = a.astype(np.float32), b.astype(np.float32)
        return np.sqrt(af * af + bf * bf).astype(np.float64)


def demo_hypot_report(n_side: int = 128):
    return profile_binary("hypot", naive_hypot, "float32", n_side=n_side)


DEMOS = {"log1p": demo_log1p_report, "exp": demo_exp_report, "hypot": demo_hypot_report}


def main(out: str = "numscope_demo.html", which: str = "log1p") -> None:
    rep = DEMOS[which]()
    print(rep.render())
    p = save_html(rep, out, title=f"numscope demo · {which}")
    print(f"\nwrote {p}")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "numscope_demo.html"
    which = sys.argv[2] if len(sys.argv) > 2 else "log1p"
    main(out, which)  # which ∈ {log1p, exp, hypot}
