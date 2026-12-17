"""Shared pieces of kbox climb: exit codes, errors, candidates and checked launches."""
from __future__ import annotations

import base64
import hashlib
import math
import zlib
from dataclasses import dataclass, field

from kernelbox import remote_run as rr
from kernelbox.climb import refcheck as rc

MAX_ITEMS = 64
EXIT_ACCEPTED, EXIT_NOT_FASTER, EXIT_REFUSED, EXIT_ERROR = 0, 1, 2, 3


def _inline(entry: dict) -> bytes | None:
    """The bytes a result entry carries inline (raw bytes when checks joined its slices), or
    None."""
    if entry.get("data") is None or isinstance(entry["data"], bytes):
        return entry.get("data")
    if entry.get("encoding") == "zlib+b64":
        return zlib.decompress(base64.b64decode(entry["data"]))
    return base64.b64decode(entry["data"]) if entry.get("encoding") == "b64" else None


class ClimbError(Exception):
    """Not a verdict: the command could not run (bad task, busy workdir, boundary)."""

    def __init__(self, message: str, *, exit_code: int = EXIT_ERROR):
        super().__init__(rr.redact(message))
        self.exit_code = exit_code


class GateFail(Exception):
    def __init__(self, gate: str, detail: str):
        super().__init__(f"{gate}: {detail}")
        self.gate, self.detail = gate, detail


@dataclass
class Cand:
    id: int
    cubin: bytes
    launch: dict
    kind: str = "cu"
    note: str = ""
    out0: dict = field(default_factory=dict)    # shape -> {arg: sha} (args as written)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.cubin).hexdigest()


@dataclass
class Case:
    """One checked launch: ``tag`` P1 (NaN-poisoned outputs, run twice), FR
    (the same, on this try's fresh input) or P2 (0x7F-poisoned, once)."""
    tag: str
    shape: object
    vi: int
    key: tuple                 # the reference's key: (shape, vi) or (shape, "fresh")
    plan: object
    ln: dict
    ref: dict
    where: str


def _key(shape: str, vi, arg: int) -> str:
    return f"{shape}|{vi}|{arg}"


def _cmp(shape, o: int) -> dict:
    return (getattr(shape, "compare", None) or {}).get(o) or {}


def _loose(task, shape, o: int) -> bool:
    """May differ run to run (a non-deterministic float, or topk_gather indices): compare with
    the reference, never with another run."""
    return not task.check.deterministic and (
        shape.args[o].elem in rc.FLOAT_ELEMS
        or _cmp(shape, o).get("kind") == "topk_gather")


def _refilled(shape) -> list:
    """Pure outputs (refilled with the poison) and inouts (with their start bytes, so a done
    mark kept in an inout cannot survive)."""
    return [a for a in shape.args if a.kind == "buffer" and a.role in ("output", "inout")]


def _summ(rounds: list) -> dict:
    """An arm's rounds -> mean of round means (as paired_verdict), ci95, pooled median, in us."""
    k = len(rounds)
    means = [r["mean_ms"] * 1e3 for r in rounds]
    mean = sum(means) / k
    pooled = rr.pool_rounds(rounds)
    if k >= 2:
        sd = math.sqrt(sum((m - mean) ** 2 for m in means) / (k - 1))
        ci = max(rr.t95(k - 1) * sd / math.sqrt(k), pooled["mean_ci95_us"])
    else:
        ci = pooled["mean_ci95_us"]
    return {"mean_us": mean, "ci95_us": ci, "median_us": pooled["median_us"],
            "min_us": pooled["min_us"], "iters": pooled["iters"], "rounds": k}


def _dithered(sn: dict) -> bool:
    """Phase-dithered, with a phase guard that passed."""
    return (sn.get("dither") or {}).get("ok") is True
