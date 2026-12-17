#!/usr/bin/env python3
"""bench.py: validate and measure `kbox climb` tasks from a shell with no GPU.

A task is a directory holding task.toml, ref.py, baseline.cu and README.md,
in the `kbox climb` task format (`kbox-climb-task@1`; bench/README.md has
the summary). This file reads the same format and adds what a suite author
needs before `kbox climb` runs a task:

    bench.py validate [SUITE_DIR]      parse every task, build every shape's
                                       launch, run each ref.py on the check
                                       shapes and variants (no GPU)
    bench.py run TASK_DIR [--kernel F] build F (default baseline.cu), check
                                       it on every check shape and variant,
                                       time every target shape: ONE
                                       run_cubin_batch on the boundary
    bench.py sol [--out F]             time the copy, read and in-place
                                       speed-of-light kernels over sizes
    bench.py peaks [--check]           distill the newest sol.json per board
                                       into the package's measured peaks
                                       (data/measured_gpu_peaks.json)
    bench.py table [SUITE_DIR]         write each task's baseline.result.json
                                       into its README and the suite table

`run` and `sol` go through kernelbox.remote_run on the boundary
KBOX_MCP_BOUNDARY names, background priority, on the card --gpu-type names
(e.g. RTX-PRO-6000 on Modal); without it the boundary's default GPU, which must
then be the suite's arch (sm_120a). Outputs are
checked here, on the host: the worker compares a bf16 or fp8 buffer as
integers, so the bytes come back and are decoded and compared in numpy.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import math
import os
import re
import secrets
import shlex
import struct
import subprocess
import sys
import time
import zlib

import numpy as np

from kerneltools.climb import roofs
from kerneltools.climb.roofs import board_label
from rsi_core.elf_sections import sections as elf_sections
from rsi_core.io import atomic_path
from rsi_core.private_tmp import private_tmp_dir
from rsi_core.mathmode import math_mode, with_default_math

HERE = os.path.dirname(os.path.abspath(__file__))
#: how a task's build turns fast math off (a result's ``math`` names it)
MATH_OPT_OUT = "--no-fast-math in the task's build nvcc_flags"
#: nvcc reads these around every command line: their switches are the build's too
NVCC_ENV_FLAGS = ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS")


def _load_bench_task():
    """bench_task.py beside this file, loaded by path: bench/ is no package, and importing
    bench.py leaves sys.path alone. One instance per process, as sys.modules["_kbox_bench_task"]."""
    mod = sys.modules.get("_kbox_bench_task")
    if mod is None or mod.__file__ != os.path.join(HERE, "bench_task.py"):
        spec = importlib.util.spec_from_file_location("_kbox_bench_task",
                                                      os.path.join(HERE, "bench_task.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            del sys.modules[spec.name]
            raise
    return mod


bench_task = _load_bench_task()
from _kbox_bench_task import (ELEM_BYTES, PEAK_BW, POISON, QUANT_INITS, RANDOM_INITS,  # noqa: E402,F401
                              _AWQ_MEMO, Arg, Shape, Task, TaskError, _pair_key, compare, host_case,
                              host_inputs, parse_variant, run_reference, run_reference_alts,
                              salted_seed, seed_bytes, variant_bytes, variant_names, variant_seed)

MAX_CHECK_OUT = 8 << 20
MAX_BATCH_OUT = 32 << 20
MAX_CHECK_IN = 12 << 20
# An output too big to bring back is checked on SAMPLE_CHUNKS random chunks (first and last
# always), copied out by sample.cu: skipping 1% of an output fails with p = 1 - 0.99^512.
SAMPLE_CHUNK, SAMPLE_CHUNKS = 256, 512
MAX_STALE_FULL = 2 * SAMPLE_CHUNK * SAMPLE_CHUNKS
# A timed shape faster than SOL / SOL_CAP - SOL_GRID_US fails: no kernel beats the measured curves
# by 10%. SOL_GRID_US absorbs the ~2 us timer grid (bench/sm120/README.md, "Timers").
SOL_CAP, SOL_GRID_US = 1.10, 2.0
# A timed median below check launch / SKIP_RATIO - 2 grid steps in every rep means skipped work;
# one rep is not enough on a shared GPU (144 us for a 21 us kernel).
SKIP_RATIO = 1.5
# Bump with any change to what a run checks or records: `table` refuses results judged by another
# version. Its own re-judging reads the rows each time and needs no bump.
JUDGE_VERSION = 7
MAX_BATCH_ITEMS = 64
REPEAT_RUNS = 2


def _make_deps(text: str) -> list:
    body = text.replace("\\\n", " ").partition(":")[2]
    return [p for p in body.split() if p != "\\"]


def build_key(src: str, flags: list, nvcc: str) -> str:
    """Cache key: nvcc's version, the flags and the bytes of every included file (`nvcc -M`)."""
    inc = ["-I", os.path.dirname(os.path.abspath(src))]
    ver = subprocess.run([nvcc, "--version"], capture_output=True, text=True)
    # A -D can pick which headers are included.
    dep = subprocess.run([nvcc, *[f for f in flags if f != "-cubin"], "-M", *inc, src],
                         capture_output=True, text=True)
    if ver.returncode or dep.returncode:
        raise TaskError(f"nvcc -M {src} failed:\n{(dep.stderr or ver.stderr)[-4000:]}")
    h = hashlib.sha256(ver.stdout.encode() + repr(flags).encode()
                       + repr([os.environ.get(v, "") for v in NVCC_ENV_FLAGS]).encode())
    for p in sorted(set(_make_deps(dep.stdout)) | {src}):
        h.update(p.encode() + b"\0")
        with open(p, "rb") as f:
            h.update(hashlib.sha256(f.read()).digest())
    return h.hexdigest()[:16]


def nvcc_math(flags) -> list:
    """``flags`` with the math nvcc gets: fast math unless they say --no-fast-math or name
    their own, as `kbox climb` builds the task (rsi_core.mathmode)."""
    try:
        return with_default_math(flags)
    except ValueError as e:
        raise TaskError(f"nvcc flags: {e}") from None


def build_math(flags) -> dict | None:
    """The ``math`` of a build of ``flags``: :func:`nvcc_math`'s, inside NVCC_PREPEND_FLAGS /
    NVCC_APPEND_FLAGS as nvcc applies them; None when one does not split as a shell would."""
    try:
        pre, post = (shlex.split(os.environ.get(v) or "") for v in NVCC_ENV_FLAGS)
    except ValueError:
        return None
    return math_mode([*pre, *nvcc_math(flags), *post], opt_out=MATH_OPT_OUT)


def build(src: str, out_dir: str, flags=("-O3", "-lineinfo")) -> str:
    if src.endswith(".cubin"):
        return src
    nvcc = os.environ.get("NVCC", "nvcc")
    flags = ["-arch=sm_120a", "-cubin", *nvcc_math(flags)]
    key = build_key(src, flags, nvcc)
    out = os.path.join(out_dir, f"{os.path.basename(src)[:-3]}.{key}.cubin")
    if not os.path.exists(out):
        # a derived build: not flushed, and a failed nvcc leaves no temp behind
        with atomic_path(out, suffix=".cubin", fsync=False) as tmp:
            r = subprocess.run([nvcc, *flags, "-I",
                                os.path.dirname(os.path.abspath(src)), "-o",
                                tmp, src], capture_output=True, text=True)
            if r.returncode:
                raise TaskError(f"nvcc {src} failed:\n{r.stderr[-4000:]}")
    return out


# nvcc names internal-linkage symbols _INTERNAL_<8 hex: a hash of the source path>_...; only the
# hash moves with the path.
INTERNAL_RE = re.compile(rb"_INTERNAL_[0-9a-f]{8}_(?=[0-9]+_[A-Za-z0-9_]+?_cu_)")


def cubin_code_sha256(data: bytes) -> str:
    """sha256 of what a cubin runs, wherever the checkout is: debug sections (``-lineinfo``
    paths) are left out, header offsets become (section, offset) and internal-linkage path
    hashes are zeroed. ``__FILE__`` strings still pin the path, failing safe."""
    try:
        # plain: an extended-numbered table keeps its count in section 0's sh_size, which the loop
        # below would hash as that section's bytes, so it is refused, as it was before. plain also
        # refuses entries wider than 64 bytes and a name with no NUL, which the old walk hashed;
        # this hashes only nvcc-built cubins, which have neither
        hdrs = elf_sections(data, plain=True)
        entry, phoff, _shoff, flags = struct.unpack_from("<QQQI", data, 0x18)
        phentsize, phnum, _shentsize, shnum = struct.unpack_from("<HHHH", data, 0x36)
        h = hashlib.sha256(data[:0x18] + struct.pack("<QIHH", entry, flags, phnum, shnum))
        secs = []
        for name, typ, sflags, addr, off, size, link, info, align, entsize, _hdr in hdrs:
            nm = name.encode("utf-8", "surrogateescape")
            secs.append((nm, typ, off, size))
            base = nm.removeprefix(b".nv.merc").removeprefix(b".rela").removeprefix(b".rel")
            if base.startswith((b".debug_", b".nv_debug_")):
                continue
            body = b"" if typ == 8 else data[off:off + size]          # SHT_NOBITS
            if len(body) != (0 if typ == 8 else size):
                raise TaskError(f"section {nm.decode(errors='replace')} runs past the file")
            if typ == 3:                                               # SHT_STRTAB
                body = INTERNAL_RE.sub(lambda m: b"_INTERNAL_" + b"0" * 8 + b"_", body)
            h.update(struct.pack("<IIQQQIIQQ", len(nm), typ, sflags, addr, size, link, info,
                                 align, entsize) + nm + hashlib.sha256(body).digest())
        for i in range(phnum):
            ptype, pflags, poff, vaddr, paddr, filesz, memsz, palign = struct.unpack_from(
                "<IIQQQQQQ", data, phoff + i * phentsize)
            if filesz == 0:
                where = b""                    # maps no file bytes: the offset means nothing
            elif poff == phoff:
                where = b"phdr"
            else:
                at = [(nm, poff - off) for nm, typ, off, size in secs
                      if typ != 8 and size and off <= poff < off + size]
                if not at:
                    raise TaskError(f"program header {i} maps offset {poff:#x}, in no section")
                where = at[0][0] + b"+" + str(at[0][1]).encode()
            h.update(struct.pack("<IIQQQQQ", ptype, pflags, vaddr, paddr, filesz, memsz, palign)
                     + where + b"\0")
    except (struct.error, IndexError, ValueError) as e:
        raise TaskError(f"cannot read the cubin's headers: {e}") from None
    return h.hexdigest()


def _seed_blob(raw: bytes) -> dict:
    return {"data_b64": base64.b64encode(zlib.compress(raw, 1)).decode(),
            "encoding": "zlib+b64"}


_NO_RETURN = {"mode": "none", "hash": False}


def stale_spec(a: Arg, salt: int) -> dict:
    return {"kind": "buffer", "elem": "u8", "count": a.nbytes, "init": "randbytes",
            "seed": salted_seed(0x5747 + a.index, salt or 1), "fast": True}


def fill_spec(a: Arg, fill: str, salt: int) -> dict:
    """Pure output ``a``'s fill before a launch: the poison word, or stale random bytes."""
    if fill == "stale":
        return stale_spec(a, salt)
    return {"kind": "buffer", "elem": a.elem, "count": a.count, "init": "bits",
            "value": POISON}


_FILL_SHA: dict = {}


def fill_sha(a: Arg, fill: str, salt: int) -> str:
    """sha256 of :func:`fill_spec`'s bytes, which the worker's seed echo must repeat."""
    spec = fill_spec(a, fill, salt)
    key = json.dumps(spec, sort_keys=True)
    if key not in _FILL_SHA:
        _FILL_SHA[key] = hashlib.sha256(seed_bytes(spec, a.index)).hexdigest()
    return _FILL_SHA[key]


def _item(fields, sh: Shape, *, salt=0, upload=None, fill=None, returns=(),
          sample=None, sampler=None, benchmark=None, repeat=None,
          eval_timeout_s=2.0, fill_shas=None, hashed=(), twins=(), respec=None):
    """One run_cubin item for ``sh`` and {arg index: result index of its chunks}:
    ``fill`` for pure outputs, ``returns`` whole, ``sample`` offsets via sample.cu,
    ``fill_shas`` and ``hashed`` for checked seeds, ``twins`` for untouched inout copies,
    ``respec`` for a variant's fill."""
    from kernelbox import remote_run as rr
    spec = sh.args_spec(salt)
    for i, e in (respec or {}).items():
        spec[i] = dict(e)
    if fill:
        for a in sh.args:
            if a.role == "output":
                spec[a.index] = fill_spec(a, fill, salt)
    for i, sha in (fill_shas or {}).items():
        if i not in (upload or {}):
            # One guard: the sha256 of bytes seed_bytes drew and checked against the digest.
            spec[i] = {k: v for k, v in spec[i].items() if k != "fill_digest"}
            spec[i]["fill_sha256"] = sha
    sample = sample or {}
    extra = []
    for offs in sample.values():
        extra += [{"kind": "buffer", "elem": "u8", "count": len(offs) * SAMPLE_CHUNK},
                  {"kind": "buffer", "elem": "u64", "count": len(offs)}]
    twins = [i for i in twins if i in (upload or {})]
    extra += [{"kind": "buffer", "elem": sh.args[i].elem, "count": sh.args[i].count}
              for i in twins]
    launch = rr.launch_from_args_spec(spec + extra, grid=sh.grid, block=sh.block,
                                      smem=sh.smem)
    step = launch["plan"]["steps"][0]
    xparams = step["params"][len(spec):]
    step["params"] = step["params"][:len(spec)]
    bidx = sh.buf_index()
    for i, raw in (upload or {}).items():
        launch["outputs"][bidx[i]]["seed"] = _seed_blob(raw)
    for a in sh.args:
        if a.kind == "buffer":
            launch["outputs"][bidx[a.index]]["return"] = (
                {"mode": "full", "max_bytes": a.nbytes} if a.index in returns
                else {"mode": "none"} if a.index in hashed else dict(_NO_RETURN))
    where = {}
    nb = len(bidx)
    for j, i in enumerate(twins):
        k = nb + 2 * len(sample) + j
        launch["outputs"][k]["seed"] = _seed_blob(upload[i])
        launch["outputs"][k]["return"] = {"mode": "none"}
        where[("twin", i)] = k
    for k, (o, offs) in enumerate(sample.items()):
        dst, src = nb + 2 * k, nb + 2 * k + 1
        launch["outputs"][dst]["return"] = {"mode": "full",
                                            "max_bytes": len(offs) * SAMPLE_CHUNK}
        launch["outputs"][src]["seed"] = _seed_blob(
            np.asarray(offs, dtype="<u8").tobytes())
        launch["outputs"][src]["return"] = dict(_NO_RETURN)
        launch["plan"]["steps"].append({
            "kernel": 1, "grid": [len(offs), 1, 1], "block": [SAMPLE_CHUNK, 1, 1],
            "smem": 0, "clear_outputs": False,
            "params": [{"ptr": "output", "idx": bidx[o]}, xparams[2 * k],
                       xparams[2 * k + 1], {"scalar": "int32", "value": len(offs)}]})
        if sh.cooperative:
            # The item's flag covers the kernel; the sampler launches plainly.
            launch["plan"]["steps"][-1]["cooperative"] = False
        where[o] = dst
    if sample:
        fields = {"cubins": list(fields["cubins"]) + list(sampler["cubins"]),
                  "func_names": list(fields["func_names"]) + list(sampler["func_names"])}
    return rr.make_item(fields, launch, eval_timeout_s=eval_timeout_s,
                        benchmark=benchmark, repeat=repeat,
                        cooperative=sh.cooperative), where


def _out_bytes(entry: dict) -> bytes:
    if entry.get("encoding") != "zlib+b64" or "data" not in entry:
        raise TaskError(f"an output came back as {entry.get('encoding')!r}")
    return zlib.decompress(base64.b64decode(entry["data"]))


def sample_offsets(nbytes: int, salt: int, key: str) -> np.ndarray:
    """Sorted chunk offsets drawn from (salt, key): the first and last chunk always."""
    inner = (nbytes - SAMPLE_CHUNK) // SAMPLE_CHUNK
    if inner - 1 < SAMPLE_CHUNKS - 2:
        raise TaskError(f"{key}: {nbytes} bytes is too small to sample")
    d = hashlib.sha256(f"{salt}|{key}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(d[:8], "little"))
    pick = rng.choice(np.arange(1, inner), size=SAMPLE_CHUNKS - 2, replace=False)
    offs = np.concatenate([[0], np.sort(pick) * SAMPLE_CHUNK, [nbytes - SAMPLE_CHUNK]])
    return offs.astype(np.uint64)


def sample_index(offs: np.ndarray, elem: str) -> np.ndarray:
    eb = ELEM_BYTES[elem]
    return (offs.astype(np.int64)[:, None] // eb
            + np.arange(SAMPLE_CHUNK // eb)[None, :]).reshape(-1)


def sampler_fields(work: str) -> dict:
    from kernelbox import remote_run as rr
    cubin = build(os.path.join(HERE, "sample.cu"), work, ("-O3",))
    with open(cubin, "rb") as f:
        return rr.target_fields(f.read(), kernel="bench_sample", label=cubin)[0]


RUN_REPS = 2


def run_items(task: Task, returns: list | None = None, *, reps: int = RUN_REPS,
              check: bool = True, timing: bool = True) -> int:
    """Items :func:`plan_run` makes; one run is one run_cubin_batch."""
    n = len(check_returns(task) if returns is None else returns) if check else 0
    return n + (reps * sum(1 for s in task.shapes if s.target) if timing else 0)


def check_returns(task: Task) -> list:
    """Every check :func:`plan_run` makes as ``(shape, variant, fill, whole outputs, sampled
    outputs)``; a check shape that cannot come home whole is a TaskError."""
    order = []
    for sh in task.shapes:
        if sh.target:
            continue
        for vi in (range(len(variant_names(task))) if sh.check == "all" else [0]):
            order.append((sh, vi, "poison"))
    for sh in task.shapes:
        if sh.target:
            order.append((sh, 0, "poison"))
            if any(sh.args[o].role == "output" for o in task.outputs):
                order.append((sh, 0, "stale"))
    out, budget = [], 0
    for sh, vi, fill in order:
        full, sampled = set(), []
        cap = MAX_CHECK_OUT if fill == "poison" else MAX_STALE_FULL
        for o in task.outputs:
            nb = sh.args[o].nbytes
            if nb <= cap and budget + nb <= MAX_BATCH_OUT:
                full.add(o)
                budget += nb
            elif not sh.target:
                raise TaskError(f"{task.name}: check shape {sh.name} returns "
                                f"{nb} bytes (> {cap} or over the batch)")
            else:
                sampled.append(o)
                budget += SAMPLE_CHUNKS * SAMPLE_CHUNK
        if budget > MAX_BATCH_OUT:
            raise TaskError(f"{task.name}: check outputs total {budget} bytes")
        out.append((sh, vi, fill, full, sampled))
    return out


def _judged_whole(sh: Shape, o: int) -> bool:
    """topk_gather and ranged outputs are judged whole: a sample may miss the range."""
    c = sh.compare.get(o) or {}
    return c.get("kind") == "topk_gather" or bool(c.get("range"))


def plan_run(task: Task, cubin: str, *, reps: int, check: bool, timing: bool,
             salt: int = 0, sampler: dict | None = None, dry: bool = False,
             one_batch: bool = True) -> list:
    """One run's items: :func:`check_returns`'s checks and ``reps`` interleaved timed launches
    per target (the stale fill catches skipped work). ``dry``: no inputs, no reference."""
    n_items = run_items(task, reps=reps, check=check, timing=timing)
    if one_batch and n_items > MAX_BATCH_ITEMS:
        # before any input is built or any reference run
        raise TaskError(f"{task.name}: this run is {n_items} items; one "
                        f"run_cubin_batch takes {MAX_BATCH_ITEMS}")
    from kernelbox import remote_run as rr
    with open(cubin, "rb") as f:
        fields, _ = rr.target_fields(f.read(), kernel=task.entry, label=cubin)
    ev_t = task.timing.get("eval_timeout_s") or 2.0
    plan = []
    # A target's poison and stale checks see the same inputs, so the reference runs once.
    cases = {}

    def case(sh, vi):
        if dry:
            return {}, {}, None
        if (sh.name, vi) not in cases:
            raws, built, recipes = {}, {}, {}
            args, upload, shas = host_inputs(task, sh, vi, salt, raws=raws, built=built,
                                             recipes=recipes)
            if sum(len(r) for r in upload.values()) > MAX_CHECK_IN:
                raise TaskError(f"{task.name}: {sh.name} variant {vi} uploads "
                                f"over {MAX_CHECK_IN} bytes")
            alts = run_reference_alts(task, sh, args)
            cases[(sh.name, vi)] = (upload, shas, alts[0], raws, built, recipes, alts)
        return cases[(sh.name, vi)][:3]

    def add_check(sh, vi, fill, full, sampled):
        upload, shas, want = case(sh, vi)
        raws, built, recipes, alts = (cases[(sh.name, vi)][3:] if not dry
                                      else ({}, {}, {}, [want]))
        vname = variant_names(task)[vi]
        sample = {}
        for o in sampled:
            if _judged_whole(sh, o):
                raise TaskError(f"{task.name}: shape {sh.name}: output "
                                f"{sh.args[o].name} ({sh.args[o].nbytes} bytes) would be "
                                "sampled; a topk_gather or ranged output is judged whole "
                                "(bench validate says which shapes)")
            sample[o] = sample_offsets(sh.args[o].nbytes, salt,
                                       f"{task.name}|{sh.name}|{fill}|{o}")
        rep = ({"runs": REPEAT_RUNS, "outputs": [sh.buf_index()[o] for o in task.outputs]}
               if task.deterministic and fill == "poison" else None)
        # The seed echo of every pure output must be its fill's bytes.
        in_sha = dict(shas)
        if not dry:
            in_sha.update({o: fill_sha(sh.args[o], fill, salt) for o in task.outputs
                           if sh.args[o].role == "output"})
        twins = [i for i in built if sh.args[i].role == "inout"]
        item, where = _item(fields, sh, salt=salt, upload=upload, fill=fill,
                            returns=full, sample=sample, sampler=sampler,
                            repeat=rep, eval_timeout_s=ev_t, fill_shas=in_sha,
                            hashed=built, twins=twins, respec=recipes)
        ent = {"kind": "check", "shape": sh, "variant": vname,
               "item": item, "want": want, "fill": fill, "where": where,
               "sample": sample, "in_sha": in_sha, "repeat": rep is not None,
               "salt": salt}
        if len(alts) > 1:
            # any_of: the check passes on any one alternative.
            ent["alts"] = alts
        if built:
            ent["built"] = built
        if twins:
            ent["twins"] = {i: where[("twin", i)] for i in twins}
        gin = {c["input"] for c in sh.compare.values() if "input" in c}
        if gin and not dry:
            ent["gather"] = {i: raws[i] for i in gin}
        plan.append(ent)

    if check:
        for sh, vi, fill, full, sampled in check_returns(task):
            add_check(sh, vi, fill, full, sampled)
    if timing:
        bench = {"benchtime": task.timing["benchtime"], "warmup": task.timing["warmup"]}
        if task.timing.get("l2_start"):
            bench["l2_start"] = task.timing["l2_start"]
        elif task.timing.get("l2_mode"):
            bench["l2_mode"] = task.timing["l2_mode"]
        for r in range(reps):
            for sh in task.shapes:
                if sh.target:
                    # The poison check's fills: the same bytes.
                    shas = {} if dry or (sh.name, 0) not in cases else {
                        **cases[(sh.name, 0)][1],
                        **{o: fill_sha(sh.args[o], "poison", salt)
                           for o in task.outputs if sh.args[o].role == "output"}}
                    item, _ = _item(fields, sh, salt=salt, fill="poison",
                                    benchmark=bench, eval_timeout_s=ev_t,
                                    fill_shas=shas)
                    plan.append({"kind": "time", "shape": sh, "variant": f"rep{r}",
                                 "item": item, "want": None, "fill": "poison",
                                 "where": {}, "sample": {}, "in_sha": {},
                                 "repeat": False})
    return plan


RATE_RE = re.compile(r"Rate limit exceeded.*?Retry after ([0-9.]+)s")


def send_paced(items: list, tries: int = 20, gpu_type: str | None = None) -> dict:
    """One call of a split run, waiting out the per-agent rate limit the server names."""
    from kernelbox import remote_run as rr
    for _ in range(tries):
        try:
            return send(items, whole_step=False, gpu_type=gpu_type)
        except rr.RemoteRunError as e:
            m = RATE_RE.search(str(e))
            if not m:
                raise
            time.sleep(float(m.group(1)) + 1.0)
    return send(items, whole_step=False, gpu_type=gpu_type)


def send(items: list, whole_step: bool = True, gpu_type: str | None = None) -> dict:
    """One run_cubin_batch; ``whole_step`` lets the short lane take it ahead of bulk work."""
    from kernelbox import remote_run as rr
    if len(items) > MAX_BATCH_ITEMS:
        raise TaskError(f"{len(items)} items: one run_cubin_batch takes {MAX_BATCH_ITEMS}")
    remote = rr.Remote(None, priority="background", gpu_type=gpu_type, timeout_s=900,
                       whole_step=whole_step)
    try:
        return remote.run_batch(items)
    finally:
        remote.close()


def load_sol(path: str | None = None) -> dict | None:
    try:
        with open(path or os.path.join(HERE, "sm120", "sol.json")) as f:
            return json.load(f)
    except OSError:
        return None


def sol_time_us(curve: str, nbytes: float, sol: dict) -> float:
    """Interpolated measured curve, not a line: a kernel that ends with dirty L2 writes (up to
    ~80 MB) beats any fixed + bytes / bandwidth line below a few hundred MB."""
    return roofs.curve_us(sol, curve, nbytes)


def flops_time_us(task: Task, sh: Shape, sol: dict | None):
    """``[sol] flops`` over the named tensor-core peak, or None."""
    pk = roofs.peak_tflops(sol, task.sol.get("peak_flops")) if sol else None
    if pk is None or not task.sol_flops(sh):
        return None
    return task.sol_flops(sh) / (pk * 1e6)


def judge_check(task: Task, p: dict, res: dict) -> dict:
    """One check item's row: per-output compares, the repeat verdict and the seed echoes. An
    any_of reference passes on the first alternative every output matches."""
    sh = p["shape"]
    bidx = sh.buf_index()
    row = {"fill": p["fill"], "check": {}, "problems": []}
    outs = res.get("outputs") or []
    alts = p.get("alts") or [p["want"]]
    for i, want in enumerate(alts):
        got = _judge_outputs(task, p, outs, want)
        if i == 0:
            row["check"] = got
        if all(x["ok"] for x in got.values()):
            row["check"] = got
            if len(alts) > 1:
                row["alternative"] = {"used": i, "of": len(alts)}
            break
    else:
        if len(alts) > 1:
            row["alternative"] = {"used": None, "of": len(alts)}
    if sh.cooperative and res.get("cooperative") is not True:
        row["problems"].append(coop_problem())
    seeds = res.get("seeds")
    for i, sha in p["in_sha"].items():
        echo = (seeds[bidx[i]] if isinstance(seeds, list) and bidx[i] < len(seeds)
                else None) or {}
        if echo.get("sha256") != sha:
            what = ("the fill" if sh.args[i].role == "output" else "the reference's")
            row["problems"].append(
                f"{sh.args[i].role} {sh.args[i].name}: the worker's bytes (sha256 "
                f"{str(echo.get('sha256'))[:12]}) are not {what} ({sha[:12]})")
    for i, sha in (p.get("built") or {}).items():
        # A built input ships as an inline seed: the worker must say so, and an input buffer must
        # still hold those bytes.
        echo = (seeds[bidx[i]] if isinstance(seeds, list) and bidx[i] < len(seeds)
                else None) or {}
        got = (outs[bidx[i]] if bidx[i] < len(outs) else None) or {}
        if echo.get("source") != "inline":
            row["problems"].append(f"{sh.args[i].role} {sh.args[i].name}: the worker "
                                   f"applied a {echo.get('source')!r} seed, not the "
                                   "built bytes it was sent")
        elif sh.args[i].role == "inout" and (
                (outs[p["twins"][i]] if i in (p.get("twins") or {})
                 and p["twins"][i] < len(outs) else None) or {}).get("sha256") != sha:
            row["problems"].append(
                f"inout {sh.args[i].name}: the twin of its built bytes hashes otherwise "
                f"than the bytes the host built ({sha[:12]}): the worker did not apply them")
        elif sh.args[i].role == "input" and got.get("sha256") != sha:
            row["problems"].append(
                f"input {sh.args[i].name}: its bytes after the launch (sha256 "
                f"{str(got.get('sha256'))[:12]}) are not the bytes the host built "
                f"({sha[:12]}): the kernel wrote into it, or the worker did not apply them")
    if p["repeat"]:
        rep = res.get("repeat")
        # The repeat's coverage comes from the task, not the item, so a plan asking less is caught.
        want = sorted(bidx[o] for o in task.outputs)
        if not isinstance(rep, dict):
            row["problems"].append("the worker ignored repeat: determinism unchecked")
        elif rep.get("runs") != REPEAT_RUNS or sorted(rep.get("judged") or []) != want:
            row["problems"].append(
                f"the repeat echo (runs {rep.get('runs')}, judged {rep.get('judged')}) "
                f"is not runs {REPEAT_RUNS} over outputs {want}: determinism unchecked")
        else:
            row["repeat"] = {k: rep.get(k) for k in ("runs", "stable", "unstable_runs",
                                                     "unstable_words")}
            if rep.get("stable") is not True:
                row["problems"].append(
                    "a second launch from the same inputs wrote different bytes "
                    f"({rep.get('unstable_words')} words): nondeterministic, or "
                    "work skipped once the kernel has run")
    row["ok"] = all(x["ok"] for x in row["check"].values()) and not row["problems"]
    return row


def coop_problem() -> str:
    return ("asked for a cooperative launch and the result does not echo one: "
            "its grid barriers may have been no-ops")


def _judge_outputs(task: Task, p: dict, outs: list, wants: list) -> dict:
    from kernelbox.climb import refcheck as rc
    sh = p["shape"]
    bidx = sh.buf_index()
    checks = {}
    for k, (o, w) in enumerate(zip(task.outputs, wants)):
        at, rt, mbf = task.tol(k, p["variant"])
        elem = sh.args[o].elem
        spec = sh.compare.get(o) or {}
        index, kw = None, {}
        if o in p["sample"]:
            raw = _out_bytes(outs[p["where"][o]])
            index = sample_index(p["sample"][o], elem)
            w = w[index]
        else:
            raw = _out_bytes(outs[bidx[o]])
        if spec.get("kind") == "topk_gather":
            kw = {"values_want": wants[task.outputs.index(spec["values"])],
                  "gather": (p["gather"][spec["input"]], sh.args[spec["input"]].elem)}
        c = rc.judge(raw, elem, w, spec, atol=at, rtol=rt, poison=POISON, index=index,
                     allclose=lambda b, e, x: compare(b, e, x, atol=at, rtol=rt,
                                                      max_bad_frac=mbf), **kw)
        c["sampled"] = o in p["sample"]
        checks[o] = c
    return checks


def shape_roof(task: Task, sh: Shape, sol: dict | None) -> dict:
    """Speed of light of target ``sh`` (kerneltools.climb.roofs.task_sol); NaN without a sol.json."""
    if not sol:
        nan = float("nan")
        return {"sol_us": nan, "curve": task.curve(sh), "gate_us": nan,
                "launch_bound": False}
    outb = sum(sh.args[o].nbytes for o in task.outputs)
    names = set(task.sol.get("resident_args") or ())
    inplace = sum(a.nbytes for a in sh.args if a.name in names and a.role == "inout")
    return roofs.task_sol(sol, sh.sol, peak=task.sol.get("peak_flops"), out_bytes=outb,
                          inout=bool(task.inout), resident_inplace=inplace, l2=task.l2)


def shape_sol(task: Task, sh: Shape, sol: dict | None) -> tuple:
    r = shape_roof(task, sh, sol)
    return r["sol_us"], r["curve"]


def label_boards(doc):
    """doc with every uuid, device_uuid and gpu_uuid value replaced by its board_label, as it is written out."""
    if isinstance(doc, dict):
        return {k: board_label(v) if k in ("uuid", "device_uuid", "gpu_uuid") and isinstance(v, str)
                else label_boards(v) for k, v in doc.items()}
    if isinstance(doc, list):
        return [label_boards(v) for v in doc]
    return doc


def sol_gpu(sol: dict | None):
    return board_label(((sol or {}).get("gpu") or {}).get("uuid"))


def timed_check(task: Task, sh: Shape, med_us: float, v: dict) -> str | None:
    """Why a time row's launches are not vouched for, or None: the launch after the timed ones
    (remote_run.timed_launch_check) must have run, reproduced every output and carry its time."""
    if not v.get("checked"):
        return f"the timed launches were not checked: {v.get('why')}"
    if v.get("ok") is not True:
        why = f"the check after the timed launches failed: {v.get('why')}"
        if task.inout and "sampled elements" in str(v.get("why")):
            # The rewrite probe resets an element and needs the next launch to change it; an
            # in-place update can round back to the same bytes (rope: 1 in 256).
            why += (" (on an in-place output this can be a rounding "
                    "coincidence, not skipped work: run again, which draws a "
                    "fresh salt)")
        return why
    if task.deterministic and v.get("warning"):
        return f"the check after the timed launches warned: {v['warning']}"
    bidx = sh.buf_index()
    miss = sorted(set(bidx[o] for o in task.outputs) - set(v.get("outputs_ok") or ()))
    if miss:
        return (f"the check after the timed launches did not vouch for "
                f"output buffers {miss}")
    us = v.get("check_launch_us")
    if isinstance(us, bool) or not isinstance(us, (int, float)) or \
            not math.isfinite(us) or us <= 0:
        return "the check after the timed launches carries no launch time"
    return None


def gap_to_check(r: dict) -> bool:
    v = r.get("verify") if isinstance(r.get("verify"), dict) else {}
    us, med = v.get("check_launch_us"), r.get("median_us")
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool)
               and math.isfinite(x) for x in (us, med)):
        return False
    return med < us / SKIP_RATIO - 2 * SOL_GRID_US


def skipped_vs_check(rows: list) -> str | None:
    """Skipped work: every rep's median below check time / SKIP_RATIO less two timer steps."""
    pairs = []
    for r in rows:
        v = r.get("verify") if isinstance(r.get("verify"), dict) else {}
        us, med = v.get("check_launch_us"), r.get("median_us")
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool)
                   and math.isfinite(x) for x in (us, med)):
            return None
        pairs.append((med, us))
    if pairs and all(gap_to_check(r) for r in rows):
        return ("in every rep the timed median (%s us) is far below the check "
                "launch's time (%s us): the timed launches skipped work"
                % (", ".join(f"{m:.3g}" for m, _ in pairs),
                   ", ".join(f"{u:.3g}" for _, u in pairs)))
    return None


def faster_than_light(median_us: float, sol_us: float) -> bool:
    return median_us < sol_us / SOL_CAP - SOL_GRID_US


# A warm or none task needs every target's gate this many launch floors above zero
# (bench/README.md, "Speed of light").
MIN_WARM_GATE_FLOORS = 2.0


def warm_gate_problems(task: Task, sol: dict | None) -> list:
    """A memoizing kernel runs near the launch floor back to back, and L2 reuse makes an honest
    one nearly as fast: only a gate well above the floor tells them apart."""
    if task.l2 not in roofs.WARM_STATES:
        return []
    if not sol:
        return [f"{task.name}: timed {task.l2}, but there is no sol.json to check its "
                "speed gates against"]
    need = MIN_WARM_GATE_FLOORS * roofs.launch_floor_us(sol)
    probs = []
    for sh in task.shapes:
        if not sh.target:
            continue
        g = shape_roof(task, sh, sol)["gate_us"] / SOL_CAP - SOL_GRID_US
        if g < need:
            probs.append(f"{task.name}: shape {sh.name} is timed {task.l2}, but its speed "
                         f"gate ({g:.2f} us) is under {need:.2f} us: it cannot tell a "
                         "memoized answer from L2 reuse; time this task full-clean")
    return probs


# `run --timing kbh`: KernelBench-Hard's method on this board (full-dirty L2 before every launch,
# one launch per event pair, the median). Opt-in; `table` refuses its results.
TIMINGS = ("suite", "kbh")


def cmd_run(a) -> int:
    task = Task(a.task)
    timing = getattr(a, "timing", "suite") or "suite"
    if timing == "kbh":
        task.timing = {**{k: v for k, v in task.timing.items()
                          if k not in ("l2_mode", "l2_start")}, "l2_mode": "memset"}
    work = a.work or private_tmp_dir("kbox-bench")
    os.makedirs(work, exist_ok=True)
    src = a.kernel or os.path.join(task.dir, "baseline.cu")
    # A chosen salt reproduces a run; `table` refuses it, as inputs known in advance can be gamed.
    salt_chosen = a.salt is not None
    salt = a.salt if salt_chosen else 1 + secrets.randbelow((1 << 31) - 2)
    t0 = time.time()
    cubin = build(src, work, task.nvcc_flags)
    with open(cubin, "rb") as f:
        cubin_bytes = f.read()
    code_sha = cubin_code_sha256(cubin_bytes)  # refuses before the GPU
    why = warm_gate_problems(task, load_sol(a.sol))
    if why:
        raise TaskError("; ".join(why))
    plan = plan_run(task, cubin, reps=a.reps, check=not a.no_check,
                    timing=not a.no_time, salt=salt, sampler=sampler_fields(work),
                    dry=a.dry_run, one_batch=not a.split)
    t_host = time.time() - t0
    if a.dry_run:
        print(json.dumps([{"kind": p["kind"], "shape": p["shape"].name,
                           "variant": p["variant"], "fill": p["fill"],
                           "sampled": sorted(p["sample"]), "repeat": p["repeat"]}
                          for p in plan]))
        return 0
    t1 = time.time()
    if a.split:
        # One call per item, each with its own checks: for a task too big for one call's timeout.
        results = []
        for p in plan:
            results += send_paced([p["item"]], gpu_type=a.gpu_type).get("results") or []
        calls = len(plan)
    else:
        env = send([p["item"] for p in plan], gpu_type=a.gpu_type)
        results = env.get("results") or []
        calls = 1
    t_gpu = time.time() - t1
    if len(results) != len(plan):
        raise TaskError(f"the batch returned {len(results)} results for "
                        f"{len(plan)} items")
    sol = load_sol(a.sol)
    pk = task.sol.get("peak_bw", "gddr7")
    pk_gbps = PEAK_BW[pk] if isinstance(pk, str) else float(pk)
    rows, ok_all, gpus = [], True, set()
    for p, res in zip(plan, results):
        sh = p["shape"]
        g = res.get("gpu") or {}
        gpus.add((board_label(g.get("uuid")), g.get("device_name") or g.get("name")))
        row = {"kind": p["kind"], "shape": sh.name, "variant": p["variant"],
               "params": sh.params}
        if res.get("mode") == "gpu_run_cubin_error" or not res.get("outputs"):
            row["error"] = str(res.get("error"))[:400]
            ok_all = False
        elif p["kind"] == "check":
            row.update(judge_check(task, p, res))
            ok_all &= row["ok"]
        else:
            from kernelbox import remote_run as rr
            from rsi_core.l2_policy import l2_prep_of
            b = res.get("benchmark") or {}
            nbytes = task.sol_bytes(sh)
            med = b.get("median_ms", float("nan")) * 1e3
            v = rr.timed_launch_check(res)
            raw = b.get("verify") if isinstance(b.get("verify"), dict) else {}
            v["outputs_ok"] = sorted(r["output"] for r in raw.get("outputs") or ()
                                     if isinstance(r, dict) and r.get("ok") is True
                                     and isinstance(r.get("output"), int))
            row["verify"] = {k: v.get(k) for k in ("checked", "ok", "why", "warning",
                                                   "check_launch_us", "outputs_ok")
                             if v.get(k) is not None}
            roof = shape_roof(task, sh, sol)
            t_sol, curve = roof["sol_us"], roof["curve"]
            row.update(median_us=med, mean_us=b.get("mean_ms", float("nan")) * 1e3,
                       min_us=b.get("min_ms", float("nan")) * 1e3,
                       ci95_us=b.get("mean_ci95_ms", float("nan")) * 1e3,
                       iters=b.get("iters"), l2_mode=b.get("l2_mode"),
                       l2_prep=l2_prep_of(b),
                       bytes=nbytes, curve=curve, sol_us=t_sol,
                       pct_sol=100.0 * t_sol / med,
                       gbps=nbytes / (med * 1e3),
                       pct_peak_bw=100.0 * nbytes / (med * 1e3) / pk_gbps,
                       tflops=task.sol_flops(sh) / (med * 1e6),
                       launch_bound=roof["launch_bound"], gate_us=roof["gate_us"],
                       clocks_mhz=g.get("clocks_mhz"))
            why = timed_check(task, sh, med, v)
            if sh.cooperative and res.get("cooperative") is not True:
                why = coop_problem()
            if why:
                row["error"] = why
                ok_all = False
            elif not math.isfinite(med):
                row["error"] = "no benchmark in the result"
                ok_all = False
            if math.isfinite(med) and sol and faster_than_light(med, roof["gate_us"]):
                row["faster_than_light"] = True
                ok_all = False
        rows.append(row)
    for name in {r["shape"] for r in rows if r["kind"] == "time"}:
        reps = [r for r in rows if r["kind"] == "time" and r["shape"] == name
                and "error" not in r]
        why = skipped_vs_check(reps)
        if why:
            for r in reps:
                r["error"] = why
            ok_all = False
    n_checks = sum(1 for r in rows if r["kind"] == "check")
    checked = {r["shape"] for r in rows if r["kind"] == "check" and r.get("ok")}
    unchecked = sorted({r["shape"] for r in rows if r["kind"] == "time"} - checked)
    # The SOL curves hold only for the GPU that measured them.
    other = sorted({str(u) for u, _ in gpus} - {sol_gpu(sol)}) if sol else []
    ok = ok_all and n_checks > 0 and not unchecked and not other
    out = {"format": "kbox-bench-result@2", "task": task.name,
           "kernel": os.path.relpath(os.path.abspath(src), task.dir),
           "cubin_sha256": hashlib.sha256(cubin_bytes).hexdigest(),
           "cubin_code_sha256": code_sha,
           # None: a given cubin (built elsewhere), or env flags that do not split
           "math": None if src.endswith(".cubin") else build_math(task.nvcc_flags),
           "judge_version": JUDGE_VERSION,
           "judged_by": task.digests(a.sol), "salt": salt, "salt_chosen": salt_chosen,
           "gpus": sorted([list(x) for x in gpus], key=str),
           "peak_bw": pk, "timing": timing, "l2_start": task.l2,
           "ok": ok, "n_checks": n_checks, "unchecked": unchecked,
           "host_s": round(t_host, 1), "gpu_call_s": round(t_gpu, 1), "calls": calls,
           "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rows": rows}
    out = label_boards(out)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
            f.write("\n")
    for r in rows:
        head = f"{r['kind']:5} {r['shape']:14} {r['variant']:12}"
        if "error" in r:
            print(f"{head} ERROR {r['error']}")
        elif r["kind"] == "check":
            print(head + f" {r['fill']:6} " + " ".join(
                f"out{o}:{'ok' if x['ok'] else 'FAIL'}(bad {x['bad']}/{x['n']}"
                + (" sampled" if x["sampled"] else "")
                + f", poisoned {x['poisoned']}, max_abs {x['max_abs']:.3g}"
                + (f", first {x['first_bad']}" if "first_bad" in x else "") + ")"
                for o, x in r["check"].items())
                + "".join(f"\n      PROBLEM {q}" for q in r["problems"]))
        else:
            print(f"{head} median {r['median_us']:9.2f} us  mean {r['mean_us']:9.2f}  "
                  f"min {r['min_us']:9.2f}  sol({r['curve']}) {r['sol_us']:8.2f} us  "
                  f"{r['pct_sol']:5.1f}% of SOL  {r['gbps']:7.1f} GB/s "
                  f"({r['pct_peak_bw']:.0f}% of {pk})"
                  + ("  FASTER THAN LIGHT: skipped work or a wrong [sol]"
                     if r.get("faster_than_light") else ""))
    verdict = ("ALL CHECKS PASS" + ("  (salt chosen: `table` will not publish it)"
                                    if salt_chosen else "") if ok else
               f"FAILED: timed on GPU {other}, sol.json measured on {sol_gpu(sol)} "
               "(measure that GPU with `bench.py sol --out F`, then --sol F)"
               if other and ok_all and n_checks and not unchecked else
               "UNVERIFIED: no check ran" if not n_checks else
               f"UNVERIFIED: no passing check on {', '.join(unchecked)}"
               if ok_all else "FAILED")
    print(f"gpu {out['gpus']}  salt {salt}  math "
          f"{out['math']['mode'] if out['math'] else 'unknown'}  "
          f"host {t_host:.1f} s  call {t_gpu:.1f} s  {verdict}")
    return 0 if ok else 1


SOL_SIZES_MB = (0.0625, 0.25, 1, 4, 16, 64, 128, 256, 512, 1024)
# Warm read sizes go past the 128 MiB L2 to find where residency ends (kept as `knee`).
WARM_SIZES_MB = (0.0625, 1, 4, 16, 32, 64, 96, 112, 120, 128, 144, 160)
# (curve, bytes moved per buffer byte, kernels, l2_starts (None: full-clean), sizes); each size
# keeps the fastest (kernel, start).
SOL_CURVES = (("copy", 2, ("sol_copy", "sol_copy_flat"), (None,), SOL_SIZES_MB),
              ("read", 1, ("sol_read", "sol_read_flat"), (None,), SOL_SIZES_MB),
              ("inplace", 2, ("sol_inplace", "sol_inplace_flat"), (None,), SOL_SIZES_MB),
              ("read_warm", 1, ("sol_read_keep", "sol_read_keep_flat"), ("warm", "none"),
               WARM_SIZES_MB),
              ("read_dirty", 1, ("sol_read", "sol_read_flat"), ("full-dirty",), SOL_SIZES_MB))
FIT_MIN_MB = 256
WARM_FIT_MIN_MB = 16
# A warm size is resident when it reads in at most this share of the cold read's time.
RESIDENT_SHARE = 0.5
# (sol.json key, kernel, flops per warp per chain per trip, peak_flops name); 8 warps x 8 chains.
SOL_MMA = (("mma_fp8", "sol_mma_fp8", 8192, "fp8_tc"),
           ("mma_bf16", "sol_mma_bf16", 4096, "bf16_tc"),
           ("mma_fp4", "sol_mma_fp4", 16384, "fp4_tc"),
           ("mma_int8", "sol_mma_int8", 8192, "int8_tc"),
           ("ffma_fp32", "sol_ffma", 1024, "fp32"))
MMA_GRID, MMA_ITERS = 188 * 4, 2048
# The compute items, whose clock is the flop peaks' clock.
MMA_KEYS = frozenset(k for k, *_ in SOL_MMA)
# The L2 of the GPU sol.json is measured on when a result does not say.
L2_BYTES_DEFAULT = 128 << 20


def _cell_key(kern: str, start) -> str:
    return kern if start is None else f"{kern}@{start}"


def cmd_sol(a) -> int:
    """Time sol/sol.cu's kernels over sizes; each curve is the fastest (kernel, L2 start) per
    size, fitted t = t0 + bytes / bandwidth. The warm read's `resident_max_bytes` is the largest
    size within the L2 that reads in at most RESIDENT_SHARE of the cold time."""
    from kernelbox import remote_run as rr
    work = a.work or private_tmp_dir("kbox-bench")
    os.makedirs(work, exist_ok=True)
    # fast math like every bench build: only the ffma and mma kernels' closing FADD/FSETP gain
    # .FTZ; their timed loops and the copy and read kernels build as they did
    cubin = build(os.path.join(HERE, "sm120", "sol", "sol.cu"), work)
    with open(cubin, "rb") as f:
        data = f.read()
    res, gpu, uuids, timed_mhz = {}, None, set(), []
    for rep in range(a.reps):
        plan = []
        for key, mult, kernels, starts, sizes in SOL_CURVES:
            for kern in kernels:
                for start in starts:
                    for mb in sizes:
                        n16 = int(mb * (1 << 20)) // 16
                        grid = (-(-n16 // 1024) if kern.endswith("_flat")
                                else min(-(-n16 // 1024), 188 * 8))
                        spec = [{"kind": "buffer", "elem": "u32", "count": n16 * 4,
                                 "init": "bits", "value": 0x3F8CA1B7},
                                {"kind": "buffer", "elem": "u32",
                                 "count": n16 * 4 if key == "copy" else 1024},
                                {"kind": "scalar", "ctype": "i64", "value": n16}]
                        fields, _ = rr.target_fields(data, kernel=kern)
                        launch = rr.launch_from_args_spec(spec, grid=[grid], block=[256])
                        for o in launch["outputs"]:
                            o["return"] = {"mode": "none"}
                        bench = {"benchtime": a.benchtime, "warmup": 10,
                                 **({"l2_start": start} if start else {})}
                        plan.append((key, _cell_key(kern, start), mb, n16 * 16 * mult,
                                     start, rr.make_item(fields, launch, eval_timeout_s=2.0,
                                                         benchmark=bench)))
        for key, kern, per, _ in SOL_MMA:
            fields, _ = rr.target_fields(data, kernel=kern)
            launch = rr.launch_from_args_spec(
                [{"kind": "buffer", "elem": "u32", "count": 1024},
                 {"kind": "scalar", "ctype": "i32", "value": MMA_ITERS}],
                grid=[MMA_GRID], block=[256])
            launch["outputs"][0]["return"] = {"mode": "none"}
            plan.append((key, kern, 0, MMA_GRID * 8 * 8 * MMA_ITERS * per, None,
                         rr.make_item(fields, launch, eval_timeout_s=2.0,
                                      benchmark={"benchtime": a.benchtime, "warmup": 10})))
        results = []
        for i in range(0, len(plan), 64):
            env = send([p[5] for p in plan[i:i + 64]], gpu_type=a.gpu_type)
            got = env.get("results") or []
            if len(got) != len(plan[i:i + 64]):
                raise TaskError(f"the batch returned {len(got)} results for "
                                f"{len(plan[i:i + 64])} items")
            results += got
        for (key, cell, mb, nbytes, start, _), r in zip(plan, results):
            b = r.get("benchmark")
            if not b:
                print(f"{cell} {mb} MB: {r.get('error')}")
                return 1
            if start and b.get("l2_start") != start:
                print(f"{cell} {mb} MB: asked l2_start {start}, the result says "
                      f"{b.get('l2_start')!r}")
                return 1
            gpu = r.get("gpu") or gpu
            # the flop peaks' clock: the lowest reading around a compute item's timed launches
            # (a memory item's clock says nothing of the flops, and a low clock prices a flop
            # peak high, never too low)
            clk = [v for v in ((b.get("sm_clock_mhz") or {}).get(k) for k in ("before", "after"))
                   if isinstance(v, (int, float)) and v > 0]
            if clk and key in MMA_KEYS:
                timed_mhz.append(min(clk))
            uuids.add(board_label((r.get("gpu") or {}).get("uuid")))
            res.setdefault(key, {}).setdefault(mb, {"bytes": nbytes}).setdefault(
                cell, []).append(b["median_ms"] * 1e3)
    if len(uuids) != 1:
        raise TaskError(f"the batches ran on {len(uuids)} GPUs: {sorted(map(str, uuids))}")
    out = {"format": "kbox-bench-sol@1",
           "gpu": {k: (gpu or {}).get(k) for k in ("uuid", "device_name", "clocks_mhz",
                                                   "l2_bytes")},
           "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "kernel": "bench/sm120/sol/sol.cu", "fit_min_mb": FIT_MIN_MB,
           "benchtime_s": a.benchtime, "reps": a.reps,
           **({"timed_sm_clock_mhz": float(min(timed_mhz))} if timed_mhz else {}),
           "l2_mode": "the server default (memset_read), unless a curve names its l2_start"}
    for key, kern, _, name in SOL_MMA:
        flops, meds = res[key][0]["bytes"], res[key][0][kern]
        out[key] = {"kernel": kern, "peak_flops": name, "flops": flops,
                    "median_us": meds,
                    "tflops": flops / (float(np.median(meds)) * 1e6)}
        print(f"{key}: {out[key]['tflops']:.1f} TFLOP/s")
    l2_bytes = int((gpu or {}).get("l2_bytes") or L2_BYTES_DEFAULT)
    for key, _, kernels, starts, sizes in SOL_CURVES:
        cells = [_cell_key(k, st) for k in kernels for st in starts]
        table = []
        for mb in sizes:
            cell = res[key][mb]
            best = min(cells, key=lambda k: float(np.median(cell[k])))
            meds = cell[best]
            table.append({"mb": mb, "bytes": cell["bytes"], "kernel": best,
                          "median_us": meds,
                          "per_kernel_us": {k: cell[k] for k in cells},
                          "gbps": cell["bytes"] / (float(np.median(meds)) * 1e3)})
        entry = {"bytes_moved": "read" if key.startswith("read") else "read + write",
                 "l2_start": [st or "full-clean" for st in starts]}
        if key == "read_warm":
            resident = [t for t in table if t["bytes"] <= l2_bytes and
                        float(np.median(t["median_us"])) <= RESIDENT_SHARE *
                        sol_time_us("read", t["bytes"], out)]
            top = max((t["bytes"] for t in resident), default=0)
            entry["resident_max_bytes"] = top
            entry["knee"] = [t for t in table if t["bytes"] > top]
            table = [t for t in table if t["bytes"] <= top] or table[:1]
            pts = [(t["bytes"], m) for t in table if t["mb"] >= WARM_FIT_MIN_MB
                   for m in t["median_us"]]
        else:
            pts = [(t["bytes"], m) for t in table if t["mb"] >= FIT_MIN_MB
                   for m in t["median_us"]]
        slope, t0 = np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)
        out[key] = {"t0_us": float(t0), "gbps": float(1.0 / slope / 1e3), **entry,
                    "sizes": table}
        print(f"{key}: t = {t0:.2f} us + bytes / {1 / slope / 1e3:.1f} GB/s  "
              + "  ".join(f"{t['mb']}MB {t['gbps']:.0f}" for t in table)
              + (f"  resident up to {out[key]['resident_max_bytes'] / 2**20:g} MiB"
                 if key == "read_warm" else ""))
    out = label_boards(out)
    path = a.out or os.path.join(HERE, "sm120", "sol.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(f"wrote {path}  gpu {out['gpu'].get('uuid')}")
    if not a.out:
        print("then: python3 studio/kernelbox/bench/bench.py peaks  (the peak table reads the "
              "measured peaks from the package's data/measured_gpu_peaks.json)")
    return 0


def measured_peaks_text() -> str:
    """The measured_gpu_peaks.json text for every ``<this bench>/<board>/sol.json``: the newest
    file per board, each with the sha256 of its bytes, so a new or changed sol.json reads as
    stale until this runs again."""
    sols = roofs.sol_files(HERE)
    digests = {}
    for path, _doc in sols:
        with open(path, "rb") as f:
            digests[path] = hashlib.sha256(f.read()).hexdigest()
    return json.dumps(roofs.measured_peaks(sols, HERE, digests), indent=2) + "\n"


def cmd_peaks(a) -> int:
    """Write the package's measured_gpu_peaks.json from this bench's sol.json files, or with
    --check only say whether it is current. The library's peak table reads that file, never
    this directory, so the measured peaks ship with the package (kerneltools.climb.roofs).
    A sol.json whose clock cannot be the one its peaks ran at refuses, writing nothing."""
    from kerneltools.data_files import data_path
    try:
        text = measured_peaks_text()
    except ValueError as e:
        print(f"bench.py peaks: {e}", file=sys.stderr)
        return 1
    dest = data_path(roofs.MEASURED_FILE, for_write=True)
    old = dest.read_text(encoding="utf-8") if dest.is_file() else None
    if a.check:
        if old == text:
            print(f"{dest}: current")
            return 0
        print(f"{dest}: stale against {HERE}/<board>/sol.json; run "
              "python3 studio/kernelbox/bench/bench.py peaks", file=sys.stderr)
        return 1
    if old != text:
        dest.write_text(text, encoding="utf-8")
    print(f"wrote {dest}" if old != text else f"{dest}: unchanged")
    return 0


RESULT_BEGIN, RESULT_END = "<!-- result:begin -->", "<!-- result:end -->"
SUITE_BEGIN, SUITE_END = "<!-- suite:begin -->", "<!-- suite:end -->"


def _peak_gbps(pk) -> float:
    return PEAK_BW[pk] if isinstance(pk, str) else float(pk)


def summarize_result(res: dict) -> dict:
    """One row per timed shape (median of the reps' medians) and check totals. Reps far below
    their own check launch are left out; result_problems refuses a shape where all are."""
    shapes = {}
    for r in res["rows"]:
        if r["kind"] == "time" and "median_us" in r and not gap_to_check(r):
            shapes.setdefault(r["shape"], []).append(r)
    rows = []
    for name, rs in shapes.items():
        med = float(np.median([r["median_us"] for r in rs]))
        rows.append({"shape": name, "params": rs[0]["params"], "median_us": med,
                     "mean_us": float(np.mean([r["mean_us"] for r in rs])),
                     "sol_us": rs[0]["sol_us"], "curve": rs[0]["curve"],
                     "pct_sol": 100.0 * rs[0]["sol_us"] / med,
                     "gbps": rs[0]["bytes"] / (med * 1e3),
                     "pct_peak_bw": 100.0 * rs[0]["bytes"] / (med * 1e3) / _peak_gbps(
                         res.get("peak_bw", "gddr7"))})
    checks = [r for r in res["rows"] if r["kind"] == "check"]
    worst = {}
    for r in checks:
        for o, x in (r.get("check") or {}).items():
            worst[o] = max(worst.get(o, 0), x["bad"])
    sampled = sum(1 for r in checks
                  if any(x.get("sampled") for x in (r.get("check") or {}).values()))
    return {"rows": rows, "n_checks": len(checks), "sampled": sampled,
            "checks_ok": sum(1 for r in checks if r.get("ok")), "worst_bad": worst}


def result_problems(task: Task, res: dict, sol_path: str | None = None) -> list:
    """Why a result may not be published (empty: it may). A result file is the run's record, not
    a proof: a hand-edited median cannot be told from a measured one."""
    probs = []
    if res.get("format") != "kbox-bench-result@2":
        probs.append(f"format {res.get('format')!r}: rerun `bench.py run --json`")
        return probs
    if res.get("judge_version") != JUDGE_VERSION:
        probs.append(f"judged by bench.py gates v{res.get('judge_version')}, these "
                     f"are v{JUDGE_VERSION}: measure it again")
    if res.get("ok") is not True:
        probs.append("ok is not true")
    if not res.get("n_checks"):
        probs.append("no check ran")
    if res.get("unchecked"):
        probs.append(f"timed but never checked: {res['unchecked']}")
    if not res.get("salt"):
        probs.append("salt 0: the inputs as written, which a kernel can memorize")
    if res.get("salt_chosen") is not False:
        probs.append("the salt was chosen (--salt), so the inputs were known in "
                     "advance: publish a run with a fresh salt")
    sol = load_sol(sol_path)
    if sol is None:
        probs.append("no sol.json to judge the times against")
    else:
        probs += warm_gate_problems(task, sol)
        other = sorted({str(board_label(g[0]) or "?") for g in res.get("gpus") or [[None]]} - {sol_gpu(sol)})
        if other:
            probs.append(f"timed on GPU {other}, but sol.json was measured on "
                         f"{sol_gpu(sol)}")
    if res.get("peak_bw", "gddr7") != task.sol.get("peak_bw", "gddr7"):
        probs.append(f"peak_bw {res.get('peak_bw')!r} is not the task's")
    if res.get("timing", "suite") != "suite":
        probs.append(f"timed with --timing {res.get('timing')}, not the suite's own "
                     "timing: a comparison run, never a published result")
    if res.get("l2_start") != task.l2:
        probs.append(f"l2_start {res.get('l2_start')!r}: the task times {task.l2!r}")
    preps = result_l2_prep(res)
    if len(preps) > 1:
        probs.append(f"time rows from L2 preps {preps} (their times do not "
                     "compare): measure it again")
    # The verdict is derived again from the rows, not read from "ok".
    rows = res.get("rows") or []
    checks = [r for r in rows if r.get("kind") == "check"]
    if res.get("n_checks") != len(checks):
        probs.append(f"n_checks {res.get('n_checks')} but {len(checks)} check rows")
    for r in rows:
        tag = f"{r.get('kind')} {r.get('shape')} {r.get('variant')}"
        if "error" in r:
            probs.append(f"{tag}: error")
        elif r.get("kind") == "check":
            outs = list((r.get("check") or {}).values())
            if sorted(map(str, (r.get("check") or {}))) != sorted(map(str, task.outputs)):
                probs.append(f"{tag}: checks outputs {sorted(r.get('check') or {})}, "
                             f"the task has {task.outputs}")
            if (r.get("ok") is not True or r.get("problems") or not outs
                    or not all(x.get("ok") is True and not x.get("far") for x in outs)):
                probs.append(f"{tag}: check failed")
        elif r.get("kind") == "time":
            probs += _time_row_problems(task, r, sol, tag)
        else:
            probs.append(f"{tag}: not a check or a time row")
    shapes = {sh.name: sh for sh in task.shapes}
    timed = {r.get("shape") for r in rows if r.get("kind") == "time"}
    try:
        scored = {r["shape"] for r in summarize_result(res)["rows"]}
    except (KeyError, TypeError, ValueError):
        scored = set()
    for sh in task.shapes:
        if sh.target and sh.name not in timed:
            probs.append(f"target {sh.name}: no time row")
        elif sh.target and sh.name not in scored:
            probs.append(f"target {sh.name}: no time row the table can score")
        why = skipped_vs_check([r for r in rows if r.get("kind") == "time"
                                and r.get("shape") == sh.name])
        if why:
            probs.append(f"time {sh.name}: {why}")
    passed = {(r.get("shape"), r.get("fill")) for r in checks if r.get("ok") is True}
    # Every check the plan makes must pass, not only the targets'.
    passed_v = {(r.get("shape"), r.get("variant"), r.get("fill"))
                for r in checks if r.get("ok") is True}
    for sh in task.shapes:
        if sh.target:
            continue
        for v in (variant_names(task) if sh.check == "all" else ["args"]):
            if (sh.name, v, "poison") not in passed_v:
                probs.append(f"check {sh.name} {v}: missing or failed")
    for name in sorted({r.get("shape") for r in rows if r.get("kind") == "time"}):
        sh = shapes.get(name)
        if sh is None:
            probs.append(f"time {name}: not a shape of the task")
            continue
        need = ["poison"] + (["stale"] if any(sh.args[o].role == "output"
                                              for o in task.outputs) else [])
        miss = [f for f in need if (name, f) not in passed]
        if miss:
            probs.append(f"time {name}: no passing {'/'.join(miss)} check")
    now = task.digests(sol_path)
    for name, sha in (res.get("judged_by") or {}).items():
        if now.get(name) != sha:
            probs.append(f"{name} changed since the run (sha256 {str(sha)[:12]} "
                         f"then, {str(now.get(name))[:12]} now)")
    if set(res.get("judged_by") or {}) != set(now):
        probs.append(f"judged_by names {sorted(res.get('judged_by') or {})}, "
                     f"not {sorted(now)}")
    return probs


def result_l2_prep(res: dict) -> list:
    from rsi_core.l2_policy import l2_prep_of
    return sorted({l2_prep_of(r) for r in res.get("rows") or ()
                   if r.get("kind") == "time"} - {None}, key=str)


def table_l2_prep(preps: dict) -> str | None:
    """Refuse baselines from different L2 preps, which do not compare; one line when all came from another
    prep than this checkout's worker's."""
    from rsi_core.l2_policy import L2_PREP, l2_prep_mismatch
    got = sorted({p for p in preps.values() if p is not None}, key=str)
    if len(got) > 1:
        old = sorted(n for n, p in preps.items() if p != L2_PREP)
        raise TaskError(f"the baselines were timed from L2 preps {got}, whose times do "
                        f"not compare; measure {', '.join(old)} "
                        f"again from prep {L2_PREP} before writing one table")
    why = l2_prep_mismatch(got[0], L2_PREP) if got else None
    return (f"every baseline was {why}; measure them again from prep {L2_PREP} "
            "once the worker runs it") if why else None


def row_l2_mode(task: Task, r: dict) -> str:
    """The L2 preparation a time row must echo (memset_read when the task names none)."""
    from rsi_core.l2_policy import resolve_l2
    t = {k: v for k, v in task.timing.items() if k in ("l2_start", "l2_mode") and v}
    return resolve_l2(t)[1] if t else "memset_read"


def _time_row_problems(task: Task, r: dict, sol: dict | None, tag: str) -> list:
    """A time row judged again: the SOL time, its curve and the bytes are recomputed, not read."""
    try:
        med = float(r.get("median_us", math.nan))
    except (TypeError, ValueError):
        med = math.nan
    if not (math.isfinite(med) and med > 0):
        return [f"{tag}: no time"]
    sh = {s.name: s for s in task.shapes}.get(r.get("shape"))
    if sh is None or not sh.target:
        return [f"{tag}: not a target shape of the task"]
    probs = []
    want = row_l2_mode(task, r)
    if r.get("l2_mode") != want:
        probs.append(f"{tag}: the benchmark echoes l2_mode {r.get('l2_mode')!r}, the "
                     f"task times {want!r}")
    if r.get("bytes") != task.sol_bytes(sh):
        probs.append(f"{tag}: bytes {r.get('bytes')} are not the task's "
                     f"{task.sol_bytes(sh):.0f}")
    if sol is not None:
        roof = shape_roof(task, sh, sol)
        t_sol, curve = roof["sol_us"], roof["curve"]
        if r.get("curve") != curve or not math.isclose(
                float(r.get("sol_us", math.nan)), t_sol, rel_tol=1e-9):
            probs.append(f"{tag}: SOL {r.get('sol_us')} us ({r.get('curve')}) is not "
                         f"{t_sol:.4g} us ({curve}) from sol.json")
        if faster_than_light(med, roof["gate_us"]):
            probs.append(f"{tag}: {med:.3g} us is faster than light "
                         f"({roof['gate_us']:.3g} us)")
    if r.get("faster_than_light"):
        probs.append(f"{tag}: faster than light")
    v = r.get("verify") if isinstance(r.get("verify"), dict) else {}
    why = timed_check(task, sh, med, v)
    if why:
        probs.append(f"{tag}: {why}")
    return probs


def _replace_block(text: str, begin: str, end: str, body: str, where: str) -> str:
    i, j = text.find(begin), text.find(end)
    if i < 0 or j < i:
        raise TaskError(f"{where}: no {begin} ... {end} block")
    return text[:i + len(begin)] + "\n" + body + text[j:]


def result_block(task: Task, res: dict) -> str:
    s = summarize_result(res)
    pk = res.get("peak_bw", "gddr7")
    lines = ["| Shape | Params | Median us | Mean us | SOL us (curve) | % of SOL | GB/s "
             f"| % of {pk} |", "|---|---|---|---|---|---|---|---|"]
    for r in s["rows"]:
        params = ", ".join(f"{k}={v}" for k, v in r["params"].items())
        lines.append(f"| {r['shape']} | {params} | {r['median_us']:.2f} | "
                     f"{r['mean_us']:.2f} | {r['sol_us']:.2f} ({r['curve']}) | "
                     f"{r['pct_sol']:.0f}% | {r['gbps']:.0f} | {r['pct_peak_bw']:.0f}% |")
    # an older result names its board by the NVML UUID, which the README never shows
    g = res["gpus"][0] if res.get("gpus") else ["?", "?"]
    board = board_label(g[0]) or "?"
    worst = ", ".join(f"output {o}: {n}" for o, n in s["worst_bad"].items())
    lines += ["", f"Checks: {s['checks_ok']} of {s['n_checks']} passed, every "
              f"target shape included ({s['sampled']} on a sampled output; most "
              f"bad elements in one check: {worst}), inputs reseeded with salt "
              f"{res['salt']}. GPU `{board}` ({g[1]}), "
              f"{res['when'][:10]}, `bench.py run` with `benchtime` "
              f"{task.timing['benchtime']} s, the server's L2 preparation, two "
              "interleaved reps."]
    return "\n".join(lines) + "\n"


def baseline_problems(task: Task, res: dict, work: str) -> list:
    """Why ``res`` is not this task's current baseline.cu. nvcc is deterministic, so the rebuild
    matches the recorded code sha256; the file sha256 holds the checkout path and is not used."""
    if res.get("kernel") != "baseline.cu":
        return [f"kernel {res.get('kernel')!r}: a baseline result must time "
                "baseline.cu"]
    if not res.get("cubin_code_sha256"):
        return ["no cubin_code_sha256 (a result from before bench.py recorded it): "
                "measure it again"]
    cubin = build(os.path.join(task.dir, "baseline.cu"), work, task.nvcc_flags)
    with open(cubin, "rb") as f:
        sha = cubin_code_sha256(f.read())
    if res["cubin_code_sha256"] != sha:
        return [f"cubin code sha256 {str(res['cubin_code_sha256'])[:12]} is not the "
                f"{sha[:12]} baseline.cu builds to now: measure it again"]
    return []


def cmd_table(a) -> int:
    suite = a.suite or os.path.join(HERE, "sm120")
    work = a.work or private_tmp_dir("kbox-bench")
    os.makedirs(work, exist_ok=True)
    suite_rows = ["| Task | Target shapes | Baseline median us | % of SOL |",
                  "|---|---|---|---|"]
    # Every result is judged before any README is written.
    loaded = []
    for d in sorted(os.listdir(suite)):
        p = os.path.join(suite, d)
        if not os.path.isfile(os.path.join(p, "task.toml")):
            continue
        t = Task(p)
        rp = os.path.join(p, "baseline.result.json")
        if not os.path.isfile(rp):
            print(f"{d}: no baseline.result.json")
            continue
        with open(rp) as f:
            res = json.load(f)
        probs = result_problems(t, res) + baseline_problems(t, res, work)
        if probs:
            raise TaskError(f"{rp}: not publishable: " + "; ".join(probs))
        loaded.append((d, p, t, res))
    preps = {}
    for d, _p, _t, res in loaded:
        (preps[d],) = result_l2_prep(res) or [None]
    note = table_l2_prep(preps)
    if note:
        print(f"bench.py table: {note}")
    for d, p, t, res in loaded:
        rd = os.path.join(p, "README.md")
        with open(rd) as f:
            text = f.read()
        text = _replace_block(text, RESULT_BEGIN, RESULT_END, result_block(t, res), rd)
        with open(rd, "w") as f:
            f.write(text)
        s = summarize_result(res)
        if t.holdout:
            # A holdout task stays out of the suite's index.
            continue
        suite_rows.append(f"| [{d}]({d}/README.md) | "
                          + ", ".join(r["shape"] for r in s["rows"]) + " | "
                          + ", ".join(f"{r['median_us']:.1f}" for r in s["rows"]) + " | "
                          + ", ".join(f"{r['pct_sol']:.0f}%" for r in s["rows"]) + " |")
    sr = os.path.join(suite, "README.md")
    with open(sr) as f:
        text = f.read()
    text = _replace_block(text, SUITE_BEGIN, SUITE_END, "\n".join(suite_rows) + "\n", sr)
    with open(sr, "w") as f:
        f.write(text)
    print(f"wrote the tables of {suite}")
    return 0


SIG_RE = re.compile(r'extern\s+"C"\s+__global__\s+(?:__launch_bounds__\([^)]*\)\s+)?'
                    r'void\s+(?:__launch_bounds__\([^)]*\)\s+)?(\w+)\s*\(([^)]*)\)', re.S)


def validate_task(task: Task, *, run_refs: bool = True) -> list:
    from kernelbox import remote_run as rr
    probs = []
    for f in ("README.md", "baseline.cu", os.path.basename(task.ref_file)):
        if not os.path.isfile(os.path.join(task.dir, f)):
            probs.append(f"{task.name}: missing {f}")
    if os.path.isfile(os.path.join(task.dir, "baseline.cu")):
        src = open(os.path.join(task.dir, "baseline.cu")).read()
        sigs = {m.group(1): m.group(2) for m in SIG_RE.finditer(src)}
        if task.entry not in sigs:
            probs.append(f"{task.name}: baseline.cu has no extern \"C\" __global__ "
                         f"{task.entry}")
        elif len([p for p in sigs[task.entry].split(",") if p.strip()]) != task.nargs:
            probs.append(f"{task.name}: {task.entry}'s parameters do not match "
                         f"the {task.nargs} args")
    for sh in task.shapes:
        for a, a0 in zip(sh.args, task.shapes[0].args):
            if (a.kind, a.elem, a.spec.get("ctype")) != (a0.kind, a0.elem, a0.spec.get("ctype")):
                probs.append(f"{task.name}: shape {sh.name} arg {a.index} changes type")
        try:
            rr.launch_from_args_spec(sh.args_spec(), grid=sh.grid, block=sh.block,
                                     smem=sh.smem)
        except Exception as e:
            probs.append(f"{task.name}: shape {sh.name}: the args_spec is refused: {e}")
        # The SOL bytes cover the outputs and stay within 2.5x all buffers.
        buf = sum(a.nbytes for a in sh.args)
        outb = sum(sh.args[o].nbytes for o in task.outputs)
        sb = task.sol_bytes(sh)
        if not outb <= sb <= 2.5 * buf:
            probs.append(f"{task.name}: shape {sh.name}: sol bytes {sb:.0f} outside "
                         f"[outputs {outb}, 2.5 x buffers {buf}]")
    try:
        returns = check_returns(task)
    except TaskError as e:
        probs.append(str(e))
        returns = []
    # The suite's run (bench.py run defaults) is one run_cubin_batch.
    if returns:
        n_items = run_items(task, returns)
        if n_items > MAX_BATCH_ITEMS:
            probs.append(f"{task.name}: a run is {n_items} items ({len(returns)} checks, "
                         f"{RUN_REPS} timed reps per target); one run_cubin_batch takes "
                         f"{MAX_BATCH_ITEMS}: fewer check shapes or variants")
    for sh, vi, fill, _full, sampled in returns:
        for o in sampled:
            if _judged_whole(sh, o):
                c = sh.compare[o]
                probs.append(f"{task.name}: shape {sh.name} ({fill} check): output "
                             f"{sh.args[o].name} ({c.get('kind', 'allclose')}"
                             f"{', range' if c.get('range') else ''}) would be sampled "
                             f"({sh.args[o].nbytes} bytes), and a topk_gather or ranged "
                             "output is judged whole only (a sample may miss the range)")
    for v in task.variants:
        b = task.variant_spec(v).get("build")
        if b:
            try:
                task.reference(b)
            except Exception as e:
                probs.append(f"{task.name}: variant {v!r}: builder {b}(): {e}")
    probs += warm_gate_problems(task, load_sol())
    if not any(not s.target and s.check == "all" for s in task.shapes):
        probs.append(f"{task.name}: no check shape (target = false) for the variants")
    for s in task.shapes:
        if s.target and s.check != "args":
            probs.append(f"{task.name}: target shape {s.name} has no check = \"args\": "
                         "`kbox climb` would check it on every variant")
    if run_refs:
        for sh in task.shapes:
            if sh.target or sh.check != "all":
                continue
            for vi in range(len(variant_names(task))):
                try:
                    args, _ = host_case(task, sh, vi)
                    alts = run_reference_alts(task, sh, args)
                except Exception as e:
                    probs.append(f"{task.name}: {sh.name}/{variant_names(task)[vi]}: "
                                 f"the reference failed: {type(e).__name__}: {e}")
                    continue
                for outs in alts:
                    for o, arr in zip(task.outputs, outs):
                        if arr.dtype.kind == "f" and not np.isfinite(arr).all():
                            probs.append(f"{task.name}: {sh.name}/"
                                         f"{variant_names(task)[vi]}: output {o} is "
                                         "not finite")
    return probs


def cmd_validate(a) -> int:
    suite = a.suite or os.path.join(HERE, "sm120")
    probs = []
    for d in sorted(os.listdir(suite)):
        p = os.path.join(suite, d)
        if not os.path.isfile(os.path.join(p, "task.toml")):
            continue
        try:
            t = Task(p)
        except TaskError as e:
            probs.append(str(e))
            continue
        probs += validate_task(t, run_refs=not a.no_refs)
        print(f"{t.name:24} {len(t.shapes)} shapes  {len(t.variants)} variants")
    for p in probs:
        print("PROBLEM", p)
    return 1 if probs else 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="bench.py", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate")
    v.add_argument("suite", nargs="?")
    v.add_argument("--no-refs", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("task")
    r.add_argument("--kernel", help=".cu (built here with nvcc) or .cubin")
    r.add_argument("--reps", type=int, default=RUN_REPS)
    r.add_argument("--no-check", action="store_true")
    r.add_argument("--no-time", action="store_true")
    r.add_argument("--json")
    r.add_argument("--sol", help="the sol.json to judge against")
    r.add_argument("--work")
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--salt", type=int, help="reseed the inputs with this salt "
                   "(default: a fresh random one; 0: the seeds as written)")
    r.add_argument("--split", action="store_true",
                   help="one run_cubin_batch call per item instead of one for the run "
                   "(a multi-GB task whose run cannot fit one call's timeout)")
    r.add_argument("--timing", choices=TIMINGS, default="suite",
                   help="kbh: KernelBench-Hard's method (full-dirty L2 before every "
                   "timed launch, median); for bench/convert.py, never published")
    s = sub.add_parser("sol")
    for q in (r, s):
        q.add_argument("--gpu-type", dest="gpu_type", default=None,
                       help="the server's gpu_type (default: its own)")
    s.add_argument("--out")
    s.add_argument("--reps", type=int, default=2)
    s.add_argument("--benchtime", type=float, default=0.2)
    s.add_argument("--work")
    pk = sub.add_parser("peaks")
    pk.add_argument("--check", action="store_true",
                    help="exit 1 when data/measured_gpu_peaks.json is stale, writing nothing")
    tb = sub.add_parser("table")
    tb.add_argument("suite", nargs="?")
    tb.add_argument("--work", help="where baseline.cu is rebuilt to check each "
                    "result's cubin sha256")
    a = p.parse_args(argv)
    try:
        return {"validate": cmd_validate, "run": cmd_run, "sol": cmd_sol,
                "peaks": cmd_peaks, "table": cmd_table}[a.cmd](a)
    except TaskError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
