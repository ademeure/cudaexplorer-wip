#!/usr/bin/env python3
"""Does a fresh GPU worker see what the previous person's run left on the GPU?

Global-memory arenas are zeroed at allocation and before their free. This checks the places that
zeroing does not reach. One run, as person A, writes MAGIC into every SM's shared memory, every
warp slot's local memory, the device heap (in-kernel malloc, freed again) and a module's globals.
The next run, as person B and so in a fresh worker, reads each place before it writes it and counts
the words that are not zero and the words that are MAGIC. It also reads a large output it never
wrote, which checks the arena zeroing itself.

Not covered, because no kernel can read them: the blocks of the KernelBox parent's torch allocator
that held a run's input tensors (person A's run carries a MAGIC input all the same, so the parent
is in the state a real run leaves; KernelBox's batch-session tests check their zeroing).

Two checks of the method run first, as person A. A self-check writes and reads shared memory in
one launch, which must find MAGIC, or the read is broken. A control does each write and its read
as two launches of ONE worker: a place that carries MAGIC there is a place a second worker could
see it, and a place that does not is named, because person B's zeros there show less. The arena
output has no control: nothing but the arena zeroing writes it.

--shared-kib is the dynamic shared memory one block asks for. It must be the most this GPU gives
one block, so that one block fills an SM (96 on an L4; ``kernelbox._group_scrub.device_shape``).

Registers and constant banks are not covered: compiled code cannot read either before it is
written (see the docstring of ``kernelbox._group_scrub``).

    PYTHONPATH=core:studio/kernelbox/python:studio/kerneltools/python KBOX_MCP_BOUNDARY=modal \\
        python studio/kernelbox/scripts/residue_check.py [--arch sm_89] [--gpu-type L4]

Four short GPU calls. Exit 0 = person B read only zeros, 1 = person B read person A's MAGIC,
3 = no MAGIC but words that are not zero, 2 = no verdict. The last line starts PASS or FAIL."""
from __future__ import annotations

import argparse
import base64
import json
import os
import struct
import subprocess
import sys
import tempfile
import zlib

MAGIC = 0xA5C3E17B
PLACES = ("shared memory", "local memory", "device heap", "module globals", "unwritten output")
COUNTERS = 4                        # words read, nonzero words, MAGIC words, first nonzero word
SHARED_BLOCK, LOCAL_BLOCK = 1024, 128   # 128: the block that fills warp slots (_group_scrub)
GRID = 1024                         # several waves of blocks over every SM of any GPU we serve
INPUT_WORDS = 4 << 20               # the 16 MiB input person A leaves in the parent
UNWRITTEN_WORDS = 16 << 20          # the 64 MiB output person B reads without writing
WRITE_SHARED, WRITE_REST, READ_SHARED, READ_REST, SELF_SHARED = range(5)

SRC = r"""
#include <stdlib.h>
#define MAGIC 0xA5C3E17Bu
#define LOCAL_WORDS 1024            // a 4 KiB frame, the largest the group scrub poisons
#define GLOBAL_WORDS (1 << 20)      // 4 MiB of module globals
#define HEAP_CHUNK_WORDS (1 << 16)  // 256 KiB a malloc
#define HEAP_CHUNKS 24              // 6 MiB of the default 8 MiB device heap
enum { SHARED, LOCAL, HEAP, GLOBALS, UNWRITTEN };
enum { WRITE_SHARED, WRITE_REST, READ_SHARED, READ_REST, SELF_SHARED };

__device__ unsigned residue_globals[GLOBAL_WORDS];
// the heap chunks block 0's first thread takes, which every thread of block 0 then writes or reads,
// so no one thread walks 6 MiB alone (a call stays within List L's 0.5 s)
__device__ unsigned *residue_chunks[HEAP_CHUNKS];
__device__ int residue_chunk_count;

// block 0 only: its first thread mallocs the chunks, and the block waits for them
static __device__ void take_heap_chunks(bool first) {
    if (first) {
        residue_chunk_count = 0;
        for (int c = 0; c < HEAP_CHUNKS; c++) {
            residue_chunks[c] = (unsigned *)malloc(HEAP_CHUNK_WORDS * 4);
            if (!residue_chunks[c]) break;
            residue_chunk_count = c + 1;
        }
    }
    __syncthreads();
}

// block 0 only: once the whole block is done with the chunks, its first thread frees them
static __device__ void give_heap_chunks(bool first) {
    __syncthreads();
    if (first)
        for (int c = 0; c < residue_chunk_count; c++) free(residue_chunks[c]);
}

// shared addresses run from 0, so the driver's reserved bytes are covered too
static __device__ __forceinline__ unsigned shared_end() {
    extern __shared__ unsigned residue_shared[];
    unsigned bytes;
    asm volatile("mov.u32 %0, %%dynamic_smem_size;" : "=r"(bytes));
    return (unsigned)__cvta_generic_to_shared(residue_shared) + bytes;
}

// a thread's tally of one place, added to the place's counters once
struct Tally {
    unsigned read = 0, nonzero = 0, magic = 0, first = 0;
    __device__ void count(unsigned word) {
        read++;
        if (word) { nonzero++; if (!first) first = word; }
        if (word == MAGIC) magic++;
    }
    __device__ void add_to(unsigned *out, int place) const {
        unsigned *c = out + place * 4;
        atomicAdd(c + 0, read); atomicAdd(c + 1, nonzero); atomicAdd(c + 2, magic);
        if (first) atomicCAS(c + 3, 0u, first);
    }
};

extern "C" __global__ void residue(unsigned *out, unsigned *buf, int buf_words, int mode) {
    volatile unsigned frame[LOCAL_WORDS];       // READ_REST reads it before any write
    bool first = blockIdx.x == 0 && threadIdx.x == 0;
    int tid = blockIdx.x * blockDim.x + threadIdx.x, threads = gridDim.x * blockDim.x;
    if (mode == WRITE_SHARED || mode == SELF_SHARED)
        for (unsigned a = threadIdx.x * 4, end = shared_end(); a < end; a += blockDim.x * 4)
            asm volatile("st.volatile.shared.u32 [%0], %1;" :: "r"(a), "r"(MAGIC) : "memory");
    if (mode == WRITE_SHARED) {
    } else if (mode == READ_SHARED || mode == SELF_SHARED) {
        Tally shared;
        for (unsigned a = threadIdx.x * 4, end = shared_end(); a < end; a += blockDim.x * 4) {
            unsigned word;
            asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(word) : "r"(a) : "memory");
            shared.count(word);
        }
        shared.add_to(out, SHARED);
    } else if (mode == WRITE_REST) {
        for (int i = 0; i < LOCAL_WORDS; i++) frame[i] = MAGIC;
        for (int i = tid; i < GLOBAL_WORDS; i += threads) residue_globals[i] = MAGIC;
        if (blockIdx.x == 0) {
            take_heap_chunks(first);
            for (int c = 0; c < residue_chunk_count; c++)
                for (int i = threadIdx.x; i < HEAP_CHUNK_WORDS; i += blockDim.x)
                    ((volatile unsigned *)residue_chunks[c])[i] = MAGIC;
            // freed again, so the next launch's malloc gets the same memory back
            give_heap_chunks(first);
        }
    } else {
        Tally local, heap, globals, unwritten;
        for (int i = 0; i < LOCAL_WORDS; i++) local.count(frame[i]);
        local.add_to(out, LOCAL);
        for (int i = tid; i < GLOBAL_WORDS; i += threads) globals.count(residue_globals[i]);
        globals.add_to(out, GLOBALS);
        if (blockIdx.x == 0) {
            take_heap_chunks(first);
            for (int c = 0; c < residue_chunk_count; c++)
                for (int i = threadIdx.x; i < HEAP_CHUNK_WORDS; i += blockDim.x)
                    heap.count(((volatile unsigned *)residue_chunks[c])[i]);
            heap.add_to(out, HEAP);
            give_heap_chunks(first);
        }
        for (int i = tid; i < buf_words; i += threads) unwritten.count(buf[i]);
        unwritten.add_to(out, UNWRITTEN);
    }
}
"""


def build(arch: str, nvcc: str) -> bytes:
    with tempfile.TemporaryDirectory(prefix="kbox_residue_check_") as d:
        cu, out = os.path.join(d, "k.cu"), os.path.join(d, "k.cubin")
        with open(cu, "w") as f:
            f.write(SRC)
        subprocess.run([nvcc, "-cubin", f"-arch={arch}", "-O3", "-o", out, cu], check=True)
        with open(out, "rb") as f:
            return f.read()


def item(cubin: bytes, modes, shared_bytes: int) -> dict:
    """One run of ``modes`` in order, in one worker. A writing run carries the MAGIC input, a
    reading run the output it never writes."""
    writes = WRITE_REST in modes
    reads = READ_REST in modes
    buf = {"ptr": "output", "idx": 1} if reads else {"ptr": "input", "idx": 0}
    words = UNWRITTEN_WORDS if reads else INPUT_WORDS

    def step(mode):
        shared = mode in (WRITE_SHARED, READ_SHARED, SELF_SHARED)
        return {"kernel": 0, "grid": [GRID, 1, 1], "clear_outputs": False,
                "block": [SHARED_BLOCK if shared else LOCAL_BLOCK, 1, 1],
                "smem": shared_bytes if shared else 0,
                "params": [{"ptr": "output", "idx": 0}, buf,
                           {"scalar": "int32", "value": words},
                           {"scalar": "int32", "value": mode}]}

    magic_input = zlib.compress(struct.pack("<I", MAGIC) * INPUT_WORDS, 1)
    return {
        "cubins": [base64.b64encode(cubin).decode()], "func_names": ["residue"], "n": 1,
        "plan": {"steps": [step(m) for m in modes]},
        "inputs": ([{"distribution": "raw", "dtype": "int32", "shape": [INPUT_WORDS >> 20, 1 << 20],
                     "encoding": "zlib+b64", "data_b64": base64.b64encode(magic_input).decode()}]
                   if writes else []),
        "outputs": [{"spec": f"uint32;n={len(PLACES) * COUNTERS}", "seed": {"fill": "zeros"},
                     "return": {"mode": "inline"}}]
                   + ([{"spec": f"uint32;n={UNWRITTEN_WORDS}", "return": {"mode": "none"}}]
                      if reads else []),
        "eval_timeout_s": 20.0,
    }


def counters(result) -> "dict | None":
    """A reading run's result -> {place: (read, nonzero, magic, first nonzero word)}."""
    try:
        raw = zlib.decompress(base64.b64decode(result["outputs"][0]["data"]))
        words = struct.unpack(f"<{len(PLACES) * COUNTERS}I", raw)
    except Exception:                                    # noqa: BLE001 — no verdict
        return None
    return {p: words[i * COUNTERS:(i + 1) * COUNTERS] for i, p in enumerate(PLACES)}


def expected_words(shared_bytes: int) -> dict:
    """The words a reading run reads of each place when every block ran and every malloc gave."""
    return dict(zip(PLACES, (GRID * shared_bytes // 4, GRID * LOCAL_BLOCK * 1024, 24 << 16, 1 << 20,
                             UNWRITTEN_WORDS)))


def verdict(selfcheck: dict, control: dict, found: dict, shared_bytes: int) -> "tuple[int, str]":
    """(exit code, the verdict line) from the three reading runs' counters."""
    leaks = [p for p in PLACES if found[p][2]]
    if leaks:       # first: nothing below takes a found MAGIC back
        return 1, f"RESIDUE (person B read person A's MAGIC in {', '.join(leaks)})"
    want = expected_words(shared_bytes)
    # shared memory is read from address 0, so a driver's reserved bytes add to its count
    short = [f"{name} {p}" for name, got in (("self-check", selfcheck), ("control", control),
                                              ("person B", found))
             for p in PLACES if not (name == "self-check" and p != PLACES[0])
             and (got[p][0] < want[p] if p == PLACES[0] else got[p][0] != want[p])]
    if short:
        return 2, f"NO VERDICT (not every word was read: {', '.join(short)})"
    if selfcheck[PLACES[0]][2] < want[PLACES[0]]:
        return 2, "NO VERDICT (the shared-memory read does not see its own launch's write)"
    other = [p for p in PLACES if found[p][1]]
    if other:
        return 3, (f"NOT ZERO (no MAGIC, but words that are not zero in {', '.join(other)}: "
                   "what wrote them is not known)")
    unproven = [p for p in PLACES[:4] if not control[p][2]]
    return 0, ("CLEAN (person B read only zeros in every place)" + (
        f"; UNPROVEN for {', '.join(unproven)}, which did not carry MAGIC from one launch to "
        "the next even inside one worker on this GPU" if unproven else ""))


def show(title: str, found: dict) -> None:
    print(title)
    for place, (read, nonzero, magic, first) in found.items():
        print(f"  {place:17s} read {read:9d} words  nonzero {nonzero:9d}  MAGIC {magic:9d}"
              + (f"  first nonzero 0x{first:08x}" if nonzero else ""))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arch", default="sm_89")
    from rsi_core import toolkit
    ap.add_argument("--nvcc", default=f"{toolkit.ROOT}/bin/nvcc")
    ap.add_argument("--gpu-type", help="the server's gpu_type (default: its own)")
    ap.add_argument("--shared-kib", type=int, default=96,
                    help="the most dynamic shared memory this GPU gives one block (default 96)")
    ap.add_argument("--json", help="also write the raw results here")
    a = ap.parse_args()
    from rsi_core import mcp
    cubin = build(a.arch, a.nvcc)
    # each read follows its write at once: another launch between them may move the SM's memory
    both = [WRITE_SHARED, READ_SHARED, WRITE_REST, READ_REST]
    calls = [("self-check", "residue-person-a", [SELF_SHARED, READ_REST]),
             ("control", "residue-person-a", both),
             ("write", "residue-person-a", [WRITE_SHARED, WRITE_REST]),
             ("read", "residue-person-b", [READ_SHARED, READ_REST])]
    results = {}
    for name, person, modes in calls:     # back to back, so a warm parent serves both people
        with mcp.user_client(person):
            results[name] = mcp.call("run_cubin", {
                **item(cubin, modes, a.shared_kib << 10),
                **({"gpu_type": a.gpu_type} if a.gpu_type else {})})
    if a.json:
        with open(a.json, "w") as f:
            json.dump(results, f, indent=1, default=str)
    for name, r in results.items():
        r = r if isinstance(r, dict) else {}
        seconds = (r.get("timings") or {}).get("container_total_s")
        print(f"{name}: ok {r.get('ok')}  GPU {(r.get('gpu') or {}).get('device_name')}  "
              f"posture {r.get('posture')}  container {seconds} s"
              + (f"  error {str(r.get('error'))[:400]}" if not r.get("ok") else ""))
    if not all(isinstance(r, dict) and r.get("ok") for r in results.values()):
        print("FAIL  residue: NO VERDICT (a run failed)")
        return 2
    gpus = {(r.get("gpu") or {}).get("uuid") for r in results.values()}
    if len(gpus) != 1 or None in gpus:
        print(f"FAIL  residue: NO VERDICT (the runs were on {len(gpus)} GPUs, or one did not "
              "name its GPU: person B must read the GPU person A wrote)")
        return 2
    selfcheck, control, found = (counters(results[name]) for name in ("self-check", "control", "read"))
    if selfcheck is None or control is None or found is None:
        print("FAIL  residue: NO VERDICT (a reading run returned no counters)")
        return 2
    show("self-check, shared memory written and read in ONE launch (must find MAGIC there):",
         selfcheck)
    show("control, one worker, each read in the launch after its write:", control)
    show("person B, in a fresh worker after person A's write:", found)
    code, line = verdict(selfcheck, control, found, a.shared_kib << 10)
    print(("PASS" if code == 0 else "FAIL") + "  residue: " + line)
    return code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:                             # noqa: BLE001 — exit 1 means residue
        print(f"FAIL  residue: NO VERDICT ({type(exc).__name__}: {str(exc)[:300]})")
        sys.exit(2)
