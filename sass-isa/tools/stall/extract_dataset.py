"""Read kernels from a cubin, and build a chunk pool from a folder of cubins.

parse_cubin reads one cubin through cuobjdump. Run as a script, this file builds the
chunk pool that the evaluation harness and the audits read (kernel_predict.py,
under_forensics.py, slack_under.py, regflow --pool): a folder of chunk_NNNNN.pkl files,
each a list of kernel dicts {arch, name, addrs, texts, los, his, ptxas} of about
--chunk-inst instructions. See sass-isa/docs/stall-tools.md.

  python3 extract_dataset.py --root DIR_OF_CUBINS --out POOL_DIR [--workers 8]
"""

import argparse

import os

import re

import shutil

import subprocess

import sys

from multiprocessing import Pool

from rsi_core import toolkit  # noqa: E402

CUOBJDUMP = os.environ.get("CUOBJDUMP") or toolkit.cuda_tool("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"

FUNC_RE = re.compile(r"^\s*Function : (\S+)")

ARCH_RE = re.compile(r"^\s*code for (\S+)")

INST_RE = re.compile(r"/\*([0-9a-f]+)\*/\s+(.*?)\s*;\s*/\* (0x[0-9a-f]{16}) \*/")

HI_RE = re.compile(r"^\s*/\* (0x[0-9a-f]{16}) \*/\s*$")

PTXAS_VER_RE = re.compile(rb"V(\d+\.\d+\.\d+)")

def cubin_toolkit_version(path):
    """The ptxas version embedded in the cubin ELF, e.g. '13.3.33'; None if absent."""
    try:
        with open(path, "rb") as f:
            head = f.read(500_000)
        m = PTXAS_VER_RE.search(head)
        return m.group(1).decode() if m else None
    except OSError:
        return None

def parse_cubin(path):
    """(path, kernels, err): per kernel, arch, name, addrs, texts, los, his and
    'ptxas', in instruction order."""
    refused = toolkit.epoch_refusal(shutil.which(CUOBJDUMP) or CUOBJDUMP, "cuobjdump")
    if refused:
        return (path, [], refused)
    try:
        proc = subprocess.run(
            [CUOBJDUMP, "-sass", path], capture_output=True, text=True, timeout=900
        )
    except subprocess.TimeoutExpired:
        return (path, [], "timeout")
    if proc.returncode != 0:
        return (path, [], (proc.stderr or "cuobjdump failed")[:300])

    kernels = []
    arch = None
    cur = None
    pending = None  # (addr, text, lo) awaiting its high word

    def flush_pending():
        nonlocal pending
        if pending is not None:
            # the high word never arrived: drop the instruction
            pending = None

    for line in proc.stdout.splitlines():
        if pending is not None:
            m = HI_RE.match(line)
            if m:
                addr, text, lo = pending
                pending = None
                if cur is not None:
                    cur["addrs"].append(addr)
                    cur["texts"].append(text)
                    cur["los"].append(lo)
                    cur["his"].append(int(m.group(1), 16))
                continue
            flush_pending()
        m = INST_RE.search(line)
        if m:
            pending = (int(m.group(1), 16), m.group(2).strip(), int(m.group(3), 16))
            continue
        m = FUNC_RE.match(line)
        if m:
            flush_pending()
            cur = {
                "arch": arch,
                "name": m.group(1),
                "addrs": [],
                "texts": [],
                "los": [],
                "his": [],
            }
            kernels.append(cur)
            continue
        m = ARCH_RE.match(line)
        if m:
            arch = m.group(1)

    kernels = [k for k in kernels if k["addrs"]]
    ver = cubin_toolkit_version(path)
    for k in kernels:
        k["ptxas"] = ver
    return (path, kernels, None)


def main():
    ap = argparse.ArgumentParser(description="Build a chunk pool from a folder of cubins.")
    ap.add_argument("--root", default=None, help="folder searched for *.cubin")
    ap.add_argument("--file-list", default=None, help="newline-separated cubin paths (overrides --root)")
    ap.add_argument("--out", required=True, help="the pool folder to write chunk_NNNNN.pkl into")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--chunk-inst", type=int, default=250_000, help="instructions per chunk")
    ap.add_argument("--limit", type=int, default=0, help="cap the number of cubins (debug)")
    args = ap.parse_args()
    import artifact_io

    if args.file_list:
        with open(args.file_list) as f:
            paths = [ln.strip() for ln in f if ln.strip()]
    elif args.root:
        paths = sorted(os.path.join(d, fn) for d, _dirs, files in os.walk(args.root)
                       for fn in files if fn.endswith(".cubin"))
    else:
        ap.error("give --root or --file-list")
    if args.limit:
        paths = paths[:args.limit]
    os.makedirs(args.out, exist_ok=True)
    if artifact_io.paths(args.out, ".pkl"):
        sys.exit(f"{args.out} already holds chunks: write a new pool into an empty folder")
    print(f"{len(paths)} cubins", flush=True)
    errs = []
    chunk, n_chunk, n_inst, n_kernels, buf_inst = [], 0, 0, 0, 0

    def flush():
        nonlocal chunk, n_chunk, buf_inst
        if chunk:
            artifact_io.dump_pickle_atomic(chunk, os.path.join(args.out, f"chunk_{n_chunk:05d}.pkl"))
            n_chunk += 1
        chunk, buf_inst = [], 0

    # imap, not imap_unordered, so the same cubins always make the same chunks
    with Pool(args.workers) as pool:
        for i, (path, kernels, err) in enumerate(pool.imap(parse_cubin, paths, chunksize=4)):
            if err:
                errs.append((path, err))
                continue
            for k in kernels:
                chunk.append(k)
                buf_inst += len(k["addrs"])
                n_inst += len(k["addrs"])
                n_kernels += 1
                if buf_inst >= args.chunk_inst:
                    flush()
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(paths)} cubins, {n_inst / 1e6:.2f}M instructions", flush=True)
    flush()
    print(f"wrote {args.out}: {n_chunk} chunks, {n_kernels} kernels, {n_inst / 1e6:.2f}M instructions, "
          f"{len(errs)} errors", flush=True)
    for p, e in errs[:10]:
        print(f"  ERR {p}: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
