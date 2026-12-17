#!/usr/bin/env python3
"""Dump a real scheduled kernel from a chunk pool to the sm-model `Program` JSON:
NVIDIA's own control word (bits 41-61 of `his`), the pipe, a result latency
and the operand read/write/reuse sets per instruction.

  python3 tools/stall/dump_schedule.py POOL.pkl [--index I | --name N] \
      [--pipes viewer/pipes.json] > prog.json
  # then:  cargo run -p sm-model -- prog.json -o trace.json

Fallback latencies are rough guesses; the sm-model Config is where they are tuned.
"""
import argparse
import gzip
import json
import os
import pickle
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import artifact_io  # noqa: E402
import sass_rw  # noqa: E402
from analyze_deps import classify_cached, load_pipes, pipe_of, DEFAULT_PIPES  # noqa: E402
from rsi_core import paths as rsi_paths, plain_pickle  # noqa: E402

# control-word bit offsets inside `his`
STALL, YIELD, WRTDB, READB, WATDB, REUSE = 41, 45, 46, 49, 52, 58

# per-pipe result latency, used only when the mined raw_prod value is absent
PIPE_LATENCY = {
    "pipe_fma": 4, "pipe_fmaheavy": 4, "pipe_alu": 4, "pipe_uniform": 2,
    "pipe_fp64": 8, "pipe_tensor": 16, "pipe_xu": 8, "pipe_tex": 200,
    "pipe_lsu": 300, "pipe_adu": 2, "pipe_cbu": 2, "pipe_misc": 4,
}

# tables are keyed by the canonical sm_NNNa form (as predict_stall.ARCH_ALIAS)
ARCH_ALIAS = {"sm_100": "sm_100a", "sm_103": "sm_103a",
              "sm_120": "sm_120a", "sm_90": "sm_90a"}


def result_latency(sig, pipe, raw_prod):
    """Issue-to-result latency: the mined raw_prod value for ``sig`` (raw, no
    conservative +1) when present, else the per-pipe guess."""
    v = raw_prod.get(sig)
    if v is None:
        # current tables key register producers "SIG|R"; older ones bare
        v = raw_prod.get(f"{sig}|R")
    if v is not None:
        return int(v)
    return PIPE_LATENCY.get(pipe, 4)


def _ctrl(h, lo, mask):
    return (h >> lo) & mask


def reuse_regs(text, reuse_bits, has_reg_dest):
    """The source registers the 4 reuse bits cache (slot i = i-th register
    source; ops[0] is the destination only when one is written). The count is
    exact, the mapping best-effort."""
    if not reuse_bits:
        return []
    try:
        _g, _o, _r, _m, ops = sass_rw.parse_inst(text)
    except Exception:
        return []
    src_ops = ops[1:] if has_reg_dest else ops
    srcs = []
    for op in src_ops:
        t = op.lstrip("!-~|[")
        if t[:1] == "R" and t[1:2].isdigit():
            srcs.append("R" + t[1:].split(".", 1)[0].rstrip("]").split("+")[0])
        elif t.startswith("UR"):
            srcs.append(t.split(".", 1)[0].rstrip("]"))
    out = []
    for i in range(4):
        if (reuse_bits >> i) & 1 and i < len(srcs):
            out.append(srcs[i])
    return out


# direct branches whose absolute target the engine follows; BRX/JMX are
# indirect and CALL/RET/EXIT are handled separately
_BRANCH_ROOTS = {"BRA", "JMP"}


def branch_target_idx(text, root, addr_to_idx):
    """A direct branch's target instruction index, or None."""
    if root not in _BRANCH_ROOTS:
        return None
    m = re.search(r"0x[0-9a-fA-F]+", text)
    if not m:
        return None
    return addr_to_idx.get(int(m.group(0), 16))


def reason_summary(row):
    """One-line 'why' of a want_reasons row: binding notes and the counterfactual."""
    binding = set(row.get("binding") or ())
    bv = row.get("binding_value", row.get("stall"))
    notes = []
    for c in row.get("constraints", []):
        if c.get("layer") in binding and c.get("value") == bv:
            notes.append(c.get("note") or c.get("label") or c.get("layer"))
    s = "; ".join(dict.fromkeys(notes)) or ", ".join(binding) or "convention"
    cf = row.get("relax_all_binding_to")
    if cf is not None and bv is not None and cf < bv:
        s += " (relax binding -> %d)" % cf
    return s


def dump_kernel(k, short_pipe, raw_prod, reasons=None):
    insts = []
    addrs = k.get("addrs") or []
    addr_to_idx = {a: i for i, a in enumerate(addrs)}
    for i, text in enumerate(k["texts"]):
        h = k["his"][i]
        reads, writes, sig, root, _bar = classify_cached(text)
        pipe = pipe_of(root)
        reuse_bits = _ctrl(h, REUSE, 0xF)
        pipe_short = short_pipe(pipe)
        inst = {
            "text": text.strip(),
            "root": root,
            "pipe": pipe_short,
            "latency": result_latency(sig, pipe, raw_prod),
            "throughput": 1,  # fixed pipes derive from Config
            "stall": _ctrl(h, STALL, 0xF),
            "yield_bit": _ctrl(h, YIELD, 0x1),
            "reads": list(reads),
            "writes": list(writes),
            "reuse": reuse_regs(text, reuse_bits, bool(writes)),
            "wrtdb": _ctrl(h, WRTDB, 0x7),
            "readb": _ctrl(h, READB, 0x7),
            "watdb": _ctrl(h, WATDB, 0x3F),
        }
        tgt = branch_target_idx(text, root, addr_to_idx)
        if tgt is not None:
            inst["branch_target"] = tgt
            if not text.lstrip().startswith("@"):
                inst["branch_uncond"] = True
        if reasons is not None and i in reasons:
            inst["reason"] = reasons[i]
        insts.append(inst)
    return {"arch": k.get("arch", "?"), "name": k.get("name", "?"), "insts": insts}


def load_pool(path):
    if path.endswith(".gz"):
        with gzip.open(path, "rb") as stream:
            return plain_pickle.loads(stream.read())
    return artifact_io.load_pickle(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pool", help="chunk-pool .pkl(.gz|.zst) of decoded kernels")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--pipes", default=DEFAULT_PIPES)
    ap.add_argument("--tables",
                    default=os.path.join(
                        rsi_paths.sched_data_dir(),
                        os.environ.get("SASS_SCHED_TABLES",
                                       "tables_v10.json")),
                    help="mined stall tables for grounded per-inst result latency")
    ap.add_argument("--reasons", action="store_true",
                    help="attach the Phase-1 stall-reason 'why' per instruction "
                         "(runs the predictor; surfaces in the perf-model tooltips)")
    args = ap.parse_args()

    load_pipes(args.pipes)
    # the crate keys pipes by short name ("fma"); unknown ("?") -> "misc"
    short = lambda p: (p[len("pipe_"):] if p.startswith("pipe_")
                       else "misc" if p in ("?", "") else p)

    pool = load_pool(args.pool)
    if args.name is not None:
        ks = [k for k in pool if k.get("name") == args.name]
        if not ks:
            sys.exit("no kernel named %r in %s" % (args.name, args.pool))
        k = ks[0]
    else:
        k = pool[args.index]
    arch = k.get("arch", "?")
    raw_prod = {}
    try:
        tbl = json.load(open(args.tables))
        rp = tbl.get("raw_prod", {})
        raw_prod = rp.get(arch) or rp.get(ARCH_ALIAS.get(arch, arch), {})
    except (OSError, ValueError) as e:
        sys.stderr.write("warning: no raw_prod (%s); using per-pipe latency\n" % e)
    # optional: the predictor's reason ledger
    reasons = None
    if args.reasons:
        from sass_sched import api
        ks = api.Scheduler(arch, python=True).schedule_kernel(k["texts"], k["his"],
                                                              want_reasons=True)
        reasons = {r["i"]: reason_summary(r)
                   for r in ks.reasons.to_json(k["texts"], ks.stalls)}
    json.dump(dump_kernel(k, short, raw_prod, reasons), sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
