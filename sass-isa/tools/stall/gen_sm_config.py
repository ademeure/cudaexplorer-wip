#!/usr/bin/env python3
"""Generate per-arch sm-model machine configs grounded in the stall corpus.

Issue throughput (`issue_interval`) is the `pipe_interval` of the
scheduler's timing tables; busy spans stay lane-derived in the crate default except
FP64 (64) and scalar uniform (1); everything else starts from the crate's
`Config::default()` guess.

  python3 tools/stall/gen_sm_config.py [--tables TABLES.json]
  -> regen-rs/crates/sm-model/configs/<arch>.json  for every supported arch
"""
import argparse
import json
import os
import subprocess
import sys

ARCHES = ["sm_75", "sm_89", "sm_90a", "sm_100a", "sm_103a", "sm_120a"]
# one FP64 warp-instruction per 64 cy here, which pipe_interval does not carry
FP64_THROTTLE_ARCHES = {"sm_103a", "sm_120a"}
FP64_THROTTLE_CY = 64

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(HERE))  # tools/ holds the rsi_core link, so a run with no venv finds it
CRATE = os.path.normpath(os.path.join(HERE, "..", "..", "regen-rs"))
CFG_DIR = os.path.join(CRATE, "crates", "sm-model", "configs")

# Per-arch memory values: round, slightly conservative placeholders anchored
# on sm_100a (L2 350, DRAM 500-900); published microbench numbers are not
# representative. l1/l2/dram in cycles, dram_bw in bytes/cy/SM, lsu in
# threads/cy. sm_103a/sm_120a differ from sm_100a: never assume parity.
MEM = {  # l1   l2    dram(min,max)  dram_bw  lsu_thr
    "sm_75":  dict(l1=32, l2=150, dram=(300, 550), bw=6.0,  lsu=8),
    "sm_89":  dict(l1=40, l2=250, dram=(400, 700), bw=8.0,  lsu=16),
    "sm_90a": dict(l1=35, l2=300, dram=(450, 750), bw=12.0, lsu=16),
    "sm_100a": dict(l1=35, l2=350, dram=(500, 900), bw=29.0, lsu=32),
    "sm_103a": dict(l1=35, l2=300, dram=(450, 800), bw=14.0, lsu=16),
    "sm_120a": dict(l1=35, l2=300, dram=(450, 800), bw=14.0, lsu=16),
}

# Silicon-measured overrides, sm_120a only (the one part measured), applied
# last: the XU unit is 8 cy/op with 18 cy latency, not the mined 1 and 4;
# memory L1 38 / L2 348 / DRAM 508-907, MIO depth 24. FP64 stays 64 although
# silicon measured 49 and 55.
SILICON = {
    "sm_120a": dict(
        pipes={"xu": dict(issue_interval=8, result_latency=18)},
        mem=dict(l1=38, l2=348, dram=(508, 907), shared=34),
        mio_queue_depth=24,
    ),
}


def default_config():
    """The crate's default Config (the guess baseline)."""
    out = subprocess.check_output(
        ["cargo", "run", "--profile", "fast", "-q", "-p", "sm-model",
         "--", "--dump-config"], cwd=CRATE)
    return json.loads(out)


def main():
    ap = argparse.ArgumentParser()
    from rsi_core import paths as rsi_paths
    ap.add_argument("--tables",
                    default=os.path.join(rsi_paths.sched_data_dir(), "tables_v10.json"))
    args = ap.parse_args()

    tables = json.load(open(args.tables))
    pipe_interval = tables["pipe_interval"]  # arch -> {pipe_X: cy}
    base = default_config()
    os.makedirs(CFG_DIR, exist_ok=True)

    for arch in ARCHES:
        cfg = json.loads(json.dumps(base))  # deep copy
        cfg["arch"] = arch
        pi = pipe_interval.get(arch, {})
        grounded = 0
        for name, pc in cfg["pipes"].items():
            if name == "fp64" and arch in FP64_THROTTLE_ARCHES:
                # ~2 FP64 cores/SM: a real 64-cy busy span, so set occupancy and interval
                pc["op_cycles"] = FP64_THROTTLE_CY
                pc["issue_interval"] = FP64_THROTTLE_CY
                grounded += 1
                continue
            v = pi.get("pipe_" + name)
            if v is not None:
                # the mined interval is issue throughput, not the busy span, and
                # can be below it when an op routes over two pipes (FFMA)
                pc["issue_interval"] = int(v)
                grounded += 1
        # two 32-wide RF banks per scheduler; write conflicts are not modelled
        cfg["rf"]["banks"] = 2
        # memory: per-arch public-microarch research
        m = MEM.get(arch)
        if m:
            mem = cfg["mem"]
            mem["l1_latency"], mem["l2_latency"] = m["l1"], m["l2"]
            mem["dram_latency"] = list(m["dram"])
            mem["dram_bw_bytes_per_cy"] = m["bw"]
            mem["lsu_drain_per_cy"] = 1  # NVIDIA-confirmed
            mem["lsu_throughput"] = float(m["lsu"])
        sil = SILICON.get(arch)
        silg = 0
        if sil:
            for pname, ov in sil.get("pipes", {}).items():
                pc = cfg["pipes"].get(pname)
                if pc is not None:
                    pc.update(ov)  # issue_interval / result_latency
                    silg += 1
            mem = cfg["mem"]
            sm = sil.get("mem", {})
            if "l1" in sm:     mem["l1_latency"] = sm["l1"]
            if "l2" in sm:     mem["l2_latency"] = sm["l2"]
            if "dram" in sm:   mem["dram_latency"] = list(sm["dram"])
            if "shared" in sm: mem["shared_latency"] = sm["shared"]
            if "mio_queue_depth" in sil:
                mem["mio_queue_depth"] = sil["mio_queue_depth"]
        path = os.path.join(CFG_DIR, arch + ".json")
        with open(path, "w") as f:
            json.dump(cfg, f, indent=2)
            f.write("\n")
        sys.stderr.write("wrote %s  (%d/%d pipes grounded from stall data%s)\n"
                         % (os.path.relpath(path, CRATE), grounded,
                            len(cfg["pipes"]),
                            "; +silicon" if silg else ""))


if __name__ == "__main__":
    main()
