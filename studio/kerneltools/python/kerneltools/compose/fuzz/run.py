"""The CPU half of the composer's fuzzer: build each case with nvcc, compose it, and sort what happened.

A compose either writes a verified cubin (``composed``) or refuses by name (``refused``). Anything else is a
finding: a traceback (``crash``), a compose past ``COMPOSE_S`` (``timeout``), or one the 2 GiB memory cap killed
(``cap``). A case nvcc cannot build, or builds only past ``TOOL_S``, is ``invalid``: the generator's bug, never the
composer's. Each case's directory keeps its result line (``result.json``), and the GPU half (gpu.py) then runs every
composed case beside its reference through KernelBox.

    python -m kerneltools.compose.fuzz round OUT SEED_LO SEED_HI   build and compose seeds [LO, HI): OUT/results.jsonl
    python -m kerneltools.compose.fuzz case OUT SEED [--choices F]  one case, from its seed or its (shrunk) choices
    python -m kerneltools.compose.fuzz shrink OUT CASE_DIR          shrink a static finding to its smallest case
    python -m kerneltools.compose.fuzz report ROUND_DIR...          each round's outcomes, new findings and times

Run each one as one of the lane's heavy jobs (it builds with nvcc and composes, one compose at a time).
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import contextlib
import copy
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time

from kerneltools.compose.fuzz import gen
from rsi_core import paths, toolkit

NVCC = toolkit.cuda_tool("nvcc", "NVCC")      # the pinned toolkit's (or $NVCC), None on a box without one
NVCC_FLAGS = ["-arch=sm_100a", "-cubin", "-O3", "-lineinfo", "-std=c++17"]
NVCC_JOBS = 3                     # nvcc runs at once (about 300 MB each); composes run one at a time
COMPOSE_S = 300
TOOL_S = 600                      # an nvcc or nvlink past this makes its case invalid
#: runs its arguments as the OOM killer's first choice, so a child over the memory cap dies, not this driver (a shell
#: rather than a preexec_fn, which is not safe beside build's threads)
FIRST_TO_KILL = ["sh", "-c", '{ echo 1000 > /proc/self/oom_score_adj; } 2> /dev/null; exec "$@"', "sh"]
REFUSED = "sass-compose: refused: "


def write_case(choices: dict, d: str) -> dict:
    """Render ``choices`` into directory ``d``; the rendered files."""
    os.makedirs(d, exist_ok=True)
    files = gen.render(choices)
    for name, data in files.items():
        with open(os.path.join(d, name), "wb" if isinstance(data, bytes) else "w") as f:
            f.write(data)
    return files


def build(d: str, files: dict) -> dict:
    """nvcc each translation unit of ``files`` (the case's rendered files, written in ``d``: only these, so a stale
    unit of a reused directory never joins the link), and link with nvlink the reference's relocatable ones
    (``ref_*.cu``, at most 128 registers, as its 512-thread kernel launches) and each template unit's twin, the same
    unit built as the reference's units are and linked alone, which gpu.py runs beside the unit's own cubin when a
    case differs; ``{"ok", "seconds", "error"}``."""
    if NVCC is None:
        raise RuntimeError("no nvcc: rsi_core.toolkit.cuda_tool found none (set NVCC to one)")
    rdc = ["-rdc=true", "-maxrregcount=128"]
    twins = json.loads(files["launch.json"])["templates"]
    # (source, cubin, flags), then (linked cubin, its inputs)
    compiles = [(cu, cu[:-3] + ".cubin", rdc if cu.startswith("ref_") else []) for cu in sorted(files)
                if cu.endswith(".cu")]
    compiles += [(t["unit"], t["twin"][:-6] + ".rdc.cubin", rdc) for t in twins]
    links = [("ref.cubin", [cubin for cu, cubin, _ in compiles if cu.startswith("ref_")])]
    links += [(t["twin"], [t["twin"][:-6] + ".rdc.cubin"]) for t in twins]
    nvlink = os.path.join(os.path.dirname(NVCC), "nvlink")
    t0 = time.monotonic()

    def tool(what, argv):
        with tempfile.TemporaryFile("w+") as err:
            rc, _, timed_out = run_capped(argv, d, TOOL_S, subprocess.DEVNULL, err)
            err.seek(0)
            return what, rc, f"no result after {TOOL_S} s" if timed_out else err.read()[-2000:]

    def compile_one(job):
        cu, cubin, flags = job
        return tool(cubin, [NVCC, *NVCC_FLAGS, *flags, "-o", cubin, cu])

    def link_one(job):
        cubin, inputs = job
        return tool(cubin, [nvlink, "-arch=sm_100a", "-o", cubin, *inputs])
    with cf.ThreadPoolExecutor(NVCC_JOBS) as pool:
        bad = [(what, err) for what, rc, err in pool.map(compile_one, compiles) if rc]
        if not bad:
            bad = [(what, err) for what, rc, err in pool.map(link_one, links) if rc]
    return {"ok": not bad, "seconds": round(time.monotonic() - t0, 1),
            "error": "; ".join(f"{what}: {err.strip()}" for what, err in bad)[-3000:]}


def run_capped(argv: list[str], cwd: str, limit: float, stdout, stderr) -> tuple[int, object, bool]:
    """Run ``argv`` in its own process group, the OOM killer's first choice, and kill the whole group past
    ``limit`` seconds, so a compose or an nvcc past its time takes its children (nvdisasm, ptxas) with it;
    ``(exit code, rusage, timed out)``."""
    proc = subprocess.Popen(FIRST_TO_KILL + argv, cwd=cwd, stdout=stdout, stderr=stderr, start_new_session=True)
    t0, timed_out = time.monotonic(), False
    while True:
        pid, status, usage = os.wait4(proc.pid, os.WNOHANG)
        if pid:
            proc.returncode = os.waitstatus_to_exitcode(status)
            return proc.returncode, usage, timed_out
        if not timed_out and time.monotonic() - t0 > limit:
            timed_out = True
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
        time.sleep(0.05)


def _cgroup_memory() -> str | None:
    """The file that holds this process's cgroup's memory in use, or None outside cgroup v2."""
    try:
        path = open("/proc/self/cgroup").read().strip().split("::", 1)[1]
    except (OSError, IndexError):
        return None
    f = f"/sys/fs/cgroup{path}/memory.current"
    return f if os.path.exists(f) else None


def compose(d: str) -> dict:
    """``python -m kerneltools.compose build`` on the case in ``d``, with its outcome, time and peak memory: the
    largest of its processes (``maxrss_mb``) and the cgroup's growth over the compose (``peak_mb``), which counts
    its decoder server and nvdisasm too."""
    mem = _cgroup_memory()
    read = (lambda: int(open(mem).read())) if mem else (lambda: 0)   # noqa: E731
    base, peak, done = read(), [0], threading.Event()

    def sample():
        while not done.wait(0.05):
            peak[0] = max(peak[0], read())
    for stale in ("composed.cubin", "composed.cubin.manifest.json"):   # clean any pre-existing outputs before a fuzz case
        with contextlib.suppress(FileNotFoundError):
            os.remove(os.path.join(d, stale))
    watcher = threading.Thread(target=sample, daemon=True)
    watcher.start()
    t0 = time.monotonic()
    with open(os.path.join(d, "compose.out"), "w+") as out, open(os.path.join(d, "compose.err"), "w+") as err:
        argv = [sys.executable, "-m", "kerneltools.compose", "build", "spec.json", "composed.cubin"]
        rc, usage, timed_out = run_capped(argv, d, COMPOSE_S, out, err)
        seconds = round(time.monotonic() - t0, 2)
        done.set()
        watcher.join()
        out.seek(0)
        err.seek(0)
        stdout, stderr = out.read(), err.read()
    got = {"seconds": seconds, "peak_mb": round(max(0, peak[0] - base) / 2**20),
           "maxrss_mb": round(usage.ru_maxrss / 1024), "rc": rc}
    got.update(classify(rc, stdout, stderr, timed_out))
    return got


def classify(rc: int, out: str, err: str, timed_out: bool) -> dict:
    """The compose's outcome, its message and the signature that tells one finding from another."""
    if timed_out:
        return {"outcome": "timeout", "sig": "timeout", "msg": f"no result after {COMPOSE_S} s"}
    if rc == 0 and "sass-compose@1 " in out:
        report = json.loads(out.split("sass-compose@1 ", 1)[1].splitlines()[0])
        return {"outcome": "composed", "sig": "composed", "msg": "", "report": report}
    if rc == 2 and REFUSED in err:
        msg = err.split(REFUSED, 1)[1].strip()
        return {"outcome": "refused", "sig": "refused: " + refusal_class(msg), "msg": msg}
    if rc in (-9, 137):
        return {"outcome": "cap", "sig": "cap", "msg": "killed by SIGKILL (the 2 GiB memory cap)"}
    tail = err.strip().splitlines()
    frames = re.findall(r'File "([^"]+)", line (\d+), in (\S+)', err)
    where = f"{os.path.basename(frames[-1][0])}:{frames[-1][2]}" if frames else "?"
    last = tail[-1] if tail else f"exit status {rc}"
    return {"outcome": "crash", "sig": f"crash: {last.split(':')[0]} at {where}", "msg": "\n".join(tail[-12:])}


def refusal_class(msg: str) -> str:
    """A refusal's words without its particulars (offsets, registers, names, quoted rows), so that two cases
    refused for the same reason count once."""
    s = re.sub(r"'[^']*'|\"[^\"]*\"", "'…'", msg)
    s = re.sub(r"/\S+", "<path>", s)
    s = re.sub(r"\b(_Z\w+|fz_\w+|u\d+|R\d+|UR\d+|P\d|S\d+|0x[0-9a-f]+|\d+)\b", "#", s)   # _Z: a helper's mangled name
    return re.sub(r"\s+", " ", s)[:300]


def case(choices: dict, d: str, compose_it: bool = True) -> dict:
    """Render, build and compose one case; its result line, also kept in ``d/result.json`` (gpu.py runs only a
    case whose line says it composed). A case built before from the same files (``built.json``) is not built again."""
    marker, result = os.path.join(d, "built.json"), os.path.join(d, "result.json")
    with contextlib.suppress(FileNotFoundError):
        os.remove(result)
    files = digest(gen.render(choices))
    try:
        b = json.load(open(marker))
        if b["files"] != files:
            raise ValueError("other files")
    except (OSError, ValueError, KeyError):
        b = {**build(d, write_case(choices, d)), "files": files}
        with open(marker, "w") as f:
            json.dump(b, f)
    row = {"seed": choices["seed"], "gen": gen.VERSION, "dir": d, "nvcc_s": b["seconds"],
           "comps": len(choices["comps"]), "feats": summary(choices)}
    if not b["ok"]:
        row.update(outcome="invalid", sig="nvcc", msg=b["error"])
    elif not compose_it:
        row.update(outcome="built", sig="built", msg="")
    else:
        row.update(compose(d))
    with open(result, "w") as f:
        json.dump(row, f)
    return row


def digest(files: dict) -> str:
    """The sha256 of a case's rendered files: the same digest is the same case, whatever gen.py's version."""
    return hashlib.sha256(json.dumps({k: v if isinstance(v, str) else v.hex() for k, v in files.items()},
                                     sort_keys=True).encode()).hexdigest()


def summary(choices: dict) -> dict:
    """How often each feature occurs in the case."""
    n = {}

    def walk(fs):
        for f in fs:
            n[f["f"]] = n.get(f["f"], 0) + 1
            walk(f.get("kids", []))
            walk(f.get("else", []))
    for c in choices["comps"]:
        walk(c["feats"])
    return n


# -- shrinking ----------------------------------------------------------------------------------------------------

def prune(c: dict) -> dict:
    """``c`` without the components no program calls (nor a called component calls), renumbered."""
    used = {*c["main"]["table"].values(), *(x for x in (c["main"]["others"], c["main"]["init"]) if x is not None),
            *((c["wg3"]["table"].values()) if c["wg3"] else ()),
            *((c["wg3"]["others"],) if c["wg3"] and c["wg3"]["others"] is not None else ())}
    by_name = {comp["name"]: i for i, comp in enumerate(c["comps"])}
    used = sorted(used | {by_name[c["comps"][i]["ccall"]] for i in used if c["comps"][i].get("ccall")})
    new = {old: k for k, old in enumerate(used)}
    out = copy.deepcopy(c)
    out["comps"] = [dict(c["comps"][old], name=f"fz_c{new[old]}") for old in used]
    for comp in out["comps"]:
        if comp.get("ccall"):
            comp["ccall"] = f"fz_c{new[by_name[comp['ccall']]]}"
    out["main"]["table"] = {s: new[i] for s, i in c["main"]["table"].items()}
    for side, key in (("main", "others"), ("main", "init"), ("wg3", "others")):
        if out[side] and out[side][key] is not None:
            out[side][key] = new[c[side][key]]
    if out["wg3"]:
        out["wg3"]["table"] = {s: new[i] for s, i in c["wg3"]["table"].items()}
    out["units"] = [dict(u, comps=[new[i] for i in u["comps"] if i in new]) for u in c["units"]]
    out["units"] = [u for u in out["units"] if u["comps"]]
    return out


def _tables(c):
    yield c["main"]["table"]
    if c["wg3"]:
        yield c["wg3"]["table"]


def reductions(c: dict):
    """Each case one step smaller than ``c``, the biggest steps first. A step that leaves ``c`` as it was (a unit
    split that keeps every unit whole) is left out, or the shrinker would take it again and again."""
    return (x for x in _steps(c) if x != c)


def _steps(c: dict):
    def edited(fn):
        x = copy.deepcopy(c)
        fn(x)
        return prune(x)
    if c["wg3"]:
        yield edited(lambda x: x.update(wg3=None, wrecords=[]))
    for side, key in (("main", "others"), ("main", "init")):
        if c[side][key] is not None:
            yield edited(lambda x, side=side, key=key: x[side].__setitem__(key, None))
    if c["wg3"] and c["wg3"]["others"] is not None:
        yield edited(lambda x: x["wg3"].__setitem__("others", None))
    if c["ctas"] > 1:
        yield edited(lambda x: x.update(ctas=1, records=x["records"][:1], wrecords=x["wrecords"][:1]))
    for cta, rows in enumerate(c["records"]):
        for k in range(len(rows)):
            if len(rows) > 1:
                def drop(x, cta=cta, k=k):
                    del x["records"][cta][k]
                    for r in x["records"][cta]:
                        r["chain"] = -1 if r["chain"] == k else r["chain"] - (r["chain"] > k)
                yield edited(drop)
    for t, table in enumerate(_tables(c)):
        for sel in list(table) if len(table) > 1 else []:
            yield edited(lambda x, t=t, sel=sel: list(_tables(x))[t].pop(sel))
    if len(c["units"]) < len(c["comps"]):
        def split(x):            # one component a unit, but a unit whose component calls another stays whole
            units = []
            for u in x["units"]:
                if any(x["comps"][i].get("ccall") for i in u["comps"]):
                    units.append(u)
                else:
                    units += [{"comps": [i], "form": u["form"]} for i in u["comps"]]
            x["units"] = units
        yield edited(split)
    for i, comp in enumerate(c["comps"]):
        if comp.get("ccall") or comp.get("breaker"):
            yield edited(lambda x, i=i: (x["comps"][i].pop("ccall", None), x["comps"][i].pop("breaker", None)))
        for path in _feature_paths(comp["feats"]):
            yield edited(lambda x, i=i, path=path: _drop_feature(x["comps"][i]["feats"], path))
        if comp["nu"] > 3 or comp["nf"] > 2:
            yield edited(lambda x, i=i: x["comps"][i].update(nu=3, nf=2))


def _feature_paths(feats, prefix=()):
    for k, f in enumerate(feats):
        yield prefix + (k,)
        for key in ("kids", "else"):
            for p in _feature_paths(f.get(key, []), prefix + (k, key)):
                yield p


def _drop_feature(feats, path):
    *head, last = path
    lst = feats
    for k in range(0, len(head), 2):
        lst = lst[head[k]][head[k + 1]]
    del lst[last]


def shrink(out: str, case_dir: str, still) -> dict:
    """Shrink the case in ``case_dir`` while ``still(result)`` holds; the smallest case found, in ``out/min``."""
    c = json.load(open(os.path.join(case_dir, "case.json")))
    k, best = 0, None
    changed = True
    while changed:
        changed = False
        for x in reductions(c):
            k += 1
            got = case(x, os.path.join(out, f"try{k}"))
            print(json.dumps({"try": k, "outcome": got["outcome"], "sig": got["sig"]}), flush=True)
            if still(got):
                c, best, changed = x, got, True
                break
    final = os.path.join(out, "min")
    best = case(c, final)
    return best


def report(dirs: list[str]) -> list[dict]:
    """Per round (a directory with results.jsonl and, once the GPU ran it, gpu.jsonl): how many cases had each
    outcome, the finding signatures no earlier round had, and the time and peak memory of the composes that
    composed and of those refused, apart, since a refusal stops a compose early."""
    seen, out = set(), []
    for d in dirs:
        rows = [json.loads(x) for x in open(os.path.join(d, "results.jsonl"))]
        gpu_path = os.path.join(d, "gpu.jsonl")
        gpu_rows = [json.loads(x) for x in open(gpu_path)] if os.path.exists(gpu_path) else []
        sigs = [r["sig"] for r in rows if r["outcome"] not in ("composed", "refused")]
        sigs += [f"gpu {g['outcome']}" + (f" {g['why'].split(':')[0]}" if g["outcome"] == "failed" else "")
                 for g in gpu_rows if g["outcome"] != "same"]
        new = sorted(set(sigs) - seen)
        seen |= set(sigs)

        def spread(outcome, key):
            xs = sorted(r[key] for r in rows if r["outcome"] == outcome and key in r)
            return {f: xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None
                    for f, q in (("min", 0), ("median", 0.5), ("p90", 0.9), ("max", 1))}
        out.append({"round": os.path.basename(d.rstrip("/")), "cases": len(rows),
                    "outcomes": dict(sorted(collections.Counter(r["outcome"] for r in rows).items())),
                    "refusals": dict(collections.Counter(r["sig"] for r in rows if r["outcome"] == "refused")),
                    "gpu": dict(sorted(collections.Counter(g["outcome"] for g in gpu_rows).items())),
                    "new_findings": new,
                    **{f"{k}_{o}": spread(o, k) for k in ("seconds", "peak_mb") for o in ("composed", "refused")}})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kerneltools.compose.fuzz", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="verb", required=True)
    r = sub.add_parser("round")
    r.add_argument("out")
    r.add_argument("lo", type=int)
    r.add_argument("hi", type=int)
    r.add_argument("--build-only", action="store_true", help="render and build, compose nothing")
    one = sub.add_parser("case")
    one.add_argument("out")
    one.add_argument("seed", type=int)
    one.add_argument("--choices", help="a case.json to render instead of the seed's choices")
    s = sub.add_parser("shrink")
    s.add_argument("out")
    s.add_argument("case_dir")
    s.add_argument("--sig", help="the signature to keep (default: the case's own)")
    rep = sub.add_parser("report")
    rep.add_argument("dirs", nargs="+")
    args = ap.parse_args(argv)
    if args.verb == "report":
        for row in report(args.dirs):
            print(json.dumps(row))
        return 0
    how = paths.sched_data_dir()   # the scheduler bundle's folder a compose reads, for the result rows
    if args.verb == "round":
        os.makedirs(args.out, exist_ok=True)
        name = "built.jsonl" if args.build_only else "results.jsonl"
        path = os.path.join(args.out, name)
        done = {json.loads(x)["seed"] for x in open(path)} if os.path.exists(path) else set()
        with open(path, "a") as f:
            for seed in (s for s in range(args.lo, args.hi) if s not in done):   # a round resumes where it stopped
                got = case(gen.choose(seed), os.path.join(args.out, f"s{seed}"), not args.build_only)
                got["bundle"] = how
                f.write(json.dumps(got) + "\n")
                f.flush()
                print(f"seed {seed}: {got['outcome']} {got['sig'][:120]} {got.get('seconds', '')}s", flush=True)
        return 0
    if args.verb == "case":
        choices = json.load(open(args.choices)) if args.choices else gen.choose(args.seed)
        got = case(choices, args.out)
        got["bundle"] = how
        print(json.dumps(got))
        return 0
    first = case(json.load(open(os.path.join(args.case_dir, "case.json"))), os.path.join(args.out, "orig"))
    sig = args.sig or first["sig"]
    best = shrink(args.out, args.case_dir, lambda got: got["sig"] == sig)
    print(json.dumps({"sig": sig, "min": best}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
