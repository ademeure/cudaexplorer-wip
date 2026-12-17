#!/usr/bin/env python3
"""The memory of the Encoding lab's requests on one arch, for viewer/server/memory.py's
NATIVE_LAB_PER_BYTE and LAB_PER_BYTE: what /api/modcombo holds and peaks at in a viewer that loads
ARCH as a sibling, with the server's own ceiling set as a real serve sets it. memory_steps.py
measures the index and its queries without a server; a confirmed page needs one (it reads each
hit's variant and asks a `sass serve` engine), so it is measured here.

    cd sass-isa && PYTHONPATH=.:viewer:tools:tools/stall:../core \\
        python3 viewer/tools/lab_memory.py ARCH burst|single [CEILING] [EVERY]

After the schema and the lab index (memory.lab_index) it runs, as one phase each:
  burst    eight cold requests of eight modifiers with confirm=0, started together; or
  single   the same eight cold requests one at a time;
  then     one confirmed page (mods=FTZ), cold and again; in burst mode, eight confirmed pages of
           the eight modifiers started together, twice; and 200 more requests one at a time, the
           eight small ones in turn with a confirmed page every EVERYth (default 10), reading the
           process's RSS every 25.
Before each phase it resets the kernel's peak counter (/proc/self/clear_refs), and for each it
prints one line LAB with the RSS before, the peak RSS over that, what stayed after gc.collect(),
and what memory.py holds reserved, in MiB. The last line, LAB_JSON, also has `per_byte`, the
highest peak of the index's build and the cold queries less the RSS before the build, per byte of
schema.json (NATIVE_LAB_PER_BYTE, LAB_PER_BYTE), and `pages_mib`, the highest peak of any later
phase over the RSS before that phase (NATIVE_LAB_PAGES). The engines are other processes, so run
it in a cgroup scope and read memory.peak for the whole.
VIEWER_NATIVE_STORE=0 measures the legacy store. Linux only, because it reads /proc.
"""
import gc
import json
import os
import sys
import tempfile
import threading

import sass_client
from viewer.server import config as VC, decode as DEC, memory as MEM  # noqa: E402
from viewer.server.app import App  # noqa: E402

MODIFIERS = ["RZ", "U32", "SAT", "E", "64", "STRONG", "GPU", "X"]


def status_mib(name: str) -> float:
    with open("/proc/self/status") as f:
        for ln in f:
            if ln.startswith(name + ":"):
                return round(int(ln.split()[1]) / 1024.0, 1)
    return 0.0


def sibling_app(schemas_dir: str, ceiling: str) -> App:
    """A viewer whose primary is an empty sm_86 schema, so ARCH loads as a sibling from schemas_dir,
    with no corpus, no warm start and the memory ceiling a real serve sets."""
    tmp = tempfile.mkdtemp(prefix="lab_memory_")
    primary = os.path.join(tmp, "schema.json")
    with open(primary, "w") as f:
        json.dump({"arch": "sm_86", "variants": {}}, f)
    env = {k: v for k, v in os.environ.items()
           if k not in ("CORPUS_INDEXES", "SRC_CORPUS_INDEXES", "VIEWER_SCHEMA_MAP",
                        "VIEWER_WITNESSES", "VIEWER_WITNESSES_MAP")}
    env.update(SASS_ISA_SCHEMA=primary, VIEWER_ARCH="sm_86", VIEWER_SCHEMAS_DIR=schemas_dir,
               CORPUS_INDEX=os.path.join(tmp, "missing", "corpus"),
               SRC_CORPUS_INDEX=os.path.join(tmp, "missing", "source"),
               VIEWER_WARM_AT_BOOT="0", VIEWER_SIBLING_CTX_MAX="0", VIEWER_MEMORY_MAX=ceiling,
               CORPUS_BUILD_DIR="/nonexistent/lab_memory")
    # the primary has no variants, so it needs no assembler; ARCH's own engine is a real `sass serve`
    return App(VC.load((), env), load_assembler=lambda _path: object())


def main():
    arch, mode = sys.argv[1], sys.argv[2]
    ceiling = sys.argv[3] if len(sys.argv) > 3 else "8G"
    every = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    path = f"schemas/{arch}/schema.json"
    app = sibling_app(os.path.abspath("schemas"), ceiling)
    out = {"arch": arch, "mode": mode, "memory_max": app.cfg.memory_max,
           "file_bytes": os.path.getsize(path), "phases": []}

    def phase(name, fn):
        gc.collect()
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")            # the peak RSS starts again at what is held now
        before = status_mib("VmRSS")
        fn()
        peak = status_mib("VmHWM")
        gc.collect()
        row = {"phase": name, "rss_before": before, "peak_over_it": round(peak - before, 1),
               "kept": round(status_mib("VmRSS") - before, 1),
               "reserved": round(MEM._reserved(app) / 2**20, 1)}
        out["phases"].append(row)
        print(f"LAB {arch} {mode} | " + " | ".join(f"{k} {v}" for k, v in row.items()), flush=True)

    def get(query: str):
        res = DEC.api_modcombo(app, f"arch={arch}&limit=50&{query}")
        assert res.get("ok"), res.get("error")

    def together(how: str):
        barrier, failed = threading.Barrier(len(MODIFIERS)), []

        def one(m):
            try:
                barrier.wait()
                get(f"mods={m}{how}")
            except BaseException as exc:        # a request that failed must fail the measure
                failed.append(f"{m}: {type(exc).__name__}: {exc}")
        threads = [threading.Thread(target=one, args=(m,)) for m in MODIFIERS]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        assert not failed, failed

    def load():
        with MEM.request(app):
            return app.arch_ctx(arch)["schema"]
    phase("schema", load)
    schema = load()
    phase("index", lambda: MEM.lab_index(app, arch, schema))
    if mode == "burst":
        phase("8 cold requests at once", lambda: together("&confirm=0"))
    else:
        for m in MODIFIERS:
            phase(f"{m}, cold", lambda m=m: get(f"mods={m}&confirm=0"))
    queries = len(out["phases"])
    phase("confirmed page, cold", lambda: get("mods=FTZ"))
    phase("confirmed page, again", lambda: get("mods=FTZ"))
    if mode == "burst":
        phase("8 confirmed pages at once", lambda: together(""))
        phase("8 confirmed pages at once, again", lambda: together(""))
    samples = [status_mib("VmRSS")]

    def repeats():
        for i in range(200):
            get("mods=FTZ" if i % every == every - 1 else f"mods={MODIFIERS[i % 8]}&confirm=0")
            if i % 25 == 24:
                gc.collect()
                samples.append(status_mib("VmRSS"))
    phase("200 repeats", repeats)
    sass_client._shutdown_all()
    lab, pages = out["phases"][1:queries], out["phases"][queries:]
    out["rss_every_25_repeats"] = samples
    out["per_byte"] = round((max(p["rss_before"] + p["peak_over_it"] for p in lab)
                             - lab[0]["rss_before"]) * 2**20 / out["file_bytes"], 1)
    out["pages_mib"] = max(p["peak_over_it"] for p in pages)
    print("LAB_JSON " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
