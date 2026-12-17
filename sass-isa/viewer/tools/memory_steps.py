#!/usr/bin/env python3
"""The memory of the viewer's work on one arch, step by step, for viewer/server/memory.py's
*_PER_BYTE estimates: load the schema (tools/viewerstore.py), read every top-level member and
every variant, build the Encoding lab's index (modcombo.support_index), run its three broadest
queries (FTZ, U32, RZ), an ISA search, the arch-diff projection, the atlas inputs and index, the
F2FP atlas document, then ptx_correlation and rw_synth. After gc.collect() at each step it reads
PSS and RSS (/proc/self/smaps_rollup) and the peak RSS since the step before (VmHWM, which it then
resets through /proc/self/clear_refs, so one step's peak never stands in for a later step's).
`per_byte` is each estimate's measure: the peak RSS over its steps less the RSS before them, per
byte of schema.json (ctx: the load and the read; lab: the index and the queries, where
lab_memory.py measures the lab's requests in a server; atlas: the atlas steps).
VIEWER_NATIVE_STORE=0 measures the legacy store. Linux only, because it reads /proc.

    cd sass-isa && PYTHONPATH=.:viewer:tools:tools/stall:../core \\
        python3 viewer/tools/memory_steps.py ARCH [LAST_STEP]      # one line STEPS_JSON {...}

See viewer/docs/SERVER.md, "Memory", for how the estimates are used.
"""
import gc
import gzip
import hashlib
import json
import os
import sys
import time


def mem():
    pss = rss = hwm = 0
    with open("/proc/self/smaps_rollup") as f:
        for ln in f:
            if ln.startswith("Pss:"):
                pss = int(ln.split()[1])
            elif ln.startswith("Rss:"):
                rss = int(ln.split()[1])
    with open("/proc/self/status") as f:
        for ln in f:
            if ln.startswith("VmHWM:"):
                hwm = int(ln.split()[1])
    return round(pss / 1024.0, 1), round(rss / 1024.0, 1), round(hwm / 1024.0, 1)


def per_byte(steps: list, size: int) -> dict:
    """{estimate: peak RSS over its steps less the RSS before them, per byte of the schema file}."""
    names = [s["step"] for s in steps]
    spans = {"ctx": ("imports", "schema_read"), "lab": ("schema_read", "lab_queries"),
             "atlas": ("diff_projection", "ptx_rw_synth_full")}
    out = {}
    for name, (first, last) in spans.items():
        if first in names and last in names:
            i, j = names.index(first), names.index(last)
            peak = max(s["hwm_mib"] for s in steps[i + 1:j + 1])
            out[name] = round((peak - steps[i]["rss_mib"]) * 2**20 / size, 1)
    return out


def main():
    arch = sys.argv[1]
    last = sys.argv[2] if len(sys.argv) > 2 else None
    path = f"schemas/{arch}/schema.json"
    out = {"arch": arch, "file_bytes": os.path.getsize(path), "steps": []}

    def point(name, t0):
        gc.collect()
        pss, rss, hwm = mem()
        out["steps"].append({"step": name, "pss_mib": pss, "rss_mib": rss, "hwm_mib": hwm,
                             "s": round(time.perf_counter() - t0, 3)})
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")            # the peak RSS starts again at what is held now
        if name == last:
            out["per_byte"] = per_byte(out["steps"], out["file_bytes"])
            print("STEPS_JSON " + json.dumps(out), flush=True)
            sys.exit(0)

    t = time.perf_counter()
    from viewer.server import search as S, assets as AS
    import modcombo as MC
    import isa_atlas_doc as IAD
    import viewerstore as VS
    point("imports", t)

    t = time.perf_counter()
    schema, sha = VS.load_schema(path)
    out["native"] = VS.is_native(schema)
    point("schema", t)

    t = time.perf_counter()
    for k in schema:
        schema[k]
    variants = schema["variants"]
    for vk in variants:
        variants[vk]
    point("schema_read", t)

    t = time.perf_counter()
    idx = MC.support_index(schema)
    point("support_index", t)

    t = time.perf_counter()
    out["lab_hits"] = [len(MC.query(schema, q, index=idx).get("hits", [])) for q in ("FTZ", "U32", "RZ")]
    point("lab_queries", t)

    t = time.perf_counter()
    app = type("Dummy", (), {"arch": arch, "schema": schema, "attest": None,
                             "arch_ctx": lambda self, a: {"schema": schema, "attest": None}})()
    r = S.api_isa_search(app, "q=FTZ")
    out["search_ok"] = bool(r.get("ok") and r.get("groups"))
    point("search", t)

    t = time.perf_counter()
    diff = AS._arch_diff_projection_bytes(path)
    out["diff_sha256"] = hashlib.sha256(diff).hexdigest()
    point("diff_projection", t)

    t = time.perf_counter()
    inp = IAD.load_inputs(arch, schema, sha, {
        "corpus_attest": f"schemas/{arch}/corpus_attest.json",
        "ptx_correlation": f"schemas/{arch}/ptx_correlation.json.gz",
    }, rw_synth=f"schemas/{arch}/rw_synth.json.gz")
    index = IAD.build_index(inp)
    out["index_sha256"] = hashlib.sha256(json.dumps(index, sort_keys=True).encode()).hexdigest()
    point("atlas_index_rest", t)

    t = time.perf_counter()
    doc = IAD.build_op(inp, "F2FP", with_rw=True)
    blob = json.dumps(doc, sort_keys=True, default=str) if doc else ""
    out["f2fp_doc_sha256"] = hashlib.sha256(blob.encode()).hexdigest()
    point("atlas_F2FP", t)

    t = time.perf_counter()
    _ = inp.ptx
    if VS.is_native(schema):
        rw = inp.rw
    else:
        with open(f"schemas/{arch}/rw_synth.json.gz", "rb") as f:
            rw = json.loads(gzip.decompress(f.read()).decode())
    point("ptx_rw_synth_full", t)
    out["per_byte"] = per_byte(out["steps"], out["file_bytes"])
    print("STEPS_JSON " + json.dumps(out), flush=True)
    return idx, diff, inp, index, doc, rw          # held until the last reading


if __name__ == "__main__":
    main()
