#!/usr/bin/env python3
"""Check page_side / side_hash on silicon (kernelbox docs/PAGE_SIDE.md).

    page_side_check.py probe GPU [MIB] [--boundary NAME] [--out FILE]
    page_side_check.py verify GPU [MIB] [--out FILE] [--env ENV]
    page_side_check.py same GPU ARCH [MIB] [--out FILE] [--env ENV]
    page_side_check.py analyze FILE [MIB]

``probe`` measures the hash and one buffer's table twice with the evaluator's own kernels in a
plain run_cubin@1 payload, so it works against any deployed server. ``verify`` runs the
integrated path in an ephemeral Modal app from this checkout: tables, near/far/mixed/side-0/
side-1 DRAM streams and a near-versus-far L2 chase. ``same`` measures one buffer from two cubin
items in one grouped session; the tables must match. ``analyze`` reprints a result. GPU is a
Modal gpu_type or the boundary's own; exit 0 when every item is ok, probe 3 on a refusal. The
ephemeral app runs in the Modal environment that --env or MODAL_ENVIRONMENT names, the same rule
as ``uv run deploy.py`` (rsi_core.deploy_guard), never in Modal's default environment."""
from __future__ import annotations

import argparse
import base64
import json
import os
import struct
import sys
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "python"), str(HERE.parents[1] / "kerneltools" / "python")]
sys.path.insert(0, str(HERE.parents[2] / "core"))

from kernelbox import pageside as ps  # noqa: E402
from rsi_core import toolkit  # noqa: E402

SRC = r"""
#define PAGE (2ull << 20)
__device__ __forceinline__ unsigned int atom0(const unsigned int* p) {
    unsigned int v;
    asm volatile("atom.global.add.u32 %0, [%1], 0;" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ int side_of(unsigned long long a, unsigned long long wbase,
                                       const unsigned char* t, unsigned int h) {
    unsigned long long page = (a - (wbase & ~(PAGE - 1ull))) >> 21;
    return t[page] ^ (__popc((unsigned)a & h) & 1);
}
__device__ unsigned int lat16(const unsigned int* p, unsigned int zero) {
    unsigned int v = atom0(p); p += v & zero; v = atom0(p); p += v & zero;
    long long t0 = clock64();
    for (int i = 0; i < 16; i++) { v = atom0(p); p += v & zero; }
    return (unsigned int)(clock64() - t0) | (v & zero);
}
// this SM's side in the tables' labels: the nearer of a side-0 and a side-1
// address of w (the table + hash say which is which)
__device__ int my_side(unsigned long long base, const unsigned char* t, unsigned int h,
                       unsigned int zero) {
    unsigned int low = h & (0u - h);
    unsigned long long a = (base + 2ull * low - 1ull) & ~(2ull * low - 1ull);
    int s = side_of(a, base, t, h);
    unsigned int la = lat16((const unsigned int*)a, zero);
    unsigned int lb = lat16((const unsigned int*)(a + low), zero);
    return la < lb ? s : 1 - s;
}
extern "C" __global__ void nop_k(unsigned int* x) { }

// mode 0: every load comes from the chunk of its pair on the reading SM's
// side; mode 1: from the other chunk; mode 2: always the pair's first chunk
// (half near, half far); mode 3 / 4: always the side-0 / side-1 chunk
// (half the SMs near, half far). Same bytes in every mode: element k of the flat
// index space reads one 16-byte word of pair k / (low/16).
extern "C" __global__ void side_stream(const float4* w, unsigned long long nbytes,
        const unsigned char* t, const unsigned int* hp, int mode, float* sink,
        unsigned long long* bytes_read, unsigned int zero) {
    __shared__ int s_side;
    unsigned int h = *hp;
    unsigned long long base = (unsigned long long)w;
    if (threadIdx.x == 0) s_side = my_side(base, t, h, zero);
    __syncthreads();
    int want = mode == 0 ? s_side : mode == 1 ? 1 - s_side : mode == 3 ? 0 : 1;
    unsigned int low = h & (0u - h);
    unsigned long long pair = 2ull * low;
    unsigned long long first = (base + pair - 1ull) & ~(pair - 1ull);
    unsigned long long npairs = (base + nbytes - first) / pair;
    unsigned long long per = low / 16u;
    unsigned long long total = npairs * per;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    float acc = 0.f;
    unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    for (; k + 3ull * stride < total; k += 4ull * stride) {
        float4 v[4];
#pragma unroll
        for (int u = 0; u < 4; u++) {
            unsigned long long kk = k + u * stride;
            unsigned long long a = first + (kk / per) * pair;
            unsigned long long c = mode == 2 ? a
                : ((side_of(a, base, t, h) == want) ? a : a + low);
            v[u] = __ldcs((const float4*)c + (kk % per));
        }
#pragma unroll
        for (int u = 0; u < 4; u++) acc += v[u].x + v[u].y + v[u].z + v[u].w;
    }
    for (; k < total; k += stride) {
        unsigned long long a = first + (k / per) * pair;
        unsigned long long c = mode == 2 ? a
            : ((side_of(a, base, t, h) == want) ? a : a + low);
        float4 v = __ldcs((const float4*)c + (k % per));
        acc += v.x + v.y + v.z + v.w;
    }
    if (acc == 12345.f) sink[0] = acc;
    if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(bytes_read, total * 16ull);
}

// one block per SM: a dependent ld.global.cg chase over the near (mode 0)
// or far (mode 1) chunks of the first `region` bytes of w; warm pass, then
// timed; cyc[smid] = cycles per load, side[smid] = the SM's side
extern "C" __global__ void side_chase(const unsigned int* w, unsigned long long region,
        const unsigned char* t, const unsigned int* hp, int mode, unsigned int hops,
        unsigned int* cyc, unsigned int* side_out, unsigned int* claim, unsigned int zero) {
    if (threadIdx.x) return;
    unsigned int smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    if (smid >= 256 || atomicCAS(&claim[smid], 0u, 1u)) return;
    unsigned int h = *hp;
    unsigned long long base = (unsigned long long)w;
    int s = my_side(base, t, h, zero);
    int want = mode == 0 ? s : 1 - s;
    unsigned int low = h & (0u - h);
    unsigned long long pair = 2ull * low;
    unsigned long long first = (base + pair - 1ull) & ~(pair - 1ull);
    unsigned long long npairs = region / pair;
    unsigned long long x = smid * 7919ull + 1ull;
    unsigned int v = 0;
    long long t0 = 0;
    for (int pass = 0; pass < 2; pass++) {
        if (pass == 1) t0 = clock64();
        for (unsigned int i = 0; i < hops; i++) {
            x = (x * 6364136223846793005ull + 1442695040888963407ull + (v & zero));
            unsigned long long d = (x >> 33) % npairs;
            unsigned long long a = first + d * pair;
            unsigned long long c = (side_of(a, base, t, h) == want) ? a : a + low;
            c += ((x >> 13) % (low / 128u)) * 128ull;
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(c) : "memory");
        }
    }
    cyc[smid] = (unsigned int)((clock64() - t0) / hops) | (v & zero);
    side_out[smid] = (unsigned int)s + 1u;
}
"""

MODES = ("near", "far", "half and half", "side 0 only", "side 1 only")


def _u32(v):
    return {"scalar": "uint32", "value": int(v)}


def _i32(v):
    return {"scalar": "int32", "value": int(v)}


def _u64(v):
    return {"scalar": "uint64", "value": int(v)}


def _out(i):
    return {"ptr": "output", "idx": i}


_NONE = {"return": {"mode": "none"}}


def _inline(n):
    return {"return": {"mode": "inline", "max_bytes": n}}


def _tables(w_bytes):
    n = ps.table_len(w_bytes)
    return [dict(spec=f"uint8;n={w_bytes}", **_NONE),
            dict(spec=f"uint8;n={n}",
                 seed={"fill": "page_side", "buffer": {"output": 0}},
                 **_inline(n)),
            dict(spec="uint32;n=1", seed={"fill": "side_hash"}, **_inline(4))]


def _item(funcs, outputs, steps, **kw):
    p = {"kernel_source": [SRC] * len(funcs), "func_names": list(funcs),
         "eval_timeout_s": 30, "outputs": outputs, "plan": {"steps": steps}}
    p.update(kw)
    return p


def verify_items(w_mib: int = 2048, sms: int = 148) -> list:
    """Item 0: tables only; 1-5: the DRAM stream per MODES; 6: the L2 chase, near then far."""
    w = w_mib << 20
    items = [_item(["nop_k"], _tables(w),
                   [{"kernel": 0, "grid": [1], "block": [32],
                     "clear_outputs": False, "params": [_out(2)]}])]
    for mode in range(len(MODES)):
        o = _tables(w) + [dict(spec="float32;n=1", **_NONE),
                          dict(spec="int64;n=1", **_inline(8))]
        st = [{"kernel": 0, "grid": [sms * 8], "block": [512],
               "clear_outputs": False,
               "params": [_out(0), _u64(w), _out(1), _out(2), _i32(mode),
                          _out(3), _out(4), _u32(0)]}]
        items.append(_item(["side_stream"], o, st,
                           benchmark={"benchtime": 1.0, "verify": False}))
    o = _tables(w) + [dict(spec="uint32;n=256", **_inline(1024))
                      for _ in range(4)] + \
        [dict(spec="uint32;n=256", **_NONE), dict(spec="uint32;n=256", **_NONE)]
    st = [{"kernel": 0, "grid": [256 * 8], "block": [32],
           "clear_outputs": False,
           "params": [_out(0), _u64(32 << 20), _out(1), _out(2), _i32(mode),
                      _u32(512), _out(cyc), _out(sd), _out(cl), _u32(0)]}
          for mode, (cyc, sd, cl) in ((0, (3, 4, 7)), (1, (5, 6, 8)))]
    items.append(_item(["side_chase"], o, st))
    return items


def _raw(entry):
    return zlib.decompress(base64.b64decode(entry["data"]))


def analyze(res: list, w_mib: int = 2048) -> int:
    gpu = res[0].get("gpu") or {}
    print(f"gpu {gpu.get('device_name')} {gpu.get('uuid')}")
    bad = 0
    for i, r in enumerate(res):
        blk = r.get("page_side") or {}
        if not r.get("ok"):
            bad += 1
            print(f"item {i}: FAILED {str(r.get('error'))[:400]}")
            continue
        b = blk["buffers"][0]
        print(f"item {i}: hash {blk['side_hash']} ({blk['hash_source']}, "
              f"known {blk.get('known_side_hash')}) labels "
              f"{blk['side_labels']}; {b['pages']} pages ({b['side0_pages']} "
              f"side 0); probes {blk['probe']}; near/far "
              f"{blk['margins']['near_cycles']}/{blk['margins']['far_cycles']}"
              f" cycles; {blk['timings'].get('total_s')} s")
        if r.get("benchmark") and 1 <= i <= len(MODES):
            nb = struct.unpack("<q", _raw(r["outputs"][4]))[0]
            med = r["benchmark"]["median_us"]
            print(f"   stream {MODES[i - 1]}: {nb / 2**20:.0f} MiB in "
                  f"{med:.1f} us = {nb / med / 1e6:.2f} TB/s")
        if i == len(MODES) + 1:
            cn, sn, cf, sf = (struct.unpack("<256I", _raw(r["outputs"][k]))
                              for k in (3, 4, 5, 6))
            n = [c for c in cn if c]
            f = [c for c in cf if c]
            same = sum(1 for k, s in enumerate(sn)
                       if s and blk["sm_side"][k:k + 1] == str(s - 1))
            print(f"   L2 chase: near {sum(n) / len(n):.1f} far "
                  f"{sum(f) / len(f):.1f} cycles/load over {len(n)} SMs; "
                  f"worst SM near/far {max(a / b for a, b in zip(cn, cf) if a and b):.3f};"
                  f" kernel-found SM side = probe's on {same} of {len(n)} SMs")
    return 1 if bad else 0


def cmd_probe(a) -> int:
    os.environ.setdefault("KBOX_MCP_PRIORITY", "background")
    if a.boundary:
        os.environ["KBOX_MCP_BOUNDARY"] = a.boundary
    from rsi_core import mcp
    pl = ps.build_probe_payload(target_bytes=a.mib << 20, num_sms=ps.MAX_SMS)
    t0 = time.time()
    env = mcp.call("run_cubin_batch", {"items": [pl], "gpu_type": a.gpu,
                                       "priority": "background"},
                   timeout_s=600)
    res = (env.get("results") or [{"ok": False, "error": env}])[0]
    if a.out:
        Path(a.out).write_text(json.dumps(res))
    print(f"{time.time() - t0:.1f} s, gpu {json.dumps(res.get('gpu'))[:300]}")
    try:
        c = ps.classify_payload_result(res, target_bytes=a.mib << 20)
    except ps.PageSideRefused as e:
        print(f"REFUSED: {e}")
        return 3
    print(f"side_hash {c['side_hash']} {c['hash']}")
    print(f"passes {c['passes']} agree {c['passes_agree']}")
    return 0 if c["passes_agree"] else 1


def cmd_verify(a) -> int:
    res = _ephemeral(a.gpu, verify_items(a.mib), env=a.env)
    if a.out:
        Path(a.out).write_text(json.dumps(res))
    return analyze(res, a.mib)


def _ephemeral(gpu, payloads, *, env, batch_session=False):
    import modal
    from rsi_core import deploy_guard
    env = deploy_guard.environment(env)
    from kernelbox import modal_sandbox as ms
    from kerneltools.gpu_arch import modal_gpu_request    # "H100" is Modal's strict "H100!", never an H200
    app = modal.App("kernelbox-pageside-check")

    @app.function(image=ms.GPU_IMAGE, gpu=modal_gpu_request(gpu), timeout=900,
                  serialized=True, region=ms.GPU_REGION)
    def run(payloads_json, batch_session):
        from kernelbox.one_off_run import evaluate_run_payloads_json
        return evaluate_run_payloads_json(payloads_json,
                                          batch_session=batch_session)

    with modal.enable_output():
        with app.run(environment_name=env):
            return [json.loads(r) for r in run.remote(
                [json.dumps(p) for p in payloads], batch_session)]


def cmd_same(a) -> int:
    import subprocess
    import tempfile
    w = a.mib << 20
    with tempfile.TemporaryDirectory(prefix="kbox_page_side_check_") as d:
        src, cub = Path(d) / "v.cu", Path(d) / "v.cubin"
        src.write_text(SRC)
        subprocess.run([os.environ.get("NVCC", f"{toolkit.ROOT}/bin/nvcc"),
                        "-cubin", f"-arch={a.arch}", "-o", str(cub), str(src)],
                       check=True, timeout=120)
        b64 = base64.b64encode(cub.read_bytes()).decode()
    item = {"cubins_b64": [b64], "func_names": ["nop_k"],
            "share_identical_cubins": True, "eval_timeout_s": 30,
            "outputs": _tables(w),
            "plan": {"steps": [{"kernel": 0, "grid": [1], "block": [32],
                                "clear_outputs": False, "params": [_out(2)]}]}}
    res = _ephemeral(a.gpu, [item, dict(item)], env=a.env, batch_session=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res))
    for r in res:
        print("ok", r.get("ok"), str(r.get("error") or "")[:300],
              "group", r.get("group"))
    if not all(r.get("ok") for r in res):
        return 1
    t = [_raw(r["outputs"][1]) for r in res]
    print("tables", [r["page_side"]["buffers"][0]["sha256"][:16] for r in res],
          "equal", t[0] == t[1], "chip", res[0]["gpu"]["uuid"])
    return 0 if t[0] == t[1] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("gpu")
    p.add_argument("mib", nargs="?", type=int, default=64)
    p.add_argument("--boundary")
    p.add_argument("--out")
    v = sub.add_parser("verify")
    v.add_argument("gpu")
    v.add_argument("mib", nargs="?", type=int, default=2048)
    v.add_argument("--out")
    v.add_argument("--env", help="the Modal environment (default: MODAL_ENVIRONMENT)")
    m = sub.add_parser("same")
    m.add_argument("gpu")
    m.add_argument("arch")
    m.add_argument("mib", nargs="?", type=int, default=512)
    m.add_argument("--out")
    m.add_argument("--env", help="the Modal environment (default: MODAL_ENVIRONMENT)")
    z = sub.add_parser("analyze")
    z.add_argument("file")
    z.add_argument("mib", nargs="?", type=int, default=2048)
    a = ap.parse_args(argv)
    if a.cmd == "probe":
        return cmd_probe(a)
    from rsi_core import deploy_guard
    try:
        if a.cmd == "verify":
            return cmd_verify(a)
        if a.cmd == "same":
            return cmd_same(a)
    except deploy_guard.Refused as exc:
        print(f"page_side_check: {exc}", file=sys.stderr)
        return 2
    return analyze(json.loads(Path(a.file).read_text()), a.mib)


if __name__ == "__main__":
    sys.exit(main())
