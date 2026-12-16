"""Proven co-resident noise and occupancy residency for the stress validator, generalized from
``analysis/stall_fuzz/generalize/pnoise.py`` (product code may not import analysis code).

The plan gates a run so every noise CTA is resident before the cell starts and none leaves
before it ends, and counts the launches that proved it on the GPU (``repeat.wrong_runs`` of a
proof output against a stamped reference; ``noise.cu`` holds the device side). The cell may have
any outputs and plan steps: the four noise outputs follow its ``n``, the proof at ``n + 3``. Run
0 is never proven and ~0-10% of later runs miss, so callers ask for ``noise_runs(N)`` runs."""
from __future__ import annotations

import base64
import hashlib
import math
import os
import struct
import subprocess

from rsi_core.elf_sections import sections as elf_sections

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "noise.cu")

# ``nvcc -arch=<sm> -cubin -O3 noise.cu`` with CUDA 13.4 GA builds exactly these bytes. The pin stays
# on that nvcc (PIN_NVCC_ROOT) when the toolkit moves: the noise kernel is a fixed load, not a kernel
# under test, and its sizing and limits below were measured on these bytes.
PIN_NVCC_ROOT = "/usr/local/cuda-13.4"
PINNED_SRC_SHA256 = "a1a1f1f8b3cd82edf34b209a2a7085f20aee8ddc4cec220c32c502bbcd7a4136"
# The committed cubin's sha256 per arch; sm_103a has only its limits below so far.
PINS = {"sm_120a": "212a7b63021096f78ec41e73b2992e8977316239830fa8891b2f51b38e72533b",
        "sm_103a": "fbcf856761c935f23924e96fcddeb921616ab61eb7b01086f144f6c0bdb621b8"}

DEFAULT_ARCH = "sm_120a"

NOISE_BLOCK = 256
NOISE_WORDS = 1 << 18          # the noise kernel's scratch (a power of two)
CENSUS_WORDS = 1024            # census[smid & 1023]
STATE_WORDS = 32
GATE_TIMEOUT_NS = 20_000_000   # gate(0) gives up after 20 ms (the proof then fails)
NOISE_CAP_NS = 100_000_000     # noise.cu: a noise CTA leaves its loop 100 ms after it started
GATE_IN_MAGIC = 0x9A7E0001
GATE_OUT_MAGIC = 0x9A7E0002
ARM_PHASE = 2                  # gate(2) does nothing: the plan's first, synchronous step
MARGIN = 1                     # noise CTAs left out of the most that fit

# The share of later runs that still miss the proof (one SM without noise).
NOISE_MARGIN = 0.10

# The CUDA occupancy model's per-SM limits. sm_120a: 1536 threads, 48 warps, 24
# CTAs, 64K regs, 100 KiB shared.
SM_LIMITS_BY_ARCH = {
    "sm_120a": {"threads": 1536, "warps": 48, "ctas": 24, "regs": 65536, "smem": 100 * 1024},
    "sm_103a": {"threads": 2048, "warps": 64, "ctas": 32, "regs": 65536, "smem": 228 * 1024},
}
CTA_SMEM_RESERVED = 1024       # the driver's per-CTA reservation (sm_90+)
REG_UNIT = 8                   # registers per thread come in multiples of 8
SMEM_UNIT = 128
SMSP_PER_SM = 4

EIATTR_REGCOUNT = 0x2F
EIFMT_SVAL = 4


def served_num_sms(cat: dict, arch: str, gpu_type: str | None = None):
    """The SM count a stress run sizes its shapes by, from the boundary's gpu_catalog reply
    ``cat``, or None when the reply has no row for it.

    An arch whose catalog GPUs agree, or that the catalog does not hold, takes the reply's first
    row of the arch with a count, whatever GPU is named. On an arch whose GPUs differ in SM
    count (sm_89: the L4 has 58, the L40S 142), a named ``gpu_type`` is that GPU's own count,
    and a row with none raises ValueError (never a sibling's count). With none named, it is the
    count of the server's default GPU, which an omitted gpu_type runs on
    (plan_args.implicit_num_sms), and a default that is not of the arch raises ValueError: the
    run cannot know its GPU."""
    from kernelbox import plan_args as pa
    if len(pa.catalog_counts(arch)) < 2:
        g = next((x for x in (cat or {}).get("gpus", [])
                  if x.get("sm_arch") == arch and x.get("num_sms")), None)
        return g["num_sms"] if g else None
    rows = [g for g in (cat or {}).get("gpus") or [] if isinstance(g, dict)]
    if gpu_type:
        row = next((g for g in rows if g.get("gpu_type") == gpu_type), None)
        if (row or {}).get("num_sms"):
            return row["num_sms"]
        raise ValueError("--gpu-type %s gives no SM count on this boundary, %s's GPUs differ in "
                         "SM count, and no --num-sms was given" % (gpu_type, arch))
    n = pa.arch_num_sms(arch, cat or {})
    if n is None:
        # the words hold for both callers: kbox stress, which takes --gpu-type and --num-sms,
        # and kernelbox.stress controls, which takes neither
        raise ValueError("%s's GPUs differ in SM count; %s; and the run names neither a GPU nor "
                         "an SM count" % (arch, _no_default_count(cat or {}, rows)))
    return n


def _no_default_count(cat: dict, rows: list) -> str:
    """Why a served catalog gives no SM count for the GPU an omitted gpu_type runs on."""
    probe_error = cat.get("local_probe_error")
    if probe_error:
        return "this boundary's GPU probe failed (%s)" % probe_error
    if not rows:
        return "this boundary's gpu_catalog lists no GPU"
    default = cat.get("default_gpu_type")
    if not default or cat.get("omitted_gpu_type_runs_on", default) is None:
        return "this boundary names no default GPU"
    row = next((g for g in rows if g.get("gpu_type") == default), None)
    if row is None:
        return "this boundary's default GPU, %s, is not in its gpu_catalog" % default
    from kernelbox import plan_args as pa
    if pa.num_sms_of(row) is None:
        return "this boundary's default GPU, %s, gives no SM count" % default
    return "this boundary's default GPU, %s, is %s" % (default, row.get("sm_arch") or "of no arch")


def limits(arch: str) -> dict:
    if arch not in SM_LIMITS_BY_ARCH:
        raise ValueError("no per-SM limits for arch %r (have %s)"
                         % (arch, sorted(SM_LIMITS_BY_ARCH)))
    return dict(SM_LIMITS_BY_ARCH[arch])


def _symbols(d, secs):
    tab = [s for s in secs if s.type == 2]      # SHT_SYMTAB
    if not tab:
        return []
    st = secs[tab[0].link]
    names = []
    for k in range(tab[0].size // 24):
        nm = struct.unpack_from("<I", d, tab[0].offset + 24 * k)[0]
        names.append(d[st.offset + nm:d.index(b"\0", st.offset + nm)].decode())
    return names


def cubin_resources(data):
    """``{function: {"regcount", "smem_static"}}``: ``.nv.info`` EIATTR_REGCOUNT and each
    ``.nv.shared.<function>`` size."""
    data = bytes(data)
    secs = elf_sections(data, named=True)
    syms = _symbols(data, secs)
    out = {}
    for s in secs:
        if s.name != ".nv.info":
            continue
        p, end = s.offset, s.offset + s.size
        while p + 4 <= end:
            fmt, attr, val = struct.unpack_from("<BBH", data, p)
            n = val if fmt == EIFMT_SVAL else 0
            if fmt == EIFMT_SVAL and attr == EIATTR_REGCOUNT and val == 8:
                sym, cnt = struct.unpack_from("<II", data, p + 4)
                fn = syms[sym] if sym < len(syms) else "#%d" % sym
                out.setdefault(fn, {"regcount": None, "smem_static": 0})["regcount"] = cnt
            p += 4 + n
    for s in secs:
        if s.name.startswith(".nv.shared.") and s.name[len(".nv.shared."):] in out:
            out[s.name[len(".nv.shared."):]]["smem_static"] = s.size
    return out


def cell_resources(cubin_bytes, func):
    """The cell's ``{"regcount", "smem_static"}``; a cubin without a register count refuses."""
    r = cubin_resources(cubin_bytes).get(func)
    if not r or not isinstance(r.get("regcount"), int) or r["regcount"] < 1:
        raise ValueError("the cubin has no EIATTR_REGCOUNT for %r: its residency is unknown" % func)
    return r


def _nvcc():
    exe = os.environ.get("NVCC")
    if exe:
        return exe
    cand = f"{PIN_NVCC_ROOT}/bin/nvcc"
    if os.path.isfile(cand):
        return cand
    raise SystemExit(f"{cand} not found: the noise pins are its bytes, so install that toolkit "
                     f"or set NVCC to the same nvcc")


def module_path(arch=DEFAULT_ARCH):
    return os.path.join(HERE, "noise_%s.cubin" % arch)


def build(arch=DEFAULT_ARCH, out=None):
    """Build the pinned cubin (``nvcc -arch=<arch> -cubin -O3 noise.cu``)
    -> ``(src_sha, cubin_sha)``."""
    from rsi_core.io import atomic_path
    out = out or module_path(arch)
    with atomic_path(out, suffix=".cubin", fsync=False) as tmp:
        r = subprocess.run([_nvcc(), "-arch=%s" % arch, "-cubin", "-O3", "-o", tmp, SRC],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit("nvcc %s: %s" % (SRC, (r.stdout + r.stderr)[:400]))
    return (hashlib.sha256(open(SRC, "rb").read()).hexdigest(),
            hashlib.sha256(open(out, "rb").read()).hexdigest())


def module_bytes(arch=DEFAULT_ARCH, path=None):
    """The pinned noise cubin for ``arch`` (``path``, else the
    committed one); other bytes refuse."""
    if arch not in PINS:
        raise ValueError("no pinned noise cubin for arch %r (have %s)" % (arch, sorted(PINS)))
    src_got = hashlib.sha256(open(SRC, "rb").read()).hexdigest()
    if src_got != PINNED_SRC_SHA256:
        raise SystemExit("noise.cu is %s, not the pinned source %s: rebuild the cubins "
                         "(noise_build.py) and move the pins" % (src_got[:16], PINNED_SRC_SHA256[:16]))
    path = path or module_path(arch)
    b = open(path, "rb").read()
    got = hashlib.sha256(b).hexdigest()
    if got != PINS[arch]:
        raise SystemExit("noise cubin %s is %s, not the pinned build %s of %s (CUDA 13.4 nvcc "
                         "-arch=%s -cubin -O3)" % (path, got[:16], PINS[arch][:16], SRC, arch))
    return b


def noise_resources(arch=DEFAULT_ARCH, mod=None):
    r = cubin_resources(mod if mod is not None else module_bytes(arch))
    for fn in ("noise", "gate", "occ_probe"):
        if fn not in r:
            raise ValueError("the noise module has no %r function" % fn)
    return r


def ceil_to(v, unit):
    return int(math.ceil(v / float(unit))) * unit


def cta_use(block, regcount, smem):
    """The SM resources one CTA holds: threads, warps, registers, shared memory (with the
    per-CTA reservation) and one slot."""
    warps = int(math.ceil(block / 32.0))
    return {"threads": warps * 32, "warps": warps, "ctas": 1,
            "regs": warps * 32 * ceil_to(max(int(regcount), 1), REG_UNIT),
            "smem": ceil_to(int(smem) + CTA_SMEM_RESERVED, SMEM_UNIT)}


def fits(use, free):
    """How many CTAs of ``use`` fit into ``free`` (0 when any budget is short)."""
    if min(free.values()) < 0:
        return 0
    return min(free[k] // use[k] for k in use if use[k])


def take(free, use, n):
    return {k: free[k] - n * use.get(k, 0) for k in free}


def pdef_from(block, grid, regcount, smem, num_sms, arch, *, noise_k, cell_ctas, noise_res=None):
    """A proven-noise plan_def with explicit noise CTAs and cell residency (the shape planner
    computes both); ValueError for a non-positive count."""
    if not (isinstance(num_sms, int) and num_sms >= 1):
        raise ValueError("num_sms %r" % (num_sms,))
    if noise_k < 1 or cell_ctas < 1:
        raise ValueError("noise_k %r / cell_ctas %r must be >= 1" % (noise_k, cell_ctas))
    nr = noise_res or noise_resources(arch)
    nuse = cta_use(NOISE_BLOCK, nr["noise"]["regcount"], nr["noise"]["smem_static"])
    cuse = cta_use(block, regcount, smem)
    return {"block": block, "grid": grid, "regcount": regcount, "smem": smem, "num_sms": num_sms,
            "arch": arch, "cell_ctas_per_sm": cell_ctas,
            "cell_warps_per_smsp": cell_ctas * cuse["warps"] / float(SMSP_PER_SM),
            "noise_ctas_per_sm": noise_k, "noise_grid": noise_k * num_sms, "noise_block": NOISE_BLOCK,
            "noise_regcount": nr["noise"]["regcount"], "noise_smem": nr["noise"]["smem_static"],
            "noise_warps_per_smsp": noise_k * nuse["warps"] / float(SMSP_PER_SM),
            "noise_words": NOISE_WORDS, "noise_sha256": PINS[arch],
            "gate_timeout_ns": GATE_TIMEOUT_NS, "proof_output": None, "census_output": None}


def plan_def(block, grid, regcount, smem, num_sms, arch=DEFAULT_ARCH, noise_res=None):
    """The auto proven-noise launch of a cell on ``num_sms`` SMs: the cell's CTAs per SM, the
    most noise CTAs leaving them room (less MARGIN) and each one's resident warps per SMSP.
    ValueError when no noise CTA fits (the planner then pads smem or drops the shape)."""
    if not (isinstance(num_sms, int) and num_sms >= 1):
        raise ValueError("num_sms %r" % (num_sms,))
    lim = limits(arch)
    nr = noise_res or noise_resources(arch)
    nuse = cta_use(NOISE_BLOCK, nr["noise"]["regcount"], nr["noise"]["smem_static"])
    cuse = cta_use(block, regcount, smem)
    alone = fits(cuse, dict(lim))
    if alone < 1:
        raise ValueError("the cell's CTA (%d threads, %d registers, %d B shared) does not fit on an SM"
                         % (block, regcount, smem))
    per_sm = min(int(math.ceil(grid / float(num_sms))), alone)
    most = fits(nuse, take(dict(lim), cuse, per_sm))
    k = most - MARGIN if most > MARGIN else 0
    if k < 1:
        raise ValueError("no room for noise beside the cell: %d CTAs of %d threads at %d registers "
                         "(%d B shared) per SM leave room for %d noise CTAs (margin %d)"
                         % (per_sm, block, regcount, smem, most, MARGIN))
    resident = min(per_sm, fits(cuse, take(dict(lim), nuse, k)))
    return pdef_from(block, grid, regcount, smem, num_sms, arch,
                     noise_k=k, cell_ctas=resident, noise_res=nr)


def noise_runs(reps):
    """Runs to ask for ``reps`` proven launches: run 0, ``reps``, and NOISE_MARGIN more."""
    return reps + 1 + int(math.ceil(NOISE_MARGIN * reps))


def _scalar(v):
    return {"scalar": "int32", "value": int(v)}


def _outs(n_cell):
    """Noise output indexes for ``n_cell`` outputs: (buf, flag,
    census, proof at ``n_cell + 3``)."""
    return n_cell, n_cell + 1, n_cell + 2, n_cell + 3


def expected_words(pdef):
    """The proof words of a proven run: every noise CTA started and left, both gates saw all
    started and none left on every SM, no timeout."""
    g, n = int(pdef["noise_grid"]), int(pdef["num_sms"])
    if g < 1 or n < 1:
        raise ValueError("noise_grid %r / num_sms %r" % (pdef.get("noise_grid"), pdef.get("num_sms")))
    w = [0] * STATE_WORDS
    w[0], w[1], w[2], w[3], w[4], w[5] = g, g, GATE_IN_MAGIC, g, n, g
    w[6], w[7], w[8], w[9] = 0, n, 0, 0
    w[10], w[11], w[12] = GATE_OUT_MAGIC, g, 0
    return w


def stamp_seed(pdef):
    """The stamped reference's proof seed: ``expected_words`` as bytes."""
    raw = struct.pack("<%dI" % STATE_WORDS, *expected_words(pdef))
    return {"data_b64": base64.b64encode(raw).decode(), "encoding": "b64"}


def noise_outputs(proof_seed=None):
    """The four noise outputs (buf, flag, census, proof); ``proof_seed`` on a stamped reference."""
    proof = {"spec": "int32;n=%d" % STATE_WORDS,
             "seed": proof_seed or {"fill": "zeros"},
             "return": {"mode": "inline", "max_bytes": 4 * STATE_WORDS, "layout": "flat", "hash": False}}
    return [
        {"spec": "int32;n=%d" % NOISE_WORDS, "seed": {"fill": "zeros"}, "return": {"mode": "none", "hash": False}},
        {"spec": "int32;n=1", "seed": {"fill": "zeros"}, "return": {"mode": "none", "hash": False}},
        {"spec": "int32;n=%d" % CENSUS_WORDS, "seed": {"fill": "zeros"},
         "return": {"mode": "inline", "max_bytes": 4 * CENSUS_WORDS, "layout": "flat", "hash": False}},
        proof]


def proof_steps(pdef, k_noise, k_gate, buf, flag, census, proof):
    """The steps around the cell's: (arm, noise, gate0, gate1)."""
    noise = {"kernel": k_noise, "background": True, "grid": [pdef["noise_grid"], 1, 1],
             "block": [NOISE_BLOCK, 1, 1], "smem": 0, "clear_outputs": False,
             "params": [{"ptr": "output", "idx": buf}, {"ptr": "output", "idx": flag},
                        _scalar(NOISE_WORDS), {"ptr": "output", "idx": census},
                        {"ptr": "output", "idx": proof}]}

    def gate(phase):
        return {"kernel": k_gate, "grid": [1, 1, 1], "block": [32, 1, 1], "smem": 0, "clear_outputs": False,
                "params": [{"ptr": "output", "idx": proof}, {"ptr": "output", "idx": census},
                           _scalar(phase), _scalar(pdef["noise_grid"]), _scalar(pdef["num_sms"]),
                           _scalar(GATE_TIMEOUT_NS)]}
    return dict(gate(ARM_PHASE), sync=True), noise, gate(0), gate(1)


def _reads(step):
    return [g.get("name") for g in (step.get("globals") or []) if isinstance(g, dict) and g.get("op") == "read"]


def check_cell_globals(steps):
    """Refuse module-global reads keyed by step index (a symbol read twice keys as
    ``name#<step>``), which would stop the stamp and the proven item from comparing."""
    names = [n for st in steps for n in _reads(st)]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ValueError("module globals %s are read more than once: the stamp and the proven "
                         "item would key them by step index and not compare" % dup)


def attach(item, pdef, mod_b64, cell_steps):
    """Turn a cell item into a proven-noise item: noise outputs and kernels appended, the cell
    steps wrapped in (arm, noise, gate0, ..., gate1), ``background_stop`` on the flag, and every
    cell output plus the proof judged against the stamped reference."""
    rp = item.get("repeat")
    if not isinstance(rp, dict):
        raise ValueError("a proven-noise item needs repeat (the proof is judged per run)")
    if not isinstance(rp.get("reference"), dict) or not isinstance(rp["reference"].get("item"), int):
        raise ValueError("a proven-noise item names its stamped reference in repeat.reference")
    check_cell_globals(cell_steps)
    n_cell = len(item["outputs"])
    buf, flag, census, proof = _outs(n_cell)
    pdef["proof_output"], pdef["census_output"] = proof, census
    item["cubins"] = list(item["cubins"]) + [mod_b64, mod_b64]
    item["func_names"] = list(item["func_names"]) + ["noise", "gate"]
    item["outputs"] = list(item["outputs"]) + noise_outputs()
    arm, noise, g0, g1 = proof_steps(pdef, len(item["cubins"]) - 2, len(item["cubins"]) - 1,
                                     buf, flag, census, proof)
    cells = [dict(s, clear_outputs=False) for s in cell_steps]
    item["plan"] = {"steps": [arm, noise, g0, *cells, g1]}
    item["background_stop"] = {"output": flag}
    item["per_step_dispatch"] = False
    rp["outputs"] = list(range(n_cell)) + [proof]
    return item, proof, census


def stamp(item, pdef):
    """Turn a cell item into the stamped reference of ``pdef``: the cell alone with the proven
    item's outputs and the proof seeded with ``expected_words``, so a naming item counts every
    launch whose proof differs."""
    rp = item.get("repeat")
    if not isinstance(rp, dict):
        raise ValueError("a stamped reference needs repeat")
    if isinstance(rp.get("reference"), dict):
        raise ValueError("a stamped reference names no reference itself")
    check_cell_globals((item.get("plan") or {}).get("steps") or [])
    n_cell = len(item["outputs"])
    buf, flag, census, proof = _outs(n_cell)
    pdef["proof_output"], pdef["census_output"] = proof, census
    item["outputs"] = list(item["outputs"]) + noise_outputs(stamp_seed(pdef))
    rp["outputs"] = list(range(n_cell)) + [proof]
    return item, proof


def _per_out(rep, key, k):
    v = rep.get(key)
    if not isinstance(v, dict):
        return None
    x = v.get(str(k), v.get(k))
    if isinstance(x, bool) or not isinstance(x, int):
        return None
    return x


def output_words(r, idx):
    """The flat uint32 words of an inline output of a result, or None."""
    import zlib
    outs = r.get("outputs") if isinstance(r, dict) else None
    if not isinstance(outs, list) or len(outs) <= idx:
        return None
    o = outs[idx]
    try:
        if isinstance(o, dict):
            data = o.get("data_b64") or o.get("data")
            if not data:
                return None
            raw = base64.b64decode(data)
            if "zlib" in (o.get("encoding") or ""):
                raw = zlib.decompress(raw)
        else:
            raw = base64.b64decode(o)
    except Exception:  # noqa: BLE001
        return None
    n = len(raw) // 4
    return list(struct.unpack("<%dI" % n, raw[:4 * n]))


def explain(words, pdef=None):
    """What a proof word list says went wrong ([] = the proven words)."""
    w = list(words or [])
    if len(w) < 13:
        return ["the proof words did not come back"]
    expect, nsm = w[3], w[4]
    bad = []
    if w[2] != GATE_IN_MAGIC:
        bad.append("gate(0) never ran")
    if w[10] != GATE_OUT_MAGIC:
        bad.append("gate(1) never ran")
    if expect < 1 or nsm < 1:
        bad.append("no noise CTAs / SMs recorded")
    if w[9]:
        bad.append("gate(0) timed out: %d of %d noise CTAs started" % (w[5], expect))
    if w[5] != expect:
        bad.append("%d of %d noise CTAs had started when the cell launched" % (w[5], expect))
    if w[6] or w[12]:
        bad.append("noise CTAs left before the cell ended (%d at launch, %d after it)" % (w[6], w[12]))
    if w[7] != nsm or w[8]:
        bad.append("noise on %d of %d SMs (%d census entries past the SM count)" % (w[7], nsm, w[8]))
    if w[11] != expect or w[0] != expect or w[1] != expect:
        bad.append("started / left counts %d / %d / %d, expected %d" % (w[11], w[0], w[1], expect))
    if pdef is not None and (expect != pdef.get("noise_grid") or nsm != pdef.get("num_sms")):
        bad.append("the proof ran %d noise CTAs on %d SMs, the launch asked %s on %s"
                   % (expect, nsm, pdef.get("noise_grid"), pdef.get("num_sms")))
    if w[13]:
        bad.append("%d of %d SMs did not host exactly %s noise CTAs (the planned cell residency "
                   "beside them is not guaranteed)" % (w[13], nsm, expect // nsm if nsm else "?"))
    if any(w[14:]):
        bad.append("words past the gates' are not zero")
    return bad


def check_ref(ref, pdef, proof_out):
    """None when ``ref`` is the stamped reference of ``pdef``, else why."""
    if not isinstance(ref, dict):
        return "no stamped reference result"
    if "error" in ref and "repeat" not in ref:
        return "the stamped reference failed: %s" % str(ref.get("error"))[:160]
    w = output_words(ref, proof_out)
    if w != expected_words(pdef):
        return "the reference's proof output is not the stamp of this plan (%s)" % (
            "missing" if w is None else "words %s" % w[:13])
    return None


def check_proof(r, pdef, ref, proof_out, min_proven=None, ref_index=None):
    """The noise proof of result ``r`` against its stamped reference: {"proven", "why", "runs",
    "unproven_runs", "proven_runs", "min_proven", "run0", ...}; proven means runs - unproven >=
    min_proven (default runs - 1)."""
    out = {"proven": False, "why": None}
    rep = r.get("repeat") if isinstance(r, dict) else None
    if not isinstance(rep, dict):
        out["why"] = "no repeat in the result"
        return out
    if not isinstance(pdef, dict):
        out["why"] = "no plan_def: the proof cannot be checked"
        return out
    judged = sorted(int(j) for j in rep.get("judged") or [])
    if proof_out not in judged:
        out["why"] = "the proof output was not judged: no per-launch proof"
        return out
    runs = rep.get("runs")
    if isinstance(runs, bool) or not isinstance(runs, int) or runs < 1:
        out["why"] = "no run count (runs %r)" % (runs,)
        return out
    wrong = _per_out(rep, "wrong_runs", proof_out)
    echoed = (rep.get("reference") or {}).get("item") if isinstance(rep.get("reference"), dict) else None
    out.update({"runs": runs, "noise_ctas": pdef.get("noise_grid"), "sms": pdef.get("num_sms"),
                "unstable_runs": _per_out(rep, "unstable_runs", proof_out), "reference_item": echoed})
    if wrong is None:
        out["why"] = ("no per-output wrong_runs for the proof: nothing counted the launches "
                      "without the proof")
        return out
    if ref_index is not None and echoed != ref_index:
        out["why"] = "the result compared against item %r, not the stamped reference %r" % (echoed, ref_index)
        return out
    bad_ref = check_ref(ref, pdef, proof_out)
    if bad_ref:
        out["why"] = bad_ref
        return out
    w0 = output_words(r, proof_out)
    run0_ok = w0 == expected_words(pdef)
    out["run0"] = {"proven": run0_ok, "words": (w0 or [])[:13],
                   "why": None if run0_ok else "; ".join(explain(w0, pdef))}
    need = runs - 1 if min_proven is None else int(min_proven)
    out.update({"unproven_runs": wrong, "proven_runs": runs - wrong, "min_proven": need})
    if not run0_ok and wrong < 1:
        out["why"] = "run 0's proof words are not the stamp, yet the GPU counted no wrong run"
        return out
    if runs - wrong < max(need, 1):
        out["why"] = "%d of %d launches proved the overlap, %d asked" % (runs - wrong, runs, max(need, 1))
        return out
    out["proven"] = True
    return out


def census_of(r, census_out, num_sms=None):
    """Run 0's noise CTAs per SM: {sms, min, max, total, missing}."""
    w = output_words(r, census_out)
    if not w:
        return {"error": "no census"}
    n = num_sms or sum(1 for x in w if x)
    head = w[:n]
    return {"sms": sum(1 for x in w if x), "min": min(head) if head else 0, "max": max(w) if w else 0,
            "total": sum(w), "missing": [i for i, x in enumerate(head) if not x][:16]}
