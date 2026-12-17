"""The bench suite's task model: a `kbox climb` task as bench.py judges it, its input bytes,
variants, reference and compare. No GPU."""
from __future__ import annotations

import hashlib
import importlib.util
import os
import re

import numpy as np

from rsi_core.l2_policy import l2_state
from kerneltools.climb import roofs

HERE = os.path.dirname(os.path.abspath(__file__))
ARCH = "sm_120a"
ELEM_BYTES = {"f32": 4, "f64": 8, "i32": 4, "u32": 4, "i64": 8, "u64": 8,
              "f16": 2, "bf16": 2, "i16": 2, "u16": 2, "i8": 1, "u8": 1}
FLOATS = ("f32", "f64", "f16", "bf16")
# `kbox climb` peak rows for sm_120a (GB/s): the Server Edition's NVML memory clock (12481 MHz x 2
# x 512 bits) and a matched copy's marginal rate.
PEAK_BW = {"gddr7": 1597.6, "copy": 1500.0}
VARIANT_BASES = ("randn", "rand", "neg", "abs", "zeros", "ones")
_NUM = r"(?:eps|[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)"
VARIANT_RE = re.compile(rf"^\s*(?P<base>[a-z]+)\s*(?:\*\s*(?P<ssign>-)?\s*(?P<scale>{_NUM}))?"
                        rf"\s*(?:(?P<osign>[-+])\s*(?P<off>{_NUM}))?\s*$")
EPS = 2.0 ** -23
# Outputs are filled with this word before a checked launch: a NaN in every float width.
POISON = 0xFFFFFFFF
JUDGE_FILES = ("task.toml", "ref.py")
# Fills drawn from a seed: a task must write a seed on each, so a run's salt can move it.
RANDOM_INITS = ("randn", "randbytes", "rand", "perm", "randint", "e4m3_randn",
                "e4m3_randn_scales", "e4m3_uniform", "e2m1_randn",
                "e2m1_randn_scales", "e2m1_uniform", "q2_randn",
                "q2_randn_scales", "q2_uniform", "ue8m0", "e5m2",
                "nvfp4_randn", "nvfp4_randn_scales", "e4m3_f32_randn",
                "e4m3_f32_randn_scales", "u4_awq", "u4_awq_scales",
                "u4_awq_zeros")
# A variant keeps the quantized fills' format (AWQ scales and zeros are bf16, fp8 scales f32).
QUANT_INITS = RANDOM_INITS[RANDOM_INITS.index("e4m3_randn"):]


class TaskError(ValueError):
    pass


class Arg:
    def __init__(self, index, kind, name, spec, vary, role=None, shape=None):
        self.index, self.kind, self.name, self.spec = index, kind, name, spec
        self.vary = vary
        self.elem = spec.get("elem")
        self.count = spec.get("count")
        self.role = role or ("scalar" if kind == "scalar" else "input")
        self.shape = shape

    @property
    def nbytes(self) -> int:
        return self.count * ELEM_BYTES[self.elem] if self.kind == "buffer" else 0


class Shape:
    def __init__(self, name, params, grid, block, smem, args, target, check="all",
                 sol=None, variant_args=None, compare=None, cooperative=False):
        self.name, self.params = name, params
        self.grid, self.block, self.smem = grid, block, smem
        self.cooperative = bool(cooperative)
        self.args, self.target, self.check = args, target, check
        self.sol = dict(sol or {})
        self.variant_args = dict(variant_args or {})
        self.compare = dict(compare or {})

    def args_spec(self, salt: int = 0) -> list:
        out = []
        for a in self.args:
            spec = dict(a.spec)
            if salt and "seed" in spec:
                spec["seed"] = salted_seed(spec["seed"], salt)
                spec.pop("fill_sha256", None)   # a digest of other bytes
                spec.pop("fill_digest", None)
            out.append(spec)
        return out

    def buf_index(self) -> dict:
        out, k = {}, 0
        for a in self.args:
            if a.kind == "buffer":
                out[a.index] = k
                k += 1
        return out


class Task:
    """A task as bench.py judges it: `kbox climb`'s loader plus the suite's rules (name is the
    directory, arch is the suite's, every random fill states its seed, no input is a `fast`
    tile)."""

    def __init__(self, path: str):
        from kernelbox.climb import task as ct
        self.dir = os.path.abspath(path)
        f = os.path.join(self.dir, "task.toml")
        try:
            t = ct.load_task(self.dir)
        except ct.TaskError as e:
            raise TaskError(f"{f}: {e}") from None
        self.climb = t
        self.raw = t.raw
        self.name, self.summary = t.name, t.summary
        self.arch, self.entry = t.arch, t.entry
        self.holdout = t.holdout
        if not self.summary:
            raise TaskError(f"{f}: needs a summary")
        if self.name != os.path.basename(self.dir):
            raise TaskError(f"{f}: name {self.name!r} is not the directory name")
        if self.arch != ARCH:
            raise TaskError(f"{f}: arch {self.arch!r}; this suite is {ARCH}")
        # A plan's resolver fills in a missing seed, so read the bindings as written.
        raw = t.raw
        where = [("[args]", raw.get("args") or {})]
        where += [(f"[shapes.{n}] args", (sh or {}).get("args") or {})
                  for n, sh in (raw.get("shapes") or {}).items()]
        for v in ((raw.get("task") or {}).get("check") or {}).get(
                "input_variants") or []:
            if isinstance(v, dict):
                where.append((f"variant {v.get('name', v.get('variant'))!r} args",
                              v.get("args") or {}))
        for w, binds in where:
            for nm, b in binds.items():
                if isinstance(b, dict) and b.get("fill") in RANDOM_INITS \
                        and "seed" not in b:
                    raise TaskError(f"{f}: {w}: {nm}: a random fill "
                                    f"({b['fill']}) needs a seed, so every "
                                    "run can reseed it")
        self.shapes = []
        for s in t.shapes:
            ln = ct.launch_of(s, {}, t.num_sms)
            args = []
            for a in s.args:
                what = f"{self.name}: shape {s.name!r}: args[{a.index}] ({a.name})"
                if a.kind == "tensor_map":
                    raise TaskError(f"{what}: a CUtensorMap parameter; the "
                                    "bench suite takes buffers and scalars only")
                if a.kind == "buffer":
                    if a.spec.get("fast") not in (None, False, "mix") \
                            and a.role != "output":
                        # ("mix" has no period: seed_patterns MIX FILLS.)
                        raise TaskError(f"{what}: `fast` tiles an input (it "
                                        "repeats every tile), which a kernel can "
                                        "exploit; draw it in full")
                    if a.spec.get("init") in RANDOM_INITS and "seed" not in a.spec:
                        raise TaskError(f"{what}: a random fill ({a.spec['init']}) "
                                        "needs a seed, so every run can reseed it")
                args.append(Arg(a.index, a.kind, a.name, dict(a.spec), a.vary,
                                role=a.role, shape=a.shape))
            self.shapes.append(Shape(s.name, dict(s.params), ln["grid"], ln["block"],
                                     ln["smem"], args, bool(s.target), s.check,
                                     sol=s.sol, variant_args=s.variant_args,
                                     compare=s.compare, cooperative=s.cooperative))
        self.nargs = len(self.shapes[0].args)
        ck = t.check
        mod, _, fn = ck.reference.partition(":")
        self.ref_file, self.ref_fn = os.path.join(self.dir, mod), fn
        self.outputs = list(ck.outputs)
        self.inout = list(ck.inout)
        self.atol, self.rtol = list(ck.atol), list(ck.rtol)
        self.max_bad_frac = list(ck.max_bad_frac)
        self.variants = list(ck.input_variants)
        self.variant_specs = dict(ck.variant_specs)
        self.variant_tol = dict(ck.variant_tol)
        # Checks launch twice from the same state and must write the same bytes.
        self.deterministic = bool(ck.deterministic)
        self.sol = dict(t.sol)
        pk = self.sol.get("peak_bw", "gddr7")
        if not (pk in PEAK_BW or (isinstance(pk, (int, float)) and pk > 0)):
            raise TaskError(f"{f}: sol peak_bw {pk!r}: {sorted(PEAK_BW)} or GB/s")
        for sh in self.shapes:
            if not sh.sol.get("bytes", 0) > 0:
                raise TaskError(f"{f}: sol bytes is not positive at {sh.name}")
        pf = self.sol.get("peak_flops")
        if pf is not None and pf not in roofs.PEAK_KEYS:
            raise TaskError(f"{f}: sol peak_flops {pf!r}: one of {sorted(roofs.PEAK_KEYS)}")
        ra = self.sol.get("resident_args", [])
        if not isinstance(ra, list) or not all(isinstance(n, str) for n in ra):
            raise TaskError(f"{f}: sol resident_args must list arg names")
        if ra and not any(k in sh.sol for sh in self.shapes for k in roofs.KINDS):
            raise TaskError(f"{f}: sol resident_args without byte kinds")
        for sh in self.shapes:
            split = self.sol_split(sh)
            if split is None:
                continue
            args = {a.name: (a.nbytes, a.role if a.role != "scratch" else "input")
                    for a in sh.args if a.kind == "buffer"}
            probs = roofs.check_split(split, self.sol_bytes(sh), args, ra)
            if probs:
                raise TaskError(f"{f}: sol at {sh.name}: " + "; ".join(probs))
        self.timing = dict(t.timing)
        try:
            l2_state(self.timing)
        except ValueError as e:
            raise TaskError(f"{f}: timing {e}") from None
        self.nvcc_flags = list(t.build["nvcc_flags"])

    def digests(self, sol_path: str | None = None) -> dict:
        """sha256 of task.toml, the reference and sol.json, and the task's identity."""
        from kernelbox.climb import task as ct
        out = {}
        for name, p in [(n, os.path.join(self.dir, n)) for n in JUDGE_FILES] + [
                ("sol.json", sol_path or os.path.join(HERE, "sm120", "sol.json"))]:
            if name == "ref.py":
                p = self.ref_file
            try:
                with open(p, "rb") as fh:
                    out[name] = hashlib.sha256(fh.read()).hexdigest()
            except OSError:
                out[name] = None
        out["task.identity"] = ct.identity_sha256(self.climb)
        return out

    def variant_spec(self, name: str) -> dict:
        return self.variant_specs.get(name) or {"variant": name}

    def tol(self, k: int, variant: str) -> tuple:
        vt = self.variant_tol.get(variant) or {}
        at, rt = vt.get("atol", self.atol[k]), vt.get("rtol", self.rtol[k])
        at = at[k] if isinstance(at, list) else at
        rt = rt[k] if isinstance(rt, list) else rt
        return float(at), float(rt), self.max_bad_frac[k]

    def sol_bytes(self, sh: Shape) -> float:
        return float(sh.sol["bytes"])

    def sol_flops(self, sh: Shape) -> float:
        return float(sh.sol.get("flops", 0))

    def sol_split(self, sh: Shape) -> dict | None:
        if not any(k in sh.sol for k in roofs.KINDS):
            return None
        return {k: float(sh.sol.get(k, 0)) for k in roofs.KINDS}

    @property
    def l2(self) -> str:
        return l2_state(self.timing)

    def curve(self, sh: Shape) -> str:
        """Which measured speed-of-light curve matches this task's traffic."""
        outb = sum(sh.args[o].nbytes for o in self.outputs)
        return roofs.legacy_curve(bool(self.inout), outb, self.sol_bytes(sh))

    def reference(self, name: str | None = None):
        """The reference function, or the builder ``name`` from the same file."""
        spec = importlib.util.spec_from_file_location(
            f"bench_ref_{self.name}", self.ref_file)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fn = getattr(mod, name or self.ref_fn, None)
        if not callable(fn):
            raise TaskError(f"{self.ref_file}: no function {name or self.ref_fn!r}")
        return fn


def parse_variant(text: str) -> tuple:
    m = VARIANT_RE.match(text or "")
    if not m or m.group("base") not in VARIANT_BASES:
        raise TaskError(f"{text!r} is not a variant: BASE[*SCALE][+OFFSET], BASE "
                        f"one of {VARIANT_BASES}")

    def num(s):
        return EPS if s == "eps" else float(s)
    scale = offset = None
    if m.group("scale"):
        scale = num(m.group("scale")) * (-1 if m.group("ssign") else 1)
    if m.group("off"):
        offset = num(m.group("off")) * (-1 if m.group("osign") == "-" else 1)
    return m.group("base"), scale, offset


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(x: np.ndarray) -> np.ndarray:
    from kerneltools import seed_patterns as sp
    return sp.bf16_bits_from_f32(np.ascontiguousarray(x, dtype=np.float32))


def decode(raw: bytes, elem: str) -> np.ndarray:
    """Widen floats and integers to 64 bits, keeping u64 unsigned."""
    from kernelbox.climb import variants
    return variants.decode(raw, elem)


def ref_array(a: Arg, raw: bytes) -> np.ndarray:
    """What ref.py receives for a buffer: floats (bf16, f16) as float32,
    every other elem in its own dtype."""
    if a.elem in ("bf16", "f16"):
        return decode(raw, a.elem).astype(np.float32)
    from kerneltools import seed_patterns as sp
    return np.frombuffer(raw, sp.ELEMS[a.elem][0]).copy()


# AWQ triples drawn so far, most recent last, up to AWQ_MEMO_BYTES: shapes and variants share
# weights, and each part's own expansion would draw the whole triple again (1 GB of weights is ~6 G
# normal draws, three times over).
_AWQ_MEMO: dict = {}
AWQ_MEMO_BYTES = 3 << 30


def seed_bytes(entry: dict, index: int) -> bytes:
    """The bytes the worker seeds ``entry`` with, expanded by the worker's own module."""
    from kernelbox import remote_run as rr
    from kerneltools import seed_patterns as sp
    rec = rr.buffer_seed(entry, index)
    n = entry["count"] * ELEM_BYTES[entry["elem"]]
    if "fill" in rec:
        return bytes(n)
    if rec.get("pattern") in sp.AWQ_PATTERNS and not rec.get("fast"):
        key = sp.awq_triple_key(rec, nbytes=n)
        parts = _AWQ_MEMO.pop(key, None) or sp.awq_triple_bytes(key)
        _AWQ_MEMO[key] = parts
        while sum(len(b) for t in _AWQ_MEMO.values() for b in t.values()) \
                > AWQ_MEMO_BYTES and len(_AWQ_MEMO) > 1:
            _AWQ_MEMO.pop(next(iter(_AWQ_MEMO)))
        raw = parts[rec["pattern"]]
        if len(raw) != n:
            raise TaskError(f"args[{index}]: the AWQ triple's {rec['pattern']} is "
                            f"{len(raw)} bytes, the buffer {n}")
        from rsi_core import digest as _dg
        if _dg.recipe_digest(rec) is not None:
            # The memo's bytes are held to the recipe's digest, as expand holds its own.
            label = f"args[{index}]"
            sp.check_digest(rec, _dg.of_bytes(raw, sp.digest_alg(rec, label=label)),
                            label=label)
        return raw
    return sp.expand(rec, nbytes=n)


def salted_seed(seed: int, salt: int) -> int:
    if not salt:
        return seed
    d = hashlib.sha256(f"{seed}|{salt}".encode()).digest()
    return int.from_bytes(d[:4], "little") % ((1 << 31) - 3) + 2


def variant_seed(task: str, shape: str, vi: int, arg, salt: int = 0) -> int:
    key = f"{task}|{shape}|{vi}|{arg}" + (f"|{salt}" if salt else "")
    d = hashlib.sha256(key.encode()).digest()
    return int.from_bytes(d[:4], "little") % ((1 << 31) - 3) + 2


def _pair_key(e: dict, index: int):
    """A quantized pair half's stream key as written (``pair<seed>.<pair>``), or None; see
    ``kernelbox.climb.variants._seed_key``."""
    from kerneltools import seed_patterns as sp
    from kernelbox import remote_run as rr
    if e.get("init") not in sp.PAIRED:
        return None
    pair = (e.get("fill_params") or {}).get("pair")
    if pair is None:
        pair = rr.fill_salt(e["init"], e, index)
    return f"pair{int(e.get('seed', 1))}.{int(pair)}"


def variant_bytes(a: Arg, variant: str, seed: int) -> bytes:
    """A float buffer's bytes under ``variant``, as `kbox climb` makes them: a fresh fill, then
    |x|, -x, *SCALE and +OFFSET in the buffer's float width, rounded back once."""
    base, scale, offset = parse_variant(variant)
    e = {"kind": "buffer", "elem": a.elem, "count": a.count}
    s = 1.0 if scale is None else scale
    o = 0.0 if offset is None else offset
    if base == "zeros":
        if o:
            e.update(init="constant", value=o)
        else:
            e.update(init="zero")
        return seed_bytes(e, a.index)
    if base == "ones":
        e.update(init="constant", value=1.0 * s + o)
        return seed_bytes(e, a.index)
    e.update(init="rand" if base == "rand" else "randn", seed=seed)
    from kernelbox.climb.variants import variant_fast
    e.pop("fast", None)
    fast = variant_fast(a.spec, e["init"])
    if fast is not None:
        e["fast"] = fast
    raw = seed_bytes(e, a.index)
    if base in ("randn", "rand") and scale is None and offset is None:
        return raw
    if a.elem == "f64":
        v = np.frombuffer(raw, np.float64).copy()
        sv, ov = np.float64(s), np.float64(o)
    else:
        v = decode(raw, a.elem).astype(np.float32)
        sv, ov = np.float32(s), np.float32(o)
    if base in ("neg", "abs"):
        v = np.abs(v)
    if base == "neg":
        v = -v
    if scale is not None:
        v = v * sv
    if offset is not None:
        v = v + ov
    if a.elem == "bf16":
        return f32_to_bf16(v).tobytes()
    if a.elem == "f16":
        return v.astype(np.float16).tobytes()
    return v.tobytes()


def variant_names(task: Task) -> list:
    return ["args"] + task.variants


def host_inputs(task: Task, sh: Shape, vi: int, salt: int = 0, raws: dict | None = None,
                built: dict | None = None, recipes: dict | None = None):
    """(ref args, {arg index: bytes to upload}, {arg index: sha256 of a worker-filled input})
    for variant ``vi`` under ``salt``. The sha256s are checked against the worker's seed echo,
    so the reference provably saw the kernel's inputs. ``raws`` receives every input's bytes,
    ``built`` each built input's sha256; with ``recipes``, a rebound pattern fill goes there as
    the entry the worker expands instead of being uploaded."""
    from kernelbox.climb import variants as cva
    name = variant_names(task)[vi]
    vs = task.variant_spec(name) if vi else {}
    grammar = vs.get("variant")
    targets = set(vs["inputs"]) if vs.get("inputs") is not None else None
    rebound = sh.variant_args.get(name) or {} if vi else {}
    spec = sh.args_spec(salt)
    args, upload, shas = [], {}, {}
    raws = {} if raws is None else raws
    for a in sh.args:
        if a.kind == "scalar":
            args.append(a.spec["value"])
            continue
        if a.role == "output":
            args.append(None)
            continue
        seed = variant_seed(task.name, sh.name, vi, a.index, salt)
        if a.index in rebound:
            # The halves of a quantized pair share one variant seed, keyed as kbox climb keys them.
            e = dict(rebound[a.index])
            key = _pair_key(e, a.index)
            if key is not None:
                seed = variant_seed(task.name, sh.name, vi, key, salt)
            e.pop("fill_sha256", None)
            e.pop("fill_digest", None)
            if "seed" in e or e.get("init") in RANDOM_INITS:
                e["seed"] = seed
            raw = seed_bytes(e, a.index)
            from kernelbox import remote_run as rr
            if recipes is not None and "fill" not in rr.buffer_seed(e, a.index):
                # A zero fill has no recipe and no echo: it is uploaded.
                recipes[a.index] = e
                shas[a.index] = hashlib.sha256(raw).hexdigest()
            else:
                upload[a.index] = raw
        elif vi and grammar and a.vary and a.elem in FLOATS \
                and a.spec.get("init") not in QUANT_INITS \
                and (targets is None or a.name in targets):
            raw = variant_bytes(a, grammar, seed)
            upload[a.index] = raw
        else:
            raw = seed_bytes(spec[a.index], a.index)
            from kernelbox import remote_run as rr
            if a.role != "scratch" and "fill" not in rr.buffer_seed(spec[a.index], a.index):
                # A zero fill echoes no sha256; a scratch buffer is the kernel's own.
                shas[a.index] = hashlib.sha256(raw).hexdigest()
        raws[a.index] = raw
        args.append(None if a.role == "scratch" else ref_array(a, raw))
    if vs.get("build"):
        try:
            made = cva.run_builder(task.reference(vs["build"]), vs["build"], list(args),
                                   sh.params, build_rng(task.name, sh.name, vi, salt),
                                   sh, f"{task.name}: shape {sh.name}, variant {name}")
        except cva.BuildError as e:
            raise TaskError(str(e)) from None
        for i, raw in made.items():
            upload[i] = raws[i] = raw
            shas.pop(i, None)
            if recipes is not None:
                recipes.pop(i, None)      # the built bytes replace the rebound fill
            args[i] = ref_array(sh.args[i], raw)
            if built is not None:
                built[i] = hashlib.sha256(raw).hexdigest()
    return args, upload, shas


def build_rng(task: str, shape: str, vi: int, salt: int = 0) -> np.random.Generator:
    """A builder variant's generator, fresh every run, so a kernel cannot predict it."""
    d = hashlib.sha256(f"{task}|{shape}|{vi}|build|{salt}".encode()).digest()
    return np.random.default_rng(int.from_bytes(d[:8], "little"))


def host_case(task: Task, sh: Shape, vi: int, salt: int = 0):
    args, upload, _ = host_inputs(task, sh, vi, salt)
    return args, upload


def run_reference(task: Task, sh: Shape, args: list) -> list:
    return run_reference_alts(task, sh, args)[0]


def run_reference_alts(task: Task, sh: Shape, args: list) -> list:
    """Every alternative the reference gives (``{"any_of": [...]}``), each in ``outputs`` order."""
    from kernelbox.climb import refcheck as rc
    try:
        alts = rc.reference_alternatives(task.reference()(args, dict(sh.params)))
        return [list(rc.reference_outputs(sh, task.outputs, outs).values()) for outs in alts]
    except rc.RefError as e:
        raise TaskError(f"{task.name}: shape {sh.name}: {e}") from None


def compare(raw: bytes, elem: str, want: np.ndarray, *, atol: float, rtol: float,
            max_bad_frac: float = 0.0) -> dict:
    """`kbox climb`'s compare: integers exactly; floats NaN for NaN, the same infinity, else |got -
    want| <= atol + rtol * |want|.

    ``max_bad_frac`` forgives that share of near misses, never a poisoned element: a u8 (FP8)
    code one step off with the same sign, another integer inside the reference's range (a
    near-tie swapped two ids), a finite float within max(|want|, tol). ``far`` counts the
    unforgivable wrong elements."""
    from kernelbox.climb import refcheck as rc
    got = decode(raw, elem)
    n = got.size
    want = rc.flat_reference(want, n)
    eb = ELEM_BYTES[elem]
    pat = np.frombuffer(POISON.to_bytes(4, "little") * 2, np.uint8)[:eb]
    pmask = np.all(np.frombuffer(raw, np.uint8).reshape(-1, eb) == pat, axis=1)
    poisoned = int(pmask.sum())
    if elem not in FLOATS:
        bad, diff = rc.integer_difference(got, want)
        if elem == "u8":
            # 0x7F / 0xFF are the e4m3 NaNs: never a rounding tie
            near = ((diff <= 1) & (((got ^ want) & 0x80) == 0)
                    & ((got & 0x7F) != 0x7F))
        elif n:
            near = (got >= want.min()) & (got <= want.max())
        else:
            near = np.ones(n, dtype=bool)
    else:
        wn, wi = np.isnan(want), np.isinf(want)
        fin = ~(wn | wi)
        with np.errstate(invalid="ignore", over="ignore"):
            diff = np.abs(got - want)
            tol = atol + rtol * np.abs(want)
            ok = np.zeros(n, dtype=bool)
            ok[wn] = np.isnan(got[wn])
            ok[wi] = got[wi] == want[wi]
            ok[fin] = np.isfinite(diff[fin]) & (diff[fin] <= tol[fin])
            near = fin & np.isfinite(diff) & (diff <= np.maximum(np.abs(want), tol))
        bad = ~ok | pmask
    near &= bad & ~pmask
    nbad, nnear = int(bad.sum()), int(near.sum())
    far = nbad - nnear
    fm = np.isfinite(diff)
    out = {"ok": n > 0 and far == 0 and nnear <= int(max_bad_frac * n), "bad": nbad,
           "far": far, "n": int(n), "poisoned": poisoned,
           "max_abs": float(diff[fm].max()) if fm.any() else 0.0}
    if nbad:
        i = int(np.argmax(bad & ~near)) if far else int(np.argmax(bad))
        out["first_bad"] = {"index": i, "got": got[i].item(), "want": want[i].item()}
    return out
