"""gen_plans.py's building blocks: bundled sources (Src), value generators, the Plan model and
the dev/cuda file helper. gen_plans.py puts src/ and this directory on sys.path first."""
import json
import os
import re
import struct

from lineinfo_split.abi import eval_dim, eval_dim_csv, resolve_dims

HERE = os.path.dirname(os.path.abspath(__file__))
PLANS_DIR = os.path.join(HERE, "plans")
INVENTORY = os.path.join(PLANS_DIR, "inventory.json")
MANIFEST = os.path.join(PLANS_DIR, "manifest.json")
DEV = "llmc-dev-cuda"
TRAIN = "llmc-train"

# The GPU the plans were verified on: SM arithmetic that sizes a buffer or scalar needs a
# number; a grid alone uses the symbolic "N*num_sms" and follows the GPU that runs it.
B300_SMS = 148
B300_THREADS_PER_SM = 2048
# the run's ceiling on all buffers of one launch (KSCOPE_RUN_MAX_TOTAL_BYTES)
RUN_MAX_TOTAL_BYTES = 2 << 30

ELEM_BYTES = {"float": 4, "__nv_bfloat16": 2, "int": 4, "int4": 4,
              "unsigned int": 4, "long": 8, "unsigned long": 8}


class GenError(Exception):
    pass


class Src:
    """One bundled llm.c source file."""

    def __init__(self, root, rel):
        self.rel = rel
        with open(os.path.join(root, rel), encoding="utf-8") as f:
            self.lines = f.read().split("\n")

    @staticmethod
    def _holds(text, needle):
        # "^" anchors at line start: a host launcher can share its kernel's name.
        if needle.startswith("^"):
            return text.startswith(needle[1:])
        return needle in text

    def line(self, needle, after=None):
        """The 1-based line holding ``needle``: the only one, or the first after ``after``."""
        lo = self.line(after) if after is not None else 0
        hits = [i + 1 for i in range(lo, len(self.lines))
                if self._holds(self.lines[i], needle)]
        if not hits:
            raise GenError(f"{self.rel}: no line holds {needle!r}"
                           + (f" after {after!r}" if after else ""))
        if after is None and len(hits) > 1:
            raise GenError(f"{self.rel}: {needle!r} is on lines {hits}; "
                           "anchor it with after=")
        return hits[0]

    def at(self, needle, after=None):
        return f"{self.rel}:{self.line(needle, after)}"

    def span(self, first, last, after=None):
        a = self.line(first, after)
        b = self.line(last, after=first) if after is None else \
            self._after_line(last, a)
        return f"{self.rel}:{a}-{b}"

    def _after_line(self, needle, lineno):
        for i in range(lineno - 1, len(self.lines)):
            if self._holds(self.lines[i], needle):
                return i + 1
        raise GenError(f"{self.rel}: no line holds {needle!r} after {lineno}")


_SRC = {}


def src(bundle, rel):
    key = (bundle, rel)
    if key not in _SRC:
        _SRC[key] = Src(os.path.join(HERE, bundle), rel)
    return _SRC[key]


class Hex(int):
    """An int written in hex (a memset byte pattern reads better that way)."""


def f32(x):
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32s(x):
    """The shortest decimal that reads back as the same float32."""
    t = f32(x)
    if t == 0.0:
        return "0.0"
    s = repr(t)
    for d in range(1, 10):
        s = f"{t:.{d}g}"
        if f32(float(s)) == t:
            break
    if "e" not in s and "." not in s:
        s += ".0"
    return s


def randn(n, seed, salt):
    return {"fill": "randn", "n": n, "seed": seed, "salt": salt, "fast": True}


def rand(n, seed, salt):
    return {"fill": "rand", "n": n, "seed": seed, "salt": salt}


def zero(n):
    return {"fill": "zero", "n": n}


def seq(n, wrap):
    return {"fill": "seq", "n": n, "wrap": int(wrap)}


def const(n, value):
    return {"fill": "constant", "n": n, "value": float(value)}


def bits(n, value):
    return {"fill": "bits", "n": n, "value": Hex(value)}


def _tv(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, Hex):
        return f"0x{int(v):08X}"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return f32s(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{k} = {_tv(x)}" for k, x in v.items()) \
            + " }"
    if isinstance(v, list):
        if len(v) <= 3:
            return "[" + ", ".join(_tv(x) for x in v) + "]"
        rows = [", ".join(_tv(x) for x in v[i:i + 32])
                for i in range(0, len(v), 32)]
        return "[\n  " + ",\n  ".join(rows) + ",\n]"
    raise GenError(f"no TOML spelling for {v!r}")


_NAME = re.compile(r"[A-Za-z_]\w*")


_FUNCS = {"ceil_div", "min", "max"}


def _names(v):
    if isinstance(v, str):
        return {m for m in _NAME.findall(v) if m not in _FUNCS
                and m != "num_sms"}
    if isinstance(v, dict):
        out = set()
        for k in ("n",):
            if k in v:
                out |= _names(v[k])
        return out
    if isinstance(v, (list, tuple)):
        out = set()
        for x in v:
            out |= _names(x)
        return out
    return set()


_COL = 46


_WIDTH = 100


class Plan:
    """One kernel's plan: header notes, [dims], launch geometry, [args]."""

    def __init__(self, project, target, kernel, targs=None):
        self.project, self.target, self.kernel = project, target, kernel
        self.targs = tuple(targs) if targs else ()
        self.head = []
        self.dims = {}
        self.geom = {}
        self.args = {}

    def note(self, text):
        self.head.append(text)
        return self

    def dim(self, name, value, why=""):
        if name in self.dims:
            raise GenError(f"{self.label}: dim {name} set twice")
        self.dims[name] = (value, why)
        return self

    def grid(self, value, why=""):
        self.geom["grid"] = (value, why)
        return self

    def block(self, value, why=""):
        self.geom["block"] = (value, why)
        return self

    def smem(self, value, why=""):
        self.geom["smem"] = (value, why)
        return self

    def arg(self, name, value, why=""):
        if name in self.args:
            raise GenError(f"{self.label}: arg {name} set twice")
        self.args[name] = (value, why)
        return self

    @property
    def label(self):
        t = f"<{', '.join(self.targs)}>" if self.targs else ""
        return f"{self.project} / {self.target} / {self.kernel}{t}"

    def _used_dims(self):
        need = set()
        for v, _ in list(self.geom.values()) + list(self.args.values()):
            need |= _names(v)
        order = list(self.dims)
        grew = True
        while grew:
            grew = False
            for n in list(need):
                if n in self.dims:
                    for m in _names(self.dims[n][0]):
                        if m not in need:
                            need.add(m)
                            grew = True
        missing = sorted(n for n in need if n not in self.dims)
        if missing:
            raise GenError(f"{self.label}: expression names {missing} "
                           "without a [dims] entry")
        return [n for n in order if n in need]

    @staticmethod
    def _line(code, why):
        if not why:
            return [code]
        one = f"{code.ljust(_COL)}# {why}" if len(code) < _COL else \
            f"{code}  # {why}"
        if len(one) <= _WIDTH and "\n" not in code:
            return [one]
        return [f"# {why}", code]

    def render(self, param_names):
        missing = [n for n in param_names if n not in self.args]
        extra = [n for n in self.args if n not in param_names]
        if missing or extra:
            raise GenError(f"{self.label}: the plan's args do not match the "
                           f"kernel's parameters {param_names}: missing "
                           f"{missing}, unknown {extra}")
        out = []
        for h in self.head:
            out.append(f"# {h}" if h else "#")
        out.append("")
        for key in ("grid", "block", "smem"):
            if key in self.geom:
                v, why = self.geom[key]
                out += self._line(f"{key} = {_tv(v)}", why)
        dims = self._used_dims()
        if dims:
            out += ["", "[dims]"]
            for n in dims:
                v, why = self.dims[n]
                out += self._line(f"{n} = {_tv(v)}", why)
        out += ["", "[args]"]
        for n in param_names:
            v, why = self.args[n]
            out += self._line(f"{n} = {_tv(v)}", why)
        return "\n".join(out) + "\n"

    def resolve(self, param_names, param_types):
        """Dims, geometry and per-buffer bytes the plan launches with (checks the run caps)."""
        dims = resolve_dims({n: self.dims[n][0] for n in self._used_dims()}) \
            if self._used_dims() else {}

        def geo(v):
            if isinstance(v, int):
                return [v, 1, 1]
            if isinstance(v, list):
                return (list(v) + [1, 1])[:3]
            if "num_sms" in v:
                return v
            vals = eval_dim_csv(v, dims)
            return (vals + [1, 1])[:3]

        g = {k: geo(self.geom[k][0]) for k in ("grid", "block")
             if k in self.geom}
        sm = self.geom.get("smem", (0, ""))[0]
        g["smem"] = sm if isinstance(sm, int) else eval_dim(sm, dims)
        total = 0
        per = {}
        for n, t in zip(param_names, param_types):
            v = self.args[n][0]
            if "*" not in t:
                continue
            base = t.replace("const", "").replace("*", "").strip()
            eb = ELEM_BYTES.get(base)
            if eb is None:
                raise GenError(f"{self.label}: no element size for {t!r}")
            if isinstance(v, list):
                cnt = len(v)
            else:
                nn = v["n"]
                cnt = nn if isinstance(nn, int) else eval_dim(nn, dims)
            per[n] = cnt * eb
            total += cnt * eb
        if total > RUN_MAX_TOTAL_BYTES:
            raise GenError(f"{self.label}: {total} buffer bytes is above the "
                           f"run's {RUN_MAX_TOTAL_BYTES} cap")
        return {"dims": dims, "launch": g, "bytes": total}


PLANS = []


def plan(project, target, kernel, targs=None):
    p = Plan(project, target, kernel, targs)
    PLANS.append(p)
    return p


DEV_HEAD = ("{project} / {target} / {kernel}",
            "KernelScope launch plan (docs/LAUNCH_PLAN.md), generated by",
            "examples/llmc/gen_plans.py from llm.c's own launch code; every",
            "number names the line it copies. Change the generator, not",
            "this file.",
            "")


class DevFile:
    """One dev/cuda microbenchmark: its source, its main()'s random seed."""

    def __init__(self, fname):
        self.fname = fname
        self.target = os.path.splitext(fname)[0]
        self.s = src("dev_cuda", fname)
        self.common = src("dev_cuda", "common.h")
        s = self.s
        try:
            ref = s.at("setup_main();", after="int main(")
            self.seed = 0
            self.seed_why = (f"seed 0: main() calls setup_main() ({ref}), "
                             f"which calls srand(0) "
                             f"({self.common.at('srand(0);')})")
        except GenError:
            try:
                ref = s.at("srand(0);", after="int main(")
                self.seed = 0
                self.seed_why = f"seed 0: main() calls srand(0) ({ref})"
            except GenError:
                self.seed = 1
                self.seed_why = ("seed 1: main() never calls srand(), so "
                                 "rand() runs from glibc's default seed 1")

    def at(self, needle, after=None):
        return self.s.at(needle, after)

    def span(self, a, b, after=None):
        return self.s.span(a, b, after)

    def plan(self, kernel, targs=None, *, launch, block_note, sizes=None,
             notes=()):
        p = plan(DEV, self.target, kernel, targs)
        t = f"<{', '.join(targs)}>" if targs else ""
        for h in DEV_HEAD:
            p.note(h.format(project=DEV, target=self.target,
                            kernel=kernel + t))
        p.note(f"launch: {launch}")
        p.note(f"block:  {block_note}")
        if sizes:
            p.note(f"sizes:  {sizes}")
        p.note(f"fills:  {self.seed_why};")
        p.note("        salt k is main()'s k-th random draw, and a buffer "
               "main() never")
        p.note("        draws gets a stand-in salt from 101 up. "
               "make_random_float draws")
        p.note(f"        uniform [-1, 1] ({self.common.at('* 2.0 - 1.0')});"
               " randn draws N(0, 1).")
        for n in notes:
            p.note(n)
        return p

    def rnd(self, n, salt):
        return randn(n, self.seed, salt)


def b32(d):
    return d.at("int block_sizes[] = {32,")


def first_block(d, needle="int block_sizes[] = {32,"):
    ref = d.at(needle)
    return ref, f"32, block_sizes[0] ({ref}): main() checks every entry in turn"


def sms_dims(p, common):
    """B300 SM and threads-per-SM counts, for arithmetic that sizes a buffer or a y-dimension
    (the symbolic num_sms is x-only)."""
    p.dim("SMs", B300_SMS,
          f"cuda_num_SMs ({common.at('cuda_num_SMs = deviceProp.multiProcessorCount;')}) "
          "on the B300 the plans were verified on")
    p.dim("threads_per_SM", B300_THREADS_PER_SM,
          f"cuda_threads_per_SM "
          f"({common.at('cuda_threads_per_SM = deviceProp.maxThreadsPerMultiProcessor;')}) "
          "on the B300")
    return p
