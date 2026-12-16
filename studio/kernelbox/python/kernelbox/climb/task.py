"""The ``kbox climb`` task (docs/CLIMB.md): ``task.toml`` is a KernelScope launch plan with
named shapes and a ``[task]`` table, beside ``baseline.cu``, ``ref.py`` and ``README.md``. The
plan resolves through ``lineinfo-split plan-args`` and each launch through ``kbox run``'s
validator, so a bad task fails here with its location; a workdir freezes the reply so the judged
task never changes. The retired ``kbox-climb-task@1`` format is refused by name."""
from __future__ import annotations

import hashlib
import json
import os
import tomllib
from dataclasses import dataclass, field

from kernelbox.climb import expr as ex
from rsi_core.io import atomic_write_json

#: the file a plan task's resolved launches are frozen into, in a workdir
FROZEN = "task.plan-args.json"
V1_FORMAT = "kbox-climb-task@1"
RETIRED_V1 = (f"task.toml uses the retired {V1_FORMAT} format. Rewrite it as a KernelScope "
              "plan with a [task] table. See the climb topic in KernelScope MCP help.")
TIMING_KEYS = {"rounds", "benchtime", "warmup", "l2_mode", "l2_start",
               "accept", "eval_timeout_s", "baseline_arm", "min_gain",
               "confirm", "dither"}
BUILD_KEYS = {"nvcc_flags"}
#: args_spec keys climb reads and strips before the entry reaches the wire
ARG_CLIMB_KEYS = {"name", "vary", "shape"}
FLOAT_ELEMS = ("f32", "f64", "f16", "bf16")
ACCEPT_RULES = ("all", "any")
L2_MODES = ("memset_read", "read", "none", "memset")
L2_STARTS = ("full-clean", "full-dirty", "warm", "none")


class TaskError(ValueError):
    """A task that cannot be used, with where and why."""


@dataclass
class Arg:
    index: int
    kind: str                  # "buffer" | "scalar" | "tensor_map"
    name: str
    spec: dict                 # the run_cubin@1 args_spec entry, evaluated
    role: str = "scalar"  # input | output | inout | scratch | scalar | map
    elem: str | None = None
    count: int | None = None
    shape: list | None = None
    vary: bool = True

    @property
    def nbytes(self) -> int:
        from kernelbox.remote_run import ELEM_BYTES
        return self.count * ELEM_BYTES[self.elem] if self.kind == "buffer" else 0


@dataclass
class Shape:
    name: str
    params: dict
    grid_expr: object
    block_expr: object
    smem_expr: object
    args: list
    target: bool
    cooperative: bool = False
    note: str = ""
    check: str = "all"
    # ``{"bytes": b, "flops": f}`` evaluated at load; keys the task omits are absent.
    sol: dict = field(default_factory=dict)
    # The inputs each named variant rebinds on this shape.
    variant_args: dict = field(default_factory=dict)
    # ``[task.check.compare]`` for this shape; unlisted outputs are allclose.
    compare: dict = field(default_factory=dict)

    def variants(self, check) -> range:
        """The variant indices this shape is checked on (0 = the args)."""
        return range(1 if self.check == "args" else 1 + len(check.input_variants))

    def env(self, num_sms: int) -> dict:
        return dict(self.params, num_sms=num_sms)

    def args_spec(self) -> list:
        return [dict(a.spec) for a in self.args]

    def buffers(self) -> list:
        return [a for a in self.args if a.kind == "buffer"]

    def buf_index(self) -> dict:
        """arg index -> the buffer's index among the outputs (every buffer is one)."""
        out, k = {}, 0
        for a in self.args:
            if a.kind == "buffer":
                out[a.index] = k
                k += 1
        return out


@dataclass
class Check:
    reference: str
    outputs: list
    atol: list
    rtol: list
    input_variants: list
    inout: list = field(default_factory=list)
    deterministic: bool = True
    suspicious_speedup: float = 5.0
    variant_tol: dict = field(default_factory=dict)
    max_bad_frac: list = field(default_factory=list)
    allow_device_globals: bool = False
    # ``{variant name: {"variant", "inputs", "args", "build"}}``
    variant_specs: dict = field(default_factory=dict)

    def spec(self, name: str) -> dict:
        return self.variant_specs.get(name) or {"variant": name}

    def tol(self, k_pos: int, variant: str) -> tuple:
        """(atol, rtol, max_bad_frac) of the k_pos-th output under a variant."""
        vt = self.variant_tol.get(variant) or {}
        atol, rtol = vt.get("atol", self.atol[k_pos]), vt.get("rtol", self.rtol[k_pos])
        if isinstance(atol, list):
            atol = atol[k_pos]
        if isinstance(rtol, list):
            rtol = rtol[k_pos]
        return float(atol), float(rtol), float(self.max_bad_frac[k_pos])


@dataclass
class Task:
    dir: str
    name: str
    summary: str
    arch: str
    entry: str
    shapes: list
    check: Check
    sol: dict
    timing: dict
    build: dict
    num_sms: int
    sha256: str
    raw: dict
    baseline: str = "baseline.cu"
    holdout: bool = False
    provenance: dict = field(default_factory=dict)
    #: the plan-args reply the task was built from (a plan task)
    plan_doc: dict | None = None
    #: the GPU the task is sized for on an arch whose GPUs differ in SM count (sm_89: the L4 has
    #: 58, the L40S 142), which every run of a climb of it goes to (_frozen_pin), else None. A
    #: command takes its pin and its count (num_sms) from the one task it loaded.
    gpu_type: str | None = None

    def shape(self, name: str) -> Shape:
        for s in self.shapes:
            if s.name == name:
                return s
        raise TaskError(f"no shape named {name!r} (shapes: "
                        f"{', '.join(s.name for s in self.shapes)})")

    @property
    def targets(self) -> list:
        return [s.name for s in self.shapes if s.target]

    def ref_path(self) -> tuple:
        file, _, func = self.check.reference.partition(":")
        return os.path.join(self.dir, file), func

    def baseline_path(self) -> str:
        return os.path.join(self.dir, self.baseline)


def task_sha256(task_dir: str) -> str:
    """One digest over every file of the task directory, so a mid-climb edit is noticed."""
    h = hashlib.sha256()
    for root, dirs, files in os.walk(task_dir):
        dirs[:] = sorted(d for d in dirs if not d.startswith((".", "__pycache__")))
        for f in sorted(files):
            if f.startswith(".") or f.endswith(".pyc"):
                continue
            p = os.path.join(root, f)
            h.update(os.path.relpath(p, task_dir).encode() + b"\0")
            with open(p, "rb") as fh:
                h.update(hashlib.sha256(fh.read()).digest())
    return h.hexdigest()


def catalog_sm_counts(arch: str) -> dict:
    """``{gpu_type: num_sms}`` of the GPU catalog's GPUs of ``arch`` that give a count. A catalog
    that is missing or broken raises TaskError with the catalog's own reason, because that is a
    broken install and must never read as "this arch is not in the catalog"."""
    from kerneltools.gpu_catalog import GpuCatalogError, load_catalog
    try:
        cat = load_catalog()
    except GpuCatalogError as e:
        raise TaskError(f"the GPU catalog cannot be read, so no task can be sized: {e}") from e
    return {g["gpu_type"]: int(g["num_sms"]) for g in cat.get("gpus") or []
            if isinstance(g, dict) and g.get("sm_arch") == arch and g.get("num_sms")}


def _named(counts: dict, gpu_type: str | None) -> str | None:
    """The catalog's own spelling of ``gpu_type`` among ``counts``' GPUs, matched without regard
    to case or an old label, else None."""
    if not gpu_type:
        return None
    from kerneltools.gpu_catalog import normalize_gpu_label
    want = normalize_gpu_label(gpu_type).lower()
    return next((t for t in counts if t.lower() == want), None)


def catalog_num_sms(arch: str, gpu_type: str | None = None) -> int:
    """The GPU catalog's SM count for ``arch`` (sizing a ``num_sms`` grid), else 0: a named
    ``gpu_type`` of the arch gives its own count. When the arch's GPUs differ in SM count (sm_89:
    the L4 has 58, the L40S 142), a climb needs one of them named, whatever its grid, since every
    try, a candidate's own launch and ``validate`` run on that GPU's count: TaskError otherwise."""
    counts = catalog_sm_counts(arch)
    named = _named(counts, gpu_type)
    if named:
        return counts[named]
    if len(set(counts.values())) > 1:
        gpus = ", ".join(f"{t} {n}" for t, n in counts.items())
        if gpu_type:
            raise TaskError(f"--gpu-type {gpu_type} is not an {arch} GPU, and {arch}'s GPUs differ "
                            f"in SM count ({gpus})")
        raise TaskError(f"{arch}'s GPUs differ in SM count ({gpus}), and a climb's tries and "
                        "validate run on one of them, and no --gpu-type names one")
    return next(iter(counts.values()), 0)


def _closed(table, allowed, where):
    if not isinstance(table, dict):
        raise TaskError(f"{where} must be a table")
    extra = set(table) - set(allowed)
    if extra:
        raise TaskError(f"{where}: unknown key(s) {sorted(extra)}; allowed: "
                        f"{sorted(allowed)}")


def launch_of(shape: Shape, override: dict | None, num_sms: int) -> dict:
    """``{grid, block, smem}`` of ``shape`` with a candidate's launch ``override`` applied."""
    override = override or {}
    env = shape.env(num_sms)
    where = f"shape {shape.name!r}"
    try:
        grid = ex.dims(override.get("grid", shape.grid_expr), env, f"{where}: grid")
        block = ex.dims(override.get("block", shape.block_expr), env, f"{where}: block")
        smem = ex.as_int(ex.evaluate(override.get("smem", shape.smem_expr), env),
                         f"{where}: smem")
    except ex.ExprError as e:
        raise TaskError(str(e)) from None
    if smem < 0:
        raise TaskError(f"{where}: smem must be >= 0")
    if block[0] * block[1] * block[2] > 1024:
        raise TaskError(f"{where}: block {block} has more than 1024 threads")
    return {"grid": grid, "block": block, "smem": smem}


def refuse_v1(raw: dict) -> None:
    """Refuse a ``kbox-climb-task@1`` task by name, since only plans load now."""
    if "launch" in raw or "shape" in raw or raw.get("format") == V1_FORMAT:
        raise TaskError(RETIRED_V1)
    if "task" not in raw:
        raise TaskError("task.toml is not a KernelScope plan with a [task] table "
                        "(see the climb topic in KernelScope MCP help)")


def _read_raw(task_dir: str) -> dict:
    path = os.path.join(task_dir, "task.toml")
    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except OSError as e:
        raise TaskError(f"cannot read {path}: {e}") from None
    except tomllib.TOMLDecodeError as e:
        raise TaskError(f"{path}: not TOML ({e})") from None


def load_task(task_dir: str, *, frozen: str | None = None,
              freeze: bool = False, arch: str | None = None,
              gpu_type: str | None = None) -> Task:
    """Parse and validate ``task_dir`` (:class:`TaskError`). With ``freeze`` the plan-args reply
    is written to ``frozen``, else read from it. ``arch`` builds the task for a GPU of another
    arch than its ``[task] arch``, its default; the frozen reply keeps the arch, so a
    workdir's later loads build for the arch its init chose. ``gpu_type`` (init's --gpu-type)
    sizes a ``num_sms`` grid by that GPU's own count (:func:`catalog_num_sms`), and the frozen
    reply keeps the count too."""
    task_dir = os.path.abspath(task_dir)
    raw = _read_raw(task_dir)
    refuse_v1(raw)
    task = _load_plan(task_dir, raw, frozen=frozen, freeze=freeze, arch=arch, gpu_type=gpu_type)
    _finish(task)
    return task


def _timing(t, where: str) -> dict:
    timing = {"rounds": 4, "benchtime": 0.1, "warmup": 10, "l2_mode": None,
              "l2_start": None, "accept": "all", "eval_timeout_s": None,
              "baseline_arm": True, "min_gain": 0.01, "confirm": True,
              "dither": True}
    t = t or {}
    _closed(t, TIMING_KEYS, where)
    timing.update(t)
    if not isinstance(timing["rounds"], int) or not 2 <= timing["rounds"] <= 16:
        raise TaskError(f"{where} rounds must be an int in 2..16 (a paired "
                        "verdict needs two rounds at least)")
    if not isinstance(timing["benchtime"], (int, float)) or not 0 < timing["benchtime"] <= 2:
        raise TaskError(f"{where} benchtime must be in (0, 2] seconds")
    if isinstance(timing["min_gain"], bool) or not isinstance(timing["min_gain"], (int, float)) \
            or not 0 <= timing["min_gain"] < 1:
        raise TaskError(f"{where} min_gain must be a number in [0, 1) (0.01: 1%)")
    if not isinstance(timing["confirm"], bool):
        raise TaskError(f"{where} confirm must be true or false")
    if not isinstance(timing["dither"], bool):
        raise TaskError(f"{where} dither must be true or false")
    if timing["accept"] not in ACCEPT_RULES:
        raise TaskError(f"{where} accept must be one of {ACCEPT_RULES}")
    if timing["l2_mode"] is not None and timing["l2_mode"] not in L2_MODES:
        raise TaskError(f"{where} l2_mode must be one of {L2_MODES}")
    if timing["l2_start"] is not None and timing["l2_start"] not in L2_STARTS:
        raise TaskError(f"{where} l2_start must be one of {L2_STARTS}")
    if timing["l2_mode"] is not None and timing["l2_start"] is not None:
        raise TaskError(f"{where} gives l2_mode and l2_start: one L2 start "
                        "state, one key")
    return timing


def _build(b, where: str) -> dict:
    build = {"nvcc_flags": ["-O3", "-lineinfo"]}
    b = b or {}
    _closed(b, BUILD_KEYS, where)
    build.update(b)
    if not isinstance(build["nvcc_flags"], list) or not all(
            isinstance(x, str) for x in build["nvcc_flags"]):
        raise TaskError(f"{where} nvcc_flags must be a list of strings")
    return build


def _finish(task: Task) -> None:
    """The checks every task passes: targets, variant grammar, peaks, reference and baseline
    files, and each launch through ``kbox run``'s validator."""
    from kernelbox import remote_run as rr
    from kernelbox.climb import score
    from kernelbox.climb import variants as va
    shapes = task.shapes
    if not shapes:
        raise TaskError("task.toml: at least one shape is needed")
    names = [s.name for s in shapes]
    if len(set(names)) != len(names):
        raise TaskError(f"task.toml: shape names repeat: {names}")
    if not any(s.check == "all" for s in shapes):
        raise TaskError("task.toml: at least one shape must be checked on every input "
                        "(check = \"all\", the default): each try draws its fresh input there")
    if not any(s.target for s in shapes):
        for s in shapes:
            s.target = True            # no shape marked: every shape is a target
    if len({len(x.args) for x in shapes}) != 1:
        raise TaskError("every shape must pass the same number of kernel "
                        "parameters")
    if not task.check.outputs:
        raise TaskError("the task checks no output")
    for name in task.check.input_variants:
        v = task.check.spec(name).get("variant")
        if v is not None:
            try:
                va.parse_variant(v)
            except ValueError as e:
                raise TaskError(f"check input_variants: {e}") from None
    from kerneltools.climb import roofs
    for k in ("peak_bw", "peak_flops"):
        # the default names are the roofs a board of any arch may have (a catalog's DRAM peak), so
        # only another name is checked: a bandwidth against the row of the task's own arch (on
        # another, a board without that roof scores none), and a flop peak against the peaks
        # bench.py sol measures, since a board's flop roof is only ever measured
        own = task.raw["task"]["arch"]
        if task.sol.get(k, score.DEFAULTS[k]) != score.DEFAULTS[k]:
            row, where = ((score.PEAKS.get(own), own) if k == "peak_bw"
                          else ({"flops": roofs.PEAK_KEYS}, "a measured board"))
            try:
                score.peak(row, k, task.sol[k], where)
            except ValueError as e:
                raise TaskError(f"sol: {e}") from None
    for s in shapes:
        # Byte kinds the score prices must add up, as bench.py requires.
        if any(k in s.sol for k in roofs.KINDS):
            split = {k: float(s.sol.get(k, 0)) for k in roofs.KINDS}
            args = {a.name: (a.nbytes, a.role if a.role != "scratch" else "input")
                    for a in s.args if a.kind == "buffer"}
            probs = roofs.check_split(split, float(s.sol.get("bytes", 0)), args,
                                      task.sol.get("resident_args") or [])
            if probs:
                raise TaskError(f"sol at shape {s.name!r}: " + "; ".join(probs))
    ref_file = task.check.reference.split(":")[0]
    if not os.path.isfile(os.path.join(task.dir, ref_file)):
        raise TaskError(f"check reference: {ref_file} is not in {task.dir}")
    for s in shapes:
        ln = launch_of(s, {}, task.num_sms)
        try:
            rr.launch_from_args_spec(s.args_spec(), grid=ln["grid"],
                                     block=ln["block"], smem=ln["smem"])
        except rr.RemoteRunError as e:
            raise TaskError(f"shape {s.name!r}: {e}") from None
    if not os.path.isfile(task.baseline_path()):
        raise TaskError(f"{task.dir}: {task.baseline} is missing")


# Bridge replies already read, by (task sha, SM count).
_MEMO: dict = {}


#: The one catalog GPU an arch had before a second GPU of it with another SM count joined the
#: catalog: the L40S (142 SMs) joined the L4 (58) on 2026-11-19. A workdir frozen before then
#: names no GPU, and its count is that GPU's.
_ONLY_GPU_BEFORE = {"sm_89": "L4"}


def _frozen_pin(rec: dict, arch: str) -> str | None:
    """The GPU a frozen reply is pinned to: its own ``gpu_type``, or for a reply frozen before its
    arch's GPUs differed (no ``gpu_type``), that arch's one GPU then when the frozen count is that
    GPU's catalog count. Any other unpinned count is pinned to nothing."""
    pinned = rec.get("gpu_type")
    if isinstance(pinned, str) and pinned:
        return pinned
    legacy = _ONLY_GPU_BEFORE.get(arch)
    if legacy and rec.get("num_sms") is not None \
            and catalog_sm_counts(arch).get(legacy) == rec.get("num_sms"):
        return legacy
    return None


def frozen_gpu_type(workdir: str) -> str | None:
    """The GPU a workdir's task was sized for at init when its arch's GPUs differ in SM count
    (sm_89: the L4 has 58, the L40S 142), else None (:func:`frozen_pin`)."""
    return frozen_pin(workdir)[0]


def frozen_pin(workdir: str) -> tuple[str | None, int | None]:
    """``(gpu_type, num_sms)``: the GPU a workdir's task was sized for at init when its arch's
    GPUs differ in SM count (:func:`_frozen_pin`) and the count it is frozen for, else
    ``(None, None)``. Only a refusal before any work reads it here (climb cli's _pin_gpu_type):
    a command runs on the ``gpu_type`` of the task it loaded (:attr:`Task.gpu_type`). An
    unreadable reply gives ``(None, None)`` here and is refused by the task load, which also
    checks the reply against climb.json."""
    try:
        with open(os.path.join(workdir, FROZEN)) as f:
            rec = json.load(f)
        arch = rec.get("arch")
        if not arch:
            # a reply from before the reported case names no arch: the task's own, which climb.json keeps
            with open(os.path.join(workdir, "climb.json")) as f:
                arch = json.load(f)["task"]["arch"]
        pinned = _frozen_pin(rec, arch)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, TaskError):
        return None, None
    return (pinned, rec.get("num_sms")) if pinned else (None, None)


def sm_echo_refusal(task, gpu: dict) -> str | None:
    """Why a result is refused whose GPU echoes another SM count than the pinned ``task`` is
    sized for (its frozen launches ran on another count), or None. A backstop behind the
    served-count check: only a present echo counts, since gpu_provenance gives None when its
    probe fails, and an unpinned task is not checked."""
    n = (gpu or {}).get("num_sms")
    if not getattr(task, "gpu_type", None) or not isinstance(n, int) or isinstance(n, bool) \
            or n == task.num_sms:
        return None
    return (f"the GPU this ran on reports {n} SMs, and this climb's task is sized for the "
            f"{task.gpu_type}'s {task.num_sms}: refused rather than judge launches sized for "
            "another SM count")


def _read_frozen(frozen: str) -> dict:
    try:
        with open(frozen) as f:
            rec = json.load(f)
    except FileNotFoundError:
        raise TaskError(f"{frozen} is missing: the workdir froze no "
                        "resolved launches for its task (made before "
                        "they were frozen, or lost): `kbox climb init` "
                        "again") from None
    except (OSError, ValueError) as e:
        raise TaskError(f"{frozen}: {e}") from None
    return rec if isinstance(rec, dict) else {}


def _plan_doc(task_dir: str, raw: dict, *, entry: str, baseline: str, arch: str,
              num_sms: int, sha: str, frozen, freeze, rec, gpu_type=None) -> dict:
    from kernelbox import plan_args as pa
    if rec is not None:
        if rec.get("task_sha256") != sha \
                or rec.get("num_sms") != num_sms:
            raise TaskError(f"{frozen} was frozen for another task or GPU "
                            "than the workdir's: `kbox climb init` again")
        with open(os.path.join(task_dir, "task.toml"), "rb") as f:
            toml_sha = hashlib.sha256(f.read()).hexdigest()
        if ((rec.get("doc") or {}).get("plan") or {}).get("sha256") != toml_sha:
            raise TaskError(f"{frozen} was not resolved from this task.toml: "
                            "`kbox climb init` again")
        try:
            return pa.check(rec.get("doc"))
        except pa.PlanArgsError as e:
            raise TaskError(f"{frozen}: {e}") from None
    key = (sha, num_sms)
    doc = _MEMO.get(key)
    if doc is None:
        try:
            doc = pa.resolve(os.path.join(task_dir, "task.toml"),
                             source=os.path.join(task_dir, baseline),
                             kernel=entry, shapes="all", variants=True,
                             num_sms=num_sms, digests=False, worker_caps=True)
        except pa.PlanArgsError as e:
            raise TaskError(f"task.toml: {e}") from None
        _MEMO[key] = doc
    if frozen and freeze:
        # not flushed: a lost freeze resolves the plan again
        atomic_write_json(frozen, {"task_sha256": sha, "num_sms": num_sms, "arch": arch,
                                   **({"gpu_type": gpu_type} if gpu_type else {}),
                                   "doc": doc},
                          fsync=False)
    return doc


def _load_plan(task_dir: str, raw: dict, *, frozen, freeze, arch, gpu_type=None) -> Task:
    """A KernelScope plan with a ``[task]`` table."""
    try:
        return _load_plan_doc(task_dir, raw, frozen=frozen, freeze=freeze, arch=arch,
                              gpu_type=gpu_type)
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        if isinstance(e, TaskError):
            raise
        raise TaskError(f"the plan's resolved launches are malformed "
                        f"({type(e).__name__}: {e})"
                        + (f"; {frozen} may be damaged" if frozen else "")) from None


def frozen_sha256(path: str) -> str:
    """sha256 of a workdir's frozen reply (bound in climb.json at init)."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _load_plan_doc(task_dir: str, raw: dict, *, frozen, freeze, arch, gpu_type=None) -> Task:
    t = raw.get("task")
    if not isinstance(t, dict):
        raise TaskError("task.toml: [task] must be a table")
    for k in ("name", "arch", "entry"):
        if not isinstance(t.get(k), str) or not t[k]:
            raise TaskError(f"[task] {k} must be a non-empty string")
    entry = t["entry"]
    rec = _read_frozen(frozen) if frozen and not freeze else None
    # a frozen reply from before the reported case names no arch: it was the task's own
    arch = (rec.get("arch") or t["arch"]) if rec is not None else arch or t["arch"]
    counts = catalog_sm_counts(arch)
    if not counts:
        raise TaskError(f"{'[task] arch' if arch == t['arch'] else 'arch'} {arch!r} is not in "
                        "the GPU catalog (kerneltools/data/gpu_catalog.json)")
    differ = len(set(counts.values())) > 1
    if rec is not None and differ:
        # An arch whose GPUs differ in SM count: init froze the GPU it sized the task for and its
        # count. The catalog must still give that GPU that count.
        num_sms, pinned = rec.get("num_sms"), _frozen_pin(rec, arch)
        gives = counts.get(_named(counts, pinned)) if pinned else None
        if not pinned:
            raise TaskError(f"{frozen} was frozen for {num_sms} SMs and names no {arch} GPU")
        if gives != num_sms:
            raise TaskError(f"{frozen} was frozen for the {pinned} with {num_sms} SMs, and the GPU "
                            "catalog gives the " + (f"{pinned} {gives} SMs" if gives else
                                                    f"{pinned} no SM count"))
    else:
        num_sms = catalog_num_sms(arch, gpu_type)
        # an arch whose GPUs differ: the task is sized for the GPU named, and runs on it from now
        # on (Task.gpu_type)
        pinned = _named(counts, gpu_type) if differ else None
    baseline = t.get("baseline", "baseline.cu")
    if not isinstance(baseline, str) or not os.path.isfile(
            os.path.join(task_dir, baseline)):
        raise TaskError(f"{task_dir}: {baseline} is missing (the kernel whose "
                        "parameter names the plan binds)")
    if not isinstance(raw.get("shapes"), dict) or not raw["shapes"]:
        raise TaskError("task.toml: a task names its shapes: add "
                        "[shapes.<name>] tables")
    sha = task_sha256(task_dir)
    doc = _plan_doc(task_dir, raw, entry=entry, baseline=baseline, arch=arch,
                    num_sms=num_sms, sha=sha, frozen=frozen, freeze=freeze, rec=rec,
                    gpu_type=pinned)
    if any(isinstance(sh, dict) and sh.get("exec") for sh in doc.get("shapes") or ()):
        raise TaskError("task.toml: [exec] runs on one locality domain's SMs, which kbox climb does "
                        "not do yet: take [exec] out of the task")
    tk = doc.get("task")
    if not isinstance(tk, dict):
        raise TaskError("the plan's reply carries no task")
    params = doc["params"]
    for p in params:
        if p["kind"] not in ("buffer", "scalar", "tensor_map"):
            raise TaskError(f"parameter {p['name']!r} is a {p['kind']}: a "
                            "climb task launches buffers, scalars and the "
                            "plan's tensor maps only")
        if not p.get("bound"):
            raise TaskError(f"parameter {p['name']!r} is not bound in [args]: a "
                            "task binds every parameter (a signature's "
                            "default fill is not a task input)")
    ck = tk["check"]
    inout, fixed = set(ck["inout"]), set(ck["fixed"])
    scratch = set(ck["scratch"])
    outs = list(tk["outputs"])
    by_name = {p["name"]: p["index"] for p in params}
    shapes = []
    for sh in doc["shapes"]:
        args = []
        for p in params:
            i = p["index"]
            spec = dict(sh["args_spec"][i])
            if p["kind"] == "scalar":
                args.append(Arg(i, "scalar", p["name"], spec, vary=False))
                continue
            if p["kind"] == "tensor_map":
                # A CUtensorMap has no bytes of its own; remote_run sends its tma_desc.
                args.append(Arg(i, "tensor_map", p["name"], spec, role="map",
                                vary=False))
                continue
            if p["role"] == "output":
                role = "inout" if p["name"] in inout else "output"
            else:
                role = "scratch" if p["name"] in scratch else "input"
            fs = (sh.get("fill_shapes") or {}).get(str(i))
            args.append(Arg(i, "buffer", p["name"], spec, role=role,
                             elem=spec["elem"], count=int(spec["count"]),
                             shape=list(fs) if fs else None,
                             vary=p["name"] not in fixed and role != "scratch"))
        s = Shape(name=sh["name"], params=dict(sh["dims"]),
                  grid_expr=list(sh["grid"]), block_expr=list(sh["block"]),
                  smem_expr=int(sh["smem"]), args=args,
                  target=bool(sh["target"]),
                  cooperative=bool(sh["cooperative"]), note=sh.get("note", ""),
                  check=sh["check"],
                  sol={k: float(v) for k, v in (sh.get("sol") or {}).items()})
        s.variant_args = {v: {int(k): dict(e) for k, e in m.items()}
                          for v, m in (sh.get("variants") or {}).items()}
        s.compare = {}
        for o, c in (sh.get("compare") or {}).items():
            c = dict(c)
            for key in ("values", "input"):
                if key in c:
                    c[key] = by_name[c[key]]
            s.compare[by_name[o]] = c
        shapes.append(s)
    tol = {p["name"]: p.get("tol") or {} for p in params}
    names = [v["name"] for v in ck["input_variants"]]
    vt = {}
    for vn, ent in (ck.get("variant_tol") or {}).items():
        # A number is every output's; a table by output name per output, the rest keeping theirs.
        vt[vn] = {k: [float(x.get(o, tol[o].get(k, 1e-5))) for o in outs]
                  if isinstance(x, dict) else float(x) for k, x in ent.items()}
    check = Check(reference=ck["reference"],
                  outputs=[by_name[o] for o in outs],
                  atol=[float(tol[o].get("atol", 1e-5)) for o in outs],
                  rtol=[float(tol[o].get("rtol", 1e-5)) for o in outs],
                  input_variants=names,
                  inout=[by_name[o] for o in outs if o in inout],
                  deterministic=bool(ck["deterministic"]),
                  suspicious_speedup=float(ck["suspicious_speedup"]),
                  variant_tol=vt,
                  max_bad_frac=[float(ck["max_bad_frac"].get(o, 0.0)) for o in outs],
                  allow_device_globals=bool(ck["allow_device_globals"]),
                  variant_specs={v["name"]: {"variant": v.get("variant"),
                                             "inputs": v.get("inputs"),
                                             "args": bool(v.get("args")),
                                             "build": v.get("build")}
                                 for v in ck["input_variants"]})
    if check.suspicious_speedup <= 1:
        raise TaskError("[task.check] suspicious_speedup must be a number > 1")
    return Task(dir=task_dir, name=tk["name"], summary=tk.get("summary", ""),
                arch=arch, entry=entry, shapes=shapes, check=check,
                sol=dict(tk.get("sol") or {}),
                timing=_timing(tk.get("timing"), "[task.timing]"),
                build=_build(tk.get("build"), "[task.build]"), num_sms=num_sms,
                sha256=sha, raw=raw, baseline=baseline,
                holdout=bool(tk.get("holdout", False)),
                provenance=dict(tk.get("provenance") or {}), plan_doc=doc, gpu_type=pinned)


def task_identity(task: Task) -> dict:
    """What a task makes a judge do, as canonical data (PLAN_TASKS.md §4): equal identities mean
    the same bytes, geometry, variants, outputs, tolerances, SOL and timing. Directory, arg
    names and sol text are left out; fills compare as seed recipes."""
    from kernelbox import remote_run as rr

    def arg(a):
        out = {"index": a.index, "kind": a.kind, "role": a.role}
        if a.kind == "tensor_map":
            out.update(buffer=int(a.spec["buffer"]),
                       tensor_map=dict(a.spec["tensor_map"]))
        elif a.kind == "buffer":
            e = a.spec
            out.update(elem=a.elem, count=int(a.count), vary=bool(a.vary),
                       shape=list(a.shape) if a.shape else None,
                       read_back=e.get("read_back"),
                       seed=rr.buffer_seed(e, a.index))
            out["seed"].pop("sha256", None)       # a digest, not the bytes
            if out["seed"].get("fast") is True:
                # true and the default tile draw the same bytes.
                from kerneltools import seed_patterns as sp
                out["seed"]["fast"] = sp.FAST_TILE_BYTES
        else:
            ct = a.spec.get("ctype")
            v = a.spec.get("value")
            out.update(ctype=ct, value=float(v) if ct in ("f32", "f64") else int(v))
        return out

    ck = task.check

    def rebound(s):
        out = {}
        for v, m in sorted((s.variant_args or {}).items()):
            recs = {}
            for i, e in sorted(m.items()):
                r = rr.buffer_seed(e, int(i))
                r.pop("sha256", None)
                recs[str(i)] = {"count": int(e["count"]), "elem": e["elem"],
                                "seed": r}
            out[v] = recs
        return out

    return {
        "name": task.name, "summary": task.summary, "arch": task.arch,
        "entry": task.entry,
        "shapes": [{"name": s.name, "params": dict(sorted(s.params.items())),
                    "target": bool(s.target), "check": s.check, "note": s.note,
                    "cooperative": bool(s.cooperative),
                    "launch": launch_of(s, {}, task.num_sms),
                    "sol": {k: float(v) for k, v in sorted(s.sol.items())},
                    "args": [arg(a) for a in s.args],
                    # the inputs a variant rebinds on this shape
                    "variant_args": rebound(s),
                    # Only when the task says, so pre-comparator identities stay the same.
                    **({"compare": {str(o): dict(sorted(c.items()))
                                    for o, c in sorted(s.compare.items())}}
                       if s.compare else {})} for s in task.shapes],
        "check": {"reference": ck.reference, "outputs": list(ck.outputs),
                  "inout": sorted(ck.inout),
                  "atol": [float(x) for x in ck.atol],
                  "rtol": [float(x) for x in ck.rtol],
                  "max_bad_frac": [float(x) for x in ck.max_bad_frac],
                  "input_variants": list(ck.input_variants),
                  # Each variant's grammar text, targeted inputs and whether it rebinds any.
                  "variant_rules": {v: {"variant": ck.spec(v).get("variant"),
                                        "inputs": ck.spec(v).get("inputs"),
                                        "args": bool(ck.spec(v).get("args")),
                                        # the host builder that draws it
                                        **({"build": ck.spec(v)["build"]}
                                           if ck.spec(v).get("build") else {})}
                                    for v in ck.input_variants},
                  "variant_tol": {v: [list(ck.tol(k, v)) for k in range(len(ck.outputs))]
                                  for v in ck.input_variants},
                  "deterministic": bool(ck.deterministic),
                  "suspicious_speedup": float(ck.suspicious_speedup),
                  "allow_device_globals": bool(ck.allow_device_globals)},
        "sol": {**{k: task.sol[k] for k in ("peak_bw", "peak_flops") if k in task.sol},
                # By parameter index, so a renamed parameter is the same task.
                **({"resident_args": sorted(
                    next(a.index for a in task.shapes[0].args if a.name == n)
                    if any(a.name == n for a in task.shapes[0].args) else n
                    for n in task.sol["resident_args"])}
                   if task.sol.get("resident_args") else {})},
        "timing": dict(sorted(task.timing.items())),
        "build": dict(sorted(task.build.items())),
    }


def identity_sha256(task: Task) -> str:
    """sha256 of :func:`task_identity`'s canonical JSON."""
    doc = json.dumps(task_identity(task), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(doc.encode()).hexdigest()
