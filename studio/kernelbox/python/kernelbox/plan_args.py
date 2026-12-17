"""A KernelScope TOML launch plan as run_cubin@1 launches for the kbox verbs. The plan
is the common authoring format; kernelbox never imports
kernelscope, so ``lineinfo-split plan-args`` resolves it in a subprocess and its
``lineinfo-split/plan-args@1`` JSON is read fail-closed. ``--plan-file K.TOML [--shape NAME]
[--source K.cu]`` rides ``kbox run``, ``kbox sass ab --remote``, ``kbox compileiq start`` and
``kbox profile`` through :func:`add_flags` and :func:`launch_for`."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile

FORMAT = "lineinfo-split/plan-args@1"
# SM-count sources a symbolic grid may resolve from.
_SMS_FROM = ("given", "catalog:", "server:")


class PlanArgsError(ValueError):
    """The plan cannot give this verb a launch; the words say why."""


def _cli():
    from kernelbox._kscope_cli import InlineSassError, inline_sass_cli
    try:
        return inline_sass_cli()
    except InlineSassError as e:
        raise PlanArgsError(f"--plan-file needs the lineinfo-split CLI: {e}") \
            from None


def resolve(plan: str, *, source: str, cubin: str | None = None,
            kernel: str | None = None, shapes=None, variants: bool = False,
            num_sms: int | None = None, gpu_type: str | None = None,
            arch: str | None = None, digests: bool = True,
            worker_caps: bool = False, expected_dir: str | None = None,
            includes=(), timeout_s: float = 900.0, grid=None,
            block=None, served=None, gpu_flag: str = "--gpu-type") -> dict:
    """``lineinfo-split plan-args`` on ``plan`` -> its document. ``shapes``: None (the default),
    "all" or names; the rest are the CLI's flags. :class:`PlanArgsError` carries its words.
    ``served``, which an implicit SM count may need (:func:`implicit_num_sms`): the selected
    server's gpu_catalog reply or a function that reads it, CATALOG_DEFAULT for a dry run, else
    None. ``gpu_flag``: the verb's own flag for naming a GPU, which a :class:`NeedsNumSms`
    refusal names."""
    if not str(plan).endswith(".toml"):
        raise PlanArgsError(f"--plan-file takes a TOML plan, not "
                            f"{os.path.basename(str(plan))!r}")
    for what, p in (("--plan-file", plan), ("--source", source)):
        if not p or not os.path.isfile(p):
            raise PlanArgsError(f"{what} {p}: no such file")
    # An arch whose catalog GPUs agree is sized up front, as it always was. A run of an arch whose
    # GPUs differ (sm_89) that names no GPU is resolved without a count first, so the plan's own
    # errors come first and a plan that needs no num_sms asks no server; only when it does is the
    # GPU the run lands on read.
    # A named GPU of such an arch is sized by kernelbox's catalog row (_named_num_sms). A named
    # label that row gives no count ("uncounted") goes to plan-args with neither --gpu-type nor
    # --num-sms, so plan-args looks no count up anywhere: a plan that needs none runs as on main,
    # and one that needs one is refused with the facts. Every plan-args run for a named GPU of
    # such an arch, counted or not, is offline (KBOX_MCP_OFFLINE=1), so it reads no boundary's
    # cached catalog: a symbolic grid under the plan's [exec] takes one locality domain's count,
    # which plan-args would otherwise read from the cache of the boundary its environment selects
    # before the in-tree catalog. Only the plan's [exec] sm_count or the in-tree catalog sizes it.
    sms_from, uncounted, offline = None, None, False
    implicit = num_sms is None and gpu_type is None and bool(arch)
    if implicit:
        counts = catalog_counts(arch)
        if len(counts) == 1:
            num_sms, sms_from = counts.pop(), f"catalog:{arch}"
    elif gpu_type is not None:
        n, named_from, named_uncounted = _named_num_sms(gpu_type, arch)
        offline = n is not None or named_uncounted is not None
        if num_sms is None:
            num_sms, sms_from, uncounted = n, named_from, named_uncounted
    argv, env, _how = _cli()
    if offline:
        env = dict(env, KBOX_MCP_OFFLINE="1")

    def command(out: str, n, gpu=None if uncounted else gpu_type) -> list:
        """The plan-args argv for reply path ``out``, count ``n`` and GPU ``gpu``, in one order
        for every arch."""
        cmd = [*argv, "plan-args", os.path.abspath(plan), "--source", os.path.abspath(source),
               "-o", out]
        if cubin:
            cmd += ["--cubin", os.path.abspath(cubin)]
        if kernel:
            cmd += ["--kernel", kernel]
        if shapes == "all":
            cmd.append("--all-shapes")
        elif shapes:
            for s in shapes:
                cmd += ["--shape", s]
        if variants:
            cmd.append("--variants")
        for flag, v in (("--num-sms", n), ("--gpu-type", gpu), ("--arch", arch),
                        ("--expected-dir", expected_dir), ("--grid", grid), ("--block", block)):
            if v is not None:
                cmd += [flag, str(v)]
        if not digests:
            cmd.append("--no-digests")
        if worker_caps:
            cmd.append("--worker-caps")
        for inc in includes or ():
            cmd += ["-I", inc]
        return cmd
    try:
        doc = _run_plan_args(command, num_sms, env, timeout_s, argv[0])
    except NeedsNumSms as e:
        if uncounted:
            raise NeedsNumSms(_uncounted_words(gpu_flag, gpu_type, uncounted)) from None
        n = None
        if implicit and num_sms is None:
            n, sms_from, sized_by = _implicit(arch, served)
            if n is None and sized_by is not None:
                # a default GPU of another arch: say which GPUs load the cubin, and their price
                from kerneltools.gpu_catalog import cubin_gpu_refusal
                refusal = cubin_gpu_refusal(sized_by, arch)
                if refusal:
                    raise GpuArchRefusal(*refusal) from None
        if n is None:
            if gpu_type is None and arch and len(catalog_counts(arch)) >= 2:
                # an arch whose GPUs differ, and no GPU named (_named_num_sms sized a named one):
                # the facts only, in the verb's own GPU flag (compileiq: --gpu), and never the
                # plan-args flag --num-sms, which a kbox verb does not take
                where = str(e).removesuffix(_NO_GPU_NAMED)
                raise NeedsNumSms(f"{where}, and the run is given no {gpu_flag} and no literal "
                                  f"--grid ({arch}'s GPUs differ in SM count)") from None
            # main's words on every other arch
            raise NeedsNumSms(f"{e} (a kbox verb: pass --gpu-type, or --grid for a "
                              "literal grid)") from None
        doc = _run_plan_args(command, n, env, timeout_s, argv[0])
    except PlanArgsError as e:
        if uncounted and _EXEC_NEEDS_GPU in str(e):
            # A symbolic grid under the plan's [exec] is sized only through --gpu-type (its
            # [exec] sm_count, else the catalog's locality-domain count), so the label goes back
            # in, still offline (env above): a grid neither sizes is refused with the facts.
            try:
                doc = _run_plan_args(lambda out, n: command(out, n, gpu_type), None, env,
                                     timeout_s, argv[0])
            except NeedsNumSms:
                raise NeedsNumSms(_uncounted_words(gpu_flag, gpu_type, uncounted)) from None
            except PlanArgsError as again:
                if _NO_DOMAIN_COUNT not in str(again):
                    raise
                raise NeedsNumSms(_no_domain_words(gpu_flag, gpu_type)) from None
        elif offline and _NO_DOMAIN_COUNT in str(e):
            raise NeedsNumSms(_no_domain_words(gpu_flag, gpu_type)) from None
        else:
            raise
    check(doc)
    if sms_from:
        # A count read from kernelbox's catalog or the server's, not a user's.
        for sh in doc["shapes"]:
            if isinstance(sh.get("num_sms"), dict) and sh["num_sms"].get("from") == "given":
                sh["num_sms"]["from"] = sms_from
    return doc


class NeedsNumSms(PlanArgsError):
    """The plan's launch needs num_sms, and no count was known: the CLI was given none, and
    :func:`resolve` could find none for the GPU the run lands on."""


# The tail of plan-args's words for a symbolic grid that no --num-sms or --gpu-type sizes.
_NO_GPU_NAMED = " and no --num-sms or --gpu-type names the GPU: pass --num-sms or --gpu-type"


# plan-args's words (KernelScope's plan_file._num_sms_of and launch.gpu.domain_num_sms) for an
# [exec] grid that only --gpu-type can size, and for a GPU the catalog gives no domain count. The
# real-CLI tests of an uncatalogued sm_89 label under [exec] in test_plan_file_verbs.py pin both:
# the sm_count case passes only if the first triggers the retry, and the refusal case compares
# the words the second leads to.
_EXEC_NEEDS_GPU = "the plan's [exec] runs on one locality domain, whose SM count comes from"
_NO_DOMAIN_COUNT = "the GPU catalog has no measured per-domain SM count for "


def _named_num_sms(gpu_type: str, arch: str | None) -> tuple:
    """``(count, where it came from, uncounted arch)`` for a run that names ``gpu_type``.

    On an arch whose catalog GPUs differ in SM count (sm_89: the L4's 58, the L40S's 142), the
    count is kernelbox's own catalog row's, passed to plan-args as ``--num-sms``. Left to
    plan-args, ``--gpu-type`` would read the cached catalog of whatever boundary the subprocess's
    environment selects, which may not be the boundary the run goes to (a local L4 box serves
    the L40S label with its 58 SMs). A label the catalog gives no count is ``(None, None,
    arch)``, and :func:`resolve` passes plan-args neither ``--gpu-type`` nor ``--num-sms`` for
    it, except to size a grid under the plan's ``[exec]``, offline. Every other arch gives
    ``(None, None, None)``, so plan-args gets main's argv."""
    try:
        from kerneltools import gpu_catalog
        row = gpu_catalog.gpu_entry(gpu_type)
    except Exception:
        row = None
    row_arch = (row or {}).get("sm_arch") or arch
    if not row_arch or len(catalog_counts(row_arch)) < 2:
        return None, None, None
    n = num_sms_of(row)
    if n is None:
        return None, None, row_arch
    return n, f"catalog:{row['gpu_type']}", None


def _uncounted_words(gpu_flag: str, gpu_type: str, arch: str) -> str:
    """The refusal of a plan that needs an SM count, for a named label the catalog gives none."""
    return (f"{gpu_flag} {gpu_type}: kernelbox's GPU catalog gives no SM count for it, and "
            f"{arch}'s GPUs differ in SM count")


def _no_domain_words(gpu_flag: str, gpu_type: str) -> str:
    """The refusal of a symbolic grid under the plan's [exec], for a named GPU of an arch whose
    GPUs differ, when neither the plan's sm_count nor kernelbox's catalog gives the domain's
    count."""
    return (f"{gpu_flag} {gpu_type}: the plan's [exec] runs on one locality domain and gives no "
            "sm_count, and kernelbox's GPU catalog gives no per-domain SM count for it")


def _run_plan_args(command, num_sms, env: dict, timeout_s: float, cli: str) -> dict:
    """One ``lineinfo-split plan-args`` run of ``command(out, num_sms)`` (``--num-sms`` when a
    count is given) -> its unchecked document."""
    fd, out = tempfile.mkstemp(prefix="kbox_plan_args.", suffix=".json")
    os.close(fd)
    cmd = command(out, num_sms)
    try:
        from kernelbox._kscope_cli import run_kscope_cli
        p = run_kscope_cli(raw_cmd=cmd, resolved=([], env, cli), timeout_s=timeout_s)
        if p.returncode != 0:
            err = (p.stderr or p.stdout or "").strip()
            if "invalid choice: 'plan-args'" in err:
                raise PlanArgsError(
                    f"the lineinfo-split at {cli} has no plan-args verb "
                    "(an older KernelScope): point KSCOPE_INLINE_SASS_CLI at "
                    "a current one")
            lines = [ln for ln in err.splitlines() if ln.strip()]
            msg = lines[-1] if lines else f"exit {p.returncode}"
            msg = msg.removeprefix("error: plan-args: ")
            if "--num-sms or --gpu-type" in msg:
                raise NeedsNumSms(msg)
            raise PlanArgsError(msg)
        with open(out) as f:
            return json.load(f)
    except subprocess.TimeoutExpired:
        raise PlanArgsError(f"lineinfo-split plan-args took over "
                            f"{timeout_s:.0f} s") from None
    except ValueError as e:
        if isinstance(e, PlanArgsError):
            raise
        raise PlanArgsError(f"lineinfo-split plan-args wrote no JSON: {e}") \
            from None
    finally:
        try:
            os.unlink(out)
        except OSError:
            pass


#: ``served`` for a dry run, which asks no server: an arch whose GPUs differ in SM count is sized
#: by the packaged catalog's default GPU (:func:`implicit_num_sms`). A dry run passes it, and so
#: does an emitted request's reader when no boundary answers.
CATALOG_DEFAULT = "catalog-default"


class GpuArchRefusal(PlanArgsError):
    """The GPU a run that names no gpu_type lands on cannot load the cubin, in
    gpu_catalog.cubin_gpu_refusal's words: ``str(e)`` is why, ``e.hint`` names the GPUs that can."""

    def __init__(self, why: str, hint: str):
        super().__init__(why)
        self.hint = hint


def _same_arch(arch: str, sm_arch) -> bool:
    import re
    m, gm = re.match(r"sm_(\d+)", str(arch or "")), re.match(r"sm_(\d+)", str(sm_arch or ""))
    return bool(m and gm) and m.group(1) == gm.group(1)


def num_sms_of(g):
    """A catalog row's SM count: a positive int, else None."""
    n = (g or {}).get("num_sms")
    return n if isinstance(n, int) and not isinstance(n, bool) and n > 0 else None


def catalog_counts(arch: str) -> set:
    """The different SM counts the packaged catalog gives the GPUs of ``arch`` (or a bare
    ``sm_120``), rows without one skipped; an empty set when it gives none or cannot be read.
    Two or more (sm_89: the L4's 58 and the L40S's 142) means the count depends on the GPU."""
    try:
        from kerneltools import gpu_catalog
        gpus = gpu_catalog.load_catalog().get("gpus") or []
    except Exception:
        return set()
    return {num_sms_of(g) for g in gpus if isinstance(g, dict) and _same_arch(arch, g.get("sm_arch"))
            } - {None}


def arch_num_sms(arch: str, served=None) -> int | None:
    """The SM count a run of an ``arch`` cubin that names no gpu_type launches on, or None
    (:func:`implicit_num_sms`)."""
    return implicit_num_sms(arch, served)[0]


def implicit_num_sms(arch: str, served=None) -> tuple:
    """``(count, where it came from)`` for a run of an ``arch`` cubin (or a bare ``sm_120``) that
    names no gpu_type, or ``(None, None)``: :func:`_implicit` without the reply it read."""
    return _implicit(arch, served)[:2]


def _implicit(arch: str, served=None) -> tuple:
    """``(count, where it came from, the catalog it was sized by)``, the last None when none was
    read.

    When the catalog's GPUs of the arch that give an SM count all give the same one, that count, as
    it has always been; an arch the catalog has no count for gives none, and ``served`` is not read
    for either. Only when the catalog holds two or more different counts for the arch (the L4 has
    58 SMs and the L40S 142, both sm_89) does the count depend on the one GPU the run goes to:

    - ``served`` a server's gpu_catalog reply, or a function that reads it: that server's default
      GPU (on a local backend its row carries the box's own count);
    - ``served`` :data:`CATALOG_DEFAULT`, or a function that gives it (a dry run, or an emitted
      request no boundary answered): the packaged catalog's default GPU;
    - ``served`` None, or a function that gives None (a live verb that cannot ask its server):
      None, because the GPU the run lands on is unknown, and the grid is refused rather than
      guessed.

    The default's own count or none, never a sibling's (gpu_catalog's rule for num_sms). A default
    of another arch gives None, and :func:`resolve` refuses it in cubin_gpu_refusal's words, which
    name the GPUs that load the cubin. A default with no count, or no GPU an omitted gpu_type runs
    on (``omitted_gpu_type_runs_on`` null, where cubin_gpu_refusal settles nothing), gives None
    too, and the plan's num_sms is refused as unknown."""
    counts = catalog_counts(arch)
    if len(counts) == 1:
        return counts.pop(), f"catalog:{arch}", None
    if not counts:
        return None, None, None          # the catalog gives no count for this arch
    reply = served() if callable(served) else served
    where = "server"
    if reply is CATALOG_DEFAULT:
        from kerneltools import gpu_catalog
        reply, where = gpu_catalog.load_catalog(), "catalog"
    if not isinstance(reply, dict):
        return None, None, None          # no server to say which GPU: refuse, never guess
    default = reply.get("default_gpu_type")
    runs_on = reply.get("omitted_gpu_type_runs_on", default)
    if not default or runs_on is None:
        return None, None, reply         # no GPU an omitted gpu_type runs on
    row = next((g for g in reply.get("gpus") or []
                if isinstance(g, dict) and g.get("gpu_type") == default), None)
    n = num_sms_of(row)
    if n is None or not _same_arch(arch, (row or {}).get("sm_arch")):
        return None, None, reply
    return n, f"{where}:{arch}/{runs_on if isinstance(runs_on, str) else default}", reply


def check(doc) -> dict:
    """The reply's ``format`` and every field a verb reads, fail-closed."""
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        got = doc.get("format") if isinstance(doc, dict) else type(doc).__name__
        raise PlanArgsError(f"lineinfo-split plan-args answered format "
                            f"{got!r}; this kernelbox reads {FORMAT!r}")
    shapes = doc.get("shapes")
    if not isinstance(shapes, list) or not shapes \
            or not isinstance(doc.get("params"), list):
        raise PlanArgsError("lineinfo-split plan-args answered no shapes or "
                            "no params")
    for sh in shapes:
        if not isinstance(sh, dict):
            raise PlanArgsError("a plan-args shape is not an object")
        for k in ("grid", "block"):
            v = sh.get(k)
            if not (isinstance(v, list) and len(v) == 3 and all(
                    isinstance(x, int) and not isinstance(x, bool) and x >= 1
                    for x in v)):
                raise PlanArgsError(f"plan-args shape {sh.get('name')!r}: "
                                    f"{k} {v!r} is not three positive ints")
        if not isinstance(sh.get("smem"), int) or not isinstance(
                sh.get("args_spec"), list) or not sh["args_spec"]:
            raise PlanArgsError(f"plan-args shape {sh.get('name')!r}: no "
                                "smem or args_spec")
        sms = sh.get("num_sms")
        if sms is not None and not (isinstance(sms, dict) and isinstance(
                sms.get("num_sms"), int) and str(sms.get("from", "")).startswith(
                _SMS_FROM)):
            raise PlanArgsError(f"plan-args shape {sh.get('name')!r}: "
                                f"num_sms {sms!r} is not understood")
        ex = sh.get("exec")
        if ex is not None and not _exec_shape_ok(ex):
            raise PlanArgsError(f"plan-args shape {sh.get('name')!r}: exec {ex!r} is not "
                                '{side: 0|1|"any", supplemental?: true, sm_count?: N, '
                                "coschedule?: N}")
    return doc


def _exec_shape_ok(ex) -> bool:
    """A plan's ``[exec]`` as KernelScope's plan_launch.exec_table normalizes it."""
    if not isinstance(ex, dict) or set(ex) - {"side", "supplemental", "sm_count", "coschedule"}:
        return False
    side = ex.get("side")
    counts_ok = all(type(ex.get(k, 2)) is int and ex.get(k, 2) >= 2
                    for k in ("sm_count", "coschedule"))
    return ((side == "any" or (type(side) is int and side in (0, 1)))
            and ex.get("supplemental", True) is True and counts_ok)


def shape_of(doc: dict, name: str | None = None) -> dict:
    """The shape ``name`` (None: the only or default one)."""
    shapes = doc["shapes"]
    if name is None:
        if len(shapes) == 1:
            return shapes[0]
        name = doc.get("default_shape")
    for sh in shapes:
        if sh.get("name") == name:
            return sh
    raise PlanArgsError(f"no shape {name!r} in the plan's reply "
                        f"({[s.get('name') for s in shapes]})")



def add_flags(p, *, source: bool = True) -> None:
    """``--plan-file``, ``--shape`` and optionally ``--source`` on a verb's parser."""
    p.add_argument("--plan-file", dest="plan_file", default=None,
                   metavar="K.TOML",
                   help="a KernelScope TOML launch plan (args by name, fills, "
                        "dims, shapes, [expected]) in place of --args: grid, block, "
                        "smem and args come from it; a flag given here "
                        "outranks it. See the plans topic in KernelScope MCP help.")
    p.add_argument("--shape", default=None, metavar="NAME",
                   help="with --plan-file: the plan's named shape (default: "
                        "its default_shape)")
    if source:
        p.add_argument("--source", default=None, metavar="K.CU",
                       help="with --plan-file and a .cubin: the .cu it was "
                            "built from (a plan binds parameters by name; a "
                            "cubin carries no names)")


def source_of(target: str | None, source: str | None) -> str:
    """The ``.cu`` whose parameter names the plan binds."""
    if source:
        return source
    if target and str(target).endswith(".cu"):
        return target
    raise PlanArgsError(
        "--plan-file binds the kernel's parameters by name, and a .cubin "
        "carries no names: pass --source K.cu (the .cu the cubin was built "
        "from)")


def launch_for(a, target: str | None, *, cubin: str | None = None,
               kernel: str | None = None, gpu_type: str | None = None,
               arch: str | None = None, expected_dir: str | None = None,
               worker_caps: bool = False, served=None, gpu_flag: str = "--gpu-type") -> tuple:
    """``(shape, doc)`` for a verb's plan flags; ``cubin`` resolves a C++ kernel's symbol, and
    ``served`` and ``gpu_flag`` are :func:`resolve`'s."""
    if getattr(a, "shape", None) and not getattr(a, "plan_file", None):
        raise PlanArgsError("--shape names a shape of a --plan-file plan; "
                            "give the plan")
    src = source_of(target, getattr(a, "source", None))
    # --grid/--block outrank the plan before it resolves: the args derive under the launch that
    # runs, and a replaced symbolic grid needs no SM count.
    doc = resolve(a.plan_file, source=src, cubin=cubin, kernel=kernel,
                  shapes=[a.shape] if getattr(a, "shape", None) else None,
                  gpu_type=gpu_type, arch=arch, expected_dir=expected_dir,
                  worker_caps=worker_caps, grid=getattr(a, "grid", None),
                  block=getattr(a, "block", None), served=served, gpu_flag=gpu_flag)
    return shape_of(doc, getattr(a, "shape", None)), doc


def dims_text(v) -> str:
    """``[x, y, z]`` -> ``"x,y,z"``, the kbox flags' spelling."""
    return ",".join(str(int(x)) for x in v)
