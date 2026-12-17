"""MCP argument validators; server-dependent limits take ServerState as st."""
import math

from rsi_core import run_cubin_schema as _schema

from kernelbox.one_off_eval import _coerce_scratch as _coerce_kernel_scratch_mib
from kernelbox.one_off_eval import _MAX_INPUTS
from kernelbox.one_off_eval import check_input_spec as _check_input_spec

from kernelbox.mcp import auth
from kernelbox.mcp import settings


class _LazyTools:
    """A tools module loaded on first use: offline validation must import without them."""

    def __init__(self, name: str):
        self._name = name

    def __getattr__(self, attr):
        import importlib
        mod = importlib.import_module(f"kernelbox.mcp.tools.{self._name}")
        return getattr(mod, attr)


blob_tools = _LazyTools("blobs")
meta_tools = _LazyTools("meta")


_MAX_CODE_BYTES = 100 * 1024


def _got(value) -> str:
    """What a caller sent, for a refusal's "got ...": an empty container, or a type name."""
    if isinstance(value, (str, list, dict)) and not value:
        return {str: "an empty string", list: "an empty list",
                dict: "an empty object"}[type(value)]
    return type(value).__name__


def _echo(value, limit: int = 80) -> str:
    text = repr(value)
    if len(text) <= limit:
        return text
    return f"{text[:limit]}... ({len(text)} characters)"


def _normalize_kernel_sources(value, *, label: str) -> list[str]:
    if isinstance(value, str):
        sources = [value]
    elif isinstance(value, list) and value and all(isinstance(src, str) for src in value):
        sources = value
    else:
        got = ("a list with a non-string entry"
               if isinstance(value, list) and value else _got(value))
        raise ValueError(
            f"{label} must be a non-empty str or list[str] (CUDA C++ source "
            f"text), got {got}")

    total = 0
    for index, source in enumerate(sources):
        size = len(source.encode("utf-8"))
        total += size
        if size > _MAX_CODE_BYTES:
            raise ValueError(
                f"{label}[{index}] too large: {size} bytes "
                f"(max {_MAX_CODE_BYTES} bytes = 100 KiB per source)")
    if total > _MAX_CODE_BYTES * 4:
        raise ValueError(
            f"{label} total too large: {total} bytes "
            f"(max {_MAX_CODE_BYTES * 4} bytes = 400 KiB over all sources)")
    return sources


_DEFINE_NAME_RE = _schema.DEFINE_NAME_RE


def _normalize_defines(value, *, kernel_count: int, label: str):
    return _schema.validate_defines(value, kernel_count=kernel_count, label=label)


# Checked before structural validation, so a huge plan costs nothing before dispatch. check_plan
# reads these names when it runs, so the value a test patches in, and the value meta.py advertises,
# is the value enforced.
_MAX_PLAN_BYTES = _schema.MAX_PLAN_BYTES        # serialized JSON
_MAX_PLAN_STEPS = _schema.PLAN_MAX_STEPS        # = launch_plan._MAX_STEPS
# The worker's param-buffer cap; a kernelParams step (TMA, cooperative) is still held to 64.
MAX_PARAMS_PER_STEP = _schema.PLAN_MAX_PARAMS
_MAX_CONSTANTS = _schema.MAX_PLAN_CONSTANTS


def _normalize_precompile_sources(sources: object) -> list[dict[str, object]]:
    if not isinstance(sources, list) or not sources:
        raise ValueError(
            f"sources must be a non-empty list, got {_got(sources)}; each "
            "entry is a source string or {'source', 'defines'?, 'labels'?, "
            "'func_name'?}")
    if len(sources) > _MAX_ADMIN_BATCH_ITEMS:
        raise ValueError(
            f"sources too long: {len(sources)} > max {_MAX_ADMIN_BATCH_ITEMS} "
            "per call; split them across several calls")
    out = []
    for i, raw in enumerate(sources):
        if isinstance(raw, str):
            source = raw
            defines = None
            labels = []
            func_name = None
        elif isinstance(raw, dict):
            source = raw.get("source") or raw.get("kernel_source")
            defines = raw.get("defines")
            labels = raw.get("labels") or []
            func_name = raw.get("func_name")
        else:
            raise ValueError(
                f"sources[{i}] must be a source string or an object with a "
                f"'source' string, got {_got(raw)}")
        kernel_sources = _normalize_kernel_sources(
            source, label=f"sources[{i}].source")
        if len(kernel_sources) != 1:
            raise ValueError(
                f"sources[{i}].source must be one source string, not a list "
                f"of {len(kernel_sources)}: give each kernel its own sources "
                "entry")
        normalized = {
            "source": kernel_sources[0],
            "defines": defines,
            "labels": list(labels)[:8] if isinstance(labels, list) else [],
        }
        if func_name is not None:
            if not isinstance(func_name, str) or not func_name:
                raise ValueError(f"sources[{i}].func_name must be non-empty str")
            normalized["func_name"] = func_name
        out.append(normalized)
    return out


def check_plan(plan: dict) -> None:
    """The size and count bounds, before launch_plan.validate_plan checks the shape."""
    if isinstance(plan, str):
        # A KernelScope TOML plan needs its .cu, which this server lacks: name the converter.
        raise ValueError(
            "plan must be a run_cubin launch plan (a JSON object, "
            "kbox_help('plan')), got a string. A KernelScope TOML launch "
            "plan converts in KernelScope: its tool run {name, function, "
            "dry_run: \"submit\"} (max_bytes: 0 for the whole cubin, "
            "or cubins: \"ref\") returns the item this tool takes "
            "(cubins: \"ref\" ships staged cubin refs instead of the "
            "bytes). See examples/scale.json in the checkout for a complete request.")
    _schema.validate_plan_structure(
        plan, max_bytes=_MAX_PLAN_BYTES, max_steps=_MAX_PLAN_STEPS,
        max_params=MAX_PARAMS_PER_STEP, max_constants=_MAX_CONSTANTS)


def _coerce_debug_int(raw, *, label: str, default: int, lo: int,
                      hi: int) -> int:
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"{label} must be an int, got {_got(raw)}")
    if raw < lo or raw > hi:
        raise ValueError(f"{label} must be in [{lo}, {hi}], got {raw}")
    return int(raw)


def _normalize_numscope_options(raw, *, label: str) -> dict | None:
    if raw is None or raw is False:
        return None
    if raw is True:
        return {"max_cases": 8, "html": False, "bitwise": False}
    if not isinstance(raw, dict):
        raise ValueError(
            f"{label} must be true, false or a dict {{max_cases?, html?, "
            f"bitwise?, truth?}}, got {_got(raw)}")
    from kernelbox.one_off_run import NUMSCOPE_KEYS, check_numscope_truth_spec
    unknown = sorted(set(raw) - NUMSCOPE_KEYS)
    if unknown:
        raise ValueError(
            f"{label} has unknown keys: {unknown}; allowed keys: "
            f"{sorted(NUMSCOPE_KEYS)}")
    truth = None
    if raw.get("truth") is not None:
        check_numscope_truth_spec(raw["truth"], label=label)
        truth = {k: (list(v) if isinstance(v, list) else v)
                 for k, v in raw["truth"].items()}
    return {
        "max_cases": _coerce_debug_int(
            raw.get("max_cases"), label=f"{label}.max_cases",
            default=8, lo=1, hi=32),
        "html": bool(raw.get("html", False)),
        "bitwise": bool(raw.get("bitwise", False)),
        **({"truth": truth} if truth is not None else {}),
    }


# The most cubins in one item; _MAX_RUN_CUBIN_ITEMS is the most items in one call.
_MAX_CUBINS_PER_ITEM = _schema.MAX_BATCH_CUBINS
_MAX_ADMIN_BATCH_ITEMS = 512


def _gpu_task_timeout(st) -> float:
    return float(st.server_config.get(
        "gpu_task_timeout_s",
        min(settings.DEFAULT_GPU_TASK_TIMEOUT_S, settings.DEFAULT_SUBMISSION_TIMEOUT_S)))


def _gpu_eval_timeout(st) -> float:
    return float(st.server_config.get(
        "gpu_eval_timeout_s", settings.DEFAULT_GPU_EVAL_TIMEOUT_S))


def _submission_timeout(st) -> float:
    return float(st.server_config.get(
        "submission_timeout_s", settings.DEFAULT_SUBMISSION_TIMEOUT_S))


def _coerce_timeout_override(st, raw, *, label: str, default: float,
                             admin_above_default: bool,
                             cap: float | None = None,
                             advise_max: float | None = None) -> float:
    """A finite positive override under ``cap``. The advice honours the later
    ``advise_max`` too, so following it succeeds."""
    if raw is None:
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{label}={raw!r} is not a valid number; give seconds, "
            "e.g. 60") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(
            f"{label}={raw!r} must be finite and > 0 (seconds)")
    max_timeout = _submission_timeout(st) if cap is None else float(cap)
    if value > max_timeout:
        advise = max_timeout if advise_max is None else min(max_timeout,
                                                            advise_max)
        if admin_above_default and not auth._is_admin():
            advise = min(advise, default)
        fix = f"ask for at most {advise:g} s"
        if default <= advise:
            fix += f", or omit {label} for the default {default:g} s"
        if cap is None:
            raise ValueError(
                f"{label}={value:g} exceeds submission timeout "
                f"{max_timeout:g} s; {fix}")
        raise ValueError(
            f"{label}={value:g} exceeds the server's cap {max_timeout:g} s "
            "(the larger of its submission timeout and its gpu_task_timeout_s); "
            f"{fix}")
    if admin_above_default and value > default and not auth._is_admin():
        auth._require_admin()
    return value


GPU_TASK_TIMEOUT_DESCRIPTION = (
    "Timeout for the whole dispatch in seconds. Default: the server's task "
    "timeout (server_status config.gpu_task_timeout_s). The cap is the larger "
    "of that and config.submission_timeout_s: 300 s on the Modal deploy. "
    "Above the default: admin only.")

PROFILE_GPU_TASK_TIMEOUT_DESCRIPTION = (
    "Timeout for the whole dispatch in seconds. Default: 240 s per item, or "
    "the task timeout if longer, for an admin; a standard caller gets at most "
    "config.gpu_task_timeout_s; on Modal at most the task timeout plus the "
    "placement allowance, 600 s on the deploy. A value you give is capped at "
    "the larger of config.gpu_task_timeout_s and config.submission_timeout_s: "
    "300 s on the Modal deploy. Above config.gpu_task_timeout_s: admin only.")


PLACEMENT_WAIT_DESCRIPTION = (
    "Modal only: seconds this job may wait for a GPU to be placed, on top of its "
    "timeout, above 0 and at most 1800. Default: config.async_placement_s.")


def _coerce_placement_wait(raw, backend: str = "modal") -> float | None:
    """submit_cubin_batch's ``placement_wait_s``: None (the server's async_placement_s), or a
    finite number of seconds above 0 and at most ``settings.ASYNC_PLACEMENT_MAX_S``. Only a
    Modal backend places a job, so another ``backend`` refuses any value rather than ignore it."""
    if raw is None:
        return None
    top = settings.ASYNC_PLACEMENT_MAX_S
    # the range is checked on the value as sent, before float(): an int past float's range (10**309)
    # would overflow first
    ok = isinstance(raw, (int, float)) and not isinstance(raw, bool) \
        and not (isinstance(raw, float) and not math.isfinite(raw)) and 0 < raw <= top
    value = float(raw) if ok else None
    if value is None:
        raise ValueError(
            f"placement_wait_s={raw!r} must be a number of seconds above 0 and at most {top:g}; "
            f"omit it for the server's config.async_placement_s")
    if backend != "modal":
        raise ValueError(
            f"placement_wait_s applies only where KernelBox runs its GPU work on Modal; this "
            f"server runs it on its {backend} GPU, which starts no machine (server_status "
            f"capabilities lists no placement_wait_s here); omit it")
    return value


def _coerce_gpu_task_timeout_override(st, raw, *,
                                      label: str = "gpu_task_timeout_s") -> float:
    # The cap admits the server default without widening the submission cap itself.
    default = _gpu_task_timeout(st)
    return _coerce_timeout_override(
        st, raw, label=label, default=default,
        admin_above_default=True, cap=max(_submission_timeout(st), default))


def _coerce_gpu_eval_timeout_override(st, raw, *, default: float | None = None,
                                      label: str = "gpu_eval_timeout_s",
                                      advise_max: float | None = None) -> float:
    return _coerce_timeout_override(
        st, raw, label=label,
        default=_gpu_eval_timeout(st) if default is None else default,
        admin_above_default=False, advise_max=advise_max)


def _raised_limits_reach(st) -> bool:
    """Whether an operator's raised limits reach this caller at all. Never a person-tier caller,
    whatever the operator set. And never where the GPU is Modal's: the limits are a self-host
    install's, and a GPU image deployed before them refuses the payload keys. Nor a caller with no
    server state (``st`` is None, as a test or an offline check validates an item): no state holds
    no operator's setting."""
    return st is not None and not auth._is_person() and st.settings.gpu_backend != "modal"


def eval_timeout_ceiling(st) -> float:
    """The most seconds this caller's run_cubin item may ask for as ``eval_timeout_s``: the worker's
    EVAL_TIMEOUT_MAX_S, or the operator's raised KBOX_MCP_EVAL_TIMEOUT_MAX_S where it reaches the
    caller (_raised_limits_reach). A person-tier caller always has the worker's constant
    (sched._hold_person_launches then holds them to the person limits under it)."""
    from kernelbox.one_off_run import EVAL_TIMEOUT_MAX_S
    if not _raised_limits_reach(st):
        return EVAL_TIMEOUT_MAX_S
    return max(EVAL_TIMEOUT_MAX_S, st.settings.eval_timeout_max_s)


def raised_output_bytes_cap(st) -> "int | None":
    """The operator's raised cap on the bytes one run_cubin item's outputs may total
    (KBOX_MCP_MAX_OUTPUT_BYTES), or None where the process's own cap holds
    (KBOX_ONE_OFF_MAX_OUTPUT_BYTES): unset, not above that cap, or a caller it does not reach
    (_raised_limits_reach). The worker's side of it is _run_buffers.output_bytes_cap."""
    from kernelbox._run_buffers import _max_total_output_bytes
    raised = None if st is None else st.settings.max_output_bytes
    if raised is None or not _raised_limits_reach(st) or raised <= _max_total_output_bytes():
        return None
    return raised


def raised_limits(st) -> dict:
    """server_status's capability keys for the operator's two raised limits, as this caller has
    them. A key is present only when its limit is raised for the caller, so a server at its
    defaults, and every person-tier caller, sees the capabilities it saw before."""
    from kernelbox.one_off_run import EVAL_TIMEOUT_MAX_S
    out = {}
    if eval_timeout_ceiling(st) > EVAL_TIMEOUT_MAX_S:
        out["eval_timeout_max_s"] = eval_timeout_ceiling(st)
    if raised_output_bytes_cap(st) is not None:
        out["max_output_bytes"] = raised_output_bytes_cap(st)
    return out


def _coerce_admin_gpu_type(raw) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(
            "gpu_type must be a non-empty string when provided; omit gpu_type "
            "for the server's default GPU (gpu_catalog() lists the labels)")
    auth._require_admin()
    from kerneltools.gpu_arch import normalize_gpu_label
    value = normalize_gpu_label(raw.strip())    # an old "H100!" is "H100"
    try:
        from kerneltools.gpu_arch import modal_gpu_to_sm_arches
        modal_gpu_to_sm_arches(value)
    except ValueError as exc:
        raise ValueError(f"invalid gpu_type {value!r}: {exc}") from exc
    return value


def _coerce_open_gpu_type(raw) -> str | None:
    """-> the canonical label. A fixed backend takes only its selectable
    labels; on Modal a standard token takes only opened catalog labels."""
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(
            "gpu_type must be a non-empty string when provided; omit gpu_type "
            "for the server's default GPU (gpu_catalog() lists the labels)")
    from kerneltools.gpu_arch import normalize_gpu_label
    value = normalize_gpu_label(raw.strip())    # an old "H100!" is "H100"
    from kernelbox.backends import get_config
    backend = get_config().gpu
    if backend != "modal":
        # A fixed backend cannot retarget, not even for an admin.
        from kernelbox.served_catalog import served_catalog

        def _selectable(admin):
            return [g["gpu_type"] for g in served_catalog(admin=admin)["gpus"]
                    if g["selectable"]]

        def _match(labels):
            return next((lb for lb in labels
                         if lb == value or lb.lower() == value.lower()), None)

        def _alias(admin):
            """The box's label for its board's name ("NVIDIA GeForce RTX 5070" is "RTX-5070",
            the reported case), or None."""
            cat = served_catalog(admin=admin)
            low = value.lower()
            hits = [g["gpu_type"] for g in cat["gpus"] if g["selectable"]
                    and str((g.get("facts") or {}).get("device_name") or "").strip().lower()
                    == low]
            own = cat.get("default_gpu_type")
            return own if own in hits else (hits[0] if len(hits) == 1 else None)

        is_admin = auth._is_admin()
        selectable = _selectable(is_admin)
        label = _match(selectable) or _alias(is_admin)
        if label is not None:
            return label
        if not is_admin and (_match(_selectable(True)) or _alias(True)) is not None:
            raise PermissionError(
                f"gpu_type {value!r} is not opened for standard-tier "
                "selection on this server; pick one gpu_catalog() marks "
                "selectable, omit gpu_type for the default, or ask the "
                "operator to open it (KBOX_MCP_OPEN_GPU_TYPES) or for an "
                "admin token")
        raise ValueError(
            f"gpu_type {value!r} cannot run on this server: its {backend} GPU "
            f"backend runs one device, and the selectable gpu_type(s) are "
            f"{selectable} (gpu_catalog() lists them; omit gpu_type for the "
            "default)")
    try:
        from kerneltools.gpu_arch import modal_gpu_to_sm_arches
        modal_gpu_to_sm_arches(value)
    except ValueError as exc:
        raise ValueError(f"invalid gpu_type {value!r}: {exc}") from exc
    if auth._is_admin():
        return value
    from kerneltools.gpu_catalog import (
        GpuCatalogError, gpu_entry, open_gpu_types,
    )
    try:
        entry = gpu_entry(value)
    except GpuCatalogError as exc:
        raise PermissionError(
            f"gpu_type {value!r} is not in the GPU catalog; only catalog GPUs "
            f"are selectable without admin tier — gpu_catalog() lists them "
            f"({exc})") from exc
    canonical = entry["gpu_type"]
    if canonical not in open_gpu_types():
        raise PermissionError(
            f"gpu_type {canonical!r} is not opened for standard-tier "
            "selection on this server; pick one gpu_catalog() marks "
            "selectable, omit gpu_type for the default, or ask the "
            "operator to open it (KBOX_MCP_OPEN_GPU_TYPES) or for an "
            "admin token")
    return canonical


_MAX_CUBIN_BYTES = _schema.MAX_CUBIN_BYTES


def _refuse_item_cooperative_over_kernel_params(plan, warm_steps, *,
                                                label: str) -> None:
    """The worker applies the item's cooperative to unflagged steps after its
    plan check, so their kernelParams limit and rows are checked here."""
    from kernelbox.launch_plan import WORKER_MAX_KERNEL_PARAMS, refuse_cooperative_param_bytes
    for where, steps in (("plan.steps", (plan or {}).get("steps")),
                         ("warm_steps", warm_steps)):
        for i, step in enumerate(steps or ()):
            if not isinstance(step, dict) or "cooperative" in step:
                continue
            params = step.get("params")
            if isinstance(params, list) \
                    and len(params) > WORKER_MAX_KERNEL_PARAMS:
                raise ValueError(
                    f"{label}.{where}[{i}] has {len(params)} params and the "
                    f"item's cooperative=true reaches it: cooperative "
                    "launches use the kernelParams path, which supports at "
                    f"most {WORKER_MAX_KERNEL_PARAMS} params "
                    "(WORKER_MAX_KERNEL_PARAMS)")
            refuse_cooperative_param_bytes(params, label=f"{label}.{where}[{i}].params")


def check_and_validate_plan(plan: dict) -> None:
    check_plan(plan)
    from kernelbox.launch_plan import validate_plan
    validate_plan(plan)


_MAX_RUN_CUBIN_ITEMS = _schema.MAX_RUN_BATCH_ITEMS


# CuTe template kernels run past 1.7 KB (TE's row_col_rht_gemm); the worker takes the same 4096
# (worker_state.h WORKER_MAX_FUNC_NAME_LEN)
_CUDA_SYMBOL_RE = _schema.CUDA_SYMBOL_RE


def _cxx_name_refusal(label: str, i: int, fn) -> str:
    msg = f"{label}.func_names[{i}]: invalid CUDA symbol {fn!r}"
    if isinstance(fn, str) and ("<" in fn or "::" in fn or "(" in fn):
        from kernelbox._compile_helpers import CXX_NAME_RULE
        return (f"{msg}: a C++ name is not a cubin symbol. {CXX_NAME_RULE} To see "
                "the symbols, pass the kernel's plain name: the refusal lists the "
                "cubin's entries with their C++ names")
    return msg


# Here, so validation never imports the Modal client.
_POSTURES = ("untrusted", "trusted")
POSTURE_DESCRIPTION = (
    "Omit for your default (server_status().your_posture). On Modal, "
    "'untrusted' gives each batch one single-use container. 'trusted' can "
    "reuse warm machines and group compatible items in one session. The "
    "reply reports a downgrade if the server has not granted trust.")
# compileiq_start's reply carries no posture fields, so a downgrade is silent.
POSTURE_DESCRIPTION_SILENT = (
    "Omit for your default (server_status().your_posture). On Modal only "
    "agents granted 'trusted' can reuse warm machines. Other agents get "
    "'untrusted' (one single-use container per batch).")


def _validate_input_transform(spec, *, label: str) -> None:
    # Checked, never rewritten: the worker echoes the exact request bytes.
    if not isinstance(spec, dict) or spec.get("transform") is None:
        return
    from kerneltools import quantize as _quantize
    _quantize.normalize_transform(spec["transform"], label=f"{label}.transform")
    dist = str(spec.get("distribution", "randn")).lower()
    if dist in _quantize.FORBIDDEN_DISTRIBUTIONS:
        raise ValueError(
            f"{label}.transform is not valid with distribution {dist!r} "
            "('raw'/'file' are exact caller bytes — transforming them would "
            "destroy the bit-exactness they exist for; 'special' deliberately "
            "seeds inf/NaN)")


def check_cubin_ref(ref: dict, *, where: str) -> None:
    """The shape of a staged or compressed cubin ref; the worker checks the
    bytes, size and sha once it has them."""
    _schema.validate_cubin_ref(ref, where=where)


# Closed: an unknown key refuses rather than silently degrades.
_RUN_CUBIN_ITEM_KEYS = _schema.MCP_ITEM_KEYS


_PRIORITY_CLASSES = ("background", "llm", "low", "defer")


def _whole_step_arg(whole_step) -> bool:
    if whole_step is None:
        return False
    if not isinstance(whole_step, bool):
        raise ValueError(f"whole_step must be true or false, got {whole_step!r}")
    return whole_step


def _priority_arg(priority):
    """A priority can only downgrade the token's class, never raise it."""
    if priority is None:
        return None
    p = str(priority).strip().lower()
    if p not in _PRIORITY_CLASSES:
        raise ValueError(
            f"priority {priority!r} is not accepted; it can only be one of "
            f"{list(_PRIORITY_CLASSES)} (a voluntary downgrade behind interactive "
            f"work) or absent. A token's class cannot be raised by a request.")
    return p


def unjailed_source_refusal(st, what: str) -> "str | None":
    """Why this server takes no CUDA source string, or None. With the include jail off
    (KBOX_NVRTC_INCLUDE_JAIL=off) a local server compiles a source string in its own process,
    where an #include reads any file the server's Unix user can read, its tokens file among them.
    A network server cannot tell its owner's agents from other people's work by anything a call
    carries: the owner's agents name sub-clients too, and a KernelScope serve sends its people's
    calls on its own token, some of them as itself. So it takes a source string from no caller.
    A stdio server's one caller started it, and a Modal router compiles in its containers. A
    page-only setting never reaches here on stdio today (app.py refuses page origins there, and
    the Modal page router is not local), but such a server would serve HTTP, so it counts as a
    network one. A state with no settings is no server's (a test's)."""
    from kerneltools.include_jail import JAIL_ENV, jail_required
    s = getattr(st, "settings", None)
    if jail_required() or s is None or getattr(s, "gpu_backend", None) != "local":
        return None
    if getattr(s, "transport", "stdio") == "stdio" and not getattr(s, "page_only", False):
        return None
    return (f"{what} is off on this KernelBox: its operator turned the include jail off "
            f"({JAIL_ENV}=off), so a source string would compile in the server's own process, "
            "where it could read the server's files, and a network server then takes none. Send a "
            "built cubin instead (cubins in a run item, or sass_analyze(cubin_b64=...) for its "
            "SASS), or ask the operator to turn the jail back on")


def validate_run_cubin_item(st, item: dict, *, label: str) -> dict:
    """-> the run_cubin@1 payload, refusing before dispatch what the worker would."""
    import base64
    _schema.check_item_keys(
        item,
        allowed=_RUN_CUBIN_ITEM_KEYS,
        label=label,
        error_message=lambda lbl, unk: (
            f"{lbl}: unknown keys {unk} — this server refuses what it "
            f"cannot honour; the item keys are {sorted(_RUN_CUBIN_ITEM_KEYS)} "
            "(kbox_help('run_cubin') is the schema)"),
    )
    if item.get("kernel_source") is not None:
        why = unjailed_source_refusal(st, "kernel_source")
        if why:
            raise ValueError(f"{label}: {why}")
    plan = item.get("plan")
    check_and_validate_plan(plan)
    outputs = item.get("outputs")
    if not isinstance(outputs, list) or not outputs:
        raise ValueError(
            f"{label}.outputs must be a non-empty list, got {_got(outputs)}; "
            'e.g. ["float32;n=4096"], one spec per output buffer')
    for i, o in enumerate(outputs):
        if not isinstance(o, (str, dict)):
            raise ValueError(
                f"{label}.outputs[{i}] must be a spec string such as "
                "\"float32;n=4096\" or a dict {spec, seed?, return?, expected?} "
                "(kbox_help('run_cubin'))")
    from kernelbox.one_off_run import _normalize_outputs, short_elem_outputs
    outputs_norm = _normalize_outputs(outputs, label=label)
    # The worker's per-output count rail and its output-total refusal, here so a run that must fail
    # starts no GPU container (ruling). Only literal counts are read; a count the worker
    # resolves from its context is left to it.
    from kernelbox._run_buffers import total_output_refusal
    from kernelbox._run_returns import _spec_static_size
    from kernelbox._spec_bytes import check_literal_count
    # A spec with no dtype (";n=16") takes the first input's, else float32, and one with no count takes the
    # item's n, as the worker resolves them (_session_io._resolve_inputs_and_outputs, one_off_run's n_ctx);
    # the input's dtype is read as the worker reads it (_input_dtype).
    from kernelbox.one_off_eval import _input_dtype
    ins = item.get("inputs")
    first = ins[0].get("dtype", "float32") if isinstance(ins, list) and ins and isinstance(ins[0], dict) \
        else "float32"
    try:
        default_dtype = _input_dtype(first)[0]
    except ValueError:
        default_dtype = "float32"           # the input check below refuses that dtype anyway
    item_n = item.get("n", 1)
    item_n = item_n if isinstance(item_n, int) and not isinstance(item_n, bool) and item_n >= 1 else 1
    total = 0
    for i, o in enumerate(outputs_norm):
        check_literal_count(o["spec"], label=f"{label}.outputs[{i}]")
        spec = o["spec"] if o["spec"].split(";")[0].strip() else default_dtype + o["spec"]
        if not any(part.strip().startswith("n=") for part in spec.split(";")[1:]):
            spec += f";n={item_n}"
        total += _spec_static_size(spec)[1] or 0
    # the process's cap, or an operator's raised one for a caller above the person tier
    output_cap = raised_output_bytes_cap(st)
    why = total_output_refusal(total, output_cap)
    if why is not None:
        raise ValueError(f"{label}: {why}")
    # The short element spelling, which older workers read.
    outputs = short_elem_outputs(outputs)
    # The legacy mode "full" travels as "inline".
    if any(isinstance(o, dict) and isinstance(o.get("return"), dict)
           and o["return"].get("mode") == "full" for o in outputs):
        outputs = [dict(o, **{"return": dict(o["return"], mode="inline")})
                   if isinstance(o, dict) and isinstance(o.get("return"), dict)
                   and o["return"].get("mode") == "full" else o
                   for o in outputs]
    cubins = item.get("cubins")
    kernel_source = item.get("kernel_source")
    if (cubins is None) == (kernel_source is None):
        raise ValueError(
            f"{label}: exactly one of 'cubins' / 'kernel_source' is required, "
            f"got {'neither' if cubins is None else 'both'}")
    payload: dict = {"kind": _schema.SCHEMA_KIND, "plan": plan, "outputs": outputs}
    if output_cap is not None:
        # the worker checks the resolved sizes, a count it works out from the plan's vars
        # included, against its process's cap unless the payload names the raised one
        payload["max_output_bytes"] = output_cap
    if cubins is not None:
        if not isinstance(cubins, list) or not cubins:
            raise ValueError(
                f"{label}.cubins must be a non-empty list, got {_got(cubins)}")
        if len(cubins) > _MAX_CUBINS_PER_ITEM:
            raise ValueError(
                f"{label}.cubins too long: {len(cubins)} > {_MAX_CUBINS_PER_ITEM} "
                "cubins per item")
        func_names = item.get("func_names")
        if not isinstance(func_names, list) \
                or len(func_names) != len(cubins):
            got = (f"{len(func_names)} name(s)" if isinstance(func_names, list)
                   else _got(func_names))
            raise ValueError(
                f"{label}.func_names must be a list matching cubins length "
                f"({len(cubins)} cubin(s), got {got}): one kernel entry name "
                "per cubin, since a cubin has no source to auto-detect the "
                "entry from")
        max_encoded = _MAX_CUBIN_BYTES * 2
        for i, b64 in enumerate(cubins):
            if isinstance(b64, dict):
                check_cubin_ref(b64, where=f"{label}.cubins[{i}]")
                continue
            if not isinstance(b64, str):
                raise ValueError(
                    f"{label}.cubins[{i}] must be str (base64) or a "
                    "{'file', 'sha256'} staged-cubin reference")
            if len(b64) > max_encoded:
                raise ValueError(
                    f"{label}.cubins[{i}]: encoded base64 too large "
                    f"({len(b64)} characters, max {max_encoded})")
            try:
                data = base64.b64decode(b64, validate=True)
            except Exception as exc:
                raise ValueError(
                    f"{label}.cubins[{i}]: invalid base64: {exc}") from exc
            if len(data) > _MAX_CUBIN_BYTES:
                from kernelbox._run_gpu import CUBIN_CAP_HINT
                raise ValueError(
                    f"{label}.cubins[{i}]: too large ({len(data)} bytes, "
                    f"max {_MAX_CUBIN_BYTES} bytes = 10 MiB)" + CUBIN_CAP_HINT)
            if len(data) < 4 or data[:4] != b"\x7fELF":
                raise ValueError(
                    f"{label}.cubins[{i}]: decoded bytes don't start with "
                    "ELF magic (\\x7fELF) — not a valid cubin")
        for i, fn in enumerate(func_names):
            if not isinstance(fn, str) or not _CUDA_SYMBOL_RE.fullmatch(fn):
                raise ValueError(
                    f"{label}.func_names[{i}]: invalid CUDA symbol {fn!r}; "
                    "give the kernel's symbol as the cubin names it (the "
                    "mangled _Z... name unless the kernel is extern \"C\"): "
                    "letters, digits, _, $ and ., not starting with a digit")
        payload["cubins_b64"] = cubins
        payload["func_names"] = func_names
    else:
        ok_src = isinstance(kernel_source, str) and kernel_source
        ok_src = ok_src or (isinstance(kernel_source, list) and kernel_source
                            and all(isinstance(s, str) and s
                                    for s in kernel_source))
        if not ok_src:
            raise ValueError(
                f"{label}.kernel_source must be a non-empty str or list[str], "
                f"got {_got(kernel_source)}")
        payload["kernel_source"] = kernel_source
        if item.get("func_names") is not None:
            from kernelbox.one_off_run import check_kernel_source_func_names
            fns = item["func_names"]
            check_kernel_source_func_names(
                fns, len(kernel_source) if isinstance(kernel_source, list)
                else 1, label=label)
            for i, fn in enumerate(fns if isinstance(fns, list) else [fns]):
                if not _CUDA_SYMBOL_RE.fullmatch(fn):
                    raise ValueError(_cxx_name_refusal(label, i, fn))
            payload["func_names"] = item["func_names"]
    from kernelbox._compiled_view import normalize_return_compiled
    rc = normalize_return_compiled(item.get("return_compiled"),
                                   label=f"{label}.return_compiled")
    if rc is not None:
        if cubins is not None:
            raise ValueError(
                f"{label}.return_compiled is for kernel_source items: a "
                "cubins item already holds its bytes; sass_analyze("
                "cubin_b64=...) disassembles a cubin")
        payload["return_compiled"] = rc
    from kernelbox.nvrtc import check_wire_math
    math_choice = check_wire_math(item.get("math"), label=label,
                                  kernel_source=cubins is None)
    if math_choice is not None:
        payload["math"] = math_choice
    # The worker also bounds the decoded bytes.
    max_blob_encoded = 96 * 1024 * 1024

    def _cap_blob(d, where):
        if isinstance(d, dict) and isinstance(d.get("data_b64"), str) \
                and len(d["data_b64"]) > max_blob_encoded:
            raise ValueError(
                f"{where}: data_b64 is {len(d['data_b64'])} bytes encoded "
                f"(max {max_blob_encoded} = 96 MiB); upload large data with "
                "stage_blob and pass it as a file (kbox_help('stage_blob'))")

    inputs = item.get("inputs")
    if inputs is not None:
        if not isinstance(inputs, list):
            raise ValueError(
                f"{label}.inputs must be a list of input specs, got "
                f"{_got(inputs)}")
        if len(inputs) > _MAX_INPUTS:
            raise ValueError(
                f"{label}.inputs too long: {len(inputs)} > {_MAX_INPUTS} "
                "inputs per item; pack several buffers into one input")
        for i, spec in enumerate(inputs):
            _cap_blob(spec, f"{label}.inputs[{i}]")
            _check_input_spec(spec, {}, label=f"{label}.inputs[{i}]")
            _validate_input_transform(spec, label=f"{label}.inputs[{i}]")
        payload["inputs"] = inputs
    for i, o in enumerate(outputs):
        if isinstance(o, dict):
            seed = o.get("seed")
            if isinstance(seed, dict) and "nonfinite" in seed:
                from .._seed_nonfinite import validate as validate_nonfinite
                validate_nonfinite(seed["nonfinite"], label=f"{label}.outputs[{i}].seed.nonfinite")
            if seed is not None and (not isinstance(seed, dict) or not (
                    {"data_b64", "fill", "pattern", "file", "artifact"} & set(seed))):
                raise ValueError(
                    f"{label}.outputs[{i}].seed must be one of {{data_b64, encoding?}}, "
                    "{fill: 'zeros'} (plural), {pattern: <name>, elem?, seed?, salt?} "
                    f"(names: {meta_tools._seed_pattern_names()}; 'zero', singular, is a pattern), "
                    "{file: 'staging/<name>', sha256?}, {artifact: <handle>, elem?} "
                    "(kbox_help('stage_blob')), {fill: 'page_side', buffer: "
                    "{output|input: j}}, {fill: 'side_hash'} "
                    "(kbox_help('page_side')), {fill: 'sm_side', method?} or "
                    "{fill: 'sm_supplemental'} — a shape the worker would "
                    "refuse after a GPU round trip is refused here")
            from kernelbox import _page_side_run, _sm_side_run
            if _page_side_run.is_fill(seed):
                _page_side_run.validate_seed(i, seed, len(outputs))
            elif _sm_side_run.is_fill(seed):
                _sm_side_run.validate_seed(i, seed)
            _cap_blob(seed, f"{label}.outputs[{i}].seed")
            _cap_blob(o.get("expected"), f"{label}.outputs[{i}].expected")
    from kernelbox import _sm_side_run
    _sm_side_run.check_seeds(outputs)
    if item.get("defines") is not None:
        payload["defines"] = item["defines"]
    payload["kernel_scratch_mib"] = _coerce_kernel_scratch_mib(
        item.get("kernel_scratch_mib"))
    n = item.get("n", 1)
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError(f"{label}.n must be a positive int, got {_echo(n)}")
    payload["n"] = n
    seed = item.get("seed", 0)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(f"{label}.seed must be an int, got {_echo(seed)}")
    payload["seed"] = seed
    from kernelbox.one_off_run import (EVAL_TIMEOUT_MAX_S, normalize_bench_pre_steps,
                                       normalize_run_benchmark, normalize_run_l2_start,
                                       normalize_run_warm_steps)
    if item.get("eval_timeout_s") is not None:
        ceiling = eval_timeout_ceiling(st)
        ev = _coerce_gpu_eval_timeout_override(st,
            item["eval_timeout_s"], label=f"{label}.eval_timeout_s",
            advise_max=ceiling)
        if ev > ceiling:
            # The worker would clamp it with no echo.
            fix = f"ask for at most {ceiling:g} s"
            if _gpu_eval_timeout(st) <= ceiling:
                fix += (f", or omit {label}.eval_timeout_s for the default "
                        f"{_gpu_eval_timeout(st):g} s")
            raise ValueError(
                f"{label}.eval_timeout_s={ev:g} exceeds the per-launch "
                f"watchdog cap of {ceiling:g} s; {fix}")
        payload["eval_timeout_s"] = ev
        if ev > EVAL_TIMEOUT_MAX_S:
            # past the worker's own ceiling under the operator's: the worker clamps to its own
            # unless the payload names the raised one (_run_gpu.eval_timeout_max_s)
            payload["eval_timeout_max_s"] = ceiling
    bench = normalize_run_benchmark(item.get("benchmark"), label=f"{label}.benchmark")
    if bench is not None:
        bt = bench.get("benchtime", 1.0)
        if not isinstance(bt, (int, float)) or bt <= 0 or bt > 10:
            raise ValueError(
                f"{label}.benchmark.benchtime must be in (0, 10] seconds, "
                f"got {_echo(bt)}")
        # Power on is the default and is never sent (an older worker refuses
        # the key); a server-off is sent on every timed item.
        from kernelbox import power_sampler as _power
        if _power.REQUEST_KEY not in bench and not st.settings.power_samples:
            bench[_power.REQUEST_KEY] = False
        payload["benchmark"] = bench
        from kernelbox.one_off_run import _refuse_bench_with_globals
        _refuse_bench_with_globals(bench, plan.get("steps"), label=label)
    l2_start = normalize_run_l2_start(item, label=label)
    if l2_start is not None:
        payload["l2_start"] = l2_start
    warm_steps = normalize_run_warm_steps(item, label=label)
    if warm_steps is not None:
        check_plan({"steps": warm_steps})
        payload["warm_steps"] = warm_steps
    pre_steps = normalize_bench_pre_steps(item, label=label)
    if pre_steps is not None:
        check_plan({"steps": pre_steps})
        payload["benchmark"]["pre_steps"] = pre_steps
    if item.get("per_step_dispatch") is not None:
        payload["per_step_dispatch"] = bool(item["per_step_dispatch"])
    per_gpu = item.get("per_gpu_readback")
    if per_gpu is not None:
        from .. import _run_per_gpu
        try:
            # the evaluator's own preflight, so a bad ask fails before the dispatch
            want = _run_per_gpu.wanted({"per_gpu_readback": per_gpu,
                                        "outputs": item.get("outputs"),
                                        "inputs": item.get("inputs")})
        except ValueError as e:
            raise ValueError(f"{label}.{e}") from None
        if want is not None:
            payload["per_gpu_readback"] = per_gpu
    # Bool only: coercing a typo could silently drop grid barriers.
    coop = item.get("cooperative")
    if coop is not None:
        if not isinstance(coop, bool):
            raise ValueError(
                f"{label}.cooperative must be a bool (true/false), got "
                f"{type(coop).__name__}={coop!r}")
        payload["cooperative"] = coop
        if coop:
            _refuse_item_cooperative_over_kernel_params(
                plan, warm_steps, label=label)
    share = item.get("share_identical_cubins")
    if share is not None:
        if not isinstance(share, bool):
            raise ValueError(
                f"{label}.share_identical_cubins must be a bool "
                f"(true/false), got {type(share).__name__}")
        payload["share_identical_cubins"] = share
    own = item.get("own_session")
    if own is not None:
        if not isinstance(own, bool):
            raise ValueError(
                f"{label}.own_session must be a bool "
                f"(true/false), got {type(own).__name__}")
        payload["own_session"] = own
    if item.get("defines") is not None:
        dfn = item["defines"]
        nonempty = bool(dfn) if isinstance(dfn, (dict, list)) else True
        if cubins is not None:
            if nonempty:
                raise ValueError(
                    f"{label}.defines are only valid with kernel_source "
                    "(NVRTC -D); a prebuilt cubin cannot be recompiled")
        else:
            _kcount = len(kernel_source) if isinstance(kernel_source, list) \
                else 1
            payload["defines"] = _normalize_defines(
                dfn, kernel_count=_kcount, label=f"{label}.defines")
    numscope = _normalize_numscope_options(
        item.get("numscope"), label=f"{label}.numscope")
    if numscope is not None:
        payload["numscope"] = numscope
    san = item.get("sanitizer")
    if san is not None and san is not False:
        from kernelbox import run_sanitizer
        try:
            norm = run_sanitizer.normalize(san)
        except ValueError as exc:
            raise ValueError(f"{label}.sanitizer: {exc}") from exc
        if norm is not None:
            payload["sanitizer"] = norm
    core = item.get("coredump")
    if core is not None and core is not False:
        from kernelbox import _run_coredump
        from kernelbox.one_off_run import _refuse_coredump_combinations
        try:
            norm = _run_coredump.normalize(core)
        except ValueError as exc:
            raise ValueError(f"{label}.coredump: {exc}") from exc
        if norm is not None:
            try:
                _refuse_coredump_combinations(item)
            except ValueError as exc:
                raise ValueError(f"{label}: {exc}") from exc
            payload["coredump"] = norm
    rep_spec = item.get("repeat")
    if rep_spec is not None:
        from kernelbox.one_off_run import check_repeat_payload, normalize_repeat_spec
        payload["repeat"] = normalize_repeat_spec(rep_spec, label=f"{label}.repeat")
        check_repeat_payload(payload, outputs_norm, plan, label=f"{label}.repeat")
    if item.get("launch_attrs") is not None:
        payload["launch_attrs"] = _launch_attrs_of(item, plan, label)
    stop = item.get("background_stop")
    if stop is not None:
        if not isinstance(stop, dict) or isinstance(stop.get("output"), bool) \
                or not isinstance(stop.get("output"), int) or stop["output"] < 0:
            raise ValueError(f"{label}.background_stop must be "
                             "{'output': <non-negative output index>}, got "
                             f"{_echo(stop)}")
        payload["background_stop"] = {"output": stop["output"]}
    salvage = item.get("salvage")
    if salvage is not None:
        from kernelbox._hang_salvage import normalize_salvage
        payload["salvage"] = normalize_salvage(
            salvage, n_outputs=len(outputs), label=f"{label}.salvage")
    payload.update(_validate_exec_side(item, label))
    # On the normalized launch_attrs, which hold no None field.
    _schema.check_exec_side_l2(payload, payload.get("launch_attrs"), label=label)
    return payload


def _validate_exec_side(item: dict, label: str) -> dict:
    """``exec_side`` (0, 1 or "any"), ``exec_supplemental``, ``exec_sm_count`` and
    ``exec_coschedule`` -> their payload keys, or {}. The rules and the cuda.h reasons for them
    are in rsi_core.run_cubin_schema.validate_exec_side."""
    return _schema.validate_exec_side(item, label=label)


def _one_domain_refusal() -> str | None:
    """Why this server's local GPU has one locality domain; None when unknown (Modal picks per
    item)."""
    try:
        from kernelbox.backends import get_config
        from kerneltools.gpu_catalog import backend_device_info
        dev = backend_device_info(get_config()) or {}
    except Exception:
        return None
    arch = None if dev.get("error") else dev.get("sm_arch")
    if not arch:
        return None
    from rsi_core.arches import locality_refusal
    return locality_refusal(arch, gpu=dev.get("device_name"))


def _run_gpu_one_domain_refusal(gpu_type: str | None) -> str | None:
    """A Modal label qualifies only when every arch it may select has two locality domains."""
    try:
        from kernelbox.backends import get_config
        cfg = get_config()
    except Exception:
        return None
    if cfg.gpu == "local":
        return _one_domain_refusal()
    if cfg.gpu != "modal":
        return None
    label = gpu_type or cfg.modal_gpu_type
    try:
        from kerneltools.gpu_arch import modal_gpu_to_sm_arches
        arches = modal_gpu_to_sm_arches(label)
    except Exception:
        return None
    from rsi_core.arches import locality_capable, locality_refusal
    without = [a for a in arches if locality_capable(a) is False]
    return locality_refusal(without[0], gpu=label) if without else None


def _refuse_placement_off_locality_arch(payload: dict, label: str,
                                        gpu_type: str | None) -> None:
    """Refuse placement before dispatch on a GPU with one locality domain (only sm_100a and
    sm_103a have two), where no buffer can sit on a die side. A multi-GPU plan places one copy
    of each buffer per GPU, on that GPU's own domain of the side asked."""
    asked = [f"{label}.{kind}[{i}].place"
             for kind in ("inputs", "outputs")
             for i, b in enumerate(payload.get(kind) or [])
             if isinstance(b, dict) and b.get("place") is not None]
    if not asked:
        return
    why = _run_gpu_one_domain_refusal(gpu_type)
    if why:
        raise ValueError(
            f"{', '.join(asked)}: {why}. Take the placement out, or run on a B200/B300 "
            "(kbox_help('place'))")


def _run_gpu_arches(gpu_type: str | None):
    """-> (every arch a run label may select, the GPU's name), or (None, None)."""
    try:
        from kernelbox.backends import get_config
        cfg = get_config()
    except Exception:
        return None, None
    if cfg.gpu == "local":
        try:
            from kerneltools.gpu_catalog import backend_device_info
            dev = backend_device_info(cfg) or {}
        except Exception:
            return None, None
        arch = None if dev.get("error") else dev.get("sm_arch")
        return ([arch], dev.get("device_name")) if arch else (None, None)
    if cfg.gpu != "modal":
        return None, None
    label = gpu_type or cfg.modal_gpu_type
    try:
        from kerneltools.gpu_arch import modal_gpu_to_sm_arches
        return list(modal_gpu_to_sm_arches(label)), label
    except Exception:
        return None, None


#: The seed fills that need the GPU's two L2 sides (_refuse_page_side_without_l2_sides).
_PAGE_SIDE_FILLS = ("page_side", "side_hash")


def _page_side_seeds(payload: dict, fields=("outputs", "buffers")):
    for field in fields:
        for index, buffer in enumerate(payload.get(field) or []):
            seed = buffer.get("seed") if isinstance(buffer, dict) else None
            if isinstance(seed, dict) and seed.get("fill") in _PAGE_SIDE_FILLS:
                yield field, index, buffer, seed


#: The fields of a call, and of each of its items, that hold its buffers: the two checks read a
#: buffer's place in inputs and outputs, and its page_side seed in outputs and buffers.
_BUFFER_FIELDS = ("inputs", "outputs", "buffers")
#: The most buffers and items reads_local_gpu_facts looks at in one call. The caps allow 66,048 at
#: most (512 admin items, each with 64 inputs, 32 outputs and 32 buffers), so a call past this is
#: refused later anyway; it is taken to read the GPU's facts, and waits for the probe off the loop
#: rather than hold the loop for the rest of its list.
_FACTS_WALK_MOST = 100_000


def _call_payloads(arguments: dict):
    """The call itself, then each of its items: what the checks read buffers from."""
    yield arguments
    items = arguments.get("items")
    if isinstance(items, list):
        yield from items


def reads_local_gpu_facts(arguments: dict) -> bool:
    """Whether checking a tool call's arguments reads the local GPU's facts: they name a gpu_type
    (checked against the served catalog), place a buffer (_refuse_placement_off_locality_arch) or
    seed one page_side (_refuse_page_side_without_l2_sides). Those checks run on the event loop,
    where the GPU's driver is never probed, so app._bind probes it off the loop first, and only for
    such a call: any other call never waits for the driver. This too runs on the event loop
    for every call, so it looks only where the checks look: at each buffer of the call and of each
    of its items (_BUFFER_FIELDS), and at every element of such a list, since a list may mix specs
    and buffers (outputs=["float32;n=16", {"spec": ..., "place": ...}]). It never looks inside a
    buffer or at a plan, so neither an input's inline values (near 30 million in a body at the
    64 MiB cap) nor a batch's plan steps and params cost it anything. Past _FACTS_WALK_MOST buffers
    and items it stops, answering True."""
    if arguments.get("gpu_type") is not None:
        return True
    left = _FACTS_WALK_MOST
    for payload in _call_payloads(arguments):
        left -= 1
        if left < 0:
            return True
        if not isinstance(payload, dict):
            continue
        for field in _BUFFER_FIELDS:
            buffers = payload.get(field)
            if not isinstance(buffers, list):
                continue
            for buffer in buffers:
                left -= 1
                if left < 0:
                    return True
                if not isinstance(buffer, dict):
                    continue
                seed = buffer.get("seed")
                if buffer.get("place") is not None or \
                        (isinstance(seed, dict) and seed.get("fill") in _PAGE_SIDE_FILLS):
                    return True
    return False


def _page_side_tables(payload: dict, label: str) -> list:
    return [f"{label}.{field}[{index}].seed"
            for field, index, _buffer, _seed in _page_side_seeds(payload)]


def _page_side_wanted(payload: dict) -> tuple:
    """-> ({key: target}, hash keys): output indices for a run, buffer names for a profile."""
    page, hashes = {}, set()
    field = "outputs" if "outputs" in payload else "buffers"
    for _field, index, buffer, seed in _page_side_seeds(payload, (field,)):
        key = index if field == "outputs" else buffer.get("name")
        if seed["fill"] == "side_hash":
            hashes.add(key)
        elif field == "buffers":
            page[key] = seed.get("buffer")
        elif isinstance(seed.get("buffer"), dict) and len(seed["buffer"]) == 1:
            page[key] = tuple(next(iter(seed["buffer"].items())))
    return page, hashes


def _page_side_batch_gate(results: list, payloads: list) -> None:
    """Results of the wrong count cannot be paired: all fail if any table was asked."""
    if len(results) == len(payloads):
        for r, p in zip(results, payloads):
            _page_side_result_gate(r, p)
        return
    if not any(isinstance(p, dict) and _page_side_tables(p, "item")
               for p in payloads):
        return
    for r in results:
        if isinstance(r, dict) and r.get("ok") is True:
            r["ok"] = False
            r["error"] = (f"page_side: the backend returned {len(results)} "
                          f"result(s) for {len(payloads)} item(s), so no "
                          "result can be matched to the tables its item "
                          "asked for")
            r["error_type"] = "PageSideNotConfirmed"


def _refuse_repeat_reference_outputs(payloads: list, i: int, label: str) -> None:
    """The worker's check of the outputs judged against an earlier item, before dispatch."""
    ref = (payloads[i].get("repeat") or {}).get("reference")
    if ref is None:
        return
    from kernelbox.one_off_run import (_normalize_outputs, _repeat_judged,
                                       check_reference_outputs)
    judged = _repeat_judged(payloads[i], _normalize_outputs(
        payloads[i]["outputs"], label=label))
    check_reference_outputs(ref["item"], len(payloads[ref["item"]]["outputs"]),
                            judged, label=f"{label}.repeat")


def _refuse_output_references(payloads: list, i: int, label: str) -> None:
    """Each ``outputs[].reference`` names an earlier item and one of its outputs, before
    dispatch (the shape was checked with the item)."""
    for j, o in enumerate(payloads[i].get("outputs") or ()):
        ref = o.get("reference") if isinstance(o, dict) else None
        if ref is None:
            continue
        k, out = ref["item"], ref["output"]
        if not k < i:
            span = (f"0..{i - 1}" if i
                    else f"none here: {label} is the first item")
            raise ValueError(
                f"{label}.outputs[{j}].reference.item must name an EARLIER item "
                f"of this batch ({span}), got {k}: put the reference item before "
                "the items that compare with it")
        n_ref = len(payloads[k].get("outputs") or ())
        if not out < n_ref:
            raise ValueError(
                f"{label}.outputs[{j}].reference.output is {out}, but item {k} has "
                f"{n_ref} output{'' if n_ref == 1 else 's'}")


def _refuse_numscope_truth(payloads: list, i: int, label: str, *,
                           inherited: bool = False) -> None:
    """Truth names an earlier item holding every compared output; an inherited
    truth's refusal says how to opt out."""
    from kernelbox.one_off_run import (_normalize_outputs,
                                       check_numscope_truth_reference,
                                       numscope_truth, numscope_truth_outputs)
    truth = numscope_truth(payloads[i])
    if truth is None:
        return
    where = (" (inherited from the tool-level numscope: give "
             f"{label} its own numscope, false or without truth)"
             if inherited else "")
    k = truth["item"]
    if not k < i:
        span = (f"0..{i - 1}" if i
                else f"none here: {label} is the first item")
        raise ValueError(
            f"{label}.numscope.truth.item must name an EARLIER item of this "
            f"batch ({span}), got {k}: put the truth item before the items "
            f"that compare with it{where}")
    try:
        outs = numscope_truth_outputs(truth, _normalize_outputs(
            payloads[i]["outputs"], label=label), label=f"{label}.numscope")
        check_numscope_truth_reference(
            k, len(payloads[k]["outputs"]), outs, label=f"{label}.numscope")
    except ValueError as exc:
        raise ValueError(f"{exc}{where}") from None


_NUMSCOPE_TRUTH_NOT_HONOURED = (
    "numscope.truth asked for item {k}'s first run as the truth, but the GPU "
    "worker is older than this server and does not know the key: its "
    "numscope block does not echo numscope.truth, so its cases (if any) "
    "compare with something else. They were dropped; the run itself and "
    "its ok stand (numscope never changes ok). The GPU worker must be "
    "redeployed before numscope.truth can run; until then return item {k}'s "
    "output to the volume, promote_blob it and pass it as expected.file")


def _numscope_truth_batch_gate(results: list, payloads: list) -> None:
    """Drop numscope cases whose truth the worker did not echo; ok stands."""
    if len(results) == len(payloads):
        pairs = [(r, numscope_truth_of(p)) for r, p in zip(results, payloads)]
    elif any(numscope_truth_of(p) is not None for p in payloads):
        pairs = [(r, {"item": None}) for r in results
                 if isinstance(r, dict) and "numscope" in r]
    else:
        return
    for r, truth in pairs:
        if truth is None or not isinstance(r, dict) \
                or r.get("error") or r.get("error_type"):
            continue
        ns = r.get("numscope")
        echo = ns.get("truth") if isinstance(ns, dict) else None
        if isinstance(echo, dict) and (truth.get("item") is None
                                       or echo.get("item") == truth.get("item")):
            continue
        r["numscope"] = {
            "cases": [], "cases_skipped": 0,
            "error": _NUMSCOPE_TRUTH_NOT_HONOURED.format(
                k="k" if truth.get("item") is None else truth["item"]),
            "error_type": "NumscopeTruthNotHonoured"}


def numscope_truth_of(payload) -> "dict | None":
    from kernelbox.one_off_run import numscope_truth
    truth = numscope_truth(payload)
    return truth if isinstance(truth, dict) else None


def _asks_repeat_tolerance(payload) -> bool:
    rep = payload.get("repeat") if isinstance(payload, dict) else None
    ref = rep.get("reference") if isinstance(rep, dict) else None
    return isinstance(ref, dict) and (ref.get("atol") is not None
                                      or ref.get("rtol") is not None)


_REPEAT_TOLERANCE_NOT_JUDGED = (
    "repeat.reference asked for atol/rtol, but the GPU worker sent back no "
    "repeat.tolerance: the worker is older than this server and compared "
    "the bytes instead (its byte verdict is under repeat). No tolerance "
    "verdict exists for this item; the GPU worker must be redeployed "
    "before a tolerance compare can run")


def _asks_repeat_report_only(payload) -> bool:
    rep = payload.get("repeat") if isinstance(payload, dict) else None
    ref = rep.get("reference") if isinstance(rep, dict) else None
    return isinstance(ref, dict) and ref.get("judge") is False


_REPEAT_REFERENCE_JUDGED = (
    "repeat.reference asked for judge: false (stats only), but the GPU "
    "worker is older than this server and does not know the key: its "
    "result does not echo repeat.reference.judge false, so any ok, wrong or "
    "stats in it are not the stats-only compare asked for. The GPU worker "
    "must be redeployed before a judge: false compare can run; until then "
    "drop judge and read the judged result")

_REPEAT_REFERENCE_JUDGE_REFUSED = (
    "repeat.reference asked for judge: false (stats only), but the GPU "
    "worker is older than this server and refused the key: the item was "
    "not run. The GPU worker must be redeployed before a judge: false "
    "compare can run; until then drop judge to get the judged compare")


def _repeat_report_only_batch_gate(results: list, payloads: list) -> None:
    """Fail a judge: false item whose result does not echo it, telling an old
    worker's refusal from a judged result."""
    if len(results) == len(payloads):
        pairs = list(zip(results, payloads))
    elif any(_asks_repeat_report_only(p) for p in payloads):
        pairs = [(r, {"repeat": {"reference": {"judge": False}}}) for r in results]
    else:
        return
    for r, p in pairs:
        if not isinstance(r, dict) or not _asks_repeat_report_only(p):
            continue
        err = str(r.get("error") or "")
        if r.get("error") or r.get("error_type"):
            if "unknown keys" in err and "'judge'" in err:
                r["ok"] = False
                r["error"] = (f"{_REPEAT_REFERENCE_JUDGE_REFUSED} (the worker "
                              f"said: {err})")
                r["error_type"] = "RepeatReferenceJudged"
            continue        # its own error: nothing was judged
        rep = r.get("repeat")
        ref = rep.get("reference") if isinstance(rep, dict) else None
        if isinstance(ref, dict) and ref.get("judge") is False:
            continue
        if not isinstance(rep, dict) and r.get("ok") is not True:
            continue        # it stopped before the compare: nothing to relabel
        r["ok"] = False
        r["error"] = _REPEAT_REFERENCE_JUDGED
        r["error_type"] = "RepeatReferenceJudged"


def _repeat_tolerance_batch_gate(results: list, payloads: list) -> None:
    """Fail an atol/rtol item that came back with a byte verdict instead of a tolerance one."""
    _repeat_report_only_batch_gate(results, payloads)
    if len(results) == len(payloads):
        pairs = list(zip(results, payloads))
    elif any(_asks_repeat_tolerance(p) for p in payloads):
        pairs = [(r, {"repeat": {"reference": {"atol": 0.0}}}) for r in results]
    else:
        return
    for r, p in pairs:
        if not isinstance(r, dict) or not _asks_repeat_tolerance(p) \
                or r.get("error") or r.get("error_type"):
            continue
        rep = r.get("repeat")
        if isinstance(rep, dict) and isinstance(rep.get("tolerance"), dict):
            continue
        if not isinstance(rep, dict) and r.get("ok") is not True:
            continue        # it stopped before the compare: nothing to relabel
        r["ok"] = False
        r["error"] = _REPEAT_TOLERANCE_NOT_JUDGED
        r["error_type"] = "RepeatToleranceNotJudged"


_RETURN_OFFSET_NOT_HONOURED = (
    "outputs[{outs}].return.offset asked for a slice that starts past byte "
    "0, but the GPU worker is older than this server and does not know the "
    "key: its output entry has no matching return_offset, so its bytes are "
    "the buffer's PREFIX, not the slice. They were dropped (the entry says "
    "'omitted'). The GPU worker must be redeployed before an offset can be "
    "read; until then read a prefix with return.max_bytes, or the whole "
    "buffer with {{'mode': 'volume'}} and page it with fetch_blob's offset")

_RETURN_BYTE_FIELDS = ("data", "values", "file", "full", "head", "head_values",
                       "head_dtype", "head_bytes", "full_bytes")


def _asked_offsets(payload) -> dict:
    # Offset 0 needs no echo: an old worker's prefix is that slice.
    outs = payload.get("outputs") if isinstance(payload, dict) else None
    asked = {}
    for i, o in enumerate(outs if isinstance(outs, list) else ()):
        ret = o.get("return") if isinstance(o, dict) else None
        off = ret.get("offset") if isinstance(ret, dict) else None
        if isinstance(off, int) and not isinstance(off, bool) and off > 0:
            asked[i] = off
    return asked


def _drop_unsliced(entry, off: int) -> bool:
    """Drop the bytes of an output whose offset the worker did not echo: they are its prefix."""
    if not isinstance(entry, dict) or entry.get("return_offset") == off:
        return False
    if not any(k in entry for k in _RETURN_BYTE_FIELDS) \
            and entry.get("encoding") != "volume":
        return False                         # no bytes to mislabel
    for k in _RETURN_BYTE_FIELDS:
        entry.pop(k, None)
    if entry.get("encoding") == "volume":
        entry.pop("sha256", None)            # it named the prefix's blob
    entry["encoding"] = "none"
    entry["returned_bytes"] = 0
    entry["omitted"] = (f"return.offset {off} was not honoured by the GPU "
                        "worker (no return_offset echo): its bytes were the "
                        "prefix, so they were dropped")
    return True


def _return_offset_batch_gate(results: list, payloads: list) -> None:
    asks = [_asked_offsets(p) for p in payloads]
    if not any(asks):
        return
    if len(results) == len(payloads):
        pairs = list(zip(results, asks))
    else:
        union: dict = {}
        for a in asks:
            union.update(a)
        pairs = [(r, union) for r in results]
    for r, asked in pairs:
        if not isinstance(r, dict) or not asked:
            continue
        outs = r.get("outputs") if isinstance(r.get("outputs"), list) else []
        bad = [i for i, off in sorted(asked.items())
               if i < len(outs) and _drop_unsliced(outs[i], off)]
        salvage = r.get("salvage")
        for snap in (salvage.get("snapshots") or []
                     if isinstance(salvage, dict) else []):
            for e in (snap.get("outputs") or []
                      if isinstance(snap, dict) else []):
                i = e.get("index") if isinstance(e, dict) else None
                if isinstance(i, int) and i in asked:
                    _drop_unsliced(e, asked[i])
        if bad and not (r.get("error") or r.get("error_type")):
            r["ok"] = False
            r["error"] = _RETURN_OFFSET_NOT_HONOURED.format(
                outs=", ".join(str(i) for i in bad))
            r["error_type"] = "ReturnOffsetNotHonoured"


def _power_batch_gate(results: list, payloads: list, *,
                      server_off: bool = False) -> None:
    """Say when the worker sent no power block; power is advisory, so ok and
    the timings stand."""
    from kernelbox import power_sampler as _power
    for r in results:
        err = r.get("error") if isinstance(r, dict) else None
        if isinstance(err, str) and "unsupported options" in err \
                and f"'{_power.REQUEST_KEY}'" in err and _power.REFUSED_HINT not in err:
            r["error"] = f"{err}: {_power.REFUSED_HINT}" + (
                f"; {_power.SERVER_OFF_HINT}" if server_off else "")
    if len(results) != len(payloads):
        return
    for r, p in zip(results, payloads):
        bench = p.get("benchmark") if isinstance(p, dict) else None
        if not isinstance(r, dict) or not isinstance(bench, dict) \
                or bench.get(_power.REQUEST_KEY) is False:
            continue
        b = r.get("benchmark")
        if not isinstance(b, dict) or b.get("withheld"):
            continue            # no timings: nothing to say power for
        got = b.get(_power.RESULT_KEY)
        if not isinstance(got, dict):
            b[_power.RESULT_KEY] = {"unavailable": _power.NOT_HONOURED}
        elif _power.wants_raw(bench) and _power.RAW_RESULT_KEY not in got \
                and not ({"off", "unavailable"} & set(got)):
            got[_power.RAW_RESULT_KEY] = {"unavailable": _power.RAW_NOT_HONOURED}


def _phased_batch_gate(results: list, payloads: list) -> None:
    """Say when the worker did not honour benchmark.phased:
    an older worker's refusal of the key gains the redeploy hint, and a result without the
    phased block is marked not honoured, so no reader takes its timings for phased ones."""
    from kerneltools import phased as _phased

    from kernelbox._run_bench_spec import PHASED_NOT_HONOURED, PHASED_REFUSED_HINT
    for r in results:
        err = r.get("error") if isinstance(r, dict) else None
        if isinstance(err, str) and "unsupported options" in err \
                and f"'{_phased.REQUEST_KEY}'" in err and PHASED_REFUSED_HINT not in err:
            r["error"] = f"{err}: {PHASED_REFUSED_HINT}"
    if len(results) != len(payloads):
        return
    for r, p in zip(results, payloads):
        bench = p.get("benchmark") if isinstance(p, dict) else None
        if not isinstance(r, dict) or not isinstance(bench, dict) \
                or _phased.REQUEST_KEY not in bench:
            continue
        b = r.get("benchmark")
        if not isinstance(b, dict) or b.get("withheld"):
            continue            # no timings: nothing to say phased timing for
        got = b.get(_phased.REQUEST_KEY)
        if not (isinstance(got, dict) and got.get("schema") == _phased.SCHEMA):
            b[_phased.REQUEST_KEY] = {"unavailable": PHASED_NOT_HONOURED}


def _refuse_page_side_without_l2_sides(payload: dict, label: str,
                                       gpu_type: str | None) -> None:
    """Refuse page_side unless every arch the label may select has two L2 sides."""
    asked = _page_side_tables(payload, label)
    if not asked:
        return
    arches, gpu = _run_gpu_arches(gpu_type)
    if not arches:
        return
    from rsi_core.arches import l2_sides_refusal
    for a in arches:
        why = l2_sides_refusal(a, gpu=gpu)
        if why:
            raise ValueError(f"{', '.join(asked)}: {why}")


def _launch_attrs_of(item: dict, plan: dict, label: str):
    """The item's launch_attrs, refused before dispatch where the worker would refuse them."""
    from kernelbox import _launch_attrs
    spec = _launch_attrs.normalize(
        item["launch_attrs"], label=f"{label}.launch_attrs",
        n_inputs=len(item.get("inputs") or []), n_outputs=len(item.get("outputs") or []))
    if spec is not None and plan.get("gpu_count", 1) != 1:
        raise ValueError(f"{label}.launch_attrs are for a one-GPU launch, and the plan's "
                         f"gpu_count is {plan.get('gpu_count')!r} (launch_attrs_multi_gpu)")
    return spec


def _launch_attrs_batch_gate(results: list, payloads: list) -> None:
    """Fail a success whose launch_attrs echo is missing: an older evaluator ran without them.
    An older evaluator's refusal of the key gains the redeploy hint."""
    from kernelbox import _launch_attrs
    for r in results:
        err = r.get("error") if isinstance(r, dict) else None
        if isinstance(err, str) and "redeploy" not in err and (
                ("unknown keys" in err and "'launch_attrs'" in err)
                # an evaluator with launch_attrs that predates smem_carveout
                or ("unknown key(s)" in err and "'smem_carveout'" in err)):
            r["error"] = f"{err}: {_launch_attrs.NOT_HONOURED}"
    if len(results) != len(payloads):
        # a whole-batch refusal: no result pairs with an item (as _phased_batch_gate)
        return
    asked = [isinstance(p, dict) and p.get(_launch_attrs.KEY) is not None for p in payloads]
    for r, want in zip(results, asked):
        if want and isinstance(r, dict) and r.get("ok") is True \
                and not isinstance(r.get(_launch_attrs.KEY), dict):
            r["ok"] = False
            r["error"] = _launch_attrs.NOT_HONOURED
            r["error_type"] = "LaunchAttrsNotHonoured"


def _sm_supplemental_batch_gate(results: list, payloads: list) -> None:
    """Fail a success whose item asked for an sm_supplemental map and got no
    sm_supplemental@1 block naming those outputs: an older worker would have
    refused the fill, so its absence means the map was never read."""
    def asked(p):
        outs = p.get("outputs") if isinstance(p, dict) else None
        return sorted(i for i, o in enumerate(outs if isinstance(outs, list) else [])
                      if isinstance(o, dict) and isinstance(o.get("seed"), dict)
                      and o["seed"].get("fill") == "sm_supplemental")
    paired = len(results) == len(payloads)
    if not paired and not any(asked(p) for p in payloads):
        return
    for k, r in enumerate(results):
        if not isinstance(r, dict) or r.get("ok") is not True:
            continue
        want = asked(payloads[k]) if paired else None
        if paired and not want:
            continue
        blk = r.get("sm_supplemental")
        if want is None:
            why = (f"the backend returned {len(results)} result(s) for {len(payloads)} "
                   "item(s), so no result can be matched to the map its item asked for")
        elif not isinstance(blk, dict) or blk.get("kind") != "sm_supplemental@1":
            why = ("the result carries no sm_supplemental@1 block: the worker did not "
                   "read the map it was asked for")
        elif sorted(blk.get("outputs") or []) != want:
            why = f"outputs {want} asked for the map, the block names {blk.get('outputs')}"
        else:
            continue
        r["ok"] = False
        r["error"] = f"sm_supplemental: {why}"
        r["error_type"] = "SmSupplementalNotConfirmed"


def _page_side_result_gate(result, payload) -> None:
    """Fail a success whose page_side@1 block is missing, from another chip,
    or not every table asked for."""
    if not isinstance(result, dict) or result.get("ok") is not True \
            or not isinstance(payload, dict):
        return
    asked = _page_side_tables(payload, "item")
    if not asked:
        return
    blk = result.get("page_side")
    want_page, want_hash = _page_side_wanted(payload)
    run_uuid = (result.get("gpu") or {}).get("uuid") \
        if isinstance(result.get("gpu"), dict) else None
    why = None
    if not isinstance(blk, dict) or blk.get("kind") != "page_side@1":
        why = ("the result carries no page_side@1 block: the worker did not "
               "measure the tables it was asked for")
    elif blk.get("refused"):
        why = f"the worker refused the tables: {blk['refused']}"
    elif not run_uuid or blk.get("uuid") != run_uuid:
        why = (f"the tables were measured on chip {blk.get('uuid')!r} but "
               f"the run reports chip {run_uuid!r}")
    else:
        rows = [r for r in (blk.get("buffers") or []) if isinstance(r, dict)]
        key = "output" if "outputs" in payload else "buffer"
        got_page = {}
        for r in rows:
            k, tgt = r.get(key), r.get("target")
            if key == "output" and isinstance(tgt, dict) and len(tgt) == 1:
                tgt = tuple(next(iter(tgt.items())))
            got_page[k] = tgt
        if len(got_page) != len(rows) or got_page != want_page:
            why = (f"the tables asked for are {want_page}, the block "
                   f"describes {got_page} (by {key}: target)")
        elif set(blk.get("hash_outputs") or []) != want_hash or len(
                blk.get("hash_outputs") or []) != len(want_hash):
            why = (f"side_hash asked for {sorted(want_hash, key=str)}, the "
                   f"block names {blk.get('hash_outputs')}")
    if why:
        result["ok"] = False
        result["error"] = f"page_side: {why}"
        result["error_type"] = "PageSideNotConfirmed"
