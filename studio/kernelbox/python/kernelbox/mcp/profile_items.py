"""profile_cubin's item validation: one item -> the ``ncu_profile@1`` worker payload."""
import re

from kernelbox.locality import EXEC_ITEM_KEYS
from kernelbox.ncu_run import CLOCK_METRICS as _NCU_CLOCK_METRICS
from kernelbox.ncu_run import NCU_PROFILE_MODES as _NCU_PROFILE_MODES
from kernelbox.ncu_run import check_param_rows as _check_param_rows
from kernelbox.ncu_run import check_tma_rows as _check_tma_rows

from kernelbox.mcp import validate

_MAX_PROFILE_BUFFERS = 32
# launch_plan.validate_plan's per-step row cap: a captured parameter buffer is
# up to 127 address rows plus their gaps.
_MAX_PROFILE_ARGS = 256
# These mirror kernelbox.ncu_run and ncu_capture; each equality is test-pinned
# (test_profile_cubin_mcp.py). The worker rejects a longer batch wholesale.
_MAX_PROFILE_CUBIN_ITEMS = 8
# Every key a profile_cubin item reads. profile_cubin_batch takes any other key without using it, so
# item_warnings names each one in the result rather than letting it pass unnoticed.
_PROFILE_ITEM_KEYS = frozenset({
    "cubins", "func_names", "buffers", "args", "grid", "block", "smem", "setup", "metrics",
    "metric_instances", "launch_count", "measure_clock", "replay_mode", "profile", "sections",
    "return_report", "report_compression", "report_sink", "report_max_bytes", "timeout_s",
    "clock_control", "cache_control", "l2_start", "gpu_count", "multi_gpu", "cooperative",
    "smem_carveout",
})
_MAX_PROFILE_SETUP_STEPS = 8
_NCU_CLOCK_CONTROLS = ("base", "boost", "none")
_NCU_CACHE_CONTROLS = ("all", "none")
# Why "kernel" only: ncu_capture's comment on NCU_REPLAY_MODES.
_NCU_REPLAY_MODES = ("kernel",)
_MAX_PROFILE_METRICS = 64
_MAX_PROFILE_TIMEOUT_S = 300.0
_MAX_PROFILE_SEED_ENCODED_BYTES = 96 * 1024 * 1024
_PROFILE_BUFFER_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_NCU_METRIC_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.%+/]{0,255}$")
# Section names become worker argv: alphabetic-first, so never mistaken for an ncu flag.
_NCU_SECTION_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")
# The most report_max_bytes may be: ncu_capture.MAX_REPORT_MAX_BYTES (50 MiB), whose base64 the store files under
# its report cap (tools/profile.py, _MAX_NCU_ARTIFACT_BYTES). Advertised as profile_cubin_report_max_bytes.
_MAX_NCU_REPORT_BYTES = 50 * 1024 * 1024
# An inline report rides the GPU result, which the server refuses past 64 MiB: ncu_capture.MAX_INLINE_REPORT_BYTES.
_MAX_NCU_INLINE_REPORT_BYTES = 24 * 1024 * 1024
_NCU_REPORT_SINKS = ("inline", "volume")
# A section set replays the kernel many times: the metrics-only 60 s default
# would kill profile="full" as if it hung. Explicit on the wire, so two defaults cannot drift.
_SET_PROFILE_TIMEOUT_S = 180.0
_PROFILE_SCALAR_DTYPES = frozenset({
    "int8", "int16", "int32", "int64",
    "uint8", "uint16", "uint32", "uint64",
    "float16", "float32", "float64",
})


def _got(v, limit: int = 60) -> str:
    """A caller's value for an error message, cut so it cannot flood the reply."""
    r = repr(v)
    return r if len(r) <= limit else r[:limit - 3] + "..."


def _validate_profile_dims(v, *, what: str, max_total: int) -> list[int]:
    """int or 1-3 positive ints -> [x, y, z]; product capped."""
    given = v
    if isinstance(v, bool):
        raise ValueError(f"{what} must be a positive int or a list of "
                         f"1-3 positive ints, got {given!r}")
    if isinstance(v, int):
        v = [v]
    if not isinstance(v, list) or not 1 <= len(v) <= 3 or any(
            isinstance(x, bool) or not isinstance(x, int) or x < 1
            for x in v):
        raise ValueError(f"{what} must be a positive int or a list of "
                         f"1-3 positive ints, got {_got(given)}")
    dims = list(v) + [1] * (3 - len(v))
    total = dims[0] * dims[1] * dims[2]
    if total > max_total:
        raise ValueError(
            f"{what} total {total} ({dims[0]}x{dims[1]}x{dims[2]}) exceeds "
            f"the cap {max_total}; make the dims smaller")
    return dims


def _validate_profile_args(args, names, *, label: str) -> list:
    """The args grammar of the profiled kernel and each setup step; ``names``
    maps each declared buffer to its size in bytes."""
    if args is None:
        args = []
    if not isinstance(args, list) or len(args) > _MAX_PROFILE_ARGS:
        raise ValueError(
            f"{label} must be a list of at most {_MAX_PROFILE_ARGS} "
            "entries, got "
            + (f"{len(args)} entries" if isinstance(args, list)
               else type(args).__name__))
    for i, a in enumerate(args):
        if isinstance(a, bool):
            raise ValueError(f"{label}[{i}]: bool is ambiguous (got {a!r}); "
                             "pass 1 or 0 as an int, or "
                             "{'scalar': dtype, 'value': n} for another width")
        if isinstance(a, str):
            if a not in names:
                raise ValueError(
                    f"{label}[{i}]: {a!r} is not a declared buffer "
                    f"name {sorted(names)}")
        elif isinstance(a, dict):
            if len(a) == 1 and ("gpu_id" in a or "num_gpu" in a) and next(iter(a.values())) in ("int32", "uint32", "int64", "uint64"):
                continue
            if "bytes" in a or "ptr" in a:
                continue   # _check_param_rows, below
            if "tma_desc" in a:
                continue   # _check_tma_rows, below
            if set(a) != {"scalar", "value"}:
                raise ValueError(
                    f"{label}[{i}]: a dict arg must be exactly "
                    "{'scalar': dtype, 'value': number}, {'bytes': b64}, "
                    "{'ptr': buffer, 'offset': n} or {'tma_desc': {...}}")
            if a["scalar"] not in _PROFILE_SCALAR_DTYPES:
                raise ValueError(
                    f"{label}[{i}].scalar must be one of "
                    f"{sorted(_PROFILE_SCALAR_DTYPES)}, got "
                    f"{_got(a['scalar'])}")
            if isinstance(a["value"], bool) \
                    or not isinstance(a["value"], (int, float)):
                raise ValueError(
                    f"{label}[{i}].value must be a number (int or float), "
                    f"got {_got(a['value'])}")
        elif not isinstance(a, (int, float)):
            raise ValueError(
                f"{label}[{i}]: unsupported type {type(a).__name__} "
                "(buffer name, int, float, {'scalar', 'value'}, {'bytes'}, "
                "{'ptr', 'offset'} or {'tma_desc'})")
    _check_param_rows(args, names, label=label)
    _check_tma_rows(args, len(names), label=label)
    return list(args)


def item_warnings(item) -> list:
    """What a profile_cubin item asks for that the profile does not do, as warnings for its result:
    any key the item does not read."""
    if not isinstance(item, dict):
        return []
    out = []
    ignored = sorted(map(str, set(item) - _PROFILE_ITEM_KEYS - set(EXEC_ITEM_KEYS)))
    if ignored:
        out.append(f"Ignored item key(s) {ignored}: a profile_cubin item reads only "
                   f"{sorted(_PROFILE_ITEM_KEYS)}.")
    return out


def _validate_profile_cubin_item(st, item: dict, *, label: str) -> dict:
    """-> the ``ncu_profile@1`` payload. The cubin checks mirror
    ``validate_run_cubin_item``'s, for exactly one cubin: one profile is one kernel."""
    import base64
    if not isinstance(item, dict):
        raise ValueError(f"{label} must be a dict with profile_cubin's "
                         f"arguments, got {type(item).__name__}")
    for key in EXEC_ITEM_KEYS:
        # an explicit exec_supplemental: false asks for nothing (and 0 is a domain, never false)
        value = item.get(key)
        if value is not None and not (key == "exec_supplemental" and value is False):
            raise ValueError(
                f"{label}.{key} is refused: profile_cubin profiles on the whole GPU for now, "
                "so it would not measure one locality domain's SMs. Drop the key, or time "
                "the run on that domain with run_cubin's benchmark")
    cubins = item.get("cubins")
    if not isinstance(cubins, list) or len(cubins) != 1:
        raise ValueError(
            f"{label}.cubins must be a list with exactly ONE base64 cubin "
            "(or staged-cubin ref), got "
            + (f"{len(cubins)}" if isinstance(cubins, list)
               else type(cubins).__name__)
            + "; one profile is one kernel, so profile several with "
            "profile_cubin_batch")
    func_names = item.get("func_names")
    if not isinstance(func_names, list) or len(func_names) != 1:
        raise ValueError(
            f"{label}.func_names must be a list with exactly ONE kernel "
            "symbol (a cubin has no source to auto-detect the entry from), "
            "got "
            + (f"{len(func_names)}" if isinstance(func_names, list)
               else type(func_names).__name__))
    b64 = cubins[0]
    if isinstance(b64, dict):
        # A staged ref: shape-checked here, resolved on the worker.
        validate.check_cubin_ref(b64, where=f"{label}.cubins[0]")
        fn = func_names[0]
        if not isinstance(fn, str) or not validate._CUDA_SYMBOL_RE.fullmatch(fn):
            raise ValueError(
                f"{label}.func_names[0]: invalid CUDA symbol {fn!r}")
    elif not isinstance(b64, str):
        raise ValueError(f"{label}.cubins[0] must be str (base64) or a "
                         "{'file', 'sha256'} staged-cubin reference")
    if isinstance(b64, str):
        if len(b64) > validate._MAX_CUBIN_BYTES * 2:
            raise ValueError(
                f"{label}.cubins[0]: encoded base64 too large "
                f"({len(b64)} bytes, max {validate._MAX_CUBIN_BYTES * 2})")
        try:
            data = base64.b64decode(b64, validate=True)
        except Exception as exc:
            raise ValueError(
                f"{label}.cubins[0]: invalid base64: {exc}") from exc
        if len(data) > validate._MAX_CUBIN_BYTES:
            raise ValueError(
                f"{label}.cubins[0]: too large ({len(data)} bytes, "
                f"max {validate._MAX_CUBIN_BYTES})")
        if len(data) < 4 or data[:4] != b"\x7fELF":
            raise ValueError(
                f"{label}.cubins[0]: decoded bytes don't start with ELF "
                "magic (\\x7fELF) — not a valid cubin")
        fn = func_names[0]
        if not isinstance(fn, str) or not validate._CUDA_SYMBOL_RE.fullmatch(fn):
            raise ValueError(
                f"{label}.func_names[0]: invalid CUDA symbol {fn!r}")

    buffers = item.get("buffers")
    if buffers is None:
        buffers = []
    if not isinstance(buffers, list) or len(buffers) > _MAX_PROFILE_BUFFERS:
        raise ValueError(
            f"{label}.buffers must be a list of at most "
            f"{_MAX_PROFILE_BUFFERS} {{name, dwords}} entries, got "
            + (f"{len(buffers)}" if isinstance(buffers, list)
               else type(buffers).__name__))
    names = {}   # buffer name -> bytes
    total_bytes = 0
    norm_buffers = []
    for i, b in enumerate(buffers):
        known = {"name", "dwords", "seed", "place", "measured_on"}
        if not isinstance(b, dict) or not set(b) <= known:
            raise ValueError(
                f"{label}.buffers[{i}] must be a dict with keys among "
                f"{sorted(known)}, got "
                + (f"unknown key(s) {sorted(map(str, set(b) - known))}"
                   if isinstance(b, dict) else type(b).__name__))
        name, dwords = b.get("name"), b.get("dwords")
        if not isinstance(name, str) \
                or not _PROFILE_BUFFER_NAME_RE.fullmatch(name):
            raise ValueError(
                f"{label}.buffers[{i}].name must match "
                f"{_PROFILE_BUFFER_NAME_RE.pattern} (letters, digits and "
                f"'_', not starting with a digit, at most 64 characters), "
                f"got {_got(name)}")
        if name in names:
            raise ValueError(f"{label}.buffers[{i}]: duplicate name {name!r}; "
                             "each buffer needs its own name")
        if not isinstance(dwords, int) or isinstance(dwords, bool) \
                or not 1 <= dwords <= (1 << 31):
            raise ValueError(
                f"{label}.buffers[{i}].dwords must be an int 1..{1 << 31} "
                f"(the size in 4-byte words), got {_got(dwords)}")
        names[name] = 4 * dwords
        total_bytes += 4 * dwords
        if total_bytes > st.settings.ncu_max_total_buffer_bytes:
            cap = st.settings.ncu_max_total_buffer_bytes
            raise ValueError(
                f"{label}.buffers request {total_bytes} bytes total "
                f"(cap {cap} = {cap / (1 << 20):g} MiB, reached at "
                f"buffers[{i}]); make the buffers smaller")
        norm = {"name": name, "dwords": dwords}
        if b.get("measured_on") is not None:
            # the chip of an sm_side map sent as seed bytes; the worker measures its own
            # chip's map when it is another one (kernelbox._sm_side_run)
            from kernelbox import _sm_side_run
            try:
                norm["measured_on"] = _sm_side_run.validate_measured_on(i, b["measured_on"])
            except ValueError as e:
                raise ValueError(f"{label}.{str(e).replace('outputs[', 'buffers[', 1)}") from None
        if b.get("place") is not None:
            place = b["place"]
            if not isinstance(place, str) or place not in validate.meta_tools._place_policy_names():
                raise ValueError(
                    f"{label}.buffers[{i}].place: invalid placement "
                    f"{_got(place)}; pick from "
                    f"{list(validate.meta_tools._place_policy_names())}")
            norm["place"] = place
        seed = b.get("seed")
        if seed is not None:
            if not isinstance(seed, dict):
                raise ValueError(
                    f"{label}.buffers[{i}].seed must be a dict ({{'pattern': "
                    "...}, {'data_b64': ...} or {'fill': ...}), got "
                    f"{type(seed).__name__}")
            if seed.get("fill") in ("page_side", "side_hash"):
                # Measured by the worker, which also checks the dwords.
                allowed = ({"fill", "buffer"} if seed["fill"] == "page_side"
                           else {"fill"})
                if set(seed) - allowed or (seed["fill"] == "page_side" and (
                        not isinstance(seed.get("buffer"), str)
                        or not seed["buffer"])):
                    raise ValueError(
                        f"{label}.buffers[{i}].seed: {seed['fill']} takes "
                        f"{sorted(allowed)} ('buffer' = another buffer's "
                        "name)")
                norm["seed"] = dict(seed)
            elif seed.get("pattern") is not None:
                # The worker validates recipes: the server must not materialize large buffers.
                norm["seed"] = dict(seed)
            else:
                if not isinstance(seed.get("data_b64"), str) or not seed["data_b64"]:
                    raise ValueError(
                        f"{label}.buffers[{i}].seed requires a pattern or "
                        "non-empty 'data_b64' string, got keys "
                        f"{sorted(map(str, seed))}")
                enc = seed.get("encoding", "b64")
                if enc not in ("b64", "zlib+b64"):
                    raise ValueError(
                        f"{label}.buffers[{i}].seed.encoding must be "
                        f"'b64' or 'zlib+b64', got {_got(enc)}")
                if len(seed["data_b64"]) > _MAX_PROFILE_SEED_ENCODED_BYTES:
                    raise ValueError(
                        f"{label}.buffers[{i}].seed.data_b64 is "
                        f"{len(seed['data_b64'])} bytes encoded (max "
                        f"{_MAX_PROFILE_SEED_ENCODED_BYTES} = "
                        f"{_MAX_PROFILE_SEED_ENCODED_BYTES >> 20} MiB); send "
                        "it as 'zlib+b64' or seed it with a 'pattern'")
                norm["seed"] = {"data_b64": seed["data_b64"], "encoding": enc}
        norm_buffers.append(norm)

    args = _validate_profile_args(item.get("args"), names,
                                  label=f"{label}.args")

    setup = item.get("setup")
    norm_setup = []
    if setup is not None:
        if not isinstance(setup, list) \
                or len(setup) > _MAX_PROFILE_SETUP_STEPS:
            raise ValueError(
                f"{label}.setup must be a list of at most "
                f"{_MAX_PROFILE_SETUP_STEPS} pre-launch steps, got "
                + (f"{len(setup)}" if isinstance(setup, list)
                   else type(setup).__name__))
        for i, s in enumerate(setup):
            slabel = f"{label}.setup[{i}]"
            if not isinstance(s, dict) or not set(s) <= {
                    "func", "grid", "block", "smem", "args"}:
                raise ValueError(
                    f"{slabel} must be a dict with keys among "
                    "{'func', 'grid', 'block', 'smem', 'args'}, got "
                    + (f"unknown key(s) "
                       f"{sorted(map(str, set(s) - {'func', 'grid', 'block', 'smem', 'args'}))}"
                       if isinstance(s, dict) else type(s).__name__))
            sfn = s.get("func")
            if not isinstance(sfn, str) or not validate._CUDA_SYMBOL_RE.fullmatch(sfn):
                raise ValueError(
                    f"{slabel}.func: invalid CUDA symbol {sfn!r}")
            if sfn == fn:
                raise ValueError(
                    f"{slabel}.func {sfn!r} is the profiled kernel itself — "
                    "ncu matches launches by NAME, so this setup launch "
                    "would be profiled instead of the real one; launch a "
                    "distinctly named twin for setup")
            ssmem = s.get("smem", 0)
            if not isinstance(ssmem, int) or isinstance(ssmem, bool) \
                    or not 0 <= ssmem <= (228 << 10):
                raise ValueError(
                    f"{slabel}.smem must be an int 0..{228 << 10} bytes of "
                    f"dynamic shared memory (228 KiB), got {_got(ssmem)}")
            norm_setup.append({
                "func": sfn,
                "grid": _validate_profile_dims(
                    s.get("grid", 1), what=f"{slabel}.grid",
                    max_total=1 << 31),
                "block": _validate_profile_dims(
                    s.get("block", 256), what=f"{slabel}.block",
                    max_total=1024),
                "smem": ssmem,
                "args": _validate_profile_args(
                    s.get("args"), names, label=f"{slabel}.args"),
            })

    payload: dict = {
        "kind": "ncu_profile@1",
        "cubins_b64": [b64],
        "func_names": [fn],
        "buffers": norm_buffers,
        "args": list(args),
        "grid": _validate_profile_dims(
            item.get("grid", 1), what=f"{label}.grid", max_total=1 << 31),
        "block": _validate_profile_dims(
            item.get("block", 256), what=f"{label}.block", max_total=1024),
    }
    smem = item.get("smem", 0)
    if not isinstance(smem, int) or isinstance(smem, bool) \
            or not 0 <= smem <= (228 << 10):
        raise ValueError(f"{label}.smem must be an int 0..{228 << 10} bytes "
                         "of dynamic shared memory (228 KiB), got "
                         f"{_got(smem)}")
    payload["smem"] = smem
    metrics = item.get("metrics")
    if metrics is not None:
        if not isinstance(metrics, list) or not metrics \
                or len(metrics) > _MAX_PROFILE_METRICS:
            raise ValueError(
                f"{label}.metrics must be a non-empty list of at most "
                f"{_MAX_PROFILE_METRICS} raw ncu metric names (omit for "
                "the default SpeedOfLight set), got "
                + (f"{len(metrics)} names" if isinstance(metrics, list)
                   else type(metrics).__name__))
        for i, m in enumerate(metrics):
            if not isinstance(m, str) or not _NCU_METRIC_RE.fullmatch(m):
                raise ValueError(
                    f"{label}.metrics[{i}]: {_got(m)} is not a raw ncu metric "
                    f"name (must match {_NCU_METRIC_RE.pattern}, e.g. "
                    "'sm__cycles_active.avg'); for a section use 'sections'")
        payload["metrics"] = list(metrics)
    launch_count = item.get("launch_count", 1)
    if not isinstance(launch_count, int) or isinstance(launch_count, bool) \
            or not 1 <= launch_count <= 1024:
        raise ValueError(f"{label}.launch_count must be an int 1..1024 "
                         f"(launches ncu profiles), got {_got(launch_count)}")
    from kerneltools.launch_limits import resolve_gpu_count
    gpu_count = resolve_gpu_count({"gpu_count": item.get("gpu_count"),
                                   "multi_gpu": item.get("multi_gpu")})
    if "multi_gpu" in item:
        payload["multi_gpu"] = item["multi_gpu"]
    if gpu_count != 1 or "gpu_count" in item:
        payload["gpu_count"] = gpu_count
    payload["launch_count"] = launch_count
    # Bool only, as on run_cubin: coercing a typo could silently drop grid barriers. The flag is
    # the profiled launch's alone; the worker echoes report.cooperative only when it launched so.
    coop = item.get("cooperative")
    if coop is not None and not isinstance(coop, bool):
        raise ValueError(f"{label}.cooperative must be a bool (true/false), got {_got(coop)}")
    if coop:
        from kernelbox.launch_plan import WORKER_MAX_KERNEL_PARAMS, refuse_cooperative_param_bytes
        if len(payload.get("args") or ()) > WORKER_MAX_KERNEL_PARAMS:
            raise ValueError(
                f"{label}.args has {len(payload['args'])} rows and cooperative=true: a "
                "cooperative launch uses the kernelParams path, which takes at most "
                f"{WORKER_MAX_KERNEL_PARAMS} params (WORKER_MAX_KERNEL_PARAMS)")
        refuse_cooperative_param_bytes(args, label=f"{label}.args")
        payload["cooperative"] = True
    if item.get("smem_carveout") is not None:
        from rsi_core.launch_attrs import smem_carveout as _carveout
        carveout = _carveout(item["smem_carveout"], f"{label}.smem_carveout")
        if carveout is not None:
            payload["smem_carveout"] = carveout
    if norm_setup:
        payload["setup"] = norm_setup
    clock_control = item.get("clock_control")
    if clock_control is not None:
        if clock_control not in _NCU_CLOCK_CONTROLS:
            raise ValueError(
                f"{label}.clock_control must be one of "
                f'{list(_NCU_CLOCK_CONTROLS)}: "base" (NCU pins the SM '
                'clock to base — deterministic, the default), "boost" (NCU '
                'pins it to boost; an older ncu refuses it, a recent ncu may '
                'fall back to base) or "none" (clocks float, the frame of an unprofiled '
                f"run), got {_got(clock_control)}")
        payload["clock_control"] = clock_control
    # On by default: a per-cycle number is only as good as the clock it was taken at.
    measure_clock = item.get("measure_clock", True)
    if not isinstance(measure_clock, bool):
        raise ValueError(f"{label}.measure_clock must be a bool (true/false), "
                         f"got {_got(measure_clock)}")
    payload["measure_clock"] = measure_clock
    if measure_clock and metrics is not None:
        # The worker appends the clock counters and re-checks this cap.
        total = len(metrics) + sum(m not in metrics for m in _NCU_CLOCK_METRICS)
        if total > _MAX_PROFILE_METRICS:
            raise ValueError(
                f"{label}.metrics plus the clock counters measure_clock adds "
                f"({', '.join(_NCU_CLOCK_METRICS)}) is {total} names, over "
                f"the {_MAX_PROFILE_METRICS} cap; drop a metric or pass "
                "measure_clock=false (the frame then stays unmeasured)")
    # Always stated, so the echo can be compared with it (_apply_frame_echo_gate).
    cache_control = item.get("cache_control", "all")
    if cache_control not in _NCU_CACHE_CONTROLS:
        raise ValueError(
            f"{label}.cache_control must be one of {list(_NCU_CACHE_CONTROLS)}: "
            '"all" (default; ncu flushes and invalidates the caches before '
            'every replay pass) or "none" (each pass starts from the previous '
            f"pass's cache state), got {cache_control!r}")
    if item.get("l2_start") is not None:
        # The same frame as an L2 start state: it rides as cache_control.
        from rsi_core.l2_policy import ncu_cache_control
        want = ncu_cache_control(item["l2_start"], label=label)
        if "cache_control" in item and want != cache_control:
            raise ValueError(
                f"{label}.l2_start {item['l2_start']!r} is cache_control "
                f"{want!r}, but {label}.cache_control is {cache_control!r}: "
                "send one")
        cache_control = want
    payload["cache_control"] = cache_control
    replay_mode = item.get("replay_mode", "kernel")
    if replay_mode not in _NCU_REPLAY_MODES:
        raise ValueError(
            f"{label}.replay_mode must be one of {list(_NCU_REPLAY_MODES)}, "
            f"got {replay_mode!r}. application/app-range replay relaunch the "
            "profiled process per pass, and this runner's worker daemon is "
            "driven once by its host; range replay would measure the buffer "
            "seeding, setup launches and readback with the kernel")
    payload["replay_mode"] = replay_mode
    profile = item.get("profile", "metrics")
    if not isinstance(profile, str) \
            or profile.lower() not in _NCU_PROFILE_MODES:
        raise ValueError(
            f"{label}.profile must be one of {list(_NCU_PROFILE_MODES)}; "
            "'metrics' (default) is the cheap metrics-only single replay, "
            "'full' is NCU's full section set and produces the .ncu-rep you "
            f"would open in Nsight Compute; got {_got(profile)}")
    payload["profile"] = profile.lower()
    sections = item.get("sections")
    if sections is not None:
        if isinstance(sections, str):
            sections = [sections]
        if not isinstance(sections, list) or len(sections) > 64:
            raise ValueError(
                f"{label}.sections must be a string or a list of at most 64 "
                "ncu section names, got "
                + (f"{len(sections)} names" if isinstance(sections, list)
                   else type(sections).__name__))
        from kernelbox._ncu_profile import NCU_SECTIONS
        for i, s in enumerate(sections):
            if not isinstance(s, str) or not _NCU_SECTION_RE.fullmatch(s) or s not in NCU_SECTIONS:
                raise ValueError(
                    f"{label}.sections[{i}]: {_got(s)} is not an ncu section; "
                    f"the sections are {list(NCU_SECTIONS)}")
        payload["sections"] = list(sections)
    return_report = item.get("return_report", False)
    if not isinstance(return_report, bool):
        raise ValueError(f"{label}.return_report must be a bool (true/false), "
                         f"got {_got(return_report)}")
    payload["return_report"] = return_report
    metric_instances = item.get("metric_instances", False)
    if not isinstance(metric_instances, bool):
        raise ValueError(f"{label}.metric_instances must be a bool (true/false), "
                         f"got {_got(metric_instances)}")
    if metric_instances:
        payload["metric_instances"] = True
    if item.get("report_max_bytes") is not None:
        rmb = item["report_max_bytes"]
        if isinstance(rmb, bool) or not isinstance(rmb, int) \
                or not 1 <= rmb <= _MAX_NCU_REPORT_BYTES:
            raise ValueError(
                f"{label}.report_max_bytes must be an int in "
                f"[1, {_MAX_NCU_REPORT_BYTES}] ({_MAX_NCU_REPORT_BYTES >> 20} "
                "MiB, the most this server files and returns), got "
                f"{_got(rmb)}")
        payload["report_max_bytes"] = rmb
    comp = item.get("report_compression", "none")
    if comp not in ("none", "zlib"):
        raise ValueError(
            f"{label}.report_compression must be 'none' or 'zlib', got "
            f"{_got(comp)}. 'none' (default) is plain base64: the stored "
            "artifact's payload.ncu.report_b64 decodes straight to the "
            "report file (save it under the extension of payload.ncu.filename)")
    payload["report_compression"] = comp
    sink = item.get("report_sink", "inline")
    if sink not in _NCU_REPORT_SINKS:
        raise ValueError(
            f"{label}.report_sink must be one of {list(_NCU_REPORT_SINKS)}, "
            f"got {_got(sink)}. "
            "'inline' (default) base64s the report into the GPU result; "
            "'volume' stages it on the shared kbox-task-store Volume and "
            "returns only its id, which is the ONLY way a report over ~1.5 MB "
            "survives the GPU->server result leg")
    payload["report_sink"] = sink
    if sink == "inline" and payload.get("report_max_bytes", 0) > _MAX_NCU_INLINE_REPORT_BYTES:
        raise ValueError(
            f"{label}.report_max_bytes {payload['report_max_bytes']} is over the "
            f"inline sink's {_MAX_NCU_INLINE_REPORT_BYTES} (24 MiB, what fits the "
            "GPU result, which the server refuses past 64 MiB); "
            "report_sink='volume' takes up to 50 MiB")
    # Last: its default depends on the profile shape decided above.
    timeout_s = item.get("timeout_s")
    if timeout_s is None:
        timeout_s = (_SET_PROFILE_TIMEOUT_S
                     if (payload["profile"] != "metrics"
                         or payload.get("sections")) else 60.0)
    if isinstance(timeout_s, bool) \
            or not isinstance(timeout_s, (int, float)) \
            or not 1.0 <= float(timeout_s) <= _MAX_PROFILE_TIMEOUT_S:
        raise ValueError(
            f"{label}.timeout_s must be a number in "
            f"[1, {_MAX_PROFILE_TIMEOUT_S:g}] s covering all of NCU's replay "
            "passes (default 60 s; 180 s for a section set or 'sections'), "
            f"got {_got(timeout_s)}")
    payload["timeout_s"] = float(timeout_s)
    return payload

