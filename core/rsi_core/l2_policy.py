"""L2 preparation policy: the state a launch starts from and the operation that makes it.

``l2_start`` names the state for every instrument: ``full-clean`` (only clean lines no kernel
can hit; the default), ``full-dirty`` (dirty scratch lines), ``warm`` (after full-clean the
launch runs once untimed right before), ``none``, and ``invalidated`` (NCU only). ``l2_mode``
names the operation: ``memset_read`` (memset the kernels' scratch, then read a buffer no kernel
has), ``read``, ``memset`` (the read sweep, then the memset; the sweep's evict_last loads
displace a kernel's evict_last lines, which writes do not) or ``none``. ``l2_prep``
versions the preparation: 2 since worker protocol 10, 1 before, "fallback" for the GPU-wall
torch sweep. Times from different preps do not compare."""

L2_MODES = ("read", "none", "memset", "memset_read")
# Bump it with any change to what a prep leaves in L2.
L2_PREP = 2
# The version of a prepared result without the echo.
L2_PREP_BEFORE_ECHO = 1
L2_LEGACY_KEYS = ("l2_flush", "l2_dirty", "l2_read_only")
#: the start states a launch outside NCU can be prepared in
L2_STARTS = ("full-clean", "full-dirty", "warm", "none")
#: the start states NCU's cache control gives (profile_cubin)
NCU_L2_STARTS = ("invalidated", "none")
#: NCU's --cache-control for each of its start states, and back
NCU_CACHE_CONTROL_OF = {"invalidated": "all", "none": "none"}
NCU_L2_START_OF = {"all": "invalidated", "none": "none"}
#: every l2_start spelling -> (the state, the preparation that makes it)
_START = {"full-clean": ("full-clean", "memset_read"),
          "full-dirty": ("full-dirty", "memset"),
          "warm": ("warm", "memset_read"),
          "none": ("none", "none"),
          "memset_read": ("full-clean", "memset_read"),
          "read": ("full-clean", "read"),
          "memset": ("full-dirty", "memset")}
#: the state each preparation leaves
_STATE_OF_MODE = {"memset_read": "full-clean", "read": "full-clean",
                  "memset": "full-dirty", "none": "none"}


def l2_start_error(value, label="bench"):
    """The refusal for an ``l2_start`` value this policy cannot give."""
    if value == "invalidated":
        return (f"{label}.l2_start 'invalidated' is NCU's start state "
                "(profile_cubin cache_control all); a launch outside NCU "
                f"starts from one of {L2_STARTS}")
    return (f"{label}.l2_start must be one of {L2_STARTS} (or an l2_mode "
            f"spelling: memset_read, read, memset), got {value!r}")


def resolve_l2(options, label="bench"):
    """-> (l2_start, l2_mode) for ``options`` (ValueError for a bad or contradictory one);
    ``l2_start`` does not combine with ``l2_mode`` or the legacy booleans."""
    if "l2_start" in options:
        start = options["l2_start"]
        if not isinstance(start, str) or start not in _START:
            raise ValueError(l2_start_error(start, label))
        if "l2_mode" in options or any(key in options for key in L2_LEGACY_KEYS):
            raise ValueError(f"{label}.l2_start cannot be combined with l2_mode "
                             "or legacy L2 booleans")
        return _START[start]
    mode = _resolve_mode(options, label)
    return _STATE_OF_MODE[mode], mode


def resolve_l2_mode(options):
    """The preparation ``options`` asks for (see :func:`resolve_l2`)."""
    return resolve_l2(options)[1]


def _resolve_mode(options, label):
    """Resolve legacy booleans without changing explicit historical choices."""
    for key in L2_LEGACY_KEYS:
        if key in options and not isinstance(options[key], bool):
            raise ValueError(f"{label}.{key} must be a boolean")
    if "l2_mode" in options:
        mode = options["l2_mode"]
        if not isinstance(mode, str) or mode not in L2_MODES:
            raise ValueError(f"{label}.l2_mode must be one of {L2_MODES}")
        if any(key in options for key in L2_LEGACY_KEYS):
            raise ValueError(f"{label}.l2_mode cannot be combined with legacy L2 booleans")
        return mode
    if options.get("l2_dirty") and options.get("l2_read_only"):
        raise ValueError(f"{label}.l2_dirty and l2_read_only cannot both be true")
    if options.get("l2_flush") is False:
        return "none"
    if options.get("l2_dirty"):
        return "memset"
    if options.get("l2_read_only"):
        return "read"
    return "memset_read"


def ncu_cache_control(l2_start, label="payload"):
    """NCU's ``--cache-control`` for an ``l2_start``; ValueError for a state
    NCU's replay passes cannot give."""
    if isinstance(l2_start, str) and l2_start in NCU_CACHE_CONTROL_OF:
        return NCU_CACHE_CONTROL_OF[l2_start]
    raise ValueError(
        f"{label}.l2_start must be one of {NCU_L2_STARTS} under NCU, got "
        f"{l2_start!r}: NCU flushes and invalidates the caches before every "
        "replay pass (invalidated, cache_control all) or leaves them to the "
        "previous pass (none); full-clean, full-dirty and warm are the "
        "benchmark's, ktime's and the traces' start states")


def wire_l2_keys(options):
    """The L2 keys of ``options`` that ride the wire, validated. ``l2_dirty: false`` stays off,
    so one spelling gives one wire body on every path."""
    resolve_l2(options)
    return {key: options[key] for key in ("l2_start", "l2_mode", *L2_LEGACY_KEYS)
            if key in options
            and not (key == "l2_dirty" and options[key] is False)}


def l2_prep_of(bench):
    """A result's prep version: ``l2_prep``, else ``L2_PREP_BEFORE_ECHO`` when
    it names a prep, else None."""
    if not isinstance(bench, dict):
        return None
    if bench.get("l2_prep") is not None:
        return bench["l2_prep"]
    mode = bench.get("l2_mode")
    return L2_PREP_BEFORE_ECHO if mode in L2_MODES and mode != "none" else None


def l2_prep_mismatch(then, now):
    """One line when times from preps ``then`` and ``now`` must not be compared, else None."""
    if then is None or now is None or then == now:
        return None
    return (f"timed from L2 prep {then}, now prep {now} (worker "
            "protocol 10 changed the cold L2 prep): the times do not compare")


def l2_state(timing: dict | None) -> str:
    """The L2 state a task's timed launches start from: ``l2_start``, else ``l2_mode``, else the
    server default (memset_read, full-clean)."""
    t = {k: v for k, v in (timing or {}).items()
         if k in ("l2_start", "l2_mode") and v is not None}
    return resolve_l2(t, label="timing")[0] if t else "full-clean"
