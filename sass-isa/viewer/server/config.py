"""The viewer's configuration: one frozen Config, read once at start.

The KNOBS table below lists the viewer's environment settings.
Precedence: command line, the environment, then KNOBS defaults. A malformed value refuses startup
naming the setting; nothing falls back silently. The declared overrides keep their shared names
(SASS_ISA_SCHEMA, CORPUS_INDEX(ES), SILICON_REVIEW_DIR, WIKI_ISA_DATA, CORPUS_BUILD_DIR, read via
rsi_core, ruling C1), and every other setting is a KNOBS row with its own name. There is no
configuration file: a leftover --config or VIEWER_CONFIG refuses startup.

Empty values keep each base reader's rule (tests/test_config_fidelity.py): a blank variable
is unset unless EMPTY_MEANS names it; SILICON_REVIEW_DIR, WIKI_ISA_DATA, CORPUS_BUILD_DIR and
SASS_SCHED_DATA follow rsi_core.paths.data_dir (stripped, empty unset, ~ expanded), as the scheduler
reads SASS_SCHED_DATA; CORPUS_INDEX='' is the path '', CORPUS_INDEXES='' a federation of one empty
entry (an error). The one intended drift: a blank numeric or path knob whose old reader crashed or
served nonsense now means the default, and a leading ~ in VIEWER_SCHEMAS_DIR, RG_BIN,
SILICON_REVIEW_DIR or CORPUS_BUILD_DIR is home.

  serve.py [--port N] [--host H] [--corpus auto] [--corpus-expected 0|1]
           [--access-log] [--keep-requests] [--memory-max 6G]
  serve.py --check-config
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import sys

VIEWER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SASS_ISA = os.path.dirname(VIEWER)
_TOOLS = os.path.join(SASS_ISA, "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)
from rsi_core import paths as _rsi_paths  # noqa: E402  (sass-isa/tools/rsi_core)
ARCH_RE = re.compile(r"sm_[0-9]+[a-z]?\Z")
_RAW = object()  # EMPTY_MEANS: hand the blank value to the parser as is.


class ConfigError(RuntimeError):
    """A malformed or contradictory setting. The server does not start."""


def canonical_arch(raw) -> str:
    """Canonical ``sm_103a`` from either spelling (``SM103a``: nvdisasm)."""
    a = str(raw or "").strip().lower()
    m = re.fullmatch(r"sm_?([0-9]+)([a-z]?)", a)
    return f"sm_{m.group(1)}{m.group(2)}" if m else a


def nvdisasm_arch(arch: str) -> str:
    """nvdisasm's spelling, SM103a: "sm" upper-cased, the rest verbatim."""
    pre, _, rest = arch.partition("_")
    return pre.upper() + rest if rest else arch.upper()



def _int(lo=None, hi=None):
    """An integer in [lo, hi]; out of range refuses (the old readers clamped)."""
    def parse(name, raw):
        try:
            v = int(raw)
        except ValueError:
            raise ConfigError(f"{name} must be an integer, not {raw!r}") from None
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            raise ConfigError(f"{name} must be in [{lo}, {hi}], not {v}")
        return v
    return parse


def _float(lo=0.0):
    """A finite number >= lo; below lo refuses rather than clamps."""
    def parse(name, raw):
        try:
            v = float(raw)
        except ValueError:
            raise ConfigError(f"{name} must be a number, not {raw!r}") from None
        if not math.isfinite(v) or v < lo:
            raise ConfigError(f"{name} must be a finite number >= {lo:g}, not {raw!r}")
        return v
    return parse


def _bool(name, raw):
    v = raw.strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    raise ConfigError(f"{name} must be a boolean (1/0, true/false), not {raw!r}")


def _bool01(name, raw):
    """A boolean whose old readers agreed only on 0 and 1; another spelling refuses."""
    v = raw.strip()
    if v in ("0", "1"):
        return v == "1"
    raise ConfigError(f"{name} must be 0 or 1, not {raw!r}")


def _choice(*allowed):
    def parse(name, raw):
        if raw not in allowed:
            raise ConfigError(f"{name} must be one of {allowed}, not {raw!r}")
        return raw
    return parse


def _size(name, raw):
    """A byte count: an integer, or a number with a K, M, G or T suffix (powers of 1024); 0 is off."""
    m = re.fullmatch(r"\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGT]?)i?B?\s*", raw, re.IGNORECASE)
    if not m:
        raise ConfigError(f"{name} must be a size like 6G, not {raw!r}")
    return int(float(m.group(1)) * 1024 ** " KMGT".index(m.group(2).upper() or " "))


def _str(_name, raw):
    return raw


def _str_stripped(_name, raw):
    return raw.strip() or None


def _path(_name, raw):
    return os.path.expanduser(raw)


def _arch(name, raw):
    arch = canonical_arch(raw)
    if not ARCH_RE.fullmatch(arch):
        raise ConfigError(f"{name} is not a valid architecture: {raw!r}")
    return arch


def _arch_map(name, raw):
    """arch -> path from a JSON object or os.pathsep ARCH=PATH list; bad entries are errors."""
    raw = raw.strip()
    if raw.startswith("{"):
        try:
            items = list(json.loads(raw).items())
        except json.JSONDecodeError as exc:
            raise ConfigError(f"{name} is not valid JSON: {exc}") from exc
    else:
        items = []
        for item in raw.split(os.pathsep):
            arch, sep, path = item.partition("=")
            if not sep:
                raise ConfigError(f"{name} entry must be ARCH=PATH: {item!r}")
            items.append((arch, path))
    out: dict = {}
    for raw_arch, raw_path in items:
        arch = str(raw_arch or "").strip().lower()
        if not ARCH_RE.fullmatch(arch):
            raise ConfigError(f"{name} has invalid arch {raw_arch!r}")
        if arch in out:
            raise ConfigError(f"{name} repeats architecture {arch}")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ConfigError(f"{name} has no path for {arch}")
        out[arch] = os.path.abspath(os.path.expanduser(raw_path.strip()))
    return out


def _path_list(_name, raw):
    """An os.pathsep list; empty entries are kept for the federation to report."""
    return tuple(raw.split(os.pathsep))


# (Config attribute, environment name, parser, default); a default of None means unset.
KNOBS = (
    ("arch", "VIEWER_ARCH", _arch, None),
    ("port", "VIEWER_PORT", _int(1, 65535), 8765),
    ("host", "VIEWER_HOST", _str, None),
    ("tailnet", "VIEWER_TAILNET", _bool, False),
    ("nvdisasm_arch", "VIEWER_NVDISASM_ARCH", _str, None),
    ("schemas_dir", "VIEWER_SCHEMAS_DIR", _path, os.path.join(SASS_ISA, "schemas")),
    ("schema_map", "VIEWER_SCHEMA_MAP", _arch_map, {}),
    ("sibling_ctx_max", "VIEWER_SIBLING_CTX_MAX", _int(0), 3),
    # Absent fleet schemas use the deployment note.
    ("absent_arch_note", "VIEWER_ABSENT_ARCH_NOTE", _str_stripped, None),
    # 0 suppresses build-one advice for intentionally corpus-free installs.
    ("corpus_expected", "VIEWER_CORPUS_EXPECTED", _bool01, True),
    ("silicon_legality", "SASS_SILICON_LEGALITY", _path, None),
    ("rg_bin", "RG_BIN", _path, None),
    ("rg_threads", "VIEWER_RG_THREADS", _int(1, None), min(16, os.cpu_count() or 4)),
    # May be below one second; App floors it at 1 s.
    ("packed_start_timeout", "VIEWER_PACKED_START_TIMEOUT", _float(), 180.0),
    ("corpus_index_bin", "CORPUS_INDEX_BIN", _str, None),
    ("packed_helper_nice", "VIEWER_PACKED_HELPER_NICE", _int(0, 19), 4),
    ("packed_shared_helper", "VIEWER_PACKED_SHARED_HELPER", _bool01, True),
    ("packed_point_helper", "VIEWER_PACKED_POINT_HELPER", _bool01, True),
    ("packed_search_helpers", "VIEWER_PACKED_SEARCH_HELPERS", _int(0), 1),
    ("packed_load_workers", "VIEWER_PACKED_LOAD_WORKERS", _int(1, None), 4),
    ("src_corpus_index", "SRC_CORPUS_INDEX", _str, None),
    ("src_corpus_indexes", "SRC_CORPUS_INDEXES", _path_list, None),
    ("witness_skip_pass1", "WITNESS_SKIP_PASS1", _bool01, False),
    ("corpus_root", "VIEWER_CORPUS_ROOT", _str, None),
    ("whole_disasm_max_bytes", "VIEWER_WHOLE_DISASM_MAX_BYTES", _int(0), 32 << 20),
    ("disasm_max_output_bytes", "VIEWER_DISASM_MAX_OUTPUT_BYTES", _int(0), 1 << 30),
    ("func_disasm_max_output_bytes", "VIEWER_FUNC_DISASM_MAX_OUTPUT_BYTES", _int(0), 256 << 20),
    ("func_disasm_neg_ttl", "VIEWER_FUNC_DISASM_NEG_TTL", _float(), 120.0),
    ("func_disasm_per_cubin", "VIEWER_FUNC_DISASM_PER_CUBIN", _int(1, None), 2),
    ("prox_ic_workers", "VIEWER_PROX_IC_WORKERS", _int(1, None), 8),
    ("search_cache_ttl", "VIEWER_SEARCH_CACHE_TTL", _float(), 30.0),
    ("witnesses", "VIEWER_WITNESSES", _str, None),
    ("witnesses_map", "VIEWER_WITNESSES_MAP", _arch_map, {}),
    ("sample_neg_ttl", "VIEWER_SAMPLE_NEG_TTL", _float(), 300.0),
    ("sample_cubin_budget", "VIEWER_SAMPLE_CUBIN_BUDGET", _int(0), 20),
    ("sample_deadline_s", "VIEWER_SAMPLE_DEADLINE_S", _float(), 25.0),
    ("heavy_slots", "VIEWER_HEAVY_SLOTS", _int(1, None), 2),
    ("pipeline_reference_dir", "VIEWER_PIPELINE_REFERENCE_DIR", _str, None),
    ("op_identity_probe", "XARCH_OP_IDENTITY_PROBE", _bool01, False),
    ("warm_at_boot", "VIEWER_WARM_AT_BOOT", _bool01, True),
    ("corpus", "VIEWER_CORPUS", _choice("auto", "explicit"), "explicit"),
    # Off: a request line names the client and carries what it asked (an atlas_resolve query is the
    # SASS on the user's screen), so the log keeps none unless the operator asks.
    ("access_log", "VIEWER_ACCESS_LOG", _bool, False),
    # Off: every API request keeps nothing it sent (rsi_core.serve_mode.request_scope), so the shared
    # nvdisasm store on disk and the tools' notes hold none of it; on, their stores fill as before.
    ("keep_requests", "VIEWER_KEEP_REQUESTS", _bool, False),
    # The memory this process and its engines may hold (server/memory.py): a request that would load
    # past it is refused, and a process found over it gives memory back. 0 is no ceiling, the default,
    # because what a viewer needs depends on its corpus and arches: the self-host kit sets one
    # (studio/cloud/selfhost/kernelgod.py:viewer_memory).
    ("memory_max", "VIEWER_MEMORY_MAX", _size, 0),
    # Under a ceiling, what nobody has used for this many seconds goes back (memory.py:release_idle):
    # each idle `sass serve` engine, each sibling no request holds, the primary's atlas inputs and lab
    # index (a shared viewer keeps the primary's atlas inputs), and on a shared studio each corpus
    # member's corpus-index helpers. Ten minutes, because a person reading the ISA pages makes a
    # request every minute or two while they read, so ten quiet minutes mean they have gone; their
    # return then pays one engine start (1-7 s), a sibling load, an atlas build or a helper start,
    # while an arch kept for nobody can hold several GiB that the next person's arch needs. 0 keeps
    # everything.
    ("idle_release_s", "VIEWER_IDLE_RELEASE_S", _float(), 600.0),
    # Connections served at once; one more is refused (503), because each holds a thread.
    ("max_connections", "VIEWER_MAX_CONNECTIONS", _int(1), 64),
    # On: a studio many people share (the self-host kit sets it on a page-only install), so the
    # viewer starts no nvdisasm run and no Followed-by search, and says so in the page.
    ("shared", "VIEWER_SHARED", _bool01, False),
    # On: a viewer the self-host kit serves under a public preview, whose page shows no corpus-audit headline
    # and no stale-artifact warning (ruling, 2026-11-28), and which searches only the corpus members it is
    # given by name whose meta.json marks them redistributable (no discovery, no fallback, no source twin).
    ("public", "VIEWER_PUBLIC", _bool01, False),
)
# Retired names warn, because each only asked for work that no longer exists.
RETIRED_ENV = {
    "VIEWER_WITNESS_AUTOBUILD": "the runtime witness autobuild was deleted (VIEWER P5); "
                                "witnesses come from the witness index viewer/build.py builds",
    "VIEWER_WITNESS_AUTO_DIR": "the runtime witness autobuild was deleted (VIEWER P5)",
    "VIEWER_WITNESS_AUTO_ROWS": "the runtime witness autobuild was deleted (VIEWER P5)",
    "SASS_ORACLE_CONNECTIONS_PER_ARCH": "the resident oracle clients were deleted: every word "
                                        "goes through rsi_core.nvdisasm",
}
# Blank variables are unset, except these.
EMPTY_MEANS = {
    "VIEWER_PACKED_SHARED_HELPER": False,  # Anything but "1" is off.
    "VIEWER_PACKED_POINT_HELPER": False,
    "VIEWER_SIBLING_CTX_MAX": 0,  # 0 = unbounded.
    # '' is the one empty entry the federation reports.
    "SRC_CORPUS_INDEXES": _RAW,
}
# NV_SCHEMA: the permanent alias of SASS_ISA_SCHEMA, read after it.
DECLARED = ("SASS_ISA_SCHEMA", "NV_SCHEMA", "CORPUS_INDEX", "CORPUS_INDEXES",
            "SILICON_REVIEW_DIR", "WIKI_ISA_DATA", "CORPUS_BUILD_DIR",
            "SASS_SCHED_DATA", "VIEWER_DATA_ROOTS", "KSCOPE_ALLOWED_HOSTS")
# KSCOPE_ALLOWED_HOSTS is KernelScope's list of the names its serve answers besides loopback
# (studio/kernelscope's serve/principal.py, allowed_hosts), a comma list such as "box.lan,100.64.0.7".
# A viewer that is not public lets pages on loopback and on those names read its replies and send it
# POSTs (server/http.py, _page_allowed, beside the tailnet name main starts it for), so one setting covers both
# servers.
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "[::1]")


def host_of(value) -> str | None:
    """The name in a host[:port] value, lower case and without its port ("[::1]" keeps its brackets):
    "" for an empty value, and None for a value of another shape. KernelScope's serve reads its list
    by the same rule (serve/principal.py:host_of), which this unit may not import."""
    m = re.fullmatch(r"(\[[^\]]*\]|[^:]*)(?::\d*)?", (value or "").strip().lower())
    return m.group(1) if m else None


def name_answered(name, names) -> bool:
    """Whether a Host's or an Origin's name (as host_of gives it) is one of `names`, which hold no
    trailing dot: a loopback name only as LOOPBACK_HOSTS spells it, and any other with or without one
    trailing dot ("box.lan." is the absolute spelling of "box.lan"). "localhost." and "127.0.0.1." are
    not loopback, because a browser may ask DNS for such a name. KernelScope's serve matches by the
    same rule (serve/principal.py:name_answered)."""
    if not name:
        return False
    if name in LOOPBACK_HOSTS:
        return True
    bare = name.removesuffix(".")
    return bare in names and bare not in LOOPBACK_HOSTS


# A leftover --config or VIEWER_CONFIG refuses: ignoring it would serve other settings than the
# operator wrote.
NO_CONFIG_FILE = ("The viewer does not read a configuration file. "
                  "Pass settings at startup. For example, use uv run local.py --viewer --port 8765. "
                  "See docs/local.md.")


class Config:
    """Frozen settings; replace(**changes) derives a copy (tests do)."""

    __slots__ = ("_v",)

    def __init__(self, values: dict):
        object.__setattr__(self, "_v", dict(values))

    def __getattr__(self, key):
        try:
            return self._v[key]
        except KeyError:
            raise AttributeError(key) from None

    def __setattr__(self, key, value):
        raise AttributeError("Config is frozen; use replace()")

    def replace(self, **changes) -> "Config":
        unknown = set(changes) - set(self._v)
        if unknown:
            raise KeyError(f"not a setting: {sorted(unknown)}")
        return Config({**self._v, **changes})

    def as_dict(self) -> dict:
        return dict(self._v)


def _cli(argv) -> argparse.Namespace:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--config")  # Only so that load can refuse it; see NO_CONFIG_FILE.
    ap.add_argument("--port")
    ap.add_argument("--host")
    ap.add_argument("--corpus", choices=("auto", "explicit"))
    ap.add_argument("--corpus-expected", dest="corpus_expected")
    # The last of --tailnet/--local wins, over VIEWER_TAILNET too.
    ap.add_argument("--tailnet", dest="tailnet", action="store_const", const="1")
    ap.add_argument("--local", dest="tailnet", action="store_const", const="0")
    ap.add_argument("--access-log", dest="access_log", action="store_const", const="1")
    ap.add_argument("--keep-requests", dest="keep_requests", action="store_const", const="1")
    ap.add_argument("--memory-max", dest="memory_max")
    ap.add_argument("--check-config", action="store_true")
    reference = ap.add_mutually_exclusive_group()
    reference.add_argument("--reference-only", action="store_true")
    reference.add_argument("--reference-sass", metavar="PATH")
    ns, _rest = ap.parse_known_args(list(argv))
    return ns


def load(argv=(), environ=None, *, warn=sys.stderr) -> Config:
    """Build the Config; `environ` (default the process environment) is read only here, `warn` gets
    one line per retired name."""
    env = os.environ if environ is None else environ
    cli = _cli(argv)
    if cli.config is not None:
        raise ConfigError(f"--config: {NO_CONFIG_FILE}")
    if env.get("VIEWER_CONFIG"):
        raise ConfigError(f"VIEWER_CONFIG: {NO_CONFIG_FILE}")
    values = {}
    for key, env_name, parse, default in KNOBS:
        name, raw = env_name, None
        if env_name in env and (env[env_name].strip() or env_name in EMPTY_MEANS):
            raw = env[env_name]
            if not raw.strip():
                values[key] = (EMPTY_MEANS[env_name] if EMPTY_MEANS[env_name] is not _RAW
                               else parse(name, raw))
                continue
        cli_raw = getattr(cli, key, None)
        if cli_raw is not None:
            name, raw = f"--{key}", cli_raw
        values[key] = default if raw is None else parse(name, raw)
    for retired, why in RETIRED_ENV.items():
        if retired in env and warn is not None:
            print(f"[viewer config] {retired} is ignored: {why}", file=warn)
    # Declared overrides keep their empty-value semantics.
    values["corpus_index"] = env.get("CORPUS_INDEX", "/var/tmp/corpus_index")
    # each listed name without one trailing dot, which name_answered then allows in a request
    listed = ((host_of(name) or "").removesuffix(".") for name in env.get("KSCOPE_ALLOWED_HOSTS", "").split(","))
    values["allowed_hosts"] = tuple(sorted(set(LOOPBACK_HOSTS) | {name for name in listed if name}))
    values["sched_data"] = _rsi_paths.data_dir("SASS_SCHED_DATA", _rsi_paths.default_sched_data_dir(), environ=env)
    # CORPUS_INDEXES='' is "no corpus search", not unset.
    values["corpus_indexes"] = (tuple(env["CORPUS_INDEXES"].split(os.pathsep))
                                if "CORPUS_INDEXES" in env else None)
    # data_dir's rule; None when unset (the attest cache root names its default).
    for key, name in (("wiki_isa_data", "WIKI_ISA_DATA"),
                      ("corpus_build_dir", "CORPUS_BUILD_DIR")):
        values[key] = _rsi_paths.data_dir(name, "", environ=env) or None
    # Discovery fills unset knobs; main exports them to children.
    values["discovered"] = {}
    if not values["corpus_expected"]:
        values.update(corpus_index=None, src_corpus_index=None, src_corpus_indexes=(),
                      corpus_indexes=(), corpus_build_dir=os.path.join(SASS_ISA, "schemas"))
        # Only search the examples supplied with this checkout.
        gallery = os.path.join(VIEWER, "gallery")
        if not values["public"] and os.path.isdir(gallery):
            values.update(corpus_index=gallery, corpus_indexes=None)
            # The compact gallery has no private corpus IDs. Load the independent
            # bit-editor examples next to their own schemas. Explicit paths win.
            if not (values["witnesses"] or cli.reference_only or cli.reference_sass):
                schemas = os.path.join(SASS_ISA, "schemas")
                by_arch = dict(values["witnesses_map"])
                for arch in sorted(os.listdir(schemas)):
                    index = os.path.join(schemas, arch, "witnesses.json")
                    if ARCH_RE.fullmatch(arch) and os.path.isfile(index):
                        by_arch.setdefault(arch, index)
                values.update(witnesses_map=by_arch)
    elif values["public"]:
        # Empty federations keep the viewer from opening a fallback index or a source twin.
        values.update(corpus_index=None, src_corpus_index=None, src_corpus_indexes=())
        if values["corpus_indexes"] in (None, ("",)):
            values["corpus_indexes"] = ()
    elif values["corpus"] == "auto":
        from viewer.server import discover
        log = warn if warn is not None else io.StringIO()
        try:
            found = discover.discover(env, log=log)
        except Exception as exc:  # noqa: BLE001 - survivable, never silent
            print(f"[viewer config] corpus auto failed ({type(exc).__name__}: "
                  f"{exc}); using the explicit settings", file=log)
            found = {}
        values["discovered"] = found
        if "CORPUS_INDEXES" in found:
            values["corpus_indexes"] = tuple(found["CORPUS_INDEXES"].split(os.pathsep))
        if "SASS_SCHED_DATA" in found:
            values["sched_data"] = found["SASS_SCHED_DATA"]
        if "CORPUS_INDEX_BIN" in found and values["corpus_index_bin"] is None:
            values["corpus_index_bin"] = found["CORPUS_INDEX_BIN"]
    values["schema_path"] = (env.get("SASS_ISA_SCHEMA") or env.get("NV_SCHEMA")
                             or os.path.join(SASS_ISA, "schema.json"))
    values["check_config"] = bool(cli.check_config)
    values["reference_sass"] = None
    if cli.reference_sass is not None:
        exe = os.path.abspath(os.path.expanduser(cli.reference_sass))
        if not os.path.isfile(exe) or not os.access(exe, os.X_OK):
            raise ConfigError("--reference-sass needs the path to an executable sass binary")
        values["reference_sass"] = exe
    values["reference_only"] = cli.reference_only or cli.reference_sass is not None
    if values["reference_only"]:
        values["warm_at_boot"] = False
    return Config(values)


def main(argv=None) -> int:
    """`--check-config`: exit 0 and print the settings, or 2 and the error."""
    try:
        cfg = load(sys.argv[1:] if argv is None else argv)
    except ConfigError as exc:
        print(f"viewer config: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(cfg.as_dict(), indent=1, sort_keys=True, default=str))
    return 0
