"""Viewer server: static files plus live decode/disasm/assemble APIs.
nvdisasm gets 16 bytes, a 5 s timeout and a capped output. /api/decode and
/api/assemble run in-process on the LIVE schema; the assembler refuses bytes
whose canonical decode differs. Caps: 1 KB per instruction, 64 KB/256 pairs."""
from __future__ import annotations
import os as _w3f_os, sys as _w3f_sys  # noqa: E401  FACTORY F1/F2 mover: the modules below moved
_w3f_sys.path[:0] = [_w3f_os.path.normpath(_w3f_os.path.join(_w3f_os.path.dirname(_w3f_os.path.abspath(__file__)), "../../tools"))]

import atexit
import contextlib
import functools
import io
import json
import os
import re
import sys
import threading
import time

_VIEWER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REPO = os.path.dirname(_VIEWER)
for _p in (_REPO, os.path.join(_REPO, "tools"),
           os.path.join(_REPO, "tools", "f2fp")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sass_assemble as SA  # noqa: E402  -- native schema-driven assembler
import schema_decode as SD  # noqa: E402  -- the decode surface (Rust engine)
import viewerstore as VS  # noqa: E402  -- the schema store (a schema as its file's bytes)
from rsi_core.arches import ALL_ARCHS, DROPPED_ARCHS  # noqa: E402  -- the ONE fleet list (sm_86/sm_121a are out)
from rsi_core import nvdisasm as nvd  # noqa: E402  -- the one door to nvdisasm

if _VIEWER not in sys.path:
    sys.path.insert(0, _VIEWER)
from viewer.server import config as VC  # noqa: E402  -- the one frozen Config (plan P2)
from viewer.server.cache import LRU  # noqa: E402

from viewer.server import http as HTTP  # noqa: E402
from viewer.server import memory as MEM  # noqa: E402
from viewer.server.http import Handler, ThreadingServer, _resolve_bind  # noqa: E402,F401

# Family modules never import this composition root.
from viewer.server import witness as W  # noqa: E402
from viewer.server.witness import (  # noqa: E402  -- route handlers
    api_modifier_witness,
    api_sampleable,
    api_variant_sample,
    api_witness,
    api_witness_defaults)
from viewer.server import corpus as C  # noqa: E402
from viewer.server import kernel_labels as KL, search as S  # noqa: E402
from viewer.server.search import (  # noqa: E402,F401  -- route handlers
    api_corpus_meta,
    api_corpus_names,
    api_isa_forms,
    api_isa_search,
    api_kernel,
    api_search)
from viewer.server import decode as DEC  # noqa: E402
from viewer.server.decode import (  # noqa: E402,F401  -- route handlers
    api_assemble,
    api_assemble_lines,
    api_complete,
    api_cross_decode,
    api_decode,
    api_decode_batch,
    api_f2fp,
    api_f2fp_combo,
    api_f2fp_search,
    api_flag_compat,
    api_modcombo,
    api_modcombo_synth,
    api_modifier_order,
    api_sample_lines,
    api_suggest,
    api_value_diff)
from viewer.server import disasm as D  # noqa: E402
from viewer.server.disasm import (  # noqa: E402,F401  -- route handlers
    api_disasm,
    api_upload)
from viewer.server import explain as EXP  # noqa: E402
from viewer.server.explain import (  # noqa: E402,F401  -- route handlers
    api_explain)
from viewer.server import evidence as EV  # noqa: E402
from viewer.server.evidence import (  # noqa: E402,F401  -- route handlers
    api_attest,
    api_attest_matrix,
    api_legality,
    api_legality_matrix,
    api_pipeline_reference,
    api_modifier_xarch_evidence,
    api_ptx_presence,
    api_xarch_adjudication,
    api_xarch_verdicts)
from viewer.server import measured as ME  # noqa: E402
from viewer.server.measured import (  # noqa: E402,F401  -- route handlers
    api_measured,
    api_measured_matrix)
from viewer.server import assets as AS  # noqa: E402
from viewer.server.assets import (  # noqa: E402,F401  -- route handlers
    api_archs)
from viewer.server import atlas as ATL  # noqa: E402
from viewer.server.atlas import (  # noqa: E402,F401  -- route handlers
    api_atlas,
    api_atlas_bridge,
    api_atlas_index,
    api_atlas_resolve,
    api_atlas_rw)
from viewer.server import timing_law as TL  # noqa: E402
from viewer.server.timing_law import api_pipe_classes, api_timing_law, api_timing_law_op  # noqa: E402,F401  -- route handlers
from viewer.server.agent_api import (  # noqa: E402,F401  -- route handlers
    api_agent_diff,
    api_agent_family,
    api_agent_index,
    api_agent_op,
    api_agent_search)

_canonical_arch = VC.canonical_arch


def _configured_arch(cfg) -> str:
    """The primary arch, or a hard error: a default serves the wrong ISA."""
    arch = cfg.arch
    if not arch:
        try:
            arch = VS.open_schema(cfg.schema_path).get("arch")
        except (OSError, json.JSONDecodeError) as e:
            raise RuntimeError(
                "VIEWER_ARCH is unset and the schema architecture could not "
                f"be read from {cfg.schema_path}: {e}") from e
    arch = _canonical_arch(arch)
    if not re.fullmatch(r"sm_[0-9]+[a-z]?", arch):
        raise RuntimeError(
            "VIEWER_ARCH is unset or invalid and the schema has no valid "
            f"canonical architecture: {arch!r}")
    return arch


_nvdisasm_arch = VC.nvdisasm_arch




def _discover_archs(app) -> dict:
    """arch -> schema.json path (the primary: its schema path). Explicit map
    entries beat discovery, so a deployment can name job artifacts."""
    arch, schemas_dir = app.arch, app.schemas_dir
    out = {arch: app.schema_path}
    for name, path in app.schema_path_map.items():
        if name != arch and not os.path.isfile(path):
            raise RuntimeError(
                f"VIEWER_SCHEMA_MAP path for {name} is not a file: {path}")
        out.setdefault(name, path)
    if os.path.isdir(schemas_dir):
        for name in sorted(os.listdir(schemas_dir)):
            p = os.path.join(schemas_dir, name, "schema.json")
            if AS._ARCH_NAME_RE.match(name) and os.path.isfile(p):
                out.setdefault(name, p)
    # Retired arches never enter the registry. The primary arch is exempt.
    for name in [n for n in out if n in DROPPED_ARCHS and n != arch]:
        del out[name]
        print(f"[viewer] retired arch {name} excluded from the schema "
              "registry (run_arch_common.DROPPED_ARCHS)")
    return out


from viewer.server.cache import file_identity, path_identity as _file_identity  # noqa: E402


def _arch_ctx(app, arch: "str | None") -> "dict | None":
    """Resolve an optional request arch: None => primary; unknown raises
    KeyError. Siblings hot-reload, the primary is a start snapshot. A sibling
    builds with ``set_modifier_order=False`` (never mutates primary order)."""
    if arch is not None and not isinstance(arch, str):
        raise ValueError("arch must be a string")
    arch = (arch or "").strip().lower()
    if not arch or arch == app.arch:
        MEM.hold(app, app.arch)
        return None
    path = app.arch_paths[arch]
    # held before the lock, so no eviction takes it from this request (memory.py)
    MEM.hold(app, arch)
    ctx = app.siblings.get(arch)
    if ctx is not None and ctx.get("identity") == _file_identity(path):
        return _load_arch_ctx(app, arch, path)
    # a load is admitted before it starts, so one past the ceiling is refused and loads nothing
    try:
        with MEM.admitted(app, arch, MEM.ctx_per_byte()):
            return _load_arch_ctx(app, arch, path, fallback=False)
    except VS.Refused:
        # the library refuses the file: it loads through Python, admitted as the legacy store
        with MEM.admitted(app, arch, MEM.ctx_per_byte(native=False)):
            return _load_arch_ctx(app, arch, path)


def _load_arch_ctx(app, arch: str, path: str, fallback: bool = True) -> dict:
    with app.siblings_lock:
        identity = _file_identity(path)
        ctx = app.siblings.get(arch)
        if ctx is None or ctx.get("identity") != identity:
            stale_ctx = ctx
            print(f"Loading sibling arch {arch} from {path}…", file=sys.stderr)
            while True:
                before = _file_identity(path)
                schema, sha256 = VS.load_schema(path, fallback=fallback)
                declared = schema.get("arch")
                schema_arch = _canonical_arch(declared)
                if schema_arch and schema_arch != arch:
                    # Report the raw declaration too.
                    raise RuntimeError(
                        f"schema at {path} declares {declared!r} "
                        f"(canonically {schema_arch}), expected {arch}")
                pinned = DEC.pin_modifier_order(schema)
                asm = None
                if not app.cfg.reference_only or app.cfg.reference_sass:
                    with contextlib.redirect_stdout(io.StringIO()):
                        asm = SA.SassAssembler(path, set_modifier_order=False)
                after = _file_identity(path)
                if before == after:
                    break
            DEC.route_on_assembler(arch, schema, asm, path, after)
            ctx = {
                "arch": arch,
                "identity": after,
                "sha256": sha256,
                "schema": schema,
                "asm": asm,
                "nvarch": _nvdisasm_arch(arch),
                "modorder_pinned": pinned,
            }
            app.siblings[arch] = ctx
            # Release the replaced context too (each adopt flip leaked one).
            if stale_ctx is not None:
                try:
                    SD.invalidate_schema(stale_ctx["schema"])
                    if "modcombo" in sys.modules:
                        sys.modules["modcombo"].invalidate(stale_ctx["schema"])
                    print(f"  {arch}: replaced sibling ctx released "
                          f"(decode-engine pin dropped)", file=sys.stderr)
                except Exception as e:  # Release must never break the reload.
                    print(f"  sibling ctx {arch}: replaced-ctx release "
                          f"failed: {e!r}", file=sys.stderr)
            print(f"  {arch}: {len(schema.get('variants', {}))} variants",
                  file=sys.stderr)
        app.siblings.move_to_end(arch)
        app.siblings.trim()
    return ctx


def _release_sibling_ctx(app, old: str, old_ctx: dict) -> None:
    """The sibling LRU's eviction hook: dropping the entry leaks engines."""
    try:
        SD.invalidate_schema(old_ctx["schema"])
        if "modcombo" in sys.modules:  # Its support index pins it too.
            sys.modules["modcombo"].invalidate(old_ctx["schema"])
    except Exception as e:  # Release must never break this request.
        print(f"  sibling ctx {old}: decode-engine release failed:"
              f" {e!r}", file=sys.stderr)
    try:
        # its assembler serves the schema file, or an augmented copy of it (SassAssembler._path)
        for _sib_path in {app.arch_paths.get(old), getattr(old_ctx.get("asm"), "_path", None)} - {None}:
            SA.drop_server(_sib_path)
    except Exception as e:
        print(f"  sibling ctx {old}: assembler release failed:"
              f" {e!r}", file=sys.stderr)
    # its atlas inputs hold its schema, so they leave with it, and its next schema warms again
    app.atlas.inputs.pop(old, None)
    app.atlas.forget_warm(old)
    print(f"  sibling ctx {old} evicted "
          f"(LRU, VIEWER_SIBLING_CTX_MAX={app.cfg.sibling_ctx_max})",
          file=sys.stderr)


def _schema_request_error(app, raw_arch) -> str:
    """Distinguish a known data-only target from a misspelled architecture."""
    arch = str(raw_arch or app.arch).strip().lower()
    from rsi_core import distribution
    if reason := distribution.advanced_refusal(arch):
        return reason
    note = (app.cfg.absent_arch_note or "").strip()
    if note and arch not in app.arch_paths and arch in ALL_ARCHS:
        return (f"architecture {arch!r} has no ISA schema in this deployment "
                f"(shipped: {', '.join(sorted(app.arch_paths))}): {note}")
    if arch not in app.arch_paths and arch in C._known_archs(app):
        return f"architecture {arch!r} has no ISA schema"
    return f"unknown arch {raw_arch!r} (see /api/archs)"


def _req_arch_ctx(app, raw_arch) -> "tuple[dict | None, dict | None]":
    """One request's arch context: (ctx, error), error a ready response."""
    if raw_arch is not None and not isinstance(raw_arch, str):
        return None, {"ok": False, "error": "arch must be a string"}
    try:
        return _arch_ctx(app, raw_arch), None
    except KeyError:
        return None, {"ok": False, "error": _schema_request_error(app, raw_arch)}
    except (OSError, RuntimeError, ValueError) as exc:
        return None, {"ok": False,
                      "error": f"arch context unavailable: {exc}"}


# GET routes: (handler, heavy). variant_sample reserves a slot only for live scans.
_GET_ROUTES = {
    "/api/search":         (api_search, False),
    "/api/kernel":         (api_kernel, False),
    "/api/isa_search":     (api_isa_search, False),
    "/api/isa_forms":      (api_isa_forms, False),
    "/api/f2fp":           (api_f2fp, False),
    "/api/f2fp_search":    (api_f2fp_search, False),
    "/api/f2fp_combo":     (api_f2fp_combo, False),
    "/api/attest":         (api_attest, False),
    "/api/attest_matrix":  (api_attest_matrix, False),
    "/api/xarch_verdicts": (api_xarch_verdicts, False),
    "/api/xarch_adjudication": (api_xarch_adjudication, False),
    "/api/modifier_xarch_evidence": (api_modifier_xarch_evidence, False),
    "/api/legality":       (api_legality, False),
    "/api/legality_matrix": (api_legality_matrix, False),
    "/api/measured":       (api_measured, False),
    "/api/measured_matrix": (api_measured_matrix, False),
    "/api/archs":          (api_archs, False),
    "/api/sampleable":     (api_sampleable, False),
    "/api/witness_defaults": (api_witness_defaults, False),
    "/api/corpus_meta":    (api_corpus_meta, False),
    "/api/corpus_names":   (api_corpus_names, False),
    "/api/modcombo":       (api_modcombo, False),
    "/api/complete":       (api_complete, False),
    "/api/modifier_order": (api_modifier_order, False),
    "/api/sample_lines":   (api_sample_lines, False),
    "/api/variant_sample": (api_variant_sample, False),
    "/api/ptx_presence":   (api_ptx_presence, False),
    "/api/explain":        (api_explain, False),
    "/api/pipeline_reference": (api_pipeline_reference, False),
    "/api/atlas":          (api_atlas, False),
    "/api/atlas_bridge":   (api_atlas_bridge, False),
    "/api/atlas_index":    (api_atlas_index, False),
    "/api/atlas_resolve":  (api_atlas_resolve, False),
    "/api/atlas_rw":       (api_atlas_rw, False),
    "/api/timing_law":     (api_timing_law, False),
    "/api/timing_law_op":  (api_timing_law_op, False),
    "/api/pipe_classes":   (api_pipe_classes, False),
    "/api/agent/index":    (api_agent_index, False),
    "/api/agent/family":   (api_agent_family, False),
    "/api/agent/op":       (api_agent_op, False),
    "/api/agent/diff":     (api_agent_diff, False),
    "/api/agent/search":   (api_agent_search, False),
}

# POST routes: (handler, body cap, heavy). Upload derives its arch from nvdisasm.
_POST_ROUTES = {
    "/api/upload":      (api_upload, D._UPLOAD_MAX_BYTES + 4096, True),
    "/api/assemble":    (api_assemble, 1024, False),
    "/api/assemble_lines": (api_assemble_lines, DEC.LINES_BODY_MAX, False),
    "/api/disasm":      (api_disasm, 1024, False),
    "/api/decode":      (api_decode, 1024, False),
    "/api/decode_batch": (api_decode_batch, 8 * 1024, False),
    "/api/cross_decode": (api_cross_decode, 1024, True),
    "/api/flag_compat": (api_flag_compat, 64 * 1024, False),
    "/api/witness":     (api_witness, 1024, True),
    "/api/modifier_witness": (api_modifier_witness, 2 * 1024 * 1024, True),  # up to 256 claims
    "/api/modcombo_synth": (api_modcombo_synth, 4096, True),
    "/api/suggest":     (api_suggest, 4096, True),

    "/api/value_diff":  (api_value_diff, 32 * 1024 * 1024, True),
}

# A shared studio (VIEWER_SHARED) keeps these routes off whole, because each needs nvdisasm for all it
# does: each answers its sentence before any work. The routes that keep working without nvdisasm check
# app.cfg.shared inside their handler.
_SHARED_OFF_POSTS = {
    "/api/upload":      D.UPLOAD_OFF,
    "/api/disasm":      D.NVDISASM_OFF,
    "/api/flag_compat": D.NVDISASM_OFF,
    "/api/suggest":     D.NVDISASM_OFF,
}


REFERENCE_ONLY = ("Use --viewer --sass PATH for SASS Static Check and Decode without CUDA. "
                  "For the Encoding Lab, open the full viewer on Linux or Modal.")
REFERENCE_ASSEMBLY = ("SASS Static Check and Decode use the local assembler and instruction tables. "
                      "No NVIDIA validation or GPU execution. The full viewer on Linux or Modal adds the Encoding Lab.")
_LOCAL_ASSEMBLY_ROUTES = frozenset({"/api/assemble", "/api/assemble_lines", "/api/decode", "/api/decode_batch"})


def _reference_off(app, body):
    return D.off(app.reference_note)


def _shared_off_routes(post_routes: dict) -> dict:
    """The POST routes with each one a shared studio keeps off answering its sentence. The body cap and
    the heavy flag stay as they were, so the bodies held at once stay bounded as before."""
    out = dict(post_routes)
    for path, sentence in _SHARED_OFF_POSTS.items():
        _handler, cap, heavy = out[path]
        out[path] = (lambda _app, _body, sentence=sentence: D.off(sentence), cap, heavy)
    return out



def _warm_sibling_ctx(app) -> str:
    """Load every sibling arch context (the first /api/cross_decode cost) and
    say what happened. Skipped when the LRU cap is below the sibling count:
    warming past the cap only evicts what it loaded."""
    siblings = sorted(a for a in app.arch_paths if a != app.arch)
    if not siblings:
        return "none to load"
    if app.cfg.sibling_ctx_max and app.cfg.sibling_ctx_max < len(siblings):
        print(f"boot warm: sibling contexts skipped — "
              f"VIEWER_SIBLING_CTX_MAX={app.cfg.sibling_ctx_max} is below the "
              f"{len(siblings)} siblings; warming all would only thrash "
              f"the LRU", file=sys.stderr)
        return f"SKIPPED (cap {app.cfg.sibling_ctx_max} < {len(siblings)})"
    print(f"boot warm: loading {len(siblings)} sibling arch contexts "
          f"({', '.join(siblings)}) — each holds the context lock for its "
          f"own load, as a request would", file=sys.stderr)
    t0 = time.time()
    loaded = 0
    for arch in siblings:
        try:
            with MEM.request(app):
                _arch_ctx(app, arch)
            loaded += 1
        except (Exception, MEM.Refused) as e:   # one bad schema must not stop the rest
            print(f"boot warm: sibling ctx {arch} failed: "
                  f"{type(e).__name__}: {e}", file=sys.stderr)
    print(f"boot warm: {loaded}/{len(siblings)} sibling arch contexts loaded "
          f"in {time.time() - t0:.1f}s", file=sys.stderr)
    return (f"{loaded}/{len(siblings)} loaded" if loaded == len(siblings)
            else f"PARTIAL {loaded}/{len(siblings)}")


def _warm_engines(app) -> None:
    """Run the boot warm-ups; never raises. The last line names each stage."""
    if not app.cfg.warm_at_boot:
        print("boot warm: disabled (VIEWER_WARM_AT_BOOT=0)", file=sys.stderr)
        return
    t0 = time.time()
    outcome = {}
    for name, stage in (("siblings", _warm_sibling_ctx),):
        try:
            outcome[name] = str(stage(app) or "done")
        except Exception as e:   # pragma: no cover - warm must never die
            outcome[name] = f"FAILED ({type(e).__name__})"
            print(f"boot warm: {name} failed: {type(e).__name__}: {e}",
                  file=sys.stderr)
    detail = ", ".join(f"{k}: {v}" for k, v in outcome.items())
    print(f"boot warm: complete in {time.time() - t0:.1f}s — {detail}",
          file=sys.stderr)


def _warm_first_visit(app, when: str) -> None:
    """Answer a first visit's questions once here so the reader gets memo hits: /api/archs (8-13 s
    cold on a loaded box), the primary's atlas index (5.5 s), which
    under a memory ceiling may go back once no request holds the primary: after idle_release_s
    (memory.release_idle, though a shared viewer keeps it then), or sooner when the ceiling needs
    the room, and the gzip of the primary's /schema.json (0.73 s). `when` names the manifest phase."""
    t0 = time.time()
    for name, call in (("/api/archs", lambda: AS.api_archs(app)),
                       (f"/api/atlas_index?arch={app.arch}",
                        lambda: ATL.api_atlas_index(app, f"arch={app.arch}")),
                       ("/schema.json gzip", lambda: HTTP.warm_schema_gz(app))):
        try:
            with MEM.request(app):
                call()
        except (Exception, MEM.Refused) as e:  # pragma: no cover - warm must not die
            print(f"manifest warm: {name} ({when}) failed: {type(e).__name__}: {e}",
                  file=sys.stderr)
    print(f"manifest warm: first-visit answers ({when}) ready in "
          f"{time.time() - t0:.1f}s", file=sys.stderr)


def warm_manifest(app) -> None:
    """Precompute what /api/archs consults, then open the gate; failures degrade one capability,
    never the manifest. VIEWER_WARM_AT_BOOT=0 skips the first-visit answers, not the gate."""
    if app.cfg.warm_at_boot:
        _warm_first_visit(app, "warming")
    try:
        C._corpus_arch_stats(app)
    except Exception as e:  # pragma: no cover - warm must not die
        print(f"manifest warm: corpus stats failed: {e}", file=sys.stderr)
    for a in list(app.arch_paths):
        for probe in (EV._load_coverage_by_variant, EV._attest, EV._arch_proof,
                      W.witness_source):
            try:
                probe(app, a)
            except Exception as e:  # pragma: no cover
                print(f"manifest warm: {probe.__name__}({a}) failed: {e}",
                      file=sys.stderr)
    app.warm_done.set()
    print("manifest warm complete — /api/archs now serves full "
          "corpus/evidence capabilities", file=sys.stderr)
    if app.cfg.warm_at_boot:
        _warm_first_visit(app, "full")
    C._start_packed_channels(app)


def _bind_server(host: str, port: int, app, names=()) -> "ThreadingServer":
    """The listening server, which also answers requests made for `host` and `names`, and lets pages on
    `names` read and post (ThreadingServer.page_names); a port another process holds refuses in one line
    naming the flag."""
    import errno
    try:
        return ThreadingServer((host, port), Handler, app, names=names)
    except OSError as e:
        if e.errno != errno.EADDRINUSE:
            raise
        raise SystemExit(
            f"viewer: port {port} on {host} is already in use (another viewer "
            f"or a release is serving there); start it again with "
            f"--port {port + 1 if port < 65535 else port - 1}") from None


def main(argv=None) -> int:
    """serve.py's command line (default sys.argv[1:]). Every setting is read
    once; a malformed value refuses startup."""
    argv = sys.argv[1:] if argv is None else list(argv)
    try:
        cfg = VC.load(argv)
    except VC.ConfigError as e:
        raise SystemExit(f"viewer config: {e}") from None
    if cfg.check_config:
        print(json.dumps(cfg.as_dict(), indent=1, sort_keys=True, default=str))
        return 0
    # Export discovered settings to children without overwriting explicit overrides.
    os.environ.update(cfg.discovered)
    if cfg.shared:
        # A studio many people share starts no NVIDIA tool: nvdisasm's one door refuses every run in
        # this process, so a path whose own shared check is missing still starts none. Process-wide,
        # like the spawn check below, so it is set before the App and its warm threads start.
        nvd.refuse_runs(D.NVDISASM_OFF)
    if cfg.reference_only:
        if cfg.reference_sass:
            os.environ["SASS_SERVE_BIN"] = cfg.reference_sass
        nvd.refuse_runs(REFERENCE_ASSEMBLY if cfg.reference_sass else REFERENCE_ONLY)
    app = App(cfg)
    # process-wide, so the server's process sets it and an App a test builds does not
    import sass_client
    sass_client.set_spawn_check(MEM.engine_check(app))
    # the inline ops on a server no eviction releases, since they borrow whichever schema's ran last
    SD.set_any_client_own(True)
    print("memory: " + (f"at most {cfg.memory_max / 2**30:.1f} GiB (memory_max)" if cfg.memory_max
                        else "no ceiling (memory_max is 0)"), file=sys.stderr)
    if "--build-witnesses" in argv or "--build-view" in argv:
        from viewer import build as B   # the offline builders (viewer/build.py)
        return B.main(app, argv) if "--build-witnesses" in argv else B.views_main(app, argv)
    if "--build-labels" in argv:
        return KL.main(app, argv)
    host, mode, public_name = _resolve_bind(app.cfg)
    # Bind before "Serving on": a taken port refuses in one line and starts no warm thread.
    srv = _bind_server(host, app.cfg.port, app, names=(public_name,) if public_name else ())
    # a serving viewer under a ceiling gives back what nobody uses (memory.py:release_idle); the
    # atexit hooks, which SIGTERM runs too, stop the sweep and wait for a pass in progress
    stop_idle_sweep = MEM.start_idle_sweep(app)
    if stop_idle_sweep is not None:
        atexit.register(stop_idle_sweep)
        print(f"memory: gives back what nobody used for {cfg.idle_release_s / 60:g} min "
              "(idle_release_s)", file=sys.stderr)
    print(f"Serving on http://{host}:{app.cfg.port}  [{mode}]", file=sys.stderr)
    _f2fp_mod_ = DEC._f2fp_mod()
    if _f2fp_mod_ is not None:
        _f2fp_warn_line = _f2fp_mod_.dark_index_warning(sorted(app.arch_paths))
        if _f2fp_warn_line:
            print(_f2fp_warn_line, file=sys.stderr)
    if mode == "tailnet" and public_name:
        print(f"  Tailnet devices: http://{public_name}:{app.cfg.port}", file=sys.stderr)
    if host not in ("127.0.0.1", "localhost"):
        print("  NOTE: reachable by other devices on this interface; the "
              "/api endpoints run nvdisasm + the assembler on request input.",
              file=sys.stderr)
        # which names it answers (http.py:_host_answered)
        named = f", localhost or {public_name}" if mode == "tailnet" and public_name else " or localhost"
        print(f"  NOTE: it answers a request made for an IP address{named}. To reach the viewer by any "
              "other name (a short or LAN name of this computer, a DNS name of your own, or through a reverse "
              "proxy that passes on the browser's Host), add that name to KSCOPE_ALLOWED_HOSTS in the "
              "environment the viewer is started with (421 otherwise).", file=sys.stderr)
    threading.Thread(target=warm_manifest, args=(app,), daemon=True,
                     name="warm-_warm_manifest").start()
    if app.cfg.public and app.cfg.warm_at_boot:
        threading.Thread(target=HTTP.warm_public_tables, args=(app,), daemon=True,
                         name="warm-public-tables").start()
    # systemd stops with SIGTERM: run the atexit hooks, then exit at once (joining busy executor
    # threads can outlive the stop timeout).
    import signal

    def _on_sigterm(*_):
        atexit._run_exitfuncs()
        os._exit(0)
    signal.signal(signal.SIGTERM, _on_sigterm)
    with srv:
        threading.Thread(target=_warm_engines, args=(app,), daemon=True,
                         name="warm-engines").start()
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            return 0
    return 0




class FifoLock:
    """A lock its waiters get in the order they asked, where threading.Lock lets the thread that releases it
    take it straight back. The SASS lines check takes the assembler a line at a time, so an /api/assemble that
    asks meanwhile goes next (decode.api_assemble_lines)."""

    def __init__(self):
        self._cv = threading.Condition()
        self._issued = self._serving = 0
        self._dropped = set()       # tickets whose waiter left before its turn: the turn passes them by

    def __enter__(self):
        with self._cv:
            ticket = self._issued
            self._issued += 1
            try:
                self._cv.wait_for(lambda: self._serving == ticket)
            except BaseException:
                self._dropped.add(ticket)
                self._next()
                raise

    def __exit__(self, *_exc):
        with self._cv:
            self._serving += 1
            self._next()

    def _next(self):
        """Pass the turn over every dropped ticket and wake the waiters (the caller holds _cv)."""
        while self._serving in self._dropped:
            self._dropped.discard(self._serving)
            self._serving += 1
        self._cv.notify_all()


class App:
    """One viewer server, built from one Config. Reads no environment."""

    def __init__(self, cfg, *, load_assembler=None):
        self.cfg = cfg
        self.viewer_dir, self.repo_dir = _VIEWER, _REPO
        self.schemas_dir = cfg.schemas_dir
        self.schema_path_map = cfg.schema_map
        self.schema_path = cfg.schema_path
        self.arch = _configured_arch(cfg)
        self.nvdisasm_arch = cfg.nvdisasm_arch or _nvdisasm_arch(self.arch)
        identity = file_identity(self.schema_path)
        self.local_assembly = bool(cfg.reference_sass)
        self.reference_note = None
        if cfg.reference_only:
            self.reference_note = REFERENCE_ASSEMBLY if self.local_assembly else REFERENCE_ONLY
        self.asm = None
        if cfg.reference_only and not self.local_assembly:
            print(f"Reading the ISA reference from {self.schema_path}…", file=sys.stderr)
        else:
            print(f"Loading native assembler from {self.schema_path}…", file=sys.stderr)
            with contextlib.redirect_stdout(io.StringIO()):
                self.asm = (load_assembler or SA.load)(self.schema_path)
        # The primary schema and its SHA bind the boot snapshot; only siblings hot-reload.
        self.schema, self.schema_sha256 = VS.load_schema(self.schema_path)
        # Fail closed when the schema declares another arch (a mispaired swap).
        self.declared_primary = _canonical_arch(self.schema.get("arch"))
        if self.declared_primary and self.declared_primary != self.arch:
            raise RuntimeError(
                f"primary schema {self.schema_path} declares "
                f"{self.schema.get('arch')!r} (canonically "
                f"{self.declared_primary}) but is being served as {self.arch} — "
                "refusing to attribute one architecture's schema to another. "
                "Fix VIEWER_ARCH or SASS_ISA_SCHEMA so they name the same arch.")
        # Primary modifier order is process-global; siblings pin their own.
        SD.load_modifier_order_from_schema(self.schema)
        DEC.route_on_assembler(self.arch, self.schema, self.asm, self.schema_path, identity)
        variants = self.schema.get("variants", {})
        print(f"Ready — {len(self.schema['variants'])} variants loaded "
              f"({len(variants)} decodable)", file=sys.stderr)
        self.primary = {"arch": self.arch, "identity": _file_identity(self.schema_path),
                        "sha256": self.schema_sha256, "schema": self.schema,
                        "asm": self.asm, "nvarch": self.nvdisasm_arch}
        self.arch_paths = _discover_archs(self)
        # Sibling contexts hold schemas and assemblers; eviction releases them, never one a request
        # holds (memory.py). 0 is unbounded.
        self.siblings = LRU(cfg.sibling_ctx_max or None, on_evict=functools.partial(_release_sibling_ctx, self),
                            keep=functools.partial(MEM.held, self))
        self.siblings_lock = threading.Lock()
        self.warm_done = threading.Event()
        self.asm_lock = FifoLock()
        self.heavy = threading.BoundedSemaphore(max(1, cfg.heavy_slots))
        self.evidence = EV.State(self)
        self.corpus = C.State(self)
        self.disasm = D.State(cfg)
        self.search = S.State(cfg)
        self.witness = W.State(cfg)
        self.measured = ME.State(self)
        self.decode = DEC.State(self)
        self.explain = EXP.State(cfg)
        self.atlas = ATL.State(self)
        self.timing_law = TL.State(self)
        self.http = HTTP.State()
        self.memory = MEM.State(self)
        self.get_routes = dict(_GET_ROUTES)
        self.post_routes = _shared_off_routes(_POST_ROUTES) if cfg.shared else dict(_POST_ROUTES)
        if cfg.reference_only:
            for path in ("/api/explain", "/api/variant_sample"):
                self.get_routes[path] = (_reference_off, False)
            for path, (_, cap, heavy) in self.post_routes.items():
                if path == "/api/value_diff" or self.local_assembly and path in _LOCAL_ASSEMBLY_ROUTES:
                    continue
                self.post_routes[path] = (_reference_off, cap, heavy)

    def arch_ctx(self, arch):
        """None for the primary, a sibling ctx dict otherwise."""
        return _arch_ctx(self, arch)

    def ctx(self, arch):
        return self.arch_ctx(arch) or self.primary

    def req_ctx(self, raw_arch):
        return _req_arch_ctx(self, raw_arch)

    def known_archs(self):
        return C._known_archs(self)

    def schema_request_error(self, raw_arch) -> str:
        return _schema_request_error(self, raw_arch)

    def corpus_ready(self) -> bool:
        return C._corpus_ready_nb(self)

    def primary_schema_changed(self) -> bool:
        return EV._primary_schema_changed(self)

    def cubin_root(self) -> dict:
        return D._resolve_cubin_root(self)
