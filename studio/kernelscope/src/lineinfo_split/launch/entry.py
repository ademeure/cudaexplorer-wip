"""A kernel name and its built cubin (or its source) to launch arguments: ``(entry, symbol,
args_spec, meta, dims, refusal)``, the way every launching verb resolves them.

What a kernel name means beyond its cubin reaches :func:`resolve_entry_args` through
:class:`EntryLookups`: an imported DSL kernel's captured launch, where its source lives, and the
build that compiled it. :data:`STANDALONE`, the default and the plan reader's, reads what the
work and data directories record (launch/records.py): an import marker or index row, and the
defines and include dirs of the version of record, exactly as the serve reads them. The serve
hands in its own lookups (serve/run/entry.py:SERVE_LOOKUPS), which add only what a running serve
holds: a posted source found by its restart footprints, and the build of a pending snapshot."""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from typing import Callable, List, Optional

from .records import source_build
from .refusal import bad_request, codeless_refusal, exc_payload, refuse


def unknown_source(name: str):
    """The refusal for a kernel whose source no lookup finds."""
    return codeless_refusal(404, "request", f"source for {name!r} is not known to this server — "
                                    "POST /api/recompile first (the harness derives the "
                                    "launch/buffer spec from the kernel signature)")


# Verbs that launch an imported kernel through its captured [param_bytes] plan.
IMPORT_VERBS_LIVE = ("run", "ktime", "sass_trace", "profile")


def _import_entry(cfg, name, base, function, stage):
    """The serve_entry_args seam for an imported DSL binary -> (entry, symbol, [], [], refusal).

    The signature is empty: the parameters are the captured buffer a
    [param_bytes] plan replays (apply_plan_param_bytes)."""
    from .records import import_symbol, kparams_of, read_marker
    sym = import_symbol(cfg, name, function)
    if sym is None:
        try:
            from ..entries import entry_catalog, resolve_symbol
            with open(base, "rb") as bf:
                ent, _why = resolve_symbol(entry_catalog(bf.read()), function)
            sym = ent["symbol"] if ent is not None else None
        except (OSError, ValueError):
            sym = None
    if sym is None:
        ks = [k.get("name") or k.get("symbol")
              for k in (read_marker(cfg.workdir, name) or {}).get("kernels")
              or [] if isinstance(k, dict)]
        return None, None, None, None, refuse(200, stage, "unknown_function",
                                              f"{function!r} is not a kernel of the imported "
                                              f"{name!r}", kernels=ks)
    try:
        with open(base, "rb") as bf:
            kp = kparams_of(bf.read(), sym)
    except OSError:
        kp = None
    if kp is None:
        return None, None, None, None, refuse(200, stage, "unknown_function",
                                              f"{sym!r} has no KPARAM_INFO in {name!r}'s cubin")
    if stage not in IMPORT_VERBS_LIVE:
        return None, None, None, None, (409, {
            "ok": False,
            "stage": "capability" if stage == "profile" else stage,
            "code": "imported_verb_unsupported", "name": name,
            "error": f"{stage} cannot launch the imported kernel {name!r} yet: its parameters are "
                     "a captured parameter buffer (the plan's [param_bytes]), which this verb does "
                     "not replay",
            "hint": "run it (/api/sassrun), which replays the captured launch"})
    entry = {"symbol": sym, "demangled": sym, "qualified_name": sym, "template_args": None,
             "params": None, "import": {"kparams": kp}}
    return entry, sym, [], [], None


def imported_launch(cfg, name, base, function, stage):
    """An imported kernel's captured launch (:func:`_import_entry`), or None for any other kernel.

    The import record next to the cubin is the fast answer: is_imported's index fallback parses
    index.json, which the hot path cannot afford."""
    from .records import read_marker
    if isinstance(getattr(cfg, "workdir", None), str) \
            and read_marker(cfg.workdir, name) is not None:
        return _import_entry(cfg, name, base, function, stage)
    return None


def no_source_refusal(cfg, name, function):
    """No source: an imported kernel needs a captured launch, any other a recompile."""
    from .records import is_imported
    if is_imported(cfg, name) is not None:
        return imported_needs_launch(cfg, name, function)
    return unknown_source(name)


def imported_needs_launch(cfg, name: str, function: str):
    """Refusal for running an imported kernel with no [param_bytes] plan, saying what to do next."""
    from .records import launch_rows, read_marker
    m = read_marker(cfg.workdir, name) or {}
    rows = launch_rows(cfg.workdir, name)
    cur = [r["id"] for r in rows if r.get("cubin_sha256") == m.get("cubin_sha256")]
    if cur:
        hint = ("launch(es) %s of this build are stored: generate the plan "
                "from the newest (POST /api/plan_generate {name, function, "
                "write: true}), or write a [param_bytes] plan by hand"
                % cur[-3:])
    else:
        hint = ("run the DSL program once with the capture on (python -m kscope_capture run …, "
                "KSCOPE_LAUNCH=first): the launch arrives through /api/import_launch"
                + (" (the stored launches are of an earlier build)"
                   if rows else ""))
    return 409, {"ok": False, "stage": "plan", "code": "imported_needs_launch",
                 "name": name, "function": function,
                 "error": (f"{name!r} is an imported kernel: a run replays a captured launch "
                           "through a [param_bytes] plan, and it has none — capture a launch "
                           "(kscope_capture, KSCOPE_LAUNCH)"),
                 "hint": hint, "launches": len(rows),
                 "launches_of_this_build": len(cur)}


def _named_source(cfg, name):
    """The source the context names for ``name``, when it exists."""
    path = cfg.sources.get(name)
    return path if (path is not None and os.path.exists(path)) else None


def _recorded_build(cfg, name, src_path, base):
    """The build the version of record ``name`` in the data directory compiled, as
    launch/records.py:source_build reads it (the plan reader holds no pending build)."""
    return source_build(cfg.workdir, cfg.data_dir, name, src_path)


@dataclass(frozen=True)
class EntryLookups:
    """What only a serve knows about a kernel name, for :func:`resolve_entry_args`.

    - ``imported(cfg, name, base, function, stage)``: None for a kernel that is not imported,
      else ``(entry, symbol, args_spec, meta, refusal)`` for its captured launch.
    - ``missing_source(cfg, name, function)``: the refusal when no source is found.
    - ``find_source(cfg, name)``: the kernel's source path, or None.
    - ``source_build(cfg, name, src_path, base)``: ``(tree root, -I dirs, define tokens)`` that
      read the source as the build of ``base`` compiled it.
    """
    imported: Callable = imported_launch
    missing_source: Callable = no_source_refusal
    find_source: Callable = _named_source
    source_build: Callable = _recorded_build


#: the plan reader's lookups: the directories' records, with no serve behind them
STANDALONE = EntryLookups()


def resolve_entry_args(cfg, name, base, function, nthreads, dims_raw,
                       stage="run", *, signature=None, lookups: Optional[EntryLookups] = None,
                       parses: Optional[dict] = None):
    """The launch args every launching verb shares -> (entry, symbol, spec, meta, dims, refusal).

    `function` (a mangled symbol or a source name) resolves against the built
    cubin's entry catalog, ambiguity refused; args derive through the ABI binding.
    `lookups` answers what only a serve knows (:class:`EntryLookups`); None is
    :data:`STANDALONE`, the plan reader's. `parses`: one caller's own memo of the source parse
    (entries.list_global_entries), so a plan's evaluation and its launch bind parse it once."""
    from .. import abi
    lookups = STANDALONE if lookups is None else lookups

    def _no(t):
        return None, None, None, None, None, t

    if dims_raw is not None and not isinstance(dims_raw, dict):
        return _no(bad_request("'dims' must be an object {name: int|expression}"))
    try:
        dims = abi.resolve_dims(dims_raw)
    except abi.DimError as e:
        return _no(bad_request(f"bad 'dims': {e}"))
    # An imported DSL kernel launches its captured parameter buffer, which only a serve stores.
    imported = lookups.imported(cfg, name, base, function, stage)
    if imported is not None:
        entry, symbol, spec, meta, why = imported
        if why is not None:
            return _no(why)
        return entry, symbol, spec, meta, dims, None

    def _no_source():
        return _no(lookups.missing_source(cfg, name, function))
    from ..entries import (ast_entry_by_symbol, ast_params_for, display_name, entry_catalog,
                           itanium_abi_tagged, list_global_entries, resolve_symbol)
    from ..plan_eval import NAME_UNKNOWN, unknown_names_words
    src_path = lookups.find_source(cfg, name)
    ast_entries = None
    ast_deps = None  # the parse's files past the main
    # Why the listing cannot name parameters: its exception, or its first fatal diagnostic when it
    # lists no such kernel. A name lookup that fails says so, past the p0.. names.
    listing_failed = None
    if src_path is not None:
        # the parse sees what the build of `base` compiled: its tree's include dirs and its
        # defines (a pending-window snapshot's are its own build's, not the version of record's)
        root, incs, defines = lookups.source_build(cfg, name, src_path, base)
        try:
            _listing = list_global_entries(src_path, includes=incs, project_root=root,
                                           defines=defines, parses=parses)
            ast_entries = _listing["entries"]
            ast_deps = _listing.get("deps")
            if _listing.get("missing"):
                listing_failed = _plain_cause(_listing["missing"][0])
        except Exception as e:
            ast_entries = None  # AST enrichment is best-effort
            listing_failed = _plain_cause(f"{type(e).__name__}: {e}")
    cubin_data = None
    try:
        if base is None:
            # no cubin at all (plan_file's source-only bridge): the source resolves the name
            raise ValueError("no cubin")
        with open(base, "rb") as bf:
            cubin_data = bf.read()
        catalog = entry_catalog(cubin_data)
    except (OSError, ValueError):
        catalog = None  # unreadable symtab: source fallback
    if catalog is not None:
        entry, why = resolve_symbol(catalog, function)
        if entry is None:
            return _no(refuse(200, stage, "unknown_function", why,
                              kernels=sorted({display_name(c) for c in catalog})))
    else:
        if src_path is None:
            return _no_source()
        cands = [e for e in (ast_entries or [])
                 if e["name"] == function or e["qualified_name"] == function
                 or e["mangled_guess"] == function]
        if len(cands) != 1:
            return _no(refuse(200, stage, "unknown_function",
                              f"kernel {function!r} does not match exactly one __global__ kernel "
                              "in the source (and the cubin symbol table is not readable to "
                              "disambiguate)" + unknown_names_words(listing_failed),
                              kernels=sorted(e["name"] for e in (ast_entries or []))))
        e0 = cands[0]
        if e0["is_template"]:
            return _no(codeless_refusal(200, stage, f"kernel {function!r} is a template — its concrete "
                                            "instantiations can only be resolved from the built "
                                            "cubin's symbol table, which is not readable here"))
        if not e0["extern_c"] and function != e0["mangled_guess"]:
            # A host-clang mangling guess is not authoritative for a C++ kernel's device symbol.
            return _no(codeless_refusal(200, stage, f"kernel {function!r} is a C++ kernel and the cubin's "
                                            "symbol table is not readable to resolve its exact "
                                            "symbol — pass the mangled symbol explicitly"))
        entry = {"symbol": e0["mangled_guess"] or e0["name"], "demangled": function,
                 "qualified_name": e0["qualified_name"], "template_args": None, "params": None}
    if (any(e["qualified_name"] == entry.get("qualified_name") for e in ast_entries or [])
            or ast_entry_by_symbol(ast_entries or [], entry["symbol"]) is not None):
        # The listing has this kernel despite a fatal diagnostic (by name, or by clang's mangling,
        # which keeps an abi tag and needs no c++filt), so an unnamed parameter is an overload's
        # or an abi tag's, as with a clean parse, and the parse is not to blame.
        listing_failed = None
    symbol = entry["symbol"]
    if entry["params"] is not None:
        param_types = list(entry["params"])
        param_names = [""] * len(param_types)
        ap = ast_params_for(ast_entries or [], entry["qualified_name"])
        if ap is not None and len(ap) == len(param_types):
            param_names = [p["name"] for p in ap]
    else:
        # extern "C", or a C++ symbol no c++filt read: the source AST is the only signature
        # authority. An Itanium symbol starts "_Z", a name C reserves, so no extern "C" kernel has it
        if src_path is None:
            return _no_source()
        src_name = entry.get("source_name") or entry["qualified_name"]
        if symbol.startswith("_Z"):
            # Only the source kernel clang mangles to this very symbol has its parameter types: a
            # name alone can match a different signature (a type that depends on __CUDA_ARCH__).
            src = ast_entry_by_symbol(ast_entries or [], symbol)
            if src is None:
                why = ("which this host cannot demangle (no c++filt on PATH)"
                       if entry["demangled"] == symbol else
                       f"whose demangled signature {entry['demangled']!r} could not be read")
                return _no(refuse(200, stage, "kernel_params_unknown",
                                  f"kernel {function!r} is the C++ symbol {symbol!r}, {why}, and "
                                  "no source kernel mangles to it"
                                  + (" — install binutils' c++filt"
                                     if entry["demangled"] == symbol else "")
                                  + unknown_names_words(listing_failed)))
            # names as the demangled path above gives them, so a plan's keys do not depend on
            # the host: by the kernel's qualified name when one source entry has it, else p0..
            # (an overload); c++filt writes an abi tag into the name, which no source entry has
            ap = src["params"]
            named = None if itanium_abi_tagged(symbol) else \
                ast_params_for(ast_entries or [], src["qualified_name"])
            if named is None or len(named) != len(ap):
                named = [{"name": ""}] * len(ap)
            ap = [dict(p, name=n["name"]) for p, n in zip(ap, named)]
        else:
            ap = ast_params_for(ast_entries or [], src_name)
        if ap is None:
            from .. import trace as trace_mod
            try:
                raw = trace_mod._kernel_params(src_path, src_name, incs, defines)
            except Exception as e:
                return _no((200, exc_payload(stage, e)))
            if raw is None:
                return _no(codeless_refusal(200, stage, f"kernel {function!r} parameters could not be "
                                                "parsed from the source"))
            ap = [{"name": n, "type": t, "canonical": t} for t, n in raw]
        param_types = [p.get("canonical") or p["type"] for p in ap]
        param_names = [p["name"] for p in ap]
    # A CUtensorMap parameter stays unbound here: the plan binds it next, or the verb refuses.
    args_spec, meta, why = abi.derive_args(param_types, param_names, nthreads=nthreads, dims=dims)
    if why is not None:
        return _no((200, _derive_refusal(param_types, param_names, why, stage)))
    # On the first row derive_args named p<i> only, which keeps a reply small. The key is absent
    # whenever the listing parsed, so a clean parse's rows, and what is stored or keyed from
    # them, stay as they were.
    first = next((i for i, n in enumerate(param_names) if not n), None)
    if listing_failed is not None and first is not None:
        meta[first][NAME_UNKNOWN] = listing_failed
    entry = dict(entry, read_only_params=_built_read_only_params(
        cfg, name, symbol, entry, param_types, src_path,
        cubin_data if catalog is not None else None, ast_deps, signature=signature))
    return entry, symbol, args_spec, meta, dims, None


# A path that names the host: rooted (/, \\\\, a drive, ~/ or file://) or climbing out (../). An
# include as written ('cutlass/cutlass.h'), Input/output, 3/4 or a URL's path is left as it is.
_ROOT = r"(?:file://|[A-Za-z]:[/\\]|~[/\\]|\.\.[/\\]|\\\\|/)"
_QUOTED_PATH = re.compile(r"(['\"])(%s(?:(?!\1).)*)\1" % _ROOT)   # "john's work/..." too
_BARE_PATH = re.compile(r"(?:(?<=-I)|(?<![\w.:/~\\]))%s[^\s'\"(),;]*" % _ROOT)


def _plain_cause(text, limit: int = 200) -> str:
    """A listing failure on one line, cut to ``limit`` characters, for a refusal to quote. Each path
    that names the host (_ROOT), quoted (spaces and all) or bare, is cut to its last component, so no
    directory of the host reaches a reply."""
    def last(path):
        return re.split(r"[/\\]", path.rstrip("/\\"))[-1]
    text = _QUOTED_PATH.sub(lambda m: m[1] + last(m[2]) + m[1], " ".join(str(text).split()))
    text = _BARE_PATH.sub(lambda m: last(m[0]), text)
    return text if len(text) <= limit else text[:limit - 3] + "..."


def _source_is_the_builds(cfg, name: str, src_path, deps=None) -> bool:
    """Is the source on disk the text the artifact's last build compiled?

    The build records the main file's sha256 only, so a parse that read any other
    file (`deps`, the parser's own CUDA shim aside), or an unknown closure, is False."""
    if not src_path or not isinstance(deps, list):
        return False
    from .. import items
    from ..cuda_shim import _shim_dir
    from ..catalog_heads import picker_row
    shim = os.path.realpath(_shim_dir()) + os.sep
    if any(not os.path.realpath(str(d)).startswith(shim) for d in deps):
        return False
    try:
        want = (picker_row(cfg.data_dir, name) or {}).get("source_sha256")
        if not isinstance(want, str) or not want:
            return False
        with open(src_path, "rb") as f:
            have = hashlib.sha256(f.read()).hexdigest()
    except (OSError, ValueError, TypeError, AttributeError, items.ItemError):    # a damaged head too
        return False
    return have == want


def _built_read_only_params(cfg, name: str, symbol: str, entry: dict,
                            param_types: list, src_path,
                            cubin_data: Optional[bytes],
                            ast_deps=None, *, signature=None) -> List[int]:
    """The built kernel's pointer-to-const params, sent as role input so l2_note counts only writes.

    Fail closed, [] (every buffer an output), unless the signature is the built cubin's own: a C++
    kernel's demangled symbol, or for extern "C" the project row for this symbol and cubin, else a
    single-file build whose recorded source hash is the source on disk."""
    from .. import abi
    if cubin_data is None or entry.get("import") is not None:
        return []
    types = entry.get("params")
    if types is None:
        if symbol.startswith("_Z"):
            return []  # mangled, yet no types: unparseable
        bound = signature
        if bound is not None and bound["name"] == name \
                and bound["symbol"] == symbol \
                and hashlib.sha256(cubin_data).hexdigest() \
                == bound["cubin_sha256"]:
            types = bound["params"]
        elif _source_is_the_builds(cfg, name, src_path, ast_deps):
            types = param_types
        else:
            return []
    if len(types) != len(param_types):
        return []
    return abi.read_only_params(types)


def _derive_refusal(param_types, param_names, why: str, stage: str) -> dict:
    """abi.derive_args' refusal as a reply; a by-value struct adds param_type_unmodeled, a fix."""
    from .. import abi
    out = {"ok": False, "stage": stage, "error": why,
           "params": [{"type": t, "name": n} for t, n in
                      zip(param_types, param_names)]}
    hint = abi.refusal_hint(param_types, param_names)
    if hint is not None:
        out.update(code="param_type_unmodeled", hint=hint)
    return out
