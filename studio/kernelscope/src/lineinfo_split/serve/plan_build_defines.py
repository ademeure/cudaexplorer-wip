"""The C++ defines a build takes from its kernels' plans, read before nvcc (docs/PLAN_DEFINES.md §7.3).

A build reads the ``[defines]`` of each main TOML plan of the artifact (``plans/<stem>.toml``). A named
plan (``@``) and a shape point (``+``) are runs of the build, never its compile, and a Python plan cannot
set defines. For the build of a project target, a kernel with no plan of its own inherits the target's
plan, as a run does (``plan_names._inherited_ref``), so the build reads that plan for it.

A kernel's in-file ``#plan`` block (docs/PLAN_DEFINES.md §3) gives its ``[defines]`` under the kernel's
plan file, name by name: the blocks are read from the posted text, or, with none, from the sidecars the
build in force left (serve/plan_infile_layer.py). A name only blocks gave has the source ``infile``. A
plan file's stem pairs with a block's kernel through the kernel's demangled base name. A kernel with a
block has a plan of its own, so no project plan is read for it.

The plans must agree on each name (``plan_defines.file_plan_defines``), and the request's whole set, else
the launch and build record's, goes on top name by name (``plan_defines.resolve_build_defines``). A plan
file that does not parse gives no defines and is named in ``unread``: its runs refuse at evaluation. A
block whose ``[defines]`` the contract refuses refuses the build, naming the block.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .. import plan_eval
from ..plan_defines import (FROM_INFILE, PLAN_DEFINES_CONFLICT, DefineLayer, PlanDefines, layer_sources,
                            read_plan_defines)
from ..plan_infile import kernel_display_name
from . import plan_infile_layer
from .plan_names import PLAN_NAME_SEP, SHAPE_SEP, _read_text, infile_path, plan_stem

_TOML = ".toml"


def _main_plan_stems(d: str, prefix: str = "", named: bool = False) -> List[str]:
    """The stems of the main TOML plans directly in ``d`` whose file name starts with ``prefix``; with
    ``named``, of the named plans (``<stem>@<name>.toml``) instead."""
    try:
        names = sorted(os.listdir(d))
    except OSError:
        return []
    return [n[len(prefix):-len(_TOML)] for n in names
            if n.startswith(prefix) and n.endswith(_TOML)
            and (PLAN_NAME_SEP in n) == named and SHAPE_SEP not in n]


#: at most this many plans are read for one build, each at most a posted plan's size (plan_files.MAX_SOURCE_BYTES)
_MAX_PLANS = 256


def _plan_defines_at(path: str, where: str, unread: list) -> Optional[PlanDefines]:
    """One TOML plan's two tables, read no further than a posted plan's size, or None (named in
    ``unread`` when the plan is too big or does not parse)."""
    from .plan_files import MAX_SOURCE_BYTES
    try:
        if os.path.getsize(path) > MAX_SOURCE_BYTES:
            unread.append({"plan": where, "why": f"it is over {MAX_SOURCE_BYTES} bytes, a posted plan's limit"})
            return None
    except OSError:
        return None
    text = _read_text(path)
    if text is None:
        return None
    try:
        return read_plan_defines(plan_eval.load_toml_state(text))
    except plan_eval.PlanError as e:
        unread.append({"plan": where, "why": str(e)})
        return None


def _layer(path: str, where: str, unread: list) -> Optional[DefineLayer]:
    defines = _plan_defines_at(path, where, unread)
    if defines is None or not (defines.cpp or defines.sass):
        return None
    return DefineLayer(where=where, cpp=defines.cpp, sass=defines.sass)


def _kernel_labels(cfg, owner: str) -> dict:
    """``{plan stem: the kernel's name as a person wrote it}`` for the last build's kernels: a plan file's
    stem is the kernel's symbol, sanitized and tagged, which no person recognises."""
    from ..entries import demangle
    from .run import artifact_function_names
    fns = artifact_function_names(cfg, owner)
    try:
        shown = demangle(fns) if fns else {}
    except Exception:                       # noqa: BLE001 - a label only: the stem still names the file
        shown = {}
    return {plan_stem(f): kernel_display_name(shown.get(f, f)) for f in fns}


def _project_layers(cfg, owner: str, own: set, unread: list, project_of=None, budget: int = 0,
                    pairs: Optional[list] = None) -> List[DefineLayer]:
    """The plans of the project target this artifact is the build of, for the kernels it has none of.
    ``project_of`` (the build's own ``{project, target}``) names the target of a first build, which the
    project index does not record yet. ``pairs`` receives each ``(stem, layer)``."""
    from .plan_names import _project_plan_dir
    from .project2_store import artifact_project_of
    prov = artifact_project_of(cfg, owner)
    if prov is None and isinstance(project_of, dict):
        prov = (str(project_of.get("project")), str(project_of.get("target")))
    if prov is None:
        return []
    pid, tid = prov
    d, err = _project_plan_dir(cfg, pid)
    if err is not None or d is None or not os.path.isdir(d):
        return []
    nested = os.path.join(d, tid)
    found = {}
    if not os.path.islink(nested):
        for stem in _main_plan_stems(nested):
            found.setdefault(stem, (os.path.join(nested, stem + _TOML), f"project plan {tid}/{stem}{_TOML}"))
        # a nested Python plan shadows a flat legacy file as a run's lookup does (plan_names._project_stem)
        for stem in _plan_py_stems(nested):
            found.setdefault(stem, None)
    for stem in _main_plan_stems(d, f"{tid}__"):
        found.setdefault(stem, (os.path.join(d, f"{tid}__{stem}{_TOML}"), f"project plan {tid}__{stem}{_TOML}"))
    layers = []
    wanted = [st for st in sorted(found) if st not in own and found[st] is not None]
    if len(wanted) > budget:
        unread.append({"plan": f"project plans of {tid}", "why": f"{len(wanted)} plans past the build's "
                                                              f"{_MAX_PLANS}-plan read; it reads {budget}"})
    for stem in wanted[:budget]:
        layer = _layer(found[stem][0], found[stem][1], unread)
        if layer is not None:
            layers.append(layer)
            if pairs is not None:
                pairs.append((stem, layer))
    return layers


def _plan_py_stems(d: str) -> List[str]:
    """Stems with a Python main plan: such a kernel has a plan of its own (with no defines)."""
    try:
        return [n[:-3] for n in os.listdir(d) if n.endswith(".py") and PLAN_NAME_SEP not in n
                and SHAPE_SEP not in n]
    except OSError:
        return []


def plan_define_layers(cfg, name: str, project_of=None, infile=None,
                       named: bool = False) -> Tuple[List[DefineLayer], list]:
    """``(layers, unread)``: the defines of every main plan a build of ``name`` compiles for, and the
    plans that could not be read, as ``{plan, why}``. A plan left from a kernel the source no longer
    defines still counts until it is deleted: telling a plan's kernel from the source text alone drops the
    plans of template, namespaced and header kernels (review round 2), and a conflict names the plan.
    ``infile`` is the build's ``#plan`` blocks by kernel name (plan_infile_layer.scan_texts); None reads
    the sidecars the build in force left. Only a layer's ``cpp`` reaches nvcc; its ``sass`` serves the
    check that no C++ reads a SASS define, for which ``named`` adds the artifact's named plans'
    ``[sass_defines]`` (never their C++ defines, which a run checks against the build)."""
    from .plan_names import plan_owner
    owner = plan_owner(cfg, name)
    d = os.path.join(cfg.workdir, owner, "plans")
    linked = os.path.islink(d)
    stems = [] if linked else _main_plan_stems(d)
    own = set(stems) | set([] if linked else _plan_py_stems(d))
    found: dict = {}

    def labels() -> dict:
        # a demangle of the last build's kernels, run only for a build whose plans give defines
        if "labels" not in found:
            found["labels"] = _kernel_labels(cfg, owner)
        return found["labels"]

    def bases() -> dict:
        # {built symbol's plan stem: its source name}, as a block names a kernel (asked only with blocks)
        if "bases" not in found:
            from .run import artifact_function_names
            found["bases"] = {plan_stem(s): b for s, b in plan_infile_layer.kernel_base_names(
                artifact_function_names(cfg, owner)).items()}
        return found["bases"]
    unread: list = []
    layers: List[DefineLayer] = []
    if len(stems) > _MAX_PLANS:
        unread.append({"plan": "plans/", "why": f"{len(stems)} plans; a build reads the first {_MAX_PLANS}"})
    explicit = []
    for stem in stems[:_MAX_PLANS]:
        path = f"plans/{stem}{_TOML}"
        layer = _layer(os.path.join(d, stem + _TOML), path, unread)
        if layer is not None:
            label = labels().get(stem) if layer.cpp else None
            layers.append(DefineLayer(where=f"the plan of {label} ({path})" if label else path, cpp=layer.cpp,
                                      sass=layer.sass))
            explicit.append((stem, layer))
    budget = max(0, _MAX_PLANS - len(stems[:_MAX_PLANS]))
    named_stems = [] if linked or not named else _main_plan_stems(d, named=True)
    for stem in named_stems[:budget]:
        layer = _layer(os.path.join(d, stem + _TOML), f"plans/{stem}{_TOML}", unread)
        if layer is not None and layer.sass:
            layers.append(DefineLayer(where=layer.where, cpp={}, sass=layer.sass))
    layers += _project_layers(cfg, owner, own, unread, project_of,
                              budget=max(0, budget - len(named_stems[:budget])), pairs=explicit)
    # a kernel's block sits under the plan file its run uses, the artifact's or the inherited project's
    blocks = _infile_blocks(cfg, owner, d, infile, linked)
    if blocks:
        layers += _infile_layers(blocks, _instance_plans(explicit, bases(), labels()))
    return layers, unread


def _instance_plans(explicit: list, bases: dict, labels: dict) -> dict:
    """``{kernel source name: [(where, cpp) per built instance]}``: the defines each instance's own plan
    file gives (``cpp`` empty for an instance with none). An instance's plan is the file of its symbol,
    else the file of its source name, as a run's lookup finds it. With no built symbols known yet (a
    first build), each plan file stands for one instance."""
    by_stem = {stem: layer for stem, layer in explicit}
    out: dict = {}
    instances = dict(bases) or {stem: stem for stem in by_stem}
    for stem, base in sorted(instances.items()):
        layer = by_stem.get(stem) or by_stem.get(plan_stem(base))
        own = stem if stem in by_stem else plan_stem(base)
        label = labels.get(stem, stem)
        where = f"the plan of {label} (plans/{own}{_TOML})" if layer is not None else label
        out.setdefault(base, []).append((where, layer.cpp if layer is not None else {}))
    return out


def _infile_blocks(cfg, owner: str, d: str, infile, linked: bool) -> dict:
    """``{kernel base name: in-file layer}``: the build's blocks, else the sidecars the build in force
    wrote."""
    if infile is not None:
        return infile
    if linked or not os.path.isfile(infile_path(d)):
        return {}
    from .run import artifact_function_names
    fns = artifact_function_names(cfg, owner)
    out = {}
    for symbol, base in plan_infile_layer.kernel_base_names(fns).items():
        for stem in plan_infile_layer.sidecar_stems(symbol, base):
            layer = plan_infile_layer.read_layer(d, stem)
            if layer is not None:
                out.setdefault(base, layer)
                break
    return out


def _infile_layers(blocks: dict, instances: dict) -> List[DefineLayer]:
    """One layer per kernel with a block: the block's ``[defines]`` that not every instance's plan file
    sets (``instances``, from :func:`_instance_plans`); a plan file wins over the block. A C++ define is
    file-wide, so one instance's plan that overrides a block define with another value while another
    instance takes the block's raises PlanError ``plan_defines_conflict`` naming both. A block whose
    ``[defines]`` are refused raises PlanError naming it."""
    layers = []
    for kernel, block in sorted(blocks.items(), key=lambda kv: (kv[1]["file"], kv[1]["open_line"], kv[0])):
        where = plan_eval.infile_where(block)
        try:
            read = plan_eval.read_stack(block, left_out_max=0)
            defines = read_plan_defines(read.state)
        except plan_eval.PlanError as e:
            raise plan_eval.PlanError(e.stage, f"{where}: {e}", code=e.code) from None
        plans = instances.get(kernel) or []
        kept: Dict[str, dict] = {}              # {where: {name: value}}: a define a block above gave names it
        for name, value in defines.cpp.items():
            above = read.inherited.get(("defines", name))
            given = where if above is None else f"{plan_eval.infile_where(above)}, which {where} sits on"
            setting = [(w, c[name]) for w, c in plans if name in c]
            if plans and len(setting) == len(plans):
                continue                # every instance's plan sets it: the block's value is never used
            for other, v in setting:
                if v != value:
                    taker = next(w for w, c in plans if name not in c)
                    raise plan_eval.PlanError(
                        "contract",
                        f"{name} is {v!r} in {other} and {value!r} in {given}, which {taker} takes, but a "
                        "C++ define has one value for the whole file, because nvcc compiles the file once. "
                        f"Give {name} one value in every instance's plan, or none", code=PLAN_DEFINES_CONFLICT)
            kept.setdefault(given, {})[name] = value
        layers += [DefineLayer(where=given, cpp=cpp, source=FROM_INFILE) for given, cpp in kept.items()]
        if defines.sass:
            # its [sass_defines] are the SASS defines of the kernels it governs (the C++-read check)
            layers.append(DefineLayer(where=where, cpp={}, source=FROM_INFILE, sass=defines.sass))
    return layers


def resolve_defines(cfg, name: str, requested, record_tokens: Optional[list], project_of=None,
                    plans: bool = True, infile=None, texts: Optional[dict] = None):
    """``(BuildDefines, unread, refusal)``: a build's define set, as recompile and the preprocessed views
    resolve it. The request's ``defines`` (checked by ``validate_defines``) win whole, else the launch and
    build record's tokens, else none, exactly as before plans had defines; the kernels' plan defines go
    under that set name by name (``plans=False``: none, in-file blocks included, for a put-back of a
    frozen state). ``infile``: as :func:`plan_define_layers` takes it. ``texts`` (``{path: text}`` of the
    posted source) also refuses a ``[sass_defines]`` name, of a plan file, a named plan or a block, that
    C++ reads (:func:`sass_read_as_cpp`), in the same pass. A refusal is a ``(code, payload)`` reply."""
    from ..clang_setup import validate_defines
    from ..plan_defines import (FROM_DEFAULT, FROM_RECORD, FROM_REQUEST, file_plan_defines,
                                resolve_build_defines, token_pairs)
    if requested is not None:
        top, why = validate_defines(requested)
        if why is not None:
            return None, [], (400, {"ok": False, "stage": "request", "error": why})
        top_from = FROM_REQUEST
    else:
        top = record_tokens
        # a stored explicit empty set is still the record's
        top_from = FROM_RECORD if top is not None else FROM_DEFAULT
    try:
        # a block's refused [defines] raise in the layers: a refusal by name, as a plan file's
        layers, unread = (plan_define_layers(cfg, name, project_of, infile, named=bool(texts))
                          if plans else ([], []))
        settled = set(token_pairs(top))
        resolved = resolve_build_defines(top, top_from, file_plan_defines(layers, settled),
                                         layer_sources(layers))
    except plan_eval.PlanError as e:
        return None, [], (409, {"ok": False, "stage": "plan", "code": e.code, "error": str(e)})
    refusal = sass_read_as_cpp(layers, texts) if texts else None
    if refusal is not None:
        return None, unread, refusal
    return resolved, unread, None


def latest_layers(cfg, name: str, tokens) -> Optional[dict]:
    """The latest build's ``define_sources`` when ``tokens`` are exactly its defines, else None: a rebuild
    of a state, a propose_version edit or a reference twin resends a set as a request, and the names a
    plan or a #plan block gave (``plan`` and ``infile``) keep their layer only while that set is the one
    the layers describe."""
    from .import_ops import index_row
    recipe = (index_row(cfg.data_dir, name) or {}).get("build_request") or {}
    if recipe.get("define_sources") and list(recipe.get("defines") or []) == list(tokens or []):
        return dict(recipe["define_sources"])
    return None


SASS_DEFINE_USED_IN_CPP = "sass_define_used_in_cpp"


def _first_reads(text: str, names) -> dict:
    """``{name: (line, in_condition)}``: where C++ in ``text`` first reads each of ``names``, and whether that is a condition
    in one of its ``__sass__`` blocks."""
    from ..inline_sass.conditionals import conditions_reading
    from ..inline_sass.rewrite import rewrite_source
    from ..plan_infile import identifier_lines
    found = {nm: (lines[0], False) for nm, lines in identifier_lines(text, names).items()}
    if "__sass__" in text:
        try:
            blocks = rewrite_source(text.encode()).manifest.blocks
        except Exception:                   # noqa: BLE001 - the build's own rewrite then refuses the text
            blocks = ()
        for nm, line in conditions_reading(blocks, names).items():
            found[nm] = min((line, True), found.get(nm, (line, True)))
    return found


def sass_read_as_cpp(layers: List[DefineLayer], texts: dict) -> Optional[tuple]:
    """A 400 refusal when a plan's ``[sass_defines]`` name stands as a bare identifier in the C++ of the
    posted source (``texts``: ``{path: text}``), else None. nvcc never sees a SASS define, so C++ that reads
    it would compile without it, and a bare name in inline SASS is never substituted."""
    names: dict = {}
    for layer in layers:
        for nm in layer.sass:
            names.setdefault(nm, layer.where)
    if not names:
        return None
    hits = [(path, nm, *read) for path, text in sorted(texts.items())
            for nm, read in sorted(_first_reads(text, names).items())]
    if not hits:
        return None
    path, nm, line, in_condition = hits[0]
    if in_condition:
        why = (f"the condition at {path} line {line} names it, and the preprocessor never sees a SASS define. Put it under "
               "[defines]")
    else:
        why = (f"{path} line {line} reads it bare: nvcc never sees a SASS define, and inline SASS reads one only as #{nm}. "
               f"Put it under [defines] if C++ reads it, or write #{nm} in the __sass__ row")
    return 400, {"ok": False, "stage": "plan", "code": SASS_DEFINE_USED_IN_CPP,
                 "error": f"{nm} is a [sass_defines] name ({names[nm]}), but {why}"}


def _source_names(symbols: list) -> dict:
    """``{symbol: the kernel's name in the source}``, as a run names a kernel (run/kernel_source.py)."""
    from ..entries import demangle
    from .run.kernel_source import source_base_name
    try:
        shown = demangle(symbols) if symbols else {}
    except Exception:                       # noqa: BLE001 - the symbol itself still names its plan
        shown = {}
    return {sym: source_base_name(shown.get(sym, sym)) for sym in symbols}


def symbols_of(function: str, symbols) -> list:
    """The symbols among ``symbols`` that a run of ``function`` (a symbol or a kernel's source name) may
    launch: the symbol itself, or every symbol whose source name it is (``ns::k`` and ``k<4>`` for ``k``)."""
    symbols = list(symbols)
    sources = _source_names(symbols)
    return [sym for sym in symbols if sym == function or sources[sym] == function]


def _block_sass(loc: Optional[dict]) -> dict:
    """The ``[sass_defines]`` of the in-file ``#plan`` block under a located plan (``loc["infile"]``), or
    ``{}``; a block that does not read refuses at its run."""
    layer = (loc or {}).get("infile")
    if not layer:
        return {}
    try:
        return read_plan_defines(plan_eval.load_infile_state(layer)).sass
    except plan_eval.PlanError:
        return {}


def build_cpp_values(cfg, name: str) -> dict:
    """``{NAME: value}`` of the C++ defines the build in force compiled with, which ``#NAME`` rows read too."""
    from ..plan_defines import token_pairs
    from .buildmemo import recorded_build
    return token_pairs(recorded_build(cfg.data_dir, name).get("defines"))


def kernel_sass_values(cfg, name: str, symbols) -> Tuple[dict, dict]:
    """``(values, planned)`` for each kernel's ``#NAME`` rows (docs/PLAN_DEFINES.md §4). ``values`` is
    ``{symbol: {NAME: value}}``, the kernel's main plan's ``[sass_defines]`` over the build's C++ defines
    (a C++ value that is not a number is kept, so ``#NAME`` refuses naming it); ``planned`` is
    ``{symbol: the names its plan's [sass_defines] gave}``, the ones a run's plan is held to. A kernel's
    plan is the one a run of it by its source name launches with (``plan_lookup.locate``, called once, in
    the run's precedence: the artifact's plan under the symbol, then under the source name, then the
    project target's plan it inherits), read as a build reads a plan, at most ``_MAX_PLANS`` of them,
    with the kernel's in-file ``#plan`` block under it, the plan file winning name by name."""
    from .plan_lookup import locate
    symbols = list(symbols or [])
    cpp = build_cpp_values(cfg, name)
    sources = _source_names(symbols)
    values: dict = {}
    planned: dict = {}
    unread: list = []
    for sym in symbols[:_MAX_PLANS]:
        # one lookup, as a run of the kernel by its source name makes it, in the run's own precedence
        loc, _why = locate(cfg, name, sources[sym], None, symbols)
        got = (_plan_defines_at(loc["path"], loc["path"], unread)
               if loc is not None and loc.get("fmt") == "toml" else None)
        # the kernel's #plan block sits under the plan file, which wins name by name
        sass = {**_block_sass(loc), **(got.sass if got is not None else {})}  # one that does not read
        if cpp or sass:                                                      # refuses at its run
            values[sym] = {**cpp, **sass}
            planned[sym] = sorted(sass)
    return values, planned


@dataclass(frozen=True)
class Launching:
    """The cubin a run will launch, for the SASS values its plan is held to (:func:`bound_sass_values`):
    ``bound``, the values of a cubin not in the history yet (a pending apply's), else ``patch_id``, a patch
    of the history (0 for the base, a phase-A build or a saved state's frozen cubin, which bound nothing),
    else the patch in force."""
    patch_id: Optional[int] = None
    bound: Optional[dict] = None


def _ancestry(patches: dict, pid: int) -> List[int]:
    """``pid`` and the patches it was made on, newest first, ending before the base."""
    out: List[int] = []
    while isinstance(pid, int) and pid > 0 and pid not in out:
        out.append(pid)
        pid = ((patches.get(str(pid)) or {}).get("based_on"))
    return out


def bound_sass_values(cfg, name: str, launching: Optional[Launching] = None) -> dict:
    """``{symbol: {NAME: value}}`` that the inline SASS of the cubin ``launching`` names bound from
    ``[sass_defines]``: the newest inline SASS patch of its ancestry, read from that patch's own history
    entry (``sass_defines``); ``{}`` when no inline SASS patch is in it."""
    if launching is not None and launching.bound is not None:
        return dict(launching.bound)
    from ..patch_stack import _load_patches
    return bound_by(newest_inline_sass(_load_patches(cfg.workdir, name),
                                       launching.patch_id if launching is not None else None))


def newest_inline_sass(pj: dict, patch_id: Optional[int] = None) -> Optional[dict]:
    """The history entry of the newest inline SASS patch in the ancestry of the patch ``patch_id`` (None: the
    patch in force; 0: the base, which has none), read from the loaded history ``pj``; None when there is none."""
    patches = pj.get("patches") or {}
    chain = (_ancestry(patches, patch_id) if patch_id is not None else list(reversed(pj.get("stack") or [])))
    for pid in chain:
        rec = patches.get(str(pid)) or {}
        if rec.get("kind") == "inline-sass":
            return rec
    return None


def bound_by(rec: Optional[dict]) -> dict:
    """``{symbol: {NAME: value}}`` an inline SASS history entry's bind read from ``[sass_defines]``."""
    bound = (rec or {}).get("sass_defines")
    return dict(bound) if isinstance(bound, dict) else {}


def sass_bound_mismatch(cfg, name: str, function: str, plan_sass: dict,
                        launching: Optional[Launching] = None) -> Optional[str]:
    """Why a run of ``function`` under a plan whose ``[sass_defines]`` are ``plan_sass`` would launch
    ``#NAME`` rows bound to other values, or None. ``function`` is a symbol or a kernel's source name;
    ``launching`` names the cubin the run launches (:class:`Launching`; None: the patch in force)."""
    return bound_mismatch(function, plan_sass, bound_sass_values(cfg, name, launching))


def bound_mismatch(function: str, plan_sass: dict, bound: dict) -> Optional[str]:
    """:func:`sass_bound_mismatch` against the values ``bound`` (``{symbol: {NAME: value}}``) a cubin's inline
    SASS bound."""
    if not bound:
        return None
    for sym in sorted(symbols_of(function, bound)):
        values = bound[sym] if isinstance(bound[sym], dict) else {}
        for nm, want in sorted(values.items()):
            if nm not in plan_sass:
                return (f"this plan sets no {nm}, but the kernel's inline SASS was bound with {nm} = {want!r}: "
                        "#NAME rows take their values when the patch is applied")
            if plan_sass[nm] != want:
                return (f"this plan sets {nm} = {plan_sass[nm]!r}, but the kernel's inline SASS was bound with "
                        f"{nm} = {want!r}: #NAME rows take their values when the patch is applied")
    return None
