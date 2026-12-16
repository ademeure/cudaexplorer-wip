"""A kernel's in-file plan layer in the serve: read from the posted source, kept in one sidecar beside
the kernel's plan files, and read back by every plan reader (docs/PLAN_DEFINES.md §3 and §7.1).

A build reads the ``#plan`` blocks of the files it compiles (:func:`posted_texts`, :func:`scan_texts`):
its main source and the files that source includes with quoted includes, never another translation
unit. A block that does not parse, a block or a build's blocks past a posted plan's size, and one kernel
name that two places give different blocks refuse before nvcc. A build that is persisted puts
``plans/infile_plans.json`` in place before it commits (:func:`swap_sidecar`): one it cannot write
refuses the build with nothing changed, and a build that then does not commit puts the old one back
(:func:`restore_sidecar`). The sidecar holds each block once and maps every stem a plan lookup tries to
its block, so the plan follows the cubin in force, never an unbuilt edit. Its name ends in neither
``.toml`` nor ``.py``, so the scans that glob a person's plans never read it as one.

A layer is the dict ``{file, open_line, close_line, body_line, text, stack_sha256}``
(plan_infile.new_layer): ``file`` is the posted file's path in the tree (``<name>.cu`` for one posted
source), and the lines are the person's own (1-based). A block that sits on the block before it in its
file also has ``parent``, that block's layer, shared and never copied, so a build's layers, its sidecar
and its pending marker grow with its blocks, not with its blocks times their stacks. A build reads at most
``MAX_BLOCKS`` blocks, and the blocks its kernels' plans are built from hold at most a posted plan's size
together. A sidecar written before blocks stacked (schema ``@1``) kept each block alone; a reader tells, from
the build's recorded source, whether stacking changes a kernel's plan (:func:`_pre_stack_layer`).
A phase-A run reads the blocks of the build it runs, carried in the pending marker
(:func:`pending_layers`), never the committed sidecar.
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import os
import posixpath
import re
import threading
from rsi_core import forksafe
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

from .. import plan_eval
from ..plan_infile import (CLUSTER_DIMS, PLAN_MARK, STACKING_WORDS, InfilePlanError, Lexed, block_chain,
                           block_layer, doubled_cluster_dims, kernel_base_name, merge_plan_states, new_layer,
                           scan_file, scan_plan_blocks)
from .plan_names import MAX_SOURCE_BYTES, _read_text, infile_path, plan_stem

INFILE_SCHEMA = "lineinfo-split/infile-plans@2"
#: the schema of a sidecar written before blocks stacked, whose layers lack the blocks under them
_PRE_STACK_SCHEMA = "lineinfo-split/infile-plans@1"
#: a refusal code for the blocks a build's plans are built from, over a posted plan's size together
INFILE_PLAN_TOO_BIG = "infile_plan_too_big"
#: a refusal code for a build whose plans are built from more than MAX_BLOCKS blocks
INFILE_PLAN_TOO_MANY = "infile_plan_too_many"
MAX_BLOCKS = 256
#: the most governed kernels a persist evaluates; the rest are evaluated on first use, as a stale plan is
MAX_EVALUATED = 64
_LAYER_KEYS = ("file", "open_line", "close_line", "body_line", "text")

Reply = Tuple[int, dict]


@dataclass(frozen=True)
class InfileScan:
    """A build's blocks: ``blocks`` by kernel name as written, and ``warnings``, one line each, for the
    comments that start with ``#plan`` but are no block."""
    blocks: Dict[str, dict]
    warnings: List[str]


def _refusal(code: str, file: str, line: int, words: str) -> Reply:
    return 400, {"ok": False, "stage": "request", "code": code, "error": f"{file} line {line}: {words}",
                 "file": file, "line": line,
                 "hint": "fix the #plan comment at that line; the comment is the plan of the kernels "
                         "defined below it"}


_QUOTED_INCLUDE = re.compile(r'(?m)^[ \t]*#[ \t]*include[ \t]*"([^"\n]+)"')


def posted_texts(body: dict, name: str, mark: str = PLAN_MARK) -> Dict[str, str]:
    """``{path: text}`` of the files a recompile request compiles that can hold its blocks: one posted
    source (saved as ``<name>.cu``), or a files tree's main source and the files it includes, followed
    through quoted ``#include``s resolved as the compiler does (the including file's directory, then the
    request's ``include_dirs``) inside the posted tree. An angle-bracket include, one that resolves to
    no posted file, and a file nothing includes are not scanned, whatever their extension. {} when no
    posted file of a tree holds ``mark`` (``#plan``) at all, the common case."""
    files = body.get("files")
    if not isinstance(files, dict):
        return {name + ".cu": body["source"]} if isinstance(body.get("source"), str) else {}
    texts = {p: t for p, t in files.items() if isinstance(p, str) and isinstance(t, str)}
    if not any(mark in t for t in texts.values()):
        return {}
    main = body.get("main")
    if main is None:            # the sole .cu, as the staging infers it
        cus = [r for r in texts if r.lower().endswith(".cu")]
        main = cus[0] if len(cus) == 1 else None
    # a main or include_dirs of the wrong shape is refused by the staging, which runs after this scan
    given = body.get("include_dirs")
    dirs = [d for d in given if isinstance(d, str)] if isinstance(given, list) else []
    out: Dict[str, str] = {}
    todo = [main] if isinstance(main, str) and main in texts else []
    while todo:
        rel = todo.pop()
        if rel in out:
            continue
        out[rel] = texts[rel]
        if "include" not in texts[rel]:
            continue
        code = Lexed(texts[rel], keep_literals=True).code      # an include in a comment is none
        for m in _QUOTED_INCLUDE.finditer(code):
            for base in [posixpath.dirname(rel), *dirs]:
                cand = posixpath.normpath(posixpath.join(base, m.group(1)))
                if cand in texts and not cand.startswith("../"):
                    todo.append(cand)
                    break
    return out


def _where(rel: str, layer: Optional[dict], line: int) -> str:
    return (f"{rel} line {line} under the #plan block at line {layer['open_line']}" if layer is not None
            else f"{rel} line {line} under no #plan block")


def scan_texts(texts: Dict[str, str]) -> Tuple[InfileScan, Optional[Reply]]:
    """The blocks of the files a build compiles (:func:`posted_texts`) -> ``(InfileScan, refusal)``. Only the
    blocks some kernel's plan is built from count: each kernel's block and the blocks it sits on. One of
    them that does not parse refuses 400 ``infile_plan_syntax`` at its own line; more than ``MAX_BLOCKS`` of
    them refuse ``infile_plan_too_many``, and more than a posted plan's size together ``infile_plan_too_big``,
    each block counted once; one kernel name defined in two files under different blocks (or a block and
    none) refuses ``infile_plan_ambiguous``, naming both places. A block no kernel's plan is built from (a
    sketch above an empty block, or below the last kernel) is never read."""
    planned = {rel for rel, text in texts.items() if "#plan" in text}
    if not planned:
        return InfileScan({}, []), None             # the common case: no block, no scan
    seen: Dict[str, Tuple[str, int, Optional[dict]]] = {}
    warnings: List[str] = []
    counted: Dict[Tuple[str, int], dict] = {}       # each block counted, by (file, open_line), in order
    total = 0
    for rel, text in sorted(texts.items()):
        try:
            scan = scan_file(text)
        except InfilePlanError as e:
            return InfileScan({}, []), _refusal(e.code, rel, e.line, e.words)
        warnings += [f"{rel} line {line}: {words}" for line, words in scan.warnings]
        made: Dict[int, dict] = {}                  # this file's layers, one per block
        for kernel, (line, block) in scan.kernels.items():
            layer = block_layer(rel, block, made) if block is not None else None
            for b in block_chain(layer):            # the stack, each block counted once per build
                if (rel, b["open_line"]) in counted:
                    continue
                counted[rel, b["open_line"]] = b
                total += len(b["text"].encode("utf-8"))
                if len(counted) > MAX_BLOCKS:
                    return InfileScan({}, []), _refusal(
                        INFILE_PLAN_TOO_MANY, rel, b["open_line"],
                        f"the build's kernels' plans are built from more than {MAX_BLOCKS} #plan blocks")
                if total > MAX_SOURCE_BYTES:
                    return InfileScan({}, []), _refusal(
                        INFILE_PLAN_TOO_BIG, rel, b["open_line"],
                        f"the #plan blocks the build's kernels' plans are built from hold more than "
                        f"{MAX_SOURCE_BYTES} bytes together, a posted plan's limit (a block counts once, "
                        "however many blocks sit on it)")
            if kernel not in seen:
                seen[kernel] = (rel, line, layer)
                continue
            rel0, line0, layer0 = seen[kernel]
            if layer0 is not layer:
                return InfileScan({}, []), _refusal(
                    "infile_plan_ambiguous", rel, line,
                    f"kernel {kernel} is defined at {_where(rel0, layer0, line0)} and at "
                    f"{_where(rel, layer, line)}, and a kernel's plan is found by its name: give the two "
                    "kernels different names, or give them one block")
    # each block's TOML once, only once the sizes are known to be in bounds
    for (rel, _open_line), b in counted.items():
        try:
            plan_eval.block_state(b)
        except plan_eval.PlanError as e:
            return InfileScan({}, []), _refusal(e.code, rel, e.line, e.words)
    return InfileScan({k: layer for k, (_r, _l, layer) in seen.items() if layer is not None}, warnings), None


def kernel_base_names(symbols: Iterable[str]) -> Dict[str, str]:
    """``{symbol: the kernel's name as its source writes it}`` (plan_infile.kernel_base_name of its
    demangled spelling); an ``extern "C"`` symbol is its own name."""
    from ..entries import demangle
    syms = [s for s in symbols if isinstance(s, str)]
    try:
        shown = demangle(syms) if syms else {}
    except Exception:                       # noqa: BLE001 - c++filt missing: the symbol is the only name
        shown = {}
    return {s: kernel_base_name(shown.get(s, s)) for s in syms}


def sidecar_stems(symbol: str, base: str) -> List[str]:
    """The stems a plan lookup may find a kernel's plan under (plan_lookup._spellings): the symbol's,
    then the source name's."""
    stems = [plan_stem(symbol)]
    if plan_stem(base) not in stems:
        stems.append(plan_stem(base))
    return stems


def pack_layers(layers: Dict[str, dict]) -> dict:
    """``{"blocks": [...], "kernels": {key: index}}``: each block of the layers ``layers`` (by any key) once,
    as ``{file, open_line, close_line, body_line, text, sha256}`` with ``parent``, the index of the block it
    sits on, always a lower one. The sidecar's form, and the pending marker's (:func:`unpack_layers`)."""
    blocks: List[dict] = []
    index: Dict[Tuple[str, int], int] = {}

    def index_of(layer: dict) -> int:
        todo, b = [], layer                         # the layer and the ones under it not indexed yet
        while b is not None and (b["file"], b["open_line"]) not in index:
            todo.append(b)
            b = b.get("parent")
        for b in reversed(todo):
            index[b["file"], b["open_line"]] = len(blocks)
            row = dict({k: b[k] for k in _LAYER_KEYS}, sha256=hashlib.sha256(b["text"].encode("utf-8")).hexdigest())
            if b.get("parent") is not None:
                row["parent"] = index[b["parent"]["file"], b["parent"]["open_line"]]
            blocks.append(row)
        return index[layer["file"], layer["open_line"]]
    kernels = {key: index_of(layer) for key, layer in layers.items()}
    return {"blocks": blocks, "kernels": kernels}


def unpack_layers(doc) -> Dict[str, dict]:
    """The layers :func:`pack_layers` packed, by key, sharing the layers they sit on; a key whose block, or a
    block under it, is not whole is left out."""
    if not isinstance(doc, dict) or not isinstance(doc.get("blocks"), list) \
            or not isinstance(doc.get("kernels"), dict):
        return {}
    made: dict = {}
    out = {key: _layer_at(doc, idx, made) for key, idx in doc["kernels"].items()}
    return {key: layer for key, layer in out.items() if layer is not None}


def marker_layers(packed, kernel_dir: str) -> Dict[str, dict]:
    """The layers a pending marker's ``infile_plans`` carries, by kernel name: :func:`pack_layers`' form, or the
    form a marker written before blocks stacked kept, ``{kernel: layer}`` with each block alone, read as a sidecar
    of that time is (:func:`_pre_stack_layer`, with the build's source in ``kernel_dir``), never as no blocks."""
    if not isinstance(packed, dict) or isinstance(packed.get("blocks"), list) and isinstance(packed.get("kernels"), dict):
        return unpack_layers(packed)            # an old marker's value is a layer, never a list
    old = [(kernel, layer) for kernel, layer in packed.items() if isinstance(layer, dict)
           and isinstance(layer.get("text"), str)]
    doc = {"schema": _PRE_STACK_SCHEMA, "kernels": {kernel: i for i, (kernel, _l) in enumerate(old)},
           "blocks": [dict({k: layer.get(k) for k in _LAYER_KEYS},
                           sha256=hashlib.sha256(layer["text"].encode("utf-8")).hexdigest()) for _k, layer in old]}
    out = {kernel: _pre_stack_layer(doc, i, kernel_dir) for kernel, i in doc["kernels"].items()}
    return {kernel: layer for kernel, layer in out.items() if layer is not None}


def _sidecar_doc(symbols: Iterable[str], blocks: Dict[str, dict]) -> Tuple[Optional[dict], List[str]]:
    """``(document, governed symbols)``: :func:`pack_layers` of every stem of a governed kernel, each block
    once. No document when no built kernel has a block."""
    if not blocks:
        return None, []                 # the common build: no block, no demangle
    by_stem: Dict[str, dict] = {}
    governed: List[str] = []
    for symbol, base in sorted(kernel_base_names(symbols).items()):
        layer = blocks.get(base)
        if layer is None:
            continue
        governed.append(symbol)
        for stem in sidecar_stems(symbol, base):
            by_stem.setdefault(stem, layer)
    if not governed:
        return None, []
    return dict(pack_layers(by_stem), schema=INFILE_SCHEMA), governed


@dataclass(frozen=True)
class SidecarSwap:
    """A build's sidecar, put in place before the build commits: ``previous`` is the old sidecar's bytes
    (None: there was none), for :func:`restore_sidecar`, and ``changed`` the built symbols whose layer
    changed, a block removed or emptied included."""
    final: str
    previous: Optional[bytes]
    changed: List[str]


def swap_sidecar(workdir: str, name: str, symbols: Iterable[str],
                 blocks: Dict[str, dict]) -> Optional[SidecarSwap]:
    """Put the build's sidecar in place (or remove the old one), or None when the one in place is
    already it. Raises OSError when it cannot, with nothing changed and no staged file left: the
    build is then refused before it commits."""
    from .validate import _artifact_subdir
    symbols = list(symbols)
    doc, _governed = _sidecar_doc(symbols, blocks)
    d, err = _artifact_subdir(workdir, name, "plans", create=doc is not None)
    if err is not None:
        if doc is None:
            return None                 # no blocks, and no plans directory to clear
        raise OSError(err)
    if d is None or not os.path.isdir(d):
        return None
    final = infile_path(d)
    text = _read_text(final)
    old = _parse_doc(text)
    if doc is None and text is None:
        return None
    if doc is not None and old == doc:
        return None                     # a memo hit or a rebuild of the same blocks: no write
    changed = _changed_symbols(old, doc, symbols)
    previous = text.encode("utf-8") if text is not None else None
    if doc is None:
        os.unlink(final)
    else:
        _write_in_place(final, (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    return SidecarSwap(final=final, previous=previous, changed=changed)


def restore_sidecar(swap: Optional[SidecarSwap]) -> None:
    """Put back the sidecar a build replaced, when the build did not commit after all: the cubin in
    force keeps its layer. Best effort; a sidecar that cannot be put back makes the plans stale, never
    fresh against the wrong block."""
    if swap is None:
        return
    with contextlib.suppress(OSError):
        if swap.previous is None:
            os.unlink(swap.final)
        else:
            _write_in_place(swap.final, swap.previous)


def _write_in_place(final: str, data: bytes) -> None:
    """Write ``data`` over ``final`` whole (rsi_core.io: a reader sees the old file or the new one, the
    temp file never outlives a failure, and a symlink at ``final`` is replaced, never followed)."""
    from rsi_core import io as _rio
    _rio.atomic_write_bytes(final, data)


def _changed_symbols(old: Optional[dict], new: Optional[dict], symbols: List[str]) -> List[str]:
    from .plan_names import plan_stem
    if not (old or new):
        return []
    made_old: dict = {}
    made_new: dict = {}
    return [s for s in symbols
            if _layer_key(_layer_of(old, plan_stem(s), made_old)) != _layer_key(_layer_of(new, plan_stem(s), made_new))]


def _layer_key(layer: Optional[dict]) -> Optional[tuple]:
    """What makes a kernel's layer another one: its block's place and its stack's texts (stack_sha256), and
    whether a pre-stacking sidecar's verified source holds a stack under it (``pre_stack``)."""
    if layer is None:
        return None
    return (layer["file"], layer["open_line"], layer["close_line"], layer["body_line"], layer["stack_sha256"],
            "pre_stack" in layer)


@dataclass(frozen=True)
class Evaluated:
    """What a build's evaluation of its changed plans did: ``failed`` as ``{function, stage, error}``,
    and ``deferred``, how many past ``MAX_EVALUATED`` wait for their first use."""
    failed: List[dict]
    deferred: int


def run_subject(cfg, name: str, symbol: str) -> Optional[dict]:
    """The plan subject a run of ``symbol`` uses: the artifact's own plan file, else the project plan
    it inherits, else the artifact's (whose plan may be its block alone). None when it has no subject."""
    from . import plan_files
    sub, err = plan_files.subject_of(cfg, {"name": name, "function": symbol})
    if err is not None:
        return None
    if plan_files.plan_format_of(sub, with_layer=False) is not None:
        return sub
    return plan_files.inherited_subject(cfg, sub) or sub


def evaluate_layers(cfg, name: str, symbols: Iterable[str]) -> Evaluated:
    """Evaluate the TOML plan each run of ``symbols`` (those whose block changed) uses, where its
    evaluation is stale, at most ``MAX_EVALUATED``, as a save evaluates a plan file: the build is the
    in-file plan's save. A kernel left with no plan at all (its block removed, and no plan file) loses
    the evaluation its block gave, which would refuse its runs. The rest are evaluated on first use."""
    from . import plan_files
    from .plan_names import _read_json
    from .plan_wire import stale_reasons
    symbols = list(symbols)
    failed = []
    for symbol in symbols[:MAX_EVALUATED]:
        sub = run_subject(cfg, name, symbol)
        if sub is None:
            continue
        fmt = plan_files.plan_format_of(sub)
        py, rj, _h5 = plan_files.plan_paths(sub, fmt or "toml")
        if fmt is None:
            if sub.get("kind") == "artifact":
                with plan_files.eval_lock(sub["dir"], sub["stem"], announce=True), \
                        contextlib.suppress(FileNotFoundError):
                    os.unlink(rj)
            continue
        if fmt != "toml":
            continue                    # a python plan waits for its run, behind its trust gate
        doc, _why = _read_json(rj)
        if not stale_reasons(cfg, sub["dir"], "toml", _read_text(py), doc, subject_layer(sub),
                             pdir=os.path.dirname(rj)):
            continue
        ev = plan_files.evaluate_subject(cfg, sub, "toml")
        if not ev.get("ok") and ev.get("stage") != "subject":
            failed.append({"function": symbol, "stage": ev.get("stage"), "error": ev.get("error")})
    return Evaluated(failed=failed, deferred=max(0, len(symbols) - MAX_EVALUATED))


# A pending build's blocks: (plans dir, {stem: layer}, as_committed) of the build a phase-A run runs, or of the
# build a Run's GPU boot reads, set around its plan lookup.
_PENDING: "contextvars.ContextVar[Optional[Tuple[str, Dict[str, dict], bool]]]" = contextvars.ContextVar(
    "kscope_pending_infile", default=None)


@contextlib.contextmanager
def pending_layers(plans_dir: str, blocks: Dict[str, dict], symbols: Iterable[str], *, as_committed: bool = False):
    """Inside, the plan readers of ``plans_dir`` read ``blocks`` (the pending build's, by kernel name),
    not the committed sidecar: a phase-A run launches the build that posted them. A kernel has a plans
    folder only once a plan write or a build's commit (:func:`swap_sidecar`) made one, and a phase-A run
    reads its blocks only where that folder is. With ``as_committed`` the readers take ``plans_dir`` as
    there even before (:func:`taken_as_committed`), as the build's commit will leave it: the GPU boot of a
    Run that follows that commit reads the build's blocks as that Run will (serve/run_preboot._build_plans)."""
    stems: Dict[str, dict] = {}
    for symbol, base in kernel_base_names(symbols).items():
        if base in blocks:
            for stem in sidecar_stems(symbol, base):
                stems.setdefault(stem, blocks[base])
    for base, layer in blocks.items():
        stems.setdefault(plan_stem(base), layer)
    token = _PENDING.set((os.path.normpath(plans_dir), stems, as_committed))
    try:
        yield
    finally:
        _PENDING.reset(token)


def taken_as_committed(d: str) -> bool:
    """Whether the plan readers take the plans folder ``d`` as there, whether or not it is yet: inside
    :func:`pending_layers` with ``as_committed`` for that folder."""
    pending = _PENDING.get()
    return pending is not None and pending[2] and os.path.normpath(d) == pending[0]


def _read_doc(path: str) -> Optional[dict]:
    return _parse_doc(_read_text(path))


def _parse_doc(text: Optional[str]) -> Optional[dict]:
    if text is None:
        return None
    try:
        doc = json.loads(text)
    except ValueError:
        return None
    if not isinstance(doc, dict) or doc.get("schema") not in (INFILE_SCHEMA, _PRE_STACK_SCHEMA) \
            or not isinstance(doc.get("blocks"), list) or not isinstance(doc.get("kernels"), dict):
        return None
    return doc


def _layer_of(doc: Optional[dict], stem: str, made: Optional[dict] = None,
              kernel_dir: Optional[str] = None) -> Optional[dict]:
    """One stem's layer in a sidecar document, on the layers of the blocks it sits on, or None. A block that
    is not whole, or that sits on one that is not, is no layer: the next build writes the sidecar again. A
    sidecar written before blocks stacked is read by :func:`_pre_stack_layer`, with the build's source in
    ``kernel_dir`` (``<workdir>/<name>``)."""
    if doc is None:
        return None
    idx = doc["kernels"].get(stem)
    if doc.get("schema") == _PRE_STACK_SCHEMA:
        return _pre_stack_layer(doc, idx, kernel_dir)
    return _layer_at(doc, idx, made)


# ---------------------------------------------------------------------------------------------
# A sidecar written before blocks stacked (the maintainer's ruling of review round 2)

def _pre_stack_layer(doc: dict, idx, kernel_dir: Optional[str]) -> Optional[dict]:
    """A kernel's layer from a sidecar of schema ``@1``, which kept its nearest block alone: the plan the kernel
    had before blocks stacked, under which the build ran. Only the build's own source says which blocks the
    kernel's block sits on now (:func:`_recorded_stack`, which reads it only when its bytes are the ones the
    build recorded), so a kernel whose source cannot be verified runs that old plan exactly as before.

    A verified stack that gives the kernel no key is its layer, the plan it had, shown with the blocks above
    it. One that gives it a key, or does not parse, leaves the kernel's block alone as its layer with that stack
    under ``pre_stack``: :func:`pre_stack_stale` holds its runs to a rebuild only when the stack changes its
    effective plan, its plan file merged on top."""
    fields = _block_fields(doc, idx)
    if fields is None:
        return None
    alone = new_layer(**fields)
    stacked = _recorded_stack(doc, fields, kernel_dir)
    if stacked is None or stacked.get("parent") is None:
        return alone
    try:
        plan_eval.block_state(alone)
    except plan_eval.PlanError:
        return alone                    # its runs refuse in its block's own words, as before blocks stacked
    try:
        if not plan_eval.read_stack(stacked, left_out_max=0).inherited:
            return stacked
    except plan_eval.PlanError:
        pass
    return dict(alone, pre_stack=stacked)


def pre_stack_stale(layer: Optional[dict], explicit: Optional[dict] = None) -> Optional[str]:
    """Why a kernel's plan from a sidecar of schema ``@1`` cannot run as it did, the words of its
    ``infile_rebuild`` refusal, or None: its build's verified source shows that stacking changes its effective
    plan, its plan file's state ``explicit`` merged on top (:func:`_pre_stack_layer`'s ``pre_stack``)."""
    stacked = (layer or {}).get("pre_stack")
    if stacked is None:
        return None
    explicit = explicit or {}
    try:
        after, read = plan_eval.stacked_plan(stacked, explicit)
    except plan_eval.PlanError as e:
        return _pre_stack_words(layer, f"a #plan block above it does not parse ({e})")
    if after == merge_plan_states(plan_eval.block_state(layer), explicit):
        return None                     # the plan file sets every key the stack would give
    keys = "; ".join(f"{'.'.join(path)} from {plan_eval.infile_where(b)}" for path, b in sorted(read.inherited.items()))
    return _pre_stack_words(layer, f"it would now take {keys}")


def explicit_of(fmt: Optional[str], src: Optional[str]) -> dict:
    """A plan file's state for :func:`pre_stack_stale`: its TOML, {} for none, a python plan, or one that does not
    parse (whose runs refuse in its own words)."""
    if fmt != "toml" or not src:
        return {}
    try:
        return plan_eval.load_toml_state(src)
    except plan_eval.PlanError:
        return {}


def _pre_stack_words(alone: dict, why: str) -> str:
    return (f"the kernel's {plan_eval.infile_where(alone)} was recorded before blocks stacked: a block now takes "
            f"the {STACKING_WORDS} of the blocks above it in its file, and {why}. A rebuild (the page's Build "
            "button, or POST /api/recompile) gives the kernel that plan; an empty /* #plan */ block just above its "
            "own block keeps the plan it had")


#: ``{(path, mtime_ns, size, recorded sha256): the file's blocks, or None}`` of the recorded sources read most
#: recently
_RESCANS: "OrderedDict[tuple, Optional[list]]" = OrderedDict()
_RESCANS_MAX = 16
_RESCANS_LOCK = forksafe.fresh(threading.Lock())


def _recorded_stack(doc: dict, fields: dict, kernel_dir: Optional[str]) -> Optional[dict]:
    """The kernel's block from the build's source in ``kernel_dir``, read as text by the build's own scanner,
    on the blocks it sits on there; None when the source is not the text the build recorded
    (:func:`_recorded_source`), or does not hold every block of that file the sidecar keeps, at its lines and
    with its text."""
    found = _recorded_source(kernel_dir, fields["file"])
    if found is None:
        return None
    path, want = found
    from ..statkey import from_stat
    try:
        st = os.stat(path)
    except OSError:
        return None
    key = (path, *from_stat(st), want)
    with _RESCANS_LOCK:
        blocks = _RESCANS.get(key, False)
    if blocks is False:
        try:
            with open(path, "rb") as f:
                data = f.read()
            blocks = scan_plan_blocks(data.decode("utf-8")) if hashlib.sha256(data).hexdigest() == want else None
        except (OSError, UnicodeError, InfilePlanError):
            blocks = None
        with _RESCANS_LOCK:
            _RESCANS[key] = blocks
            while len(_RESCANS) > _RESCANS_MAX:
                _RESCANS.popitem(last=False)
    if blocks is None:
        return None
    at = {b.open_line: b for b in blocks}
    for f in (_block_fields(doc, i) for i in range(len(doc["blocks"]))):
        if f is None or f["file"] != fields["file"]:
            continue
        b = at.get(f["open_line"])
        if b is None or (b.close_line, b.body_line, b.body) != (f["close_line"], f["body_line"], f["text"]):
            return None
    return block_layer(fields["file"], at[fields["open_line"]])


def _recorded_source(kernel_dir: Optional[str], rel: str) -> Optional[Tuple[str, str]]:
    """``(path, sha256)`` of the file a sidecar names, as the build of ``kernel_dir`` recorded it
    (serve/tree_record.py): ``<name>.cu`` or a file the build read beside it for a build of one source, else
    ``tree/<rel>``. None when the build kept no record or the record does not name the file."""
    if not kernel_dir:
        return None
    from . import tree_record
    workdir, name = os.path.split(os.path.normpath(kernel_dir))
    rec = tree_record.read(workdir, name)
    if rec is None:
        return None                     # a build from before records: its source cannot be verified
    if "source" in rec:
        want = rec["files"].get(rel) if rel == rec["source"] else (rec.get("beside") or {}).get(rel)
        root = os.path.realpath(kernel_dir)
    else:
        want, root = rec["files"].get(rel), os.path.realpath(os.path.join(kernel_dir, "tree"))
    path = os.path.realpath(os.path.join(root, rel))
    if not isinstance(want, str) or not path.startswith(root + os.sep) or not os.path.isfile(path):
        return None
    return path, want


def _layer_at(doc: dict, idx, made: Optional[dict] = None) -> Optional[dict]:
    """Block ``idx`` of a packed document (:func:`pack_layers`) as a layer, or None. ``made`` (``{index: layer
    or None}``) shares the layers of one document between calls, so each block is made once."""
    made = {} if made is None else made
    if _block_fields(doc, idx) is None:
        return None
    todo = []                                       # idx and the blocks under it not made yet, highest first
    i = idx
    while i is not None and i not in made:
        todo.append(i)
        fields = _block_fields(doc, i)
        parent = doc["blocks"][i].get("parent") if fields is not None else None
        if fields is None or parent is not None and (not isinstance(parent, int) or isinstance(parent, bool)
                                                     or not 0 <= parent < i):
            made[i] = None                          # not whole, or a pointer that is no lower block's
            break
        i = parent
    for j in reversed(todo):
        if j not in made:
            parent = doc["blocks"][j].get("parent")
            below = made[parent] if parent is not None else None
            made[j] = None if parent is not None and below is None else new_layer(**_block_fields(doc, j),
                                                                                  parent=below)
    return made[idx]


def _block_fields(doc: dict, idx) -> Optional[dict]:
    """Block ``idx`` of a sidecar document as :func:`plan_infile.new_layer`'s fields, or None when it is not
    whole."""
    if not isinstance(idx, int) or isinstance(idx, bool) or not 0 <= idx < len(doc["blocks"]):
        return None
    b = doc["blocks"][idx]
    if not isinstance(b, dict) or not isinstance(b.get("text"), str) or not isinstance(b.get("file"), str) \
            or not all(isinstance(b.get(k), int) and not isinstance(b.get(k), bool)
                       for k in ("open_line", "close_line", "body_line")) \
            or b.get("sha256") != hashlib.sha256(b["text"].encode("utf-8")).hexdigest():
        return None
    return {k: b[k] for k in _LAYER_KEYS}


def read_layer(d: Optional[str], stem: Optional[str]) -> Optional[dict]:
    """The in-file layer of the plan subject at ``d``/``stem``, or None. A named plan (``<stem>@<name>``)
    reads its kernel's layer, since the block is the kernel's."""
    if not d or not stem:
        return None
    from .plan_names import PLAN_NAME_SEP
    base = stem.split(PLAN_NAME_SEP, 1)[0]
    pending = _PENDING.get()
    if pending is not None and os.path.normpath(d) == pending[0]:
        return pending[1].get(base)
    return _layer_of(_read_doc(infile_path(d)), base, kernel_dir=os.path.dirname(os.path.normpath(d)))


def subject_layer(sub: dict) -> Optional[dict]:
    """The in-file layer under a plan subject: an artifact's own, or, for a project plan, the layer of
    the target's build (plan_files._project_subject's ``infile_dir`` and ``infile_stem``): a block sits
    under whichever plan file its run uses."""
    return read_layer(sub.get("infile_dir", sub.get("dir")), sub.get("infile_stem", sub.get("stem")))


def key_name(path: tuple) -> str:
    """A key's path as the plan's TOML writes it (plan_render's key spelling, joined by dots): ``args.o`` for the
    key ``o`` of ``[args]``, and ``"args.o"`` for a top-level key quoted with a dot in it, so the two never share
    a name in ``inherited``, ``overridden`` or ``value_text``."""
    from .plan_render import _toml_key
    return ".".join(_toml_key(p) for p in path)


def shown_layer(layer: dict, explicit: Optional[dict]) -> dict:
    """The in-file layer as the plan read shows it (docs/PLAN_DEFINES.md §3), nothing hidden: the kernel's
    block (``file``, its lines, ``text``), the blocks it sits on (``under``), the plan the blocks give the
    kernel together (``state``), each key it takes from a block under its own that neither its block nor the
    explicit plan ``explicit`` sets (``inherited``), and each key of such a block that did not stack, because it
    sets a launch or a verdict (``left_out``), both as plan_eval.key_rows (``[{key, file, line}]``, ``line`` the
    block's ``/*``), ``[]`` for none; ``name_clash`` (plan_eval.clash_rows) when an inherited ``[sass_defines]``
    name is also the kernel's own dim, and ``stale`` when a build from before blocks stacked must be rebuilt
    (:func:`pre_stack_stale`). It also gives the keys of ``state`` that ``explicit`` sets over the blocks
    (``overridden``, :func:`_overridden`), and each key's value as the plan's TOML spells it (``value_text``:
    ``{key: text}``), so a page prints the value the run uses and never formats a number itself. Every key is
    named by :func:`key_name`. ``state`` is strict JSON: a TOML date shows as its text, and a ``nan`` or ``inf``
    as its TOML spelling, because JSON has neither. A stack that does not parse shows no ``state``: its runs
    refuse in its own words."""
    from .plan_render import toml_value
    shown = ("file", "open_line", "close_line", "text")
    out = {k: layer[k] for k in shown}
    under = block_chain(layer)[:-1]
    if under:
        out["under"] = [{k: b[k] for k in shown} for b in under]
    stale = pre_stack_stale(layer, explicit)
    if stale:
        out["stale"] = stale
    try:
        read = plan_eval.read_stack(layer, explicit or {})
    except plan_eval.PlanError:
        return out
    state = read.state
    out["state"] = json.loads(json.dumps(state, default=str), parse_constant=lambda c: toml_value(float(c)))
    out["inherited"] = plan_eval.key_rows(read.inherited, name=key_name)
    out["left_out"] = plan_eval.key_rows(read.left_out, name=key_name)         # [] when none, beside inherited
    if read.clashes:
        out["name_clash"] = plan_eval.clash_rows(read.clashes)
    out["overridden"] = [key_name(path) for path in _overridden(state, explicit or {})]
    out["value_text"] = {}
    for k, v in state.items():
        for sub, x in (v.items() if isinstance(v, dict) else [(None, v)]):
            out["value_text"][key_name((k,) if sub is None else (k, sub))] = toml_value(x)
    return out


def _overridden(state: dict, explicit: dict) -> List[tuple]:
    """The sorted key paths of an in-file plan state (plan_infile.stack_paths' paths) that the explicit plan state
    ``explicit`` sets over it, as plan_infile.merge_plan_states merges it on top: a key of a table both hold, or
    every key of a table the plan file replaces whole (``dims = 7`` over the block's ``[dims] m = 1``)."""
    out = []
    for k, v in state.items():
        if k not in explicit:
            continue
        top = explicit[k]
        if isinstance(v, dict):
            out += [(k, sub) for sub in v if not isinstance(top, dict) or sub in top]
        else:
            out.append((k,))
    return sorted(out)


#: the most kernels a build's ``infile_plan_inherited`` note names
NOTE_KERNELS_MAX = 64


def inherited_note(blocks: Dict[str, dict]) -> Tuple[List[dict], int]:
    """A build's ``infile_plan_inherited`` note (docs/PLAN_DEFINES.md §3) from its blocks by kernel name ->
    ``(entries, more)``: plan_eval.stack_note of each kernel that takes a key from the blocks above its own or
    leaves one of theirs out, at most ``NOTE_KERNELS_MAX``, and how many kernels past them. ``([], 0)`` when no
    kernel has either, the common case."""
    entries: List[dict] = []
    more = 0
    note_of: Dict[int, Optional[dict]] = {}         # the kernels of one block read its stack once
    for kernel, layer in sorted(blocks.items()):
        if id(layer) not in note_of:
            note_of[id(layer)] = plan_eval.stack_note(layer, kernel)
        note = note_of[id(layer)]
        if note is None:
            continue
        if len(entries) == NOTE_KERNELS_MAX:
            more += 1
            continue
        entries.append(dict(note, kernel=kernel))
    return entries, more


#: the places a build's reply words in full; it counts the rest
CLUSTER_DIMS_SAID = 4


def cluster_dims_warnings(body: dict, name: str) -> List[str]:
    """One line for each ``__cluster_dims__((x, y, z))`` in the files a recompile request compiles
    (:func:`posted_texts`), the first ``CLUSTER_DIMS_SAID`` in full. nvcc takes the doubled brackets as one
    argument and compiles the kernel for cluster [z, 1, 1] without a word, so until 2026-12-16 a person
    learned it at the first launch that asked for the cluster they had written. The words say what the
    attribute means, not what was compiled: the scan reads the text, so it also finds a macro nothing uses.
    A line has nvcc's own form, ``file(line): warning: ...``, so the page marks it in the editor as it marks
    a compiler's (webui/livestatus.js markersFromStderr)."""
    out = []
    for rel, text in sorted(posted_texts(body, name, mark=CLUSTER_DIMS).items()):
        for line, dims in doubled_cluster_dims(text):
            inner = ", ".join(dims)
            out.append(f"{rel}({line}): warning: {CLUSTER_DIMS}(({inner})) has doubled brackets, so it is one "
                       f"argument whose value is its last number: it means {CLUSTER_DIMS}({dims[-1]}). "
                       f"Write {CLUSTER_DIMS}({inner}).")
    more = len(out) - CLUSTER_DIMS_SAID
    return out if more <= 0 else out[:CLUSTER_DIMS_SAID] + [f"{more} more such place(s) are not listed."]


def build_notes(prep: dict) -> dict:
    """The reply keys a build's posted files give it before anything compiles (recompile_prepare):
    ``infile_plan_warning`` for a comment that only looks like a ``#plan`` block, ``infile_plan_inherited``
    (:func:`inherited_note`), with ``infile_plan_inherited_more`` past its kernels, and
    ``cluster_dims_warning`` (:func:`cluster_dims_warnings`, one line each); {} with none."""
    out: dict = {}
    if prep.get("cluster_dims_warnings"):
        out["cluster_dims_warning"] = "\n".join(prep["cluster_dims_warnings"])
    if prep.get("infile_plan_warnings"):
        out["infile_plan_warning"] = "; ".join(prep["infile_plan_warnings"])
    if prep.get("infile_plan_inherited"):
        out["infile_plan_inherited"] = prep["infile_plan_inherited"]
        if prep.get("infile_plan_inherited_more"):
            out["infile_plan_inherited_more"] = prep["infile_plan_inherited_more"]
    return out


def infile_text(layer: Optional[dict]) -> Optional[str]:
    """A layer's TOML text as a plan's identity covers it (plan_eval.infile_identity), or None for no layer:
    the second argument of plan_eval.plan_text_hash."""
    return plan_eval.infile_identity(layer) if layer else None
