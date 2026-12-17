"""The starting kernels: the fixed set every new person's workspace gets, and nothing else.

``demos/starting/starting_kernels.toml`` is the only list. Each row gives a New kernel template
(``template``) or a release directory (``source``, under ``demos/``) and the kernel's name in the workspace
(``name``), and one row is the ``default`` that a new person's page opens first. At most one row is the
``guest`` one, the kernel a guest sees in the door's preview in its place, which no person's workspace gets.
Rows with ``compare = true`` start Run and Perf on the source's reference when it has one. A ``retired`` row is one
a new workspace no longer gets: it still names the arch and reference of the copies older installs made, and an
install that names it in ``only`` still builds it.

The people front builds them once per release, arch and build settings into a store that belongs to no person
(:func:`bake`, serve/starting_bake.py), and each new person's serve imports that one build when it makes the
person's store (serve/starting_bake.py:take), compiling nothing. Each kernel is
built under its new name from the release's files alone, with the other starting tutorials' ids in
its comments renamed to their workspace names (:func:`person_copy`), so the tutorials keep their
ids and no edit by the owner or by a person to a copy of their own reaches the next new person: no
store, workspace or shared cache is read. A kernel a DSL built elsewhere (demo_triton_dsl: the
serve has no Triton) ships as that build instead, one per arch, and is imported under its name
(tutorial.py:import_kernel): its PTX and SASS are the DSL's and cannot be made again here. Only the
default and guest rows seed recordings. A name the store already holds is left as it is.
The owner's workspace, which no install made, takes some of the set
the same way (``tutorial_offer {starting: true, only: [...]}``, ``kernelgod starting-kernels``).

CLI: ``python -m lineinfo_split.starting_kernels {list,install} --help``. The bake's child is
``python -m lineinfo_split.serve.starting_bake bake``."""
from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import json
import os
import re
import sys
import time
import tomllib
from pathlib import Path
from typing import List, NamedTuple, Optional

from .names import is_twin, kernel_of, twin_name

DEMOS = Path(__file__).resolve().parents[2] / "demos"
MANIFEST = DEMOS / "starting" / "starting_kernels.toml"
SCHEMA = "starting-kernels@1"
_ROW_KEYS = frozenset({"source", "template", "name", "default", "guest", "compare", "arch", "ref", "note", "retired"})
# a plain kernel name that is never a reference twin's
_NAME_OK = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")
# a build directory of a DSL kernel, named by the arch its cubin is for
_ARCH_DIR = re.compile(r"^sm_[0-9]+[af]?$")


class Row(NamedTuple):
    name: str
    source: Optional[Path]
    default: bool
    note: str
    # a kernel a DSL built elsewhere: {arch: its build directory, <arch>/ under source, holding the
    # capture's import bundle in bundle/ and a launch plan per function}; None for a CUDA source
    builds: Optional[dict] = None
    # the kernel a guest sees in the door's preview in place of the default (studio/cloud door_preview.py): an
    # install builds it only when ``only`` names it, so no person's workspace gets it
    guest: bool = False
    compare: bool = False
    template: Optional[str] = None
    # optional SM arch to build this kernel for even when the workspace targets another (e.g. sm_100a on B200)
    arch: Optional[str] = None
    # optional name of an earlier non-guest row pinned as this kernel's comparison reference
    ref: Optional[str] = None
    # a row a new workspace no longer gets; its arch and ref still describe older installs' copies
    retired: bool = False


def _builds(d: Path) -> dict:
    """``{arch: build directory}`` of a DSL kernel's source directory ``d``, in arch order."""
    try:
        subs = sorted(d.iterdir())
    except OSError:
        return {}
    return {p.name: p for p in subs
            if _ARCH_DIR.match(p.name) and (p / "bundle" / "bundle.json").is_file()}


_SHIPPED_CUBINS: Optional[frozenset] = None


def shipped_cubins() -> frozenset:
    """The sha256 of every cubin the release's starting DSL kernels ship (each build's bundle.json), read once. A
    public serve runs these imports' saved states as they are: they are the release's own bytes
    (serve/patches.py public_import_state_refusal)."""
    global _SHIPPED_CUBINS
    if _SHIPPED_CUBINS is not None:
        return _SHIPPED_CUBINS
    out, whole = set(), True
    try:
        listed_rows = rows()
    except Exception:                   # a release without its manifest ships none
        listed_rows, whole = [], False
    for r in listed_rows:
        for d in (r.builds or {}).values():
            try:
                out.add(json.loads((d / "bundle" / "bundle.json").read_bytes())["cubin"]["sha256"])
            except (OSError, ValueError, KeyError, TypeError):
                whole = False
    if whole:                           # a read that failed is tried again on the next call
        _SHIPPED_CUBINS = frozenset(out)
    return frozenset(out)


def rows(manifest=None, root=None) -> List[Row]:
    """Read the rows in order. Each needs a known template or a source under ``root`` holding
    either its ``<directory name>.cu`` or a DSL's builds. Refuse an invalid manifest in words."""
    path = Path(manifest) if manifest else MANIFEST
    base = Path(root).resolve() if root else DEMOS.resolve()
    with open(path, "rb") as f:
        doc = tomllib.load(f)
    if set(doc) - {"kernel"} or not isinstance(doc.get("kernel"), list):
        raise ValueError(f"{path}: holds only [[kernel]] rows")
    out, seen = [], set()
    for i, r in enumerate(doc["kernel"], 1):
        where = f"{path.name} row {i}"
        if not isinstance(r, dict) or set(r) - _ROW_KEYS:
            raise ValueError(f"{where}: keys are {', '.join(sorted(_ROW_KEYS))}")
        name, source = r.get("name"), r.get("source")
        if not (isinstance(name, str) and _NAME_OK.match(name)) or is_twin(name):
            raise ValueError(f"{where}: name {name!r} must be letters, digits and _ "
                             "(a letter first, at most 64, not ending in __ref)")
        if name.lower() in seen:
            raise ValueError(f"{where}: name {name!r} is listed twice")
        seen.add(name.lower())
        if ("source" in r) == ("template" in r):
            raise ValueError(f"{where}: give exactly one of source and template")
        template = r.get("template")
        if "template" in r:
            from .tutorial import _catalog_ops
            if not isinstance(template, str) or _catalog_ops().template_spec(template) is None:
                raise ValueError(f"{where}: unknown template {template!r}")
            d, builds = None, None
        else:
            if not isinstance(source, str) or not source or os.path.isabs(source):
                raise ValueError(f"{where}: source must be a directory relative to {base}")
            d = (base / source).resolve()
            cu, builds = (d / f"{d.name}.cu").is_file(), (_builds(d) if base in d.parents else {})
            if base not in d.parents or cu == bool(builds):
                raise ValueError(f"{where}: source {source!r} is not a directory under {base} "
                                 f"holding either {Path(source).name}.cu or a DSL's build per arch "
                                 "(<arch>/bundle/bundle.json)")
        default, guest, note = r.get("default", False), r.get("guest", False), r.get("note", "")
        compare, retired = r.get("compare", False), r.get("retired", False)
        if not all(isinstance(v, bool) for v in (default, guest, compare, retired)) or not isinstance(note, str):
            raise ValueError(f"{where}: default, guest, compare and retired are true or false, note is text")
        if default and guest:
            raise ValueError(f"{where}: the default is a person's kernel, so it cannot be the guest one too")
        if retired and (default or guest):
            raise ValueError(f"{where}: a retired row is no new workspace's, so it is neither the default nor the guest")
        if template is not None and (default or guest):
            # the door's preview and the recorded results read the default's and the guest's source directory
            raise ValueError(f"{where}: the default and the guest rows name a source, not a template")
        row_arch = r.get("arch")
        if row_arch is not None:
            if not (isinstance(row_arch, str) and _ARCH_DIR.match(row_arch)):
                raise ValueError(f"{where}: arch {row_arch!r} must be an SM arch like sm_100a")
            if builds:
                raise ValueError(f"{where}: arch cannot be set on a DSL kernel that ships per-arch builds")
        ref = r.get("ref")
        if ref is not None:
            # a row a new workspace gets cannot pin one it does not get
            prior = {row.name for row in out if not row.guest and (retired or not row.retired)}
            if guest:
                raise ValueError(f"{where}: the guest kernel cannot pin another starting kernel as ref")
            if not isinstance(ref, str) or ref not in prior:
                raise ValueError(f"{where}: ref {ref!r} must name an earlier non-guest row in the manifest"
                                 + ("" if retired else ", and not a retired one"))
        out.append(Row(name, d, default, note, builds or None, guest, compare, template, row_arch, ref, retired))
    if sum(r.default for r in out) != 1:
        raise ValueError(f"{path.name}: exactly one row is the default "
                         f"({sum(r.default for r in out)} are)")
    if sum(r.guest for r in out) > 1:
        raise ValueError(f"{path.name}: at most one row is the guest one ({sum(r.guest for r in out)} are)")
    return out


def default_kernel(manifest=None) -> Optional[str]:
    """The name a first visit opens, or None when the manifest cannot be read. Never raises."""
    try:
        return next(r.name for r in rows(manifest) if r.default)
    except (OSError, ValueError, tomllib.TOMLDecodeError):
        return None


def names(manifest=None) -> List[str]:
    """Every name an install may write: each kernel and its reference twin; [] when the
    manifest cannot be read (the install then refuses before it writes)."""
    try:
        got = rows(manifest)
    except (OSError, ValueError, tomllib.TOMLDecodeError):
        return []
    return [n for r in got for n in (r.name, twin_name(r.name))]


@functools.lru_cache(maxsize=1)
def _listed(manifest: str) -> dict:
    try:
        return {r.name: r for r in rows(manifest)}
    except (OSError, ValueError, tomllib.TOMLDecodeError):
        return {}


def listed() -> dict:
    """{name: its row} of the release's manifest, read once per process, or {} when it cannot be read."""
    return _listed(str(MANIFEST))


def own_arch(name: str, built: Optional[str]) -> Optional[str]:
    """The arch a starting kernel is built for whatever GPU the workspace has (its row's ``arch``), or None. Such a
    build is never out of date for the workspace's GPU (serve/staleness.py), and a rebuild keeps its arch
    (serve/rebuild_ops.py). An agent's copy of the kernel counts too, and so does the reference twin of either.
    ``built`` is the arch of the build the kernel has now: one of another arch is no longer the release's."""
    from .items.copy_keys import SEP
    from .occupancy import canon_arch
    row = listed().get(kernel_of(kernel_of(name).partition(SEP)[0]))
    return row.arch if row and row.arch and canon_arch(built) == canon_arch(row.arch) else None


# a C or C++ comment, or a string or character literal, which is skipped
_C_TOKENS = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'', re.S)


# a C++ raw string literal's opening (R"delim( and its u8R, uR, UR and LR forms)
_RAW_STRING = re.compile(r'\b(?:u8|u|U|L)?R"[^()\\\s]{0,16}\(')


def renames(todo: List[Row], own: Row) -> dict:
    """The tutorial ids that ``own``'s copy names under their workspace names: every other row taken from a
    tutorial directory, or from a demo's own source in a directory of that tutorial's name, by the tutorial's id.
    A row's own id stays, because it is also its function's name and the name its help topic takes."""
    return {r.source.name: r.name for r in todo
            if r is not own and r.source is not None and not r.retired and r.source.name != r.name
            and (r.source.parents[1] / "tutorial" / r.source.name).is_dir()}


def person_copy(todo: List[Row], own: Row, filename: str, text: str) -> str:
    """``text``, a file of ``own``'s directory, as a person's workspace gets it: in its comments only
    (``//`` and ``/* */`` in CUDA, ``#`` in a plan), each other starting tutorial's id becomes that
    kernel's name in the workspace, so "Next: mma_tile" reads "Next: demo_tensor_core_profiling". Code,
    strings and ids of tutorials outside the set are left as they are. Tutorials whose long
    walkthroughs rely on recordings get short guides for a workspace without those captures."""
    m = renames(todo, own)
    if not m or (not filename.endswith(".toml") and _RAW_STRING.search(text)):
        # a raw string literal can hold "//" or "/*", which the scanner below would take for a comment
        return text
    word = re.compile(r"\b(" + "|".join(map(re.escape, sorted(m, key=len, reverse=True))) + r")\b")
    say = lambda t: word.sub(lambda mo: m[mo.group(1)], t)  # noqa: E731
    if filename.endswith(".toml"):
        out = []
        for line in text.splitlines(keepends=True):
            quote = None
            for i, c in enumerate(line):
                if quote:
                    quote = None if c == quote else quote
                elif c in "\"'":
                    quote = c
                elif c == "#":
                    line = line[:i] + say(line[i:])
                    break
            out.append(line)
        copy = "".join(out)
        try:
            # a multiline or escaped string can hold "#": a copy that reads differently keeps the release's text
            return copy if tomllib.loads(copy) == tomllib.loads(text) else text
        except tomllib.TOMLDecodeError:
            return text
    return _C_TOKENS.sub(lambda mo: say(mo.group(0)) if mo.group(0)[:2] in ("//", "/*") else mo.group(0), text)


#: the store's record of its starting install: what it started, what it finished, and whether it is done
RECORD = ".starting_kernels.json"


def _record_path(data_dir: str) -> str:
    return os.path.join(data_dir, RECORD)


def read_record(data_dir: str) -> Optional[dict]:
    """The store's record, or None for a store that never began an install (an existing person's, the owner's)."""
    try:
        with open(_record_path(data_dir), encoding="utf-8") as f:
            rec = json.load(f)
    except (OSError, ValueError):
        return None
    return rec if isinstance(rec, dict) else None


def write_record(data_dir: str, rec: dict) -> None:
    from rsi_core.io import atomic_write_json
    atomic_write_json(_record_path(data_dir), rec)


def begin(data_dir: str) -> None:
    """Record that this new store's install has begun, before it waits for the bake, so a serve that stops
    or is killed before the install ends runs it again at its next start (unfinished)."""
    if read_record(data_dir) is None:
        write_record(data_dir, {"schema": SCHEMA, "started": [], "done": [], "finished": False})


def unfinished(data_dir: str) -> bool:
    """Did this store begin an install that has not finished?"""
    rec = read_record(data_dir)
    return rec is not None and rec.get("finished") is not True


def _sha(path) -> Optional[str]:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def _lowered_sha(text: str, label: str) -> Optional[str]:
    """The hash of what the build's lowering pre-pass writes for ``text`` as one file (its block counter from 0),
    so a lowered kernel cut off before its hash was recorded is still known as the install's
    own; None when the text has no block to lower or the pre-pass refuses it."""
    try:
        from .inline_sass.rewrite import has_kscope_token, rewrite_source
        data = text.encode()
        if not has_kscope_token(data, file_label=label):
            return None
        return hashlib.sha256(rewrite_source(data, counter_base=0, file_label=label).marked).hexdigest()
    except Exception:                            # noqa: BLE001 - unknown: the person's, never rebuilt over
        return None


def _untouched(data_dir: str, workdir: str, todo: List[Row], r: Row, rec: Optional[dict] = None,
               arch: Optional[str] = None) -> bool:
    """Does the store's ``r.name`` still hold only what an install of ``r`` writes: the person's copy of its
    source, the working source its own recompile wrote (``work_sha``; a build that refused leaves the person's
    text there, and a resumed recompile of the same source writes the same bytes), and the person's copy of
    each plan it has so far? A kernel the person changed after an install was cut off is theirs."""
    if r.template is not None:
        # kernel_new is create-only. Even on resume, keep any name the store already holds.
        return False
    if r.builds:
        return _untouched_import(data_dir, workdir, r, arch)
    from .versions import read_artifact
    try:
        source = read_artifact(data_dir, r.name).get("orig_source")
    except (OSError, ValueError, AttributeError):
        return False
    shipped = person_copy(todo, r, f"{r.source.name}.cu", (r.source / f"{r.source.name}.cu").read_text(encoding="utf-8"))
    if source is not None and source != shipped:
        return False
    # the working source is the install's own when it is what one of its recompiles left (work_sha), or the
    # person's copy of the release's as a recompile first writes it, before an inline-SASS lowering;
    # anything else may be the person's (a plain kernel's view keeps no orig_source): kept, at worst
    # half-built, rather than rebuilt over their text
    copy_sha = hashlib.sha256(shipped.encode()).hexdigest()
    work = Path(workdir, r.name, f"{r.name}.cu")
    got = _sha(work) if work.is_file() else None
    if work.is_file() and got != copy_sha:
        # anything but the person's copy is a lowered source: what one of the install's own recompiles left
        # (work_sha) or the exact lowering of the copy. The lowering drops each block's SASS, so it is the
        # install's own only when the text it lowered, kept beside it as .orig, is the person's copy too,
        # however it matched
        recorded = ((rec or {}).get("work_sha") or {}).get(r.name)
        orig = work.with_name(work.name + ".orig")
        if got is None or got not in ({recorded, _lowered_sha(shipped, f"{r.name}.cu")} - {None}) or \
                (orig.exists() and _sha(orig) != copy_sha):
            return False
    for plan in r.source.glob("*.toml"):
        got = Path(workdir, r.name, "plans", plan.name)
        try:
            if got.is_file() and got.read_text(encoding="utf-8") != person_copy(
                    todo, r, plan.name, plan.read_text(encoding="utf-8")):
                return False
        except (OSError, UnicodeDecodeError):
            return False                         # a plan it cannot read is the person's, never rebuilt over
    return True


def _untouched_import(data_dir: str, workdir: str, r: Row, arch: Optional[str]) -> bool:
    """:func:`_untouched` for a DSL kernel: does ``r.name``'s import record name the cubin of ``r``'s build
    for ``arch``, with no SASS edit on it, and each plan the install wrote so far as the release has it? A
    re-import of the same cubin writes nothing (serve/import_ops.py), so an edit would stay and become the
    kernel's original. A kernel cut off inside its import, before its record, is the install's own when what
    the import published so far is the shipped build's (_cut_import_ours), and the resumed import writes it
    all again."""
    d = (r.builds or {}).get(arch or "")
    if d is None:
        return False
    from .patch_stack import _load_patches
    try:
        manifest = json.loads((d / "bundle" / "bundle.json").read_bytes())
        shipped, subject = manifest["cubin"]["sha256"], manifest["subject"]
        from ._capture import bundle_module
        digest = bundle_module().bundle_digest(manifest)
    except (OSError, ValueError, KeyError, TypeError, ImportError):
        return False
    # an import makes no twin, so a __ref beside it is the person's, and the install's mark_original would
    # bookmark it as the shipped original
    from .catalog_heads import picker_row
    from . import versions
    if versions.artifact_claimed(data_dir, twin_name(r.name)) or picker_row(data_dir, twin_name(r.name)):
        return False
    # what the import published (its artifact, its picker row) is the shipped build's, whether or not it got as
    # far as its record: a person's re-import cut off before its record leaves the old one
    if not _cut_import_ours(data_dir, r.name, digest, shipped, subject):
        return False
    try:
        with open(os.path.join(workdir, r.name, "import.json"), encoding="utf-8") as f:
            held = json.load(f)["cubin_sha256"]
    except FileNotFoundError:
        held = shipped                           # cut off inside its import, before its record
    except (OSError, ValueError, KeyError, TypeError):
        return False
    pj = _load_patches(workdir, r.name)
    if held != shipped or pj.get("patches") or pj.get("_load_error"):
        return False
    for plan in d.glob("*.toml"):
        got = Path(workdir, r.name, "plans", plan.name)
        try:
            if got.is_file() and got.read_bytes() != plan.read_bytes():
                return False
        except OSError:
            return False                         # a plan it cannot read is the person's, never written over
    return True


def _cut_import_ours(data_dir: str, name: str, digest: str, shipped: str, subject: str) -> bool:
    """An import publishes, in order, its picker row, its version (its artifact, with an item store; a data dir
    without one writes <name>.json before the row) and its record (import.json; serve/import_ops.py). Does the
    store hold at least one of the artifact and the row under ``name``, and is
    each it holds the import of the shipped bundle (``digest``: its manifest's, which names every file's sha, the
    cubin and each source included), cubin (``shipped``) and subject, so none can be the person's? A name that
    holds neither is the person's."""
    from .catalog_heads import picker_row
    from . import versions
    try:
        art = versions.read_artifact(data_dir, name)
    except FileNotFoundError:
        art = None
    except (OSError, ValueError):
        return False
    raw = os.path.join(data_dir, name + ".json")
    if art is None and os.path.lexists(raw):
        # an import cut off by an older build wrote <name>.json first and has no version yet, so read the file it left
        try:
            with open(raw, "rb") as f:
                art = json.loads(f.read())
        except (OSError, ValueError):
            return False
    imp = (art.get("import") if isinstance(art, dict) else None) or {}
    if art is not None and not (isinstance(art, dict) and art.get("origin") == "import"
                                and imp.get("bundle_sha") == digest and imp.get("cubin_sha256") == shipped
                                and imp.get("subject") == subject):
        return False
    row = picker_row(data_dir, name)
    if row and not (row.get("origin") == "import" and row.get("subject") == subject):
        return False
    return art is not None or bool(row)


def _clear_cut_artifact(data_dir: str, workdir: str, name: str) -> None:
    """An import of the install's own cut off right after it published its artifact, before its picker row,
    leaves a file the resumed import refuses as another kernel's (serve/import_ops.py:_admit, name_taken).
    _untouched_import vouched that it is the shipped build's, so it goes, and the import writes it again."""
    from .catalog_heads import picker_row
    art = os.path.join(data_dir, name + ".json")
    if os.path.exists(art) and not picker_row(data_dir, name) and \
            not os.path.exists(os.path.join(workdir, name, "import.json")):
        os.unlink(art)


def _noting(run, cfg, rec: Optional[dict], data_dir: str, workdir: str, name: str):
    """``run`` (or the in-process ops), recording in ``rec`` the hash of the working source each successful
    recompile of ``name`` leaves, so a resume tells the install's own text from the person's (_untouched)."""
    from .tutorial import _in_scope

    def step(op, body):
        code, reply = run(op, body) if run is not None else _in_scope(cfg, op, body)
        if rec is not None and op == "recompile" and isinstance(reply, dict) and reply.get("ok"):
            got = _sha(Path(workdir, name, f"{name}.cu"))
            if got:
                rec["work_sha"] = {**(rec.get("work_sha") or {}), name: got}
                with contextlib.suppress(OSError):   # a record that cannot be written fails no build
                    write_record(data_dir, rec)
        return code, reply
    return step


def _arch_refusal(r: Row, arch: str):
    """The refusal of a starting kernel that cannot be built for ``arch`` however often it is tried (a DSL's build
    made only for other arches, a kernel below its arch floor, inline SASS the arch does not take), else None."""
    from .inline_sass.errors import arch_supported
    from .tutorial_bundle import TutorialError, arch_number, below_floor
    target = r.arch or arch
    if r.builds:
        if target in r.builds:
            return None
        return TutorialError("arch_unavailable", f"{r.name} ships only as its DSL built it elsewhere, for "
                             f"{', '.join(r.builds)}, and this workspace builds for {target}", op="import_binary")
    if r.template is not None:
        from .tutorial import _catalog_ops
        spec = _catalog_ops().template_spec(r.template)
        floor, target_num = spec.get("min_sm", 0), arch_number(target)
        if target_num is not None and target_num < floor:
            return TutorialError("arch_too_old", f"{r.name} needs sm_{floor} or newer. "
                                 f"This workspace builds for {target}", op="min_sm")
        if spec.get("arches") and target not in spec["arches"]:
            return TutorialError("arch_unavailable", f"{r.name} builds for {' and '.join(spec['arches'])} only. "
                                 f"This workspace builds for {target}", op="min_sm")
    else:
        low = below_floor(r.source, target)
        if low:
            return TutorialError("arch_too_old", low, op="min_sm")
    ok, why = arch_supported(target) if _inline_sass(r) else (True, None)
    return None if ok else TutorialError("build_failed", why, op="inline_sass")


def _inline_sass(r: Row) -> bool:
    """Whether starting kernel ``r`` is built with an inline SASS patch: its template needs one, or its source holds
    a ``__sass__`` block. A kernel a DSL built elsewhere is imported as it is."""
    if r.builds:
        return False
    if r.template is not None:
        from .tutorial import _catalog_ops
        return "inline_sass" in _catalog_ops().template_spec(r.template).get("needs", ())
    return r.source is not None and "__sass__(" in (r.source / f"{r.source.name}.cu").read_text(encoding="utf-8")


def patched_starters(arch: str, manifest=None, root=None) -> List[str]:
    """The starting kernels a whole install builds for ``arch`` with an inline SASS patch: neither a guest nor
    retired, buildable there (_arch_refusal), and patched. An image's gallery check needs each to end with a
    judged patch version (scripts/install_examples.py)."""
    return [r.name for r in rows(manifest, root)
            if not r.guest and not r.retired and _arch_refusal(r, arch) is None and _inline_sass(r)]


def _seed_recorded(data_dir: str, workdir: str, arch: str, r: Row) -> dict:
    """Give the default or the guest starting kernel the results recorded for ``arch`` on a real GPU
    (``<source>/recorded/<arch>/``, docs/TUTORIAL_BUNDLES.md), so the first page a new person or a guest
    opens shows a run, its traces, its timeline and its profile before anything ran -> what was seeded,
    or why nothing was. It reads files and writes this store only: no GPU and no network. A recording of
    another name or of another arch seeds nothing. Nothing a recording holds can fail the kernel's
    install: a bundle that is broken in any way (a cut archive, a manifest of another shape) seeds
    nothing too, and ``why`` says so."""
    from .tutorial import _offline, seed
    from .tutorial_bundle import offline_config, recorded_arches
    try:
        if arch not in recorded_arches(r.source):
            return {"seeded": [], "why": f"no recording for {arch}"}
        with _offline():
            got = seed(offline_config(data_dir, workdir, arch), r.source, arch=arch, name=r.name)
    except Exception as e:      # every error, not only TutorialError: the install goes on without recordings
        return {"seeded": [], "why": f"{type(e).__name__}: {e}"[:300]}
    return {k: got.get(k) for k in ("arch", "gpu", "recorded_at", "build_match", "seeded")}


def install(data_dir: str, workdir: str, arch: str, *, manifest=None, root=None, run=None,
            only=None, journal_dir=None) -> dict:
    """Build each starting kernel the store does not hold, in the manifest's order, and mark
    the build as its ``original`` -> the report. One that fails is reported with its words and
    the next one goes on. A template goes through kernel_new. A DSL kernel is
    imported from its build for ``arch``, and one with no build for ``arch`` fails in words.
    ``run(op, body) -> (code, reply)`` sends each build step through a serve's dispatch, but a DSL
    kernel's import and plans (tutorial.py:import_kernel); without it the steps run in this process,
    offline (no GPU, no network).
    ``only`` names the manifest's kernels to build, the rest left out of the report too, as the
    owner's install of one new starting kernel into an existing workspace takes it; a name the
    manifest does not list raises ValueError before anything is written. The guest row is built only when ``only``
    names it, as the door's preview build does. The report's ``unbuildable`` names each
    failed kernel that no try would build for ``arch`` (_arch_refusal), which the bake never tries again.
    For a new image only, independent groups of names can keep separate install records
    in journal_dir while writing their own projects to the same store."""
    import contextlib
    import types
    from . import items, versions
    from .catalog_heads import META, picker_row
    from .tutorial import _in_scope, _offline, _step_refused, build_kernel, build_template, import_kernel, mark_original
    from .tutorial_bundle import TutorialError, offline_config
    todo = rows(manifest, root)
    if only is not None:
        unknown = sorted(set(only) - {r.name for r in todo})
        if unknown or not only:
            raise ValueError(f"only names the manifest's kernels ({', '.join(r.name for r in todo)}), "
                             + (f"and it does not list {', '.join(unknown)}" if unknown else "at least one"))
    report = {"schema": SCHEMA, "arch": arch, "installed": [], "kept": [], "failed": {}, "unbuildable": []}
    data_dir, workdir = os.path.abspath(data_dir), os.path.abspath(workdir)
    from . import nvrtc_path
    # The child builds with each kernel's compiler choice as the person's serve does, NVRTC for a file
    # that includes nothing: built with nvcc, its memo entry was keyed on nvcc, and the serve's first
    # rebuild of the same text missed it and compiled again (730 ms against a 41 ms replay).
    with (_offline() if run is None else contextlib.nullcontext()), \
            (nvrtc_path.served(workdir) if run is None else contextlib.nullcontext()):
        cfg = (offline_config(data_dir, workdir, arch) if run is None
               else types.SimpleNamespace(data_dir=data_dir, workdir=workdir, arch=arch))
        progress = data_dir if journal_dir is None else journal_dir
        rec = read_record(progress)
        from .versions import artifact_claimed
        for r in todo:
            if only is not None and r.name not in only:
                continue
            if (r.guest or r.retired) and only is None:
                continue        # the guest's kernel or a retired one: only an install that names it builds it
            if r.template is not None and _arch_refusal(r, arch) is not None:
                # A template this arch cannot build is left out, as the New kernel dialog disables its card, rather
                # than failing every new person's install on that arch (base_sass on sm_90a).
                continue
            if rec is not None and r.name in rec.get("done", []):
                # built before: if it is gone now, the person deleted it
                report["kept"].append(r.name)
                continue
            # its twin counts too: a store's own kernel named like it is never built over
            held = any(artifact_claimed(data_dir, n) or picker_row(data_dir, n)
                       for n in (r.name, twin_name(r.name)))
            # a kernel this install started and never finished (its serve stopped part-way) is built again;
            # any other name the store holds stays as it is
            row_arch = r.arch or arch
            ours = rec is not None and r.name in rec.get("started", []) and r.name not in rec.get("done", [])
            if held and ours and not _untouched(data_dir, workdir, todo, r, rec, row_arch):
                # the person changed it since the cut-off install began it: theirs now
                ours = False
            if held and not ours:
                report["kept"].append(r.name)
                continue
            if rec is not None and r.name not in rec.get("started", []):
                rec["started"] = [*rec.get("started", []), r.name]
                write_record(progress, rec)
            try:
                refusal = _arch_refusal(r, arch)
                if refusal is not None:
                    report["unbuildable"].append(r.name)
                    raise refusal
                if r.ref and r.ref in report["failed"]:
                    raise TutorialError("build_failed", f"{r.name}: its reference {r.ref} did not build", op="ref_set")
                if r.ref and only is not None and r.ref not in only and not artifact_claimed(data_dir, r.ref):
                    raise TutorialError("build_failed", f"{r.name}: install its reference {r.ref} with it", op="ref_set")
                if row_arch == arch:
                    row_cfg = cfg
                elif run is None:
                    row_cfg = offline_config(data_dir, workdir, row_arch)
                else:
                    row_cfg = types.SimpleNamespace(data_dir=data_dir, workdir=workdir, arch=row_arch, force_arch=True)
                if r.template is not None:
                    steps = build_template(row_cfg, r.template, r.name, run=run)
                elif r.builds:
                    if held:                             # a resumed import of the install's own
                        _clear_cut_artifact(data_dir, workdir, r.name)
                    # in this process even beside a dispatch, since the import's name is no request key
                    if run is None:
                        steps = import_kernel(row_cfg, r.builds[row_arch], r.name)
                    else:
                        with _offline():
                            steps = import_kernel(offline_config(data_dir, workdir, row_arch), r.builds[row_arch], r.name)
                else:
                    steps = build_kernel(row_cfg, r.source, name=r.name,
                                         run=_noting(run, row_cfg, rec, progress, workdir, r.name),
                                         rewrite=lambda fn, text, r=r: person_copy(todo, r, fn, text))
                if r.ref:
                    live = items.heads.alive(data_dir, r.name)
                    ref_vid = versions.alias_version_id(data_dir, f"{r.ref}.json") if live else None
                    if run is not None:
                        step = _noting(run, row_cfg, rec, progress, workdir, r.name)
                        code, reply = step("ref_set", {"name": r.name, "version": ref_vid or f"current:{r.ref}"})
                        _step_refused(r.name, "ref_set", code, reply)
                        steps.append({"op": "ref_set", "elapsed_ms": reply.get("elapsed_ms")})
                    elif live:
                        if not ref_vid:
                            raise TutorialError("build_failed", f"{r.name}: its reference {r.ref} is not built",
                                                op="ref_set")
                        code, reply = _in_scope(row_cfg, "ref_set", {"name": r.name, "version": ref_vid})
                        _step_refused(r.name, "ref_set", code, reply)
                        steps.append({"op": "ref_set", "elapsed_ms": reply.get("elapsed_ms")})
                # The pack carries the kernel's meta head. A rebuild replaces only its picker row.
                if r.compare and items.heads.alive(data_dir, r.name):
                    with items.heads.update(data_dir, r.name, META) as meta:
                        meta["compare_default"] = True
            except Exception as e:                   # noqa: BLE001 - reported; the next one goes on
                report["failed"][r.name] = f"{type(e).__name__}: {e}"[:500]
                continue
            row = {"kernel": r.name, "build": steps}
            if r.template is not None:
                row["template"] = r.template
            else:
                row["source"] = r.source.relative_to(r.source.parents[1]).as_posix()
            if r.source is not None and (r.default or r.guest):
                row["recorded"] = _seed_recorded(data_dir, workdir, arch, r)
            row.update(mark_original(cfg, r.name))
            report["installed"].append(row)
            if rec is not None:
                rec["done"] = [*rec.get("done", []), r.name]
                write_record(progress, rec)
    if rec is not None:
        # An install of some of them (``only``, as the owner takes one new starting kernel, each part holding only
        # its own kernels' lanes) finishes the store's install once every kernel is built, kept or refused; one
        # that refused is not built again by a later part, as a whole install does not either.
        rec["failed"] = sorted((set(rec.get("failed", [])) | set(report["failed"])) - set(rec.get("done", [])))
        # kept in an earlier part counts too: the store held it, so no later part builds it
        rec["kept"] = sorted((set(rec.get("kept", [])) | set(report["kept"])) - set(rec.get("done", [])))
        settled = set(rec.get("done", [])) | set(rec["failed"]) | set(rec["kept"])
        wanted = {r.name for r in todo if not r.guest and not r.retired
                  and not (r.template is not None and _arch_refusal(r, arch) is not None)}
        if only is None or wanted <= settled:
            rec["finished"] = True
        write_record(progress, rec)
    return report


# ---- the bake: the set built once per key, which every new person's serve imports ----------------------------

BAKE_SCHEMA = "starting-bake@1"
#: what a bake leaves in its directory: its record, its export, the code map of the process that built it, and
#: the store it built (``home/data``, ``home/work``), which no one reads but whoever looks into a failure
BAKE_RECORD, BAKE_PACK, BAKE_CODE, BAKE_HOME = "bake.json", "starting.kscopepack", "code", "home"
# The build child's environment (tutorial_ops.child_env, which holds no credential) that a bake's key leaves out:
# what differs between processes of one release and changes no build. The supervisor stamps each start of a front
# with its time (kernelgod.py:release_stamps, KSCOPE_DEPLOYED_AT) and a console actor it draws
# (KSCOPE_OWNER_CONSOLE_ACTOR), and pipe_memo.stamp_child stamps each child (KSCOPE_SPAWNED_AFTER_NS). Every other
# name counts, the build's own controls (KSCOPE_NVRTC, the scheduler's KBOX_SCHED_*) and a release's stamps
# (KSCOPE_RELEASE_SHA) among them, so a release of other files bakes again even where neither the key's tools nor
# the code map name a file it changed, such as a table the scheduler reads.
_KEY_ENV_LEFT_OUT = frozenset({"TMPDIR", "TMP", "TEMP", "HOME", "PWD", "OLDPWD", "SHLVL", "_", "INVOCATION_ID",
                               "JOURNAL_STREAM", "TERM", "SHELL", "KSCOPE_DEPLOYED_AT", "KSCOPE_OWNER_CONSOLE_ACTOR",
                               "KSCOPE_SPAWNED_AFTER_NS"})
#: how long a bake waits in all for its kernels' inline SASS checks after install's own wait (tutorial.py:
#: VERIFY_JOIN_S); a kernel whose check is still owed then is left out of the bake, as nobody could Run it
BAKE_CHECK_WAIT_S = 600.0


def _set_files(manifest=None, root=None) -> dict:
    """Hash the manifest, each person's source files and the New kernel definitions when used.
    The guest's and retired rows' files are left out because no person's bake builds those kernels."""
    base = Path(root).resolve() if root else DEMOS.resolve()
    path = Path(manifest) if manifest else MANIFEST
    out = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()}
    for r in rows(manifest, root):
        if r.guest or r.retired:
            continue
        if r.template is not None:
            key = "serve/kernel_templates.py"
            if key not in out:
                out[key] = hashlib.sha256((Path(__file__).parent / key).read_bytes()).hexdigest()
            continue
        for p in sorted(r.source.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                out[p.relative_to(base).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _nvrtc_files(env: dict) -> dict:
    """{path: content identity} of each NVRTC library a build may load: libnvrtc and its builtins in CUDA_HOME's
    library folders, in LD_LIBRARY_PATH's and in the venv's nvidia wheels. kerneltools.cuda_toolchain.nvrtc_identity
    names the one library a process maps, which needs it loaded; this names every candidate by its bytes and loads
    none, so replacing any of them bakes again. A link is named by the bytes of the file it resolves
    to, wherever that is, so a link moved to another library bakes again too."""
    import glob
    import sysconfig
    from rsi_core import identity
    dirs = [d for d in (env.get("LD_LIBRARY_PATH") or "").split(os.pathsep) if d]
    if env.get("CUDA_HOME"):
        home = env["CUDA_HOME"]
        dirs += [os.path.join(home, "lib64"), os.path.join(home, "lib"),
                 *glob.glob(os.path.join(home, "targets", "*", "lib"))]
    for site_dir in sorted({sysconfig.get_paths()["purelib"], sysconfig.get_paths()["platlib"]}):
        dirs += glob.glob(os.path.join(site_dir, "nvidia", "*", "lib"))
    return {p: identity.tool(os.path.realpath(p)) for d in dirs
            for p in sorted(glob.glob(os.path.join(d, "libnvrtc*.so*"))) if os.path.isfile(p)}


def release_spellings(env: dict, extra=()) -> list:
    """The spellings of the self-host release a build runs, longest first, which a bake's key names alike
    (_release_neutral): its real folder (the folder of LINEINFO_SPLIT_RELEASE_PCH, which the supervisor names by its
    real path), each folder on the way of an absolute path in ``env`` that resolves to it (KG_HOME/current, as the
    supervisor spells the release's other paths), and ``extra``: an update's bake before its switch names
    KG_HOME/current and the live release's folder, which still resolve to the live release then
    (serve/starting_bake.py:Bake.make_ahead). None outside a self-host release, and none for one whose stamps
    name no commit, since that commit, which the key keeps, is then what tells two releases apart."""
    pch = env.get("LINEINFO_SPLIT_RELEASE_PCH")
    if not (pch and env.get("KSCOPE_RELEASE_SHA") and os.path.isabs(pch)):
        return []
    real = os.path.realpath(os.path.dirname(pch))
    if real.count("/") < 2 or not os.path.isdir(os.path.join(real, "repo")):
        return []
    found = {real, *[e for e in extra if e and os.path.isabs(e) and e.count("/") >= 2]}
    for value in env.values():
        for part in str(value).split(os.pathsep):
            p = os.path.normpath(part) if part.startswith("/") and not part.startswith("//") else ""
            while p.count("/") >= 2:
                if p not in found and os.path.realpath(p) == real:
                    found.add(p)
                parent = os.path.dirname(p)
                if parent == p:                     # a root that is its own folder ends the walk
                    break
                p = parent
    return sorted(found, key=len, reverse=True)


def _release_neutral(inputs: dict, spellings: list) -> dict:
    """``inputs`` with each of ``spellings`` (release_spellings) named alike wherever a path starts with it, so that the
    new front of a release after its switch and that release's bake before it, which spell its paths apart, work out
    one key."""
    text = json.dumps(inputs, sort_keys=True, default=str)
    for spelling in spellings:
        text = re.sub(re.escape(json.dumps(spelling)[1:-1]) + r'(?=/|:|"|$)', lambda _m: "<release>", text)
    return json.loads(text)


def _nvcc_identity() -> str:
    """nvcc as a bake's key names it: toolchain_identity.nvcc_release, which names each file nvcc's plan runs by its
    stat, less those files' ctime, which a release's prune moves between an update's bake and its switch: an update
    removes an older release whose hard links the toolkit's files share, which changes neither their inode, size nor
    mtime."""
    from . import toolchain_identity
    return re.sub(r" ctime=\d+", "", toolchain_identity.nvcc_release())


def bake_inputs(arch: str, settings: dict, env: dict, manifest=None, root=None, release_as=()) -> dict:
    """What a bake's key covers, which is everything an install's result can depend on but the Python code it runs:
    the starting files' bytes, the arch, the person's build settings as their serve writes them (``settings``), the
    build child's environment (``env``, less _KEY_ENV_LEFT_OUT), nvcc and every file its plan runs (_nvcc_identity),
    the NVRTC libraries (_nvrtc_files), and the SASS tools and the inline SASS
    verifier's identity. A tool that is not in CUDA_BIN is named by the file PATH finds. The bake records the code's
    map instead, and a front reuses a bake only while that code holds (starting_bake._ready). The release's folder
    is named alike however it is spelled (release_spellings, with ``release_as``)."""
    import shutil
    from rsi_core import identity
    from .nvtools import tool_path
    from .inline_sass.patch import verifier_identity
    tools = {}
    for name in ("nvdisasm", "cuobjdump"):
        p = tool_path(name)
        if not os.path.isabs(p):
            p = shutil.which(p, path=env.get("PATH")) or p       # the one a build would run
        tools[name] = identity.tool(p) if os.path.isabs(p) else None
    extra_arches = sorted({r.arch for r in rows(manifest, root) if r.arch and not r.guest and r.arch != arch})
    out = {"schema": BAKE_SCHEMA, "arch": arch, "files": _set_files(manifest, root), "settings": settings,
           "env": {k: v for k, v in sorted(env.items()) if k not in _KEY_ENV_LEFT_OUT},
           "nvcc": _nvcc_identity(), "nvrtc": _nvrtc_files(env), "tools": tools, "verifier": verifier_identity(arch)}
    if extra_arches:
        out["extra_verifiers"] = {a: verifier_identity(a) for a in extra_arches}
    return _release_neutral(out, release_spellings(env, release_as))


def bake_key(inputs: dict) -> str:
    return hashlib.sha256(json.dumps(inputs, sort_keys=True, default=str).encode()).hexdigest()


def artifact_cubin(art: dict) -> Optional[str]:
    """The sha256 of the cubin a kernel's artifact names: its build's, or for an imported kernel the import's."""
    return art.get("cubin_sha256") or (art.get("import") or {}).get("cubin_sha256")


def _settle_checks(data_dir: str, workdir: str, report: dict) -> None:
    """Wait for the inline SASS check of each built kernel and its twin that install left running: install waits
    VERIFY_JOIN_S for each (tutorial.py:_joined_working_state), and the bake's process ends when the bake does, which
    would end a check before it records its verdict, so every person would get the kernel with no pass and its Run
    refused. A kernel whose check is still owed after BAKE_CHECK_WAIT_S in all moves to the failed
    ones."""
    deadline, built = time.monotonic() + BAKE_CHECK_WAIT_S, []
    for row in report["installed"]:
        why = None
        for n, patch in _patches(data_dir, workdir, row["kernel"]):
            if not _joined(data_dir, n, patch, deadline):
                why = why or f"its inline SASS check did not finish within {BAKE_CHECK_WAIT_S:.0f} s of its build"
            elif not _passed(data_dir, n, patch):
                # a check that ended is not one that passed: the pipeline ends after a failure or an interruption
                # too
                why = why or "its inline SASS check did not pass"
        if why is None:
            built.append(row)
        else:
            report["failed"][row["kernel"]] = why
    report["installed"] = built


def _patches(data_dir: str, workdir: str, kernel: str) -> list:
    """[(name, patch id)] of the active SASS patch of ``kernel`` and of its twin, each that has one."""
    from .patch_stack import PatchesCorrupt, working_state
    out = []
    for n in (kernel, twin_name(kernel)):
        with contextlib.suppress(PatchesCorrupt):
            patch = working_state(data_dir, workdir, n).get("patch")
            if patch:
                out.append((n, patch))
    return out


def _joined(data_dir: str, name: str, patch, deadline: float) -> bool:
    """Whether the deferred check of ``name``'s ``patch`` ended by ``deadline`` (monotonic)."""
    from . import inline_sass_bg
    return inline_sass_bg.wait_patch_verification(name, patch, timeout=max(0.0, deadline - time.monotonic()),
                                                  data_dir=data_dir)


def _passed(data_dir: str, name: str, patch) -> bool:
    """Whether a check of ``name``'s ``patch`` recorded a pass of its bytes and none recorded a failure of them
    (verifications.judge), as the run gate reads it."""
    from . import items, verifications
    return any(str((d.get("meta") or {}).get("patch_id")) == str(patch)
               and verifications.judge(data_dir, d["meta"].get("cubin_sha256"), name).state == verifications.PASSED
               for d in items.list_items(data_dir, verifications.KIND, kernel=name))


def _drop_failed(data_dir: str, workdir: str, arch: str, failed: dict, kernel_delete) -> None:
    """Delete from the bake's store what each failed kernel left of itself (a recompile that went before the step
    that refused), with its twin, as ``kernel_delete`` (serve/kernel_delete.py, which the bake's caller passes in, as
    this module imports nothing of the serve) deletes a person's kernel, so the pack lays only the kernels the
    record names. A kernel that left nothing is passed over. A check that outran _settle_checks still
    holds its kernel's family, so the delete waits up to BAKE_CHECK_WAIT_S more for it to let go; a
    kernel that cannot be deleted then fails the bake, which is tried again."""
    from . import items
    from .tutorial_bundle import offline_config
    cfg = offline_config(data_dir, workdir, arch)
    deadline = time.monotonic() + BAKE_CHECK_WAIT_S
    for name in sorted(failed):
        try:
            subject = kernel_delete.resolve(cfg, name)
        except kernel_delete.Refusal as e:
            if e.code == "unknown_artifact":
                continue
            raise
        for n, patch in _patches(data_dir, workdir, name):
            _joined(data_dir, n, patch, deadline)
        while True:
            try:
                kernel_delete.delete(cfg, subject)
                break
            except items.family.FamilyBusy:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(1.0)


def bake(out_dir: str, arch: str, settings: dict, key: str, manifest=None, root=None, attempt: int = 1, *,
         kernel_delete, only=None) -> dict:
    """Build the starting set once, into a store that belongs to no person (``<out_dir>/home``), as a new person's
    install built it into their own store: their serve's settings first (``settings``, as personal_backend writes
    them), then :func:`install` offline. Export the store as one .kscopepack and write the bake's record ->
    the record: the key, the pack's sha256, each kernel the install built with its artifact's cubin sha256 (which
    a person's own build at their own path never makes, so a release check tells a copy from a compile by it),
    each kernel that failed with its words, and the passes the run gate's checks recorded in this store, which a
    person's import records again for exactly those cubins (verifications.py: a pack never carries them). A kernel
    that failed part-way is deleted from the store before the export, so the pack holds only the kernels the record
    names, with ``kernel_delete`` (serve/kernel_delete.py, which the bake's child passes in:
    serve/starting_bake.py:main). ``attempt`` counts the bakes of this key (starting_bake.Bake tries again while
    kernels fail), and the record keeps it and the failed kernels no try would build (install's ``unbuildable``).
    ``only`` builds just those kernels of the set (install's ``only``), as the front's first bake builds the start kernel
    alone (serve/starting_bake.py:Bake._stand_first)."""
    from rsi_core import identity
    from rsi_core.io import atomic_write_bytes, atomic_write_json
    from . import items, verifications
    from .items.pack import export_pack
    from .versions import read_artifact
    out_dir = os.path.abspath(out_dir)
    data, work = (os.path.join(out_dir, BAKE_HOME, d) for d in ("data", "work"))
    os.makedirs(data, mode=0o700)
    os.makedirs(work, mode=0o700)
    items.ensure_layout(data)
    atomic_write_json(os.path.join(data, "settings.json"), settings, mode=0o600)
    report = install(data, work, arch, manifest=manifest, root=root, only=only)
    _settle_checks(data, work, report)
    # each kernel the install built and its twin, with its artifact's cubin sha256: an imported kernel's artifact
    # (a DSL's build, demo_triton_dsl) names it under "import". A built kernel whose artifact cannot be read fails
    #; a kernel may have no twin.
    kernels = {}
    for row in list(report["installed"]):
        try:
            kernels[row["kernel"]] = artifact_cubin(read_artifact(data, row["kernel"]))
        except (OSError, ValueError) as e:
            # the words a person reads name no Python exception; the log names it
            print(f"[starting] {row['kernel']}: its artifact could not be read ({type(e).__name__})",
                  file=sys.stderr, flush=True)
            report["installed"].remove(row)
            report["failed"][row["kernel"]] = "its built file could not be read"
            continue
        with contextlib.suppress(OSError, ValueError):
            kernels[twin_name(row["kernel"])] = artifact_cubin(read_artifact(data, twin_name(row["kernel"])))
    _drop_failed(data, work, arch, report["failed"], kernel_delete)
    code = identity.code(entry=False)
    code_sha = identity.CodeMaps(os.path.join(out_dir, BAKE_CODE)).save(code) if code else None
    pack = export_pack(data, work)
    atomic_write_bytes(os.path.join(out_dir, BAKE_PACK), pack)
    passes = []
    for doc in items.list_items(data, verifications.KIND):
        sha, kernel = (doc.get("meta") or {}).get("cubin_sha256"), doc.get("kernel")
        if kernel in kernels and verifications.judge(data, sha, kernel).state == verifications.PASSED:
            passes.append({"kernel": kernel, "cubin_sha256": sha})
    rec = {"schema": BAKE_SCHEMA, "key": key, "arch": arch, "code": code_sha,
           "pack": {"file": BAKE_PACK, "sha256": hashlib.sha256(pack).hexdigest(), "bytes": len(pack)},
           "kernels": kernels, "failed": report["failed"], "attempt": attempt,
           "unbuildable": sorted(set(report["unbuildable"]) & set(report["failed"])),
           "passes": sorted({(p["kernel"], p["cubin_sha256"]): p for p in passes}.values(),
                            key=lambda p: (p["kernel"], p["cubin_sha256"])),
           "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    atomic_write_json(os.path.join(out_dir, BAKE_RECORD), rec)
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m lineinfo_split.starting_kernels",
                                 description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="print the manifest's rows as JSON")
    i = sub.add_parser("install", help="build each starting kernel a store lacks (no GPU)")
    i.add_argument("--data", required=True)
    i.add_argument("--work", required=True)
    i.add_argument("--arch", required=True, help="the arch to build for, e.g. sm_120a")
    i.add_argument("--only", action="append", metavar="NAME",
                   help="build only this kernel of the manifest (repeatable), e.g. into the owner's workspace")
    # FD:SOCKET_PATH, the person's serve's NVRTC server (tutorial_ops._child): this child may not make
    # a Unix socket
    i.add_argument("--nvrtc-channel", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if getattr(a, "nvrtc_channel", None):
        from . import nvrtc_path
        fd, _, path = a.nvrtc_channel.partition(":")
        try:
            nvrtc_path.adopt_channel(int(fd), path)
        except (OSError, ValueError) as e:
            # its builds compile with nvcc then, as before the channel, and only miss the serve's memo
            print(f"[starting] no NVRTC channel ({type(e).__name__}: {e}); building with nvcc",
                  file=sys.stderr, flush=True)
    try:
        if a.cmd == "list":
            out = [{**r._asdict(), "source": str(r.source) if r.source is not None else None,
                    "builds": {k: str(p) for k, p in (r.builds or {}).items()} or None} for r in rows()]
        else:
            out = install(a.data, a.work, a.arch, only=a.only)
    except (OSError, ValueError, tomllib.TOMLDecodeError) as e:
        print(json.dumps({"ok": False, "code": "starting_manifest", "error": str(e)}), file=sys.stderr)
        return 2
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
