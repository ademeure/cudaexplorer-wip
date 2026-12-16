"""Narrowing what a split keeps whole: :func:`refine_split` narrows a published build's whole set to
the exact one with trial compiles, by the halving search of :func:`_group_rescue`, and the salvage
cache keeps each build's verdicts, keyed by its statements' signatures and the compiler, so the
next build of the same source starts from them. verify.py re-exports every name here.

Tests patch some of these names on verify.py, so the code here reads each name a test patches
(``_compiler_identity``, ``_fast_trial_identical``, ``_group_rescue``, ``_read_sections``,
``_save_salvage_cache``, ``_statement_sigs``), and each name it takes from
verify_tree.py (``_apply_defines``, ``_apply_mirrors``, ``_fast_trial_width``,
``shadow_include_flags``, which would otherwise be a circular import), through :func:`_vf` when it
runs.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import time
from typing import Callable, Dict, List, Optional, Tuple

from rsi_core import io as _rio

from . import nvtools
from .proof_link import _check_cancel, search_dirs
from .verify_directives import _file_bytes
from .verify_equiv import EquivReport


def _vf():
    """verify.py, looked up when called, so that a test's patch of a name there reaches the code here."""
    from . import verify
    return verify


def _statement_sigs(prep) -> Dict[str, List[str]]:
    """Each project file's statement signatures (a hash of every target's source bytes), in
    target order: what the memory keys its verdicts on across an edit."""
    out: Dict[str, List[str]] = {}
    for fp, lst in prep.targets_by_file.items():
        src = prep.srcs[fp]
        out[prep.rel[fp]] = [
            hashlib.sha256(src[nd.extent.start.offset:nd.extent.end.offset]).hexdigest()[:12]
            for _g, _t, nd in lst]
    return out


def _compiler_identity() -> Optional[str]:
    """The compiler the verdicts were earned with: nvcc's release and the binary's size and
    modification time, so a toolchain rewritten in place under the same release misses the
    memory (the cache rule)."""
    rel = nvtools.nvcc_release()
    try:
        path = nvtools.tool_path("nvcc")
        st = os.stat(shutil.which(path) or path)
        return f"{rel}:{st.st_size}:{st.st_mtime_ns}"
    except (OSError, AttributeError):
        return rel


def _salvage_keys(prep, arch: str, opt: str, extra_flags, only_kernels, focus_files,
                  compiler: Optional[str], includes=None) -> Tuple[str, str]:
    """``(key, family)``: the salvage cache's entry key for this build, and the family that the
    same build on any arch shares (a GPU switch borrows the newest other arch's verdicts for one
    proof). The include folders and the flags keep their order, since nvcc searches header folders
    in the order its flags name them, so ``-Ia -Ib`` and ``-Ib -Ia`` (a person's ``-Ia,b`` and
    ``-Ib,a`` once split), or the include folders ``a, b`` and ``b, a``, can read different headers."""
    from .cuda_shim import shim_fingerprint
    from .splitter import transform_fingerprint
    parts = [opt, list(includes or []), list(extra_flags or []), prep.prefix,
             prep.split_builtin_reads,
             # verdicts are facts about the transform, the parse, the kernel scope, the focus
             # and the compiler that made the machine code
             transform_fingerprint(),
             prep.parse_mode, shim_fingerprint(),
             sorted(only_kernels or []),
             sorted(str(f) for f in (focus_files or [])), compiler]
    key = hashlib.sha256(json.dumps([arch] + parts, sort_keys=True).encode()).hexdigest()[:16]
    family = hashlib.sha256(json.dumps(["*"] + parts, sort_keys=True).encode()).hexdigest()[:16]
    return key, family


def _group_rescue(stmts: List[int], trials: Callable[[List[set]], List[bool]], width: int,
                  out_of_time: Callable[[], bool], on_kept=None) -> set:
    """The statements of one diverging file whose split keeps the machine code identical, by
    adaptive group testing. ``trials(keeps)`` answers, for each set of statements to split on
    top of the files already safe, whether its trial compile matches the original, running up
    to ``width`` at once.

    Each wave fills the width: chunks that fail are halved and tested again, and a wave with
    spare slots halves the largest chunk waiting. Chunks that pass were each tested alone, so
    they join ``kept`` only after a joint trial on what is kept now, which runs alongside the
    next wave; a lone chunk tested on the current set needs none. When a joint trial fails, the
    group's statements interact (two that conflict, or a register budget that fills up), so the
    next wave tries prefixes of the group and keeps the longest that passes. Everything kept was
    accepted by one trial of exactly that set. ``on_kept(kept)`` is told each time it grows, so
    a caller that runs in the background can save its progress."""
    kept: set = set()
    version = 0                        # bumped each time ``kept`` grows

    def grew() -> None:
        if on_kept is not None:
            on_kept(set(kept))
    queue: List[List[int]] = [list(stmts)]
    pending: List[List[int]] = []      # chunks that passed alone, awaiting a joint trial
    pending_version = -1               # what ``kept`` was when all of them passed; -1 if mixed
    failed: List[List[int]] = []       # a group whose joint trial failed: its prefixes next
    width = max(1, width)

    def union(chunks):
        return set().union(*map(set, chunks))
    while (queue or pending or failed) and not out_of_time():
        if not failed and len(pending) == 1 and pending_version == version:
            kept |= set(pending[0])    # its own trial was the joint one
            version += 1
            grew()
            pending = []
            if not queue:
                break
        if failed:
            extra = [("prefix", z) for z in _prefix_sizes(len(failed), max(1, width // 2))]
        else:
            extra = [("joint", 0)] if pending else []
        slots = width - len(extra)
        while queue and len(queue) < slots:
            i = max(range(len(queue)), key=lambda j: len(queue[j]))   # the first of the largest
            if len(queue[i]) < 2:
                break
            c = queue.pop(i)
            queue[i:i] = [c[:len(c) // 2], c[len(c) // 2:]]
        batch, queue = queue[:slots], queue[slots:]
        verdicts = trials([kept | set(c) for c in batch]
                          + [kept | union(failed[:z] if kind == "prefix" else pending)
                             for kind, z in extra])
        tested_on = version
        group_ok = verdicts[len(batch):]
        if failed:
            best = max((z for (_k, z), ok in zip(extra, group_ok) if ok), default=0)
            if best:
                kept |= union(failed[:best])
                version += 1
                grew()
            queue[0:0] = failed[best:]     # tested again on what is kept now
            failed = []
        elif pending:
            if group_ok[0]:
                kept |= union(pending)
                version += 1
                grew()
            elif len(pending) == 1:
                c = pending[0]           # it fails on what is kept now
                if len(c) > 1:
                    queue[0:0] = [c[:len(c) // 2], c[len(c) // 2:]]
            else:
                failed = pending
            pending = []
        passing = []
        for c, ok in zip(batch, verdicts):
            if ok:
                passing.append(c)
            elif len(c) > 1:
                queue += [c[:len(c) // 2], c[len(c) // 2:]]
        if passing:
            if pending:
                pending += passing
                pending_version = -1
            else:
                pending, pending_version = passing, tested_on
    if not failed and len(pending) == 1 and pending_version == version:
        kept |= set(pending[0])            # out of time, but its own trial was on this set
        grew()
    return kept


def refine_split(path: str, project_root: str, arch: str, opt: str, workdir: str,
                 orig_cubin: str, whole: Dict[str, List[int]], *,
                 includes: Optional[List[str]] = None, extra_flags: Optional[List[str]] = None,
                 defines: Optional[List[str]] = None, only_kernels: Optional[List[str]] = None,
                 mirrors: Optional[List[tuple]] = None,
                 keep_whole: Optional[Dict[str, List[int]]] = None,
                 first_proof: Optional[Dict[str, List[int]]] = None,
                 expect_files: Optional[Dict[str, str]] = None,
                 expect_key: Optional[str] = None,
                 deadline_s: float = 600.0, cancel=None, on_wave=None,
                 **split_kw) -> dict:
    """Narrow a published build's whole set to the exact one, with trial compiles only.

    ``whole`` is the published build's whole set per project-relative file, as positions in that
    file's statement list (VerifiedTreeSplit.search["refine_from"]); every other statement was
    split in the published proof, so each trial splits them all plus a group of the whole set,
    and the halving search (_group_rescue) keeps what a trial accepted. Trials compare ELF
    sections with the path-bearing ones excused, against ``orig_cubin``, the build's original
    side. The result is saved to the kernel's salvage cache after every wave, so the next build
    proves the narrowed set (and a stopped refine resumes from where it was), and it is returned:
    the whole set left per file, whether the search finished (``exact``), and its counts. The
    caller publishes nothing: the next build's proof does.

    ``mirrors`` are the headers only nvcc reads that the build mirrored into its split tree
    (VerifiedTreeSplit.mirrors); every trial tree gets the same links, or it would not compile.
    ``keep_whole`` names the statements that stay whole in every trial (a focus, or statements
    whose split does not compile); ``first_proof`` a smaller whole set a trial of the build's
    wave already accepted, tried first. ``expect_files`` (file sha per project file) and
    ``expect_key`` (the build's salvage key) are the published build's, and a source or build
    that no longer matches them is refused with ``{"stale": why}`` and nothing saved; the save
    also re-reads the files, so a build that landed meanwhile keeps its own record.

    This runs beside a person's edits, in ``<workdir>/refine/`` and nothing else of the build's,
    so a new build of the kernel, which stops this job first, finds its own files as it left
    them. ``cancel()`` stops it between compiles; ``on_wave(whole_left)`` is told after every wave.
    """
    from .splitter import prepare_tree_split, emit_tree_split as _emit
    from .split_search import memory_record
    t0 = time.monotonic()
    root = os.path.realpath(project_root)
    includes = search_dirs(includes, root)
    cuda_arch = int("".join(c for c in arch if c.isdigit()) or "89") * 10
    # the caller's own flags, where a comma list of folders becomes one option per folder, as verify_tree takes them
    extra_flags = nvtools.split_search_lists(_vf()._apply_defines(extra_flags, defines))
    split_kw.pop("comments", None)
    prep = prepare_tree_split(path, project_root=root, arch=cuda_arch, extra_includes=includes,
                              defines=defines,
                              cancel_check=((lambda where: _check_cancel(cancel, where))
                                            if cancel is not None else None),
                              **split_kw)
    by_file = {prep.rel[fp]: [g for g, _t, _n in lst] for fp, lst in prep.targets_by_file.items()}

    def as_targets(pos_by_file: Optional[Dict[str, List[int]]]) -> set:
        return {by_file[rel][i] for rel, pos in (pos_by_file or {}).items() if rel in by_file
                for i in pos if isinstance(i, int) and 0 <= i < len(by_file[rel])}
    n = prep.num_targets
    compiler = _vf()._compiler_identity()
    key, family = _salvage_keys(prep, arch, opt, extra_flags, only_kernels, None, compiler, includes)
    sigs = _vf()._statement_sigs(prep)
    file_sha = {prep.rel[fp]: hashlib.sha256(prep.srcs[fp]).hexdigest()[:16] for fp in prep.proj_files}
    if expect_files is not None and dict(expect_files) != file_sha:
        return {"stale": "the source is not the published build's", "targets": n}
    if expect_key is not None and expect_key != key:
        return {"stale": "the build inputs are not the published build's", "targets": n}
    keep_g = as_targets(keep_whole)
    whole_g = as_targets(whole) - keep_g
    first_g = (as_targets(first_proof) - keep_g) if first_proof is not None else None
    import uuid as _uuid
    parent = os.path.join(workdir, "refine", _uuid.uuid4().hex[:8])
    os.makedirs(parent, exist_ok=True)
    osec = _vf()._read_sections(orig_cubin)
    counts = {"trials": 0, "waves": 0, "unknown": 0}

    def per_file(sel: set) -> Dict[str, List[int]]:
        return {rel: [i for i, g in enumerate(gis) if g in sel] for rel, gis in by_file.items()
                if any(g in sel for g in gis)}

    def source_unchanged() -> bool:
        try:
            return all(hashlib.sha256(_file_bytes(fp)).hexdigest()[:16] == file_sha[prep.rel[fp]]
                       for fp in prep.proj_files)
        except OSError:
            return False

    def save(left: set, exact: bool) -> bool:
        # a build that landed meanwhile owns the record: its source is not this one's
        if not source_unchanged():
            return False
        _vf()._save_salvage_cache(workdir, key, memory_record(
            per_file(left | keep_g), sigs, file_sha, exact, "split", compiler=compiler,
            refine={"trials": counts["trials"], "waves": counts["waves"],
                    "unknown": counts["unknown"], "secs": round(time.monotonic() - t0, 1)}),
            family=family, arch=arch)
        return True

    def out_of_time() -> bool:
        return time.monotonic() - t0 >= deadline_s or bool(cancel is not None and cancel())

    def trials(keeps: List[set]) -> List[Optional[bool]]:
        import concurrent.futures as _cf
        import shutil as _sh
        _check_cancel(cancel, "a refine wave")
        counts["waves"] += 1
        counts["trials"] += len(keeps)
        jobs = []
        ex = _cf.ThreadPoolExecutor(max_workers=_vf()._fast_trial_width(len(keeps)))

        def one(job):
            sd, smain = job
            if cancel is not None and cancel():
                return None
            scub = os.path.join(sd, "trial.cubin")
            rr = nvtools.compile_cubin(smain, scub, arch=arch, opt=opt,
                                       extra=_vf().shadow_include_flags(sd, root, includes)
                                       + list(extra_flags or []), cancel=cancel)
            if rr.returncode != 0:
                return None
            try:
                return _vf()._fast_trial_identical(osec, _vf()._read_sections(scub), only_kernels)
            except Exception:
                return None
        try:
            futs = []
            for i, keep in enumerate(keeps):
                sd = os.path.join(parent, f"rf_{i:04d}")
                jobs.append(sd)
                _emit(prep, shadow_dir=sd, disable=(whole_g - set(keep)) | keep_g,
                      cancel_check=((lambda where: _check_cancel(cancel, where))
                                    if cancel is not None else None))
                if mirrors:
                    _vf()._apply_mirrors(sd, [tuple(m) for m in mirrors])
                smain = os.path.join(sd, prep.rel[prep.proj_files[0]])
                futs.append(ex.submit(one, (sd, smain)))
            verdicts = [f.result() for f in futs]
        finally:
            ex.shutdown(wait=True)
            for sd in jobs:
                _sh.rmtree(sd, ignore_errors=True)
        _check_cancel(cancel, "a refine wave's verdicts")
        counts["unknown"] += sum(1 for v in verdicts if v is None)
        return verdicts

    kept: set = set()
    progress = {"kept": set(), "completed": False, "saved": False}

    def on_kept(k: set) -> None:
        # saved as it grows, so a stop keeps what was accepted and the next build proves that
        progress["kept"] = set(k)
        save(whole_g - k, False)
        if on_wave is not None:
            with contextlib.suppress(Exception):
                on_wave(per_file((whole_g - k) | keep_g))
    try:
        if first_g is not None and first_g < whole_g and trials([whole_g - first_g])[0] is True:
            # the wave's trial already accepted this smaller whole set: narrow from there
            whole_g = first_g
            on_kept(set())
        kept = _vf()._group_rescue(sorted(whole_g), trials, _vf()._fast_trial_width(len(whole_g)), out_of_time,
                             on_kept=on_kept)
        progress["completed"] = True
    finally:
        left = whole_g - (kept or progress["kept"])
        # exact only when the search ran to its end (no raise, no stop) and every verdict was
        # a real one
        exact = progress["completed"] and not out_of_time() and counts["unknown"] == 0
        progress["saved"] = save(left, exact)
        if on_wave is not None:
            with contextlib.suppress(Exception):
                on_wave(per_file(left | keep_g))
        import shutil as _sh2
        _sh2.rmtree(parent, ignore_errors=True)
    left = whole_g - kept
    return {"whole": per_file(left | keep_g), "whole_count": len(left) + len(keep_g),
            "before": len(as_targets(whole) | keep_g), "exact": exact, "saved": progress["saved"],
            "trials": counts["trials"],
            "waves": counts["waves"], "unknown": counts["unknown"],
            "secs": round(time.monotonic() - t0, 1), "targets": n}


def _prefix_sizes(k: int, slots: int) -> List[int]:
    """How many chunks of a failed group of ``k`` to try keeping: every power of two below k,
    for a conflict near the front, and lengths spread evenly up to k, for a budget that fills
    part-way. At most ``slots`` of them: the short end whole, the rest thinned evenly."""
    sizes = {1 << i for i in range(k.bit_length())}
    sizes |= {(k * i) // (slots + 1) for i in range(1, slots + 1)}
    sizes = sorted(z for z in sizes if 0 < z < k)
    if len(sizes) <= slots:
        return sizes
    head, tail = sizes[:slots // 2], sizes[slots // 2:]
    room = slots - len(head)
    return head + [tail[(len(tail) * i) // room] for i in range(room)]


def _proof_hints(rep: "EquivReport") -> dict:
    """The scheduling hints one trial teaches the next build (never proof state): did this
    shape need the self-witness compile (the modid-hash proof needs none)."""
    return {"witness_seen": rep.nondet_proof == "self-witness"}


def _salvage_cache_path(tmp: str) -> str:
    return os.path.join(tmp, "salvage_cache.json")


# Entries a workdir keeps (the newest win): one per arch and focus a target is built with, so a
# GPU switch and back finds its own verdicts instead of overwriting the other arch's.
_SALVAGE_KEEP = 8


def _salvage_entries(tmp: str) -> Dict[str, dict]:
    """The workdir's salvage entries by key; an older build's one-entry file reads as one."""
    try:
        with open(_salvage_cache_path(tmp)) as f:
            d = json.load(f)
    except (OSError, ValueError):
        return {}
    if not isinstance(d, dict):
        return {}
    if isinstance(d.get("entries"), dict):
        return {k: v for k, v in d["entries"].items() if isinstance(v, dict)}
    return {d["key"]: d} if isinstance(d.get("key"), str) else {}


def _salvage_seq(entry: dict) -> int:
    """An entry's place in save order; 0 for one without a usable number (an older file, or junk)."""
    n = entry.get("seq")
    return n if isinstance(n, int) and not isinstance(n, bool) else 0


def _load_salvage_cache(tmp: str, key: str) -> dict:
    """Best-effort per-workdir salvage memory: it only orders trials."""
    return dict(_salvage_entries(tmp).get(key) or {})


def _sibling_salvage_cache(tmp: str, family: str, key: str) -> dict:
    """The newest entry of the same build on another arch, or {}. It carries no file hashes:
    statement positions belong to one arch (an ``#if __CUDA_ARCH__`` changes a file's statement
    list under the same bytes), so every file maps its verdicts by statement signature."""
    found = [v for k, v in _salvage_entries(tmp).items() if k != key and v.get("family") == family]
    if not found:
        return {}
    entry = dict(max(found, key=_salvage_seq))
    entry.pop("files", None)
    return entry


def _save_salvage_cache(tmp: str, key: str, data: dict, family: Optional[str] = None,
                        arch: Optional[str] = None) -> None:
    mine = "." + os.path.basename(_salvage_cache_path(tmp)) + "."
    try:
        # the lock keeps two writers from each dropping the entry the other just added
        with _rio.locked(os.path.join(tmp, ".salvage_cache"), mkdir=False):
            for left in os.listdir(tmp):
                # a writer killed before its rename: under the lock no live one has a temp
                if (left.startswith(".salvage_cache.") and left.endswith(".part")) \
                        or (left.startswith(mine) and _rio.is_temp_name(left)):
                    with contextlib.suppress(OSError):
                        os.unlink(os.path.join(tmp, left))
            entries = _salvage_entries(tmp)
            seq = 1 + max((_salvage_seq(v) for v in entries.values()), default=0)
            entries[key] = {"key": key, **data, "family": family, "arch": arch, "seq": seq}
            kept = sorted(entries.items(), key=lambda kv: _salvage_seq(kv[1]))[-_SALVAGE_KEEP:]
            _rio.atomic_write_json(_salvage_cache_path(tmp), {"entries": dict(kept)}, mode=0o644,
                                   fsync=False)
    except (OSError, TypeError, ValueError):
        pass                               # advisory cache — never fatal
