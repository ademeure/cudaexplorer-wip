"""The proofs a build runs: :func:`split_verified` for one file and :func:`split_tree_verified` for a
project, whose run (``_TreeVerifyRun``) splits the tree, compiles both sides through one proof link,
proves them identical and salvages a split that is not. Also the linked split a phase A shares, the
mirrors of files the line table misreads, and the verbatim result. verify.py re-exports every name
here.

Tests patch some of these names on verify.py, so the code here reads each name a test patches
(``compile_linked_pair``, ``make_modid_witness``, ``point_proof_link``, ``remembered_unsplit``,
``tiers``, ``verify_equivalence``, ``_compiler_identity``, ``_fast_trial_identical``,
``_load_salvage_cache``, ``_read_sections``, ``_save_salvage_cache``, ``_sibling_salvage_cache``,
``_split_tree_verified``, ``_statement_sigs``, ``_take_phase_a_original``) through :func:`_vf` when it
runs.
"""
from __future__ import annotations

import contextlib
import glob
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from rsi_core import io as _rio
from rsi_core import nvdisasm as _nvd
from rsi_core import serve_mode

from . import nvtools, stages, toolbox
from .clang_setup import defines_to_flags
from .splitter import real_dirs, split_source
from .split_search import memory_record, seed_outcome, seed_plan, targets_at_errors
from .proof_link import (BuildCancelled, PendingOriginal, _check_cancel, early_flip_refusal,
                         linked_search_flags, mint_proof_link, original_ptx, release_proof_link,
                         search_dirs, sweep_stale_proof_links)
from .operation_budget import ToolFailure, ToolTimeout
from .shadow_reader import _ShadowReaderGuard
from .verify_directives import _directives_of, _file_bytes, _line_names_a_file
from .verify_equiv import EquivReport, _start_warm_up, _verified_note, _warm_original_side
from .verify_salvage import _proof_hints, _salvage_keys


def _vf():
    """verify.py, looked up when called, so that a test's patch of a name there reaches the code here."""
    from . import verify
    return verify


def _apply_defines(base_flags: Optional[List[str]], defines: Optional[List[str]]) -> List[str]:
    """``base_flags`` with the ``defines`` ``-D`` set as the AUTHORITATIVE one."""
    base = list(base_flags or [])
    flags = defines_to_flags(defines)
    if not flags:
        return base
    names = {f[2:].split("=", 1)[0] for f in flags}

    def _collides(b) -> bool:
        # a comma-grouped base flag (-DX=2,Y=3) defines several macros: dropping it would
        # lose the others, so only a single-macro -D is replaced
        if not (isinstance(b, str) and b.startswith("-D")) or "," in b:
            return False
        return b[2:].split("=", 1)[0] in names
    return [b for b in base if not _collides(b)] + flags


def _fast_trial_width(n_jobs: int) -> int:
    """How many trial compiles run at once: the cores the one-minute load leaves free, bounded by
    the container's memory headroom at one whole-TU compiler each, at most 24 and never more
    than ``n_jobs`` (split_search.width_for). KSCOPE_FAST_TRIAL_JOBS overrides it (1 to 64)."""
    from rsi_core import proc as _rproc
    from .split_search import width_for
    cores = _rproc.effective_cpu_count()
    load1 = None
    if cores >= _rproc.affinity_cpus():
        # the box is ours: its load says how many cores are free; a CPU quota's cores are
        # the container's own, and the box's load is other containers' work
        try:
            load1 = os.getloadavg()[0]
        except OSError:
            load1 = None
    try:
        headroom = _rproc.container_headroom_bytes()
    except Exception:
        headroom = None
    return width_for(n_jobs, cores, load1, headroom, env=os.environ.get("KSCOPE_FAST_TRIAL_JOBS"))


def _take_phase_a_original(adopt_orig, dest: str, cancel) -> bool:
    """The original side of a build that runs no proof beside a phase A (the manual side build):
    phase A's own compile of the original. ``adopt_orig(until=cancel)`` waits until phase A's
    compile has returned and recorded its inputs, or until the cancel, and answers phase A's cubin
    once it passes the checks the proof's adoption makes. That cubin is copied whole over ``dest``
    in one rename (a build file: unflushed). Its kept PTX stays beside it, for the proof's adoption
    to move (proof_link.compile_linked_pair). -> whether it was taken. False when phase A recorded
    no original (its compile failed, or it ended before recording one), the record fails those
    checks or cannot be read, the copy failed, or the wait was cancelled. The caller checks its
    cancel next, and otherwise compiles the original itself."""
    try:
        cubin, _why = adopt_orig(until=cancel)
    except Exception:
        return False
    if not cubin:
        return False
    try:
        with _rio.atomic_path(dest, fsync=False) as tmp:
            shutil.copyfile(cubin, tmp)
    except OSError:
        return False
    return True


def _file_sha(path: Optional[str]) -> Optional[str]:
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except (OSError, TypeError):
        return None


def _tree_digest(tree: str) -> Optional[str]:
    """The sha256 of every file under ``tree``, with its path, in a fixed order; None when one
    cannot be read."""
    h = hashlib.sha256()
    for top, dirs, names in os.walk(tree):
        dirs.sort()
        for n in sorted(names):
            p = os.path.join(top, n)
            sha = _file_sha(p)
            if sha is None:
                return None
            h.update(os.path.relpath(p, tree).encode() + b"\0" + sha.encode() + b"\n")
    return h.hexdigest()


def _reads_hidden_options(argv: List[str]) -> bool:
    """Whether nvcc reads options from somewhere no key can follow: an options file, which may
    name further options files, or nvcc's environment flags, which may name one."""
    return (any(a in ("-optf", "--options-file") or a.startswith(("-optf=", "--options-file="))
                for a in argv)
            or bool(os.environ.get("NVCC_PREPEND_FLAGS") or os.environ.get("NVCC_APPEND_FLAGS")))


def _linked_split_key(spell_main: str, spell_extra: List[str], arch: str, opt: str,
                      tree: str) -> Optional[tuple]:
    """What one split compile through the link reads besides the files the original's adoption
    re-reads: its argv and every file of the split tree. None when a file cannot be read, and
    whenever nvcc also reads hidden options (_reads_hidden_options), so nothing is kept or taken."""
    if _reads_hidden_options(list(spell_extra)):
        return None
    digest = _tree_digest(tree)
    return None if digest is None else (spell_main, tuple(spell_extra), arch, opt, digest)


class LinkedSplit:
    """A manual build's split, compiled through its proof link by the side build, for the
    upgrade's proof to take instead of compiling it again (PhasedBuild owns one per build).

    The flip rule. Three compiles read through the build's link: phase A's compile of the
    original (pointed at the original tree once, before it starts), the side build's split
    compile, and the upgrade's proof. The proof never overlaps the side build, because the
    upgrade joins the side build before its phase B starts. So the side build may point the link
    at the split tree only once phase A no longer reads through it: ``link_free()``, true once
    phase A has recorded its compile of the original, a failed one included
    (PhasedBuild._original_recorded). After that phase A reads no source through the link: its
    PTX compile and dependency scan use the plain path, its artifact stage respells every path
    under the link as the original tree's before reading it (pipeline._build_artifact_unsplit),
    and it never points the link again. The side build compiles nothing, its PTX reader
    included, until phase A has recorded that compile or ended (_take_phase_a_original), so the
    rule holds when its split compile starts. It takes phase A's original when that passes the
    adoption's checks, and otherwise compiles its own unless it was cancelled. A phase A that
    ended without recording its compile (a cancel, or an exception before the record, in its
    dependency scan or its hashing say) never frees the link: the side build then compiles the
    plain spelling, which is never kept, and the upgrade compiles its own split.

    The claim. The upgrade stops the side build before its phase B starts. The side build
    compiles through the link (``compiling``) only where the proof could take that compile: the
    tree the proof tries first, beside phase A's original, with no hidden options, and not the
    original's own bytes (_split_tree_verified's skip mode, ``takeable``). So the upgrade first
    lets that compile end (``claim``), and the side build stops right after it rather than build
    a view the proof replaces. The proof then takes it when it succeeded and nothing it read has
    changed. No clock bounds that wait: it ends when the compile ends, or on the upgrade's
    cancel, its build's cancel or a newer edit's stamp (``external_cancel``, where the serve sets
    one), and the upgrade op's own deadline kills the worker it waits in. The upgrade ends its
    claim on every exit (``release``). A side build anywhere else is cancelled at once.

    The take. The proof takes the kept cubin only right after it adopted phase A's original,
    which re-read every input of the translation unit (the main source and the nvcc -M closure)
    and found it unchanged, and only when it would run the very same compile: the same argv (the
    link's spelling, the flags, arch and opt) and every file of the split tree unchanged, with
    no options file and no nvcc environment flags, whose contents no key can follow
    (``_linked_split_key``), and the cubin and PTX the side build wrote still the bytes it
    wrote. nvcc is deterministic for identical inputs and argv, and the proof still compares the
    split with the original as before. The record is spent once taken."""

    def __init__(self, link_free: Callable[[], bool]):
        self.link_free = link_free
        self._lock = threading.Lock()
        self._held = None
        # clear while the side build compiles its split through the link (compiling)
        self._idle = threading.Event()
        self._idle.set()
        # the upgrade waits for that compile (claim), so the side build stops after it, until the
        # upgrade ends (release)
        self.claimed = False

    @contextlib.contextmanager
    def compiling(self):
        """Around the side build's split compile through the link and its keep, which ``claim``
        waits for."""
        self._idle.clear()
        try:
            yield
        finally:
            self._idle.set()

    def claim(self, until: Callable[[], bool]) -> bool:
        """The upgrade's, before it cancels the side build: wait for a split compile through the
        link that runs now to end rather than be killed by that cancel, and have the side build
        stop right after it (``claimed``) -> whether none runs now. False means ``until()`` came
        true first, which the wait asks every 50 ms."""
        self.claimed = True
        while not self._idle.wait(0.05):
            if until():
                return False
        return True

    def release(self) -> None:
        """The upgrade's, on its every exit: from here a side build that still runs stops after
        its compile only when it is cancelled."""
        self.claimed = False

    def keep(self, key: Optional[tuple], cubin: str, ptx: Optional[str], result) -> None:
        if key is None:
            return
        held = (key, cubin, _file_sha(cubin), ptx, _file_sha(ptx) if ptx else None, result)
        with self._lock:
            self._held = held

    def take(self, key: Callable[[], Optional[tuple]], cubin: str, ptx: Optional[str]):
        """The kept compile's result when ``key()`` (asked only while a compile is kept, since it
        hashes the tree) is the one it was compiled under and its files are unchanged, or None
        (the proof compiles)."""
        with self._lock:
            held = self._held
        if held is None:
            return None
        k, path, sha, p_ptx, ptx_sha, result = held
        if (path, p_ptx) != (cubin, ptx) or sha is None or _file_sha(path) != sha:
            return None
        if ptx and (ptx_sha is None or _file_sha(ptx) != ptx_sha):
            return None
        if k != key():                          # last: it hashes the whole split tree
            return None
        with self._lock:
            if self._held is not held:
                return None
            self._held = None
        stages.note(split_compile="taken from the side build's identical compile")
        return result


@dataclass
class VerifiedSplit:
    """A split whose machine-code equivalence to the original has been checked."""
    output_src: str
    output_path: Optional[str]
    parts: list
    verified: bool
    arch: str
    note: str
    stmts_split: int
    num_targets: int


def split_verified(path: str, output_path: Optional[str] = None, arch: str = "sm_89",
                   opt: str = "-O3", workdir: Optional[str] = None,
                   includes: Optional[List[str]] = None,
                   extra_flags: Optional[List[str]] = None,
                   defines: Optional[List[str]] = None,
                   only_kernels: Optional[List[str]] = None,
                   **split_kw) -> VerifiedSplit:
    """Split, prove the full result, salvage safe statements, or return the file unchanged;
    a missing toolchain or broken original gives an explicitly unverified result."""
    tmp = workdir or tempfile.mkdtemp(prefix="lis_sv_")
    os.makedirs(tmp, exist_ok=True)
    # libclang's __CUDA_ARCH__ comes from the GPU arch; split_kw must not contain 'arch'
    cuda_arch = int("".join(c for c in arch if c.isdigit()) or "89") * 10
    split_kw.pop("arch", None)
    extra: List[str] = []
    for d in (includes or []):
        extra += ["-I", d]
    # the caller's own flags, where a comma list of folders becomes one option per folder
    extra += nvtools.split_search_lists(_apply_defines(extra_flags, defines))
    # the split is written at the original's basename so both sides share one argv
    proof_link = mint_proof_link(tmp)
    sweep_stale_proof_links(tmp, keep=proof_link)
    try:
        sv_orig_root = os.path.dirname(os.path.realpath(path))
        sv_split_root = os.path.join(tmp, "single")
        os.makedirs(sv_split_root, exist_ok=True)
        sv_rel = os.path.basename(path)
        try:
            os.unlink(os.path.join(tmp, "orig.cubin"))   # never a stale orig
        except OSError:
            pass

        def _write(src: str):
            if output_path:
                os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
                with open(output_path, "w") as f:
                    f.write(src)
        if not nvtools.have_toolchain():
            r = split_source(path, arch=cuda_arch, extra_includes=includes,
                             defines=defines, **split_kw)
            _write(r.output_src)
            return VerifiedSplit(r.output_src, output_path, [p.to_dict() for p in r.parts],
                                 False, arch, "toolchain unavailable; split NOT verified",
                                 r.stmts_transformed, r.num_targets)

        def trial(disable):
            r = split_source(path, disable=disable, arch=cuda_arch,
                             extra_includes=includes, defines=defines, **split_kw)
            scu = os.path.join(sv_split_root, sv_rel)
            with open(scu, "w") as f:
                f.write(r.output_src)
            spell_main, spell_extra, r1, r2 = _vf().compile_linked_pair(
                proof_link, sv_orig_root, sv_split_root, sv_rel,
                arch=arch, opt=opt, base_extra=extra,
                oc=os.path.join(tmp, "orig.cubin"),
                sc=os.path.join(tmp, "split.cubin"),
                reuse_orig=True)
            if r1 is not None and r1.returncode != 0:
                repf = EquivReport(arch=arch, identical=False)
                repf.orig_error = nvtools.clip_stderr(r1.stderr, 2000, 800)
                return r, repf
            rep = _vf().verify_equivalence(spell_main, spell_main, arch=arch, opt=opt,
                                     workdir=tmp, extra=spell_extra,
                                     extra_split=spell_extra, reuse_orig=True,
                                     split_result=r2,
                                     pre_witness=(lambda:
                                                  _vf().point_proof_link(proof_link,
                                                                   sv_orig_root)),
                                     modid_witness=_vf().make_modid_witness(
                                         proof_link, sv_split_root, sv_rel,
                                         spell_main, spell_extra, arch, opt,
                                         tmp),
                                     only_kernels=only_kernels)
            return r, rep
        r, rep = trial(set())
        n = r.num_targets
        if rep.orig_error:
            # the original does not compile: nothing can be proven, so emit it unchanged
            orig = open(path).read()
            _write(orig)
            return VerifiedSplit(orig, output_path, [], False, arch,
                                 "original does not compile; returned unchanged, "
                                 "NOT verified: " + rep.orig_error[-500:], 0, n)
        if rep.identical:
            _write(r.output_src)
            return VerifiedSplit(r.output_src, output_path, [p.to_dict() for p in r.parts],
                                 True, arch,
                                 f"all {r.stmts_transformed} statement(s) split; "
                                 + _verified_note(rep),
                                 r.stmts_transformed, n)
        # fallback: split only individually SASS-safe statements
        safe = set()
        for i in range(n):
            ri, repi = trial(set(range(n)) - {i})
            if repi.identical:
                safe.add(i)
        rf, repf = trial(set(range(n)) - safe)
        if repf.identical:
            _write(rf.output_src)
            return VerifiedSplit(rf.output_src, output_path, [p.to_dict() for p in rf.parts],
                                 True, arch,
                                 f"{rf.stmts_transformed}/{n} statement(s) split; "
                                 f"{n - len(safe)} left unsplit (tracking-only) to "
                                 "preserve identical machine code; "
                                 + _verified_note(repf),
                                 rf.stmts_transformed, n)
        # last resort: the original unchanged
        orig = open(path).read()
        _write(orig)
        return VerifiedSplit(orig, output_path, [], True, arch,
                             "no machine-code-identical split found; returned "
                             "original unchanged",
                             0, n)
    finally:
        release_proof_link(proof_link)




def shadow_include_flags(shadow_dir: str, project_root: str,
                         includes: Optional[List[str]] = None) -> List[str]:
    """Shadow-first include flags: project headers must resolve through the shadow, or the
    proof compiles the original twice."""
    root = os.path.realpath(project_root)
    flags: List[str] = []
    for d in (includes or []):
        rd = os.path.realpath(d)
        if rd == root or rd.startswith(root + os.sep):
            sd = (shadow_dir if rd == root
                  else os.path.join(shadow_dir, os.path.relpath(rd, root)))
            flags += ["-I", sd]
        flags += ["-I", d]
    return flags


def tree_copy(root: str, main: str, includes: List[str], dest: str) -> Tuple[str, List[str]]:
    """The project tree ``root`` copied to ``dest`` -> ``(main's place in the copy, free for the
    caller's text; includes, those under root moved into the copy, in their order)``. A text
    compiled there resolves its includes as the build of ``main`` did: quoted ones beside the main
    first, angle ones only through the dirs. ``dest`` is cleared first, never through a link
    planted there; OSError when the copy cannot be made."""
    root = os.path.realpath(root)
    rel = os.path.relpath(os.path.realpath(main), root)
    if rel.split(os.sep, 1)[0] == os.pardir:       # "..m.cu" is a name, ".." escapes
        raise OSError(f"{main} does not lie in the tree {root}")
    if os.path.islink(dest):
        os.unlink(dest)
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(root, dest, symlinks=True)
    at = os.path.join(dest, rel)
    if os.path.lexists(at):
        os.unlink(at)
    return at, into_copy(root, dest, includes)


def into_copy(root: str, dest: str, dirs: List[str]) -> List[str]:
    """``dirs`` with each one under the tree ``root`` moved to its place in ``dest``, a copy of
    the tree, in their order; the others as they are."""
    root = os.path.realpath(root)
    out = []
    for d in dirs:
        rd = os.path.realpath(d)
        under = rd == root or rd.startswith(root + os.sep)
        out.append(os.path.normpath(os.path.join(dest, os.path.relpath(rd, root))) if under else d)
    return out


@dataclass
class VerifiedTreeSplit:
    """A shadow-tree split whose machine-code equivalence was checked."""
    files: List[dict]            # [{"path","orig_source","split_source"}], main first
    shadow_dir: str
    project_root: str
    output_src: str              # main file's split source (legacy single-file view)
    parts: list                  # part dicts (each carries "file")
    verified: bool
    arch: str
    note: str
    stmts_split: int
    num_targets: int
    notes: List[str] = field(default_factory=list)
    parse_mode: str = ""
    # kernel-scoped verification: the mangled symbols `verified` covers; None = whole TU
    scope: Optional[List[str]] = None
    # the final verify pair, set exactly when current, so build_artifact can reuse it
    # instead of recompiling (~2 full-TU compiles on llm.c)
    orig_cubin: Optional[str] = None
    split_cubin: Optional[str] = None
    # False when a concurrent reader saw a tree a later re-emit replaced: redo that read
    shadow_reader_valid: bool = True
    split_ptx: Optional[str] = None  # frontend output of that same final cubin
    # statements kept whole, replayed by the CUDA trace
    reverted: List[dict] = field(default_factory=list)
    reverted_sha256: Dict[str, str] = field(default_factory=dict)
    # the whole stderr of the proof's original-side compile when it failed twice in a row with a
    # compiler diagnostic: the user's source does not compile, and build_artifact answers with
    # this text instead of compiling the original again
    orig_stderr: Optional[str] = None
    # what the split search did and what is left for the background refine (split_search):
    # state ("exact", "refining" or "searching"), the whole set, the wave's size and seconds
    search: Optional[dict] = None
    # the headers only nvcc reads that the proof mirrored into the split tree (source path,
    # project-relative name), which the background refine mirrors into its trial trees too
    mirrors: List[tuple] = field(default_factory=list)
    # the split tree was the original's bytes, so no identity proof ran (EquivReport.same_tree)
    same_tree: bool = False
    # a quick build's one compile of the all-split tree, read only for its line table; None when
    # that compile failed (pipeline_rows.quick_rows)
    attr_cubin: Optional[str] = None
    # the claimed files whose code attr_cubin's compile read from the original, not their split copy
    attr_misread: List[str] = field(default_factory=list)


def split_tree_verified(path: str, project_root: Optional[str] = None,
                        shadow_dir: Optional[str] = None, arch: str = "sm_89",
                        opt: str = "-O3", workdir: Optional[str] = None,
                        includes: Optional[List[str]] = None,
                        extra_flags: Optional[List[str]] = None,
                        defines: Optional[List[str]] = None,
                        salvage: str = "files",
                        focus_files: Optional[List[str]] = None,
                        only_kernels: Optional[List[str]] = None,
                        prefetch_also: Optional[Dict[str, list]] = None,
                        on_shadow_ready=None,
                        adopt_orig=None,
                        cancel=None,
                        on_parts_ready=None,
                        skip_identity: bool = False,
                        proof_link: Optional[str] = None,
                        split_ptx: Optional[str] = None,
                        on_orig_cubin=None,
                        on_orig_failed=None,
                        **split_kw) -> VerifiedTreeSplit:
    """Split and prove the whole project closure through one shared link. Early callbacks
    see unproven results; manual, quick and off modes run no proof. ``on_orig_failed(result)`` hears, on
    the compile thread, that the early original-side compile failed by nvcc's own exit."""
    # every exit joins or kills the reader before a retry rewrites the tree
    guard = _ShadowReaderGuard(on_shadow_ready)
    guard._lis_warm = []            # the original's warm-up threads, which the exit below may join
    # a caller-owned link (PhasedBuild) is the caller's to release
    _own_link = None
    if proof_link is None:
        tmp = workdir or tempfile.mkdtemp(prefix="lis_svt_")
        proof_link = _own_link = mint_proof_link(tmp)
    try:
        # the original's warm-ups, which the exit below joins, stop at the build's cancel
        with toolbox.op_cancel(cancel):
            vs = _vf()._split_tree_verified(
                path, project_root=project_root, shadow_dir=shadow_dir, arch=arch,
                opt=opt, workdir=workdir, includes=includes,
                extra_flags=extra_flags, defines=defines,
                salvage=salvage,
                focus_files=focus_files,
                only_kernels=only_kernels,
                prefetch_also=prefetch_also, adopt_orig=adopt_orig,
                cancel=cancel, _guard=guard, on_parts_ready=on_parts_ready,
                skip_identity=skip_identity, proof_link=proof_link,
                split_ptx=split_ptx, on_orig_cubin=on_orig_cubin,
                on_orig_failed=on_orig_failed, **split_kw)
        # verbatim and quick prove no kernel and serve nvcc's compile of all
        no_proof = split_kw.get("verbatim") or split_kw.get("quick")
        vs.scope = list(only_kernels) if only_kernels and not no_proof else None
        return vs
    except BaseException as exc:
        guard.abort(exc)
        raise
    finally:
        # a pending original no trial joined: stop it before the link goes
        pending = getattr(guard, "_lis_original", None)
        guard._lis_original = None
        if pending is not None:
            pending.abort()
        # The original's warm-up writes the door's store. Into one kernel's store
        # (rsi_core.nvdisasm.session_tree_store) it must end inside the build, or it writes that
        # store after the op, and after the kernel's delete makes it again. The original's
        # compile has ended by now (a trial joined it, or the abort above waited for it), so a
        # warm-up its end starts is in the list. The box-wide store keeps a late pass, so a build
        # into it returns without waiting.
        warm, guard._lis_warm = getattr(guard, "_lis_warm", None) or [], []
        if warm:
            if _nvd.session_tree_store() is not None:
                for t in warm:
                    t.join()
        if _own_link is not None:
            release_proof_link(_own_link)
        # bank this build's xform cache for the next build (advisory); a verbatim build, which
        # seeded nothing, banks nothing either: its cache holds only statements kept whole
        prep = None
        try:
            prep = getattr(guard, "_lis_prep", None)
            if prep is not None and not split_kw.get("verbatim"):
                from .splitter import harvest_xf_reuse
                harvest_xf_reuse(prep)
        except Exception:
            pass
        finally:
            # Release the TU and its cursors on every exit, so the next reparse cannot race live
            # AST handles and reference counting frees the TU (TreeSplitPrep.release).
            guard._lis_prep = None
            if prep is not None:
                prep.release()
            prep = None


def _tree_in_child(emit, tmp: str, cancel):
    """``emit()``, a quick build's parse and its emit of the all-split tree, run in a child forked for it, which
    answers the emit's TreeSplitResult as plain JSON (rsi_core.speculate.json_in_child). A guest build's worker runs
    no libclang over a visitor's source in its own process, so a parser that source took over can change nothing the
    worker keeps for later visitors (docs/VISITOR_PREVIEW.md "Compile only"). The child keeps nothing, as the build
    does, in a memo scope of its own, whose temporary tree is in the build's directory ``tmp``, so it goes with the
    build even when the child is killed. Raises BuildCancelled once ``cancel`` says so, which kills the child, and
    RuntimeError when the child gave no answer."""
    from dataclasses import asdict
    from rsi_core.speculate import json_in_child
    from .split_nodes import Part
    from .splitter import TreeFile, TreeSplitResult

    def in_child():
        tempfile.tempdir = tmp
        with serve_mode.local_memo_scope(None, 0):
            return asdict(emit())
    got = json_in_child(in_child, stop=cancel)
    if got is None:
        _check_cancel(cancel, "the split's parse")
        raise RuntimeError("the split's parse, in a process of its own, gave no answer")
    return TreeSplitResult(**dict(got, files=[TreeFile(**f) for f in got["files"]],
                                  parts=[Part(**p) for p in got["parts"]]))


class _FastWave:
    """In-flight parallel fast-trial compile batch shared by :class:`_TreeVerifyRun`."""

    def __init__(self, ex, futs, jobs, emits, cancel, wave_abort: threading.Event):
        self.ex, self.futs, self.jobs, self.emits = ex, futs, jobs, emits
        self.cancel = cancel
        self.wave_abort = wave_abort
        self.done = False
        self.verdicts: List[Optional[bool]] = []

    def result(self) -> List[Optional[bool]]:
        if self.done:
            return self.verdicts
        try:
            self.verdicts = [f.result() for f in self.futs]
        finally:
            self.done = True
            self.ex.shutdown(wait=True)
            for sd in self.jobs:
                shutil.rmtree(sd, ignore_errors=True)
        # Never record a cancelled compile's verdict as a divergence.
        _check_cancel(self.cancel, "a fast-trial batch's verdicts")
        return self.verdicts

    def discard(self) -> None:
        """Stop waiting on an unneeded wave and remove its trees once compiles end."""
        self.wave_abort.set()
        with contextlib.suppress(BaseException):
            self.result()


class _TreeVerifyRun:
    """Orchestrates verified tree split, original proof compile, salvage search, and verdict publishing."""

    def __init__(
        self,
        path: str,
        project_root: Optional[str],
        shadow_dir: Optional[str],
        arch: str,
        opt: str,
        workdir: Optional[str],
        includes: Optional[List[str]],
        extra_flags: Optional[List[str]],
        defines: Optional[List[str]],
        focus_files: Optional[List[str]],
        only_kernels: Optional[List[str]],
        prefetch_also: Optional[Dict[str, list]],
        adopt_orig,
        cancel,
        guard: Optional[_ShadowReaderGuard],
        on_parts_ready,
        skip_identity: bool,
        proof_link: Optional[str],
        split_ptx: Optional[str],
        on_orig_cubin,
        on_orig_failed,
        linked_split: Optional[LinkedSplit],
        verbatim: bool,
        quick: bool,
        compiled_original: Optional[str],
        original_ready,
        original_listed,
        split_kw: dict,
        preview=None,
    ):
        from .splitter import emit_tree_split as _emit_tree_split
        from .splitter import prepare_tree_split, seed_xf_cache

        self._emit_tree_split_fn = _emit_tree_split
        self._prepare_tree_split_fn = prepare_tree_split
        self._seed_xf_cache_fn = seed_xf_cache

        if guard is None:
            guard = _ShadowReaderGuard(None)
            guard._lis_warm = []
        self.guard = guard
        self.path = path
        self.arch = arch
        self.opt = opt
        self.focus_files = focus_files
        self.only_kernels = only_kernels
        self.adopt_orig = adopt_orig
        self.cancel = cancel
        self.skip_identity = skip_identity
        self.split_ptx = split_ptx
        self.on_orig_cubin = on_orig_cubin
        self.on_orig_failed = on_orig_failed
        self.linked_split = linked_split
        self.verbatim = verbatim
        self.quick = quick
        self.compiled_original = compiled_original
        self.original_ready = original_ready
        self.original_listed = original_listed
        # nvrtc_preview.Preview: NVRTC's view of the first split tree, ahead of nvcc's
        self.preview_once = preview
        self.defines = defines

        self.tmp = workdir or tempfile.mkdtemp(prefix="lis_svt_")
        os.makedirs(self.tmp, exist_ok=True)
        self.shadow = shadow_dir or os.path.join(self.tmp, "shadow")
        _clear_earlier_writes(self.shadow)
        self.root = os.path.realpath(project_root or os.path.dirname(os.path.abspath(path)))
        self.includes = search_dirs(includes, self.root)
        self.cuda_arch = int("".join(c for c in arch if c.isdigit()) or "89") * 10
        split_kw.pop("arch", None)
        self.emit_comments = split_kw.pop("comments", True)
        self.split_kw = split_kw

        # the caller's own flags, where a comma list of folders becomes one option per folder
        self.extra_flags = nvtools.split_search_lists(_apply_defines(extra_flags, defines))
        orig_extra: List[str] = []
        for d in self.includes:
            orig_extra += ["-I", d]
        orig_extra += list(self.extra_flags or [])
        self.orig_extra = orig_extra

        if proof_link is None:
            proof_link = mint_proof_link(self.tmp)
        self.proof_link = proof_link
        sweep_stale_proof_links(self.tmp, keep=proof_link)
        try:
            self.proof_main_rel = os.path.relpath(os.path.realpath(path), self.root)
        except ValueError:
            self.proof_main_rel = os.path.basename(path)
        _vf().point_proof_link(proof_link, self.root)
        self.proof_extra = linked_search_flags(orig_extra, self.root, proof_link, self.includes)

        self.original_cubin = os.path.join(self.tmp, "orig.cubin")
        for stale in (self.original_cubin, original_ptx(self.original_cubin)):
            if compiled_original is None or os.path.realpath(stale) != os.path.realpath(compiled_original):
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(stale)

        self.mirrors: List[tuple] = []
        self.mirror_note: List[str] = []
        self.mirror_tried = False
        self.listed: set = set()
        self.emit_cc = (lambda where: _check_cancel(cancel, where)) if cancel is not None else None
        self.shadow_superseded = guard.superseded
        self.shadow_started = guard.started
        self.last_disable: set = set()
        self.held_back = False
        self.search: Optional[dict] = None
        # the split-tree compiles this build started, its trials and fast waves together (split_search "compiles",
        # which the page's build tooltip shows)
        self.compiles = 0
        self.pending: Optional[dict] = None
        self.kept_whole: set = set()
        self.parts_once = on_parts_ready
        self.also_once = prefetch_also
        self.orig_once = None
        self.orig_ready = threading.Event()
        self.orig_res = None
        self.orig_fail = None
        self.split_fail = None
        self.trial_errors: Dict[int, str] = {}
        self.wave_abort = threading.Event()
        self.focus_note = ""
        self.hint_wit = False
        self.initial_disable: set = set()
        self.prep = None
        self.by_file_now: Dict[str, List[int]] = {}
        self.targets_by_rel: Dict[str, List[Tuple[int, int, int]]] = {}
        self.sigs_now = {}
        self.file_sha = {}
        self.compiler = ""
        self.cache_key = ""
        self.family = ""
        self.cache = {}
        self.borrowed = {}
        self.warm = {}

    def _emit_tree_split(self, *args, **kw):
        r_e = self._emit_tree_split_fn(*args, **kw)
        tree = kw.get("shadow_dir")
        if tree == self.shadow:
            new = [f.path for f in r_e.files if f.path not in self.listed]
            if new and _note_written(self.shadow, new):
                self.listed.update(new)
        if self.mirrors and tree:
            _apply_mirrors(tree, self.mirrors)
        r_e.notes.extend(self.mirror_note)
        return r_e

    def _prepare(self):
        prep = self._prepare_tree_split_fn(
            self.path, project_root=self.root, arch=self.cuda_arch,
            extra_includes=self.includes, defines=self.defines,
            cancel_check=((lambda where: _check_cancel(self.cancel, where))
                          if self.cancel is not None else None),
            **self.split_kw)
        self.guard._lis_prep = prep
        return prep

    def _probe_repeats_failure(self, first, main_src: str, stopped) -> bool:
        """Confirm a failed original compile via an isolated proof link to filter transient EIO."""
        probe = out = None
        try:
            probe = mint_proof_link(os.path.dirname(self.proof_link), unique_only=True)
            _vf().point_proof_link(probe, self.root)
            out = os.path.join(self.tmp, ".orig-probe-%s.cubin" % os.path.basename(probe))
            rp = nvtools.compile_cubin(
                os.path.join(probe, self.proof_main_rel), out, arch=self.arch, opt=self.opt,
                extra=linked_search_flags(self.orig_extra, self.root, probe, self.includes),
                cancel=stopped)
        except (ToolTimeout, BuildCancelled, OSError):
            return False
        except ToolFailure as e:
            cause = e.__cause__
            if cause is not None and not isinstance(
                    cause, (OSError, subprocess.TimeoutExpired, UnicodeError)):
                stages.note(confirm_probe_error=f"{type(cause).__name__}: {cause}"[:300])
            return False
        finally:
            if out is not None:
                with contextlib.suppress(OSError):
                    os.unlink(out)
            if probe is not None:
                release_proof_link(probe)
        if stopped() or _failed_stderr(rp) is None:
            return False
        mine = nvtools.located_diagnostics(first.stderr)
        seen = nvtools.located_diagnostics(
            (rp.stderr or "").replace(probe.rstrip(os.sep) + os.sep,
                                      self.proof_link.rstrip(os.sep) + os.sep))
        return bool(mine) and seen == mine

    def _start_original_and_prepare(self):
        """Launch early-overlap original compile beside libclang parsing when full verify runs."""
        original_result = original_pending = None
        if nvtools.have_toolchain() and self.adopt_orig is None and not self.skip_identity:
            import concurrent.futures as _cf
            from contextvars import copy_context
            stop = threading.Event()
            orig_failed = threading.Event()
            refusal = early_flip_refusal(self.proof_extra)
            overlap = refusal is None
            if refusal is not None:
                stages.note(proof_compiles_serial=refusal)
            past = threading.Event() if overlap else None

            def _stopped():
                return stop.is_set() or (self.cancel is not None and self.cancel())
            main_src = os.path.realpath(self.path)

            def _compile_original():
                r = nvtools.compile_cubin(
                    os.path.join(self.proof_link, self.proof_main_rel), self.original_cubin,
                    arch=self.arch, opt=self.opt, extra=self.proof_extra, cancel=_stopped,
                    **({"ptx_path": original_ptx(self.original_cubin)} if self.split_ptx else {}),
                    **({"past_front_end": past} if past is not None else {}))
                if r.returncode != 0:
                    orig_failed.set()
                if _failed_stderr(r) is not None and not _stopped():
                    before = _read_text(main_src)
                    if before is not None and self._probe_repeats_failure(r, main_src, _stopped) \
                            and _read_text(main_src) == before:
                        r.lis_confirmed = True
                        r.lis_source_text = before
                if (self.on_orig_cubin is not None and r.returncode == 0
                        and not stop.is_set() and os.path.isfile(self.original_cubin)):
                    try:
                        self.on_orig_cubin(self.original_cubin)
                    except Exception:
                        pass
                if (self.on_orig_failed is not None and _confirmed_stderr(r) is not None
                        and not _stopped()):
                    try:
                        self.on_orig_failed(r)
                    except Exception:
                        pass
                return r

            pool = _cf.ThreadPoolExecutor(max_workers=1)
            pending = PendingOriginal(pool.submit(copy_context().run, _compile_original), stop, past,
                                      pool, failed=orig_failed)
            try:
                self.prep = self._prepare()
            except BaseException:
                pending.abort()
                raise
            if overlap:
                original_pending = self.guard._lis_original = pending
                _check_cancel(self.cancel, "the original-side proof compile")
            else:
                original_result = pending.join()
                _check_cancel(self.cancel, "the original-side proof compile")
        elif self.quick and self.skip_identity and serve_mode.guest_worker():
            self.prep = None
        else:
            self.prep = self._prepare()
        if not self.verbatim and self.prep is not None:
            try:
                self._seed_xf_cache_fn(self.prep)
            except Exception:
                pass
        self.orig_once = original_pending
        self.orig_res = original_result
        if original_pending is None and (original_result is not None or os.path.isfile(self.original_cubin)):
            self.orig_ready.set()

    @staticmethod
    def _files(r) -> List[dict]:
        return [{"path": f.path, "orig_source": f.orig_src,
                 "split_source": f.output_src, "line_map": f.line_map} for f in r.files]

    def _result(self, r, verified: bool, note: str, cubins_current: bool = False) -> VerifiedTreeSplit:
        if verified and any(f.output_src != f.orig_src for f in r.files):
            checked = self._checked_split(r, note)
            if checked is not None:
                return checked
        if self.pending is not None and verified:
            rec, self.pending = self.pending, None
            held_files = {gi for fp, lst in self.prep.targets_by_file.items()
                          if self.prep.rel[fp] in self.kept_whole
                          for gi, _t, _n in lst}
            whole = set(rec["whole"]) | held_files
            facts = dict(rec.get("facts", {}))
            if rec.get("plan") is not None:
                cands, first, keep = rec["plan"]
                facts.update(self._refine_plan(set(cands) - held_files, first, set(keep) | held_files))
            self._facts(rec["state"], whole, **facts)
            self._remember(whole, rec["exact"] and not held_files, rec["kind"], **rec.get("extra", {}))
        oc = os.path.join(self.tmp, "orig.cubin")
        sc = os.path.join(self.tmp, "split.cubin")
        ok = cubins_current and os.path.isfile(oc) and os.path.isfile(sc)
        return VerifiedTreeSplit(
            files=self._files(r), shadow_dir=self.shadow, project_root=self.root,
            output_src=r.output_src, parts=[p.to_dict() for p in r.parts],
            verified=verified, arch=self.arch, note=note,
            stmts_split=r.stmts_transformed, num_targets=r.num_targets,
            notes=list(r.notes), parse_mode=r.parse_mode,
            orig_cubin=oc if ok else None, split_cubin=sc if ok else None,
            split_ptx=self.split_ptx if ok and self.split_ptx and os.path.isfile(self.split_ptx) else None,
            shadow_reader_valid=bool(self.guard.valid),
            reverted=list(r.reverted),
            reverted_sha256=dict(r.reverted_sha256),
            search=self.search, mirrors=list(self.mirrors))

    def _run_verbatim_or_quick(self) -> VerifiedTreeSplit:
        """Handle verify='off' and verify='quick' modes with skip_identity."""
        self.shadow_superseded()
        if self.prep is None:
            r0 = _tree_in_child(lambda: self._emit_tree_split(
                self._prepare_tree_split_fn(
                    self.path, project_root=self.root, arch=self.cuda_arch,
                    extra_includes=self.includes, defines=self.defines, **self.split_kw),
                shadow_dir=self.shadow, comments=self.emit_comments), self.tmp, self.cancel)
        else:
            r0 = self._emit_tree_split(
                self.prep, shadow_dir=self.shadow,
                disable=set() if self.quick else set(range(self.prep.num_targets)),
                cancel_check=self.emit_cc, comments=self.emit_comments)
        sc0 = os.path.join(self.tmp, "split.cubin")
        oc0 = self.compiled_original or os.path.join(self.tmp, "orig.cubin")
        for stale in glob.glob(os.path.join(glob.escape(self.tmp), ".attr.*.cubin")):
            if os.path.realpath(stale) != os.path.realpath(oc0):
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(stale)
        ac0 = None
        if self.quick:
            fd, ac0 = tempfile.mkstemp(prefix=".attr.", suffix=".cubin", dir=self.tmp)
            os.close(fd)
        import concurrent.futures as _cf

        def _split_compile():
            rc = nvtools.compile_cubin(
                os.path.join(self.shadow, r0.files[0].path), ac0, arch=self.arch, opt=self.opt,
                extra=shadow_include_flags(self.shadow, self.root, self.includes) + list(self.extra_flags or []),
                cancel=self.cancel)
            if rc.returncode != 0 or not os.path.isfile(ac0):
                errors = sorted(nvtools.located_diagnostics(rc.stderr))
                return "the split did not compile (%s)" % (
                    errors[0] if errors else (rc.stderr or "nvcc failed").strip()[-300:]), None
            try:
                listing = nvtools.nvdisasm_raw(ac0, nvtools.disasm_flags(encodings=True, inline_info=True))
            except nvtools.DisasmError as exc:
                return "nvdisasm could not list the split's compile (%s)" % exc, None
            misread, _leftovers, _seen = _line_table_misreads(
                nvtools.line_table_paths(listing), self.shadow, self.shadow, self.root, {f.path for f in r0.files})
            return None, sorted(misread)

        with _cf.ThreadPoolExecutor(max_workers=1) as ex:
            split_job = None
            if self.quick:
                split_job = ex.submit(toolbox.carry_op(_split_compile))
            else:
                _mirror_originals(self.shadow, r0, self.prep.srcs)
            if self.compiled_original is not None:
                rc0 = subprocess.CompletedProcess(["phase A"], 0, "", "")
            else:
                rc0 = nvtools.compile_cubin(
                    self.path, oc0, arch=self.arch, opt=self.opt, extra=self.orig_extra,
                    cancel=self.cancel, **({"ptx_path": self.split_ptx} if self.split_ptx else {}))
            split_why, attr_misread = split_job.result() if split_job is not None else (None, None)
        if self.original_ready is not None:
            self.original_ready()
        _check_cancel(self.cancel, "the verbatim compile")
        ok0 = rc0.returncode == 0 and os.path.isfile(oc0)
        hook, arg = (self.on_orig_cubin, oc0) if ok0 else (self.on_orig_failed, rc0)
        if hook is not None:
            with contextlib.suppress(Exception):
                hook(arg)
        if ok0:
            with open(oc0, "rb") as src_f, _rio.atomic_open(sc0, fsync=False) as dst_f:
                shutil.copyfileobj(src_f, dst_f)
        kept = dict(
            orig_cubin=oc0 if ok0 else None, split_cubin=sc0 if ok0 else None,
            split_ptx=(self.split_ptx if ok0 and self.split_ptx and self.compiled_original is None
                       and os.path.isfile(self.split_ptx) else None),
            shadow_reader_valid=self.guard.valid,
            orig_stderr=None if ok0 else (rc0.stderr or "nvcc failed"))
        if not self.quick:
            res = _result_verbatim(
                r0, self.shadow, self.root, self.arch, ok0,
                "verify \"off\": the source as written, nvcc's own compile with its statement-level "
                "line map; no split was built. Build with verify \"full\" for the map of "
                "each sub-expression", **kept)
            res.notes = []
            return res
        split_ok = ok0 and attr_misread is not None
        note = ("verify \"quick\": the source as written, nvcc's own compile, each SASS row placed on "
                "the sub-expression where one compile of the split made the same instructions, and on "
                "nvcc's statement line elsewhere; no identity proof ran"
                + ("" if split_ok or not ok0 else
                   "; %s, so every row is on nvcc's statement line" % split_why))
        return VerifiedTreeSplit(
            files=self._files(r0), shadow_dir=self.shadow, project_root=self.root, output_src=r0.output_src,
            parts=[p.to_dict() for p in r0.parts], verified=ok0, arch=self.arch, note=note,
            stmts_split=r0.stmts_transformed, num_targets=r0.num_targets, notes=list(r0.notes),
            parse_mode=r0.parse_mode, reverted=list(r0.reverted),
            reverted_sha256=dict(r0.reverted_sha256), attr_cubin=ac0 if split_ok else None,
            attr_misread=attr_misread or [], **kept)

    def _checked_split(self, r, note: str) -> Optional[VerifiedTreeSplit]:
        """Verify split line-table attribution; hold misread files whole once or fall back verbatim."""
        lined = [f.path for f in r.files if _line_names_a_file(_directives_of(self.prep.srcs[f.abs_path]))]
        lined += [m[1] for m in self.mirrors
                  if _line_names_a_file(_directives_of(_file_bytes(os.path.join(self.shadow, m[1]))))]
        if lined:
            return self._verbatim(self.focus_note + "a #line directive in %s may name a file, so the split "
                                  "cubin's line table cannot show which file its code came from; "
                                  % ", ".join(lined))
        try:
            listing = nvtools.nvdisasm_raw(os.path.join(self.tmp, "split.cubin"),
                                           nvtools.disasm_flags(encodings=True, inline_info=True))
        except nvtools.DisasmError as e:
            return self._verbatim(self.focus_note + "the split cubin's line table could not be read (%s), so "
                                  "the proof cannot tell which file its code came from; " % e)
        _check_cancel(self.cancel, "the split cubin's line table")
        claimed = {f.path for f in r.files}
        files, leftovers, seen = _line_table_misreads(
            nvtools.line_table_paths(listing), self.proof_link, self.shadow, self.root, claimed,
            tuple(m[1] for m in self.mirrors))
        if leftovers:
            return self._verbatim(self.focus_note + "the split cubin has code from %s, which the splitter did "
                                  "not write into the split tree; " % ", ".join(leftovers))
        if not files:
            idle = sorted(f.path for f in r.files if f.output_src != f.orig_src and f.path not in seen)
            if idle:
                r.notes.append("split, contributes no code to this build (no SASS row maps to it): "
                               + ", ".join(idle))
            return None
        why = "; ".join("%s (its code came from %s)" % (c, ", ".join(files[c])) for c in sorted(files))
        if self.held_back:
            return self._verbatim(self.focus_note + "the split cubin's code still came from the original "
                                  "for " + why + "; ")
        self.held_back = True
        unsplit_before = bool(self.last_disable)
        hold = {gi for fp, lst in self.prep.targets_by_file.items() if self.prep.rel[fp] in files
                for gi, _t, _n in lst}
        self.kept_whole.update(files)
        rh, reph = self.trial(self.last_disable | hold)
        if not reph.identical:
            return self._verbatim(self.focus_note + "kept unsplit, " + why + ", the rest no longer "
                                  "verifies; ")
        if unsplit_before:
            rh.notes.append("before %s was kept unsplit: %s" % (
                ", ".join(sorted(files)), note.split("; machine code verified")[0]))
        return self._result(rh, True, self.focus_note + "%d statement(s) split; kept unsplit, because the "
                            "split cubin's code for them came from the original: %s; %s"
                            % (rh.stmts_transformed, why, _verified_note(reph)), cubins_current=True)

    def _mirror_and_recompile(self, r_e, spell_main, spell_extra, r2):
        """Mirror nvcc-only headers missing from the shadow tree once and recompile the split."""
        if self.mirror_tried or (self.cancel is not None and self.cancel()):
            return spell_main, spell_extra, r2
        self.mirror_tried = True
        main = os.path.join(self.root, self.proof_main_rel) \
            if _under(os.path.realpath(self.path), self.root) else self.path
        deps = [_tidy(d) for d in nvtools.dependency_spellings(
            main, arch=self.arch, opt=self.opt, extra=self.orig_extra, cancel=self.cancel) or []]
        bases = [self.root, os.path.dirname(main)] + list(self.includes)
        claimed = {f.path for f in r_e.files}
        mirrors, dropped = _nvcc_only_headers(deps, self.root, bases, self.shadow, claimed)

        def refuse(note):
            self.mirror_note[:] = [note]
            r_e.notes.extend(self.mirror_note)
            return spell_main, spell_extra, r2

        if dropped:
            return refuse("the split tree lacks %s, which the splitter emitted, so the original is "
                          "NOT mirrored in its place" % ", ".join(dropped))
        if not mirrors:
            return spell_main, spell_extra, r2
        if not _note_written(self.shadow, [m[1] for m in mirrors]):
            return refuse("nothing is mirrored into the split tree, because %s is not the list of "
                          "what a proof wrote there" % _written_list(self.shadow))
        self.shadow_superseded()
        _apply_mirrors(self.shadow, mirrors)
        bad = _mirror_misreads(deps, self.root, bases, self.shadow, claimed)
        if bad:
            _unapply_mirrors(self.shadow, mirrors)
            return refuse("nothing is mirrored into the split tree, because the split side would "
                          "not read %s as the proof requires (the split copy of a file the "
                          "splitter emitted, or the file the original reads)" % ", ".join(bad))
        self.mirrors[:] = mirrors
        self.mirror_note[:] = ["headers only nvcc reads, mirrored into the split tree as links "
                               "(the device-side parse never read them): "
                               + ", ".join(m[1] for m in mirrors)]
        r_e.notes.extend(self.mirror_note)
        self.compiles += 1          # the split compiles once more, with the headers mirrored
        spell_main, spell_extra, _r1, r2 = _vf().compile_linked_pair(
            self.proof_link, self.root, self.shadow, self.proof_main_rel, arch=self.arch, opt=self.opt,
            base_extra=self.orig_extra, oc=os.path.join(self.tmp, "orig.cubin"),
            sc=os.path.join(self.tmp, "split.cubin"), reuse_orig=True, cancel=self.cancel,
            map_includes=True, split_ptx=self.split_ptx, includes=self.includes)
        return spell_main, spell_extra, r2

    def _keep_whole(self, r) -> None:
        for f in r.files:
            if f.path in self.kept_whole:
                dst = os.path.join(self.shadow, f.path)
                if os.path.lexists(dst):
                    os.unlink(dst)
                with open(dst, "wb") as fh:
                    fh.write(self.prep.srcs[f.abs_path])
                f.output_src, f.line_map = f.orig_src, None
        r.parts = [p for p in r.parts if p.file not in self.kept_whole]

    def trial(self, disable: set, first: bool = False):
        self.last_disable = set(disable)
        _check_cancel(self.cancel, "a verify trial")
        self.compiles += 1
        self.shadow_superseded()
        r = self._emit_tree_split(
            self.prep, shadow_dir=self.shadow, disable=disable,
            cancel_check=self.emit_cc, comments=self.emit_comments)
        if self.kept_whole:
            self._keep_whole(r)
        same = first and r.stmts_transformed == 0 and all(f.output_src == f.orig_src for f in r.files)
        smain = os.path.join(self.shadow, r.files[0].path)
        self.shadow_started(smain)
        also, self.also_once = self.also_once, None
        pend, self.orig_once = self.orig_once, None

        def _warm():
            t = _warm_original_side(os.path.join(self.tmp, "orig.cubin"), also)
            if t is not None:
                self.guard._lis_warm.append(t)

        _start_warm_up(pend, _warm)
        preview, self.preview_once = self.preview_once, None
        if preview is not None and not same and self.parts_once is not None:
            preview.start(r, smain, os.path.join(self.proof_link, self.proof_main_rel),
                          None if pend is None else pend.future)
        _parts_hook = self.parts_once
        _pair_cb = None
        if _parts_hook is not None:
            def _pair_cb(_r=None):
                sc_p = os.path.join(self.tmp, "split.cubin")
                if self.parts_once is not None and os.path.isfile(sc_p):
                    self.parts_once = None
                    _parts_hook(r, sc_p, os.path.join(self.tmp, "orig.cubin"))

        try:
            spell_main, spell_extra, r1, r2 = _vf().compile_linked_pair(
                self.proof_link, self.root, self.shadow, self.proof_main_rel,
                arch=self.arch, opt=self.opt, base_extra=self.orig_extra,
                oc=os.path.join(self.tmp, "orig.cubin"), sc=os.path.join(self.tmp, "split.cubin"),
                reuse_orig=True, adopt=self.adopt_orig, cancel=self.cancel,
                map_includes=True, split_ptx=self.split_ptx, original_result=self.orig_res,
                includes=self.includes, original_pending=pend,
                adopt_split=(None if self.linked_split is None else
                             lambda sm, se: self.linked_split.take(
                                 lambda: _linked_split_key(sm, se, self.arch, self.opt, self.shadow),
                                 os.path.join(self.tmp, "split.cubin"), self.split_ptx)),
                same_tree=same, original_listed=self.original_listed)
        finally:
            self.orig_ready.set()
        if pend is not None:
            self.orig_res = r1
        if self.split_ptx and not same:
            with contextlib.suppress(OSError):
                os.unlink(original_ptx(os.path.join(self.tmp, "orig.cubin")))
        if (r1 is None or r1.returncode == 0) and r2 is not None and r2.returncode != 0:
            spell_main, spell_extra, r2 = self._mirror_and_recompile(r, spell_main, spell_extra, r2)
        self.split_fail = r2 if r2 is not None and r2.returncode != 0 else None
        if r1 is not None and r1.returncode != 0:
            repf = EquivReport(arch=self.arch, identical=False)
            repf.orig_error = nvtools.clip_stderr(r1.stderr, 2000, 800)
            self.orig_fail = r1
            return r, repf
        if same:
            rep = EquivReport(arch=self.arch, identical=True, same_tree=True)
        else:
            rep = _vf().verify_equivalence(
                spell_main, spell_main, arch=self.arch, opt=self.opt, workdir=self.tmp,
                extra=spell_extra, extra_split=spell_extra, reuse_orig=True,
                prefetch_also=also, cancel=self.cancel, only_kernels=self.only_kernels,
                expect_witness=self.hint_wit, split_result=r2,
                pre_witness=(lambda: _vf().point_proof_link(self.proof_link, self.root)),
                on_pair_ready=_pair_cb,
                modid_witness=_vf().make_modid_witness(
                    self.proof_link, self.shadow, self.proof_main_rel,
                    spell_main, spell_extra, self.arch, self.opt, self.tmp))
        if self.parts_once is not None and not rep.split_error \
                and os.path.isfile(os.path.join(self.tmp, "split.cubin")):
            self.parts_once = None
            try:
                _parts_hook(r, os.path.join(self.tmp, "split.cubin"), os.path.join(self.tmp, "orig.cubin"),
                            **({"same_tree_note": self.focus_note + _verified_note(rep)} if same else {}))
            except Exception:
                pass
        return r, rep

    def _start_fast_trials(self, disable_sets: List[set], tag: str = "sh") -> _FastWave:
        import concurrent.futures as _cf
        _check_cancel(self.cancel, "a fast-trial batch")
        oc0 = os.path.join(self.tmp, "orig.cubin")
        osec_box: List[Optional[dict]] = [None]
        osec_lock = threading.Lock()

        def _osec() -> dict:
            while not self.orig_ready.wait(0.05):
                _check_cancel(self.cancel, "the original side a trial compares with")
                if self.wave_abort.is_set():
                    raise BuildCancelled("the build discarded this wave of trials")
            with osec_lock:
                if osec_box[0] is None:
                    osec_box[0] = _vf()._read_sections(oc0)
                return osec_box[0]

        parent = os.path.dirname(self.shadow) or "."

        def _one(job):
            i, sd, smain = job
            scub = os.path.join(sd, "trial.cubin")
            sx = shadow_include_flags(sd, self.root, self.includes) + list(self.extra_flags or [])
            rr = nvtools.compile_cubin(smain, scub, arch=self.arch, opt=self.opt, extra=sx, cancel=self.cancel)
            if rr.returncode != 0:
                if not (self.cancel is not None and self.cancel()):
                    self.trial_errors[i] = nvtools.clip_stderr(rr.stderr or "", 2000, 800)
                return None
            try:
                return _vf()._fast_trial_identical(_osec(), _vf()._read_sections(scub), self.only_kernels)
            except Exception:
                return None

        _w = _fast_trial_width(len(disable_sets))
        jobs: List[str] = []
        emits = []
        ex = _cf.ThreadPoolExecutor(max_workers=_w)
        futs = []
        try:
            for i, dis in enumerate(disable_sets):
                sd = os.path.join(parent, f"{tag}_{i:04d}")
                jobs.append(sd)
                emits.append(self._emit_tree_split(self.prep, shadow_dir=sd, disable=dis,
                                                   cancel_check=self.emit_cc))
                smain = os.path.join(sd, self.prep.rel[self.prep.proj_files[0]])
                futs.append(ex.submit(_one, (i, sd, smain)))
                self.compiles += 1
        except BaseException:
            _FastWave(ex, futs, jobs, emits, self.cancel, self.wave_abort).discard()
            raise
        return _FastWave(ex, futs, jobs, emits, self.cancel, self.wave_abort)

    def _init_salvage_state(self):
        prep = self.prep
        if self.focus_files:
            fset = {str(f).replace(os.sep, "/").lstrip("./") for f in self.focus_files}
            tf_all = [""] * prep.num_targets
            for fp, lst in prep.targets_by_file.items():
                for gi, _t, _n in lst:
                    tf_all[gi] = prep.rel[fp]
            keep = {i for i, f in enumerate(tf_all) if f in fset}
            self.initial_disable = set(range(prep.num_targets)) - keep
            unknown = fset - set(tf_all) - set(prep.rel.values())
            self.focus_note = "focused split (" + ", ".join(sorted(fset)) + (
                ("; no such project file: " + ", ".join(sorted(unknown))) if unknown else "") + "): "
        self.compiler = _vf()._compiler_identity()
        self.cache_key, self.family = _salvage_keys(
            prep, self.arch, self.opt, self.extra_flags, self.only_kernels, self.focus_files, self.compiler,
            self.includes)
        self.file_sha = {prep.rel[fp]: hashlib.sha256(prep.srcs[fp]).hexdigest()[:16] for fp in prep.proj_files}
        self.cache = _vf()._load_salvage_cache(self.tmp, self.cache_key)
        self.borrowed = {} if self.cache else _vf()._sibling_salvage_cache(self.tmp, self.family, self.cache_key)
        self.warm = self.cache or self.borrowed
        self.hint_wit = bool(self.warm.get("witness_seen"))
        self.sigs_now = _vf()._statement_sigs(prep) if not self.focus_files else {}
        self.by_file_now = {prep.rel[_fp2]: [_g for _g, _t3, _n3 in _lst2]
                            for _fp2, _lst2 in prep.targets_by_file.items()}
        self.targets_by_rel = {
            prep.rel[_fp2]: [(_g, _n3.extent.start.line, _n3.extent.end.line) for _g, _t3, _n3 in _lst2]
            for _fp2, _lst2 in prep.targets_by_file.items()}
        _mem = _vf().remembered_unsplit(self.warm, self.sigs_now, self.by_file_now) if not self.focus_files else None
        r_set = p_new = None
        if _mem is not None and self.warm.get("kind") == "split" and (_mem[0] - self.initial_disable):
            r_set = _mem[0] - self.initial_disable
            _t1n, _t2n = _vf().tiers(prep.target_classes, _mem[1] - self.initial_disable)
            p_new = _t1n | _t2n
        return r_set, p_new

    def _per_file(self, sel: set) -> Dict[str, List[int]]:
        return {rel: [i for i, g in enumerate(gis) if g in sel]
                for rel, gis in self.by_file_now.items() if any(g in sel for g in gis)}

    def _facts(self, state: str, whole: set, **more) -> dict:
        d = {"state": state, "whole": len(whole), "targets": self.prep.num_targets,
             "whole_by_file": self._per_file(whole),
             "files": dict(self.file_sha), "memory_key": self.cache_key, "compiles": self.compiles}
        d.update(more)
        self.search = d
        stages.note(split_search=state, split_whole=len(whole))
        return d

    def _refine_plan(self, whole: set, first: Optional[set], keep: set) -> dict:
        if self.focus_files:
            return {"refine_from": None, "no_refine": "a focused build"}
        return {"refine_from": self._per_file(whole - keep), "keep_whole": self._per_file(keep),
                "first_proof": self._per_file(first - keep) if first is not None else None}

    def _remember(self, unsplit: set, exact: bool, kind: str, **more) -> None:
        if self.focus_files:
            return
        per_file = {rel: [i for i, g in enumerate(gis) if g in unsplit]
                    for rel, gis in self.by_file_now.items()}
        _vf()._save_salvage_cache(self.tmp, self.cache_key, memory_record(
            per_file, self.sigs_now, self.file_sha, exact, kind, compiler=self.compiler, **more),
            family=self.family, arch=self.arch)

    def _publish_all_split(self, r_a, rep_a) -> VerifiedTreeSplit:
        nfiles_a = sum(1 for f in r_a.files if f.stmts_transformed or f.stmts_tracked)
        self.pending = {"state": "exact", "whole": set(), "exact": True, "kind": "identical",
                        "extra": _proof_hints(rep_a)}
        vs_a = self._result(
            r_a, True,
            self.focus_note + ("" if rep_a.same_tree else
                               f"all {r_a.stmts_transformed} statement(s) split across "
                               f"{nfiles_a} file(s); ") + _verified_note(rep_a),
            cubins_current=True)
        vs_a.same_tree = rep_a.same_tree
        return vs_a

    def _orig_failed(self, rep_f) -> VerifiedTreeSplit:
        self.shadow_superseded()
        r0 = self._emit_tree_split(
            self.prep, shadow_dir=self.shadow, disable=set(range(self.prep.num_targets)),
            cancel_check=self.emit_cc, comments=self.emit_comments)
        _mirror_originals(self.shadow, r0, self.prep.srcs)
        return _result_verbatim(
            r0, self.shadow, self.root, self.arch, False,
            "original does not compile; tree emitted unchanged, NOT verified: " + rep_f.orig_error,
            shadow_reader_valid=self.guard.valid, orig_stderr=_confirmed_stderr(self.orig_fail))

    def _no_statement_named(self, rep_e) -> VerifiedTreeSplit:
        first = ((rep_e.split_error or "").strip().splitlines() or ["(no diagnostic)"])[0][:200]
        return self._verbatim(self.focus_note + "the split tree does not compile (%s), and its error "
                              "lines name no statement the splitter could keep whole; " % first)

    def _verbatim(self, prefix: str) -> VerifiedTreeSplit:
        if self.pending is not None:
            self.pending = None
            self._facts("searching", set(range(self.prep.num_targets)) - self.initial_disable,
                        refine_from=None, no_refine="the line-table check ended the build at the verbatim tree")
            self._remember(set(range(self.prep.num_targets)) - self.initial_disable, False, "verbatim")
        self.shadow_superseded()
        r0 = self._emit_tree_split(
            self.prep, shadow_dir=self.shadow, disable=set(range(self.prep.num_targets)),
            cancel_check=self.emit_cc, comments=self.emit_comments)
        _mirror_originals(self.shadow, r0, self.prep.srcs)
        smain = os.path.join(self.shadow, r0.files[0].path)
        self.shadow_started(smain)
        oc0 = os.path.join(self.tmp, "orig.cubin")
        sc0 = os.path.join(self.tmp, "split.cubin")
        spell_main0, spell_extra0, r1v, r2v = _vf().compile_linked_pair(
            self.proof_link, self.root, self.shadow, self.proof_main_rel,
            arch=self.arch, opt=self.opt, base_extra=self.orig_extra,
            oc=oc0, sc=sc0, reuse_orig=True, adopt=self.adopt_orig, cancel=self.cancel,
            map_includes=True, split_ptx=self.split_ptx, includes=self.includes,
            original_listed=self.original_listed)
        if (r1v is None or r1v.returncode == 0) and r2v is not None and r2v.returncode != 0:
            spell_main0, spell_extra0, r2v = self._mirror_and_recompile(r0, spell_main0, spell_extra0, r2v)
        if r1v is not None and r1v.returncode != 0:
            return _result_verbatim(
                r0, self.shadow, self.root, self.arch, False,
                prefix + "original does not compile; tree emitted unchanged, NOT verified: " + r1v.stderr[-500:],
                shadow_reader_valid=self.guard.valid, search=self.search, mirrors=list(self.mirrors))
        rep0 = _vf().verify_equivalence(
            spell_main0, spell_main0, arch=self.arch, opt=self.opt, workdir=self.tmp,
            extra=spell_extra0, extra_split=spell_extra0, reuse_orig=True, split_result=r2v,
            only_kernels=self.only_kernels, expect_witness=self.hint_wit,
            pre_witness=(lambda: _vf().point_proof_link(self.proof_link, self.root)),
            modid_witness=_vf().make_modid_witness(
                self.proof_link, self.shadow, self.proof_main_rel,
                spell_main0, spell_extra0, self.arch, self.opt, self.tmp),
            cancel=self.cancel)
        ok = not rep0.orig_error and not rep0.split_error and os.path.isfile(oc0) and os.path.isfile(sc0)
        kept_ptx = self.split_ptx if ok and self.split_ptx and os.path.isfile(self.split_ptx) else None
        if rep0.identical:
            return _result_verbatim(
                r0, self.shadow, self.root, self.arch, True,
                prefix + "original tree emitted unchanged (verified identical through the proof link; "
                + _verified_note(rep0) + ")",
                orig_cubin=oc0 if ok else None, split_cubin=sc0 if ok else None,
                split_ptx=kept_ptx, shadow_reader_valid=self.guard.valid,
                search=self.search, mirrors=list(self.mirrors))
        why = rep0.summary() if not (rep0.orig_error or rep0.split_error) else \
            (rep0.orig_error or rep0.split_error or "")[-500:]
        return _result_verbatim(
            r0, self.shadow, self.root, self.arch, False,
            prefix + "the UNCHANGED tree does not recompile to the same bytes through the proof link "
            "(toolchain nondeterminism wider than the module-id mask, or an unstable input); NOT verified: "
            + why,
            orig_cubin=oc0 if ok else None, split_cubin=sc0 if ok else None,
            split_ptx=kept_ptx, shadow_reader_valid=self.guard.valid,
            search=self.search, mirrors=list(self.mirrors))

    def _publish_unsplit(self, reason: str, refine_from: set, n: int) -> VerifiedTreeSplit:
        self.shadow_superseded()
        r0 = self._emit_tree_split(
            self.prep, shadow_dir=self.shadow, disable=set(range(n)),
            cancel_check=self.emit_cc, comments=self.emit_comments)
        _mirror_originals(self.shadow, r0, self.prep.srcs)
        self.shadow_started(os.path.join(self.shadow, r0.files[0].path))
        oc0, sc0 = os.path.join(self.tmp, "orig.cubin"), os.path.join(self.tmp, "split.cubin")
        ok = os.path.isfile(oc0)
        if ok:
            with open(oc0, "rb") as src_f, _rio.atomic_open(sc0, fsync=False) as dst_f:
                shutil.copyfileobj(src_f, dst_f)
        if self.split_ptx:
            with contextlib.suppress(OSError):
                os.unlink(self.split_ptx)
        whole = set(range(n)) - self.initial_disable
        self.pending = None
        self._facts("searching", whole, **self._refine_plan(refine_from, None, whole - refine_from))
        self._remember(whole, False, "verbatim")
        return _result_verbatim(
            r0, self.shadow, self.root, self.arch, True,
            self.focus_note + reason + "the source is shown unsplit (statement-level lineinfo) and "
            "its machine code is the original's own compile; a finer search continues in the background",
            orig_cubin=oc0 if ok else None, split_cubin=sc0 if ok else None, split_ptx=None,
            shadow_reader_valid=self.guard.valid, search=self.search, mirrors=list(self.mirrors))

    def _run_skip_identity(self, r_set, p_new) -> VerifiedTreeSplit:
        """Compile cached or all-split candidates without identity proof."""
        keep_sets: List[set] = []
        if r_set is not None:
            keep_sets.append(set(range(self.prep.num_targets)) - (self.initial_disable | r_set | p_new))
        keep_sets.append(set(range(self.prep.num_targets)) - self.initial_disable)
        skip_note = ("IDENTITY PROOF SKIPPED (verify.mode): this split view is UNVERIFIED — the split "
                     "may not compile to the same machine code as the original.  Run verify (or set "
                     "verify.mode to 'full') to earn the proof. ")
        took = False
        import concurrent.futures as _cf2
        for i_set, kset in enumerate(keep_sets):
            _check_cancel(self.cancel, "the skip-mode emit")
            self.shadow_superseded()
            rS = self._emit_tree_split(
                self.prep, shadow_dir=self.shadow,
                disable=set(range(self.prep.num_targets)) - kset,
                cancel_check=self.emit_cc, comments=self.emit_comments)
            smain = os.path.join(self.shadow, rS.files[0].path)
            with _cf2.ThreadPoolExecutor(max_workers=1) as _exS:
                _f_orig = None
                oc0 = os.path.join(self.tmp, "orig.cubin")
                if not os.path.isfile(oc0):
                    if self.adopt_orig is not None:
                        took = _vf()._take_phase_a_original(self.adopt_orig, oc0, self.cancel)
                        _check_cancel(self.cancel, "the skip-mode compiles")
                    if not took:
                        _f_orig = _exS.submit(
                            nvtools.compile_cubin, self.path, oc0, arch=self.arch, opt=self.opt,
                            extra=self.orig_extra, cancel=self.cancel)
                self.shadow_started(smain)
                sc_skip = os.path.join(self.tmp, "split.cubin")
                ptx_kw = {"ptx_path": self.split_ptx} if self.split_ptx else {}
                rcS = None
                takeable = (i_set == 0 and took and not _reads_hidden_options(list(self.proof_extra))
                            and not (rS.stmts_transformed == 0
                                     and all(f.output_src == f.orig_src for f in rS.files)))
                if self.linked_split is not None and takeable and self.linked_split.link_free():
                    with self.linked_split.compiling():
                        try:
                            _vf().point_proof_link(self.proof_link, self.shadow)
                        except OSError:
                            pass
                        else:
                            s_main = os.path.join(self.proof_link, self.proof_main_rel)
                            rcS = nvtools.compile_cubin(
                                s_main, sc_skip, arch=self.arch, opt=self.opt, extra=self.proof_extra,
                                cancel=self.cancel, **ptx_kw)
                            fed = os.path.realpath(self.proof_link) == os.path.realpath(self.shadow)
                            if rcS.returncode == 0 and fed:
                                split_key = _linked_split_key(
                                    s_main, self.proof_extra, self.arch, self.opt, self.shadow)
                                self.linked_split.keep(split_key, sc_skip, self.split_ptx, rcS)
                            elif not (self.cancel is not None and self.cancel()):
                                rcS = None
                    if self.linked_split.claimed:
                        raise BuildCancelled("the upgrade claimed the split compiled through the link")
                if rcS is None:
                    rcS = nvtools.compile_cubin(
                        smain, sc_skip, arch=self.arch, opt=self.opt,
                        extra=shadow_include_flags(self.shadow, self.root, self.includes)
                        + list(self.extra_flags or []),
                        cancel=self.cancel, **ptx_kw)
                r1S = _f_orig.result() if _f_orig is not None else None
            _check_cancel(self.cancel, "the skip-mode compile pair")
            if r1S is not None and r1S.returncode != 0:
                return _result_verbatim(
                    rS, self.shadow, self.root, self.arch, False,
                    skip_note + "— and the ORIGINAL does not compile: " + r1S.stderr[-500:],
                    shadow_reader_valid=self.guard.valid)
            if rcS.returncode == 0:
                if self.parts_once is not None:
                    _hookS, self.parts_once = self.parts_once, None
                    try:
                        _hookS(rS, sc_skip, os.path.join(self.tmp, "orig.cubin"))
                    except Exception:
                        pass
                return self._result(
                    rS, False,
                    skip_note + f"{rS.stmts_transformed} statement(s) split; machine-code identity NOT verified",
                    cubins_current=True)
        self.shadow_superseded()
        r0 = self._emit_tree_split(
            self.prep, shadow_dir=self.shadow, disable=set(range(self.prep.num_targets)),
            cancel_check=self.emit_cc, comments=self.emit_comments)
        _mirror_originals(self.shadow, r0, self.prep.srcs)
        smain0 = os.path.join(self.shadow, r0.files[0].path)
        self.shadow_started(smain0)
        rc0 = nvtools.compile_cubin(
            smain0, os.path.join(self.tmp, "split.cubin"), arch=self.arch, opt=self.opt,
            extra=shadow_include_flags(self.shadow, self.root, self.includes) + list(self.extra_flags or []),
            cancel=self.cancel, **({"ptx_path": self.split_ptx} if self.split_ptx else {}))
        oc0 = os.path.join(self.tmp, "orig.cubin")
        ok0 = rc0.returncode == 0 and os.path.isfile(oc0)
        return _result_verbatim(
            r0, self.shadow, self.root, self.arch, False,
            skip_note + "— the split tree does not compile here, so the source is shown UNSPLIT "
            "(statement lineinfo); a full verify would salvage a working subset",
            orig_cubin=oc0 if ok0 else None,
            split_cubin=(os.path.join(self.tmp, "split.cubin") if ok0 else None),
            split_ptx=self.split_ptx if ok0 and self.split_ptx and os.path.isfile(self.split_ptx) else None,
            shadow_reader_valid=self.guard.valid)

    def _try_remembered_split(self, r_set: set, p_new: set, held: set):
        """Test remembered unsplit set beside an optimistic all-split fast trial."""
        _wave0 = self._start_fast_trials([self.initial_disable], tag="all")
        try:
            r, rep = self.trial(self.initial_disable | r_set | p_new)
        except BaseException:
            _wave0.discard()
            raise
        _all_ok = _wave0.result()[0]
        if rep.orig_error:
            return None, None, self._orig_failed(rep)
        if _all_ok is True:
            rA, repA = self.trial(self.initial_disable)
            if repA.identical:
                return None, None, self._publish_all_split(rA, repA)
            if repA.orig_error:
                return None, None, self._orig_failed(repA)
            if rep.identical:
                r, rep = self.trial(self.initial_disable | r_set | p_new)
                if rep.orig_error:
                    return None, None, self._orig_failed(rep)
        if _all_ok is None and 0 in self.trial_errors and _wave0.emits:
            held |= targets_at_errors(
                self.trial_errors[0], _wave0.emits[0].files, self.targets_by_rel) - self.initial_disable
        if rep.identical:
            whole = r_set | p_new
            exact = bool(self.warm.get("exact")) and not p_new and not self.borrowed
            self.pending = {
                "state": "exact" if exact else "refining", "whole": whole,
                "exact": exact, "kind": "split",
                "facts": dict(memory=True, new=len(p_new)),
                "plan": (whole, None, self.initial_disable),
                "extra": _proof_hints(rep)}
            verdict = self._result(
                r, True,
                self.focus_note + f"{r.stmts_transformed} statement(s) split; "
                f"{len(whole)} kept whole from the last build's verdicts"
                + (f" ({len(p_new)} new or changed statement(s) of a rewrite class among them)" if p_new else "")
                + ("" if exact else "; a finer split is searched in the background")
                + "; " + _verified_note(rep), cubins_current=True)
            return None, None, verdict
        if self.borrowed:
            _vf()._save_salvage_cache(self.tmp, self.cache_key, {"borrow_failed": True}, arch=self.arch)
        return r, rep, None

    def run(self) -> VerifiedTreeSplit:
        # a build cancelled before it starts runs neither the original's compile nor the parse
        _check_cancel(self.cancel, "the libclang parse")
        self._start_original_and_prepare()
        if not nvtools.have_toolchain():
            r = self._emit_tree_split(
                self.prep, shadow_dir=self.shadow, comments=self.emit_comments, cancel_check=self.emit_cc)
            return self._result(r, False, "toolchain unavailable; split NOT verified")
        if self.skip_identity and (self.verbatim or self.quick):
            return self._run_verbatim_or_quick()
        r_set, p_new = self._init_salvage_state()
        if self.skip_identity:
            return self._run_skip_identity(r_set, p_new)
        held: set = set()
        if r_set is not None:
            r, rep, early = self._try_remembered_split(r_set, p_new, held)
            if early is not None:
                return early
        else:
            r, rep = self.trial(self.initial_disable, first=True)
        n = r.num_targets
        if rep.identical:
            return self._publish_all_split(r, rep)
        if rep.orig_error:
            return self._orig_failed(rep)
        held_note = ""
        if rep.split_error:
            _stderr = (self.split_fail.stderr if self.split_fail is not None else None) or rep.split_error
            at = targets_at_errors(_stderr or "", r.files, self.targets_by_rel) - held - self.initial_disable
            if not at:
                return self._no_statement_named(rep)
            held |= at
        if held:
            held_note = f"{len(held)} statement(s) kept whole because the split tree did not compile at them; "
        classes = dict(self.prep.target_classes)
        classes.update(getattr(r, "target_classes", None) or {})
        base = self.initial_disable | held
        t1, t2 = _vf().tiers(classes, set(range(n)) - base)
        plan = seed_plan(base, t1, t2, _fast_trial_width(3 + len(t2)), held=held)
        stages.note(split_tier1=len(t1), split_tier2=len(t2))
        if plan.empty and not held:
            return self._publish_unsplit(
                held_note + "the all-split tree changes the machine code, and no statement is of a "
                "rewrite class the search knows; ", set(range(n)) - base, n)
        t_wave = time.monotonic()
        wave = self._start_fast_trials(plan.trials, tag="seed") if plan.trials else None
        try:
            rB, repB = self.trial(plan.anchor_b)
        except BaseException:
            if wave is not None:
                wave.discard()
            raise
        verdicts = wave.result() if wave is not None else []
        wave_s = round(time.monotonic() - t_wave, 1)
        if repB.orig_error:
            return self._orig_failed(repB)
        if repB.split_error:
            _stderr = (self.split_fail.stderr if self.split_fail is not None else None) or repB.split_error
            at = targets_at_errors(_stderr or "", rB.files, self.targets_by_rel) - held - self.initial_disable
            if not at:
                return self._no_statement_named(repB)
            held |= at
            base |= at
            plan.anchor_b |= at
            held_note = f"{len(held)} statement(s) kept whole because the split tree did not compile at them; "
            rB, repB = self.trial(plan.anchor_b)
            if repB.orig_error:
                return self._orig_failed(repB)
            if repB.split_error:
                return self._no_statement_named(repB)
        out = seed_outcome(plan, bool(repB.identical), verdicts)
        stages.note(split_wave_trials=len(plan.trials), split_wave_unknown=out.unknown_trials)
        if out.publish is not None:
            whole = out.publish - self.initial_disable
            self.pending = {
                "state": "refining", "whole": whole, "exact": False, "kind": "split",
                "facts": dict(held=len(held), tier1=len(t1), tier2=len(t2),
                              wave_trials=len(plan.trials), wave_unknown=out.unknown_trials, wave_s=wave_s),
                "plan": (out.refine_from, out.first_proof, base),
                "extra": _proof_hints(repB)}
            return self._result(
                rB, True,
                self.focus_note + held_note + f"{rB.stmts_transformed} statement(s) split; "
                f"{len(whole)} kept whole (every statement whose split rewrites a short-circuit, a ternary, "
                "a pair of builtin reads, a pointer or index temp or an if condition), because the all-split "
                "tree changes the machine code; a finer split is searched in the background; "
                + _verified_note(repB), cubins_current=True)
        return self._publish_unsplit(
            held_note + "the all-split tree changes the machine code, and so does the tree that keeps "
            f"every statement of a known rewrite class whole ({len(t1 | t2)} of {n}); ",
            set(range(n)) - base, n)


def _split_tree_verified(path: str, project_root: Optional[str] = None,
                         shadow_dir: Optional[str] = None,
                         arch: str = "sm_89",
                         opt: str = "-O3", workdir: Optional[str] = None,
                         includes: Optional[List[str]] = None,
                         extra_flags: Optional[List[str]] = None,
                         defines: Optional[List[str]] = None,
                         salvage: str = "files",
                         focus_files: Optional[List[str]] = None,
                         only_kernels: Optional[List[str]] = None,
                         prefetch_also: Optional[Dict[str, list]] = None,
                         adopt_orig=None,
                         cancel=None,
                         _guard: Optional[_ShadowReaderGuard] = None,
                         on_parts_ready=None,
                         skip_identity: bool = False,
                         proof_link: Optional[str] = None,
                         split_ptx: Optional[str] = None,
                         on_orig_cubin=None,
                         on_orig_failed=None,
                         linked_split: Optional[LinkedSplit] = None,
                         verbatim: bool = False,
                         quick: bool = False,
                         compiled_original: Optional[str] = None,
                         original_ready=None,
                         original_listed=None,
                         preview=None,
                         **split_kw) -> VerifiedTreeSplit:
    """The body of :func:`split_tree_verified` — see its docstring."""
    return _TreeVerifyRun(
        path=path, project_root=project_root, shadow_dir=shadow_dir, arch=arch, opt=opt,
        workdir=workdir, includes=includes, extra_flags=extra_flags, defines=defines,
        focus_files=focus_files, only_kernels=only_kernels, prefetch_also=prefetch_also,
        adopt_orig=adopt_orig, cancel=cancel, guard=_guard, on_parts_ready=on_parts_ready,
        skip_identity=skip_identity, proof_link=proof_link, split_ptx=split_ptx,
        on_orig_cubin=on_orig_cubin, on_orig_failed=on_orig_failed, linked_split=linked_split,
        verbatim=verbatim, quick=quick, compiled_original=compiled_original,
        original_ready=original_ready, original_listed=original_listed, split_kw=split_kw,
        preview=preview,
    ).run()


def _tidy(p: str) -> str:
    """An absolute path without its empty and "." components, every ".." kept."""
    return os.sep + os.sep.join(c for c in p.split(os.sep) if c not in ("", os.curdir))


def _under(path: str, top: str) -> bool:
    return path == top or path.startswith(top + os.sep)


def _spelled_rel(dep: str, root: str, bases: List[str]) -> Optional[str]:
    """``dep`` (tidied, as the preprocessor spelled it) as both proof sides spell it through the
    link: the longest in-project search base it is spelled under becomes that base's path in the
    tree, as proof_link.linked_include_flags respells it, and the rest stays as spelled, ".."
    included. None when no in-project base spells it, so both sides read it unchanged."""
    best = None
    for b in bases:
        tb = _tidy(os.path.join(os.getcwd(), b))
        if dep.startswith(tb.rstrip(os.sep) + os.sep) and (best is None or len(tb) > len(best[0])):
            best = (tb, os.path.realpath(tb))
    # the longest base decides: one whose real path lies outside the root is not respelled
    if best is None or not _under(best[1], root):
        return None
    best = (best[0], os.path.relpath(best[1], root))
    tail = dep[len(best[0].rstrip(os.sep)) + 1:]
    return tail if best[1] == os.curdir else os.path.join(best[1], tail)


def _lookup(spelled: str) -> Optional[Tuple[List[str], str]]:
    """The directories a lookup of ``spelled`` enters and the path it ends at, with ".." taken by
    text, which is how the kernel takes it where no directory is a symlink (as in the split tree,
    whose directories are all real). None when it climbs above the tree."""
    cur: List[str] = []
    dirs: List[str] = []
    parts = spelled.split(os.sep)
    for c in parts[:-1]:
        if c == os.pardir:
            if not cur:
                return None
            cur.pop()
        elif c not in ("", os.curdir):
            cur.append(c)
            dirs.append(os.sep.join(cur))
    return dirs, os.sep.join(cur + [parts[-1]])


def _claimed_inodes(root: str, claimed: set) -> Dict[tuple, str]:
    out: Dict[tuple, str] = {}
    for c in claimed:
        try:
            st = os.stat(os.path.join(root, c))
        except OSError:
            continue
        out[(st.st_dev, st.st_ino)] = c
    return out


def _claimed_as(real: str, root: str, claimed: set, inodes: Dict[tuple, str]) -> Optional[str]:
    """The claimed file that ``real`` is: by its path in the tree, or, for a hard link, which no
    path shows, by its inode."""
    if _under(real, root) and os.path.relpath(real, root) in claimed:
        return os.path.relpath(real, root)
    try:
        st = os.stat(real)
    except OSError:
        return None
    return inodes.get((st.st_dev, st.st_ino))


def _nvcc_only_headers(deps: List[str], root: str, bases: List[str], shadow: str,
                       claimed: set) -> Tuple[List[tuple], List[str]]:
    """How to mirror the headers nvcc reads (``deps``, as it spelled them) that the split tree
    lacks, and the files the splitter claimed (``claimed``: its emitted paths) that are missing,
    which no mirror may fill. Every mirror is a link placed where the split side's lookup of the
    spelling ends: ("split", rel, claimed_rel, dirs) for a file the splitter claimed, by path or
    inode, which links to the tree's own split copy, and ("link", rel, target, dirs) for any other
    file, which links to the very file the original reads, so no byte is copied and a jail that
    cannot read a target outside the root fails both sides. ``dirs`` are the directories the
    lookup enters. A spelling that passes through a symlinked directory is not mirrored, because
    the split tree has none, so its lookup would end elsewhere (_mirror_misreads names it)."""
    inodes = _claimed_inodes(root, claimed)
    mirrors, dropped, seen = [], [], set()
    for dep in deps:
        spelled = _spelled_rel(dep, root, bases)
        found = _lookup(spelled) if spelled is not None else None
        if found is None:
            continue
        dirs, rel = found
        if rel in seen or os.path.lexists(os.path.join(shadow, rel)):
            continue
        if not all(os.path.isdir(os.path.join(root, d)) and not os.path.islink(os.path.join(root, d))
                   for d in dirs):
            continue
        seen.add(rel)
        real = os.path.realpath(dep)
        c = _claimed_as(real, root, claimed, inodes)
        if c is not None:
            if not os.path.lexists(os.path.join(shadow, c)):
                dropped.append(c)
            elif c != rel:
                mirrors.append(("split", rel, c, dirs))
        elif os.path.isfile(real):
            mirrors.append(("link", rel, real, dirs))
    return mirrors, sorted(set(dropped))


def _mirror_misreads(deps: List[str], root: str, bases: List[str], shadow: str,
                     claimed: set) -> List[str]:
    """The headers (as nvcc spelled them) the split side would not read as the proof requires:
    a file the splitter claimed, by path or inode, as the split tree's copy, and any other file
    as the very file the original reads. A claimed file reached through no in-project base is
    read unchanged by both sides, so its split would never be compiled."""
    inodes = _claimed_inodes(root, claimed)
    tree = os.path.realpath(shadow)
    bad = []
    for dep in deps:
        real = os.path.realpath(dep)
        c = _claimed_as(real, root, claimed, inodes)
        spelled = _spelled_rel(dep, root, bases)
        if spelled is None:
            if c is not None:
                bad.append(dep)
            continue
        got = os.path.realpath(os.path.join(tree, spelled))
        want = os.path.realpath(os.path.join(tree, c)) if c is not None else real
        if got != want or not os.path.isfile(got):
            bad.append(dep)
    return bad


def _same_bytes(a: str, b: str) -> bool:
    try:
        with open(a, "rb") as fa, open(b, "rb") as fb:
            return fa.read() == fb.read()
    except OSError:
        return False


def _real_through(p: str, link: str, target: str) -> Tuple[str, Optional[str]]:
    """The real path of ``p`` as the compile resolved it while ``link`` named ``target`` (a real
    path), whatever ``link`` names now: each symlink resolved before a ".." after it, as the
    kernel resolves a path. A relative ``p`` is taken from the cwd. Also the path, relative to
    ``target``, of the first link inside ``target`` that led out of it, or None."""
    link = os.path.normpath(os.path.abspath(link))
    lk = os.path.join(os.path.realpath(os.path.dirname(link)), os.path.basename(link))
    return _walk_through(p if os.path.isabs(p) else os.path.join(os.getcwd(), p), lk, target, 0)


def _walk_through(p: str, lk: str, target: str, hops: int) -> Tuple[str, Optional[str]]:
    """_real_through's walk of the absolute path ``p``, one component at a time: ``lk``, the link
    as a real directory plus its name, reads as ``target``, and a symlink's own target is walked
    the same way, so one that goes through the proof link reads as the split tree too."""
    cur, out = os.sep, None
    for part in p.split(os.sep):
        if part in ("", "."):
            continue
        if part == "..":
            cur = os.path.dirname(cur)      # cur is a real path, so this is where ".." leads
            continue
        nxt = os.path.join(cur, part)
        if nxt == lk:
            cur = target
            continue
        if not os.path.islink(nxt):
            cur = nxt
            continue
        if hops >= 40:                      # a loop: the kernel gives up there too
            return os.path.realpath(nxt), out
        real, inner = _walk_through(os.path.join(cur, os.readlink(nxt)), lk, target, hops + 1)
        if out is None:
            out = (os.path.relpath(nxt, target) if _under(cur, target) and not _under(real, target)
                   else inner)
        cur = real
    return cur, out


def _line_table_misreads(paths: set, link: str, shadow: str, root: str, claimed: set,
                         mirrored: tuple = ()) -> Tuple[Dict[str, List[str]], List[str], set]:
    """What the split cubin's line table (the source paths its code came from, which the artifact
    maps SASS rows by) shows. Returns the claimed files whose code came from the original rather
    than their split copy, each with the paths that show it (a path outside the split tree that
    is a claimed file, by real path or by inode, whose split copy differs, as through an absolute
    #include, a forced include or an include dir outside the root); the paths inside the split
    tree that the splitter did not write (a leftover that contributed code); and the claimed
    files whose split copy contributed code. A path spelled through the proof link is read as the
    split tree's, which the link named while the split compiled, and a ".." after a symlink leaves
    where the symlink leads, as it did for the compile (_real_through). A path that leaves the
    split tree through a link other than the mirror links this proof wrote (``mirrored``, their
    paths in the tree) and reaches no claimed file is a leftover too."""
    inodes = _claimed_inodes(root, claimed)
    tree = os.path.realpath(shadow)
    files: Dict[str, List[str]] = {}
    leftovers: List[str] = []
    seen: set = set()
    walked: dict = {}
    for p in sorted(paths):
        if toolbox.visible_path(p, walked) is None:
            # a #line can name any path: one the read jail hides is no file the split compile
            # read, as a missing one outside the tree is not (pipeline_rows._path_keys alike)
            continue
        q, out = _real_through(p, link, tree)
        if _under(q, tree):
            rel = os.path.relpath(q, tree)
            if rel in claimed:
                seen.add(rel)
            else:
                leftovers.append(p)
            continue
        c = _claimed_as(q, root, claimed, inodes)
        if c is not None:
            if not _same_bytes(os.path.join(root, c), os.path.join(tree, c)):
                files.setdefault(c, []).append(p)
        elif out is not None and out not in mirrored:
            leftovers.append(p)
    return files, leftovers, seen


def _apply_mirrors(tree: str, mirrors: List[tuple]) -> None:
    """Write each mirror the tree does not already hold (a re-emit may have written it). A
    claimed file's link is relative, so a trial's private tree reads its own split copy."""
    made = set()
    for kind, rel, target, dirs in mirrors:
        for d in list(dirs) + [os.path.dirname(rel)]:
            if d not in made:               # never through a link an older build left
                real_dirs(tree, d)
                made.add(d)
        dst = os.path.join(tree, rel)
        if os.path.lexists(dst):
            continue
        if kind == "split":
            os.symlink(os.path.relpath(os.path.join(tree, target), os.path.dirname(dst)), dst)
        else:
            os.symlink(target, dst)


def _unapply_mirrors(tree: str, mirrors: List[tuple]) -> None:
    for _kind, rel, _target, _dirs in mirrors:
        p = os.path.join(tree, rel)
        if os.path.islink(p):
            with contextlib.suppress(FileNotFoundError):
                os.unlink(p)


_WRITTEN_KEY = "lineinfo_split_tree_written"


def _written_list(shadow: str) -> str:
    """Where a proof lists what it wrote into its split tree (each emitted file and mirror),
    beside the tree so the take's digest of the tree never sees it."""
    return os.path.normpath(os.path.abspath(shadow)) + ".written.json"


def _read_written(shadow: str) -> Optional[dict]:
    """The list, {} when there is none, or None when its path holds anything else, which is
    then never read as one, removed or replaced."""
    p = _written_list(shadow)
    if not os.path.lexists(p):
        return {}
    if os.path.islink(p):
        return None
    try:
        with open(p) as fh:
            doc = json.load(fh)
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) and doc.get(_WRITTEN_KEY) == 1 else None


def _note_written(shadow: str, rels: List[str]) -> bool:
    """Add ``rels`` to the list; False when its path holds anything else."""
    doc = _read_written(shadow)
    if doc is None:
        return False
    have = [r for r in doc.get("paths", []) if isinstance(r, str)]
    add = [r for r in rels if r not in have]
    if not add and doc:
        return True
    # 0600 as it always was; a build's own record, rebuilt with it, so unflushed
    _rio.atomic_write_json(_written_list(shadow), {_WRITTEN_KEY: 1, "paths": have + add},
                           fsync=False, create_mode=0o600, mkdir=True)
    return True


def _clear_earlier_writes(shadow: str) -> None:
    """Remove what an earlier proof wrote into this split tree. A build's tree outlives the
    build, so a later build would read it: a header the parse no longer reads would keep its old
    split, and an old mirror would stand in for an edited header. Only listed paths that sit in
    the tree itself go (never through a symlinked directory)."""
    doc = _read_written(shadow)
    if not doc:
        return
    top = os.path.realpath(shadow)
    for rel in doc.get("paths", []):
        if not isinstance(rel, str):
            continue
        rel = os.path.normpath(rel)
        if os.path.isabs(rel) or rel == os.curdir or rel.startswith(os.pardir):
            continue
        p = os.path.join(shadow, rel)
        if os.path.realpath(os.path.dirname(p)) != os.path.normpath(os.path.join(top, os.path.dirname(rel))):
            continue
        if os.path.islink(p) or os.path.isfile(p):
            with contextlib.suppress(FileNotFoundError):
                os.unlink(p)
    with contextlib.suppress(FileNotFoundError):
        os.unlink(_written_list(shadow))


def _mirror_originals(shadow: str, r, srcs) -> None:
    """Overwrite the shadow tree with the ORIGINAL file contents (verbatim), the bytes ``srcs``
    holds by absolute path, since the text a decoder made of them may tokenize differently. A file
    the emit rewrote although it split nothing (a one-line for goes on three lines) loses its
    parts and line map, which name the rewritten lines."""
    changed = {f.path for f in r.files if f.output_src != f.orig_src}
    r.parts = [p for p in r.parts if p.file not in changed]
    for f in r.files:
        dst = os.path.join(shadow, f.path)
        os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
        if os.path.lexists(dst):            # a link or a hard link (splitter.real_dirs)
            os.unlink(dst)
        with open(dst, "wb") as fh:
            fh.write(srcs[f.abs_path])
        f.output_src = f.orig_src
        if f.path in changed:
            f.line_map = None


def _failed_stderr(result) -> Optional[str]:
    """A failed compile's whole stderr when it is a verdict on the source
    (``nvtools.failed_on_the_source``); None for a kill, a cancel, a tool that died or an exit
    with no diagnostic, which the caller compiles again rather than report."""
    if result is None or not nvtools.failed_on_the_source(result):
        return None
    return result.stderr or ""


def _read_text(path: str) -> Optional[str]:
    """A source file's text, or None when it cannot be read or decoded (which confirms nothing)."""
    try:
        with open(path) as fh:
            return fh.read()
    except (OSError, UnicodeDecodeError):
        return None


def _confirmed_stderr(result) -> Optional[str]:
    """The stderr of a failure the early original compile saw twice in a row (``lis_confirmed``),
    the only one reported without compiling again; None for any single failure."""
    if not getattr(result, "lis_confirmed", False):
        return None
    return _failed_stderr(result)


def _result_verbatim(r, shadow, root, arch, verified, note,
                     orig_cubin=None, split_cubin=None,
                     split_ptx=None,
                     shadow_reader_valid: bool = True,
                     orig_stderr: Optional[str] = None,
                     search: Optional[dict] = None,
                     mirrors: Optional[List[tuple]] = None) -> VerifiedTreeSplit:
    # ``r`` is the disable-all tree, byte-identical to the originals, so provenance holds
    files = [{"path": f.path, "orig_source": f.orig_src,
              "split_source": f.orig_src} for f in r.files]
    return VerifiedTreeSplit(
        files=files, shadow_dir=shadow, project_root=root,
        output_src=files[0]["orig_source"], parts=[p.to_dict() for p in r.parts],
        verified=verified, arch=arch, note=note, stmts_split=0,
        num_targets=r.num_targets, notes=list(r.notes), parse_mode=r.parse_mode,
        orig_cubin=orig_cubin, split_cubin=split_cubin, split_ptx=split_ptx,
        # every verbatim path re-emits the tree, so a reader of the split tree is stale
        shadow_reader_valid=shadow_reader_valid,
        reverted=list(r.reverted), reverted_sha256=dict(r.reverted_sha256),
        orig_stderr=orig_stderr, search=search, mirrors=list(mirrors or ()))
