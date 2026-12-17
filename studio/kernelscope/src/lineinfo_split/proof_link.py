"""The per-build proof link: one symlink both sides of an identity proof compile through,
so the original and the split tree see byte-identical argv. A flock marks a link live;
a sweep removes only dead builds' links."""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import os
import re
import shutil
import threading
import uuid
from typing import Dict, List, Optional

from rsi_core import io as _rio

from . import nvtools, stages
# the link's names live in the base-layer beside_source, because the parse cache skips them too
from .beside_source import NAME_RE as PROOF_LINK_NAME_RE, PREFIX as PROOF_LINK_PREFIX
from .depscache import _DIR_OPTS, _HOST_OPTS
from .nvtools_compile import host_search_folders, search_options, spelled


class BuildCancelled(RuntimeError):
    """Raise at a build checkpoint when the owner requests cancellation.
    Compiler cancellation results must unwind before becoming salvage verdicts."""


def _check_cancel(cancel, where: str) -> None:
    """Raise :class:`BuildCancelled` if ``cancel()`` says stop."""
    if cancel is not None and cancel():
        raise BuildCancelled(
            "the build was cancelled before %s (its owner started another "
            "build for the same source tree)" % where)


#: the names a build keeps beside its kernel only while it compiles: nvcc's scratch directory and the proof
#: link with its lock and the staging links that repoint it (point_proof_link). The AST memo's listing leaves
#: them out (entries._ast_scratch), and gets them through verify, so the link's name stays in the proof.
BUILD_SCRATCH_PREFIXES = (nvtools.NVCC_SCRATCH_PREFIX, PROOF_LINK_PREFIX)


_LIVE_PROOF_LOCKS: Dict[str, int] = {}


def mint_proof_link(tmp: str, unique_only: bool = False) -> str:
    """A per-build proof-link path (not yet created) plus its liveness: ``<link>.lock``,
    flock-held by this process until :func:`release_proof_link`. A sibling's sweep tests
    that flock, which the kernel drops the instant a process dies. ``unique_only`` never takes
    the stable name, which published cubins embed (docs/BYTE_IDENTICAL_BUILDS.md): a side link,
    such as the compile-error probe's, must not take it from the build that owns it."""
    os.makedirs(tmp, exist_ok=True)
    stable = os.path.join(
        tmp, PROOF_LINK_PREFIX + hashlib.sha256(
            os.path.realpath(tmp).encode()).hexdigest()[:8])
    unique = os.path.join(tmp, PROOF_LINK_PREFIX + uuid.uuid4().hex[:8])
    for link in ((unique,) if unique_only else (stable, unique)):
        fd = _lock_live(link + ".lock")
        if fd is not None:
            _LIVE_PROOF_LOCKS[link] = fd
            return link
    raise OSError("no lockable proof-link name in " + tmp)


def _lock_live(path: str, tries: int = 8) -> Optional[int]:
    """Open and flock ``path`` -> the fd, or None while another holder has it. A holder's
    release can unlink and close the file between this open and this flock, and the flock then
    succeeds on an orphaned inode the next sweep cannot see, which deletes the live link as a dead
    leftover: so the lock counts only while the path still names the inode it holds."""
    for _ in range(tries):
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return None
        try:
            held, named = os.fstat(fd), os.stat(path)
            if (held.st_dev, held.st_ino) == (named.st_dev, named.st_ino):
                return fd
        except FileNotFoundError:
            pass
        os.close(fd)                    # an orphan: open the name again
    return None


def release_proof_link(link: str) -> None:
    """End a build: remove the link and its lockfile, then drop the flock. While it is
    held, a concurrent mint of the same name falls back to a unique one, so nothing removed
    here can be a live build's. Only the minting owner removes anything."""
    fd = _LIVE_PROOF_LOCKS.pop(link, None)
    if fd is None:
        return
    for p in (link, link + ".lock"):
        try:
            os.unlink(p)
        except OSError:
            pass
    try:
        os.close(fd)
    except OSError:
        pass


def point_proof_link(link: str, target: str) -> str:
    """Atomically (re)point ``link`` at ``target`` (unique temp symlink + rename): never
    absent, no colliding flips, a crash leaves the last committed state."""
    tmp = "%s.t%d-%s" % (link, os.getpid(), uuid.uuid4().hex[:8])     # PROOF_LINK_NAME_RE names it
    os.symlink(os.path.realpath(target), tmp)
    try:
        os.replace(tmp, link)
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return link


def sweep_stale_proof_links(tmp: str, keep: str = "") -> None:
    """Remove proof links DEAD builds left behind (crash repair)."""
    try:
        names = os.listdir(tmp)
    except OSError:
        return
    keep_base = os.path.basename(keep) if keep else ""
    for n in names:
        if not n.startswith(PROOF_LINK_PREFIX):
            continue
        if keep_base and n.startswith(keep_base):
            continue
        owner = n.split(".", 1)[0]           # staging names share the owner
        # keep the test flock held across the deletion: the name is reused, and a mint in
        # between would otherwise lose its live entry to this sweep
        lfd = None
        try:
            lfd = os.open(os.path.join(tmp, owner + ".lock"), os.O_RDWR)
        except OSError:
            lfd = None                       # no lockfile: a dead leftover
        if lfd is not None:
            try:
                fcntl.flock(lfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                os.close(lfd)
                continue                     # held elsewhere: LIVE
        try:
            p = os.path.join(tmp, n)
            if n.endswith(".lock"):
                # delete a lockfile only under its own held flock
                if lfd is not None:
                    try:
                        os.unlink(p)
                    except OSError:
                        pass
            elif os.path.islink(p):
                try:
                    os.unlink(p)
                except OSError:
                    pass
        finally:
            if lfd is not None:
                os.close(lfd)


def linked_include_flags(extra: Optional[List[str]], orig_root: str, link: str) -> List[str]:
    """Respell in-project include directories through the proof link, so the whole closure
    flips between trees; external paths pass unchanged. The flags are read as the final gate reads
    them (nvtools_compile.search_options), so an option that takes another tool's flags, a macro or
    a file keeps its value: the "-I=DIR" form and each directory of a comma list are respelled, as
    nvcc reads them, and so is each search folder of the host compiler values, read in order as one
    run of the host compiler's options (nvtools_compile.host_search_folders), whose other options
    stay as written. A comma list is respelled part by part and joined again, so a folder whose name
    holds a comma keeps it, and the gate refuses it."""
    root = os.path.realpath(orig_root)

    def _map(d: str) -> str:
        rd = os.path.realpath(d)
        if rd == root:
            return link
        if rd.startswith(root + os.sep):
            return os.path.join(link, os.path.relpath(rd, root))
        return d

    out: List[str] = []
    waiting = None          # a host search option whose folder is the next host value's first option
    for opt, value, form in search_options(extra or [], lenient=False):
        if opt in _DIR_OPTS and isinstance(value, str):
            # nvcc splits these options' values at commas
            value = ",".join(_map(d) if d else d for d in value.split(","))
        elif opt in _HOST_OPTS and isinstance(value, str):
            value, waiting = host_search_folders(value, _map, waiting)
        out += spelled(opt, value, form)
    return out


def search_dirs(includes: Optional[List[str]], root: str) -> List[str]:
    """A build's header search: its include dirs in their order, or the project root alone when
    it names none (buildmemo.tree_search_dirs reads the same rule back from a tree's record). The
    parse, both proof compiles, phase A's compile, PTX and dependency scan all search these, so a
    header resolves to the same file everywhere, and a tree's include_dirs ["inc", "."] are its
    order, "." where the user put it (op_schemas: "-I dirs")."""
    return list(includes) if includes else [os.path.realpath(root)]


def linked_search_flags(extra: Optional[List[str]], orig_root: str, link: str,
                        includes: Optional[List[str]] = None) -> List[str]:
    """The proof's include search, through the link: ``extra`` respelled, behind the root only
    when the build names no include dir (``includes``, the build's :func:`search_dirs`; raw -I
    flags in the nvcc flags never count, since the parse and the readers do not see them). A
    leading root before ["inc", "."] made the two proof sides disagree with the parse: the
    original found <h> at the root, the split tree, which mirrors what the parse read, found
    inc/h, and no such build could prove."""
    return ([] if includes else ["-I", link]) + linked_include_flags(extra, orig_root, link)


# flags under which a tool past nvcc's front end may still read a source path (embedded source,
# device debug) or another arch's front end may still run (parallel or multiple targets), and
# options files, which can hold any of them
_NO_EARLY_FLIP = re.compile(r"-G$|--device-debug|-src-in-ptx|--source-in-ptx|-t\d|-t$|"
                            r"--threads|-gencode|--generate-code|-split-compile|--split-compile|"
                            r"-optf|--options-file")


def early_flip_refusal(extra: Optional[List[str]]) -> Optional[str]:
    """Why the link may not flip to the split tree while the original still compiles, or None
    when it may, once that nvcc is past its front end (nvtools._FrontEndWatch)."""
    if os.environ.get("KSCOPE_PROOF_OVERLAP", "1") == "0":
        return "KSCOPE_PROOF_OVERLAP=0"
    if not nvtools.can_watch_front_end():
        return "/proc lists no child processes here, so nvcc's front end cannot be watched"
    if os.environ.get("NVCC_PREPEND_FLAGS") or os.environ.get("NVCC_APPEND_FLAGS"):
        return "NVCC_PREPEND_FLAGS or NVCC_APPEND_FLAGS is set and may hold any flag"
    bad = next((a for a in (extra or []) if _NO_EARLY_FLIP.match(a)), None)
    if bad is not None:
        return "%s may read a source after nvcc's front end" % bad
    rel = nvtools.nvcc_release()
    if rel not in nvtools.FRONT_END_VERIFIED_RELEASES:
        return ("nvcc reports release %s, and the early flip was verified on %s only"
                % (rel or "unknown", " and ".join(nvtools.FRONT_END_VERIFIED_RELEASES)))
    return None


class PendingOriginal:
    """The proof's original-side compile, still running in its own thread. ``past`` is set once
    its nvcc reads no more project paths, so the link may flip to the split tree then and the
    split compile overlaps the original's cicc and ptxas; a compile that ends before that is
    seen through its future. Join or abort it on every path: abort cancels it, and both wait
    for the thread. ``failed`` is set as soon as its own compile fails, before the probe that
    confirms the failure, and the split compile stops then, since a failed original answers the
    build either way."""

    def __init__(self, future, stop, past, pool, failed: Optional[threading.Event] = None):
        self.future, self.stop, self.past, self.pool = future, stop, past, pool
        self.failed = failed if failed is not None else threading.Event()

    def wait_past(self, cancel) -> None:
        while not self.past.wait(0.02) and not self.future.done():
            _check_cancel(cancel, "the original-side proof compile")

    def join(self):
        try:
            return self.future.result()
        finally:
            # do not leave nvcc reading a link the next request may repoint
            self.stop.set()
            self.pool.shutdown(wait=True)

    def abort(self) -> None:
        self.stop.set()
        self.pool.shutdown(wait=True)

    def when_done(self, fn) -> None:
        self.future.add_done_callback(lambda _f: fn())


def original_ptx(cubin: str) -> str:
    """Where the compile of an original-side ``cubin`` keeps its PTX, which a split build that is
    that same compile takes (compile_linked_pair's ``same_tree``)."""
    return os.path.splitext(cubin)[0] + ".ptx"


def _move_kept_ptx(kept: str, dst: str) -> None:
    """Move the PTX a compile kept, a finished file, to ``dst``, which is then that PTX or absent,
    never a previous build's. A rename of a whole file, so it writes nothing of its own."""
    try:
        os.replace(kept, dst)
    except FileNotFoundError:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(dst)


def _take_original(oc: str, sc: str, split_ptx: Optional[str]) -> None:
    """The split side becomes the original side: ``sc`` a whole copy of ``oc`` (a copy, so a later
    write of either file never changes the other), and ``split_ptx`` the PTX kept beside ``oc``
    (original_ptx), or absent, never a previous build's."""
    with open(oc, "rb") as src, _rio.atomic_open(sc, fsync=False) as dst:
        shutil.copyfileobj(src, dst)
    if split_ptx:
        _move_kept_ptx(original_ptx(oc), split_ptx)


def compile_linked_pair(link: str, orig_root: str, split_root: str,
                        main_rel: str, *, arch: str, opt: str,
                        base_extra: Optional[List[str]], oc: str, sc: str,
                        reuse_orig: bool = False,
                        adopt=None, cancel=None,
                        map_includes: bool = False,
                        split_ptx: Optional[str] = None,
                        original_result=None,
                        includes: Optional[List[str]] = None,
                        original_pending: Optional[PendingOriginal] = None,
                        adopt_split=None, same_tree: bool = False, original_listed=None):
    """Compile both trees through identical link-spelled argv, flipping between sides:
    (source spelling, flags, original result or None, split result). An adopted original
    skips its compile; on its failure the flip never happens. A pending original flips as
    soon as its nvcc is past the front end, and is joined before the return.
    ``original_listed()``, when given, is called before the return once ``adopt`` was asked: it
    waits for phase A's listing of its original where the split's listings may render from it
    (pipeline.PhasedBuild._original_listed), so the caller's disassembly wave finds it held.
    ``adopt_split(spell_main, spell_extra)`` may answer the split side with the result of the very
    same compile, already made into ``sc`` (verify.LinkedSplit), and then none runs. It is asked
    only right after the original was adopted, whose checks re-read every input of the
    translation unit. ``same_tree`` says the split tree holds the original's bytes in every file,
    so the original side's compile is the split's too (_take_original): the link never flips,
    no split compile runs, and the split result is None."""
    spell_main = os.path.join(link, main_rel)
    spell_extra = (linked_search_flags(base_extra, orig_root, link, includes) if map_includes
                   else ["-I", link] + list(base_extra or []))
    if original_pending is not None and same_tree:
        # no split compile will read the link, so the original is joined with no flip
        original_result, original_pending = original_pending.join(), None
        _check_cancel(cancel, "the original-side proof compile")
    if original_pending is not None:
        try:
            # the split compile reads the link, so it waits for the original's nvcc to pass its
            # front end (the build profile's critical path starts the compile after this)
            with stages.span("split:wait_original"):
                original_pending.wait_past(cancel)
            failed = original_pending.failed
            if original_pending.future.done() or failed.is_set():
                r1 = original_pending.join()
                _check_cancel(cancel, "the original-side proof compile")
                if r1.returncode != 0:
                    return spell_main, spell_extra, r1, None
            point_proof_link(link, split_root)

            def split_cancel():
                # the original can still fail in cicc after its front end let this start
                return failed.is_set() or (cancel is not None and bool(cancel()))
            with stages.span("split_compile"):
                r2 = nvtools.compile_cubin(spell_main, sc, arch=arch, opt=opt,
                                           extra=spell_extra, cancel=split_cancel,
                                           **({"ptx_path": split_ptx} if split_ptx else {}))
            _check_cancel(cancel, "the split-side proof compile")
        except BaseException:
            original_pending.abort()
            raise
        r1 = original_pending.join()
        _check_cancel(cancel, "the original-side proof compile")
        if r1.returncode != 0:
            return spell_main, spell_extra, r1, None
        return spell_main, spell_extra, r1, r2
    if original_result is not None and original_result.returncode != 0:
        return spell_main, spell_extra, original_result, None
    r1 = original_result
    adopted = asked = False
    if not (reuse_orig and os.path.isfile(oc)):
        if adopt is not None:
            asked = True
            try:
                p_ad, _why = adopt()
            except Exception:
                p_ad = None
            if p_ad:
                shutil.copyfile(p_ad, oc)
                adopted = True
                # the PTX phase A's compile kept goes with its cubin
                _move_kept_ptx(original_ptx(p_ad), original_ptx(oc))
        if not adopted:
            point_proof_link(link, orig_root)
            r1 = nvtools.compile_cubin(spell_main, oc, arch=arch, opt=opt,
                                       extra=spell_extra, cancel=cancel,
                                       **({"ptx_path": original_ptx(oc)} if same_tree and split_ptx else {}))
            _check_cancel(cancel, "the original-side proof compile")
            if r1.returncode != 0:
                return spell_main, spell_extra, r1, None
    if same_tree:
        _take_original(oc, sc, split_ptx)
        r2 = None
    else:
        point_proof_link(link, split_root)
        r2 = adopt_split(spell_main, spell_extra) if adopt_split is not None and adopted else None
        if r2 is None:
            with stages.span("split_compile"):
                r2 = nvtools.compile_cubin(spell_main, sc, arch=arch, opt=opt,
                                           extra=spell_extra, cancel=cancel,
                                           **({"ptx_path": split_ptx} if split_ptx else {}))
        _check_cancel(cancel, "the split-side proof compile")
    if asked and original_listed is not None:
        # the split compiled beside phase A's disassembly; the pair's listings are read after this
        original_listed()
    return spell_main, spell_extra, r1, r2
