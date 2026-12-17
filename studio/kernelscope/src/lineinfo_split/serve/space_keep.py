"""What an old-data free keeps (serve/space_free.py:free_old): the plan texts it reads for the names
they hold, the retention rules' answers over old results and versions, and each version's file set,
which the workspace's memo keeps. serve/space.py re-exports every name here.

Tests patch some of these names on serve/space.py, so the code here reads each name a test patches
(``_MAX_READ``, ``_OVERLAP``, ``_TEXT_MAX``, ``_chunks``, ``_save_file_sets``), and the one name it
takes from space_free.py (``_plan_scope``, which would otherwise be a circular import), through
:func:`_sp` when it runs.
"""
from __future__ import annotations

import json
import os
import re
import stat
import time
from collections import Counter
from typing import Dict, NamedTuple, Optional, Tuple

from rsi_core.identity import RACY_NS, stat_sig

from .space_report import MEMO_DEPS, MEMO_FAMILIES, PRODUCTS, _artifact_import, _lstat_there, _names_in


def _sp():
    """serve/space.py, looked up when called, so that a test's patch of a name there reaches the code here."""
    from . import space
    return space


DAY_NS = 24 * 3600 * 10 ** 9
MAX_DAYS = 3660
BUILD_FILES = frozenset({"split.cubin", "split.ptx", "orig.cubin", "phase_a.orig.cubin", "orig.ptx",
                         "phase_a.orig.ptx"})
# the counts a free answers
COUNTS = ("runs", "run_notes", "captures", "comparisons", "failed_runs", "run_files", "cache_files",
          "build_files", "versions", "ledger_files", "folder_files", "input_files")
# the count each item kind the size rule removes adds to ("scratch": a run's scratch files)
_KIND_COUNT = {"run": "runs", "runnote": "run_notes", "capture": "captures", "compare": "comparisons",
               "failed": "failed_runs", "payload": "run_files", "scratch": "run_files", "version": "versions"}
# The kinds a free answers by, each with its freed bytes in the answer's ``kinds`` and, under ``kept``,
# the bytes (``<kind>.<reason>``) and the count (``<kind>.<reason>.n``) of what stayed for each reason
# of :data:`KEPT_WHY`. Every key is always there, so the owner's free adds people's answers key by key
# (usage.py:add_free).
KINDS = ("results", "ledger_h5", "versions", "caches", "build_files", "folders", "seed_inputs", "inputs")
# Why old data stays, by kind; the popover says each in words (webui/wsdata.js: KEPT_WORDS). "changed", in every kind a
# real free removes in batches: a text a batch reads changed before its store write, or the workspace changed under
# the seed line or a folder at every try (:data:`CHANGED`), or what the whole judgment let go is no longer the kind of
# thing it was (a folder claimed since, a kernel imported or deleted since, a run scratch group whose run row was
# stored since, a run no longer a bench ledger's alone), so it stays for the next free. "slow", in the kinds a store
# write judges: its batch's judgment inside the write passed :data:`IN_WRITE_S`, or the store was too busy to give it
# a write. A dry run says neither.
KEPT_WHY = {
    # a verdict, a review or a bookmark keeps it; a plan names it; a plan's code reads files; its removal would take
    # a newer item; a plan text or listing that is there could not be read ("history": every one that could not is a
    # plan history too big or broken to parse in one piece); only a bench ledger names it (its row and notes stay).
    # The texts' reasons are :func:`_text_why`'s, the one rule the whole judgment and each batch's ask
    "results": ("verdict", "plan", "reads", "young", "unread", "history", "ledger", "changed", "slow"),
    # the .h5 files and scratch files of runs only a bench ledger names, while the line ledger_h5 is off
    "ledger_h5": ("ledger", "changed", "slow"),
    # version_keeps' reasons; "work": a draft, a patch tree, a bench ledger, a tutorial or a run job names it (the
    # retention rows' other rules); "unread": a plan text, draft, patch tree or listing that is there could not be
    # read, so it may name any version ("history" as for the results); "reads" as for the results
    "versions": ("head", "verdict", "bookmark", "note", "imported", "plan", "reads", "result", "base", "source",
                 "work", "unread", "history", "changed", "slow"),
    # the schedule verdicts; the shadow tree and the memos a free keeps (KEPT_FAMILIES and any other)
    "caches": ("verdicts", "kept"),
    # an unclaimed folder with something in it written in the last N days, or that cannot be walked whole; one
    # holding a file no build or tool makes again (:func:`_remade`); one a plan or project text names a path into;
    # every one while a plan's code reads files, or while a plan text, listing or project document that is there
    # could not be read, since it may name or claim any of them ("history" as for the results)
    "folders": ("young", "files", "named", "reads", "unread", "history", "changed"),
    # plan inputs a Run draws again from their seeds (space_rules.regenerable_inputs), while the line
    # seed_inputs is off ("seeds"), or while it is on and a plan's code reads files or a text cannot be read
    "seed_inputs": ("seeds", "reads", "unread", "history", "changed"),
    # every other old plan input, kept whole
    "inputs": ("plan",),
}
# The optional lines a request may tick on or off (workspace_free's ``lines``), each with its default.
# A line that is off keeps its bytes, under its kind's kept reason. The seed line is on by default, since it
# takes only inputs a Run draws again byte for byte.
#
LINES = {"ledger_h5": True, "seed_inputs": True}
# a plan's text file is read for the runs and items it names in pieces of this size, each piece starting
# _OVERLAP bytes before the last one ended: longer than any id, item path or folder name the scans match, and
# than the longest match of _READS_FILES (its bounded import clause, under 1 MiB)
_MAX_READ = 16 << 20
_OVERLAP = 1 << 20
# the biggest plan-scope text a free reads: a bigger one counts as unread, which keeps all it might name, so no one
# such text slows a batch's judgment for longer than reading this much. The drafts, patch trees and
# bench ledgers that retention.protection reads in each version batch are read whole, as retention.py reads them
_TEXT_MAX = 64 << 20
# how many stat walks _Texts.now makes at most while waiting for the texts to settle (RACY_NS after their last change)
_SETTLE_WALKS = 3
_FREE_WHAT = "freeing old data"


def _versions_imported(data_dir: str, workdir: str, name: str) -> bool:
    """Whether kernel ``name``'s old versions stay as an imported kernel's (:func:`version_keeps`), asked
    as :func:`rebuildable` asks it: its marker, a catalog row from an import, or its artifact's ``import``
    block. A row or an artifact that is there but cannot be read counts as an import, so its versions
    stay; a kernel with no current artifact (no version is its working one) has no block to say so."""
    from .. import items, versions
    from ..catalog_heads import picker_row
    from ..launch.records import MARKER
    if os.path.lexists(os.path.join(workdir, name, MARKER)):
        return True
    try:
        row = picker_row(data_dir, name)
    except Exception:                              # noqa: BLE001 - an unreadable row: kept
        return True
    if isinstance(row, dict) and row.get("origin") is not None:
        return True
    try:
        path = versions.artifact_path(data_dir, name)
    except FileNotFoundError:                      # no current artifact, as after its head was deleted
        return False
    except (OSError, ValueError, items.ItemError):
        return True
    return _artifact_import(data_dir, name, path) is not False


def old_cache(parts) -> bool:
    """Whether the file at ``parts`` of a kernel's work directory is a cache an old-data free takes
    beyond :func:`recreatable`'s: a file of a memo family :data:`MEMO_FAMILIES` names, but a store
    rsi_core.nvdisasm set aside as another tool's (``*.pre-door*``, which serve/space_rules.py keeps
    too), and a scan record or code map of ``build_memo_deps`` (serve/buildmemo.py: a record whose code
    map is gone is scanned again)."""
    if len(parts) >= 3 and parts[0] == PRODUCTS and parts[1] in MEMO_FAMILIES:
        return not (parts[1] == "nvdisasm" and ".pre-door" in parts[-1])
    from ..code_identity import DIRNAME as CODE_MAPS
    return parts[0] == MEMO_DEPS and (len(parts) == 2 and parts[1].endswith(".json")
                                      or len(parts) >= 3 and parts[1] == CODE_MAPS)


# ---- what a free keeps among the results ---------------------------------------------------------

# a run's id, a version's id (a content id, or one kernel's instance of it), and an item store
# reference or a publication's path (items/<kind>/<id>[@<nonce>]/...)
_RUN_ID = re.compile(rb"rn_[0-9a-f]{24}")
_VERSION_ID = re.compile(rb"v_[0-9a-f]{24}(?:\.[0-9a-f]{12})?")
_ITEM_PATH = re.compile(rb"items/([a-z_]+)/([A-Za-z0-9_.+-]+)")
# a name a kernel folder could have, said as a part of a path or as a quoted string, as a plan may say
# ``../orphan/plans/x.data.h5`` or ``os.path.join(wd, "orphan")`` (:class:`_Texts`)
_PATH_NAME = re.compile(rb"""(?<![A-Za-z0-9_.-])[A-Za-z0-9_.-]{1,255}(?=[/\\"'])|(?<=[/\\"'])[A-Za-z0-9_.-]{1,255}""")
# a plan scope's text files: plans in any format and their retired copies (.prev), resolved plans,
# launch specs, plan histories, plan headers and project documents
_TEXT_SUFFIXES = (".toml", ".py", ".json", ".prev")
# a kernel's bench ledger, whose rows hold their own numbers, and its plan history, whose rows name the
# state each plan was saved for: they name every run and state they saw, which no plan reads for that
LEDGER, PLAN_HISTORY = "bench_ledger.json", "plan_versions.json"
# Python plan code that reads files, so it can pick its inputs among any kernel's runs or loose run files
# (``sorted(runs.glob("rn_*.h5"))[-1]``) where no text scan sees which. It is a "runs" path part, a glob
# (a whole word, so a TOML global_dim is none), a file open, listing or load, NumPy's and pandas' file
# readers, a compression, archive or pickle module named anywhere, or any KernelScope module but the
# reference helpers, the item store's readers among them. It errs towards keeping: a module
# counts wherever it is named, even when the plan only uses it in memory, because a miss can lose a plan's
# input while a false keep only frees less, and the dry run shows it. A plan that only finds a header
# (``os.path.join``, ``isfile``) matches none. It is read in a Python plan, a retired one (``.py.prev``)
# and the Python rows of a plan history (:func:`_history_reads`), whose texts a checkout restores. Code
# that still hides its reads stays an open problem until an evaluation records what it read.
_READS_FILES = re.compile(
    rb"""["'/\\]runs["'/\\]|\b[ir]?glob\b|h5py|\bopen\(|pathlib|\bPath\(|\.load\(|fromfile|FileIO"""
    rb"""|scandir|listdir|\bwalk\(|__file__|\.read_(?:bytes|text)\("""
    # an import of open or load, across a backslash or inside parentheses (a comment's own parentheses
    # too), bounded so a crafted file cannot make the search slow
    rb"""|\bimport\b(?:(?:[^\n]|\\\n){0,4096}|\s*\((?:[^()]|\([^()\n]{0,200}\)){0,4096})\b(?:open|load)\b"""
    rb"""|\b(?:gzip|lzma|bz2|zipfile|tarfile|shelve|dbm|pickle|mmap|fsspec|smart_open)\b"""
    rb"""|\b(?:Gzip|LZMA|BZ2|Zip)File\b|memmap|\b(?:loadtxt|genfromtxt|loadmat|open_file)\b"""
    rb"""|\bread_(?:csv|parquet|json|excel|feather|pickle|table|hdf|sql|fwf|orc|xml)\b"""
    # KernelScope's own modules, the item store's readers among them, but for the reference helpers
    # (lineinfo_split.quantref) that plans use to build their inputs
    rb"""|run_payloads|power_store|\blineinfo_split\b(?!\.quantref\b)""")
_PYTHON_TEXTS = (".py", ".py.prev")


class _Named(NamedTuple):
    """What the texts a free judges by name (:class:`_Texts`, :func:`_text_names`)."""
    runs: set           # run ids a plan-scope text other than a bench ledger names
    refs: set           # (kind, id) items a plan-scope text names by its store path
    reads: bool         # a Python plan or plan history has code that reads files
    ledger_runs: set    # run ids only a bench ledger names
    versions: set       # version ids a plan-scope text names, but for bench ledgers and plan histories' own rows
    folders: set        # names a plan-scope text says as a path part or a quoted string, but of its own kernel folder
    unread: list        # plan-scope texts, and listings of the plan scope, that are there but could not be read
                        # whole, or plan histories that could not be parsed whole: they may name anything
    work_versions: set  # version ids a draft, a patch tree or a bench ledger names (the retention rows keep them)
    work_unread: list   # drafts and patch trees, and listings of the drafts, that are there but could not be read:
                        # they may name any version
    broken: list        # of ``unread``, the plan histories read but too big or broken to parse in one piece


def _chunks(f):
    """The bytes of the open file ``f`` in pieces of :data:`_MAX_READ`, each but the first starting
    :data:`_OVERLAP` bytes before the last one ended, so every match a scan makes lies whole in a piece."""
    tail = b""
    while data := f.read(_sp()._MAX_READ):
        yield tail + data
        tail = (tail + data)[-_sp()._OVERLAP:]


def _merged(parts, unread=(), work_unread=()) -> _Named:
    """One :class:`_Named` of what the texts ``parts`` (each a :class:`_Named`) name, with the listings that failed,
    ``unread`` of the plan scope and ``work_unread`` of the drafts."""
    runs, refs, ledger, versions, folders, work_versions = set(), set(), set(), set(), set(), set()
    reads, unread, work_unread, broken = False, list(unread), list(work_unread), []
    for n in parts:
        runs |= n.runs
        refs |= n.refs
        reads = reads or n.reads
        ledger |= n.ledger_runs
        versions |= n.versions
        folders |= n.folders
        unread += n.unread
        work_versions |= n.work_versions
        work_unread += n.work_unread
        broken += n.broken
    return _Named(runs, refs, reads, ledger - runs, versions, folders, unread, work_versions, work_unread, broken)


def _absent(path: str) -> bool:
    """Whether a text that could not be opened names nothing: it is not there, or it is a link or no regular
    file. A path whose lstat fails for any other reason is there but unreadable."""
    try:
        return not stat.S_ISREG(os.lstat(path).st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return True
    except OSError:
        return False


def _text_names(path: str, workdir: str, work: bool = False) -> Tuple[_Named, Optional[tuple]]:
    """``(what the text file at path names, its stat signature as read)``, the signature None when the file
    changed while it was read, which makes it unread, or was not read. A plan-scope text (:func:`_plan_scope`) is read whole in pieces
    (:func:`_chunks`) for a run's id anywhere (a binding of its scratch .h5 or of its payload, whose id carries the
    run's), a version's id, an item store path and a name a kernel folder could have. A plan may read any of them as
    its input, in its text, its history or a header it imports, so the free keeps them rather than parse every format
    a plan can say a path in. A bench ledger's run ids are said apart, because its rows hold their own numbers
    (:data:`LEDGER`), and its version ids too (``work_versions``), since the retention rows keep those already. Of a
    plan history only the plan texts its rows hold are read for version ids, not the rows' own record of the state
    each was saved for (:func:`_history_rows`), and one too big or broken to parse in one piece is unread. ``reads``
    says whether a Python plan, a retired one or a plan history has code that reads files (:data:`_READS_FILES`):
    that code may pick any kernel's run or loose run file, so nothing says which ones it needs. ``work``: a draft
    or a patch tree, of which only the version ids count, as the retention rows read them (retention.protection).
    A file that is there but cannot be read is ``unread`` (``work_unread`` for a draft or patch tree)."""
    from .. import items
    from ..nofollow import open_regular
    runs, refs, reads, ledger, versions, folders, work_versions = set(), set(), False, set(), set(), set(), set()
    unread, work_unread, broken = [], [], []

    def named() -> _Named:
        return _Named(runs, refs, reads, ledger, versions, folders, unread, work_versions, work_unread, broken)
    base = os.path.basename(path)
    rel = os.path.relpath(os.path.abspath(path), os.path.abspath(workdir)).split(os.sep)
    own = rel[0] if rel[0] != ".." else None
    try:
        f = os.fdopen(open_regular(path, max_bytes=1 << 62), "rb")
    except OSError:
        if not _absent(path):
            (work_unread if work else unread).append(path)
        return named(), None                  # gone, a link or not a file: names nothing a plan reads
    try:
        with f:
            opened = stat_sig(os.fstat(f.fileno()))
            if opened[2] > _sp()._TEXT_MAX:
                (work_unread if work else unread).append(path)
                return named(), None
            whole = opened[2] <= _sp()._MAX_READ
            parsed = False
            for data in _sp()._chunks(f):
                if work or base == LEDGER:
                    work_versions.update(m.decode() for m in _VERSION_ID.findall(data))
                if work:
                    continue
                (ledger if base == LEDGER else runs).update(m.decode() for m in _RUN_ID.findall(data))
                folders.update(m.decode() for m in _PATH_NAME.findall(data) if m.decode() != own)
                for m in _ITEM_PATH.finditer(data):
                    kind = m.group(1).decode()
                    if kind in items.KINDS:
                        refs.add((kind, m.group(2).decode()))
                rows = _history_rows(data) if base == PLAN_HISTORY and whole else None
                parsed = parsed or rows is not None
                texts = ([r["text"].encode("utf-8", "replace") for r in rows] if rows is not None
                         else [] if base in (LEDGER, PLAN_HISTORY) else [data])
                for text in texts:
                    versions.update(m.decode() for m in _VERSION_ID.findall(text))
                if not reads and rows is not None:
                    reads = _history_reads_rows(rows)
                elif not reads and path.endswith(_PYTHON_TEXTS):
                    reads = _READS_FILES.search(data) is not None
            if base == PLAN_HISTORY and not parsed:
                # too big, broken or empty, which the serve never writes (serve/plan_versions.py writes its whole
                # document each time): it may have named anything
                broken.append(path)
                unread.append(path)
            read = stat_sig(os.fstat(f.fileno()))
    except OSError:
        (work_unread if work else unread).append(path)
        return named(), None
    if read != opened:
        # changed while it was read, so what was read may be half of either text: it may name anything
        (work_unread if work else unread).append(path)
        return named(), None
    return named(), read


def _link_sig(path: str) -> tuple:
    """``("link", its target, the target's stat signature or None)`` of the link at ``path``: what a reader that
    follows it (retention.py:_ids_in) would read, so a change of either says the link's text may have changed."""
    try:
        target = os.readlink(path)
    except OSError:
        return ("link", None, None)
    try:
        return ("link", target, stat_sig(os.stat(path)))
    except OSError:
        return ("link", target, None)


def _link_unreadable(path: str) -> bool:
    """Whether the link at ``path``, a draft or a patch tree, leads to a regular file that is there but cannot be
    read, or to a place that cannot be looked at. Retention's reader (retention.py:_ids_in) takes such a text for one
    that names nothing, so it is unread and keeps every version, as an unreadable draft that is no link
    does. A link whose target is gone or no regular file names nothing, as such a text does
    (:func:`_absent`)."""
    try:
        if not stat.S_ISREG(os.stat(path).st_mode):
            return False
        os.close(os.open(path, os.O_RDONLY | os.O_NONBLOCK))
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        return True
    return False


class _Texts:
    """Every text a free judges by: the plan scope's (:func:`_plan_scope`, of each folder of the work directory, a
    kernel made since the free began among them) and the drafts and patch trees the retention rows read
    (retention.protection). :meth:`now` gives what they all name now, for the whole judgment and again for each
    batch's: one stat walk, reading only the texts new or changed since the last read, each kept with its stat
    signature (rsi_core.identity.stat_sig, which every write and chmod moves) until it changes again. A text that
    changed while it was read is unread, so it keeps everything it may name, and is read again next time. A reading is
    kept only when its file's last change came RACY_NS before the read began, so a write in the read's own clock tick
    still moves it (serve/run_h5.py:_plan_named_runs keeps its plan names so). :meth:`moved`, asked at the start of a
    batch's store write, walks them again by stat alone and says whether any changed since the batch's :meth:`now`,
    so the batch keeps what it would remove. A stat alone cannot see a write in the clock tick of the one before it,
    so :meth:`now` first waits until every text it walked changed RACY_NS before its walk (at most
    :data:`_SETTLE_WALKS` walks), and :meth:`moved` says moved while one had not."""

    def __init__(self, data_dir: str, workdir: str):
        self.data_dir, self.workdir = data_dir, workdir
        self.read: Dict[str, Tuple[tuple, _Named]] = {}     # what each text names, by its signature as read
        self.last: Optional[tuple] = None                   # the last now()'s stat walk (:meth:`_walk`)
        self.racy = False                                   # whether a text of that walk changed within RACY_NS
        self.named: Optional[_Named] = None                 # what the texts named then, when every one read settled

    def _paths(self, unread: list, work_unread: list) -> list:
        """``[(path, work)]`` of every text there may be now (``work``: a draft or a patch tree; None: a file the
        judgment asks only whether it is there, a kernel's import marker or the tutorial record, which a batch's stat
        walk covers too). A listing that fails goes into ``unread`` (the work directory's and the
        plan scope's) or ``work_unread`` (the drafts')."""
        from ..items.workspace_records import TUTORIAL_FILE
        from ..launch.records import MARKER
        kernels = []
        try:
            with os.scandir(self.workdir) as entries:
                kernels = sorted(e.name for e in entries if not e.name.startswith(".") and e.is_dir())
        except FileNotFoundError:
            pass
        except OSError:
            unread.append(self.workdir)
        out = [(p, False) for p in _sp()._plan_scope(self.data_dir, self.workdir, kernels, unread)]
        out += [(os.path.join(self.workdir, k, "patches.json"), True) for k in kernels]
        out += [(os.path.join(self.workdir, k, MARKER), None) for k in kernels]
        out.append((os.path.join(self.data_dir, TUTORIAL_FILE), None))
        drafts = os.path.join(self.data_dir, "drafts")
        for k in sorted(_names_in(drafts, work_unread)):
            d = os.path.join(drafts, k)
            out += [(os.path.join(d, n), True) for n in sorted(_names_in(d, work_unread)) if n.endswith(".json")]
        return out

    def _walk(self) -> tuple:
        """``({path: (work, its signature: a link's :func:`_link_sig`, None when it is gone or no file)}, unread,
        work_unread)``: one lstat of every text there may be now (and a stat of a link's target), and the listings and
        texts that failed."""
        unread: list = []
        work_unread: list = []
        sigs = {}
        for path, work in self._paths(unread, work_unread):
            st = _lstat_there(path, work_unread if work else unread)
            if st is not None and stat.S_ISLNK(st.st_mode):
                # a link: retention.py follows one when it reads a patch tree, a ledger or a draft (_ids_in), so its
                # target and the target's signature count, and a link retargeted since the judgment moves the walk
                # too; :meth:`now` reads none
                sigs[path] = (work, _link_sig(path))
                if work and _link_unreadable(path):
                    # asked in the walk, so a target that turns unreadable moves it, though its signature (that of a
                    # missing target) may not
                    work_unread.append(path)
            else:
                # a file only looked at counts whatever it is (_versions_imported asks os.path.lexists)
                sigs[path] = (work, stat_sig(st) if st is not None and (work is None or stat.S_ISREG(st.st_mode))
                              else None)
            if work is False and st is not None and not stat.S_ISREG(st.st_mode):
                # a plan-scope text that is there but no regular file (a link, a FIFO, a folder) is unread, since what
                # a plan reads through it is unknown (as :func:`_plan_scope` takes a link in a plan folder, and main's
                # guard counted it)
                unread.append(path)
        return sigs, unread, work_unread

    @staticmethod
    def _newest_change(walk: tuple) -> int:
        """The newest ctime among the texts of stat walk ``walk`` that a judgment reads (a link's by its target)."""
        newest = 0
        for work, sig in walk[0].values():
            if sig is not None and sig[0] == "link":
                sig = sig[2]
            if sig is not None and work is not None:
                newest = max(newest, sig[4])
        return newest

    def _settled_walk(self) -> tuple:
        """A stat walk after which a write to any text it walked moves that text's signature: one whose texts all
        changed RACY_NS before it began, waiting out the rest of that time (at most :data:`_SETTLE_WALKS` walks;
        ``self.racy`` says whether the last still had a text changed within it)."""
        for _ in range(_SETTLE_WALKS):
            began = time.time_ns()
            walk = self._walk()
            wait = self._newest_change(walk) + RACY_NS - began
            self.racy = wait > 0
            if not self.racy:
                break
            time.sleep(min(wait, RACY_NS) / 1e9)
        return walk

    def now(self) -> _Named:
        """What every text names now."""
        walk = self._settled_walk()
        if walk == self.last and self.named is not None:
            return self.named                         # nothing moved, and every text was read settled
        sigs, unread, work_unread = walk
        parts, settled = [], True
        for path, (work, sig) in sigs.items():
            if sig is None or work is None or sig[0] == "link":
                continue                              # gone, a link, not a file, or only looked at: names nothing
            hit = self.read.get(path)
            if hit is not None and hit[0] == sig:
                parts.append(hit[1])
                continue
            began = time.time_ns()
            named, read = _text_names(path, self.workdir, work)
            parts.append(named)
            if read == sig and began - sig[4] >= RACY_NS:
                self.read[path] = (sig, named)
            else:
                settled = False                       # read again next time
        named = _merged(parts, unread, work_unread)
        self.last, self.named = walk, (named if settled else None)
        return named

    def moved(self) -> bool:
        """Whether a text, or a listing of them, changed since the last :meth:`now`: one lstat of each, and moved
        too while a text of that walk had changed within RACY_NS of it, which a stat may not tell from a write in
        the same clock tick."""
        return self.racy or self._walk() != self.last


def _unread_why(named: _Named) -> str:
    """The reason of :data:`KEPT_WHY` that a plan-scope text that could not be read keeps by: "history" when each is
    a plan history too big or broken to parse in one piece, else "unread"."""
    return "history" if set(named.unread) <= set(named.broken) else "unread"


# the run ids an id carries: a run's own, and a payload's or a scratch group's, which carry their run's
_RUN_IDS = re.compile(r"rn_[0-9a-f]{24}")


def _text_why(named: _Named, kind: str, ids, ledger_h5: bool = False) -> Optional[str]:
    """The one rule by which the texts keep a thing -> the reason of :data:`KEPT_WHY` it stays for, the first that
    holds, or None. The whole judgment and each batch's judgment ask it with what every text names then
    (:meth:`_Texts.now`). ``kind`` is an item kind of the store, a run scratch
    group (usage.SCRATCH), "folder" (a folder nothing claims) or "seed" (the plan inputs a Run draws again), and
    ``ids`` what a text may say it by: an item's id (a version's content id too), a scratch group's run ids or a
    folder's name.

    - ``plan`` (``named`` for a folder): a text names it by its store path, by the id of a run its id carries, by a
      version's id or content id, or a folder by a path part or a quoted name. The plan inputs' own names are read by
      space_rules' scan of the paths plans bind (space_rules.free_regenerable), not here;
    - ``reads``: a Python plan, a retired one or a plan history has code that reads files, so it may read any run,
      item, version, folder or plan input, and nothing says which;
    - ``unread`` (or ``history``, :func:`_unread_why`): a plan-scope text or listing is there but could not be read,
      or a plan history could not be parsed, so it may name anything; for a version, a draft or patch tree too;
    - ``work``: a draft, a patch tree or a bench ledger names a version, as the retention rows read them;
    - ``ledger``: only a bench ledger names the run its id carries, so its row and notes stay, and its scratch files
      and .h5 payloads too unless ``ledger_h5`` (the line) lets them go."""
    from .usage import SCRATCH
    ids = set(ids)
    runs = {r for i in ids for r in _RUN_IDS.findall(i)}
    versions = ids | {i.split(".")[0] for i in ids} if kind == "version" else set()
    if (any((kind, i) in named.refs for i in ids) or runs & named.runs or versions & named.versions
            or kind == "folder" and ids & named.folders):
        return "named" if kind == "folder" else "plan"
    if named.reads:
        return "reads"
    if named.unread:
        return _unread_why(named)
    if kind == "version" and named.work_unread:
        return "unread"
    if versions & named.work_versions:
        return "work"
    if runs & named.ledger_runs and not (ledger_h5 and kind in (SCRATCH, "payload")):
        return "ledger"
    return None


def _history_rows(data: bytes) -> Optional[list]:
    """The rows of a plan history (serve/plan_versions.py) that hold a plan text, from its decoded JSON, so
    a line that starts after a JSON ``\\n`` is seen too; None when it does not parse."""
    try:
        rows = [r for rs in (json.loads(data).get("plans") or {}).values() for r in rs]
    except (ValueError, AttributeError, TypeError, RecursionError):
        return None
    return [r for r in rows if isinstance(r, dict) and isinstance(r.get("text"), str)]


def _history_reads_rows(rows: list) -> bool:
    """Whether a plan history's rows (:func:`_history_rows`) hold a Python plan text whose code reads files
    (:data:`_READS_FILES`). A TOML row counts for nothing here, because a run file it binds
    (``x = {h5 = "../runs/rn_….h5"}``) names its run, which the id scan keeps."""
    return any(r.get("fmt") != "toml" and _READS_FILES.search(r["text"].encode("utf-8", "replace"))
               for r in rows)


def _history_reads(data: bytes) -> bool:
    """Whether the plan history ``data`` holds a Python plan text whose code reads files
    (:func:`_history_reads_rows`); a history that does not parse is read whole."""
    rows = _history_rows(data)
    return bool(_READS_FILES.search(data)) if rows is None else _history_reads_rows(rows)


def _protected(data_dir: str, refs, doubt: Optional[set] = None) -> set:
    """Of ``refs`` (``(kind, id)`` pairs), the runs and captures every retention rule keeps: a run with
    a verdict or a review in its row, or of a bookmarked state (items/run_items.py:protected_run_ids,
    as the NCU report cap keeps them), and a capture of a bookmarked state (captures.py:cap). A run or
    capture whose document cannot be read is kept too, since nothing says it is not, and goes to
    ``doubt``."""
    from .. import items
    from ..items import run_items
    refs = list(refs)
    runs = [i for k, i in refs if k == "run"]
    unread = {("run", r) for r in runs if run_items.get(data_dir, r) is None}
    out = {("run", r) for r in run_items.protected_run_ids(data_dir, runs)}
    states = {}
    for kind, iid in refs:
        if kind == "capture":
            doc = items.get(data_dir, kind, iid)
            if not isinstance(doc, dict):
                unread.add((kind, iid))
                continue
            state = ((doc.get("meta") or {}).get("row") or {}).get("version_id")
            if isinstance(state, str):
                states[iid] = state
    if states:
        starred = run_items.bookmarked_states(data_dir, set(states.values()))
        out.update(("capture", iid) for iid, state in states.items() if state in starred)
    if doubt is not None:
        doubt |= unread
    return out | unread


def _protected_stored(data_dir: str, refs) -> set:
    """Of the runs ``refs`` (``("run", id)`` pairs), those a retention rule keeps (:func:`_protected`), but not the
    ones it keeps only because no stored document of theirs can be read: a run scratch group's own run is never
    stored (usage._unstorable), so asked of a group's runs that alone would keep every group."""
    unread: set = set()
    return _protected(data_dir, refs, unread) - unread


def _retained(data_dir: str, refs, doubt: Optional[set] = None) -> set:
    """What a free passes over among the candidates ``refs``: the ones every retention rule keeps
    (:func:`_protected`, whose unreadable ones go to ``doubt``), and every item whose removal would take one of them,
    what they own or a comparison naming them (items.ref_index: removal, reaching), so a kept run keeps its notes and
    the comparisons of it. Each batch of a real free asks it again, so a bookmark made during the free
    keeps what it marks."""
    from ..items import ref_index
    kept = _protected(data_dir, refs, doubt)
    return ref_index.reaching(data_dir, ref_index.removal(data_dir, sorted(kept))) if kept else set()


def _closure(data_dir: str, refs) -> set:
    """Everything a removal of ``refs`` takes, and every item whose removal would take one of those
    (items.ref_index: removal, reaching), so a kept run keeps its notes, its payloads and the
    comparisons of it."""
    from ..items import ref_index
    refs = sorted(refs)
    return ref_index.reaching(data_dir, ref_index.removal(data_dir, refs)) if refs else set()


def _results_kept(data_dir: str, docs, old: set, named: _Named, ledger_h5: bool, before_ns: int,
                  doubt: Optional[set] = None, within: Optional[set] = None) -> Dict[tuple, str]:
    """``{(kind, id): reason}`` (:data:`KEPT_WHY`'s results reasons) of what a free passes over among the
    first tier's ``docs`` (``old``: the ones old enough to go), the first reason that holds: the runs and
    traces every retention rule keeps (:func:`_retained`, whose unreadable ones go to ``doubt``), what the texts keep
    (``named``, :func:`_text_why`: what
    a plan names, everything while a plan's code reads files or a text cannot be read, and the runs only a bench
    ledger names), and every item whose removal would take a young one (a removal takes the comparisons naming what
    it removes, of any age, and the run files and other items its candidates own, :func:`_young_owned`), each with
    every item whose removal would take it (:func:`_closure`). A real free asks it
    again of each batch just before its removal, over what overlaps the batch (:func:`_fresh_why`). A
    ledger's run keeps its row and notes, and its scratch files too unless the line ``ledger_h5`` is on; its .h5
    payloads go apart (:func:`_ledger_h5`). ``within``, a batch's: what overlaps its removal, the only items whose
    keeping can keep one of the batch (:func:`_fresh_why`)."""
    from .usage import SCRATCH
    why: Dict[tuple, str] = {}

    def add(refs, reason):
        for ref in refs:
            why.setdefault(ref, reason)
    add(_retained(data_dir, sorted(old), doubt), "verdict")
    said: Dict[str, set] = {}
    for kind, iid in old:
        if kind != SCRATCH:
            reason = _text_why(named, kind, {iid}, ledger_h5)
            if reason:
                said.setdefault(reason, set()).add((kind, iid))
    # an item a text names by store path that no candidate is, such as a run's own note or payload, keeps its owner;
    # a batch closes over only those ``within``, which keep the same of the batch (the closure
    # of every named item, in every batch's store write, would grow with the store)
    texts_name = named.refs | {("run", r) for r in named.runs}
    said.setdefault("plan", set()).update(texts_name if within is None else texts_name & within)
    for reason in ("plan", "reads"):
        add(_closure(data_dir, said.get(reason) or ()), reason)
    young = {(d["kind"], d["id"]) for d in docs if d["kind"] != SCRATCH and (d["kind"], d["id"]) not in old}
    young |= _young_owned(data_dir, [d["id"] for d in docs if d["kind"] != SCRATCH], before_ns)
    if young:
        from ..items import ref_index
        add(ref_index.reaching(data_dir, sorted(young)), "young")
    for reason in ("unread", "history", "ledger"):
        add(_closure(data_dir, said.get(reason) or ()), reason)
    # a run scratch group stays for a text, or while it names a stored run the retention rules keep (a pair's side
    # file names its pair)
    scratch = [d for d in docs if d["kind"] == SCRATCH and (SCRATCH, d["id"]) in old]
    kept = _protected_stored(data_dir, {("run", r) for d in scratch for r in _scratch_runs(d)}) if scratch else set()
    for d in scratch:
        runs = _scratch_runs(d)
        protected = "verdict" if {("run", r) for r in runs} & kept else None
        reason = _text_why(named, SCRATCH, runs, ledger_h5) or protected
        if reason:
            why.setdefault((SCRATCH, d["id"]), reason)
    return why


def _young_owned(data_dir: str, owners, before_ns: int) -> set:
    """The items owned, at any depth, by one of the first-tier items ``owners`` (ids) that are no first-tier kind
    themselves (a run's files, and what they own in turn) and were made at or after ``before_ns``, or say no time, as
    usage.py:made_ns ages them (a re-taken item by its newest take): a removal of their owner takes the whole chain
    (items.ref_index.removal), so each keeps it, in the dry run and in each batch alike, and
    down the whole chain, not one level."""
    from .. import items
    from .usage import FIRST_KINDS
    if not owners:
        return set()
    kinds = json.dumps(list(FIRST_KINDS))
    with items.reading(data_dir) as db:
        return {tuple(r) for r in db.execute(
            "WITH RECURSIVE owned(kind,iid,document) AS ("
            " SELECT kind,iid,document FROM pubs WHERE owner_kind IN (SELECT value FROM json_each(:kinds))"
            " AND owner_id IN (SELECT value FROM json_each(:owners))"
            " UNION SELECT p.kind,p.iid,p.document FROM pubs p JOIN owned o"
            " ON p.owner_kind=o.kind AND p.owner_id=o.iid)"
            " SELECT kind,iid FROM owned WHERE kind NOT IN (SELECT value FROM json_each(:kinds))"
            " AND (COALESCE(json_type(document,'$.created_ns'),'')!='integer'"
            " OR json_extract(document,'$.created_ns')>=:at"
            " OR COALESCE(json_extract(document,'$.meta.taken_ns'),0)>=:at)",
            {"kinds": kinds, "owners": json.dumps(sorted(set(owners))), "at": before_ns})}


def _scratch_runs(d: dict) -> set:
    """The run ids a run scratch group ``d`` (usage.py:_scratch_doc) is of: its run's and any its files name."""
    return {d.get("run")} | {r.decode() for r in _RUN_ID.findall(" ".join(d.get("files") or ()).encode())}


# ---- which old versions a free or the builds cap keeps -------------------------------------------

def _content_id(doc: dict) -> str:
    cid = (doc.get("meta") or {}).get("id")
    return cid if isinstance(cid, str) else doc["id"]


def version_keeps(data_dir: str, workdir: str, versions, before_ns: int, docs, stays: set,
                  named: _Named, held: Dict[str, dict], covers: Optional[dict] = None,
                  scope: bool = False, artifacts: Optional[dict] = None) -> Dict[str, str]:
    """``{version item id: reason}`` (:data:`KEPT_WHY`'s versions reasons) of the versions among
    ``versions`` (every version document of the store, ``items.list_located``'s) made before
    ``before_ns`` that a free of old data keeps. First everything the retention rows keep
    (retention.py:protection over ``held``, retention.versions_held's), each under the reason its first
    rule maps to (:data:`_RETENTION_REASONS`), a bookmarked state among them (each kernel's positions head, which
    items/run_items.py:bookmarked_states reads too, so the free does not ask that again); then the free's own
    rules, the first that holds:

    - ``head``: another head names it, its current, an alias, an undo step or a pin
      (usage.py:_named_versions, which keeps all when a head cannot be read);
    - ``verdict``: a run with a verdict or a review, in its row or a note, measured it (its row or
      measured version, items/retention_projection.py), among the first tier's runs ``docs``;
    - ``note``: it holds a ``vnote``, a patch's verdict;
    - ``imported``: an imported kernel's (:func:`_versions_imported`, or an import's lineage), which
      nothing here can build again;
    - what the texts keep (``named``, :class:`_Texts`, by the one rule :func:`_text_why`): ``plan``, a plan text names it; ``reads``, a plan's code reads files; ``unread`` or
      ``history``, a text that is there could not be read or parsed, so it may name any version; ``work``, a
      draft, patch tree or bench ledger names it;
    - ``result``: its removal would take a result that stays (``stays``, :func:`_results_kept`), such as a
      comparison naming it;
    - ``base``: a version that stays, old or young, is derived from it (a patch or inline-SASS state's
      parent and base, retention.py:_parents), and a checkout of that state rebuilds its base first
      (serve/checkout_ops.py);
    - ``source``: it holds the only copy of its source. A version's artifact holds the source it was
      built from, and nothing else keeps an old source: the kernel's files hold only the working one. Its
      descriptor's ``hashes.source_sha256`` hashes the main file alone (versions.py:_source_sha), so of
      the old versions that would go, one whose artifact holds more than one file is told apart by its
      whole file set too (:func:`_file_sets`, asked only of a version whose source another version holds,
      since one whose source is its own stays anyway). Of the old versions that would go whose source no
      staying version holds, the newest source build keeps it (else the newest of them), and a version
      whose source it cannot read stays.

    A version not here may go. ``covers``, when given, is filled with ``{version id: (its document, its
    file set, the version that keeps its source)}`` for each of them: the newest of the going versions of that
    source and file set that stays for it, or for a version of one file a staying version holding that source.
    Its batch's judgment reads both again from the artifacts, never from the memo (:func:`_versions_stay`,
    :func:`_still_holds`).

    With ``scope``, ``versions`` and ``held`` are only some of the store's (:func:`_version_scope`'s closure of a
    batch, with every instance of their content ids), ``docs`` the runs that may name one of them
    (retention_projection.runs), and the rules read the store only where it may concern them (retention.protection's
    scope, the notes of those runs and versions), so each of them gets the answer the whole store gives it; the memo
    is read but not written then. ``artifacts``: a batch's, :func:`_file_sets`'."""
    from .. import items, retention
    from ..items import retention_projection
    from .usage import _named_versions, _names_version, made_ns
    old = [d for d in versions if made_ns(d) is not None and made_ns(d) < before_ns]
    if not old:
        return {}
    protected, _measured, parents = retention.protection(data_dir, workdir, held, scope=scope)
    heads = _named_versions(data_dir)
    evidence = retention_projection.note_evidence(
        data_dir, [d["id"] for d in docs if d["kind"] == "run"] if scope else None)
    measured = set()
    for d in docs:
        if d["kind"] == "run":
            refs, carries = retention_projection.references(d.get("meta"))
            if carries or d["id"] in evidence:
                measured.update(refs)
    with items.reading(data_dir) as db:
        sql, args = "SELECT owner_id FROM pubs WHERE kind='vnote' AND owner_kind='version'", ()
        if scope:
            sql, args = sql + " AND owner_id IN (SELECT value FROM json_each(?))", (json.dumps([d["id"] for d in old]),)
        noted = {r[0] for r in db.execute(sql, args)}
    imports: Dict[str, bool] = {}

    def is_import(d) -> bool:
        if ((d.get("meta") or {}).get("lineage") or {}).get("kind") == "import":
            return True
        kernel = d.get("kernel")
        if kernel not in imports:
            imports[kernel] = not isinstance(kernel, str) or _versions_imported(data_dir, workdir, kernel)
        return imports[kernel]
    why: Dict[str, str] = {}
    for d in old:
        iid, ids = d["id"], {d["id"], _content_id(d)}
        reason = (_RETENTION_REASONS.get(protected[iid][0], "work") if protected.get(iid) else
                  "head" if heads is None else
                  "head" if _names_version(heads, d) else
                  "verdict" if ids & measured else
                  "note" if iid in noted else
                  "imported" if is_import(d) else
                  _text_why(named, "version", ids) or
                  ("result" if ("version", iid) in stays else None))
        if reason:
            why[iid] = reason
    old_ids = {d["id"] for d in old}
    staying = set(why) | {d["id"] for d in versions if d["id"] not in old_ids}

    def keep_bases():
        for iid in retention._bases_of(parents, sorted(staying), old_ids):
            if iid not in staying:
                why[iid] = "base"
                staying.add(iid)
    keep_bases()

    def newest_build(d):
        return ((d.get("meta") or {}).get("lineage") or {}).get("kind") == "source-build", made_ns(d), d["id"]
    # each source a staying version holds, with one such version, which keeps the source of a going version of one file
    kept_sources: Dict[tuple, dict] = {}
    for d in versions:
        if d["id"] in staying:
            kept_sources.setdefault((_source_of(d), None), d)
    going = [d for d in old if d["id"] not in staying]
    shared = Counter(_source_of(d) for d in going)
    sets = _file_sets(data_dir, workdir, [d for d in going if _source_of(d) is not None and (
        (_source_of(d), None) in kept_sources or shared[_source_of(d)] > 1)], None if scope else versions,
        artifacts=artifacts)
    alone: Dict[tuple, list] = {}
    for d in going:
        key = (_source_of(d), sets.get(d["id"]))
        if key[0] is None or key not in kept_sources:
            alone.setdefault(key, []).append(d)
    keepers = {}
    for (sha, files), group in alone.items():
        for d in group if sha is None else [max(group, key=newest_build)]:
            why[d["id"]] = "source"
            staying.add(d["id"])
            keepers[(sha, files)] = d
    keep_bases()
    if covers is not None:
        for d in going:
            if d["id"] not in why:
                key = (_source_of(d), sets.get(d["id"]))
                covers[d["id"]] = (d, key[1], keepers.get(key) or kept_sources.get(key))
    return why


# the reason a free gives for a version the retention rows keep, by the first rule that keeps it
# (retention.py:protection); any other rule is "work", a draft, a patch tree, a bench ledger, a tutorial or
# a run job that names it
_RETENTION_REASONS = {"named": "head", "reference": "head", "undo": "head", "bookmark": "bookmark",
                      "evidence": "verdict", "trace": "result", "comparison": "result",
                      "stored result": "result", "lineage base": "base"}


# ---- each version's file set, which the workspace's memo keeps ------------------------------------

# The memo of :func:`_file_sets`, in the workspace's own cache: ``{"format": _FILE_SETS_FORMAT, "sets":
# {"<version id> <publication>": [its artifact's sha256, its file set (:func:`_read_file_set`)]}}``. It holds only
# a fact of each version's own bytes, which never change once published, so each artifact is read once, ever, and
# a version publication's entry holds only while its descriptor still names that artifact sha256. It never holds a
# keep or free answer, nor anything that depends on what else exists. A free judges from it, but each batch reads
# the facts it rests on again from the artifacts (:func:`_versions_stay`), so a wrong entry can only keep.
FILE_SETS_MEMO = os.path.join(".cache", "free_file_sets.json")
_FILE_SETS_FORMAT = "kscope-free-file-sets@1"
_FILE_SETS_MAX_BYTES = 64 << 20
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")


def _source_of(d: dict) -> Optional[str]:
    """Version ``d``'s ``source_sha256`` (versions.py:_source_sha), or None when it says none."""
    sha = ((d.get("meta") or {}).get("hashes") or {}).get("source_sha256")
    return sha if isinstance(sha, str) else None


def _memo_entry(d: dict) -> Tuple[Optional[str], Optional[str]]:
    """``(key, artifact sha256)`` of version ``d`` in the memo (:data:`FILE_SETS_MEMO`): its id and publication, and
    the artifact its descriptor names; a None key when either is missing, so it is read every time."""
    pub, art = d.get("_publication"), ((d.get("meta") or {}).get("hashes") or {}).get("artifact_sha256")
    if not (isinstance(pub, str) and isinstance(art, str)):
        return None, None
    return f"{d['id']} {os.path.basename(pub)}", art


def _load_file_sets(workdir: str) -> Dict[str, list]:
    """The memo's entries (:data:`FILE_SETS_MEMO`), each ``[artifact sha256, None or a sha256]``: none when the memo is
    missing, cannot be read whole or parsed, or is of another format, and no entry of another shape."""
    from ..nofollow import open_regular
    try:
        with os.fdopen(open_regular(os.path.join(workdir, FILE_SETS_MEMO), max_bytes=_FILE_SETS_MAX_BYTES), "rb") as f:
            doc = json.loads(f.read())
    except (OSError, ValueError, RecursionError):
        return {}
    sets = doc.get("sets") if isinstance(doc, dict) and doc.get("format") == _FILE_SETS_FORMAT else None
    if not isinstance(sets, dict):
        return {}
    return {k: v for k, v in sets.items() if isinstance(v, list) and len(v) == 2
            and all(x is None or isinstance(x, str) and _SHA256_HEX.fullmatch(x) for x in v) and v[0] is not None}


def _save_file_sets(workdir: str, sets: Dict[str, list]) -> None:
    """Write the memo (:data:`FILE_SETS_MEMO`) whole and atomically (rsi_core.io); a write that fails leaves the memo
    as it was."""
    from rsi_core.io import atomic_write_json
    try:
        atomic_write_json(os.path.join(workdir, FILE_SETS_MEMO), {"format": _FILE_SETS_FORMAT, "sets": sets},
                          separators=(",", ":"), mkdir=True)
    except OSError:
        pass


def _file_sets(data_dir: str, workdir: str, asked, versions, stop=lambda: False,
               artifacts: Optional[dict] = None) -> Dict[str, Optional[str]]:
    """``{version id: its file set}`` (:func:`_read_file_set`) of the versions ``asked``: from the workspace's memo
    (:data:`FILE_SETS_MEMO`) where it holds the version's publication and artifact, else read from the artifact and
    added to it. The memo is written again, holding only the publications among ``versions`` (every version of the
    store; None: it is not written), when a read added one or it holds one no longer there. ``stop`` ends the reads
    early and leaves the versions not read out of the answer. A version whose artifact cannot be read is its own
    source, and the memo does not keep that. ``artifacts``, a batch's (:func:`_versions_stay`), keeps each read by
    version and publication too, so the batch's judgment inside its store write reads no artifact its judgment before
    the write read, even when the memo was not saved."""
    memo = _load_file_sets(workdir)
    out: Dict[str, Optional[str]] = {}
    added = False
    try:
        for d in asked:
            key, art = _memo_entry(d)
            if key in memo and memo[key][0] == art:
                out[d["id"]] = memo[key][1]
                continue
            read = ("files", d["id"], d.get("_publication"))
            if artifacts is not None and read in artifacts:
                out[d["id"]] = artifacts[read]
                continue
            if stop():
                break
            out[d["id"]] = got = _read_file_set(data_dir, d)
            if artifacts is not None:
                artifacts[read] = got
            if key is not None and got != d["id"]:
                memo[key] = [art, got]
                added = True
    finally:
        live = set() if versions is None else {_memo_entry(d)[0] for d in versions}
        if versions is not None and (added or not memo.keys() <= live):
            _sp()._save_file_sets(workdir, {k: v for k, v in memo.items() if k in live})
    return out


def fill_file_sets(data_dir: str, workdir: str, budget_s: float, stopping=lambda: False) -> int:
    """Read into the workspace's memo, for about ``budget_s`` seconds at most and until ``stopping()``, the file sets
    a free of old data may ask (:func:`_file_sets`): those of the versions whose source another version holds, oldest
    first -> how many of those are still not read. The serve's retention pass asks it each time
    (serve/server.py:_retention_loop), so the owner's dry run finds the memo warm."""
    from .. import items
    from .usage import made_ns
    versions = [dict(d, _publication=p) for d, p in items.list_located(data_dir, "version")]
    shared = Counter(_source_of(d) for d in versions)
    asked = sorted((d for d in versions if _source_of(d) is not None and shared[_source_of(d)] > 1),
                   key=lambda d: (made_ns(d) or 0, d["id"]))
    deadline = time.monotonic() + budget_s
    got = _file_sets(data_dir, workdir, asked, versions, stop=lambda: time.monotonic() >= deadline or stopping())
    return len(asked) - len(got)


def _read_file_set(data_dir: str, d: dict) -> Optional[str]:
    """None when version ``d``'s artifact holds at most one file, whose source its ``source_sha256`` names;
    else the sha256 of its whole file set (each file's path and source), or its own id when its artifact
    cannot be read whole and proven, so it is a source no other version holds."""
    import hashlib
    from .. import versions
    try:
        # its proven bytes, which a build stores canonical: only an artifact that says "files" is parsed
        _desc, art = versions.resolve_snapshot(data_dir, d["id"], require_cubin=False, kernel=d.get("kernel"),
                                               need="bytes")
        if isinstance(art, (bytes, bytearray)):
            art = json.loads(art) if b'"files"' in art else {}
    except Exception:                              # noqa: BLE001 - unreadable or unparsable: its own source
        art = None
    if not isinstance(art, dict):
        return d["id"]
    files = art.get("files")
    if not (isinstance(files, list) and len(files) > 1):
        return None
    rows = [[f.get(k) for k in ("path", "source", "orig_source")] if isinstance(f, dict) else [repr(f)]
            for f in files]
    return hashlib.sha256(json.dumps(rows, sort_keys=True, default=str).encode()).hexdigest()


def _still_holds(data_dir: str, keeper: Optional[dict], files: Optional[str]) -> bool:
    """Whether version ``keeper``, judged to keep the source of a going version whose file set is ``files``
    (:func:`version_keeps`), still keeps it: it is there with its artifact proven, and for a version of more than
    one file (``files`` a file set's sha256) it holds that very file set, read again from its artifact. A version
    of one file needs only that, since its one file is the main source its ``source_sha256`` names, which the
    keeper's descriptor names too. So a keeper deleted, replaced or made unreadable since the judgment keeps the
    version."""
    if keeper is None:
        return False
    if files is not None:
        return _read_file_set(data_dir, keeper) == files
    from .. import versions
    try:
        _desc, art = versions.resolve_snapshot(data_dir, keeper["id"], require_cubin=False, kernel=keeper.get("kernel"),
                                               need="proof")
    except Exception:                              # noqa: BLE001 - unreadable: it keeps nothing
        return False
    return art is not None
