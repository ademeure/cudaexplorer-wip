"""The one door to NVIDIA's nvdisasm: one resolver, one identity, one box-wide admission, one
address-space cap and one store for every caller.

Two questions are ever asked of nvdisasm, and each has one function:

    disasm(src, *flags, arch=None)  print a whole input: a cubin path, bytes, or (arch=) raw words;
                                    make= a producer tried before the run (see there)
    words(ics, arch)                128-bit instruction words -> offset-0 text, None = illegal

    stored(src, *flags)             disasm's answer when the memo or store already holds it, else None
    keeps_listings()                whether a disasm() call made now keeps its answer for the next one
    cancelled_by(event)             this thread's calls stop when event is set (Cancelled)
    refuse_runs(sentence)           this process starts no nvdisasm from now on (Unavailable "refused");
                                    runs_refused() reads it, binary_sha256() hashes the binary unrun

    identity(exe=None) -> Identity(path, version, sha256, tag, banner); interactive(); kernels(text);
    life_counts(text); PC_RELATIVE, is_pc_relative(text); reaches_local(text); stats(), prune(),
    clear()

A failure is never an answer. `Error` identifies a failed input or run. Its tags are spawn,
timeout, admission-timeout, run-timeout, exit, signal, error-lines, output-cap, incomplete-listing
and cancelled. A signal killed the run before nvdisasm could judge the input. An incomplete
listing lacks an instruction's high word. A `Timeout` is also a subprocess.TimeoutExpired, and
a `Cancelled` is the caller's own cancel event. `Unavailable` means
no verdict is possible (no or bad binary, an unhashable binary, a broken slot dir) and soft=True
never hides it. Failures are never stored, and
words() never reads a killed, capped or timed-out call as "illegal".

The store: $NVDISASM_CACHE_DB, else $XDG_CACHE_HOME/cudaexplorer/nvdisasm.sqlite (~/.cache when
unset), a SQLite file of per-word rows, and beside it the folder <that path>.listings of whole
outputs, one zlib file each, with their sizes and last uses in index.sqlite in that folder (a whole
output an older door stored as a row of the SQLite file is still read there, and never rewritten; a
serve owner's own store keeps its whole outputs as rows of its SQLite file, as before).
Both are keyed on the binary's sha256 and banner, the flags and the input; NVDISASM_CACHE=0 or
cache=False skips it, and so does a request that keeps nothing (serve_mode.keep_nothing: an
ephemeral request, or a KernelBox person-tier guest's), which fills no memo either;
NVDISASM_CACHE_MAX_GB (default 8; 0/off = no cap) is one cap over the folder and the SQLite file
together. A put that finds the store over its cap (it looks every 50 puts and at a process's first
put) starts a pass in a detached process of its own at a low priority, one per store (it holds
<that path>.prune.lock), which deletes the least recently used entries of either down to 90% of the
cap in short steps and gives the pages back to the disk. While the store is over 105% of its cap a
put stores nothing (counted as "skipped" in stats), and its answer is made again later. `prune`
from the CLI runs the same pass and also removes listing files the index lost (a power loss, or a
put racing clear()); `prune --pass` runs the pass alone, and `prune --pass SECONDS` runs a piece
of one, which stops between two steps once SECONDS have gone and evicts whenever the store is
over 90% of its cap, so that pieces add up to one pass. The store
outlives a restart because a serve restarts many times a day and a cold listing costs 0.2 s (48 KB cubin) to 0.9 s (7 MB) on a GPU box, against
20 ms from the store; in front of it, each process keeps the newest listings in RAM (MEMO_MAX).

Word calls run through the nvfs fork server once core/native/nvdisasm_forkserver/build.sh has built it,
and no binary there is older than its source (NVDISASM_WARM=0 turns it off, =<dir> points elsewhere,
=pipe keeps it on two pipes for a sandbox that refuses bind and connect). A call falls back
to a cold run on any failure, so the fork server never changes an answer. Stdlib only, Python
3.10+.

CLI: python3 -m rsi_core.nvdisasm FILE [FLAGS...] | words ARCH HEX... | identity | stats
     | prune [--pass [SECONDS]] | clear | selftest [ARCH]
"""
from __future__ import annotations

import builtins
import sys
import types

# daemon is named before store on purpose. daemon imports worddecode, which imports store, which
# meets daemon half-built, so store's body finishes first and its fork and exit hooks register before
# daemon's, as they did in the one file (core/tests/test_nvdisasm_package.py holds the order).
from . import nvbinary, admission, process, daemon, store, worddecode, parse
from .nvbinary import (identity, identity_key, path, FIX, refuse_runs, runs_refused, binary_sha256,
                       Error, Timeout, Cancelled, Unavailable, Outcome, Identity)
from .admission import interactive, slots, kept_listing, thread_ms, cancelled_by, cancel_event
from .store import stats, prune, clear, keeps_listings, session_tree_store
from .daemon import forkserver_dir
from .worddecode import words, words_once, is_pc_relative, mnemonic, refused, PC_RELATIVE, FAR_BASE
from .parse import disasm, kernels, life_counts, PLR_COUNT_FLAGS

__all__ = ["disasm", "words", "words_once", "identity", "identity_key", "path", "interactive", "kernels",
           "life_counts", "is_pc_relative", "mnemonic", "refused", "slots", "forkserver_dir", "stats",
           "prune", "clear", "keeps_listings", "kept_listing", "thread_ms", "session_tree_store", "FIX",
           "cancelled_by", "cancel_event", "refuse_runs", "runs_refused", "binary_sha256", "Error", "Timeout",
           "Cancelled", "Unavailable", "Outcome", "Identity", "PC_RELATIVE", "PLR_COUNT_FLAGS", "FAR_BASE"]

# The public classes keep the module name they had in the one file, so a traceback, a repr and a
# pickle still say rsi_core.nvdisasm.Timeout (as rsi_core._mcp_error does for rsi_core.mcp).
for _class in (Error, Timeout, Cancelled, Unavailable, Outcome, Identity):
    _class.__module__ = __name__
del _class


# ---- one namespace over the modules ------------------------------------------------------------
# rsi_core.nvdisasm was one module, and its callers and tests read and patch its names, private
# ones included. Every name still has one home, the submodule that defines it, and the submodules
# reach each other's names through that home (`store._lock`), never through a copy. So a read of a
# name here finds it in its submodule, and setting a name here sets it where it lives: a patch of
# `nvdisasm._slot` reaches every caller, as it did when this was one file.
_MODULES = (nvbinary, admission, process, store, daemon, worddecode, parse)
# a name deleted here -> the submodules that held it. A reload of the package runs this file again in
# the same namespace, and must not forget where a deleted name goes back to.
_deleted: dict = globals().get("_deleted", {})


def _homes(name: str) -> list:
    """The submodules that hold ``name``. A dunder (``__name__``, ``__class__``) is each module's own."""
    return [] if name.startswith("__") else [mod for mod in _MODULES if name in mod.__dict__]


class _Package(types.ModuleType):
    def __getattr__(self, name):
        if not name.startswith("__"):
            for mod in _MODULES:
                try:
                    return mod.__dict__[name]
                except KeyError:
                    pass
        raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}")

    def __setattr__(self, name, value):
        homes = _homes(name) or _deleted.pop(name, [])
        if not homes and not name.startswith("__") and hasattr(builtins, name):
            homes = list(_MODULES)      # a test that swaps a builtin (`open`) swaps it in every module
        for mod in homes:
            setattr(mod, name, value)
        if not homes or name in self.__dict__ or name in __all__:
            super().__setattr__(name, value)        # the public names are also bound here, above

    def __delattr__(self, name):
        homes = _homes(name)
        for mod in homes:
            delattr(mod, name)
        if homes:
            _deleted[name] = homes      # where a later set (a test's undo) puts it back
        if name in self.__dict__ or not homes:
            super().__delattr__(name)

    def __dir__(self):
        return sorted({*super().__dir__(), *(n for mod in _MODULES for n in mod.__dict__ if not n.startswith("__"))})


sys.modules[__name__].__class__ = _Package
