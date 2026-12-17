"""The kernel label store: each corpus kernel's branch-label map, made once from nvdisasm's listing
on a host that runs nvdisasm, so that a shared studio, which runs none, still resolves the branch targets the
corpus text writes as labels.

Each corpus member has one SQLite file, kernel-labels.v1.sqlite, beside its kernels.jsonl. A row holds the map
a private viewer's /api/kernel reply carries as "labels" (disasm._corpus_label_names). Its key is the cubin's
logical sha256, as the member's cubin_digests.json records it, and the function's name. The row also keeps the
sha256 of the corpus SASS rows the map was respelled against. A shared studio uses a row only when the member
records the same cubin digest and the kernel's rows hash the same, so a changed cubin or corpus text is a
miss, never a wrong map, and a miss keeps the reply a shared studio gives without the store.

The bundled search examples include their own branch labels.
"""
from __future__ import annotations

import hashlib
import json
import os
import resource
import sqlite3
import sys
import time
from pathlib import Path

from viewer.server import disasm as D

NAME = "kernel-labels.v1.sqlite"
FORMAT = "kernelgod-kernel-labels@1"
# SQLite's virtual-machine steps between two progress checks in a lookup: one indexed lookup of a row this
# module wrote takes far fewer, so a query still running at the first check is stopped there.
_MAX_STEPS = 100_000

_TABLES = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS labels(cubin_sha256 BLOB NOT NULL, function TEXT NOT NULL,
                                  text_sha256 BLOB NOT NULL, labels TEXT NOT NULL,
                                  PRIMARY KEY (cubin_sha256, function)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS done(cubin TEXT PRIMARY KEY, cubin_sha256 BLOB) WITHOUT ROWID;
"""


def text_sha256(sass: list) -> bytes:
    """The sha256 of a kernel's corpus SASS rows ([[address, text], ...]) as the corpus index reads them."""
    return hashlib.sha256(json.dumps(sass, separators=(",", ":")).encode()).digest()


def labels_for(app, rec: dict, sass: list) -> "dict | None":
    """The label map a private viewer's /api/kernel reply carries for this kernel ({address: name}, possibly
    empty), read from its member's store, or None when the store cannot say: no store, no row, no recorded
    digest for the cubin, or a row made from other corpus text. It opens the file read-only for this one
    lookup and starts no process. A file it cannot read as the store is a miss too, and a query that runs
    past _MAX_STEPS is stopped, so no file can hang the request."""
    member_of = getattr(app.corpus.index, "member_of", None)       # a test's stand-in index may have none
    index = member_of(rec) if member_of else None
    digest = (getattr(index, "cubin_digests", None) or {}).get(rec.get("cubin", "")) if index else None
    path = os.path.join(index.root, NAME) if digest else ""
    if not (path and os.path.isfile(path)):
        return None
    try:
        con = sqlite3.connect(Path(path).as_uri() + "?mode=ro", uri=True)
        try:
            con.set_progress_handler(lambda: 1, _MAX_STEPS)     # a nonzero answer stops the query
            fmt = con.execute("SELECT value FROM meta WHERE key = 'format'").fetchone()
            row = con.execute(
                "SELECT text_sha256, labels FROM labels WHERE cubin_sha256 = ? AND function = ?",
                (bytes.fromhex(digest), rec.get("function", ""))).fetchone()
        finally:
            con.close()
        if fmt != (FORMAT,) or row is None or row[0] != text_sha256(sass):
            return None
        return {int(addr): name for addr, name in json.loads(row[1]).items()}
    except (sqlite3.Error, ValueError, TypeError, AttributeError, RecursionError):
        return None                     # an unreadable or foreign file is a miss, as no file is


def open_for_build(path: str, stamp: dict) -> sqlite3.Connection:
    """The store at path, made if new, for one builder. Its meta holds the format and `stamp`, which names
    the nvdisasm that makes the maps. A file made by another format or nvdisasm is refused (ValueError), so
    one file never mixes two."""
    con = sqlite3.connect(path)
    con.executescript(_TABLES)
    want = {"format": FORMAT, **stamp}
    have = dict(con.execute("SELECT key, value FROM meta"))
    clash = sorted(k for k in want if k in have and have[k] != want[k])
    if clash:
        con.close()
        raise ValueError(f"{path} was made with other {', '.join(clash)}: build into a new folder")
    with con:
        con.executemany("INSERT OR IGNORE INTO meta VALUES (?, ?)", sorted(want.items()))
    return con


def done_cubins(con: sqlite3.Connection) -> dict:
    """{cubin (corpus-relative path): the digest it had} for each cubin a build has finished in this file,
    so a cubin the corpus has changed since is not taken as done."""
    return dict(con.execute("SELECT cubin, cubin_sha256 FROM done"))


def put(con: sqlite3.Connection, cubin: str, digest: "bytes | None", rows: list, *, done: bool) -> None:
    """One cubin's rows (cubin_sha256, function, text_sha256, labels JSON) in one transaction, and the cubin
    marked done with its digest unless a kernel of it should be tried again, so a stopped build loses at
    most one cubin."""
    with con:
        con.executemany("INSERT OR REPLACE INTO labels VALUES (?, ?, ?, ?)", rows)
        if done:
            con.execute("INSERT OR REPLACE INTO done VALUES (?, ?)", (cubin, digest))


# -- the builder: `serve.py --build-labels` ------------------------------------------------------------------

def _child_cpu_s() -> float:
    """The CPU seconds this process's finished children have used: the nvdisasm runs, and for a .zst cubin
    the zstd command that unpacks it before each run."""
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return ru.ru_utime + ru.ru_stime


def _file_key(path: str) -> tuple:
    """What changes when a file is replaced or rewritten: its device, inode, size and times."""
    st = os.stat(path)
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _nvdisasm_key() -> "tuple | None":
    """nvdisasm's identity_key (its tag and file stat key): it changes when the binary is replaced, even by
    one with the same bytes, so a build that reads it before and after each cubin notices any swap."""
    try:
        return D.nvd.identity_key()
    except (D.nvd.Unavailable, OSError):
        return None


def _cubin_rows(app, member, cubin: str, kernels: list, count) -> tuple:
    """(rows, lines, again) for one cubin's kernels: a row and a stdout line for each kernel nvdisasm
    listed, and whether a later run should try the cubin again, because the cubin or a kernel's rows could
    not be read, an nvdisasm run failed (a timeout, no slot, or an error that may well come back on every
    run), or the cubin changed while it was listed. A cubin the member records no digest for, or whose
    bytes differ from that digest, gets no rows for good, since the reader keys on the digest."""
    from viewer.server import search as S     # search imports this module, so not at the top
    recorded = member.cubin_digests.get(cubin)
    if not recorded:
        count("kernels whose cubin has no recorded digest", len(kernels))
        return [], [], False
    try:
        resolved = D._resolve_cubin(app, cubin)
        if not resolved:
            raise FileNotFoundError(cubin)
        before = _file_key(resolved)
        logical = D._logical_cubin_sha256(resolved)
    except (OSError, RuntimeError, ValueError):
        count("kernels whose cubin could not be read, left for a later run", len(kernels))
        return [], [], True
    if logical != recorded:
        count("kernels whose cubin differs from its recorded digest", len(kernels))
        return [], [], False
    path = os.path.abspath(resolved)
    rows, lines, again = [], [], False
    for kid, rec in kernels:
        sass = app.corpus.index.read_sass(rec)
        if not sass:                            # every kernel has rows: the corpus helper failed
            count("kernels whose rows could not be read, left for a later run")
            again = True
            continue
        if len(sass) > S.KERNEL_SASS_CAP:
            count("kernels past the reply's row cap")
            continue
        start, cpu, child = time.monotonic(), time.process_time(), _child_cpu_s()
        fmap = D._disasm_function_uncached(app, path, rec.get("function", ""))
        if fmap.get("_retry_after"):
            count("kernels whose nvdisasm run failed, left for a later run")
            again = True
            continue
        if not fmap.get("ic"):
            count("kernels nvdisasm gave no listing")
            continue
        labels = D._corpus_label_names(fmap, sass)
        body = json.dumps(labels, sort_keys=True, separators=(",", ":"))
        rows.append((bytes.fromhex(recorded), rec.get("function", ""), text_sha256(sass), body))
        lines.append(f"{kid}\t{len(sass)}\t{len(labels)}\t{len(body)}\t{time.monotonic() - start:.3f}\t"
                     f"{_child_cpu_s() - child:.3f}\t{time.process_time() - cpu:.3f}")
    try:
        changed = _file_key(resolved) != before
    except OSError:
        changed = True
    if changed:
        count("kernels whose cubin changed while it was listed, left for a later run", len(rows))
        return [], [], True
    return rows, lines, again


def main(app, argv) -> int:
    """`serve.py --build-labels --out-dir DIR [--member NAME ...] [--ids FILE] [--stop-file PATH]`: each
    corpus member's kernel label store, written to DIR/<member folder name>/, which may not lie in a served
    member folder. Each kernel is listed by the private viewer's own route (disasm._disasm_function_uncached,
    one nvdisasm run), so a stored map is the map a private viewer gives. It commits once per cubin, and a
    rerun into the same DIR goes on where a stop left it, listing again a cubin the corpus has changed
    since. A sample (--ids) lists only some kernels of a cubin, so it marks no cubin done. stdout gets one
    tab-separated line per stored kernel: id, rows, labels, the map's bytes, wall seconds, the children's
    CPU seconds (_child_cpu_s) and this process's CPU seconds. Exit 0 when done, 7 when the stop file
    appeared, and 2 when it cannot start (a shared studio, the shared nvdisasm store on, a corpus index or
    cubin root that is not usable, a selected member that failed to load, a --member or --out-dir it
    refuses, no nvdisasm) or nvdisasm changed during the build."""
    import argparse
    ap = argparse.ArgumentParser(description="Build each corpus member's kernel label store.")
    ap.add_argument("--build-labels", action="store_true", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--member", action="append", default=[],
                    help="a member folder's name (default: every one)")
    ap.add_argument("--ids", default="", help="a file of kernel ids, one per line: only those kernels")
    ap.add_argument("--stop-file", default="", help="stop between two cubins once this file exists")
    a, _rest = ap.parse_known_args(argv)

    def refuse(why: str) -> int:
        print(f"labels: {why}", file=sys.stderr)
        return 2

    if app.cfg.shared:
        return refuse("a shared studio runs no nvdisasm, so build the store with VIEWER_SHARED unset")
    if D.nvd.keeps_listings():
        return refuse("set NVDISASM_CACHE=0, so the build adds no listing to the shared nvdisasm store")
    index = app.corpus.index
    if not index.ok:
        return refuse(f"the corpus index is not usable: {getattr(index, 'error', '')}")
    cubins = app.cubin_root()
    if not cubins["usable"]:
        return refuse(f"the corpus cubin root is not usable: {cubins['detail']}")
    wanted = None
    if a.ids:
        try:
            with open(a.ids) as fh:
                wanted = {int(tok) for tok in fh.read().split()}
        except (OSError, ValueError) as e:
            return refuse(f"--ids: {e}")
    # every member folder the corpus serves, one that failed to load or holds no kernel included
    errors = getattr(index, "member_errors", None) or {}
    served_roots = [root for root, _meta in D._corpus_member_entries(app) if root] + list(errors)
    names = [os.path.basename(root) for root in served_roots]
    if len(set(names)) != len(names):
        return refuse(f"two members share a folder name ({sorted(names)}), so DIR/<name> would mix them")
    unknown = sorted(set(a.member) - set(names))
    if unknown:
        return refuse(f"--member names no corpus member: {unknown}")
    failed = sorted(root for root in errors if not a.member or os.path.basename(root) in a.member)
    if failed:
        return refuse(f"corpus members failed to load, so their kernels would be left out: {failed}")
    members: dict = {}                  # member folder -> its index
    groups: dict = {}                   # member folder -> {cubin -> [(id, record)]}, the kernels to list
    for kid, rec in enumerate(index.kernels):
        member = index.member_of(rec) if rec is not None else None
        if member is None or (wanted is not None and kid not in wanted):
            continue
        if not a.member or os.path.basename(member.root) in a.member:
            members[member.root] = member
            groups.setdefault(member.root, {}).setdefault(rec.get("cubin", ""), []).append((kid, rec))
    served = [os.path.realpath(root) for root in served_roots]
    for root in groups:
        out = os.path.realpath(os.path.join(a.out_dir, os.path.basename(root), NAME))
        if any(os.path.commonpath([out, folder]) == folder for folder in served):
            return refuse(f"--out-dir would put {os.path.basename(root)}'s file in a served member folder")
    try:
        ident, key = D.nvd.identity(), D.nvd.identity_key()
    except (D.nvd.Unavailable, OSError) as e:
        return refuse(f"no nvdisasm to build with: {e}")
    if key[0] != ident.tag:             # replaced between the two reads: the stamp would name another one
        return refuse("nvdisasm changed while the build started")
    stamp = {"nvdisasm_sha256": ident.sha256, "nvdisasm_version": ident.version}
    selected = sum(len(kernels) for by_cubin in groups.values() for kernels in by_cubin.values())
    counts: dict = {}

    def count(why: str, n: int = 1) -> None:
        counts[why] = counts.get(why, 0) + n

    status, finished = 0, False         # an exception in the loop still prints the summary, as STOPPED
    try:
        for root in sorted(groups):
            status = _build_member(app, a, members[root], groups[root], stamp, key, wanted is None, count)
            if status:
                break
        finished = True
    finally:
        print(f"labels: {'done' if finished and status == 0 else 'STOPPED'}: {selected} kernels selected; "
              + "; ".join(f"{why} {n}" for why, n in sorted(counts.items())), file=sys.stderr)
    return status


def _build_member(app, a, member, cubins: dict, stamp: dict, key, full: bool, count) -> int:
    """One member's cubins into DIR/<member folder name>/: 0 when every cubin was reached, 7 at the stop
    file, 2 when the file cannot be opened or nvdisasm's file changed. A cubin is marked done only on a
    full selection (not --ids) and when no kernel of it is left for a later run."""
    out = os.path.join(a.out_dir, os.path.basename(member.root))
    os.makedirs(out, exist_ok=True)
    try:
        con = open_for_build(os.path.join(out, NAME), stamp)
    except (ValueError, sqlite3.Error) as e:
        print(f"labels: {e}", file=sys.stderr)
        return 2
    try:
        done = done_cubins(con)
        for cubin, kernels in sorted(cubins.items()):
            try:
                digest = bytes.fromhex(member.cubin_digests.get(cubin) or "") or None
            except (ValueError, TypeError):     # not a digest: _cubin_rows counts it as differing
                digest = None
            if cubin in done and done[cubin] == digest:
                count("kernels of cubins a run before this one finished", len(kernels))
                continue
            if a.stop_file and os.path.exists(a.stop_file):
                print(f"labels: the stop file {a.stop_file} is there", file=sys.stderr)
                return 7
            rows, lines, again = _cubin_rows(app, member, cubin, kernels, count)
            if _nvdisasm_key() != key:
                count("kernels dropped because nvdisasm's file changed", len(rows))
                print("labels: nvdisasm's file changed during the build, so the last cubin's rows are not "
                      "kept. Build again: the same folder takes only the same nvdisasm bytes",
                      file=sys.stderr)
                return 2
            put(con, cubin, digest, rows, done=full and not again)
            for line in lines:
                print(line, flush=True)
            count("kernels stored", len(rows))
        return 0
    finally:
        con.close()
