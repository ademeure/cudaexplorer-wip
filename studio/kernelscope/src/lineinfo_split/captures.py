"""Captures and comparisons as items.

Every value trace, direct SASS trace, ktime document, SASS trace, NCU report and numscope report is
a ``capture`` item, and every diff of two inputs is a ``compare`` item that names them as
references. ``tindex.json``, ``sindex.json`` and ``mindex.json`` are views rendered from these
items in today's shapes (:func:`render_tindex`, :func:`render_sindex`, :func:`render_mindex`).

An item's ``meta`` is ``{"type": <what it is>, "row": <its catalog row>, "refs": [...]}``. A
capture that belongs to a run (ktime, SASS trace, NCU report) is owned by that run and has no row,
because the run's own row names it. A row names its payload by the item reference
``items/<kind>/<id>/<file>`` (``items.ref``), which stays valid when the item is replaced. Every
reader opens it through :func:`payload_path` or :func:`data_file` (``items.resolve``), so an
expired, removed or replaced capture is never read; the page's ``data/<file>`` resolves the same way.
"""
from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import threading
import zlib
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from rsi_core import forksafe

from . import items

CAPTURE, COMPARE = "capture", "compare"

# capture types
TRACE = "trace"                 # a value trace: a tindex "kernels" row
SASS_TRACE = "sass_trace"       # a direct SASS trace: an sindex "traces" row
KTIME = "ktime"                 # a ktime@1 document, owned by its run
SASSTRACE = "sasstrace"         # a SASS trace's document and its zlib-compressed records, owned by its run
NCU = "ncu"                     # a profile's .ncu-rep and its per-instruction page, owned by its run
MEASURED_CUBINS = "measured_cubins"  # the instrumented cubins a ktime or SASS trace ran, owned by its run
NUMSCOPE = "numscope"           # a numscope accuracy report (HTML)
BLOCK_SIDES = "block_sides"     # a CLI block trace's two sides with no diff: listed in no view

# the files of a run's capture, as the live ops and a tutorial's seed both name them
KTIME_DOC = "ktime.json"                                        # a ktime@1 document
SASSTRACE_DOC, SASSTRACE_RECORDS = "sasstrace.json", "records.bin"  # a SASS trace and its records (zlib)


def report_capture_id(run_id: str) -> str:
    """The id of a profile run's .ncu-rep capture. The report and its per-instruction page are two
    captures of the run, because report retention removes old reports and keeps their pages."""
    return f"{run_id}.ncu-rep"


def page_capture_id(run_id: str) -> str:
    """The id of a profile run's per-instruction page capture."""
    return f"{run_id}.ncu-source"


def cubins_capture_id(run_id: str) -> str:
    """The id of the capture holding the instrumented cubins a ktime or SASS trace run sent. They are
    a capture of their own, because retention removes old cubins and keeps the run's document."""
    return f"{run_id}.cubins"


def _cubin_name(cubin: bytes) -> str:
    return hashlib.sha256(cubin).hexdigest() + ".cubin"


def cubin_ref(run_id: str, cubin: bytes) -> str:
    """The item reference an instrumented cubin of run ``run_id`` is kept under, named by its hash."""
    return items.ref(CAPTURE, cubins_capture_id(run_id), _cubin_name(cubin))


# compare types
TDIFF = "tdiff"                 # a diff of two value traces: a tindex "tdiffs" row
MATCH = "match"                 # a cross-version comparison or match view: a mindex "matches" row

#: how many captures of one group a writer keeps, newest first (a bookmarked state's always stay)
KEEP = 50

# view -> (schema, the lists it holds as (key, item kind, type)), in today's key order
VIEW_ROWS = {
    "tindex": ("lineinfo-split/tindex@1", (("kernels", CAPTURE, TRACE),
                                           ("tdiffs", COMPARE, TDIFF))),
    "sindex": ("lineinfo-split/sindex@1", (("traces", CAPTURE, SASS_TRACE),)),
    "mindex": ("lineinfo-split/mindex@1", (("matches", COMPARE, MATCH),)),
}

def row_name_ok(name) -> bool:
    """Whether a catalog row's file is a plain name (a file of the data dir itself) or a path
    inside an item (``items/<kind>/<dir>/<file>``): nothing that climbs or names a hidden entry
    (a stage or trash directory)."""
    if not isinstance(name, str) or not name or (os.altsep and os.altsep in name):
        return False
    parts = name.split("/")
    if any(not p or p.startswith(".") for p in parts):
        return False
    return len(parts) == 1 or (parts[0] == "items" and len(parts) >= 4
                               and parts[1] in items.KINDS)


def payload_path(data_dir: str, rel: str) -> str:
    """The file a row names: an item's file (``items/...``) in the item's live publication,
    through ``items.resolve``, a kernel's current version for its ``<name>.json``, or a file of
    the data dir itself. A kernel's version payload may be gzip-encoded. An item that expired, went or was
    replaced since reads as a file that is not there (``FileNotFoundError``), never as an older one."""
    if isinstance(rel, str) and rel.split("/", 1)[0] == "items":
        try:
            return items.resolve(data_dir, rel)
        except items.ItemError as e:
            raise FileNotFoundError(errno.ENOENT, str(e), rel) from e
    if isinstance(rel, str) and "/" not in rel:
        # a kernel's <name>.json names its current version, whose payload is the artifact (Atlas 4
        # item D4); a file of the data dir that no kernel's alias names stays that file
        from . import versions
        kernel = versions.alias_kernel(rel)
        if kernel is not None and kernel + ".json" == rel:
            try:        # a store kernel's file is its version or nothing, never a leftover copy
                named = (versions.alias_version_id(data_dir, rel) is not None
                         or items.heads.alive(data_dir, kernel))
            except items.ItemError:
                named = False           # no kernel's name (a capture's dotted file)
            if named:
                return versions.artifact_path(data_dir, kernel)
    return os.path.join(data_dir, rel)


def data_file(data_dir: str, name) -> Optional[str]:
    """A catalog row's file (:func:`row_name_ok`) as a real path under the data dir, or None: an
    item's file that is not there, or a link that leads outside the data dir."""
    if not row_name_ok(name):
        return None
    try:
        path = os.path.realpath(payload_path(data_dir, name))
    except FileNotFoundError:
        return None
    base = os.path.realpath(data_dir)
    try:
        return path if os.path.commonpath((base, path)) == base else None
    except ValueError:
        return None


def of_type(data_dir: str, kind: str, typ: str, *, kernel: Optional[str] = None,
            owner: Optional[Tuple[str, str]] = None, copies: bool = True) -> List[dict]:
    """The live items of ``kind`` whose meta says ``typ``, in view order (``copies=False``: the
    index's own documents, never to be changed)."""
    from .items import typed
    import copy
    rows = [doc for doc, _directory in typed.located(data_dir, kind, typ, kernel=kernel)
            if owner is None or doc.get("owner") == {"kind": owner[0], "id": owner[1]}]
    return copy.deepcopy(rows) if copies else rows


def view_order(doc: dict) -> tuple:
    """A view row's place: its item's ``created_ns``, which a replacement keeps, so a capture taken
    again under its id keeps its place, as the catalog row replaced in place did."""
    return (doc.get("created_ns") or 0, doc.get("published_ns") or 0, doc.get("id") or "")


def _live_row(data_dir, kind, typ, document):
    if document is None or document.get('meta', {}).get('type') != typ:
        return None
    # A request retains discovered families through its reply, including selected readers
    # that no longer go through a whole-catalog render.
    owner = document.get('kernel')
    with items.family.ensure(data_dir, owner, what='read a capture') if owner else contextlib.nullcontext():
        current = items.get(data_dir, kind, document['id'])
        if (current is not None and current.get('kernel') == owner
                and current.get('meta', {}).get('type') == typ):
            value = current['meta'].get('row')
            return value if isinstance(value, dict) else None
    return None


def row(data_dir: str, kind: str, typ: str, iid: str) -> Optional[dict]:
    """One current capture row, retaining its family's request admission."""
    return _live_row(data_dir, kind, typ, items.get(data_dir, kind, iid))


def rows(data_dir: str, kind: str, typ: str, *, kernel: Optional[str] = None) -> List[dict]:
    """The catalog rows of the live items of ``typ``, in view order (:func:`view_order`), for a
    renderer to read."""
    with items.reading(data_dir):
        return [r for d in sorted(of_type(data_dir, kind, typ, kernel=kernel, copies=False), key=view_order)
                if (r := _live_row(data_dir, kind, typ, d)) is not None]


def render(data_dir: str, view: str) -> Optional[bytes]:
    """View ``view`` as today's catalog file (``indent=2``, non-finite floats as strings), or None
    when it lists nothing: a workspace with no capture has no catalog file, as before its first.
    It runs inside items.views.render's one snapshot, so each row is the snapshot's own, and it
    needs neither the second read nor the owner's family lease that rows() takes."""
    from .json_indent import json_sanitize
    schema, lists = VIEW_ROWS[view]
    doc: dict = {"schema": schema}
    for key, kind, typ in lists:
        doc[key] = [row for d in sorted(of_type(data_dir, kind, typ, copies=False), key=view_order)
                    if isinstance(row := d["meta"].get("row"), dict)]
    if not any(doc[key] for key, _k, _t in lists):
        return None
    return json.dumps(json_sanitize(doc), indent=2).encode()


def render_tindex(data_dir: str) -> Optional[bytes]:
    return render(data_dir, "tindex")


def render_sindex(data_dir: str) -> Optional[bytes]:
    return render(data_dir, "sindex")


def render_mindex(data_dir: str) -> Optional[bytes]:
    return render(data_dir, "mindex")


def publish(data_dir: str, kind: str, iid: str, typ: str, files: Dict[str, object], *,
            row: Optional[dict] = None, row_files: Optional[Dict[str, str]] = None,
            kernel: Optional[str] = None, owner: Optional[Tuple[str, str]] = None,
            refs: Iterable[Tuple[str, str]] = (), meta: Optional[dict] = None,
            replace: bool = False, created_ns: Optional[int] = None,
            keep: Optional[Callable[[Optional[dict]], bool]] = None) -> Optional[dict]:
    """Publish one capture or compare item holding ``files`` -> its ``item.json``, or None when
    ``keep`` left the item there.

    ``row_files`` maps a row key to one of ``files`` (``{"file": "x.trace.json"}``): the key is set
    to that file's reference (``items.ref``), which a reader opens through ``items.resolve``.
    ``replace`` takes the place of an item with the same id in one step, as a catalog write
    replaced the row with that id; the new one keeps the older one's ``created_ns``, so its row
    keeps its place in the view. ``keep`` is asked of the row of the item under this id now (None
    when there is none): True leaves that item and publishes nothing. Files and the replacement
    decision are prepared outside locks. The final publication checks the exact old nonce, so
    a capture another writer published meanwhile is refused rather than overwritten unseen."""
    row = None if row is None else dict(row)
    m = {"type": typ, **(meta or {})}
    refs = [{"kind": k, "id": i} for k, i in refs]
    if refs:
        m["refs"] = refs
    st = items.Stage(data_dir, kind, iid, m, kernel, owner, created_ns)
    try:
        for name, data in files.items():
            st.add(name, data)
        if row is not None:
            for key, name in (row_files or {}).items():
                row[key] = st.ref(name)
            m["row"] = row
        previous = items.publication_name(data_dir, kind, iid)
        found = items.locate(data_dir, kind, iid)
        cur = found[1] if found is not None else None
        if found is not None and (not previous or os.path.basename(found[0]) != previous):
            raise items.ItemError("item_busy", "the capture changed while its replacement was read")
        if keep is not None and keep(((cur.get("meta") or {}).get("row")
                                     if cur is not None else None)):
            return None
        if replace and cur is not None and created_ns is None:
            # the row keeps the first take's place, and the meta says when this take was made, so a
            # free of old data (serve/usage.py:made_ns) ages a re-taken capture from its new take
            m["taken_ns"] = st.document["created_ns"]
            st.document["created_ns"] = cur.get("created_ns")
        inputs = {}
        for ref in refs:
            live = items.locate(data_dir, ref["kind"], ref["id"])
            if live is None:
                raise items.ItemError("input_gone", "a comparison input is no longer stored")
            inputs[ref["kind"], ref["id"]] = os.path.basename(live[0])

        def guard():
            if items.publication_name(data_dir, kind, iid) != previous:
                raise items.ItemError("item_busy", "the capture changed while its publication was prepared")
            for (input_kind, input_id), nonce in inputs.items():
                current = items.publication_name(data_dir, input_kind, input_id)
                if not current or current != nonce:
                    raise items.ItemError("input_gone", "a comparison input changed during publication")
        st.meta.clear()
        st.meta.update(m)
        return st.publish(replace=replace, guard=guard)
    finally:
        st.close()


@contextlib.contextmanager
def run_capture(data_dir: str, run_id: str, typ: str, *, kernel: str, iid: Optional[str] = None,
                meta: Optional[dict] = None, take_back_run: bool = True,
                role: str = "record") -> Iterator[items.Stage]:
    """Stage a capture of run ``run_id`` (owned by the run; its id is the run's, or ``iid``).

    The caller writes the capture's files into the yielded stage, names them in the run's row with
    ``stage.ref(name)`` (a reference that stays valid across a replacement), and publishes the run
    inside the block. The capture is published when the block ends, after the run that owns it,
    and only if it holds a file. After the block, ``stage.doc`` says whether it was published: None
    when the run was not stored, or was removed again before its capture landed, so a reply names
    the capture's files only when ``stage.doc`` is set. If publishing fails any other way, the run
    is taken back too (``take_back_run``), so a run row never names a capture that is not there; a
    refusal inside the block publishes neither. ``role`` is the item's (``items.ROLES``): a bulk
    file of the run, such as its NCU report, is a ``payload``."""
    st = items.Stage(data_dir, CAPTURE, iid or run_id, {"type": typ, **(meta or {})}, kernel,
                     ("run", run_id), None, role=role)
    try:
        yield st
        run = items.get(data_dir, "run", run_id)
        if run is not None and os.path.isdir(st.path) and os.listdir(st.path):
            # a capture is its run's age, whenever it lands
            st.document['created_ns'] = run.get('created_ns')
            try:
                st.publish()
            except items.ItemError as e:
                if e.code != "owner_gone":
                    _take_back(data_dir, run_id, take_back_run)
                    raise
                # the run was not stored (or is gone again): its capture has no place either
            except BaseException:
                _take_back(data_dir, run_id, take_back_run)
                raise
    finally:
        st.close()


def keep_cubins(data_dir: str, run_id: str, kernel: str, cubins: Iterable[bytes]) -> None:
    """Publish the instrumented cubins run ``run_id`` sent as a capture of that run, each under
    :func:`cubin_ref`. The run stands if this fails: it only loses the listing of what it sent."""
    with run_capture(data_dir, run_id, MEASURED_CUBINS, kernel=kernel, iid=cubins_capture_id(run_id),
                     take_back_run=False, role="payload") as st:
        for name, cubin in {_cubin_name(c): c for c in cubins}.items():
            st.add(name, cubin)


def measured_cubin(data_dir: str, kernel: str, rel) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """``(path, sha256, why)`` of the instrumented cubin ``rel`` names (:func:`cubin_ref`): only a
    measured-cubins capture of ``kernel``, and only while its file still hashes to its name. ``why``
    says what stopped the read, and the other two are then None."""
    parts = rel.split("/") if isinstance(rel, str) else []
    if len(parts) != 4 or parts[:2] != ["items", CAPTURE] or not parts[3].endswith(".cubin") \
            or not _item_id(parts[2]):
        return None, None, f"{rel!r} does not name a capture's instrumented cubin"
    doc = items.get(data_dir, CAPTURE, parts[2])
    path = data_file(data_dir, rel)
    if doc is None or path is None:
        return None, None, "this capture's instrumented cubin is no longer kept"
    if doc.get("kernel") != kernel or (doc.get("meta") or {}).get("type") != MEASURED_CUBINS:
        return None, None, f"{rel!r} is not an instrumented cubin of {kernel!r}"
    try:
        with open(path, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
    except FileNotFoundError:
        # a prune between data_file() and this read took the file
        return None, None, "this capture's instrumented cubin is no longer kept"
    if sha + ".cubin" != parts[3]:
        return None, None, "this capture's instrumented cubin no longer matches its hash"
    return path, sha, None


def _take_back(data_dir: str, run_id: str, take_back_run: bool) -> None:
    if take_back_run:
        with contextlib.suppress(Exception):
            items.remove(data_dir, [("run", run_id)])


def publish_tdiff(data_dir: str, filename: str, body: bytes, row: dict, *,
                  kernel: str, sides: Optional[Dict[str, Tuple[str, bytes]]] = None) -> dict:
    """A diff of two value traces as a ``tdiff`` compare item holding ``filename`` -> its row.

    The file name is the diff's identity, as it was the catalog row's: the same name again
    replaces the older diff. The row's ``a_trace_id`` and ``b_trace_id`` are its inputs. ``sides``
    (row key -> (file name, bytes)) puts the two traces themselves in the diff's item and names
    each in the row, for a diff whose traces are not captures of their own."""
    iid = cli_id("td_", filename)
    files: Dict[str, object] = {filename: body}
    row_files = {"file": filename}
    for key, (name, data) in (sides or {}).items():
        files[name] = data
        row_files[key] = name
    refs = [(CAPTURE, row[k]) for k in ("a_trace_id", "b_trace_id") if _item_id(row.get(k))]
    doc = publish(data_dir, COMPARE, iid, TDIFF, files, row=row, row_files=row_files,
                  kernel=kernel, refs=refs, replace=True)
    return doc["meta"]["row"]


def _item_id(iid) -> bool:
    try:
        items.check_id(iid)
    except items.ItemError:
        return False
    return True


def version_kernel(version: dict) -> Optional[str]:
    """The mutable kernel a version belongs to, including versions made by focus builds."""
    from .versions import artifact_of
    if not isinstance(version, dict):
        return None
    return artifact_of(version) or None


def owner_of_path(data_dir: str, workdir: str, path: str) -> Tuple[Optional[str],
                                                                   Optional[Tuple[str, str]]]:
    """``(kernel, owner)`` of a file an op read, for what the op makes from it: the published item
    the file lies in (which then owns it, so it goes with that item), or the kernel whose work
    directory holds it; ``(None, None)`` for any other path."""
    real = os.path.realpath(path)
    rel = os.path.relpath(real, os.path.realpath(items.root(data_dir)))
    parts = rel.split(os.sep)
    if not rel.startswith(os.pardir) and len(parts) >= 3 and parts[0] in items.KINDS:
        kind, iid = parts[0], parts[1].rpartition("@")[0]
        try:
            # the live publication of that id is this very directory, not an older one
            if os.path.basename(items.item_dir(data_dir, kind, iid)) == parts[1]:
                doc = items.get(data_dir, kind, iid)
                if doc is not None:
                    return doc.get("kernel"), (kind, iid)
        except items.ItemError:
            pass
        return None, None
    from .versions import artifact_claimed
    rel = os.path.relpath(real, os.path.realpath(workdir))
    parts = rel.split(os.sep)
    if not rel.startswith(os.pardir) and len(parts) >= 2 and parts[0] \
            and not parts[0].startswith(".") and artifact_claimed(data_dir, parts[0]):
        return parts[0], None
    return None, None


def publish_numscope_report(data_dir: str, stem: str, fname: str, html=None, *,
                            inputs: Optional[tuple] = None,
                            kernel: Optional[str], owner: Optional[Tuple[str, str]]) -> str:
    """A numscope HTML report as a capture -> its reference, ``items/capture/ns_<stem>/<fname>``.
    ``stem`` is its inputs' identity: the same inputs again replace the older report.

    ``html`` is the rendered report (a file or bytes). ``inputs`` instead is what renders it,
    ``(candidate, reference, dtypes, op)`` as :func:`render_numscope` takes them, kept uncompressed
    in NUMSCOPE_INPUTS, and the reference names a report rendered on its first open
    (:func:`numscope_html`), because most callers read only the summary."""
    iid = "ns_" + stem
    files = {fname: html} if inputs is None else {NUMSCOPE_INPUTS: _numscope_npz(*inputs)}
    publish(data_dir, CAPTURE, iid, NUMSCOPE, files, kernel=kernel, owner=owner, replace=True)
    return items.ref(CAPTURE, iid, fname)


#: the file of a numscope capture that holds its report's inputs until the report's first open
NUMSCOPE_INPUTS = "numscope-inputs.npz"
# first opens of one report render once; other reports' first opens go on beside them
_RENDER_LOCKS = tuple(forksafe.fresh(threading.Lock()) for _ in range(16))


def _numscope_npz(cand: dict, ref: dict, dtypes: dict, op: str) -> bytes:
    import io
    import numpy as np
    names = list(cand)
    arrays = {f"c{i}": cand[n] for i, n in enumerate(names)}
    arrays.update({f"r{i}": ref[n] for i, n in enumerate(names)})
    buf = io.BytesIO()
    np.savez(buf, manifest=np.array(json.dumps({"op": op, "names": names, "dtypes": dtypes})),
             **arrays)
    return buf.getvalue()


def render_numscope(cand: dict, ref: dict, dtypes: dict, op: str, path: Optional[str] = None):
    """The numscope report of these outputs -> ``(report, summary)``, and its HTML written to
    ``path`` when one is given. A run's verdict takes the summary at run time and
    :func:`numscope_html` renders the HTML on first open, both through these calls, so an opened
    report is byte for byte the one the run would have written."""
    import numscope
    rep = numscope.compare_outputs(cand, ref, op=op, dtypes=dtypes)
    summary = rep.summary()
    if path is not None:
        numscope.save_html(rep, path)
    return rep, summary


def numscope_html(data_dir: str, rel: str) -> str:
    """The file the item reference ``rel`` names, as ``items.resolve`` finds it, except that a
    numscope report published with its inputs (:func:`publish_numscope_report`) is rendered on its
    first open. The report then takes the capture's place as a new publication of it that holds
    only the HTML, with the same id, owner, kernel and creation time, so the reference opens it from
    then on and the capture shrinks to the report's size.

    Two first opens in one serve render once, and a render that loses to a newer publication (a
    render in another process, or a re-run's new inputs) is dropped and the newer one read again.
    Raises ItemError: what ``items.resolve`` raises for a reference that names nothing, and
    ``numscope_render_failed`` naming the cause when the report could not be rendered."""
    try:
        return items.resolve(data_dir, rel)
    except items.ItemError as e:
        gone = e
    parts = rel.split("/") if isinstance(rel, str) else []
    # only the name the run published (publish_numscope_report: ns_<stem> holds <stem>.numscope.html),
    # or a typo would take the report's place and drop the inputs it renders from
    if len(parts) != 4 or parts[:2] != ["items", CAPTURE] or not parts[2].startswith("ns_") \
            or parts[3] != parts[2][3:] + ".numscope.html":
        raise gone
    iid, fname = parts[2], parts[3]
    with _RENDER_LOCKS[zlib.crc32(iid.encode()) % len(_RENDER_LOCKS)]:
        for _ in range(3):
            found = items.locate(data_dir, CAPTURE, iid)
            if found is None:
                raise gone
            directory, doc = found
            files = doc.get("files") or {}
            if fname in files:
                return items.publication_file(directory, fname)
            if (doc.get("meta") or {}).get("type") != NUMSCOPE or NUMSCOPE_INPUTS not in files:
                raise gone
            if _render_into(data_dir, iid, fname, directory, doc):
                try:
                    return items.resolve(data_dir, rel)
                except items.ItemError:
                    continue                    # a re-run replaced it meanwhile: render the new one
    raise items.ItemError("item_busy", "the numscope report's capture kept changing while it was rendered")


def _render_into(data_dir: str, iid: str, fname: str, directory: str, doc: dict) -> bool:
    """Render capture ``iid``'s report from its inputs and publish it in the capture's place ->
    False when another publication took that place first, and nothing was published."""
    import shutil
    import tempfile
    import numpy as np
    name = os.path.basename(directory)

    def guard():
        if items.publication_name(data_dir, CAPTURE, iid) != name:
            raise items.ItemError("item_busy", "the capture changed while its report was rendered")
    try:
        tdir = tempfile.mkdtemp(prefix="kscope-numscope-")
    except OSError as e:
        raise _render_failed("rendered (no room for it)", e) from e
    try:
        try:
            with np.load(items.publication_file(directory, NUMSCOPE_INPUTS), allow_pickle=False) as z:
                manifest = json.loads(str(z["manifest"]))
                names = manifest["names"]
                cand = {n: z[f"c{i}"] for i, n in enumerate(names)}
                ref = {n: z[f"r{i}"] for i, n in enumerate(names)}
            # rendered outside the store, so the kernel's family is held only to publish
            render_numscope(cand, ref, manifest["dtypes"], manifest["op"], os.path.join(tdir, fname))
        except Exception as e:                  # noqa: BLE001 - named to the opener
            if items.publication_name(data_dir, CAPTURE, iid) != name:
                return False                    # removed or replaced while it was read
            raise _render_failed("rendered from its stored inputs", e) from e
        owner = doc.get("owner")
        st = items.Stage(data_dir, CAPTURE, iid, doc.get("meta") or {}, doc.get("kernel"),
                         (owner["kind"], owner["id"]) if owner else None, doc.get("created_ns"))
        try:
            st.add(fname, os.path.join(tdir, fname))
            st.publish(replace=True, guard=guard)
            return True
        except items.ItemError as e:
            if e.code != "item_busy":
                raise
            return False
        except Exception as e:                  # noqa: BLE001 - a full disk or a locked index, named
            raise _render_failed("stored", e) from e
        finally:
            st.close()
    finally:
        shutil.rmtree(tdir, ignore_errors=True)


def _render_failed(step: str, e: BaseException) -> "items.ItemError":
    # an OSError names its errno, never its path: a public serve answers this to anyone
    why = (f"{type(e).__name__}: {errno.errorcode.get(e.errno, e.errno)}" if isinstance(e, OSError)
           else f"{type(e).__name__}: {e}")
    return items.ItemError("numscope_render_failed", f"the numscope report could not be {step} ({why})")


def publish_sass_trace(data_dir: str, wave: dict, stem: str, *, source: str, kernel: str,
                       catalog: Optional[dict] = None) -> Tuple[str, str]:
    """A direct SASS trace as a capture item (its sindex row in ``meta``), then retention ->
    ``(trace id, the reference its row names)``. Capture and crossval keep their own hash policies and
    row fields."""
    from .stamps import utc_stamp
    from .json_indent import json_sanitize
    if source not in ("capture", "crossval"):
        raise ValueError(f"unknown SASS trace publisher {source!r}")
    sha = hashlib.sha256(json.dumps(
        wave, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=source == "crossval").encode()).hexdigest()
    trace_id = "st_" + sha[:20]
    wave["id"] = trace_id
    filename = f"{stem}.{sha[:10]}.sass-trace.json"

    coverage = (wave.get("coverage") or {} if source == "capture"
                else wave.get("coverage", {}))
    facts = dict(wave, trace_sha256=sha, events=coverage.get("dynamic_events"))
    fields = ("version_id", "kernel", "arch", "artifact_sha256", "source_sha256",
              "captured_cubin_sha256", "trace_sha256", "gate_ok", "clamped", "events")
    if source == "capture":
        facts["created_at"] = utc_stamp()
        fields += ("created_at",)
    else:
        fields = ("artifact", "artifact_file") + tuple(
            k for k in fields if k != "artifact_sha256")
    facts.update(catalog or {})
    row = {"id": trace_id, "file": filename, **{k: facts.get(k) for k in fields}}
    # the same trace again (its id is its content) takes the older one's place, as its row did
    doc = publish(data_dir, CAPTURE, trace_id, SASS_TRACE, {filename: json.dumps(json_sanitize(wave)).encode()},
                  row=row, row_files={"file": filename}, kernel=kernel, replace=True)
    # Direct-capture rows have no artifact, so the version is in the group: versions of one
    # kernel name never prune each other.
    with contextlib.suppress(OSError, items.ItemError):
        cap(data_dir, CAPTURE, SASS_TRACE, ("artifact", "version_id", "kernel"), kernel=kernel)
    return trace_id, doc["meta"]["row"]["file"]


def cli_data_dir(out: str) -> Optional[str]:
    """None when the CLI may publish into ``out`` (a data dir, stamped now if it is fresh), else
    why not: an older serve's store, another layout, or a directory it cannot write."""
    try:
        items.ensure_layout(out)
        return None
    except items.ItemError as e:        # a LayoutError, an older or newer store, or a lock it cannot take
        return str(e)


def cli_id(prefix: str, key: str) -> str:
    """The id of what the CLI writes under one name in a data dir (a kernel's trace, a match view):
    the same name again replaces it, as the catalog row of that name was replaced."""
    return prefix + hashlib.sha256(key.encode()).hexdigest()[:24]


def cap(data_dir: str, kind: str, typ: str, group: Sequence[str], keep: Optional[int] = None,
        *, select: Optional[Callable[[dict], bool]] = None,
        kernel: Optional[str] = None) -> List[Tuple[str, str]]:
    """Prepare a type's cap outside locks, then remove only the exact publications judged.

    Hot callers pass their kernel, so other kernels' captures are never read. A bookmark move
    invalidates this advisory pass; a replacement's different nonce preserves its fresh data.
    """
    from rsi_core import serve_mode
    from .items import typed
    if serve_mode.is_private_backend():
        return []    # a person's size limit (serve/usage.py) is the one rule in their workspace
    keep = KEEP if keep is None else keep
    generation = items.metadata_stamp(data_dir)
    groups: dict = {}
    for doc, directory in typed.located(data_dir, kind, typ, kernel=kernel):
        row = doc["meta"].get("row") or {}
        if select is None or select(row):
            groups.setdefault(tuple(row.get(k) for k in group), []).append((doc, directory))
    starred, expected = None, {}
    for docs in groups.values():
        docs.sort(key=lambda pair: (pair[0].get("published_ns") or 0, pair[0]["id"]))
        over = docs[:-keep] if keep > 0 else docs
        if not over:
            continue
        if starred is None:
            from lineinfo_split.items import run_items
            states = {(doc["meta"].get("row") or {}).get("version_id")
                      for grouped in groups.values() for doc, _directory in grouped}
            starred = run_items.bookmarked_states(data_dir, states)
        for doc, directory in over:
            if (doc["meta"].get("row") or {}).get("version_id") not in starred:
                expected[kind, doc["id"]] = os.path.basename(directory)
    if not expected:
        return []
    try:
        return remove_with_comparisons(data_dir, expected, expected=expected,
                                      guard=lambda: items.metadata_stamp(data_dir) == generation,
                                      retire_readers=False)
    except items.ItemError as error:
        if error.code == "kernel_busy":
            return []
        raise


# The in-process parses of stored captures: module, cache, its lock. A kernel's removal forgets
# them (contract section 6), so no process keeps the bytes of a capture that is gone.
_MEMOS = (("serve.ktime_docs", "_DOC_CACHE", "_DOC_CACHE_LOCK"),
          ("serve.ktime_docs", "_RUN_PATH", "_DOC_CACHE_LOCK"),
          ("serve.trace_ops", "_CACHE", "_CACHE_LOCK"),
          ("serve.sasstrace_ops", "_DEC_CACHE", "_DEC_LOCK"))


def forget_memos() -> None:
    """Drop this process's parsed captures (ktime documents, value traces, decoded SASS trace
    records). Only modules already loaded hold any, so none is imported for this."""
    import sys
    seen = set()
    for mod, cache, lock in _MEMOS:
        m = sys.modules.get(f"{__package__}.{mod}")
        if m is not None:
            with getattr(m, lock):
                if mod not in seen:
                    m._MEMO_EPOCH = getattr(m, "_MEMO_EPOCH", 0) + 1
                    seen.add(mod)
                getattr(m, cache).clear()


def prune_memos(data_dir=None) -> None:
    """Forget stale bounded capture parses after a store change, preserving valid warm files."""
    if data_dir is None:
        forget_memos()
        return
    import sys
    from .statkey import stat_key
    seen = set()
    for mod, cache_name, lock_name in _MEMOS:
        module = sys.modules.get(f"{__package__}.{mod}")
        if module is None:
            continue
        cache, lock = getattr(module, cache_name), getattr(module, lock_name)
        with lock:
            if mod not in seen:
                module._MEMO_EPOCH = getattr(module, "_MEMO_EPOCH", 0) + 1
                seen.add(mod)
            entries = list(cache.items())
        stale = []
        for key, value in entries:
            try:
                if cache_name == "_RUN_PATH":
                    valid = value in module._DOC_CACHE
                elif cache_name == "_CACHE":
                    valid = stat_key(key[0]) == key[1]
                else:
                    expected = value["sig"]
                    if cache_name == "_DEC_CACHE":
                        expected = expected[0]
                    valid = module._stat_sig(key) == expected
            except OSError:
                valid = False
            if not valid:
                stale.append((key, value))
        with lock:
            for key, value in stale:
                if cache.get(key) is value:
                    cache.pop(key, None)


def remove_with_comparisons(data_dir: str, refs: Iterable[Tuple[str, str]], *,
                            expected=None, guard=None, retire_readers=True) -> List[Tuple[str, str]]:
    """Remove inputs and their indexed comparison closure as one conditional publication.

    Selection and revalidation happen under short metadata holds. Recovery descriptors and byte
    erasure happen outside them, through the item store's own removal path.
    """
    return items.remove(data_dir, refs, expected=expected, references=True, guard=guard,
                        retire_readers=retire_readers)


items.on_forget_scope(prune_memos)
