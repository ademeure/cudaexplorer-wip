"""What the H5 Explorer shows of a dataset that H5Web cannot draw as stored, and the display copy of a file
that H5Web opens (GET /api/h5_raw?display=1, serve/handler_api.py).

H5Web 16 (@h5web/app over h5wasm, torchgraph/torch_graph/h5web_bundle) draws no 16-bit float: it says
"Float16 not supported" for float16 and for a native bfloat16 type alike, "Float128 not supported" for a float of
any width but 4 and 8 bytes, and the same refusal for a compound with a float16 field. Opaque and bitfield data
it shows only as decimal bytes in its Raw view. A run's .h5 (serve/run_h5.py) stores an f16 buffer as float16 and
a bf16 buffer as float32 already widened on readback (attr ``elem = "bf16"``), so float16 is the one a run holds.

The display copy widens each float16 and native bfloat16 dataset to float32, which is exact, and shows a bitfield
as the unsigned integers of its width (HDF5's values, its precision and offset honoured). A torchgraph op dump's
encoded tensor (``stored_as``), float16 storage included, goes through the decoder load_array, Slice and Stats
use (``h5x._decoder``): it shows what that decodes to, a float as float32 and an integer as its own type, and
named by ``torch_dtype``. Each element of a type nothing draws (opaque, a float of another width or layout, an
integer wider than 64 bits, an encoding the decoder refuses, a compound or array with any such member, a 16-bit
float included) is stored as its bytes in hex, in file order. A compound is never widened. A variable-length or
reference type is copied as stored, because its bytes are an address. Each changed dataset keeps its name and
attributes and gains ``shown_as``, which says what the file stores, and so does a dataset H5Web draws as stored
that another dtype names (a run's bfloat16 output, which the file holds as float32); the rest is copied as stored
(H5Ocopy), and so is a dataset that fails to convert. Slice, Stats and Diff read every dataset the way the copy does
(:func:`h5x.held`), and h5_meta names each dataset's display (:func:`notes`).

The display copy also unpacks an otherwise drawable numeric tensor compressed with Blosc2 because
the browser's HDF5 reader lacks that filter. The download keeps the original compressed bytes.

Only a plain file gets a copy: one with no object reference (in a dataset or an attribute), no dimension scale,
no dataset or attribute of a committed datatype and no object reached by two hard links, whose predicted copy
(its metadata estimated) stays within /api/h5_raw's cap. Any other file goes to H5Web as stored, and h5_meta's
note says why (``WHY``). h5_meta and the route decide on the same prediction, so they agree. The stored file never
changes and every check reads it: the copy is built per request in an unnamed temp file and streamed, and a file
with nothing to change is served as stored.
"""
from __future__ import annotations

import tempfile
from typing import Optional

from . import h5x

#: the attribute each changed dataset of the copy carries
ATTR = "shown_as"
#: storage plus display bytes one block of a copy reads and writes
_BLOCK_BYTES = 32 << 20
#: HDF5 filter ID used by hdf5plugin.Blosc2 in a TorchGraph dump.
_BLOSC2 = 32026
#: what a copy's own metadata may add to the stored file's size: a file's worth of headers and free space, and a
#: header, ``shown_as`` and index for each changed dataset (a measured copy adds 4 KiB to a one-dataset file)
_META_FILE = 64 << 10
_META_DATASET = 4 << 10
#: how far past the cap a finished copy may run before it is dropped: h5_meta and the route decide on the same
#: prediction, so a copy it allows is sent, and this stops only a runaway (a file whose metadata balloons)
_RUNAWAY_BYTES = 64 << 20
#: why H5Web gets a file as stored though it holds a dataset H5Web cannot draw: (what the chip says, why not)
WHY = {
    "references": ("has references", "a copy would break its object references"),
    "scales": ("has dimension scales", "a copy would break its dimension scales"),
    "shared": ("object linked twice", "a copy would split an object it reaches by two names"),
    # a committed datatype's own attributes, which may hold references, ride along with every copy of it
    "types": ("has shared types", "a copy could break its shared datatypes"),
    "size": ("too big to convert", f"its copy would pass the {h5x._MAX_RAW_BYTES >> 20} MiB limit"),
}


def _has_ref(t) -> bool:
    from h5py import h5t
    c = t.get_class()
    if c == h5t.REFERENCE:
        return True
    if c == h5t.COMPOUND:
        return any(_has_ref(t.get_member_type(i)) for i in range(t.get_nmembers()))
    return c in (h5t.ARRAY, h5t.VLEN) and _has_ref(t.get_super())


def _attr_str(v) -> str:
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    return "" if v is None else str(v)


def plan(ds) -> dict:
    """How the display copy shows the h5py dataset ``ds``, from what :func:`h5x.held` says it holds: ``how`` is
    None (as stored), ``"values"`` (its values as ``to``, float32 in place of a 16-bit float) or ``"hex"`` (each
    element's bytes); ``note`` is what h5_meta tells the reader (:func:`h5x.shown`); ``held`` reads it."""
    import h5py
    import numpy as np
    if not isinstance(ds, h5py.Dataset) or ds.shape is None:
        return {"how": None, "note": None}
    h = h5x.held(ds)
    unpack = (h.drawn and h.values is not None and ds.chunks is not None
              and ds.id.get_create_plist().get_filter_by_id(_BLOSC2) is not None)
    if (h.drawn and not unpack) or (h.values is None and not h.hex):
        # H5Web draws the stored values as the explorer shows them (a compound of drawable members too), or no
        # reader shows them (a variable-length or string type)
        return {"how": None, "note": h5x.shown(h) if h.values is not None else None}
    if h.hex:
        return {"how": "hex", "to": np.dtype(f"S{2 * h.itemsize}"), "note": h5x.shown(h), "held": h}
    to = np.dtype("<f4") if h.values.kind == "f" and h.values.itemsize == 2 else h.values
    return {"how": "values", "to": to, "note": h5x.shown(h), "held": h, "unpack": unpack}


def _not_plain(f) -> Optional[str]:
    """The ``WHY`` key of what a copy of the h5py file ``f`` would break or split; None for a plain file."""
    import h5py
    root = f["/"]
    seen = {root.id}
    stack = [root]
    why = _attrs_why(root)
    while stack and why is None:
        grp = stack.pop()
        for name in grp:
            if not isinstance(grp.get(name, getlink=True), h5py.HardLink):
                continue                                   # a soft link is copied as a soft link
            obj = grp[name]
            if obj.id in seen:
                return "shared"                            # an alias or a cycle
            seen.add(obj.id)
            why = _attrs_why(obj)
            if why is None and isinstance(obj, h5py.Dataset):
                t = obj.id.get_type()
                why = "types" if t.committed() else "references" if _has_ref(t) else None
            if why is not None:
                break
            if isinstance(obj, h5py.Group):
                stack.append(obj)
    return why


def _attrs_why(obj) -> Optional[str]:
    for k in obj.attrs:
        if k in ("DIMENSION_LIST", "REFERENCE_LIST"):
            return "scales"
        t = obj.attrs.get_id(k).get_type()
        if t.committed():
            return "types"
        if _has_ref(t):
            return "references"
    if "CLASS" in obj.attrs:
        try:
            cls = _attr_str(obj.attrs["CLASS"])
        except (TypeError, ValueError, OSError):           # not a string: no scale
            cls = ""
        if cls == "DIMENSION_SCALE":
            return "scales"
    return None


def _assess(f):
    """``(plans, why)`` for the open h5py file ``f``: ``{key: (dataset, plan)}`` of each dataset shown other
    than as stored, and the ``WHY`` key of what sends the file to H5Web as stored all the same (None: copy it);
    ``({}, None)`` for a file h5x does not read (an external link or virtual dataset, too many objects)."""
    try:
        walked = h5x._walk_h5_datasets(f)
    except h5x.Refused:
        return {}, None
    plans = {}
    for key, ds in walked:
        try:
            p = plan(ds)
        except (TypeError, ValueError):                    # a type h5py cannot map: shown as stored
            continue
        if p["how"] is not None or p["note"] is not None:
            plans[key] = (ds, p)
    if not plans:
        return plans, None
    why = _not_plain(f)
    if why is None:
        grown = sum((int(ds.size) * p["to"].itemsize - ds.id.get_storage_size() if p["how"] else 0) + _META_DATASET
                    for ds, p in plans.values())
        if f.id.get_filesize() + _META_FILE + grown > h5x._MAX_RAW_BYTES:
            why = "size"                           # h5_meta says so, and display_copy sends the stored bytes
    return plans, why


def notes(f) -> dict:
    """``{key: note}`` for h5_meta: what the explorer shows of each dataset it does not show as stored, and for
    one that needs the display copy in a file that goes to H5Web as stored, ``why`` (a few words) and ``tip``."""
    plans, why = _assess(f)
    out = {}
    for key, (_ds, p) in plans.items():
        n = p["note"]
        if why and p.get("unpack"):
            said, because = WHY[why]
            out[key] = {"as": str(p["to"]), "dtype": p["held"].dtype, "why": said,
                        "tip": f"H5Web cannot unpack Blosc2. The file opens as stored because {because}. "
                               "Slice shows the values."}
            continue
        if n is None:
            continue
        n = dict(n)
        if why is not None and p["how"] is not None:
            said, because = WHY[why]
            n["why"] = said
            n["tip"] = (f"H5Web cannot draw {n['dtype']}, and {because}, so H5Web opens it as stored. "
                        "Slice shows the values.")
        out[key] = n
    return out


def _write(ds, dg, name: str, p: dict):
    """The display dataset for ``ds`` under ``name`` in group ``dg``, filled a block at a time."""
    h, to = p["held"], p["to"]
    nd = dg.create_dataset(name, shape=ds.shape, dtype=to)
    for start, count in h5x._blocks(h.shape, h.itemsize + to.itemsize, _BLOCK_BYTES):
        fs = ds.id.get_space()
        if count:
            fs.select_hyperslab(start, count)
        sel = tuple(slice(s, s + c) for s, c in zip(start, count))
        nd[sel] = h.read(fs, count).astype(to, copy=False).reshape(count)
    _copy_attrs(ds, nd)
    nd.attrs[ATTR] = _label(p)
    return nd


def _label(p: dict) -> str:
    """``shown_as`` for a dataset of the copy: what H5Web shows, and what the file stores, which is the tensor's
    dtype when the copy shows it as another (float32 for a bfloat16) and the stored type when it shows the tensor's
    own (int8 decoded from float16 storage)."""
    n = p["note"]
    if p["how"] == "hex":
        return f"raw bytes in hex: the file stores {n['dtype']}"
    if n is not None:
        return f"{n['as']}, exact: the file stores {n['dtype']}"
    return f"{p['to']}, exact: the file stores {p['held'].storage}"


def _copy_attrs(src, dst) -> None:
    for k in src.attrs:
        try:
            dst.attrs.create(k, src.attrs[k], dtype=src.attrs.get_id(k).dtype)
        except Exception:                                  # noqa: BLE001
            try:
                dst.attrs[k] = src.attrs[k]
            except Exception:                              # noqa: BLE001
                pass                       # an attribute h5py cannot carry (a type numpy lacks): left out of the copy


def _build(sg, dg, prefix: str, todo: dict, dirty: set) -> None:
    """Group ``sg`` into ``dg``: a dataset or group with nothing to change by H5Ocopy, the rest rebuilt."""
    import h5py
    for name in sg:
        link = sg.get(name, getlink=True)
        if isinstance(link, h5py.SoftLink):
            dg[name] = h5py.SoftLink(link.path)
            continue
        key = f"{prefix}/{name}" if prefix else name
        obj = sg[name]
        p = todo.get(key)
        if p is not None and p["how"] is not None:
            try:
                _write(obj, dg, name, p)
                continue
            except Exception:                              # noqa: BLE001
                if name in dg:                             # a dataset that fails to convert goes as stored
                    del dg[name]
        if key in dirty:
            ng = dg.create_group(name)
            _copy_attrs(obj, ng)
            _build(obj, ng, key, todo, dirty)
        else:
            sg.copy(obj, dg, name=name)
            if p is not None and p["how"] is None:         # drawn as stored, as another dtype names it
                dg[name].attrs[ATTR] = _label(p)


def display_copy(path: str, scratch_dir: str):
    """``(file, nbytes, run_id)``: the display copy of the .h5 at ``path``, in an unnamed temp file under
    ``scratch_dir`` positioned at its start (the caller closes it, which removes it), and the file's ``run_id``
    attribute; None when H5Web gets the stored file: nothing to change, a file that is not plain or whose copy the
    prediction puts past the cap (as h5_meta says), a file this does not read, or a runaway copy."""
    import h5py
    with h5x._open_h5(path) as src:
        rid = src.attrs.get("run_id")
        rid = None if rid is None else _attr_str(rid)
        plans, why = _assess(src)
        todo = {k: p for k, (_ds, p) in plans.items()}  # each converted, or drawn as stored and named
        if not todo or why is not None:
            return None
        dirty = {k.rsplit("/", i)[0] for k in todo for i in range(1, k.count("/") + 1)}
        tf = tempfile.TemporaryFile(dir=scratch_dir)
        try:
            with h5py.File(tf, "w") as dst:
                _copy_attrs(src, dst)
                _build(src["/"], dst["/"], "", todo, dirty)
            nbytes = tf.seek(0, 2)
            tf.seek(0)
        except BaseException:
            tf.close()
            raise
    if nbytes > h5x._MAX_RAW_BYTES + _RUNAWAY_BYTES:
        tf.close()
        return None
    return tf, nbytes, rid
