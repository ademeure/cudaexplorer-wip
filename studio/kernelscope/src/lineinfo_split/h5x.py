"""H5 explorer core: pure analysis of kernel tensor files (summaries, slices, diffs) for the UI
and agents. No GPU, no MCP, no compiler; serve/h5_ops.py validates requests and confines paths.
Replies are JSON-safe (9 significant digits, non-finite floats as json_indent.json_sanitize tokens).

Conventions: ``kbox-flat`` (kernelbox/h5.py's layout, reimplemented since kernelscope never
depends on kernelbox; ``.pt`` loads use ``weights_only=True`` and are size-capped first via
KSCOPE_H5_MAX_BYTES) and ``torchgraph-opdump@1/@2`` (only
``tensors/`` members are listed, section aliases are not). The reported dtype honours
``torch_dtype``, and values decode through ``tg_opdump`` so fp8 reads as floats.

External links, virtual datasets and external storage are refused before any payload read
(h5py would open other host files). Enumerations are capped and bulk reads chunked.
"""
from __future__ import annotations

import base64
from contextlib import contextmanager, suppress
from fractions import Fraction
import itertools
import json
import math
import os
import stat as _stat
import zlib
from typing import Optional

from .abi import ELEM_BYTES, READBACK_MAX_BYTES, readback_charge
from .stamps import stamp_epoch

__all__ = [
    "Refused", "NotFound", "list_files", "file_meta", "suite_meta",
    "slice_dataset", "dataset_stats", "diff_datasets", "diff_arrays",
    "accuracy_detail", "case_compare", "decode_actual", "load_array", "find_h5_dataset",
]


class Refused(ValueError):
    """A data problem stated honestly (ops map it to a 400)."""


class NotFound(Refused):
    """A missing dataset or case in an allowed file (ops map it to a 404)."""


_H5_EXTS = (".h5", ".hdf5")
_PT_EXTS = (".pt", ".pth")
_ALL_EXTS = _H5_EXTS + _PT_EXTS


def raw_refusal(path: str, roots) -> Optional[str]:
    """Why GET /api/h5_raw may not send the confined file ``path``, or None. It sends only a data
    file the explorer reads, by name the files h5_list lists (``_ALL_EXTS``), and never a hidden file
    or one below a hidden folder of the root that holds it (the deepest of ``roots``): those are a
    serve's or a build's own state, such as a build memo's dependency digests or the library header
    list, which hold the paths and labels of the headers a build read. The one hidden
    folder that holds a person's data is a plan's pinned inputs (launch/roots.py:INPUTS_DIR)."""
    from .launch.roots import INPUTS_DIR
    holders = [r for r in roots if os.path.commonpath((r, path)) == r]
    rel = os.path.relpath(path, max(holders, key=len)) if holders else os.path.basename(path)
    if any(part.startswith(".") and part != INPUTS_DIR for part in rel.split(os.sep)):
        return "a hidden file or folder is the serve's own state, not a data file"
    if not path.lower().endswith(_ALL_EXTS):
        return "only " + ", ".join(_ALL_EXTS) + " files are sent"
    return None

_MAX_LIST_ENTRIES = 2000          # h5_list cap (spec)
_MAX_WALK_DIRS = 10000            # directory-walk CPU bound
_MAX_SLICE_COUNT = 65536          # h5_slice count cap (spec)
_MAX_READ_BYTES = 64 * 1024 * 1024  # per-read chunk bound (streaming ops)
_MAX_DATASETS = 4096              # per-file dataset enumeration cap
_MAX_GROUPS = 4096                # per-file group-walk cap
_MAX_NAME = 256                   # h5 object-name length cap
_MAX_ATTRS = 128                  # attrs listed per file
_MAX_ATTR_CHARS = 2048            # per-attr string cap
_MAX_ATTR_LIST = 64               # per-attr list/array cap


def h5_bytes_per_value(elem: str) -> int:
    """The most bytes serve/run_h5.py keeps for one output value of ``elem``, which a compare run with
    the plan's [expected] keeps all of: the value (bf16 as float32), the other side's value ``ref_``
    (the output's own dtype), the plan's ``expected_`` (a float output's own dtype, an integer
    output's at its own, at most 8 bytes), |diff| (float64 beside a 64-bit value, else float32) and
    the float32 relative difference. tests/test_run_h5.py holds the writer to it."""
    if elem in ("f16", "f32", "bf16", "f64"):
        val = 4 if elem == "bf16" else ELEM_BYTES[elem]
        return 3 * val + (8 if elem == "f64" else 4) + 4
    return 2 * ELEM_BYTES[elem] + 8 + 8 + 4


def h5_bytes_bound(budget: int) -> int:
    """The most bytes a run's .h5 holds for a readback ``budget``: the most values the cut admits
    of each element type (abi.readback_charge) times its bytes per value, for the worst type. An
    input or an every-GPU copy keeps only its values, so it holds less per value than an output."""
    return max((budget // readback_charge(e)) * h5_bytes_per_value(e) for e in ELEM_BYTES)


#: What /api/h5_raw allows past h5_bytes_bound: the file's own metadata and attributes.
_RAW_META_BYTES = 64 << 20
# /api/h5_raw cap: the stored file, and H5Web's display copy (h5display), whose float32 copy of a
# float16 value is no wider than what an output keeps. h5_bytes_bound works out the worst element
# type at the readback budget (a compare run with [expected] keeps both references beside each
# output). h5_meta and h5_slice read any file a window at a time.
_MAX_RAW_BYTES = max(256 << 20, h5_bytes_bound(READBACK_MAX_BYTES) + _RAW_META_BYTES)
_MAX_WORST_K = 256                # h5_diff worst-K cap
_MAX_ACTUALS = 64                 # h5_case_compare posted-tensor cap
_MAX_SUITE_CASES = 256            # suite-dir case enumeration cap
_MAX_KEYS_IN_ERROR = 40           # keys listed in a NotFound message

# Whole-file/dataset cap for full-array reads; the env override is clamped so it cannot disable it.
_FILE_CAP_ENV = "KSCOPE_H5_MAX_BYTES"
_DEFAULT_FILE_CAP = 512 * 1024 * 1024

# abs-log-decade histogram: |x| in [1e-12, 1e6) in 18 bins plus underflow and overflow counts.
_DECADE_LO, _DECADE_HI = -12, 6


def _file_cap() -> int:
    raw = os.environ.get(_FILE_CAP_ENV, "")
    try:
        v = int(raw) if raw else 0
    except ValueError:
        v = 0
    if v <= 0:
        return _DEFAULT_FILE_CAP
    return max(1024, min(v, 16 << 30))


def _round9(v: float) -> float:
    if v != v or v in (float("inf"), float("-inf")):
        return v
    return float(f"{v:.9g}")


def _pyize(obj):
    import numpy as np
    if isinstance(obj, dict):
        return {k: _pyize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_pyize(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        return _round9(obj)
    return obj


def _finalize(obj):
    """The one exit gate: python scalars, rounded, non-finite floats as "NaN"/"Infinity"
    tokens (the server's _send_json uses allow_nan=False)."""
    from .json_indent import json_sanitize
    return json_sanitize(_pyize(obj))


def _norm_dtype(name) -> str:
    if isinstance(name, bytes):
        name = name.decode("utf-8", "replace")
    s = str(name)
    return s[6:] if s.startswith("torch.") else s


_FLOAT_DTYPES = {"float16", "bfloat16", "float32", "float64"}


def _expected_parse(key: str):
    """-> (role, expected_index, label) for a flat key, kernelbox load_test's rule:
    'expected' -> (expected, 0, None); 'expected_2_blend' -> (expected, 2, 'blend');
    'expected_blend' -> (expected, None, None); 'got[_i]' -> (got, i, None), skipped
    candidate outputs; anything else -> (input, None, None)."""
    if key == "expected":
        return "expected", 0, None
    if key.startswith("expected_"):
        head, _, label = key[len("expected_"):].partition("_")
        try:
            return "expected", int(head), (label or None)
        except ValueError:
            return "expected", None, None
    if key == "got":
        return "got", 0, None
    if key.startswith("got_"):
        head, _, label = key[len("got_"):].partition("_")
        try:
            return "got", int(head), (label or None)
        except ValueError:
            return "got", None, None
    return "input", None, None


#: run-file prefix -> role the H5 pane shows; longest first (`diff_abs_` is not `diff_`)
_RUN_ROLE_PREFIX = (("diff_abs_", "diff_abs"), ("diff_rel_", "diff_rel"),
                    ("out_", "out"), ("ref_", "ref"),
                    ("got_", "out"), ("expected_", "ref"))


def _display_role(key: str) -> str:
    """The role the H5 pane shows: out, ref, diff_abs, diff_rel
    or input. Display only: ``_expected_parse`` keeps the suite semantics; do not merge them."""
    k = str(key)
    if k in ("out", "got"):
        return "out"
    if k in ("ref", "expected"):
        return "ref"
    for pre, role in _RUN_ROLE_PREFIX:
        if k.startswith(pre):
            return role
    return "input"


def _per_gpu_role(ds):
    """A run file's per-GPU copy (an int ``gpu`` attr, serve/run_h5.py) shows the role its
    ``role`` attr says, never one read from its name: ``y_1`` is an output when ``y`` is one, and
    ``out_1`` is the copy of a buffer called ``out``. None for any other dataset."""
    g = ds.attrs.get("gpu")
    if hasattr(g, "item") and getattr(g, "ndim", 0) == 0:
        g = g.item()
    if not isinstance(g, int) or isinstance(g, bool):
        return None
    return "out" if _norm_attr(ds.attrs.get("role")) == "output" else "input"


#: a run file's ``role`` attr (serve/run_h5.py) -> the role the H5 pane shows
_RUN_ATTR_ROLE = {"output": "out", "input": "input", "ref": "ref", "expected": "ref",
                  "diff_abs": "diff_abs", "diff_rel": "diff_rel"}


def _run_role(ds):
    """The role a run file's dataset shows, from its own ``role`` attr and never its name: an input
    called ``out_y`` is an input, and the output the writer renamed ``out_y__p1`` beside it is an
    output. None for a dataset without one."""
    return _RUN_ATTR_ROLE.get(_norm_attr(ds.attrs.get("role", "")))


def _expected_count(keys) -> int:
    """kernelbox load_test's expected-output count over flat keys, refusing the same way."""
    exp = [k for k in keys if _expected_parse(k)[0] == "expected"]
    if not exp:
        raise Refused("no expected outputs (need a key 'expected', "
                      "'expected_<i>' or 'expected_<i>_<label>')")
    if len(exp) == 1:
        return 1
    idxs = []
    for k in exp:
        i = _expected_parse(k)[1]
        if i is None:
            raise Refused(f"expected key {k!r} has no numeric index but the "
                          "file has multiple expected outputs")
        idxs.append(i)
    if len(set(idxs)) != len(idxs):
        raise Refused(f"duplicate expected output indices in {sorted(idxs)}")
    return len(idxs)


@contextmanager
def _open_h5(path: str):
    import h5py
    from .share_store import served_path
    # Opening the file directly skips tg_opdump.open, which normally
    # registers the optional Blosc2 filters for TorchGraph dumps.
    with suppress(ImportError):
        import hdf5plugin  # noqa: F401
    try:
        with served_path(path) as checked, h5py.File(checked, "r") as stream:
            yield stream
    except OSError as e:
        raise Refused(f"not a readable HDF5 file: {e}")


def _child_path(dirpath: str, fname: str) -> str:
    """A suite case file under its confined dir; serve/h5_ops confines only the directory,
    so a child symlink or `..` escaping it is refused."""
    if not isinstance(fname, str) or not fname or "/" in fname \
            or "\\" in fname or fname in (".", ".."):
        raise Refused(f"suite case name {fname!r} must be a plain filename")
    base = os.path.realpath(dirpath)
    rp = os.path.realpath(os.path.join(base, fname))
    if rp != base and not rp.startswith(base + os.sep):
        raise Refused(f"suite case {fname!r} resolves outside its directory "
                      "(symlink escape refused)")
    return rp


def _tg_group(f, name):
    """The named child only when it is a real in-file group, never a link h5py would follow."""
    import h5py
    link = f.get(name, getlink=True)
    if not isinstance(link, h5py.HardLink):
        return None
    obj = f.get(name)
    return obj if isinstance(obj, h5py.Group) else None


def _check_ds_selfcontained(ds) -> None:
    if ds.is_virtual:
        raise Refused("HDF5 virtual dataset refused — the explorer reads "
                      "only self-contained files")
    if ds.external:
        raise Refused("HDF5 external storage refused — the explorer reads "
                      "only self-contained files")


def _walk_h5_datasets(f):
    """Sorted [(flat_key, dataset)] over hard links only (soft links alias hard-reachable
    objects; skipping them breaks cycles); aliases dedupe to the smallest key. Refuses external
    links, virtual/external datasets, oversized graphs and overlong names."""
    import h5py
    by_id = {}
    seen_groups = set()
    n_groups = 0
    stack = [("", f["/"])]
    while stack:
        prefix, grp = stack.pop()
        if grp.id in seen_groups:
            continue
        seen_groups.add(grp.id)
        n_groups += 1
        if n_groups > _MAX_GROUPS:
            raise Refused(f"more than {_MAX_GROUPS} HDF5 groups refused")
        for name in grp:
            if len(name) > _MAX_NAME:
                raise Refused(f"HDF5 object name longer than {_MAX_NAME} "
                              "chars refused")
            link = grp.get(name, getlink=True)
            if isinstance(link, h5py.ExternalLink):
                raise Refused("HDF5 external link refused — the explorer "
                              "reads only self-contained files")
            if not isinstance(link, h5py.HardLink):
                continue
            obj = grp[name]
            key = f"{prefix}/{name}" if prefix else name
            if isinstance(obj, h5py.Group):
                stack.append((key, obj))
            elif isinstance(obj, h5py.Dataset):
                _check_ds_selfcontained(obj)
                # one dataset reached by several hard links is listed once, under its first key in sort order
                held = by_id.get(obj.id)
                if held is None or key < held[0]:
                    by_id[obj.id] = (key, obj)
                if len(by_id) > _MAX_DATASETS:
                    raise Refused(f"more than {_MAX_DATASETS} datasets "
                                  "refused")
    return sorted(by_id.values(), key=lambda kv: kv[0])


def _gated_node(f, comps, dataset: str, depth: int):
    """The node at ``comps``, walked one link at a time: external links refuse, soft links are
    followed through this same gated walk, never by h5py."""
    import h5py
    if depth > 8:
        raise Refused(f"dataset key {dataset!r}: more than 8 soft links")
    node = f["/"]
    for idx, comp in enumerate(comps):
        if comp in ("", ".", ".."):
            raise Refused(f"bad dataset key component {comp!r}")
        if not isinstance(node, h5py.Group):
            raise Refused(f"dataset key {dataset!r}: {comp!r}'s parent is "
                          "not a group")
        link = node.get(comp, getlink=True)
        if link is None:
            walked = _walk_h5_datasets(f)
            keys = [k for k, _ in walked][:_MAX_KEYS_IN_ERROR]
            # a per-GPU copy (out_1 of a buffer called out) is no example of an output's name
            outs = [str(k) for k, ds in walked[:_MAX_KEYS_IN_ERROR]
                    if str(k).startswith("out_") and _per_gpu_role(ds) is None]
            # agents ask for "p" where the run stores out_p
            run = ((f" (a run .h5 stores each output as out_<param name>, "
                    f"e.g. {outs[0]}; {outs[0][4:]!r} also works; an input "
                    "as its param name)") if outs else "")
            raise NotFound(f"no dataset {dataset!r}; available: {keys}{run}")
        if isinstance(link, h5py.ExternalLink):
            raise Refused("HDF5 external link refused — the explorer reads "
                          "only self-contained files")
        if isinstance(link, h5py.SoftLink):
            target = str(link.path)
            here = [c for c in node.name.split("/") if c]
            parts = ([c for c in target.split("/") if c not in ("", ".")]
                     if target.startswith("/") else
                     here + [c for c in target.split("/")
                             if c not in ("", ".")])
            if ".." in parts:
                raise Refused(f"soft link {comp!r} -> {target!r}: a '..' "
                              "component is refused")
            node = _gated_node(f, parts, dataset, depth + 1)
            continue
        node = node[comp]
    return node


def find_h5_dataset(f, dataset: str):
    """Resolve a '/'-joined key, refusing external links on the way (also through soft links);
    a miss is a NotFound naming the available keys."""
    import h5py
    if not isinstance(dataset, str) or not dataset or dataset.startswith("/"):
        raise Refused("'dataset' must be a non-empty relative h5 key "
                      "(e.g. 'x' or 'tensors/p0')")
    node = _gated_node(f, dataset.split("/"), dataset, 0)
    if not isinstance(node, h5py.Dataset):
        raise Refused(f"{dataset!r} is a group, not a dataset")
    _check_ds_selfcontained(node)
    return node


#: the convention a run's .h5 names in its root attributes (serve/run_h5.py writes it)
RUN_CONVENTION = "kscope-run@2"


def full_pending_attrs(attrs) -> bool:
    """Whether a file with root attributes ``attrs`` is a run .h5 that holds only a head of some
    buffer, whose rest is still on KernelBox (serve/run_h5.py full_pending)."""
    return bool(attrs.get("full_pending")) and attrs.get("convention") == RUN_CONVENTION


def _run_output_key(f, name: str) -> Optional[str]:
    """In a run .h5 (RUN_CONVENTION), the key of the output buffer its manifest calls ``name``, found by the
    dataset's own role and param attrs (serve/run_h5.py), so an input called ``out_<name>``, which pushes the
    output to ``out_<name>__p<i>``, is never read in its place. None when the manifest cannot say: any other
    file, a name the manifest does not give exactly one output, or a file whose datasets carry no role attrs
    (an older writer's). A name the manifest gives one output whose values a file with role attrs never saved
    refuses NotFound, so no other buffer's dataset is read in its place."""
    if _norm_attr(f.attrs.get("convention", "")) != RUN_CONVENTION:
        return None
    raw = f.attrs.get("buffer_manifest")
    try:
        manifest = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else str(raw or "[]"))
    except ValueError:
        return None
    params = {m.get("param") for m in manifest if isinstance(m, dict)
              and m.get("name") == name and m.get("role") == "output"} if isinstance(manifest, list) else set()
    if len(params) != 1:
        return None
    (param,) = params
    roles = False
    for k, ds in _walk_h5_datasets(f):
        role = _norm_attr(ds.attrs.get("role", ""))
        roles = roles or bool(role)
        if role != "output" or "gpu" in ds.attrs:
            continue
        try:
            if int(ds.attrs.get("param")) == param:
                return k
        except (TypeError, ValueError):
            continue
    if not roles:
        return None
    raise NotFound(f"no dataset {name!r}: this run saved no values of its output buffer {name} "
                   f"(param {param})")


def resolve_dataset(path: str, dataset, aliases=None):
    """``(key, note)``: the key ``dataset`` names in the file, with a note when it differs.

    A run .h5 stores output ``p`` as ``out_p``; a bare name with no key of its own reads the
    one ``out_<name>``, and two refuse. ``aliases`` maps caller-known names to ``(key, note)``
    or ``(None, why)``; the file's own keys win. An unknown name refuses here, before the
    caller pages a head-only run file home."""
    if (not isinstance(dataset, str) or not dataset or "/" in dataset
            or _dispatch_ext(path) == "pt"):
        return dataset, None
    with _open_h5(path) as f:
        if f.get(dataset, getlink=True) is not None:
            return dataset, None
        if aliases and dataset in aliases:
            key, note = aliases[dataset]
            if key is None:
                raise Refused(note)
            if f.get(key, getlink=True) is not None:
                return key, note
        want = "out_" + dataset
        # None only when the manifest cannot say; an output it knows with no saved values refuses here
        own = _run_output_key(f, dataset)
        # a dataset that says it is an input is never an output's stand-in
        cands = [own] if own is not None else [
            k for k, ds in _walk_h5_datasets(f)
            if (k == want or k.endswith("/" + want)) and _per_gpu_role(ds) is None
            and _norm_attr(ds.attrs.get("role", "")) != "input"]
        if not cands:
            find_h5_dataset(f, dataset)        # raises NotFound with the keys
    if len(cands) == 1:
        return cands[0], (f"{dataset!r} read as {cands[0]!r}: a run .h5 "
                          f"stores output buffer {dataset} as {cands[0]}")
    if len(cands) > 1:
        raise Refused(f"no dataset {dataset!r}, and {len(cands)} datasets "
                      f"could be its output: {cands[:_MAX_KEYS_IN_ERROR]}; "
                      "name one")
    return dataset, None


# -- what a dataset holds: one answer for every reader --------------------------------------------
# The display copy (h5display.py), h5_meta, Slice, Stats and Diff all read an HDF5 dataset through held(), so each
# names it, and reads its values, the same way.

#: (sign bit, exponent bit, exponent bits, mantissa bit, mantissa bits, exponent bias) of the two 16-bit floats
#: float32 holds exactly
_HALF = (15, 10, 5, 0, 10, 15)
_BF16 = (15, 7, 8, 0, 7, 127)
#: a run file's element names (serve/run_h5.py attr ``elem``) for the 16-bit floats it stores as float32
_ELEM_DTYPES = {"f16": "float16", "bf16": "bfloat16"}
_HEX = None


def _layout(t) -> tuple:
    return tuple(t.get_fields()) + (t.get_ebias(),)


def _kind(t) -> str:
    """What H5Web makes of the HDF5 type ``t``: ``draw`` (it draws it as stored), ``half`` (a 16-bit float that
    float32 holds exactly), ``bits`` (a bitfield of 1, 2, 4 or 8 bytes), ``raw`` (nothing draws it) or ``pointer``
    (variable-length or a reference, anywhere in it: its bytes are an address, never shown)."""
    from h5py import h5t
    c = t.get_class()
    size = t.get_size()
    if c == h5t.FLOAT:
        if size in (4, 8):
            return "draw"
        return "half" if size == 2 and _layout(t) in (_HALF, _BF16) else "raw"
    if c == h5t.INTEGER:
        return "draw" if size in (1, 2, 4, 8) else "raw"
    if c == h5t.BITFIELD:
        return "bits" if size in (1, 2, 4, 8) else "raw"
    if c in (h5t.VLEN, h5t.REFERENCE) or (c == h5t.STRING and t.is_variable_str()):
        return "pointer"
    if c in (h5t.COMPOUND, h5t.ARRAY):
        parts = ([t.get_member_type(i) for i in range(t.get_nmembers())] if c == h5t.COMPOUND
                 else [t.get_super()])
        kinds = {_kind(p) for p in parts}
        if "pointer" in kinds:
            return "pointer"
        return "draw" if kinds <= {"draw"} else "raw"     # a member H5Web cannot draw: each element as its bytes
    if c in (h5t.STRING, h5t.ENUM):
        return "draw"
    return "raw"                                           # opaque, time


def type_name(t) -> str:
    """A short name for the HDF5 type ``t``: ``float16``, ``bfloat16``, ``float8 e4m3``, ``opaque 2 B``,
    ``bitfield 8 bits``, ``{a: float16, b: int32}``."""
    from h5py import h5t
    c = t.get_class()
    size = t.get_size()
    if c == h5t.FLOAT:
        lay = _layout(t)
        if size == 2 and lay in (_HALF, _BF16):
            return "float16" if lay == _HALF else "bfloat16"
        return f"float{8 * size}" if size in (4, 8) else f"float{8 * size} e{lay[2]}m{lay[4]}"
    if c == h5t.INTEGER:
        return f"{'' if t.get_sign() else 'u'}int{8 * size}"
    if c == h5t.OPAQUE:
        tag = t.get_tag()
        tag = tag.decode("utf-8", "replace") if isinstance(tag, bytes) else str(tag or "")
        return f"opaque {size} B" + (f" ({tag})" if tag else "")
    if c == h5t.BITFIELD:
        return f"bitfield {8 * size} bits"
    if c == h5t.COMPOUND:
        names = [t.get_member_name(i) for i in range(t.get_nmembers())]
        return "{" + ", ".join(f"{n.decode('utf-8', 'replace') if isinstance(n, bytes) else n}: "
                               f"{type_name(t.get_member_type(i))}" for i, n in enumerate(names)) + "}"
    if c == h5t.ARRAY:
        return f"{type_name(t.get_super())}[{'x'.join(str(d) for d in t.get_array_dims())}]"
    if c == h5t.ENUM:
        return f"enum {type_name(t.get_super())}"
    if c == h5t.STRING:
        return "string"
    return "other"


def _hex(raw):
    """Each element of ``raw`` (a void array) as lowercase hex of its bytes, in order: an ``S<2*size>`` array."""
    import numpy as np
    global _HEX
    if _HEX is None:
        _HEX = np.array([b"%02x" % i for i in range(256)], dtype="S2")
    size = raw.dtype.itemsize
    pairs = _HEX[np.ascontiguousarray(raw).view(np.uint8).reshape(-1, size)]
    return np.ascontiguousarray(pairs).view(f"S{2 * size}").reshape(-1)


def _read(ds, fspace, shape: tuple, dtype, mtype=None):
    """The elements ``fspace`` selects, a selection of ``shape``, read as ``dtype`` (HDF5 converting to ``mtype``
    when given), flat. The memory dataspace has the selection's shape, as h5py's own reads do: a flat one makes
    HDF5 walk a compressed chunk element by element, six times slower on a gzip float16 matrix."""
    import numpy as np
    from h5py import h5s
    out = np.empty(shape, dtype=dtype)
    if out.size:
        ds.id.read(h5s.create_simple(shape), fspace, out, mtype=mtype)
    return out.reshape(-1)


def _raw(ds, fspace, shape: tuple):
    """The bytes of the elements ``fspace`` selects, as the file holds them: read with the file's own type, so
    HDF5 converts nothing."""
    import numpy as np
    t = ds.id.get_type()
    return _read(ds, fspace, shape, np.dtype((np.void, t.get_size())), mtype=t)


def _bits(ds, fspace, shape: tuple):
    """A bitfield's values as HDF5 reads them, its precision and offset honoured: HDF5 converts it to a full-width
    little-endian bitfield of its size, held as unsigned integers."""
    from h5py import h5t
    size = ds.id.get_type().get_size()
    full = {1: h5t.STD_B8LE, 2: h5t.STD_B16LE, 4: h5t.STD_B32LE, 8: h5t.STD_B64LE}[size]
    return _read(ds, fspace, shape, f"<u{size}", mtype=full)


def _blocks(shape: tuple, per_elem: int, budget_bytes: int):
    """Hyperslabs ``(start, count)`` that cover ``shape`` in order, each at most ``budget_bytes // per_elem``
    elements (one at least): the trailing axes whole while they fit, and runs along the axis before them, the
    last axis too. A scalar is one block of ``((), ())``; an empty shape has none."""
    if not shape:
        yield (), ()
        return
    if 0 in shape:
        return
    budget = max(1, budget_bytes // per_elem)
    k, inner = len(shape), 1
    while k > 0 and inner * shape[k - 1] <= budget:
        k -= 1
        inner *= shape[k]
    if k == 0:
        yield (0,) * len(shape), tuple(shape)
        return
    ax, run = k - 1, max(1, budget // inner)
    for lead in _indices(shape[:ax]):
        for a in range(0, shape[ax], run):
            yield lead + (a,) + (0,) * (len(shape) - k), (1,) * ax + (min(run, shape[ax] - a),) + tuple(shape[k:])


def _indices(dims: tuple):
    """Every index of ``dims`` in C order, one at a time: itertools.product, and numpy's ndindex built on it, hold
    each range whole before the first."""
    if not dims:
        yield ()
        return
    for i in range(dims[0]):
        for rest in _indices(dims[1:]):
            yield (i,) + rest


def _decoder(ds, mem, stored: str):
    """``(decode, true dtype, values dtype)`` of an op dump's ``stored_as`` dataset whose stored values, of the
    HDF5 type named ``stored``, read as numpy ``mem``: tg_opdump's one decode (elementwise), its name for the
    tensor's dtype, and the dtype of what it gives; Refused when it cannot decode them."""
    import numpy as np
    try:
        import tg_opdump as opdump_format
    except ImportError as e:            # pragma: no cover - install problem
        raise Refused("this dataset uses a torchgraph op-dump encoding "
                      f"({_norm_attr(ds.attrs['stored_as'])}); reading it "
                      "needs the tg_opdump package (torchgraph)") from e
    attrs = dict(ds.attrs)

    def dec(arr):
        try:
            return opdump_format.decode(arr, attrs)[0]
        except opdump_format.UnknownEncoding as exc:
            raise Refused(str(exc)) from exc
    try:
        sample, true = opdump_format.decode(np.empty(0, mem), attrs)
        if true == str(mem) != stored:
            # The decoder named the tensor by the storage it was handed, which HDF5 widened (a native bfloat16
            # reads as float32), unless the encoding or torch_dtype named it: a float64 sample tells them apart.
            if opdump_format.decode(np.empty(0, np.float64), attrs)[1] == "float64":
                true = stored
    except opdump_format.UnknownEncoding as exc:
        raise Refused(str(exc)) from exc
    return dec, true, sample.dtype


def _run_elem(ds) -> str:
    """A run file's element name for ``ds`` (serve/run_h5.py attr ``elem``). A reference (role ``ref`` or
    ``expected``) written before references carried one takes its buffer's: the dataset beside it with
    the same ``param``, ``out_<p>`` for ``ref_<p>``/``expected_<p>`` first."""
    import h5py
    attrs = ds.attrs
    elem = _norm_attr(attrs.get("elem", ""))
    if elem or _norm_attr(attrs.get("role", "")) not in ("ref", "expected") or "param" not in attrs:
        return elem
    try:
        param = int(attrs["param"])
    except (TypeError, ValueError):
        return ""
    parent, own = ds.parent, ds.name.rsplit("/", 1)[-1]
    if own.startswith("ref_"):
        first = ["out_" + own[len("ref_"):]]
    elif own.startswith("expected_"):
        first = ["out_" + own[len("expected_"):]]
    else:
        first = []
    for key in itertools.chain(first, itertools.islice(parent.keys(), _MAX_DATASETS)):
        if not isinstance(parent.get(key, getlink=True), h5py.HardLink):
            continue                               # never follow a link out of the file
        node = parent.get(key)
        if not isinstance(node, h5py.Dataset) or node == ds or "elem" not in node.attrs:
            continue
        try:
            if int(node.attrs.get("param")) == param:
                return _norm_attr(node.attrs["elem"])
        except (TypeError, ValueError):
            continue
    return ""


class Held:
    """What one HDF5 dataset holds, as every reader reads it.

    ``dtype`` names the tensor: the op-dump decoder's name for a ``stored_as`` dataset, else ``torch_dtype``, else
    a run file's ``elem`` (for a reference without one, its buffer's) for a 16-bit float it stores as float32, else
    the stored type (``storage``), bfloat16 and a bitfield included. ``values`` is the numpy dtype of the values
    :meth:`read` gives (float32 for bfloat16 and the fp8 formats), or None when the dataset holds no numbers: then
    ``hex`` says whether its elements read as their bytes in hex (a type nothing draws, an encoding the decoder
    refuses, a compound or array), and neither reads for a string or a variable-length type. ``kind`` is the stored type's (:func:`_kind`), and ``drawn`` says
    H5Web draws the stored values as the explorer shows them."""

    def __init__(self, ds, dtype, storage, kind, values=None, hex_=False, read=None, drawn=False):
        self.ds, self.dtype, self.storage, self.kind = ds, dtype, storage, kind
        self.values, self.hex, self.drawn, self._read = values, hex_, drawn, read
        self.itemsize = int(ds.id.get_type().get_size())
        if hex_:
            # Hex carries stored bytes, without the numeric reader's byte-order conversion.
            # Keep HDF5's description for types NumPy cannot represent at their stored width.
            try:
                raw_dtype = ds.dtype
                if raw_dtype.itemsize == self.itemsize and not raw_dtype.isnative:
                    self.storage = str(raw_dtype)
            except (TypeError, ValueError):
                pass
        self.shape = tuple(int(x) for x in ds.shape)
        self.size = int(ds.size)

    def read(self, fspace, shape: tuple):
        """The elements ``fspace`` selects, a selection of ``shape`` (``(1,)`` for a scalar), flat: values
        (``values``) or bytes in hex (``S<2*itemsize>``)."""
        return self._read(fspace, tuple(shape) or (1,))

    def at(self, idx):
        """The elements at the flat indices ``idx`` (a 1-D integer array, each within the dataset), in order."""
        import numpy as np
        fs = self.ds.id.get_space()
        n = int(idx.size)
        if n and self.shape:
            fs.select_elements(np.stack(np.unravel_index(idx, self.shape), axis=1).astype(np.uint64))
        return self.read(fs, (n,) if self.shape else ())[:n]

    def chunks(self, budget_bytes: int):
        """The values in order, flat, a block of at most ``budget_bytes`` read at a time."""
        per = self.itemsize + (self.values.itemsize if self.values is not None else 2 * self.itemsize)
        for start, count in _blocks(self.shape, per, budget_bytes):
            fs = self.ds.id.get_space()
            if count:
                fs.select_hyperslab(start, count)
            yield self.read(fs, count)

    def numbers(self, reader: str):
        """All the values, shaped; Refused for a dataset that holds no numbers."""
        self.need(reader)
        return self.read(self.ds.id.get_space(), self.shape).reshape(self.shape)

    def need(self, reader: str) -> None:
        """Refuse ``reader`` (Stats, Diff) a dataset that holds no numbers, as the page says it."""
        if self.values is None:
            raise Refused(f"{reader} needs numbers: {self.ds.name} holds {self.dtype}"
                          f"{' as raw bytes' if self.hex else ''}")


def held(ds) -> Held:
    """The one answer to what the h5py dataset ``ds`` holds and how to read it (:class:`Held`)."""
    import numpy as np
    from h5py import h5t
    t = ds.id.get_type()
    kind, c = _kind(t), t.get_class()
    try:
        # h5py's numpy view of the stored type, which calls bfloat16 float32, in this machine's byte order: HDF5
        # converts a big-endian float on read, and a name never carries the order (float32, not >f4)
        np_dt = ds.dtype.newbyteorder("=")
    except (TypeError, ValueError):     # none for some types (a 128-bit int, a packed bfloat16 record)
        np_dt = None
    plain = np_dt is not None and kind in ("draw", "pointer") and c not in (h5t.COMPOUND, h5t.ARRAY)
    stored = str(np_dt) if plain or (kind == "half" and _layout(t) == _HALF) else type_name(t)
    attrs = ds.attrs
    name = _norm_dtype(attrs["torch_dtype"]) if "torch_dtype" in attrs else stored
    as_hex = lambda fs, shape: _hex(_raw(ds, fs, shape))                 # noqa: E731
    if ds.shape is None or kind == "pointer":
        return Held(ds, name, stored, kind)
    if kind == "raw" or c in (h5t.COMPOUND, h5t.ARRAY):
        return Held(ds, name, stored, kind, hex_=True, read=as_hex, drawn=kind == "draw")
    if kind == "bits":
        return Held(ds, name, stored, kind, np.dtype(f"<u{t.get_size()}"),
                    read=lambda fs, shape: _bits(ds, fs, shape))
    if kind == "half":
        mem = np.dtype("<f2") if _layout(t) == _HALF else np.dtype("<f4")   # HDF5 widens bfloat16, exactly
    elif np_dt is not None and np_dt.kind in "biuf":
        mem = np_dt
    else:
        return Held(ds, name, stored, kind)                              # a string: no numbers, no bytes shown

    def stored_values(fs, shape):
        return _read(ds, fs, shape, mem)
    if "stored_as" in attrs:                       # an op dump's encoded tensor: its decoder decides
        try:
            dec, true, vdt = _decoder(ds, mem, stored)
        except Refused:
            return Held(ds, name, stored, kind, hex_=True, read=as_hex)
        if vdt.kind not in "biuf":
            return Held(ds, true, stored, kind)
        return Held(ds, true, stored, kind, vdt, read=lambda fs, shape: dec(stored_values(fs, shape)),
                    drawn=kind == "draw" and vdt == mem)
    if "torch_dtype" not in attrs and mem == np.float32:
        name = _ELEM_DTYPES.get(_run_elem(ds), name)
    return Held(ds, name, stored, kind, mem, read=stored_values, drawn=kind == "draw")


def shown(h: Held):
    """What the explorer shows in place of a dataset's stored values, ``{"as": "float32" | "uint16" | ... | "hex",
    "dtype": h.dtype}``, or None when it shows numbers of the dataset's own dtype."""
    if h.hex:
        return {"as": "hex", "dtype": h.dtype}
    if h.values is None:
        return None
    v = h.values
    say = "float32" if v.kind == "f" and v.itemsize <= 4 else str(v)
    return None if say == h.dtype else {"as": say, "dtype": h.dtype}


def _h5_ds_info(key: str, ds, role: str, note=None) -> dict:
    """One dataset's h5_meta entry; ``note`` is what the explorer shows in place of its stored values
    (h5display.notes: float32 for a 16-bit float, hex for raw bytes), named ``display``."""
    h = held(ds)
    d = {"key": key, "shape": [int(s) for s in ds.shape], "dtype": h.dtype,
         "nbytes": int(ds.size) * h.itemsize, "role": role}
    if h.storage != h.dtype:
        d["storage_dtype"] = h.storage
    if note is not None:
        d["display"] = note
    strides = ds.attrs.get("torch_strides")
    if strides is not None:
        try:
            d["strides"] = [int(s) for s in strides]
        except (TypeError, ValueError):
            pass                                   # malformed attr: omit, never guess
    if _expected_parse(key)[0] == "expected":
        d["expected_index"] = _expected_parse(key)[1]
        label = _expected_parse(key)[2]
        if label:
            d["label"] = label
    orig = ds.attrs.get("original_name")
    if role == "tensor" and orig is not None:
        d["original_name"] = _norm_attr(orig) if isinstance(orig, bytes) else str(orig)
    # Run-file buffer facts (serve/run_h5.py): `count` elements, `read_back` stored, `param`
    # index and `buffer_role`, and a |Δ|'s `identical` (1: no value differs); only non-negative
    # integers pass. A HEAD run's never-grown buffer
    # keeps its reason; maybe_fetch_full answers None once cleared.
    # `set_row`: a reference the run judged row by row as sets (serve/run/verdict.py)
    for k in ("count", "read_back", "param", "gpu", "identical", "set_row"):
        v = ds.attrs.get(k)
        if hasattr(v, "item") and getattr(v, "ndim", 0) == 0:
            v = v.item()
        if isinstance(v, int) and not isinstance(v, bool) and v >= 0:
            d[k] = int(v)
    if "gpu" in d:
        # a per-GPU copy (serve/run_h5.py): which buffer, and when it was read
        for k in ("buffer", "captured"):
            v = ds.attrs.get(k)
            if v is not None:
                d[k] = _norm_attr(v)
    rr = ds.attrs.get("role")
    if rr is not None:
        rr = _norm_attr(rr)
        if rr in ("input", "output", "ref", "expected", "diff_abs", "diff_rel"):
            d["buffer_role"] = rr
    err = ds.attrs.get("full_error")
    if err is not None:
        d["full_error"] = _norm_attr(err)
    if ds.attrs.get("full_file") is not None:
        d["full_pending"] = True
    # the file holds a prefix of the buffer
    if _truthy_attr(ds.attrs.get("truncated")):
        d["truncated"] = True
        try:
            d["stored_elements"] = int(ds.attrs["stored_elements"])
        except (KeyError, TypeError, ValueError):
            pass                                   # omit, never guess
    # the most leading values "Saved outputs" let the run's .h5 keep of this output (serve/run_h5.py)
    saved = ds.attrs.get("saved")
    if saved is not None:
        try:
            d["saved"] = int(saved)
        except (TypeError, ValueError):
            pass
    # and, where that cap left out values the run read back or would fetch, the sentence the page shows
    note = ds.attrs.get("saved_note")
    if saved is not None and note is not None and _truthy_attr(ds.attrs.get("saved_cut")):
        d["saved_note"] = _norm_attr(note)
        by = ds.attrs.get("saved_by")       # "ceiling" or "plan": no Saved outputs choice keeps more
        if by is not None:
            d["saved_by"] = _norm_attr(by)
    return d


def _truthy_attr(v) -> bool:
    """Set really: 1 / True, not a stored 0 (an imported file may carry `truncated = 0`)."""
    import numpy as np
    if isinstance(v, bytes):
        return v.strip().lower() in (b"1", b"true")
    if isinstance(v, np.generic):
        v = v.item()
    return v is not None and not isinstance(v, str) and bool(v)


def _norm_attr(v):
    import numpy as np
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")[:_MAX_ATTR_CHARS]
    if isinstance(v, np.generic):
        v = v.item()
        if isinstance(v, bytes):
            return v.decode("utf-8", "replace")[:_MAX_ATTR_CHARS]
    if isinstance(v, np.ndarray):
        v = v.tolist()
    if isinstance(v, str):
        return v[:_MAX_ATTR_CHARS]
    if v is None or isinstance(v, (bool, int, float)):
        return v
    if isinstance(v, (list, tuple)):
        return [_norm_attr(x) for x in list(v)[:_MAX_ATTR_LIST]]
    if isinstance(v, dict):
        return {str(k): _norm_attr(x)
                for k, x in sorted(v.items())[:_MAX_ATTR_LIST]}
    return repr(v)[:_MAX_ATTR_CHARS]


def _attrs_dict(attrs) -> dict:
    keys = sorted(str(k) for k in attrs.keys())[:_MAX_ATTRS]
    return {k: _norm_attr(attrs[k]) for k in keys}


def _pt_load(path: str):
    """-> ({flat_key: tensor}, attrs), size-capped before torch.load; flattened like
    kernelbox h5._flatten_dict (nested dicts join with '/', non-tensor leaves become attrs)."""
    import torch
    size = os.path.getsize(path)
    cap = _file_cap()
    if size > cap:
        raise Refused(f".pt file is {size} bytes; the explorer cap is {cap} "
                      f"(set {_FILE_CAP_ENV} to raise it)")
    from .share_store import open_served_file
    try:
        with open_served_file(path) as fh:      # never a file of the share-link store
            raw = torch.load(fh, map_location="cpu", weights_only=True)
    except Exception as e:
        raise Refused(f"not a safe-loadable .pt file "
                      f"({type(e).__name__}: {e})")
    tensors, attrs = {}, {}

    def flat(d, prefix):
        for k, v in d.items():
            key = f"{prefix}/{k}" if prefix else str(k)
            if not prefix and k == "__attrs__" and isinstance(v, dict):
                for ak, av in v.items():
                    attrs[str(ak)] = av
                continue
            if isinstance(v, dict):
                flat(v, key)
            elif isinstance(v, torch.Tensor):
                tensors[key] = v
            else:
                attrs[key] = v

    if isinstance(raw, dict):
        flat(raw, "")
    elif isinstance(raw, torch.Tensor):
        tensors["data"] = raw
    elif isinstance(raw, (list, tuple)):
        for i, v in enumerate(raw):
            if isinstance(v, torch.Tensor):
                tensors[str(i)] = v
            else:
                attrs[str(i)] = v
    else:
        raise Refused(f".pt file must contain a dict, list, or tensor — got "
                      f"{type(raw).__name__}")
    if len(tensors) > _MAX_DATASETS:
        raise Refused(f"more than {_MAX_DATASETS} tensors refused")
    return tensors, attrs


def _t_to_np(t):
    """-> (numpy array, storage dtype or None); bf16 and other non-numpy dtypes widen to f32."""
    import torch
    t = t.detach().cpu()
    if t.dtype == torch.bfloat16:
        return t.float().numpy(), "float32"
    try:
        return t.numpy(), None
    except Exception:
        return t.float().numpy(), "float32"


def _pt_find(tensors: dict, dataset: str):
    if not isinstance(dataset, str) or not dataset:
        raise Refused("'dataset' must be a non-empty string key")
    if dataset not in tensors:
        keys = sorted(tensors)[:_MAX_KEYS_IN_ERROR]
        raise NotFound(f"no dataset {dataset!r}; available: {keys}")
    return tensors[dataset]


def _ext(path: str) -> str:
    return os.path.splitext(path)[1].lower()


def _dispatch_ext(path: str) -> str:
    e = _ext(path)
    if e in _H5_EXTS:
        return "h5"
    if e in _PT_EXTS:
        return "pt"
    raise Refused(f"unsupported extension {e!r} (expected one of "
                  f"{sorted(_ALL_EXTS)})")


def list_files(roots, cap: int = _MAX_LIST_ENTRIES):
    """*.h5/*.hdf5/*.pt/*.pth under ``roots`` without following symlinks -> (entries,
    truncated), sorted by (root, path)."""
    entries, truncated, seen = [], False, set()
    n_dirs = 0
    for root in roots:
        if truncated or not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dirnames.sort()
            n_dirs += 1
            if n_dirs > _MAX_WALK_DIRS:
                truncated = True
                break
            for fn in sorted(filenames):
                if _ext(fn) not in _ALL_EXTS:
                    continue
                full = os.path.join(dirpath, fn)
                try:
                    st = os.lstat(full)
                except OSError:
                    continue
                if not _stat.S_ISREG(st.st_mode):
                    continue                     # symlinks/devices: skipped
                rp = os.path.realpath(full)
                if rp in seen:
                    continue
                seen.add(rp)
                if len(entries) >= cap:
                    truncated = True
                    break
                entries.append({"path": os.path.relpath(full, root),
                                "root": root, "bytes": int(st.st_size),
                                "mtime": int(st.st_mtime), "kind": "file"})
            if truncated:
                break
    entries.sort(key=lambda e: (e["root"], e["path"]))
    return entries, truncated


#: run-file root attrs naming the run, so h5_list rows need no h5_meta open (which may page
#: buffer bytes home over the boundary)
RUN_SUMMARY_ATTRS = ("run_id", "artifact", "function", "gpu_type", "device_name", "mode",
                     "patch_id", "pending_apply", "written_at", "written_ns",
                     "full_pending",
                     "measured_version_id", "measured_from", "input_set", "input_sets_other")


def _run_written(attrs: dict):
    """(epoch seconds, attr): ``written_ns`` is exact; older files have only ``written_at``, in UTC
    or, before the original report, the writing serve's local time. Never the mtime: opening a run rewrites
    its file."""
    ns = attrs.get("written_ns")
    if isinstance(ns, int) and not isinstance(ns, bool) and ns > 0:
        return ns / 1e9, "written_ns"
    t = stamp_epoch(attrs.get("written_at"))
    return (t, "written_at") if t is not None else (None, None)


def run_summary(path: str):
    """A run file's identity attrs (root attrs only), or None; never raises."""
    if _dispatch_ext(path) != "h5":
        return None
    try:
        import h5py
        from .share_store import served_path
        with served_path(path) as checked, h5py.File(checked, "r") as f:
            if _norm_attr(f.attrs.get("convention", "")) != "kscope-run@2":
                return None
            out = {k: _norm_attr(f.attrs[k]) for k in RUN_SUMMARY_ATTRS
                   if k in f.attrs}
    except Exception:            # noqa: BLE001 - advisory metadata only
        return None
    if not out.get("run_id"):
        return None
    out["written"], out["written_from"] = _run_written(out)
    return out


def file_meta(path: str) -> dict:
    if _dispatch_ext(path) == "pt":
        return _pt_file_meta(path)
    return _h5_file_meta(path)


def _h5_file_meta(path: str) -> dict:
    import h5py
    from .h5display import notes
    with _open_h5(path) as f:
        tg = (_tg_group(f, "_meta") is not None
              and _tg_group(f, "tensors") is not None)
        notes_by_key = notes(f)
        if tg:
            datasets = []
            grp = f["tensors"]
            for name in sorted(grp):
                if len(name) > _MAX_NAME:
                    raise Refused(f"HDF5 object name longer than {_MAX_NAME} "
                                  "chars refused")
                link = grp.get(name, getlink=True)
                if isinstance(link, h5py.ExternalLink):
                    raise Refused("HDF5 external link refused — the explorer "
                                  "reads only self-contained files")
                obj = grp.get(name)
                if not isinstance(obj, h5py.Dataset):
                    continue
                _check_ds_selfcontained(obj)
                datasets.append(_h5_ds_info(f"tensors/{name}", obj, "tensor", notes_by_key.get(f"tensors/{name}")))
                if len(datasets) > _MAX_DATASETS:
                    raise Refused(f"more than {_MAX_DATASETS} datasets "
                                  "refused")
            tag = _norm_attr(f["_meta"].attrs.get("format", ""))
            if tag not in ("", "torchgraph-opdump@2"):
                raise Refused(f"unknown op-dump format {tag!r} (this "
                              "explorer reads torchgraph-opdump@1 and @2)")
            out = {"convention": ("torchgraph-opdump@2" if tag
                                  else "torchgraph-opdump@1"),
                   "datasets": datasets,
                   "attrs": _attrs_dict(f.attrs), "meta": _tg_meta(f["_meta"])}
            return _finalize(out)
        walked = _walk_h5_datasets(f)
        run = _norm_attr(f.attrs.get("convention", "")) == RUN_CONVENTION
        datasets = [_h5_ds_info(k, ds, _per_gpu_role(ds) or (_run_role(ds) if run else None)
                                or _display_role(k), notes_by_key.get(k))
                    for k, ds in walked]
        out = {"convention": "kbox-flat" if datasets else "unknown",
               "datasets": datasets, "attrs": _attrs_dict(f.attrs)}
        return _finalize(out)


def _tg_meta(meta_grp) -> dict:
    a = meta_grp.attrs
    out = {}
    if "sections" in a:
        out["sections"] = [_norm_attr(s) for s in list(a["sections"])[:64]]
    if "num_groups" in a:
        try:
            out["num_groups"] = int(a["num_groups"])
        except (TypeError, ValueError):
            pass
    out["has_graph_code"] = bool("graph_code" in a or "graph_codes" in a)
    return out


def _pt_file_meta(path: str) -> dict:
    tensors, attrs = _pt_load(path)
    datasets = []
    for key in sorted(tensors):
        t = tensors[key]
        _sr, idx, label = _expected_parse(key)
        role = _display_role(key)
        d = {"key": key, "shape": [int(s) for s in t.shape],
             "dtype": _norm_dtype(t.dtype),
             "strides": [int(s) for s in t.stride()],
             "nbytes": int(t.numel()) * int(t.element_size()), "role": role}
        if _sr == "expected":
            d["expected_index"] = idx
            if label:
                d["label"] = label
        datasets.append(d)
    out = {"convention": "kbox-flat", "datasets": datasets,
           "attrs": _attrs_dict({k: attrs[k] for k in sorted(attrs)})}
    return _finalize(out)


def _case_keys(path: str):
    """-> (sorted input keys, n_expected); h5 reads no payload, .pt pays the capped load."""
    if _dispatch_ext(path) == "pt":
        keys = sorted(_pt_load(path)[0])
    else:
        with _open_h5(path) as f:
            keys = [k for k, _ in _walk_h5_datasets(f)]
    n_exp = _expected_count(keys)
    # got_* are recorded candidate outputs, not inputs. Only this filter: a suite may name an
    # input `out_features`, which _display_role would call an output.
    inputs = sorted(k for k in keys
                    if _expected_parse(k)[0] not in ("expected", "got"))
    return inputs, n_exp


def suite_meta(dirpath: str) -> dict:
    """A kernelbox suite directory (one case per file) -> {cases, input_keys, n_expected};
    a broken case is reported per entry, never fatal."""
    files = sorted(f for f in os.listdir(dirpath) if _ext(f) in _ALL_EXTS)
    if not files:
        raise Refused(f"no .h5/.hdf5/.pt/.pth case files in {dirpath!r}")
    cases, input_keys, n_expected = [], None, None
    for fname in files[:_MAX_SUITE_CASES]:
        entry = {"name": os.path.splitext(fname)[0], "file": fname}
        try:
            inputs, n_exp = _case_keys(_child_path(dirpath, fname))
            entry["n_inputs"] = len(inputs)
            entry["n_expected"] = n_exp
            if input_keys is None:
                input_keys, n_expected = inputs, n_exp
        except ValueError as e:
            entry["error"] = str(e)[:500]
        cases.append(entry)
    out = {"cases": cases, "input_keys": input_keys or [],
           "n_expected": 0 if n_expected is None else n_expected}
    if len(files) > _MAX_SUITE_CASES:
        out["truncated"] = True
    return _finalize(out)


@contextmanager
def _dataset(path: str, key: str, *, whole: bool = False):
    """One file read with its true/storage dtype: an HDF5 dataset as :class:`Held`, a .pt tensor as its numpy
    array. .pt loads are file-capped; HDF5 whole reads are dataset-capped before decoding; the handle stays
    open only while the consumer reads."""
    cap = _file_cap() if whole else None
    if _dispatch_ext(path) == "pt":
        tensors, _attrs = _pt_load(path)
        tensor = _pt_find(tensors, key)
        data, storage = _t_to_np(tensor)
        yield data, {"dtype": _norm_dtype(tensor.dtype),
                     "storage_dtype": storage, "shape": list(data.shape)}
    else:
        with _open_h5(path) as f:
            h = held(find_h5_dataset(f, key))
            nbytes = h.size * h.itemsize
            if whole and nbytes > cap:
                raise Refused(f"dataset {key!r} is {nbytes} bytes; the "
                              f"whole-array cap is {cap} (set {_FILE_CAP_ENV} "
                              "to raise it)")
            yield h, {"dtype": h.dtype, "storage_dtype": h.storage if h.storage != h.dtype else None,
                      "shape": list(h.shape)}


def _format_values(arr):
    kind = arr.dtype.kind
    if kind == "f":
        return [_round9(v) if isinstance(v, float) else v
                for v in arr.tolist()]
    if kind in "iu":
        return [int(v) for v in arr.tolist()]
    if kind == "b":
        return [bool(v) for v in arr.tolist()]
    raise Refused(f"unsupported dtype kind {kind!r} for value slicing "
                  f"(dtype {arr.dtype})")


def _exact_values(arr):
    """Each value as text that names it exactly, for a reader that must compare values (a
    JavaScript page reads a JSON number as a double, and _format_values rounds a float to 9
    digits). A float is the shortest decimal of its value widened to float64, which is exact for
    the float16 and float32 values :func:`held` reads (bfloat16 and the fp8 formats as float32)
    and parses back to that value with any float64 reader (JavaScript's Number); a non-finite
    one is "NaN", "Infinity" or "-Infinity", as the run reply spells it (a NaN's payload is not
    a value: the server's compare keeps bit identity). An integer is its decimal digits."""
    import numpy as np
    kind = arr.dtype.kind
    if kind == "f":
        tok = {float("inf"): "Infinity", float("-inf"): "-Infinity"}
        return ["NaN" if v != v else tok.get(v) or repr(v)
                for v in arr.astype(np.float64).tolist()]
    if kind in "iu":
        return [str(int(v)) for v in arr.tolist()]
    return _format_values(arr)


def check_shape2(shape, total: int, where: str = "shape"):
    """Validate a 2-D view ``[rows, cols]`` (one may be -1) over ``total`` elements."""
    if not isinstance(shape, (list, tuple)) or len(shape) != 2:
        raise Refused(f"{where} must be a 2-item list [rows, cols]")
    dims = []
    for v in shape:
        if isinstance(v, bool) or not isinstance(v, int):
            raise Refused(f"{where} entries must be integers")
        dims.append(int(v))
    r, c = dims
    if r == -1 and c == -1:
        raise Refused(f"{where}: only one dimension may be -1")
    if c == -1:
        if r < 1 or total % r:
            raise Refused(f"{where}: {total} elements do not split into "
                          f"{r} rows")
        c = total // r
    elif r == -1:
        if c < 1 or total % c:
            raise Refused(f"{where}: {total} elements do not split into "
                          f"{c} columns")
        r = total // c
    if r < 1 or c < 1:
        raise Refused(f"{where} dimensions must be >= 1 (or -1 for one)")
    if r * c != total:
        raise Refused(f"{where} [{r}, {c}] = {r * c} elements; the dataset "
                      f"has {total}")
    return r, c


def slice_dataset(path: str, dataset: str, offset: int = 0, count: int = 256,
                  stride: int = 1, shape=None, col_count=None, exact: bool = False) -> dict:
    """A bounded window of a dataset's flattened values (stored values, true dtype).
    ``shape=[rows, cols]`` snaps the window to whole rows (stride 1) and adds ``grid``. ``col_count`` keeps only
    each row's first ``col_count`` columns, so a view that draws a few columns of wide rows gets its rows within
    the count cap: ``count`` then counts the values returned, and ``grid.col_count`` says how many a row holds.
    Values are read as :func:`held` reads them; a dataset that holds no numbers (opaque, an odd float, an encoding
    the decoder refuses, any compound) answers each element's bytes in hex, and ``display`` says what the values
    show (:func:`shown`). ``exact`` sends each number as text that names it exactly (:func:`_exact_values`)."""
    import numpy as np
    if offset < 0 or stride < 1 or count < 1:
        raise Refused("offset must be >=0, count >=1, stride >=1")
    count = min(count, _MAX_SLICE_COUNT)
    if shape is not None and stride != 1:
        raise Refused("a 2-D 'shape' view needs stride 1")
    if col_count is not None and (shape is None or col_count < 1):
        raise Refused("'col_count' needs a 2-D 'shape' view and must be >=1")
    with _dataset(path, dataset) as (src, info):
        total = int(src.size)
        grid = None
        asked = count
        if shape is not None:
            grid, offset, count = _snap_rows(shape, total, offset, count)
        if grid is not None and col_count is not None and col_count < grid[1]:
            return _finalize(_column_window(src, info, total, grid, offset // grid[1], asked, col_count, exact))
        n = min(count, max(0, (total - 1 - offset) // stride + 1))
        values, note = _slice_values(src, offset + stride * np.arange(n, dtype=np.int64), exact)
    shape, true_dtype, storage = info["shape"], info["dtype"], info["storage_dtype"]
    out = {"shape": shape, "dtype": true_dtype, "total": total,
           "offset": offset, "stride": stride, "count": len(values),
           "values": values}
    if note is not None:
        out["display"] = note
    if grid is not None:
        rows, cols = grid
        out["grid"] = {"rows": rows, "cols": cols, "row0": offset // cols,
                       "nrows": (len(values) + cols - 1) // cols}
    if storage is not None:
        out["storage_dtype"] = storage
    return _finalize(out)


def _slice_values(src, idx, exact: bool = False):
    """``(values, display)`` of the elements at flat indices ``idx`` as Slice answers them: numbers (``exact``: as
    :func:`_exact_values` names them), or each element's bytes in hex for a dataset that holds none, and what they
    show (:func:`shown`)."""
    numbers = _exact_values if exact else _format_values
    if not isinstance(src, Held):                          # a .pt tensor
        return numbers(src.reshape(-1)[idx]), None
    if src.hex:
        return [v.decode("ascii") for v in src.at(idx)], shown(src)
    if src.values is None:
        raise Refused(f"unsupported dtype {src.dtype} for value slicing")
    return numbers(src.at(idx)), shown(src)


def _column_window(src, info, total: int, grid, first: int, count: int, col_count: int,
                   exact: bool = False) -> dict:
    """Rows ``first``.. of a ``[rows, cols]`` view, each cut to its first ``col_count`` columns: as many rows as
    ``count`` values hold (at least one), within the slice cap and the view's last row. A row wider than the cap is
    cut to the cap, and ``grid.col_count`` says the width each row came back at; past the last row the window is
    empty, as without ``col_count``."""
    import numpy as np
    rows, cols = grid
    width = min(col_count, cols, _MAX_SLICE_COUNT)
    nrows = max(0, min(max(1, count // width), _MAX_SLICE_COUNT // width, rows - first))
    idx = ((first + np.arange(nrows, dtype=np.int64))[:, None] * cols + np.arange(width, dtype=np.int64)).reshape(-1)
    values, note = _slice_values(src, idx, exact)
    out = {"shape": info["shape"], "dtype": info["dtype"], "total": total, "offset": first * cols, "stride": 1,
           "count": len(values), "values": values,
           "grid": {"rows": rows, "cols": cols, "row0": first, "nrows": nrows, "col_count": width}}
    if note is not None:
        out["display"] = note
    if info["storage_dtype"] is not None:
        out["storage_dtype"] = info["storage_dtype"]
    return out


def _snap_rows(shape, total: int, offset: int, count: int):
    rows, cols = check_shape2(shape, total)
    offset = (offset // cols) * cols
    nrows = max(1, -(-count // cols))
    count = nrows * cols
    # A row wider than the cap: whole rows if one fits, else a partial row.
    if count > _MAX_SLICE_COUNT:
        count = max(cols, (_MAX_SLICE_COUNT // cols) * cols) \
            if cols <= _MAX_SLICE_COUNT else _MAX_SLICE_COUNT
    return (rows, cols), offset, count


def _decade_edges():
    import numpy as np
    return np.logspace(_DECADE_LO, _DECADE_HI,
                       (_DECADE_HI - _DECADE_LO) + 1)


def dataset_stats(path: str, dataset: str, bins: int = 64) -> dict:
    """Streaming summary: extremes, moments, NaN/Inf/zero counts, linear and log-decade
    histograms. Two chunked passes; a 512 MB dataset never loads whole."""
    if not (2 <= bins <= 1024):
        raise Refused("bins must be in [2, 1024]")
    with _dataset(path, dataset) as (src, info):
        if isinstance(src, Held):
            src.need("Stats")
            out = _stats_impl(lambda: src.chunks(_MAX_READ_BYTES), bins)
        else:                                                  # a .pt tensor
            if src.dtype.kind not in "fiub":
                raise Refused(f"unsupported dtype kind {src.dtype.kind!r} for "
                              f"stats (dtype {src.dtype})")
            out = _stats_impl(lambda: iter((src.reshape(-1),)), bins)
    out.update(dtype=info["dtype"], shape=info["shape"])
    if info["storage_dtype"] is not None:
        out["storage_dtype"] = info["storage_dtype"]
    return _finalize(out)


def _stats_impl(make_chunks, bins: int) -> dict:
    import numpy as np
    n = fin_c = nan_c = inf_c = zero_c = 0
    mn = mx = absmax = None
    # Chan's chunk-mergeable variance: sum(x^2)-mean^2 cancels on large, low-variance data.
    mean_acc = 0.0
    m2_acc = 0.0
    edges = _decade_edges()
    dec = np.zeros(len(edges) - 1, dtype=np.int64)
    under = over = 0
    # Integer extremes in exact integer math: float64 rounds a u64 %globaltimer near 1.8e18
    # to the nearest 256 (KTIME_FEEDBACK 2.6).
    all_int = True
    imn = imx = None
    for chunk in make_chunks():
        if chunk.dtype.kind not in "fiub":
            raise Refused(f"unsupported dtype kind {chunk.dtype.kind!r} "
                          "for stats")
        if chunk.dtype.kind in "iu":
            if chunk.size:
                lo, hi = int(chunk.min()), int(chunk.max())
                imn = lo if imn is None else min(imn, lo)
                imx = hi if imx is None else max(imx, hi)
        else:
            all_int = False
        c = chunk.astype(np.float64, copy=False)
        n += int(c.size)
        nan_c += int(np.isnan(c).sum())
        inf_c += int(np.isinf(c).sum())
        zero_c += int((c == 0).sum())
        fin = c[np.isfinite(c)]
        if fin.size:
            cmn, cmx = float(fin.min()), float(fin.max())
            mn = cmn if mn is None else min(mn, cmn)
            mx = cmx if mx is None else max(mx, cmx)
            a = np.abs(fin)
            cam = float(a.max())
            absmax = cam if absmax is None else max(absmax, cam)
            cn = int(fin.size)
            cmean = float(fin.mean())
            cm2 = float(((fin - cmean) ** 2).sum())
            if fin_c == 0:
                mean_acc, m2_acc = cmean, cm2
            else:
                delta = cmean - mean_acc
                tot = fin_c + cn
                mean_acc = mean_acc + delta * cn / tot
                m2_acc = m2_acc + cm2 + delta * delta * fin_c * cn / tot
            fin_c += cn
            a = a[a > 0]
            under += int((a < edges[0]).sum())
            over += int((a >= edges[-1]).sum())
            mid = a[(a >= edges[0]) & (a < edges[-1])]
            if mid.size:
                dec += np.histogram(mid, bins=edges)[0]
    if fin_c:
        mean = mean_acc
        std = float(np.sqrt(max(m2_acc / fin_c, 0.0)))
        hedges = np.histogram_bin_edges(np.empty(0), bins=bins,
                                        range=(mn, mx))
        counts = np.zeros(bins, dtype=np.int64)
        for chunk in make_chunks():
            c = chunk.astype(np.float64, copy=False)
            fin = c[np.isfinite(c)]
            if fin.size:
                counts += np.histogram(fin, bins=bins, range=(mn, mx))[0]
        hist = {"edges": [float(e) for e in hedges],
                "counts": [int(x) for x in counts]}
    else:
        mean = std = None
        hist = {"edges": [], "counts": []}
    out = {"numel": n, "finite_count": fin_c, "nan_count": nan_c,
           "inf_count": inf_c, "zero_count": zero_c,
           "min": mn, "max": mx, "mean": mean, "std": std, "absmax": absmax,
           "histogram": hist,
           "abs_log_histogram": {"edges": [float(e) for e in edges],
                                 "counts": [int(x) for x in dec],
                                 "underflow": under, "overflow": over}}
    if all_int and imn is not None:
        out.update(min=imn, max=imx, absmax=max(abs(imn), abs(imx)),
                   approximate=["mean", "std", "histogram"])
    return out


def load_array(path: str, dataset: str):
    """-> (array of the tensor's values, {dtype, storage_dtype, shape}), read as :func:`held` reads them;
    per-dataset byte-capped."""
    with _dataset(path, dataset, whole=True) as (src, info):
        return (src.numbers("Diff") if isinstance(src, Held) else src), info


def _scalar(flat_orig, i):
    """One element of the original (pre-float64) array as a JSON-safe scalar."""
    v = flat_orig[i]
    k = flat_orig.dtype.kind
    if k == "f":
        return _round9(float(v))
    if k in "iu":
        return int(v)
    if k == "b":
        return bool(v)
    return float(v)


#: max differing uint64-vs-signed elements diffed exactly; past it the float diff is flagged
_EXACT_DIFF_MAX = 1 << 20


def _int_absdiff(fa, fb):
    """Exact |a - b| -> ``(ne, full, sparse)``: the exact differs mask, a uint64 array of
    differences when one 64-bit type holds both, or (indices, Python ints) for a uint64-vs-signed
    pair. Both None past _EXACT_DIFF_MAX such elements."""
    import numpy as np
    if fa.dtype.kind == "u" and fb.dtype.kind == "u":
        wide = np.uint64
    elif all(d.kind == "i" or d.itemsize < 8 for d in (fa.dtype, fb.dtype)):
        wide = np.int64
    else:
        wide = None
    if wide is not None:
        wa, wb = fa.astype(wide), fb.astype(wide)
        ua, ub = wa.view(np.uint64), wb.view(np.uint64)
        with np.errstate(over="ignore"):
            d = np.where(wa >= wb, ua - ub, ub - ua)
        return d != 0, d, None
    # uint64 against signed: numpy would compare as float64
    u, sg = (fa, fb) if fa.dtype.kind == "u" else (fb, fa)
    neg = sg < 0
    ne = neg | (u.astype(np.uint64) != sg.astype(np.int64).view(np.uint64))
    idx = np.flatnonzero(ne)
    if idx.size > _EXACT_DIFF_MAX:
        return ne, None, None
    vals = [abs(int(fa[i]) - int(fb[i])) for i in idx.tolist()]
    return ne, None, (idx, vals)


def _sign_mag(x):
    """An integer-valued array as ``(negative, |x| as uint64, exact)``; ``exact`` is False where a float
    is a fraction or past 2**64, so it is no 64-bit integer."""
    import numpy as np
    if x.dtype.kind == "u":
        return np.zeros(x.size, bool), x.astype(np.uint64), np.ones(x.size, bool)
    if x.dtype.kind == "i":
        v = x.astype(np.int64)
        neg = v < 0
        with np.errstate(over="ignore"):
            mag = np.where(neg, (-(v + 1)).view(np.uint64) + np.uint64(1), v.view(np.uint64))
        return neg, mag, np.ones(x.size, bool)
    f = x.astype(np.float64)
    exact = (np.floor(f) == f) & (np.abs(f) < 2.0 ** 64)
    return f < 0, np.where(exact, np.abs(f), 0.0).astype(np.uint64), exact


_EXACT_PY_MAX = 100_000    # pairs _exact_err settles one by one with exact rationals


def _exact_err(fa, fb):
    """``b - a`` where either side holds integers -> ``(ne, err, inexact)``, else None (two float arrays).

    Two values below 2**52 differ by at most 2**53, which float64 holds exactly, so only the elements from
    there up are redone, from each value's sign and 64-bit magnitude: ``ne`` is the exact differs mask and
    ``err`` the float64 nearest the exact difference. The few pairs that 64-bit magnitudes cannot hold (a
    fraction, or a float past 2**64, beside a large integer) are settled with exact rationals. ``inexact``
    marks a difference that float64 had to round, so its size is the nearest float64, not the exact value."""
    import numpy as np
    if fa.dtype.kind not in "iu" and fb.dtype.kind not in "iu":
        return None
    a64, b64 = fa.astype(np.float64), fb.astype(np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        err = b64 - a64
        ne = a64 != b64
        care = np.flatnonzero(np.isfinite(a64) & np.isfinite(b64)
                              & ((np.abs(a64) >= 2.0 ** 52) | (np.abs(b64) >= 2.0 ** 52)))
    inexact = np.zeros(err.shape, bool)
    if not care.size:
        return ne, err, inexact
    na, ma, xa = _sign_mag(fa[care])
    nb, mb, xb = _sign_mag(fb[care])
    same, up = na == nb, mb > ma
    with np.errstate(over="ignore"):
        # in uint64, so an opposite-sign sum stays exact unless it passes 2**64
        mag_u = np.where(same, np.where(up, mb - ma, ma - mb), ma + mb)
        wrapped = ~same & (mag_u < ma)
        mag = np.where(wrapped, ma.astype(np.float64) + mb.astype(np.float64), mag_u.astype(np.float64))
    zero = same & (ma == mb)
    pos = np.where(same, up != na, ~nb)              # b - a > 0
    exact = xa & xb
    ok = care[exact]
    err[ok] = np.where(zero, 0.0, np.where(pos, mag, -mag))[exact]
    ne[ok] = ~zero[exact]
    inexact[ok] = ((mag_u > 2 ** 53) | wrapped)[exact]   # float64 holds integers up to 2**53 exactly
    rest = care[~exact]
    if rest.size > _EXACT_PY_MAX:
        # Too many for exact Python arithmetic (e.g. garbage floats beside large integers): every such pair
        # differs, keeps float64's nearest difference, and is marked rounded, so no tolerance passes it.
        ne[rest] = inexact[rest] = True
        err[rest[err[rest] == 0]] = np.inf
        return ne, err, inexact
    for i in rest.tolist():
        d = _exact_number(fb[i]) - _exact_number(fa[i])
        err[i], ne[i] = float(d), d != 0
        inexact[i] = float(err[i]) != d              # Python compares a float with an int or Fraction exactly
    return ne, err, inexact


def _exact_number(v):
    """A NumPy scalar as an exact Python number: an int for an integer or a whole float, else a Fraction."""
    from fractions import Fraction
    if v.dtype.kind in "iub":
        return int(v)
    f = float(v)
    return int(f) if f.is_integer() else Fraction(f)


def _decade_hist(vals) -> dict:
    import numpy as np
    edges = _decade_edges()
    under = int((vals < edges[0]).sum())
    over = int((vals >= edges[-1]).sum())
    mid = vals[(vals >= edges[0]) & (vals < edges[-1])]
    counts = (np.histogram(mid, bins=edges)[0] if mid.size
              else np.zeros(len(edges) - 1, dtype=np.int64))
    return {"edges": [float(e) for e in edges],
            "counts": [int(x) for x in counts],
            "underflow": under, "overflow": over}


def numscope_unavailable(exc: BaseException) -> dict:
    """Why numscope cannot be imported, as ``{code, error, hint}``: a studio
    package without it (``KG_STUDIO_PACKAGE`` FAST) is ``numscope_not_in_package``
    with how to get it, anything else ``numscope_unavailable``."""
    pkg = (os.environ.get("KG_STUDIO_PACKAGE") or "").strip()
    raw = f"{type(exc).__name__}: {exc}"
    if pkg and pkg != "full":
        return {"code": "numscope_not_in_package",
                "error": f"numscope is not in the {pkg} studio package this "
                         f"serve runs ({raw}): tier-2 accuracy (ULP, exact "
                         "fractions, post-quant) needs the full package",
                "hint": 'Full comparison support is unavailable on this server; basic tolerance and digest checks work here'}
    return {"code": "numscope_unavailable",
            "error": f"Could not load numscope ({raw}).",
            "hint": "Check that studio/numscope is present and restart through local.py "
                    "or redeploy the full app. See docs/local.md and docs/modal.md."}


def _ulp_block(a64, b64, dtype_a: str, dtype_b: str, shape):
    """-> (ulp dict, None) or (None, reason), via numscope on the true dtype's grid."""
    if dtype_a != dtype_b:
        return None, f"dtype mismatch (a={dtype_a}, b={dtype_b})"
    if dtype_a not in _FLOAT_DTYPES:
        return None, f"no ULP grid for dtype {dtype_a}"
    try:
        from numscope.metrics import compare_arrays
    except Exception as e:                        # environment, not a bug
        u = numscope_unavailable(e)
        if u["code"] == "numscope_not_in_package":
            return None, (f"numscope unavailable ({type(e).__name__}): ULP "
                          "needs numscope, which this studio package leaves "
                          "out; atol/rtol and the digests above are complete. "
                          "For ULPs, install the full package")
        return None, (f"numscope unavailable ({type(e).__name__}: {e}); "
                      f"{u['hint']}")
    try:
        spec = compare_arrays(a64, b64, dtype=dtype_a, shape=tuple(shape))
        stats = spec.ulp_stats()
        p99 = spec.ulp_percentiles((99,)).get("p99")
        hist = spec.ulp_histogram(16)
        return {"max": stats["max"], "p99": p99,
                "histogram": {"edges": [float(e) for e in hist.get("edges", [])],
                              "counts": [int(c) for c in hist.get("counts", [])],
                              "exact": int(hist.get("exact", 0))}}, None
    except Exception as e:
        return None, f"numscope compare failed ({type(e).__name__}: {e})"


def diff_arrays(a, b, *, dtype_a: str = "float32", dtype_b: str = "float32",
                atol: float = 1e-5, rtol: float = 1e-5,
                worst_k: int = 16, reference: str = "b") -> dict:
    """Elementwise a-vs-b; reference chooses the relative-error and rtol denominator.
    The default is B; A agrees with a run's reference/output comparison without reordering its sides."""
    if not isinstance(reference, str) or reference not in ("a", "b"):
        raise Refused("reference must be 'a' or 'b'")
    import numpy as np
    a = np.asarray(a)
    b = np.asarray(b)
    if tuple(a.shape) != tuple(b.shape):
        raise Refused(f"shape mismatch: a is {list(a.shape)}, "
                      f"b is {list(b.shape)}")
    worst_k = max(0, min(int(worst_k), _MAX_WORST_K))
    shape = tuple(int(s) for s in a.shape) or (int(a.size),)
    fa, fb = a.reshape(-1), b.reshape(-1)
    a64 = fa.astype(np.float64)
    b64 = fb.astype(np.float64)
    n = int(a64.size)
    nan_a_m, nan_b_m = np.isnan(a64), np.isnan(b64)
    basis = a64 if reference == "a" else b64
    both_fin = np.isfinite(a64) & np.isfinite(b64)
    with np.errstate(invalid="ignore", over="ignore"):
        absd = np.abs(a64 - b64)
        if reference == "a":
            # The run verdict: matching NaNs/infinities agree; finite pairs need a finite difference.
            # In particular an infinite output cannot pass an overflowed finite reference bound.
            close = ((nan_a_m & nan_b_m) | (a64 == b64)
                     | (both_fin & np.isfinite(absd) & (absd <= atol + rtol * np.abs(a64))))
        else:
            close = np.isclose(a64, b64, rtol=rtol, atol=atol, equal_nan=True)
            # a NaN or infinity against anything else never passes, even when the bound overflows
            close &= both_fin | (a64 == b64) | (nan_a_m & nan_b_m)
        # a finite pair whose difference overflows float64 is judged at half scale
        over = both_fin & np.isinf(absd)
        if reference == "b" and over.any():
            close = np.where(over, np.abs(a64 / 2 - b64 / 2) <= atol / 2 + rtol * (np.abs(b64) / 2), close)
    # Where integers are involved, differences are exact (_exact_err). float64 can round the difference or
    # the tolerance beside a value past 2**52, or a fraction beside a large value, so an unequal pair within
    # a few ulps (of its largest number) of its tolerance is settled with exact arithmetic on the original
    # operands.
    exact_d = sparse = None
    approx = False
    ex = _exact_err(fa, fb)
    if ex is not None:
        ne, err, inexact = ex
        absd = np.abs(err)
        if fa.dtype.kind in "iu" and fb.dtype.kind in "iu":
            _ne, exact_d, sparse = _int_absdiff(fa, fb)
            approx = exact_d is None and sparse is None
        else:
            approx = bool((inexact & ne).any())
    if math.isfinite(atol) and math.isfinite(rtol):
        with np.errstate(invalid="ignore", over="ignore"):
            bound = atol + rtol * np.abs(basis)
            # The float64 copies of large integers are off by up to half a unit in their own last place.
            size = np.maximum(np.maximum(np.abs(a64), np.abs(b64)), np.maximum(absd, bound))
            near = np.abs(bound - absd) <= 8 * np.spacing(np.where(np.isfinite(size), size, 0.0))
        close = np.array(close, dtype=bool)
        # Equal pairs are settled already, so only the pair itself decides its verdict.
        unequal = ne if ex is not None else a64 != b64
        for i in np.flatnonzero(both_fin & unequal & near).tolist():
            xa, xb = Fraction(fa[i].item()), Fraction(fb[i].item())
            ref = xa if reference == "a" else xb
            close[i] = abs(xa - xb) <= Fraction(atol) + Fraction(rtol) * abs(ref)
    fin_abs = absd[both_fin]
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = absd / np.abs(basis)
    rel_valid = both_fin & (basis != 0)
    worst = []
    if worst_k and n and sparse is not None:
        idx, vals = sparse
        for j in sorted(range(len(vals)), key=lambda j: (-vals[j], int(idx[j])))[:worst_k]:
            i = int(idx[j])
            worst.append({
                "index": [int(x) for x in np.unravel_index(i, shape)],
                "a": _scalar(fa, i), "b": _scalar(fb, i), "abs": vals[j],
                "rel": _round9(float(rel[i])) if rel_valid[i] else None})
    elif worst_k and n:
        if exact_d is not None:
            # integers rank by their exact difference
            order = np.lexsort((np.arange(n), ~exact_d))
            score = exact_d
        else:
            score = np.where(both_fin, absd, -1.0)
            order = np.lexsort((np.arange(n), -score))
        for i in order[:worst_k]:
            i = int(i)
            if score[i] <= 0:
                break                            # zero/absent diffs: not offenders
            row = {
                "index": [int(x) for x in np.unravel_index(i, shape)],
                "a": _scalar(fa, i), "b": _scalar(fb, i),
                "abs": (int(exact_d[i]) if exact_d is not None
                        else _round9(float(absd[i]))),
                "rel": _round9(float(rel[i])) if rel_valid[i] else None}
            if row["a"] == row["b"]:
                # A positive difference can vanish when each side rounds to nine digits.
                # Keep the numeric fields and add exact text for just those collisions.
                row["a_exact"] = _exact_values(fa[i:i + 1])[0]
                row["b_exact"] = _exact_values(fb[i:i + 1])[0]
            worst.append(row)
    # zero elements compare nothing: never close, never identical
    allclose = bool(n) and bool(close.all())
    out = {
        "n": n, "shape": list(shape),
        "allclose": allclose,
        # one type and every bit: +0.0 against -0.0 and two NaN payloads are close and not identical, as in a
        # run's compare, and a bfloat16 read as float32 is not a float32. diff_datasets also checks what is stored.
        "identical": (allclose and dtype_a == dtype_b and fa.dtype == fb.dtype
                      and fa.tobytes() == fb.tobytes()),
        "failed_elements": int((~close).sum()),
        "atol": atol, "rtol": rtol, "reference": reference,
        "max_abs": ((int(exact_d.max()) if exact_d is not None
                     else max(sparse[1], default=0) if sparse is not None
                     else float(fin_abs.max())) if fin_abs.size else None),
        "mean_abs": float(fin_abs.mean()) if fin_abs.size else None,
        "max_rel": (float(rel[rel_valid].max()) if rel_valid.any() else None),
        # differences against a zero reference, which max_rel leaves out: their relative error is undefined
        "zero_ref_diffs": int((both_fin & (basis == 0) & (absd > 0)).sum()),
        "exact": int((fin_abs == 0).sum()),
        "nan": {"a": int(nan_a_m.sum()), "b": int(nan_b_m.sum()),
                "mismatch": int((nan_a_m ^ nan_b_m).sum())},
        # sign-aware: +inf vs +inf agrees
        "inf": {"a": int(np.isinf(a64).sum()), "b": int(np.isinf(b64).sum()),
                "mismatch": int(((np.isposinf(a64) != np.isposinf(b64))
                                 | (np.isneginf(a64)
                                    != np.isneginf(b64))).sum())},
        "worst": worst,
        "abs_histogram": _decade_hist(fin_abs[fin_abs > 0]),
    }
    if approx:
        out["max_abs_approximate"] = True
    if not n:
        out["not_compared"] = "both sides hold zero elements, so nothing was compared"
    ulp, why = _ulp_block(a64, b64, dtype_a, dtype_b, shape)
    if ulp is not None:
        out["ulp"] = ulp
    else:
        out["ulp_unavailable"] = why
    return _finalize(out)


def _stored_bytes(path: str, dataset: str, n: int) -> tuple:
    """The first ``n`` elements as the file holds them, with their stored type and byte order; a .pt
    tensor's as its array holds them."""
    with _dataset(path, dataset, whole=True) as (src, _info):
        if isinstance(src, Held):     # the file's own type: the raw read may come back in this machine's order
            kind, raw = src.ds.dtype.str, _raw(src.ds, src.ds.id.get_space(), src.shape or (1,))
        else:
            kind, raw = src.dtype.str, src
        return kind, raw.reshape(-1)[:n].tobytes()


def diff_datasets(path_a: str, dataset_a: str, path_b, dataset_b,
                  atol: float = 1e-5, rtol: float = 1e-5,
                  worst_k: int = 16, reference: str = "b") -> dict:
    """Two datasets (path_b None: a sibling of path_a) -> diff_arrays plus provenance."""
    if path_b is None and (dataset_b is None or dataset_b == dataset_a):
        raise Refused("with 'path_b' omitted, 'dataset_b' must name a "
                      "DIFFERENT sibling dataset in 'path_a' (e.g. "
                      "expected_0 vs an actual)")
    pb = path_b if path_b is not None else path_a
    db = dataset_b if dataset_b is not None else dataset_a
    a, ia = load_array(path_a, dataset_a)
    b, ib = load_array(pb, db)
    held = {"a": int(a.size), "b": int(b.size)}      # what each side stores
    prefix = None
    if tuple(a.shape) != tuple(b.shape):
        a, b, prefix = _common_prefix(a, b, (path_a, dataset_a), (pb, db))
    d = diff_arrays(a, b, dtype_a=ia["dtype"], dtype_b=ib["dtype"],
                    atol=atol, rtol=rtol, worst_k=worst_k, reference=reference)
    # The values above are decoded, and that can hide what the files hold: HDF5 widens bfloat16 NaNs of two
    # payloads to one float32. Stored big-endian against little-endian also reads as not identical.
    if d["identical"]:
        d["identical"] = (ia["storage_dtype"] == ib["storage_dtype"]
                          and _stored_bytes(path_a, dataset_a, d["n"]) == _stored_bytes(pb, db, d["n"]))
    d["a"] = {"path": path_a, "dataset": dataset_a, "dtype": ia["dtype"],
              "shape": ia["shape"]}
    d["b"] = {"path": pb, "dataset": db, "dtype": ib["dtype"],
              "shape": ib["shape"]}
    # A run buffer stored short of its kernel buffer says so: a 10-element diff is not the buffer's.
    short = []
    for side, path, ds in (("a", path_a, dataset_a), ("b", pb, db)):
        bc = _buffer_count(path, ds)
        if bc is not None and bc > int(d["n"]):
            d[side]["buffer_count"] = bc
            short.append(f"{side} ({ds}) holds {held[side]:,} of its "
                         f"buffer's {bc:,} elements")
    if prefix is not None:
        short.insert(0, prefix)
    if short:
        d["partial"] = ("compared the stored prefix only: " + "; ".join(short)
                        + ". A run under readback_storage \"full\" keeps "
                        "whole-buffer digests, which run {same_as} compares; a larger "
                        "readback_elements stores more")
    return d


def _run_buffer_count(path: str, dataset: str):
    if _dispatch_ext(path) == "pt":
        return None
    try:
        with _open_h5(path) as f:
            if f.attrs.get("convention") != "kscope-run@2":
                return None
            v = find_h5_dataset(f, dataset).attrs.get("count")
        return int(v) if v is not None else None
    except Exception:
        return None


# A whole-buffer tolerance check needs no readback because the worker judges every element.
# A KernelScope MCP agent has no KernelBox tool to send items itself.
# A packed output has no whole-buffer digest or GPU compare, so only what is read back counts.
WHOLE_BUFFER_TOLERANCE = (
    "Within a tolerance over the whole buffer: run {name, function, compare: true} (input_checks "
    "adds input sets) judges every element against the original or a pinned ref, "
    "except a packed output, which is judged only as far as it is read back, so read it back "
    "whole with readback_elements {outputs: \"100%\"} ({inputs: \"100%\"} for an input)")
_MISMATCH_TODO = (
    "To compare more of a run buffer, run again with readback_elements "
    "{outputs: \"<n>\"} (past the budget it is cut to fit). Whole "
    "buffers: run {same_as} judges bit-identity by digest. " + WHOLE_BUFFER_TOLERANCE)


def _common_prefix(a, b, side_a, side_b):
    """Two prefixes of one buffer size compare over the shorter -> ``(a, b, words)``; a
    different buffer size refuses (never trimmed)."""
    ca, cb = _run_buffer_count(*side_a), _run_buffer_count(*side_b)
    fa, fb = a.reshape(-1), b.reshape(-1)
    if (ca is not None and ca == cb and fa.size <= ca and fb.size <= cb
            and fa.size and fb.size and fa.size != fb.size):
        n = min(fa.size, fb.size)
        words = (f"the two stores differ in length (a {int(fa.size):,}, b "
                 f"{int(fb.size):,} of one {ca:,}-element buffer), so the "
                 f"first {n:,} elements were compared")
        return fa[:n], fb[:n], words
    said = "; ".join(
        f"{w} holds {int(x.size):,}" + (f" of its buffer's {c:,} elements"
                                        if c is not None else " elements")
        for w, x, c in (("a", fa, ca), ("b", fb, cb)))
    raise Refused(f"shape mismatch: a is {list(a.shape)}, b is "
                  f"{list(b.shape)} ({said}). " + _MISMATCH_TODO)


def _buffer_count(path: str, dataset: str):
    """A run dataset's ``count`` attr, or None; advisory."""
    if _dispatch_ext(path) == "pt":
        return None
    try:
        with _open_h5(path) as f:
            v = find_h5_dataset(f, dataset).attrs.get("count")
        return int(v) if v is not None else None
    except Exception:
        return None


def _as_2d(arr):
    """Fold for block pooling: rank>=2 keeps dim 0 as rows; rank<=1 wraps to near-square
    with NaN padding, so padded cells pool to empty, not zero."""
    import numpy as np
    if arr.ndim >= 2:
        return arr.reshape(arr.shape[0], -1)
    flat = arr.reshape(-1)
    n = int(flat.size)
    if n == 0:
        return flat.reshape(0, 1)
    w = int(math.ceil(math.sqrt(n)))
    r = (n + w - 1) // w
    pad = np.full(r * w, np.nan)
    pad[:n] = flat.astype(np.float64, copy=False)
    return pad.reshape(r, w)


def _block_pool_max(M, rmax: int, cmax: int):
    """NaN-aware block-max pool to at most (rmax, cmax) -> (pooled, block_rows, block_cols)."""
    import numpy as np
    import warnings
    R, C = int(M.shape[0]), int(M.shape[1])
    br = max(1, -(-R // rmax))
    bc = max(1, -(-C // cmax))
    Rp, Cp = -(-R // br) * br, -(-C // bc) * bc
    P = np.full((Rp, Cp), np.nan)
    P[:R, :C] = M
    B = P.reshape(Rp // br, br, Cp // bc, bc)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        pooled = np.nanmax(B, axis=(1, 3))
    return pooled, br, bc


def accuracy_detail(path_a: str, dataset_a: str, path_b=None, dataset_b=None,
                    path_x=None, dataset_x=None, *, max_points: int = 2000,
                    heat_rows: int = 96, heat_cols: int = 160,
                    shape=None) -> dict:
    """Error visualisation for reference A vs candidate B (err = B - A): a downsampled
    signed-error scatter keeping the worst offenders, and a block-max |error| heatmap with a
    special-mismatch mask, without shipping whole arrays to the browser."""
    import numpy as np
    if path_b is None and (dataset_b is None or dataset_b == dataset_a):
        raise Refused("with 'path_b' omitted, 'dataset_b' must name a "
                      "DIFFERENT sibling dataset in 'path_a'")
    max_points = max(16, min(int(max_points), 8192))
    heat_rows = max(8, min(int(heat_rows), 256))
    heat_cols = max(8, min(int(heat_cols), 512))
    pb = path_b if path_b is not None else path_a
    db = dataset_b if dataset_b is not None else dataset_a
    a, ia = load_array(path_a, dataset_a)
    b, ib = load_array(pb, db)
    if tuple(a.shape) != tuple(b.shape):
        # the error map needs both whole (h5_diff compares a common prefix)
        raise Refused(f"shape mismatch: a is {list(a.shape)}, "
                      f"b is {list(b.shape)}. h5_diff compares two short "
                      "stores of one run buffer over their common prefix. "
                      + _MISMATCH_TODO)
    if shape is not None:
        shape = tuple(check_shape2(shape, int(a.size)))
    else:
        shape = tuple(int(s) for s in a.shape) or (int(a.size),)
    fa, fb = a.reshape(-1), b.reshape(-1)
    a64 = fa.astype(np.float64)
    b64 = fb.astype(np.float64)
    n = int(a64.size)
    # integers past 2**53 differ exactly, as in diff_arrays
    ex = _exact_err(fa, fb)
    err = b64 - a64 if ex is None else ex[1]
    both_fin = np.isfinite(a64) & np.isfinite(b64)
    # Matching specials (NaN/NaN, same-signed Inf) agree, so |err| is 0; a mismatch shows in
    # the heat mask, never as a magnitude.
    special_mismatch = ((np.isnan(a64) ^ np.isnan(b64))
                       | (np.isposinf(a64) != np.isposinf(b64))
                       | (np.isneginf(a64) != np.isneginf(b64)))
    aerr = np.where(both_fin, np.abs(err),
                    np.where(special_mismatch, np.nan, 0.0))

    x_kind, xs, px = "index", None, None
    if path_x is not None or dataset_x is not None:
        if dataset_x is None:
            raise Refused("'dataset_x' is required when 'path_x' is given")
        px = path_x if path_x is not None else path_a
        x_arr, _ix = load_array(px, dataset_x)
        if int(x_arr.size) != n:
            raise Refused(f"x dataset has {int(x_arr.size)} elements; "
                          f"a/b have {n}")
        xs = x_arr.reshape(-1).astype(np.float64)
        x_kind = "input"
    fin_idx = np.flatnonzero(both_fin)
    keep = np.zeros(0, dtype=np.int64)
    worst_keep = int(min(64, fin_idx.size, max_points))
    if fin_idx.size:
        order = np.argsort(-np.abs(err[fin_idx]), kind="stable")
        worst = fin_idx[order[:worst_keep]]
        rest_budget = max(0, max_points - worst_keep)
        if fin_idx.size <= max_points:
            sampled = fin_idx                 # small enough: keep everything
        elif rest_budget:
            stride = max(1, int(fin_idx.size) // rest_budget)
            sampled = fin_idx[::stride][:rest_budget]
        else:
            sampled = fin_idx[:0]             # budget spent on the worst set
        keep = np.union1d(worst, sampled)
    pts_x = xs[keep] if xs is not None else keep.astype(np.float64)
    scatter = {"kind": x_kind, "n": n, "shown": int(keep.size),
               "worst_kept": worst_keep,
               "x": [_round9(float(v)) for v in pts_x],
               "err": [_round9(float(v)) for v in err[keep]]}

    M = _as_2d(aerr.reshape(shape))
    S = _as_2d(special_mismatch.astype(np.float64).reshape(shape))
    if M.size == 0:
        heat = {"rows": 0, "cols": 0, "block": [1, 1], "grid": [0, 0],
                "vmax": None, "values": [], "special": []}
    else:
        pooled, br, bc = _block_pool_max(M, heat_rows, heat_cols)
        spool, _sbr, _sbc = _block_pool_max(S, heat_rows, heat_cols)
        smask = np.nan_to_num(spool, nan=0.0) > 0
        fin_pool = pooled[np.isfinite(pooled)]
        vmax = float(fin_pool.max()) if fin_pool.size else None

        def _cell(v):
            return _round9(float(v)) if np.isfinite(v) else None
        heat = {"rows": int(pooled.shape[0]), "cols": int(pooled.shape[1]),
                "block": [int(br), int(bc)],
                "grid": [int(M.shape[0]), int(M.shape[1])],
                "vmax": vmax,
                "values": [[_cell(v) for v in row] for row in pooled],
                "special": [[bool(x) for x in row] for row in smask]}

    out = {"n": n, "shape": list(shape), "scatter": scatter, "heat": heat,
           "special_mismatch": int(special_mismatch.sum()),
           "a": {"path": path_a, "dataset": dataset_a, "dtype": ia["dtype"]},
           "b": {"path": pb, "dataset": db, "dtype": ib["dtype"]}}
    # A run buffer stored short of its kernel buffer says so, as diff_datasets does: an error
    # map of a 10-element glimpse is not the buffer's.
    short = []
    for side, path, ds in (("a", path_a, dataset_a), ("b", pb, db)):
        buffer_n = _buffer_count(path, ds)
        if buffer_n is not None and buffer_n > n:
            out[side]["buffer_count"] = buffer_n
            short.append(f"{side} ({ds}) holds {n:,} of its buffer's {buffer_n:,} elements")
    if short:
        out["partial"] = ("measured the stored prefix only: " + "; ".join(short)
                          + ". A larger readback_elements stores more")
    if xs is not None:
        out["x"] = {"path": px, "dataset": dataset_x}
    return _finalize(out)


_DECODE_DTYPES = {
    "float16": "<f2", "float32": "<f4", "float64": "<f8",
    "int8": "i1", "int16": "<i2", "int32": "<i4", "int64": "<i8",
    "uint8": "u1", "uint16": "<u2", "uint32": "<u4", "uint64": "<u8",
    "bool": "|b1",
}


def decode_actual(spec, i: int):
    """One posted actual {data_b64, encoding: b64|zlib+b64, dtype, shape} -> (array, dtype);
    bf16 payloads are raw little-endian bytes widened to f32."""
    import numpy as np
    where = f"actuals[{i}]"
    if not isinstance(spec, dict):
        raise Refused(f"{where} must be an object")
    enc = spec.get("encoding", "b64")
    if enc not in ("b64", "zlib+b64"):
        raise Refused(f"{where}.encoding must be 'b64' or 'zlib+b64'")
    dtype = _norm_dtype(spec.get("dtype", ""))
    shape = spec.get("shape")
    if (not isinstance(shape, list) or len(shape) > 8
            or not all(isinstance(s, int) and not isinstance(s, bool)
                       and s >= 0 for s in shape)):
        raise Refused(f"{where}.shape must be a list of <=8 non-negative "
                      "integers")
    numel = 1
    for s in shape:
        numel *= s
    if dtype == "bfloat16":
        itemsize, np_dtype = 2, None
    elif dtype in _DECODE_DTYPES:
        np_dtype = np.dtype(_DECODE_DTYPES[dtype])
        itemsize = np_dtype.itemsize
    else:
        raise Refused(f"{where}.dtype {spec.get('dtype')!r} is not supported "
                      f"(known: bfloat16, {sorted(_DECODE_DTYPES)})")
    want = numel * itemsize
    cap = _file_cap()
    if want > cap:
        raise Refused(f"{where} declares {want} bytes; the cap is {cap} "
                      f"(set {_FILE_CAP_ENV} to raise it)")
    data = spec.get("data_b64")
    if not isinstance(data, str):
        raise Refused(f"{where}.data_b64 must be a base64 string")
    try:
        raw = base64.b64decode(data, validate=True)
    except Exception as e:
        raise Refused(f"{where}.data_b64 is not valid base64 "
                      f"({type(e).__name__}: {e})")
    if enc == "zlib+b64":
        d = zlib.decompressobj()
        try:
            raw = d.decompress(raw, want + 1)
        except zlib.error as e:
            raise Refused(f"{where} zlib payload is corrupt ({e})")
        if len(raw) != want or not d.eof or d.unconsumed_tail:
            raise Refused(f"{where} decompressed to {len(raw)}+ bytes; "
                          f"dtype*shape declares {want}")
    elif len(raw) != want:
        raise Refused(f"{where} carries {len(raw)} bytes; dtype*shape "
                      f"declares {want}")
    if dtype == "bfloat16":
        u16 = np.frombuffer(raw, dtype="<u2")
        arr = (u16.astype(np.uint32) << 16).view(np.float32)
    else:
        arr = np.frombuffer(raw, dtype=np_dtype)
    return arr.reshape(shape), dtype


def load_case_expected(dirpath: str, case_file: str):
    """One suite case's expected outputs in load_test order -> [{key, index, label, array, dtype}]."""
    path = _child_path(dirpath, case_file)
    cap = _file_cap()
    total = 0

    def _acc(nbytes, key):
        nonlocal total
        if nbytes > cap:
            raise Refused(f"expected dataset {key!r} is {nbytes} bytes; "
                          f"the per-dataset cap is {cap}")
        total += nbytes
        # many compressed expected datasets can each pass the per-dataset cap and still OOM
        if total > cap:
            raise Refused(f"case expected outputs total {total} bytes, "
                          f"exceeding the aggregate cap {cap}")

    if _dispatch_ext(path) == "pt":
        tensors, _attrs = _pt_load(path)
        pairs = []
        for key in sorted(tensors):
            if _expected_parse(key)[0] == "expected":
                arr, _storage = _t_to_np(tensors[key])
                _acc(int(arr.nbytes), key)
                pairs.append((key, arr, _norm_dtype(tensors[key].dtype)))
    else:
        with _open_h5(path) as f:
            pairs = []
            for key, ds in _walk_h5_datasets(f):
                if _expected_parse(key)[0] != "expected":
                    continue
                h = held(ds)
                _acc(h.size * h.itemsize, key)
                pairs.append((key, h.numbers("A case compare"), h.dtype))
    keys = [k for k, _a, _d in pairs]
    n_exp = _expected_count(keys)                # validates the key set
    out = []
    if n_exp == 1 and len(pairs) == 1:
        key, arr, dt = pairs[0]
        idx, label = _expected_parse(key)[1:]
        out.append({"key": key, "index": 0 if idx is None else idx,
                    "label": label, "array": arr, "dtype": dt})
    else:
        by_idx = {_expected_parse(k)[1]: (k, a, d) for k, a, d in pairs}
        for idx in sorted(by_idx):
            key, arr, dt = by_idx[idx]
            out.append({"key": key, "index": idx,
                        "label": _expected_parse(key)[2],
                        "array": arr, "dtype": dt})
    return out


def case_compare(dirpath: str, case_file: str, actuals,
                 atol: float = 1e-5, rtol: float = 1e-5,
                 worst_k: int = 16) -> dict:
    """Posted actuals vs one suite case's expected outputs, one diff report per output."""
    exp = load_case_expected(dirpath, case_file)
    if len(actuals) != len(exp):
        raise Refused(f"case {case_file!r} has {len(exp)} expected "
                      f"output(s); {len(actuals)} actual(s) posted")
    outputs = []
    for i, (e, spec) in enumerate(zip(exp, actuals)):
        arr, adt = decode_actual(spec, i)
        try:
            d = diff_arrays(arr, e["array"], dtype_a=adt, dtype_b=e["dtype"],
                            atol=atol, rtol=rtol, worst_k=worst_k)
        except Refused as err:
            raise Refused(f"output {i} ({e['key']}): {err}")
        entry = {"index": e["index"], "expected_key": e["key"]}
        if e.get("label"):
            entry["label"] = e["label"]
        entry.update(d)
        outputs.append(entry)
    return {"case": case_file, "n_expected": len(exp),
            "all_allclose": all(o["allclose"] for o in outputs),
            "outputs": outputs}
