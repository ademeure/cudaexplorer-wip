"""Read a torchgraph op dump: tensors, their decode, and the op records.

``open(path)`` detects the format and returns a ``Dump``:

* ``torchgraph-opdump@2``: ``/_meta`` carries ``format`` and a ``records``
  dataset (gzip UTF-8 JSON, ``{"sections": {label: [group, ...]}}``).
* ``torchgraph-opdump@1``: ``/_meta`` and ``/tensors`` but no ``format``;
  the records are rebuilt from the ``replay_script`` attributes by
  ``tg_opdump.v1``.

Anything else raises ``UnknownFormat``. numpy and h5py only: ``torch`` is
imported by ``to_torch`` alone, when it is called.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping

import numpy as np

from tg_opdump import format as fmt

__all__ = ["UnknownFormat", "Op", "Group", "TensorInfo", "Dump", "open",
           "to_torch", "records_from_json", "records_to_json"]


class UnknownFormat(ValueError):
    """The file is not a torchgraph op dump this reader knows."""


# -- records -------------------------------------------------------------------

@dataclass(frozen=True)
class Op:
    """One replayable op: ``outputs[0] = call(*args, **kwargs)``.

    ``args``/``kwargs`` hold tagged JSON values:
    ``{"ref": name}`` is another tensor, the other tags are literals.
    ``key`` is the op's browse subgroup name in the H5 tree (``None`` for an
    op the tree hides, e.g. a view under ``hide_views``); ``target``,
    ``source_*``, ``module_*`` and ``links`` describe that subgroup."""
    name: str
    call: str
    args: tuple = ()
    kwargs: Mapping[str, Any] = field(default_factory=dict)
    outputs: tuple = ()
    key: str | None = None
    target: str = ""
    source_file: str = ""
    source_line: int = 0
    source_code: str = ""
    module_path: str = ""
    module_type: str = ""
    links: Mapping[str, str] = field(default_factory=dict)

    def refs(self) -> list[str]:
        """Every tensor reference, in argument order (repeats kept)."""
        out: list[str] = []
        _walk_refs(list(self.args) + list(self.kwargs.values()), out)
        return out


def _walk_refs(v, out: list[str]) -> None:
    if isinstance(v, dict):
        if "ref" in v:
            out.append(v["ref"])
        elif "tuple" in v:
            _walk_refs(v["tuple"], out)
    elif isinstance(v, (list, tuple)):
        for x in v:
            _walk_refs(x, out)


@dataclass(frozen=True)
class Group:
    """One op group of a section. ``section``/``strategy``/``index`` are
    filled in by ``Dump.groups()`` (a record by itself only has its label).
    ``links`` maps the group's H5 browse link names to /tensors keys."""
    name: str
    ops: tuple = ()
    module_path: str = ""
    module_type: str = ""
    source_file: str = ""
    source_line: int = 0
    source_code: str = ""
    node_names: tuple = ()
    all_node_names: tuple = ()
    kernel_code: str = ""
    kernel_type: str = ""
    links: Mapping[str, str] = field(default_factory=dict)
    label: str = ""
    section: str = ""
    strategy: str = ""
    index: int = 0

    @property
    def inputs(self) -> list[str]:
        """Names the group reads but does not produce, first use first."""
        produced: set[str] = set()
        seen: dict[str, None] = {}
        for op in self.ops:
            for r in op.refs():
                if r not in produced:
                    seen.setdefault(r)
            produced.update(op.outputs)
        return list(seen)

    @property
    def outputs(self) -> list[str]:
        """Names the group produces, in op order."""
        return [o for op in self.ops for o in op.outputs]

    @property
    def replayable(self) -> bool:
        return bool(self.ops) and all(op.call for op in self.ops)


_OP_FIELDS = ("name", "call", "args", "kwargs", "outputs", "key", "target",
              "source_file", "source_line", "source_code", "module_path",
              "module_type", "links")
_GROUP_FIELDS = ("name", "module_path", "module_type", "source_file",
                 "source_line", "source_code", "node_names", "all_node_names",
                 "kernel_code", "kernel_type", "links", "ops")


def _op_to_json(op: Op) -> dict:
    d = {k: getattr(op, k) for k in _OP_FIELDS}
    d["args"] = list(op.args)
    d["kwargs"] = dict(op.kwargs)
    d["outputs"] = list(op.outputs)
    d["links"] = dict(op.links)
    return d


def records_to_json(records: Mapping[str, list[Group]]) -> dict:
    """``{label: [Group]}`` -> the JSON object stored in ``_meta/records``."""
    out = {}
    for label, groups in records.items():
        rows = []
        for g in groups:
            d = {k: getattr(g, k) for k in _GROUP_FIELDS}
            d["node_names"] = list(g.node_names)
            d["all_node_names"] = list(g.all_node_names)
            d["links"] = dict(g.links)
            d["ops"] = [_op_to_json(op) for op in g.ops]
            rows.append(d)
        out[label] = rows
    return {"sections": out}


def records_from_json(obj: Mapping[str, Any]) -> dict[str, list[Group]]:
    """The inverse of ``records_to_json``."""
    out: dict[str, list[Group]] = {}
    for label, rows in obj["sections"].items():
        groups = []
        for d in rows:
            ops = tuple(Op(**{**{k: o[k] for k in _OP_FIELDS if k in o},
                              "args": tuple(o.get("args", ())),
                              "outputs": tuple(o.get("outputs", ()))})
                        for o in d.get("ops", ()))
            kw = {k: d[k] for k in _GROUP_FIELDS if k in d and k != "ops"}
            kw["node_names"] = tuple(kw.get("node_names", ()))
            kw["all_node_names"] = tuple(kw.get("all_node_names", ()))
            groups.append(Group(ops=ops, label=label, **kw))
        out[label] = groups
    return out


# -- tensors -----------------------------------------------------------------------

@dataclass(frozen=True)
class TensorInfo:
    """What one /tensors dataset holds (``dtype`` is the true dtype)."""
    key: str
    shape: tuple
    dtype: str
    storage_dtype: str
    encoding: str
    strides: tuple | None
    is_contiguous: bool | None
    original_name: str
    stats: Mapping[str, Any]
    attrs: Mapping[str, Any]

    @property
    def numel(self) -> int:
        n = 1
        for s in self.shape:
            n *= int(s)
        return n


def _attr_value(v):
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    if isinstance(v, np.ndarray):
        return [_attr_value(x) for x in v.tolist()]
    if isinstance(v, np.generic):
        return v.item()
    return v


def _info(key: str, ds) -> TensorInfo:
    attrs = {k: _attr_value(ds.attrs[k]) for k in ds.attrs}
    strides = attrs.get("strides")
    contig = attrs.get("is_contiguous")
    return TensorInfo(
        key=key, shape=tuple(int(s) for s in ds.shape),
        dtype=fmt.true_dtype(attrs, ds.dtype),
        storage_dtype=str(ds.dtype), encoding=fmt.encoding(attrs),
        strides=tuple(int(s) for s in strides) if strides is not None else None,
        is_contiguous=bool(contig) if contig is not None else None,
        original_name=str(attrs.get("original_name", key)),
        stats={k[5:]: v for k, v in attrs.items() if k.startswith("stat_")},
        attrs=attrs)


def to_torch(stored, info, device=None, *, strides=None):
    """A stored array -> the bit-exact torch tensor it encodes.

    ``info`` is a ``TensorInfo`` or the dataset's attrs. bf16 comes back
    through ``.to`` (the stored values are exact), raw bytes (fp8, int8,
    bool, ...) through ``.view``. ``strides`` (e.g. ``info.strides``)
    rebuilds a captured non-contiguous layout; the default is contiguous."""
    import torch

    attrs = info.attrs if isinstance(info, TensorInfo) else info
    arr = np.asarray(stored)
    enc = fmt.encoding(attrs)
    true = fmt.true_dtype(attrs, arr.dtype)
    if not arr.flags.c_contiguous:      # (np.ascontiguousarray would make
        arr = arr.copy(order="C")       # a 0-d array 1-d)
    t = torch.from_numpy(arr)
    tdt = getattr(torch, true, None)
    if not isinstance(tdt, torch.dtype):
        raise fmt.UnknownEncoding(f"torch has no dtype {true!r}")
    if enc.startswith("raw_u8_"):
        if t.dtype != torch.uint8 or tdt.itemsize != 1:
            raise fmt.UnknownEncoding(
                f"{enc}: raw bytes of {true} need uint8 storage")
        t = t.view(tdt)
    elif t.dtype != tdt:
        t = t.to(tdt)
    if strides is not None and tuple(strides) != tuple(t.stride()):
        t = _restride(t, tuple(int(s) for s in strides))
    if device is not None:
        t = t.to(device)
    return t


def _restride(t, strides):
    """Logical values -> the same values in a tensor with ``strides``.
    Zero strides (broadcasts) are rebuilt with expand; any other overlap
    is refused."""
    import torch

    shape = tuple(t.shape)
    if len(strides) != t.ndim or any(s < 0 for s in strides):
        raise ValueError(f"cannot restore strides {strides} for shape {shape}")
    span = 1
    for s, n in sorted(zip(strides, shape)):
        if n <= 1 or s == 0:
            continue
        if s < span:
            raise ValueError(f"strides {strides} overlap for shape {shape}")
        span += (n - 1) * s
    zero = [d for d, s in enumerate(strides) if s == 0 and shape[d] > 1]
    base = t
    for d in zero:
        base = base.narrow(d, 0, 1)
    out = torch.empty_strided(tuple(base.shape), strides, dtype=t.dtype)
    out.copy_(base)
    return out.expand(shape) if zero else out


# -- the dump ------------------------------------------------------------------------

class Dump:
    """An open op dump. Use as a context manager, or call ``close()``."""

    def __init__(self, path: str, f, version: int):
        self.path = path
        self._f = f
        self.version = version
        self.format = fmt.FORMAT if version == 2 else fmt.FORMAT_V1
        self._records: dict[str, list[Group]] | None = None
        self._keys: list[str] | None = None
        self._infos: dict[str, TensorInfo] = {}

    def __enter__(self) -> "Dump":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if self._f is not None:
            self._f.close()
            self._f = None

    @property
    def h5(self):
        """The open h5py.File (for tools that browse the tree)."""
        if self._f is None:
            raise ValueError(f"{self.path}: dump is closed")
        return self._f

    # -- metadata --
    @property
    def meta(self) -> dict[str, Any]:
        """``/_meta`` attributes; JSON-valued ones decoded."""
        a = self.h5["_meta"].attrs
        out = {k: _attr_value(a[k]) for k in a}
        for k in ("primal_map", "graph_codes", "tensor_namespace_prefixes",
                  "collided_names"):
            if isinstance(out.get(k), str):
                out[k] = json.loads(out[k])
        return out

    @property
    def sections(self) -> list[str]:
        """Section labels (``"forward/line"``, ``"groups"``, ...)."""
        a = self.h5["_meta"].attrs
        if "sections" in a:
            labels = [fmt.attr_str(s) for s in a["sections"]]
            if labels:
                return labels
        skip = {"tensors", "scripts", "_meta"}
        return [k for k in self.h5.keys() if k not in skip]

    @property
    def namespace_prefixes(self) -> dict[str, str]:
        """``{"forward": "fw__", ...}`` for a namespaced fw+bw dump, else {}."""
        return self.meta.get("tensor_namespace_prefixes") or {}

    @property
    def collided_names(self) -> set[str]:
        return set(self.meta.get("collided_names") or ())

    # -- records --
    @property
    def records(self) -> dict[str, list[Group]]:
        """``{label: [Group]}``, in the writer's group order."""
        if self._records is None:
            if self.version == 2:
                raw = bytes(np.asarray(self.h5["_meta/records"][()]).tobytes())
                records = records_from_json(json.loads(raw.decode()))
                missing = [label for label in self.sections if label not in records]
                where = "_meta/records"
            else:
                from tg_opdump import v1
                missing = [label for label in self.sections if label not in self.h5]
                records = None if missing else v1.records(self.h5, self.sections)
                where = "the file"
            # every writer stores each section it lists, empty or not: a
            # listed section that is absent is a truncated or edited dump,
            # never an empty one
            if missing:
                raise UnknownFormat(f"{self.path}: _meta.sections lists {missing}, "
                                    f"which {where} does not hold")
            self._records = records
        return self._records

    def groups(self, section: str | None = None,
               strategy: str = "line") -> list[Group]:
        """The groups of every section label matching (section, strategy),
        with ``section``/``strategy``/``index`` filled in. A single-graph
        label (``"line"``, ``"groups"``) has no kind of its own, so it takes
        ``section`` (or the label) as its kind."""
        from dataclasses import replace

        out = []
        for label in self.sections:
            if "/" in label:
                kind, strat = label.split("/", 1)
                if (section and kind != section) or strat != strategy:
                    continue
            else:
                if label != strategy and label != "groups":
                    continue
                kind = section or label
            for i, g in enumerate(self.records.get(label, ())):
                out.append(replace(g, section=kind, strategy=strategy,
                                   index=i))
        return out

    # -- tensors --
    @property
    def tensor_keys(self) -> list[str]:
        if self._keys is None:
            t = self.h5.get("tensors")
            self._keys = list(t.keys()) if t is not None else []
        return self._keys

    def info(self, key: str) -> TensorInfo:
        i = self._infos.get(key)
        if i is None:
            i = self._infos[key] = _info(key, self.h5["tensors"][key])
        return i

    def stored(self, key: str) -> np.ndarray:
        """The dataset's stored array, undecoded."""
        return np.asarray(self.h5["tensors"][key][()])

    def array(self, key: str, decoded: bool = True) -> np.ndarray:
        """The tensor's values (``format.decode``), or its stored array."""
        raw = self.stored(key)
        return fmt.decode(raw, self.info(key).attrs)[0] if decoded else raw

    def tensor(self, key: str, device=None, *, strides: bool = False):
        """The bit-exact torch tensor (imports torch)."""
        info = self.info(key)
        return to_torch(self.stored(key), info, device,
                        strides=info.strides if strides else None)

    def iter_tensors(self) -> Iterator[tuple[str, TensorInfo]]:
        for k in self.tensor_keys:
            yield k, self.info(k)


def _soft_hdf5plugin() -> None:
    # A non-portable dump compresses with Blosc2; importing hdf5plugin
    # registers that filter. Absent plugin: plain-gzip dumps still read.
    try:
        import hdf5plugin  # noqa: F401
    except ImportError:
        pass


def detect(f) -> int:
    """2 for torchgraph-opdump@2, 1 for a v1 dump, else UnknownFormat."""
    meta = f.get("_meta")
    if meta is not None:
        tag = fmt.attr_str(meta.attrs.get("format", ""))
        if tag == fmt.FORMAT:
            # the writer always stores both, even for a dump with no tensors
            for need, have in (("/tensors", "tensors" in f),
                               ("_meta/records", "records" in meta)):
                if not have:
                    raise UnknownFormat(f"tagged {fmt.FORMAT} but has no {need}: "
                                        "a truncated or edited dump")
            return 2
        if tag:
            raise UnknownFormat(f"_meta.format={tag!r} (this reader knows "
                                f"{fmt.FORMAT} and {fmt.FORMAT_V1})")
        if "tensors" in f:
            return 1
    raise UnknownFormat("not a torchgraph op dump (no _meta.format, and no "
                        "_meta + tensors groups)")


def open(path: str) -> Dump:  # noqa: A001 - the package's entry point
    """Open an op dump for reading (``UnknownFormat`` if it is not one)."""
    import h5py

    _soft_hdf5plugin()
    f = h5py.File(str(path), "r")
    try:
        version = detect(f)
    except BaseException:
        f.close()
        raise
    return Dump(str(path), f, version)


def write_records(meta_grp, records: Mapping[str, list[Group]]) -> None:
    """Store ``records`` as ``_meta/records`` (writer helper)."""
    blob = json.dumps(records_to_json(records), separators=(",", ":"),
                      allow_nan=False).encode("utf-8")
    arr = np.frombuffer(blob, dtype=np.uint8)
    meta_grp.create_dataset("records", data=arr, compression="gzip",
                            compression_opts=4, chunks=(max(1, min(
                                arr.size, 1 << 20)),))
    meta_grp.attrs["format"] = fmt.FORMAT

