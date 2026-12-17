"""op_dump's writers: tensors to numpy, HDF5 (hard-linked browse trees plus the op records) and .pt."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import stat
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

import tg_opdump.format as _opdump_format
from tg_opdump import read as _opdump_read, v1 as _opdump_v1
from torch_graph._utils import materialize_tensor as _materialize_tensor, short_name as _short_name

if TYPE_CHECKING:
    from torch_graph.op_dump import OpGroup

logger = logging.getLogger("torch_graph.op_dump")


_DTYPE_SHORT = {
    "torch.float32": "fp32", "torch.float16": "fp16", "torch.bfloat16": "bf16",
    "torch.float64": "fp64", "torch.int64": "i64", "torch.int32": "i32",
    "torch.int16": "i16", "torch.int8": "i8", "torch.uint8": "u8",
    "torch.bool": "bool",
    "torch.complex64": "c64", "torch.complex128": "c128",
    "torch.float8_e4m3fn": "fp8e4m3", "torch.float8_e5m2": "fp8e5m2",
    "torch.float8_e4m3fnuz": "fp8e4m3fnuz", "torch.float8_e5m2fnuz": "fp8e5m2fnuz",
    "torch.uint16": "u16", "torch.uint32": "u32", "torch.uint64": "u64",
}


def _short_dtype(dtype_str: str) -> str:
    return _DTYPE_SHORT.get(dtype_str, dtype_str.replace("torch.", ""))


def _sanitize_h5_name(name: str) -> str:
    return name.replace("/", "|").replace("\x00", "")


# float16 excluded: stored as f32 with blosc compression for viewer compatibility
_NUMPY_NATIVE = {
    torch.float32, torch.float64,
    torch.int8, torch.int16, torch.int32, torch.int64,
    torch.uint8, torch.bool,
    torch.complex64, torch.complex128,
}


def _torch_to_numpy(t: torch.Tensor) -> tuple:
    """(array, stored_as note): bf16 and fp16 are stored as fp32, whose zero low mantissa bits
    compress well."""
    # TORCH_GRAPH_DUMP_FP16_SAFE: "1" stores bf16 as f16 when lossless (normal range); "aggressive"
    # also f32 and subnormal bf16, lossy and marked float16_lossy_from_* (|x| >= 60000 keeps f32;
    # h5wasm cannot render f16); "f32round" rounds f32 to bf16 precision but stores f32.
    mode = os.environ.get("TORCH_GRAPH_DUMP_FP16_SAFE", "")
    if t.dtype in _NUMPY_NATIVE:
        if mode == "f32round" and t.dtype == torch.float32 and t.numel():
            rounded = t.to(torch.bfloat16).to(torch.float32)
            return rounded.numpy(), "float32_rounded_bf16"
        if (mode == "aggressive" and t.dtype == torch.float32 and t.numel()
                and t.abs().amax().item() < 60000.0):
            return t.to(torch.float16).numpy(), "float16_lossy_from_float32"
        return t.numpy(), None
    if t.dtype == torch.bfloat16:
        if mode in ("1", "aggressive") and t.numel():
            tf = t.float()
            amax = tf.abs().amax().item()
            if amax < 60000.0:
                nz = tf.abs().masked_select(tf != 0)
                if nz.numel() == 0 or nz.amin().item() >= 6.2e-5:
                    return t.to(torch.float16).numpy(), "float16_from_bfloat16"
                if mode == "aggressive":
                    return t.to(torch.float16).numpy(), \
                        "float16_lossy_from_bfloat16"
        return t.float().numpy(), "float32_from_bfloat16"
    if t.dtype == torch.float16:
        return t.float().numpy(), "float32_from_float16"
    # Unsigned wider ints: numpy holds them natively (v1 wrote float32).
    if t.dtype in (torch.uint16, torch.uint32, torch.uint64):
        return t.numpy(), None
    # Any other 1-byte dtype (fp8, float4 packs, ...): its raw bytes, which
    # tg_opdump views back bit-exactly.
    dtype_name = str(t.dtype).replace("torch.", "")
    if t.element_size() == 1:
        return t.contiguous().view(torch.uint8).numpy(), \
            f"raw_uint8_from_{dtype_name}"
    raise TypeError(
        f"op dump: no torchgraph-opdump@2 encoding for dtype {t.dtype} "
        "(see torchgraph/docs/OPDUMP_FORMAT.md)")


def _set_tensor_attrs(ds, name: str, tensor_meta: dict[str, dict],
                      stats_dict: dict | None = None):
    info = tensor_meta.get(name, {})
    ds.attrs["original_name"] = info.get("original_name", name)
    _SCALAR_KEYS = ("dtype", "human_name", "alias", "source_file", "source_line",
                    "source_code", "module_path", "module_type", "target",
                    "category", "device")
    _LIST_KEYS = ("shape", "strides")
    for key in _SCALAR_KEYS:
        if key in info:
            ds.attrs[key] = info[key]
    for key in _LIST_KEYS:
        if key in info:
            # SymInts from dynamic shapes can't be stored in HDF5 — concretize
            ds.attrs[key] = [int(x) for x in info[key]]
    if "is_contiguous" in info:
        ds.attrs["is_contiguous"] = int(info["is_contiguous"])
    if stats_dict and name in stats_dict:
        for sk, sv in stats_dict[name].items():
            if isinstance(sv, bool):
                ds.attrs[f"stat_{sk}"] = int(sv)
            elif isinstance(sv, (int, float)):
                ds.attrs[f"stat_{sk}"] = sv


def _link_tensors(parent, names: list[str], prefix: str,
                  tensor_meta: dict[str, dict], f,
                  tensor_keys: dict[str, str] | None = None,
                  links: dict[str, str] | None = None):
    if not names:
        return

    tag = "input" if prefix == "input" else "output"

    for name in names:
        storage_name = tensor_keys.get(name, name) if tensor_keys else name
        info = tensor_meta.get(storage_name, tensor_meta.get(name, {}))
        shape = info.get("shape")
        dtype = info.get("dtype", "")
        alias = info.get("alias")
        display = alias if alias else _short_name(name)
        safe_src = f"tensors/{_sanitize_h5_name(_short_name(storage_name))}"
        if safe_src in f:
            parts = [tag]
            if dtype:
                parts.append(_short_dtype(dtype))
            if shape is not None:
                parts.append("x".join(str(d) for d in shape))
            key = _sanitize_h5_name("::".join(parts) + "___" + display)
            if key in parent:
                key = _sanitize_h5_name("::".join(parts) + "___" + display + "." + _short_name(name))
            parent[key] = f[safe_src]
            if links is not None:
                links[key] = safe_src[len("tensors/"):]


def _get_h5_compression(np_data=None, stored_as: str | None = None):
    """None for small arrays and native floats (they compress poorly); widened floats compress
    ~50%. TORCH_GRAPH_DUMP_PORTABLE=1 (or no hdf5plugin) uses native shuffle+gzip, which h5web's
    wasm reader can open."""
    if np_data is not None:
        if np_data.nbytes < 4096:
            return None
        # Floats widened from a narrower type have zeroed low bits that byte-shuffle compresses well;
        # float16_lossy_from_float32 does not.
        if np.issubdtype(np_data.dtype, np.floating):
            if stored_as is None or not (
                    stored_as.startswith(("float32_from_", "float16_from_"))
                    or stored_as in ("float16_lossy_from_bfloat16",
                                     "float32_rounded_bf16")):
                return None
    portable = os.environ.get("TORCH_GRAPH_DUMP_PORTABLE") == "1"
    if not portable:
        try:
            import hdf5plugin
            return dict(hdf5plugin.Blosc2(
                cname="lz4", clevel=5, filters=hdf5plugin.Blosc2.SHUFFLE))
        except ImportError:
            pass
    # native HDF5 byte-shuffle + deflate: no plugins needed anywhere
    return {"compression": "gzip", "compression_opts": 4, "shuffle": True}


def _op_key(op_idx: int, n_ops: int, name: str) -> str:
    n_digits = len(str(max(n_ops - 1, 0))) if n_ops else 1
    return _sanitize_h5_name(f"{op_idx:0{n_digits}d}_{name}")


def _group_record(group: OpGroup, links: dict | None = None,
                  op_links: dict | None = None):
    from dataclasses import replace

    browse = {op.name: (i, op) for i, op in enumerate(group.ops)}
    ops = []
    for rop in group.record_ops:
        hit = browse.get(rop.name)
        if hit is None:
            ops.append(rop)
            continue
        i, info = hit
        key = _op_key(i, len(group.ops), info.name)
        ops.append(replace(
            rop, key=key, target=info.target, source_file=info.source_file,
            source_line=int(info.source_line), source_code=info.source_code,
            module_path=info.module_path, module_type=info.module_type,
            links=dict(sorted((op_links or {}).get(key, {}).items()))))
    return _opdump_read.Group(
        name=_sanitize_h5_name(group.name), ops=tuple(ops),
        module_path=group.module_path, module_type=group.module_type,
        source_file=group.source_file, source_line=int(group.source_line),
        source_code=group.source_code,
        node_names=tuple(group.node_names),
        all_node_names=tuple(group.all_node_names),
        kernel_code=group.kernel_code, kernel_type=group.kernel_type,
        links=dict(sorted((links or {}).items())))


_MAX_BROWSE_ATTR_BYTES = 48 * 1024


def _browse_attr(obj, key: str, value) -> None:
    """Skip an attribute that would overflow the 64 KB HDF5 object header; the records dataset
    holds the same data."""
    size = (len(value.encode()) if isinstance(value, str)
            else sum(len(str(v)) + 8 for v in value))
    if size > _MAX_BROWSE_ATTR_BYTES:
        logger.info("op dump: %s/%s (%d bytes) left to the records dataset",
                    obj.name, key, size)
        return
    obj.attrs[key] = value


def _write_h5_groups_section(
    parent_grp, groups: list[OpGroup], tensor_meta: dict[str, dict], f,
    tensor_keys: dict[str, str] | None = None,
) -> list:
    records = []
    for group in groups:
        safe_gname = _sanitize_h5_name(group.name)
        g = parent_grp.create_group(safe_gname)

        g.attrs["module_path"] = group.module_path
        g.attrs["module_type"] = group.module_type
        g.attrs["source_file"] = group.source_file
        g.attrs["source_line"] = group.source_line
        g.attrs["source_code"] = group.source_code
        _browse_attr(g, "node_names", group.node_names)
        _browse_attr(g, "all_node_names", group.all_node_names)
        g.attrs["num_ops"] = len(group.ops)
        if group.replay_script:
            _browse_attr(g, "replay_script", group.replay_script)
        if group.kernel_code:
            g.attrs["kernel_code"] = group.kernel_code
        if group.kernel_type:
            g.attrs["kernel_type"] = group.kernel_type

        links: dict[str, str] = {}
        _link_tensors(g, group.external_inputs, "input", tensor_meta, f,
                      tensor_keys, links)
        _link_tensors(g, group.external_outputs, "output", tensor_meta, f,
                      tensor_keys, links)

        # Per-op breakdown (zero-padded numbers sort before input/output)
        op_links: dict[str, dict[str, str]] = {}
        for op_idx, op in enumerate(group.ops):
            safe_opname = _op_key(op_idx, len(group.ops), op.name)
            op_g = g.create_group(safe_opname)
            op_g.attrs["target"] = op.target
            op_g.attrs["name"] = op.name
            op_g.attrs["source_file"] = op.source_file
            op_g.attrs["source_line"] = op.source_line
            op_g.attrs["source_code"] = op.source_code
            op_g.attrs["module_path"] = op.module_path
            op_g.attrs["module_type"] = op.module_type
            if op.replay_script:
                op_g.attrs["replay_script"] = op.replay_script

            mine = op_links[safe_opname] = {}
            _link_tensors(op_g, op.input_names, "input", tensor_meta, f,
                          tensor_keys, mine)
            _link_tensors(op_g, op.output_names, "output", tensor_meta, f,
                          tensor_keys, mine)
        records.append(_group_record(group, links, op_links))
    return records


def _write_h5_multi(
    path: str,
    sections: dict[str, list[OpGroup]],
    tensors: dict[str, torch.Tensor],
    primal_map: dict[str, str],
    tensor_meta: dict[str, dict],
    stats: bool = False,
    graph_code: str = "",
    graph_codes: dict[str, str] | None = None,
    tensor_keys: dict[str, dict[str, str]] | None = None,
):
    import h5py
    import json

    from torch_graph.tensor_dump import compute_tensor_stats

    # Default libver: h5web's wasm reader rejects some libver="latest" layout messages.
    with h5py.File(path, "w") as f:
        meta_grp = f.create_group("_meta")
        if graph_code:
            meta_grp.attrs["graph_code"] = graph_code
        if graph_codes:
            meta_grp.attrs["graph_codes"] = json.dumps(graph_codes)
        meta_grp.attrs["primal_map"] = json.dumps(primal_map)
        # Versioned namespace metadata. A missing version means the legacy
        # flat-key schema; ``collided_names`` is for old lossy dumps only.
        namespaced = bool(tensor_keys)
        if namespaced:
            meta_grp.attrs["tensor_namespace_version"] = 1
            meta_grp.attrs["tensor_namespace_prefixes"] = json.dumps(
                {"forward": "fw__", "backward": "bw__"})
        meta_grp.attrs["collided_names"] = json.dumps([])
        meta_grp.attrs["sections"] = list(sections.keys())
        total = sum(len(v) for v in sections.values())
        meta_grp.attrs["num_groups"] = total

        tensors_grp = f.create_group("tensors")
        stats_dict = compute_tensor_stats(tensors) if stats else {}

        for tname, t in tensors.items():
            short = _short_name(tname)
            safe_name = _sanitize_h5_name(short)
            try:
                data = t.detach().cpu()
            except RuntimeError:
                data = _materialize_tensor(t).cpu()

            original_dtype = str(data.dtype)
            np_data, stored_as = _torch_to_numpy(data)
            comp = _get_h5_compression(np_data, stored_as=stored_as)
            kwargs = {}
            if comp:
                kwargs.update(comp)
                kwargs["chunks"] = np_data.shape

            ds = tensors_grp.create_dataset(safe_name, data=np_data, **kwargs)

            _set_tensor_attrs(ds, tname, tensor_meta, stats_dict)
            ds.attrs["torch_dtype"] = original_dtype
            if stored_as:
                ds.attrs["stored_as"] = stored_as

        records = {}
        for label, groups in sections.items():
            section = f.require_group(label)
            kind = label.split("/", 1)[0]
            section_tensor_keys = (tensor_keys or {}).get(kind)
            records[label] = _write_h5_groups_section(
                section, groups, tensor_meta, f, section_tensor_keys)

        # The op records: one gzip JSON dataset + _meta.format (opdump@2)
        _opdump_read.write_records(meta_grp, records)


def _write_pt_multi(
    path: str,
    sections: dict[str, list[OpGroup]],
    tensors: dict[str, torch.Tensor],
    primal_map: dict[str, str],
    tensor_meta: dict[str, dict],
    stats: bool = False,
    graph_code: str = "",
    graph_codes: dict[str, str] | None = None,
):
    from torch_graph.tensor_dump import compute_tensor_stats

    canonical: dict[str, torch.Tensor] = {}
    name_map: dict[str, str] = {}  # short -> original
    for tname, t in tensors.items():
        short = _short_name(tname)
        name_map[short] = tensor_meta.get(tname, {}).get(
            "original_name", tname)
        try:
            canonical[short] = t.detach().cpu().clone()
        except RuntimeError:
            canonical[short] = _materialize_tensor(t).cpu()

    stats_dict = compute_tensor_stats(canonical) if stats else {}

    payload: dict[str, Any] = {
        "tensors": canonical,
        "name_map": name_map,
        "primal_map": primal_map,
        "tensor_meta": tensor_meta,
        "graph_code": graph_code,
        "sections": list(sections.keys()),
    }
    if graph_codes:
        payload["graph_codes"] = graph_codes

    payload["format"] = _opdump_format.FORMAT
    payload["records"] = _opdump_read.records_to_json(
        {label: [_group_record(g) for g in groups]
         for label, groups in sections.items()})

    if stats:
        payload["tensor_stats"] = stats_dict

    torch.save(payload, path)


_SCRIPT_PREAMBLE = ("import torch\nimport operator\n"
                    "import torch._functorch.aot_autograd  # prims ops\n\n")
# Every replay script starts with this, main's included, which marks the scripts this writer owns.
_SCRIPT_HEADER = _SCRIPT_PREAMBLE + "from math import inf, nan\noutputs = {}\n"


def _safe_script_filename(name: str, used: set[str]) -> str:
    """Build a bounded, cross-platform ``.py`` filename for an op group without collisions."""
    raw = str(name)
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._") or "op_group"
    max_stem = 120
    digest = hashlib.sha1(raw.encode("utf-8", errors="replace")).hexdigest()[:8]
    if len(cleaned) > max_stem:
        prefix = cleaned[:max_stem - 9].rstrip("._")
        cleaned = f"{prefix}_{digest}" if prefix else f"op_{digest}"
    candidate = f"{cleaned}.py"
    if candidate.casefold() in used:
        prefix = cleaned[:max_stem - 9].rstrip("._")
        base_stem = f"{prefix}_{digest}" if prefix else f"op_{digest}"
        candidate = f"{base_stem}.py"
        idx = 2
        while candidate.casefold() in used:
            suffix = f"_{digest}_{idx}"
            idx_prefix = cleaned[:max(0, max_stem - len(suffix))].rstrip("._")
            candidate = f"{idx_prefix}{suffix}.py" if idx_prefix else f"op{suffix}.py"
            idx += 1
    used.add(candidate.casefold())
    return candidate


def _remove_own_scripts(base: Path) -> None:
    """Remove the replay scripts an earlier run wrote into base or its section folders (two levels
    down at most), so a re-run leaves no stale or duplicate scripts. Unlike main's rmtree, files
    that do not start with _SCRIPT_HEADER (CRLF read as LF) stay, only regular files are opened,
    symlinks are neither followed nor removed, and a file that vanishes or cannot be read is skipped.
    A script of ours that cannot be removed stays, with a warning naming it."""
    header = _SCRIPT_HEADER.encode()
    for root, dirs, files in os.walk(base):
        if len(Path(root).relative_to(base).parts) >= 2:
            dirs[:] = []
        for name in files:
            path = os.path.join(root, name)
            if not name.endswith(".py"):
                continue
            try:
                if not stat.S_ISREG(os.lstat(path).st_mode):
                    continue
                with open(path, "rb") as f:
                    start = f.read(len(header) + header.count(b"\n"))
            except (FileNotFoundError, PermissionError):
                continue
            if not start.replace(b"\r\n", b"\n").startswith(header):
                continue
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
            except PermissionError as exc:
                logger.warning("op dump: could not remove the old replay script %s (%s), so it stays "
                               "beside the new ones", path, exc)


def _write_scripts_dir(
    scripts_dir: str, sections: dict[str, list[OpGroup]],
) -> int:
    base = Path(scripts_dir)
    base.mkdir(parents=True, exist_ok=True)
    _remove_own_scripts(base)

    n_written = 0
    multi_section = len(sections) > 1

    for label, groups in sections.items():
        section_dir = base / label if multi_section else base
        section_dir.mkdir(parents=True, exist_ok=True)
        used_names: set[str] = set()

        for group in groups:
            if not group.record_ops:
                continue
            safe = _safe_script_filename(group.name, used_names)
            body = _SCRIPT_HEADER + _opdump_v1.render_script(group.record_ops)
            (section_dir / safe).write_text(body, newline="\n")
            n_written += 1

    return n_written
