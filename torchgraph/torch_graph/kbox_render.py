"""Render kernelbox test scripts from a torchgraph op dump's records (tg_opdump): one script per
group, one suite script per set of identical groups (select="unique"), or one chained script per
section. Code is printed from the records' calls and tagged arguments; nothing parses Python text."""
from __future__ import annotations

import heapq
import json
import logging
import operator
import os
import shutil
import tempfile
import textwrap
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
import torch

import tg_opdump
from tg_opdump.format import ITEMSIZE as _BYTES_PER
from tg_opdump.v1 import render_call
from torch_graph._utils import safe_docstring as _safe_docstring, short_name as _short_name

logger = logging.getLogger(__name__)

__all__ = ["render", "list_groups", "detect_unique_groups",
           "NonContiguousInputError", "kbox_cli"]



def _long_name(name: str) -> str:
    if len(name) > 1 and name[1:].isdecimal():
        if name[0] == "p":
            return f"primals_{name[1:]}"
        if name[0] == "d":
            return f"tangents_{name[1:]}"
    return name


def _is_word_char(c: str) -> bool:
    return c.isalnum() or c == "_"


def _words(text: str) -> list[tuple[str, int]]:
    out, i, n = [], 0, len(text)
    while i < n:
        if _is_word_char(text[i]):
            j = i
            while j < n and _is_word_char(text[j]):
                j += 1
            out.append((text[i:j], j))
            i = j
        else:
            i += 1
    return out


def _needs_nonfinite(text: str) -> bool:
    return any(w in ("inf", "nan") for w, _ in _words(text))


def _needs_math(text: str) -> bool:
    return any(w == "math" and text[j:j + 1] == "." for w, j in _words(text))


def _snake(camel: str) -> str:
    return "".join("_" + c if i and "A" <= c <= "Z" else c
                   for i, c in enumerate(camel)).lower()


def _collapse_blank_lines(script: str) -> str:
    while "\n\n\n\n" in script:
        script = script.replace("\n\n\n\n", "\n\n\n")
    return script


_ATTR_CLASH: frozenset[str] | None = None


def _attr_clash() -> frozenset[str]:
    """Names inputs.<name> cannot reach: TensorDict attributes (dict methods like copy) win over
    keys."""
    global _ATTR_CLASH
    if _ATTR_CLASH is None:
        try:
            from kernelbox.h5 import TensorDict
            names = set(dir(TensorDict))
        except ImportError:                 # pragma: no cover
            names = set(dir(dict)) | {"save"}
        _ATTR_CLASH = frozenset(names)
    return _ATTR_CLASH


def _input_ref(name: str) -> str:
    return f'inputs["{name}"]' if name in _attr_clash() else f"inputs.{name}"


class _Source:
    def __init__(self, dump: tg_opdump.Dump):
        self.dump = dump
        self.path = dump.path
        self.keys = set(dump.tensor_keys)
        self.prefixes = dump.namespace_prefixes
        self._collided: set[str] | None = None
        self._strides: dict[str, str] | None = None

    @property
    def collided(self) -> set[str]:
        """Names whose /tensors attrs may describe the other section's tensor (old which='both'
        dumps); never layout-gated."""
        if self._collided is None:
            try:
                self._collided = self.dump.collided_names
            except Exception:
                self._collided = set()
        return self._collided

    def resolve(self, fx_name: str, section: str | None) -> str | None:
        short = _short_name(fx_name)
        flat = list(dict.fromkeys((short, fx_name)))
        if not self.prefixes:
            return next((k for k in flat if k in self.keys), None)
        if section:
            prefix = self.prefixes.get(section)
            if prefix:
                return next((k for k in dict.fromkeys(
                    (prefix + short, prefix + fx_name)) if k in self.keys),
                    None)
            return None
        cands = flat + [p + n for p in self.prefixes.values() for n in flat]
        matches = [k for k in dict.fromkeys(cands) if k in self.keys]
        return matches[0] if len(matches) == 1 else None

    def meta(self, key: str) -> dict:
        info = self.dump.info(key)
        numel = info.numel
        entry = {"shape": list(info.shape), "dtype": info.dtype,
                 "numel": numel,
                 "bytes": numel * _BYTES_PER.get(info.dtype, 4)}
        if info.strides is not None:
            entry["strides"] = list(info.strides)
        if info.is_contiguous is not None:
            entry["is_contiguous"] = info.is_contiguous
        return entry

    def metas(self, keys) -> dict[str, dict]:
        return {k: self.meta(k) for k in keys if k in self.keys}

    @property
    def strides(self) -> dict[str, str]:
        if self._strides is None:
            out: dict[str, str] = {}
            for key in self.dump.tensor_keys:
                s = _format_stride(self.meta(key))
                if s:
                    out[key] = s
                    long = _long_name(key)
                    if long != key:
                        out[long] = s
            self._strides = out
        return self._strides

    def stride_of(self, h5_key, fx_name) -> str | None:
        return self.strides.get(h5_key) or self.strides.get(fx_name)

    def tensors(self, keys) -> dict[str, torch.Tensor]:
        return {k: self.dump.tensor(k) for k in dict.fromkeys(keys)
                if k in self.keys}


def _format_stride(meta: dict) -> str:
    strides = meta.get("strides")
    if not strides:
        return ""
    flag = "C" if meta.get("is_contiguous", True) else "NC"
    return f"strides=({','.join(str(x) for x in strides)}) {flag}"


def _format_tensor_line(name: str, meta: dict, max_name: int = 20) -> str:
    shape = "x".join(str(s) for s in meta["shape"]) if meta["shape"] \
        else "scalar"
    size = meta["bytes"]
    if size >= 1024 * 1024:
        size_str = f"{size / 1024 / 1024:.1f}MB"
    elif size >= 1024:
        size_str = f"{size / 1024:.1f}KB"
    else:
        size_str = f"{size}B"
    stride = _format_stride(meta)
    if stride:
        return f"  {name:<{max_name}}  {meta['dtype']}[{shape}]  {stride}  {size_str}"
    return f"  {name:<{max_name}}  {meta['dtype']}[{shape}]  {size_str}"



def _is_getitem(op) -> bool:
    return op.call == "operator.getitem"


def _aten_name(op) -> str | None:
    head = "torch.ops.aten."
    if op.call.startswith(head):
        return op.call[len(head):].split(".", 1)[0]
    return None


def _primary_op(ops) -> str:
    names = [n for n in map(_aten_name, ops) if n]
    if names:
        return names[-1]
    return "getitem" if any(map(_is_getitem, ops)) else "op"


def _op_summary(ops) -> str:
    counts = Counter(n for n in map(_aten_name, ops) if n)
    getitems = sum(map(_is_getitem, ops))
    parts = [f"{op} x{n}" if n > 1 else op for op, n in counts.most_common()]
    if getitems:
        parts.append(f"getitem x{getitems}" if getitems > 1 else "getitem")
    return f"{', '.join(parts)}  ({sum(counts.values()) + getitems} ops)"


def _v1_text(ops) -> str:
    return tg_opdump.v1.render_script(ops)


def _imports(ops) -> str:
    text = _v1_text(ops)
    lines = ["import torch"]
    if any(op.call.startswith("torch.ops.") and _aten_name(op) is None
           for op in ops):
        lines.append("import torch._functorch.aot_autograd  # prims ops")
    if any(op.call.startswith("operator.") for op in ops):
        lines.append("import operator")
    if _needs_nonfinite(text):
        lines.append("from math import inf, nan")
    if _needs_math(text):
        lines.append("import math")
    return "\n".join(lines)


def _expected_names(ops) -> list[str]:
    out: list[str] = []
    for op in reversed(ops):
        if _is_getitem(op):
            out.append(op.name)
        else:
            if not out:
                out.append(op.name)
            break
    out.reverse()
    return out


def _input_map(src: _Source, g) -> dict[str, str]:
    out = {}
    for fx in g.inputs:
        key = src.resolve(fx, g.section)
        if key is not None:
            out[fx] = key
    return out


def _expected_out(src: _Source, g) -> list[tuple[str, str]]:
    last = [(fx, k) for fx in _expected_names(g.ops)
            if (k := src.resolve(fx, g.section)) is not None]
    if last:
        return last
    out, seen = [], set()
    for fx in g.outputs:
        k = src.resolve(fx, g.section)
        if k is not None and k not in seen:
            out.append((fx, k))
            seen.add(k)
    return out


def _metadata_block(src: _Source, input_map, output_list, ops,
                    fx_inputs) -> str:
    meta = src.metas(set(input_map.values()) | {k for _, k in output_list})
    max_name = max((len(n) for n in fx_inputs if n in input_map), default=10)
    max_name = max(max_name, max((len(fx) for fx, _ in output_list),
                                 default=10))
    lines = []
    total, rows = 0, []
    for fx in fx_inputs:
        key = input_map.get(fx)
        if key in meta:
            rows.append(_format_tensor_line(fx, meta[key], max_name))
            total += meta[key]["bytes"]
    if rows:
        size = f"{total / 1024:.1f}KB" if total >= 1024 else f"{total}B"
        lines += [f"Inputs ({size} total):", *rows]
    total, rows = 0, []
    for fx, key in output_list:
        if key in meta:
            rows.append(_format_tensor_line(fx, meta[key], max_name))
            total += meta[key]["bytes"]
    if rows:
        size = f"{total / 1024:.1f}KB" if total >= 1024 else f"{total}B"
        lines += [f"Outputs ({size} total):", *rows]
    lines.append(f"Ops: {_op_summary(ops)}")
    return "\n".join(lines)


def _body(src: _Source, ops, section) -> str:
    produced: set[str] = set()
    lines = []
    for op in ops:
        line = f"{op.name} = " + render_call(
            op, lambda n: n if n in produced else _input_ref(n))
        s = src.stride_of(_short_name(op.name), op.name)
        lines.append(f"{line}  # {s}" if s else line)
        produced.add(op.name)
    return "\n".join(lines)


_CHECK_BLOCK = textwrap.dedent("""\

    if __name__ == "__main__":
        import kernelbox as kbox
        kbox.iterate(__file__)
    """)



class NonContiguousInputError(ValueError):
    """A group's captured input layout cannot be reconstructed safely; batch rendering skips that
    group loudly."""


def _validate_h5_layout(name, tensor, source, strides) -> tuple[int, ...]:
    shape = tuple(tensor.shape)
    try:
        strides = tuple(operator.index(v) for v in strides)
    except (TypeError, ValueError, OverflowError) as exc:
        raise NonContiguousInputError(
            f"Cannot serialize input {name!r} from H5 key {source!r}: "
            f"shape={shape} strides={strides!r} cannot be reconstructed safely"
        ) from exc
    storage = 0 if tensor.numel() == 0 else 1 + sum(
        (n - 1) * s for n, s in zip(shape, strides))
    invalid = len(strides) != tensor.ndim or any(v < 0 for v in strides)
    oversized = storage * tensor.element_size() > 512 * 1024 * 1024
    span, overlapping = 1, False
    if not invalid:
        for s, n in sorted(zip(strides, shape)):
            if n <= 1 or s == 0:
                continue
            if s < span:
                overlapping = True
                break
            span += (n - 1) * s
    if invalid or oversized or overlapping:
        raise NonContiguousInputError(
            f"Cannot serialize input {name!r} from H5 key {source!r}: "
            f"shape={shape} strides={strides} cannot be reconstructed safely")
    return strides


def _captured_layout(name, tensor, source, captured=None) -> tuple | None:
    """The captured metadata is authoritative: the stored values are logical."""
    if captured and captured.get("is_contiguous") is False:
        strides = tuple(captured.get("strides") or ())
        shape = captured.get("shape")
        if shape is not None and tuple(shape) != tuple(tensor.shape):
            raise NonContiguousInputError(
                f"Cannot serialize input {name!r} from H5 key {source!r}: "
                f"captured shape={captured.get('shape')} strides={strides}")
        return _validate_h5_layout(name, tensor, source, strides)
    if tensor.ndim > 0 and not tensor.is_contiguous():
        return _validate_h5_layout(name, tensor, source,
                                   tuple(tensor.stride()))
    return None


_NUMPY_NATIVE = (torch.float32, torch.float64, torch.int64, torch.int32,
                 torch.int16, torch.int8, torch.uint8, torch.bool)


def _write_case_h5(dest: str, data: dict[str, torch.Tensor],
                   layouts: dict[str, tuple] | None = None) -> None:
    """bf16/fp16 as float32 plus torch_dtype; other 1-byte dtypes as raw bytes plus stored_as; a
    non-contiguous layout rides torch_strides."""
    dest_p = Path(dest)
    dest_p.parent.mkdir(parents=True, exist_ok=True)
    for name, strides in (layouts or {}).items():
        if name in data:
            _validate_h5_layout(name, data[name], name, strides)
    fd = tempfile.NamedTemporaryFile(dir=str(dest_p.parent),
                                     prefix=f".{dest_p.name}.",
                                     suffix=".tmp", delete=False)
    tmp = fd.name
    fd.close()
    try:
        with h5py.File(tmp, "w") as f:
            for name, t in data.items():
                attrs = {}
                if t.dtype in (torch.bfloat16, torch.float16):
                    arr = t.float().numpy()
                    attrs["torch_dtype"] = str(t.dtype)
                elif t.dtype in _NUMPY_NATIVE or t.element_size() != 1:
                    arr = t.numpy() if t.ndim > 0 else np.array(t.item())
                    if t.dtype not in _NUMPY_NATIVE:
                        attrs["torch_dtype"] = str(t.dtype)
                else:
                    arr = t.contiguous().reshape(-1).view(torch.uint8) \
                        .reshape(t.shape).numpy()
                    attrs["torch_dtype"] = str(t.dtype)
                    attrs["stored_as"] = \
                        f"raw_uint8_from_{str(t.dtype)[len('torch.'):]}"
                ds = f.create_dataset(name, data=arr)
                for k, v in attrs.items():
                    ds.attrs[k] = v
                if layouts and name in layouts:
                    ds.attrs["torch_strides"] = layouts[name]
        os.replace(tmp, dest)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _save_case(src: _Source, input_map: dict[str, str],
               output_list: list[tuple[str, str]], dest: str,
               gate_exempt: set[str] | None = None) -> None:
    keys = list(set(input_map.values()) | {k for _, k in output_list})
    tensors = src.tensors(keys)
    captured = src.metas(keys)
    exempt = gate_exempt or set()
    data, layouts = {}, {}
    for fx, key in input_map.items():
        if key in tensors:
            t = tensors[key]
            if fx not in exempt and key not in src.collided:
                lay = _captured_layout(fx, t, key, captured.get(key))
                if lay is not None:
                    layouts[fx] = lay
            data[fx] = t
    for i, (fx, key) in enumerate(output_list):
        if key in tensors:
            name = f"expected_{fx}" if len(output_list) == 1 \
                else f"expected_{i}_{fx}"
            data[name] = tensors[key]
    _write_case_h5(dest, data, layouts)



def _group_filename(g) -> str:
    prefix = {"backward": "bw", "optimizer": "opt"}.get(g.section, "fw")
    return f"{prefix}_{g.index:03d}_{_primary_op(g.ops)}.py"


def _render_group(src: _Source, g, out_path: str, validate: bool) -> str:
    input_map = _input_map(src, g)
    output_list = _expected_out(src, g)
    fx_inputs = g.inputs
    missing = [n for n in fx_inputs if n not in input_map]
    data_rel = "data/" + _group_filename(g).replace(".py", ".h5")
    _save_case(src, input_map, output_list,
               os.path.join(os.path.dirname(os.path.abspath(out_path)),
                            data_rel))
    basename = os.path.basename(out_path)
    doc_body = _safe_docstring(
        f"{g.name}\n\n{_metadata_block(src, input_map, output_list, g.ops, fx_inputs)}"
        f"\n\n    kbox iterate {basename}"
    )
    doc = f'"""{doc_body}\n"""'
    run = ["def run(inputs):"]
    strides = [f"    # {fx}: {s}" for fx in fx_inputs if fx in input_map
               if (s := src.stride_of(input_map[fx], fx))]
    if strides:
        run.append("\n".join(strides))
    run.append(textwrap.indent(_body(src, g.ops, g.section), "    "))
    names = [fx for fx, _ in output_list]
    run.append(f"    return [{', '.join(names)}]" if names
               else "    return []")
    missing_comment = (f"\n# WARNING: Missing tensors: {', '.join(missing)}\n"
                       if missing else "")
    check = _CHECK_BLOCK if validate and output_list else ""
    script = (f"{doc}\n{_imports(g.ops)}\n{missing_comment}\n\n"
              f'def init_once():\n    return {{"h5": {json.dumps(data_rel)}}}\n\n\n'
              + "\n".join(run) + f"\n{check}")
    script = _collapse_blank_lines(script)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(script)
    return script



@dataclass
class UniqueGroup:
    """Structurally identical groups (same calls and literals, different tensors), rendered as one
    ``run()`` over an ``h5_suite``."""
    fn_name: str
    module_type: str
    source_line: int
    source_desc: str
    groups: list
    signature: str
    input_maps: list[dict[str, str]] = field(default_factory=list)
    output_maps: list[dict[str, str]] = field(default_factory=list)
    generic_inputs: list[str] = field(default_factory=list)
    generic_outputs: list[str] = field(default_factory=list)


def _signature(ops):
    ins: dict[str, str] = {}
    outs: dict[str, str] = {}

    def ref(n: str) -> str:
        if n in outs:
            return f'outputs["{outs[n]}"]'
        if n not in ins:
            ins[n] = f"I{len(ins)}"
        return f'inputs["{ins[n]}"]'

    lines = []
    for op in ops:
        outs[op.name] = f"O{len(outs)}"
        lines.append(f'outputs["{outs[op.name]}"] = {render_call(op, ref)}')
    return ("\n".join(lines), list(ins.values()),
            {v: k for k, v in ins.items()}, list(outs.values()),
            {v: k for k, v in outs.items()})


def detect_unique_groups(groups) -> tuple[list[UniqueGroup], set[int]]:
    """Buckets of 2+ structurally identical groups, and the POSITIONS in ``groups`` they cover
    (``Group.index`` restarts per section)."""
    sigs = [_signature(g.ops) for g in groups]
    buckets: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(sigs):
        buckets[s[0]].append(i)
    uniques: list[UniqueGroup] = []
    matched: set[int] = set()
    for sig, idx in buckets.items():
        if len(idx) < 2:
            continue
        inst = [groups[i] for i in idx]
        g0 = inst[0]
        mt = g0.module_type
        desc = g0.source_code or g0.name
        if len(desc) > 80:
            desc = desc[:77] + "..."
        uniques.append(UniqueGroup(
            fn_name=_snake(mt) if mt else _primary_op(g0.ops),
            module_type=mt or _primary_op(g0.ops),
            source_line=g0.source_line, source_desc=desc, groups=inst,
            signature=sig, input_maps=[sigs[i][2] for i in idx],
            output_maps=[sigs[i][4] for i in idx],
            generic_inputs=sigs[idx[0]][1], generic_outputs=sigs[idx[0]][3]))
        matched.update(idx)
    # Forward and backward often share a source line, and one expression
    # can give several distinct repeated subgraphs: a shared name gets the
    # section, the location and an ordinal.
    counts = Counter(u.fn_name for u in uniques)
    ordinal: dict[int, int] = {}
    for base, n in counts.items():
        if n < 2:
            continue
        same = sorted((u for u in uniques if u.fn_name == base),
                      key=lambda u: (u.groups[0].section or "",
                                     u.groups[0].source_file or "",
                                     u.source_line, u.signature))
        ordinal.update((id(u), k) for k, u in enumerate(same, 1))
    for u in uniques:
        if counts[u.fn_name] > 1:
            g0 = u.groups[0]
            stem = Path(g0.source_file).stem if g0.source_file else ""
            loc = f"{stem}_L{u.source_line}" if stem else f"L{u.source_line}"
            u.fn_name = f"{u.fn_name}_{g0.section}_{loc}_G{ordinal[id(u)]}"
    return uniques, matched


def _instance_label(g) -> str:
    parts = (g.module_path or "").replace("self.", "").split(".")
    for i, p in enumerate(parts):
        if p.isdigit():
            return "_".join(parts[:i + 1])
    return f"instance_{g.index:03d}"


def _instance_labels(groups) -> list[str]:
    """Colliding labels would overwrite each other's suite files: full module path, then a numeric
    suffix."""
    base = [_instance_label(g) for g in groups]
    counts = Counter(base)
    dup = {b for b, c in counts.items() if c > 1}
    full = []
    for g, b in zip(groups, base):
        if b in dup:
            mp = (g.module_path or "").replace("self.", "")
            full.append("_".join(p for p in mp.split(".") if p) or b)
        else:
            full.append(b)
    seen: set[str] = set()
    labels = []
    for b in full:
        cand, n = b, 2
        while cand in seen:
            cand, n = f"{b}_{n}", n + 1
        seen.add(cand)
        labels.append(cand)
    assert len(set(labels)) == len(groups), labels
    return labels


def _render_unique(src: _Source, u: UniqueGroup, out_dir: str) -> str:
    g0 = u.groups[0]
    exp = {fx for fx, _ in _expected_out(src, g0)}
    expected = {gen for gen, actual in u.output_maps[0].items()
                if actual in exp}
    canon_in, canon_out = u.input_maps[0], u.output_maps[0]
    suite_rel = f"data/grp_{u.fn_name}"
    labels = _instance_labels(u.groups)
    for g, label, imap, omap in zip(u.groups, labels, u.input_maps,
                                    u.output_maps):
        _save_instance(src, g, imap, omap, canon_in, canon_out, expected,
                       os.path.join(out_dir, suite_rel, f"{label}.h5"))

    exp_names = [canon_out[gen] for gen in u.generic_outputs
                 if gen in expected]
    ret = f"    return [{', '.join(exp_names)}]" if exp_names \
        else "    return []"
    in_map = _input_map(src, g0)
    meta = _metadata_block(src, in_map, _expected_out(src, g0), g0.ops,
                           g0.inputs)
    py_name = f"grp_{u.fn_name}.py"
    doc_body = _safe_docstring(
        f'{u.module_type} ({len(u.groups)} instances: {", ".join(labels)})\n'
        f'{u.source_desc}\n\n{meta}\n\n    kbox iterate {py_name}'
    )
    doc = f'"""{doc_body}\n"""'
    run = ["def run(inputs):"]
    strides = []
    for fx in g0.inputs:
        key = src.resolve(fx, g0.section)
        s = src.strides.get(key) if key else src.strides.get(fx)
        if s:
            strides.append(f"    # {fx}: {s}")
    if strides:
        run.append("\n".join(strides))
    run.append(textwrap.indent(_body(src, g0.ops, g0.section), "    "))
    run.append(ret)
    script = (f"{doc}\n{_imports(g0.ops)}\n\n\n"
              f'def init_once():\n    return {{"h5_suite": {json.dumps(f"{suite_rel}/")}}}'
              "\n\n\n" + "\n".join(run) + "\n")
    script = _collapse_blank_lines(script)
    out = Path(out_dir) / py_name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(script)
    return script


def _save_instance(src, g, imap, omap, canon_in, canon_out, expected,
                   dest) -> None:
    """Keys are the first instance's names, so one run() serves every instance."""
    keys = [k for gen, fx in imap.items()
            if (k := src.resolve(fx, g.section))]
    keys += [k for gen, fx in omap.items() if gen in expected
             if (k := src.resolve(fx, g.section))]
    tensors = src.tensors(keys)
    captured = src.metas(keys)
    data, layouts = {}, {}
    for gen, fx in imap.items():
        key = src.resolve(fx, g.section)
        canon = canon_in.get(gen, gen)
        if key and key in tensors:
            t = tensors[key]
            if key not in src.collided:
                lay = _captured_layout(fx, t, key, captured.get(key))
                if lay is not None:
                    layouts[canon] = lay
            data[canon] = t
    exp = [(gen, fx) for gen, fx in omap.items() if gen in expected]
    for i, (gen, fx) in enumerate(exp):
        key = src.resolve(fx, g.section)
        canon = canon_out.get(gen, gen)
        if key and key in tensors:
            name = f"expected_{canon}" if len(exp) == 1 \
                else f"expected_{i}_{canon}"
            data[name] = tensors[key]
    _write_case_h5(dest, data, layouts)



def _toposorted(groups) -> list[tuple[str, object]]:
    """Data-dependency order; among ready ops the lowest group index first, so one source line's
    ops stay together."""
    raw = []                        # (group name, op, deps, group index)
    for gi, g in enumerate(groups):
        for op in g.ops:
            raw.append((g.name, op, [r for r in op.refs() if r != op.name],
                        gi))
    producer = {}
    for i, (_, op, _, _) in enumerate(raw):
        producer[op.name] = i
    indeg = [0] * len(raw)
    users: list[list[int]] = [[] for _ in raw]
    for i, (_, _, deps, _) in enumerate(raw):
        for d in deps:
            p = producer.get(d)
            if p is not None and p != i:
                indeg[i] += 1
                users[p].append(i)
    ready = [(gi, i, i) for i, (_, _, _, gi) in enumerate(raw)
             if indeg[i] == 0]
    heapq.heapify(ready)
    out = []
    while ready:
        _, _, i = heapq.heappop(ready)
        out.append((raw[i][0], raw[i][1]))
        for u in users[i]:
            indeg[u] -= 1
            if indeg[u] == 0:
                heapq.heappush(ready, (raw[u][3], u, u))
    if len(out) < len(raw):
        out += [(raw[i][0], raw[i][1]) for i in range(len(raw))
                if indeg[i] > 0]
    return out


def _render_section(src: _Source, groups, section: str, strategy: str,
                    out_path: str, validate: bool) -> str:
    if not groups:
        raise ValueError(f"No groups found for {section}/{strategy}")
    ops = _toposorted(groups)
    all_ops = [op for _, op in ops]
    inputs: dict[str, str] = {}
    for g in groups:
        inputs.update(_input_map(src, g))
    expected: dict[str, str] = {}
    for g in groups:
        for fx, key in _expected_out(src, g):
            expected[fx] = key
    internal = {op.name for op in all_ops}
    data_rel = f"data/{section}_{strategy}_chain.h5"
    _save_case(src, inputs, list(expected.items()),
               os.path.join(os.path.dirname(os.path.abspath(out_path)),
                            data_rel),
               gate_exempt=internal)
    basename = os.path.basename(out_path)
    doc_body = _safe_docstring(
        f'{section}/{strategy} — {len(ops)} ops from {len(groups)} groups\n\n'
        f'    kbox iterate {basename}'
    )
    doc = f'"""{doc_body}\n"""'

    def ref(n: str) -> str:
        return n if n in internal else _input_ref(n)

    run = ["def run(inputs):"]
    for fx in sorted(inputs):
        s = src.stride_of(inputs[fx], fx)
        if s:
            run.append(f"    # {fx}: {s}")
    prev = None
    for gname, op in ops:
        if gname != prev:
            short = gname if len(gname) <= 80 else gname[:77] + "..."
            run.append(f"    # ── {short} ──")
            prev = gname
        s = src.stride_of(_short_name(op.name), op.name)
        run.append(f"    {op.name} = {render_call(op, ref)}"
                   + (f"  # {s}" if s else ""))
    run.append("")
    run.append(f"    return [{', '.join(expected)}]")
    check = _CHECK_BLOCK if validate and expected else ""
    script = (f"{doc}\n{_imports(all_ops)}\n\n\n"
              f'def init_once():\n    return {{"h5": {json.dumps(data_rel)}}}\n\n\n'
              + "\n".join(run) + f"\n{check}")
    script = _collapse_blank_lines(script)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(script)
    return script



def list_groups(dump, section: str | None = None,
                strategy: str = "line") -> list:
    """The replayable groups of (section, strategy), as tg_opdump Groups with
    section/strategy/index filled in."""
    if isinstance(dump, tg_opdump.Dump):
        return [g for g in dump.groups(section, strategy) if g.replayable]
    with tg_opdump.open(dump) as d:
        return list_groups(d, section, strategy)


def render(dump, select: str = "unique", *, out: str,
           section: str | None = None, strategy: str = "line",
           validate: bool = False, groups=None) -> list[str]:
    """Render kbox scripts from an op dump (select: group, unique or section); returns the written
    paths."""
    if not isinstance(dump, tg_opdump.Dump):
        with tg_opdump.open(dump) as d:
            return render(d, select, out=out, section=section,
                          strategy=strategy, validate=validate, groups=groups)
    if select not in ("group", "unique", "section"):
        raise ValueError(f"select={select!r}: use group, unique or section")
    src = _Source(dump)
    if select == "section":
        if not section:
            raise ValueError("select='section' needs a section")
        _render_section(src, list_groups(dump, section, strategy), section,
                        strategy, out, validate)
        return [out]

    todo = list(groups) if groups is not None \
        else list_groups(dump, section, strategy)
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    matched: set[int] = set()
    skipped: list[str] = []
    if select == "unique":
        pos = {id(g): i for i, g in enumerate(todo)}
        uniques, matched = detect_unique_groups(todo)
        for u in uniques:
            try:
                _render_unique(src, u, str(out_dir))
            except NonContiguousInputError as exc:
                # one bad suite must not abort the bundle: its instances
                # fall back to per-group scripts
                logger.warning("kbox_render: skipping uniquified group %r "
                               "— %s (instances fall back to standalone "
                               "scripts)", u.fn_name, exc)
                for g in u.groups:
                    matched.discard(pos[id(g)])
                (out_dir / f"grp_{u.fn_name}.py").unlink(missing_ok=True)
                shutil.rmtree(out_dir / "data" / f"grp_{u.fn_name}",
                              ignore_errors=True)
                continue
            paths.append(str(out_dir / f"grp_{u.fn_name}.py"))
    for i, g in enumerate(todo):
        if i in matched:
            continue
        name = _group_filename(g)
        path = str(out_dir / name)
        try:
            _render_group(src, g, path, validate)
        except NonContiguousInputError as exc:
            logger.warning("kbox_render: skipping group %r — %s", g.name, exc)
            skipped.append(g.name)
            Path(path).unlink(missing_ok=True)
            (out_dir / "data" / (Path(name).stem + ".h5")).unlink(
                missing_ok=True)
            continue
        paths.append(path)
    if skipped:
        logger.warning("kbox_render: %d group(s) skipped (captured input "
                       "layouts cannot be reconstructed safely): %s",
                       len(skipped), ", ".join(skipped[:8]))
    return paths


def _select_groups(groups, sel: str) -> list:
    if sel.isdecimal():
        return [g for g in groups if g.index == int(sel)]
    return [g for g in groups if sel in g.name]


def kbox_cli(argv=None) -> None:
    """``python -m torch_graph kbox``."""
    import argparse

    p = argparse.ArgumentParser(
        prog="torch_graph kbox",
        description="Render kbox test scripts from a torchgraph op dump.")
    p.add_argument("h5_file", help="op dump written by torch_graph dump")
    p.add_argument("--section", default="forward",
                   choices=["forward", "backward", "both", "optimizer"],
                   help="which section(s) (default: forward)")
    p.add_argument("--strategy", default="line", choices=["line", "module"],
                   help="grouping strategy (default: line)")
    p.add_argument("--out-dir", default=None,
                   help="output directory (default: <h5 stem>_kbox)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true",
                      help="list the groups and exit")
    mode.add_argument("--group", metavar="SEL",
                      help="render the groups with this index or name part")
    mode.add_argument("--all", action="store_true",
                      help="render every group, identical groups as one "
                           "suite (the default)")
    mode.add_argument("--chain", action="store_true",
                      help="render one chained script per section")
    mode.add_argument("--remote", action="store_true",
                      help="write run_cubin items for a hosted KernelBox "
                           "(<out-dir>/remote/: request.json, manifest.json, "
                           "refused.txt); send them with `python -m "
                           "torch_graph kbox-submit <out-dir>/remote`")
    p.add_argument("--atol", type=float, default=None,
                   help="--remote: override every op's registry atol")
    p.add_argument("--rtol", type=float, default=None,
                   help="--remote: override every op's registry rtol")
    p.add_argument("--max-inline-mib", type=float, default=16.0,
                   help="--remote: inline bytes per item (default 16 MiB); "
                        "a bigger op is refused too_large")
    p.add_argument("--validate", action="store_true",
                   help="append a __main__ block that runs kbox.iterate")
    args = p.parse_args(argv)

    h5 = os.path.abspath(args.h5_file)
    if not os.path.isfile(h5):
        raise SystemExit(f"Error: H5 file not found: {h5}")
    out_dir = args.out_dir or f"{Path(h5).stem}_kbox"
    sections = ["forward", "backward"] if args.section == "both" \
        else [args.section]
    if args.remote:
        from torch_graph import kbox_remote
        kbox_remote.require_kernelbox()
        summary = kbox_remote.build(
            h5, os.path.join(out_dir, "remote"), sections=sections,
            strategy=args.strategy, atol=args.atol, rtol=args.rtol,
            max_inline_bytes=int(args.max_inline_mib * (1 << 20)))
        kbox_remote.print_build(summary)
        return
    written: list[str] = []
    n_selected = 0
    with tg_opdump.open(h5) as d:
        for sec in sections:
            groups = list_groups(d, sec, args.strategy)
            if args.list:
                for g in groups:
                    print(f"{sec}/{args.strategy} {g.index:3d}  "
                          f"{len(g.ops):3d} ops  {g.name}")
                continue
            if args.chain:
                path = os.path.join(out_dir,
                                    f"{sec}_{args.strategy}_chain.py")
                try:
                    written += render(d, "section", out=path, section=sec,
                                      strategy=args.strategy,
                                      validate=args.validate)
                except ValueError as e:
                    print(f"  Skipping {sec}/{args.strategy}: {e}")
            elif args.group is not None:
                chosen = _select_groups(groups, args.group)
                n_selected += len(chosen)
                written += render(d, "group", out=out_dir, section=sec,
                                  strategy=args.strategy,
                                  validate=args.validate, groups=chosen)
            else:
                written += render(d, "unique", out=out_dir, section=sec,
                                  strategy=args.strategy,
                                  validate=args.validate)
    if args.group is not None and not n_selected:
        raise SystemExit(f"Error: no {'/'.join(sections)} {args.strategy} "
                         f"group matches --group {args.group!r} (see --list)")
    if not args.list:
        print(f"Generated {len(written)} file(s) in {out_dir}/")
        for w in written:
            print(f"  {w}")
