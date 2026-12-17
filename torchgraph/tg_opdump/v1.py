"""torchgraph-opdump@1: read its ``replay_script`` attributes as op records,
and write that text back.

A v1 group's ``replay_script`` attribute is one statement per line,

    outputs["x"] = <call>(<args>)

where every argument was written by the v1 writer's ``repr``-style rules:
``inputs["n"]``/``outputs["n"]`` for tensors, ``torch.<dtype>``,
``torch.device("...")``, ``torch.<memory_format|layout>``, Python literals
(``inf``/``nan`` bare), lists and tuples, and ``repr(obj)`` for anything
else. ``records()`` parses those lines with ``ast`` (never a regex) into the
same ``Op`` records a v2 dump stores, so every reader handles both versions
through one type. ``render_line`` is the inverse: it prints an op in the v1
grammar (the v2 writer still emits these attributes when asked).
"""
from __future__ import annotations

import ast
import math
from typing import Any, Callable

from tg_opdump import format as fmt
from tg_opdump.read import Group, Op

__all__ = ["V1Unsupported", "records", "parse_line", "render_arg",
           "render_line", "render_script", "normalize_call",
           "MEMORY_FORMATS", "LAYOUTS", "DTYPES"]


class V1Unsupported(ValueError):
    """A v1 replay line outside the grammar above (names the group)."""


MEMORY_FORMATS = frozenset({"contiguous_format", "channels_last",
                            "channels_last_3d", "preserve_format"})
LAYOUTS = frozenset({"strided", "sparse_coo", "sparse_csr", "sparse_csc",
                     "sparse_bsr", "sparse_bsc", "_mkldnn", "jagged"})
DTYPES = frozenset({
    "float64", "float32", "float16", "bfloat16", "float8_e4m3fn",
    "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz", "float8_e8m0fnu",
    "float4_e2m1fn_x2", "complex32", "complex64", "complex128", "int64",
    "int32", "int16", "int8", "uint64", "uint32", "uint16", "uint8", "bool",
    "quint8", "qint8", "qint32", "quint4x2", "quint2x4", "bits1x8", "bits2x4",
    "bits4x2", "bits8", "bits16", "double", "float", "half", "long", "int",
    "short", "cfloat", "cdouble", "chalf",
})


# -- text -> records ------------------------------------------------------------

def normalize_call(call: str) -> str:
    """A v1 call spelling -> the v2 one. The v1 writer printed non-aten
    OpOverloads as ``torch._ops.<ns>.<ns>::<op>[.<overload>]`` (not valid
    Python); v2 writes ``torch.ops.<ns>.<op>.<overload>``."""
    head = "torch._ops."
    if call.startswith(head) and "::" in call:
        ns, _, rest = call[len(head):].partition(".")
        qual_ns, sep, op = rest.partition("::")
        if sep and qual_ns == ns and op:
            name, _, overload = op.partition(".")
            return f"torch.ops.{ns}.{name}.{overload or 'default'}"
    return call


def _arg(node: ast.AST, src: str) -> Any:
    """One argument's AST -> its tagged JSON value."""
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) \
            and node.value.id in ("inputs", "outputs") \
            and isinstance(node.slice, ast.Constant) \
            and isinstance(node.slice.value, str):
        return {"ref": node.slice.value}
    if isinstance(node, ast.List):
        return [_arg(e, src) for e in node.elts]
    if isinstance(node, ast.Tuple):
        return {"tuple": [_arg(e, src) for e in node.elts]}
    if isinstance(node, ast.Constant):
        v = node.value
        if v is None or isinstance(v, (bool, int, str)):
            return v
        if isinstance(v, float) and math.isfinite(v):
            return v
    if isinstance(node, ast.Name) and node.id in ("inf", "nan"):
        return {"float": node.id}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        o = node.operand
        if isinstance(o, ast.Name) and o.id == "inf":
            return {"float": "-inf"}
        if isinstance(o, ast.Constant) and not isinstance(o.value, bool) \
                and isinstance(o.value, (int, float)) \
                and math.isfinite(o.value):
            return -o.value
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) \
            and node.value.id == "torch":
        if node.attr in MEMORY_FORMATS:
            return {"memory_format": node.attr}
        if node.attr in LAYOUTS:
            return {"layout": node.attr}
        if node.attr in DTYPES:
            return {"dtype": node.attr}
    if isinstance(node, ast.Call) and not node.keywords \
            and ast.unparse(node.func) == "torch.device" \
            and len(node.args) == 1 and isinstance(node.args[0], ast.Constant) \
            and isinstance(node.args[0].value, str):
        return {"device": node.args[0].value}
    text = ast.get_source_segment(src, node)
    if text is None:
        raise ValueError(f"no source for {ast.dump(node)}")
    return {"repr": text}


def parse_line(line: str) -> tuple[str, str, list, dict]:
    """``outputs["x"] = call(args)`` -> (name, call, args, kwargs)."""
    head = 'outputs["'
    if not line.startswith(head):
        raise ValueError("does not start with outputs[\"...\"]")
    name, sep, rhs = line[len(head):].partition('"] = ')
    if not sep or not name:
        raise ValueError("no outputs[...] = assignment")
    paren = rhs.find("(")
    if paren <= 0 or not rhs.endswith(")"):
        raise ValueError("right-hand side is not a call")
    call = rhs[:paren]
    src = "_f" + rhs[paren:]
    tree = ast.parse(src, mode="eval").body
    if not isinstance(tree, ast.Call) or ast.unparse(tree.func) != "_f":
        raise ValueError("right-hand side is not one call")
    if any(isinstance(a, ast.Starred) for a in tree.args) or \
            any(k.arg is None for k in tree.keywords):
        raise ValueError("*args/**kwargs are not in the v1 grammar")
    args = [_arg(a, src) for a in tree.args]
    kwargs = {k.arg: _arg(k.value, src) for k in tree.keywords}
    return name, normalize_call(call), args, kwargs


def _parse_script(text: str, where: str) -> list[tuple[str, str, list, dict]]:
    out = []
    for i, line in enumerate(text.splitlines()):
        if not line.strip():
            continue
        try:
            out.append(parse_line(line.strip()))
        except (ValueError, SyntaxError) as e:
            raise V1Unsupported(f"{where}: line {i + 1} {line!r}: {e}") from None
    return out


def _str(v) -> str:
    return fmt.attr_str(v)


def _names(v) -> tuple:
    if v is None:
        return ()
    return tuple(_str(x) for x in v)


def _index_key(name: str) -> tuple:
    head, _, _ = name.partition("_")
    return (int(head) if head.isdigit() else 1 << 62, name)


def records(f, labels: list[str]) -> dict[str, list[Group]]:
    """Rebuild ``{label: [Group]}`` from a v1 file's section trees."""
    import h5py

    tensors = f.get("tensors")
    by_id = {tensors[k].id: k for k in tensors} if tensors is not None else {}

    def links(grp) -> dict[str, str]:
        out = {}
        for name in grp:
            obj = grp.get(name)
            if isinstance(obj, h5py.Dataset) and obj.id in by_id:
                out[name] = by_id[obj.id]
        return out

    result: dict[str, list[Group]] = {}
    for label in labels:
        if label not in f:
            continue
        sec = f[label]
        groups = []
        for gname in sorted(sec, key=_index_key):
            g = sec[gname]
            a = g.attrs
            browse = {}
            for child in g:
                c = g.get(child)
                if isinstance(c, h5py.Group):
                    browse[_str(c.attrs.get("name", ""))] = (child, c)
            script = _str(a.get("replay_script", ""))
            ops = []
            parsed = _parse_script(script, f"{label}/{gname}") if script else [
                (name, "", [], {}) for name in
                sorted(browse, key=lambda n: _index_key(browse[n][0]))]
            for name, call, args, kwargs in parsed:
                key, c = browse.get(name, (None, None))
                ca = c.attrs if c is not None else {}
                ops.append(Op(
                    name=name, call=call, args=tuple(args), kwargs=kwargs,
                    outputs=(name,), key=key,
                    target=_str(ca.get("target", "")),
                    source_file=_str(ca.get("source_file", "")),
                    source_line=int(ca.get("source_line", 0)),
                    source_code=_str(ca.get("source_code", "")),
                    module_path=_str(ca.get("module_path", "")),
                    module_type=_str(ca.get("module_type", "")),
                    links=links(c) if c is not None else {}))
            groups.append(Group(
                name=gname, ops=tuple(ops), label=label,
                module_path=_str(a.get("module_path", "")),
                module_type=_str(a.get("module_type", "")),
                source_file=_str(a.get("source_file", "")),
                source_line=int(a.get("source_line", 0)),
                source_code=_str(a.get("source_code", "")),
                node_names=_names(a.get("node_names")),
                all_node_names=_names(a.get("all_node_names")),
                kernel_code=_str(a.get("kernel_code", "")),
                kernel_type=_str(a.get("kernel_type", "")),
                links=links(g)))
        result[label] = groups
    return result


# -- records -> text ----------------------------------------------------------------

def render_arg(v: Any, ref: Callable[[str], str]) -> str:
    """A tagged JSON value -> Python source, v1 spelling. ``ref`` prints a
    tensor reference (the caller decides ``inputs[...]``, a local, ...)."""
    if isinstance(v, dict):
        if "ref" in v:
            return ref(v["ref"])
        if "tuple" in v:
            inner = [render_arg(x, ref) for x in v["tuple"]]
            return f"({inner[0]},)" if len(inner) == 1 else \
                "(" + ", ".join(inner) + ")"
        if "float" in v:
            return v["float"]
        if "dtype" in v:
            return f"torch.{v['dtype']}"
        if "device" in v:
            return f'torch.device("{v["device"]}")'
        if "memory_format" in v:
            return f"torch.{v['memory_format']}"
        if "layout" in v:
            return f"torch.{v['layout']}"
        if "repr" in v:
            return v["repr"]
        raise ValueError(f"unknown argument tag {sorted(v)}")
    if isinstance(v, list):
        return "[" + ", ".join(render_arg(x, ref) for x in v) + "]"
    return repr(v)


def render_call(op: Op, ref: Callable[[str], str]) -> str:
    """``call(args, k=v)`` of one op."""
    parts = [render_arg(a, ref) for a in op.args]
    parts += [f"{k}={render_arg(v, ref)}" for k, v in op.kwargs.items()]
    return f"{op.call}({', '.join(parts)})"


def render_line(op: Op, produced: set[str]) -> str:
    """One op as a v1 replay line (``produced`` names are ``outputs[...]``)."""
    def ref(name: str) -> str:
        return f'outputs["{name}"]' if name in produced \
            else f'inputs["{name}"]'
    return f'outputs["{op.name}"] = {render_call(op, ref)}'


def render_script(ops) -> str:
    """A group's v1 ``replay_script`` attribute."""
    produced: set[str] = set()
    lines = []
    for op in ops:
        lines.append(render_line(op, produced))
        produced.add(op.name)
    return "\n".join(lines)
