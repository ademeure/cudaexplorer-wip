"""Stdlib compile support: cubin LRU, entry names (demangled for display only), toolkit
includes, and defines that keep IEEE-754 values."""
from __future__ import annotations

import collections
import glob as _glob
import math
import os
import re
import struct

# The section walk lives in rsi_core.elf_sections; compile code keeps importing it from here.
from rsi_core.elf_sections import iter_sections


_compile_cache = collections.OrderedDict()
_COMPILE_CACHE_MAX = 128


def _cache_put(key, value):
    _compile_cache[key] = value
    if len(_compile_cache) > _COMPILE_CACHE_MAX:
        _compile_cache.popitem(last=False)


# Only known CUDA attributes: a kernel may be named __foo__.
_KERNEL_ATTR_RE = re.compile(
    r'\s*(?:__launch_bounds__|__maxnreg__|__cluster_dims__'
    r'|__attribute__)\s*\(')


def _skip_kernel_attrs(source, pos):
    """Skip balanced known attributes; unbalanced input leaves pos unchanged."""
    while True:
        m = _KERNEL_ATTR_RE.match(source, pos)
        if not m:
            return pos
        depth, i = 0, m.end() - 1
        while i < len(source):
            if source[i] == "(":
                depth += 1
            elif source[i] == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        if i >= len(source):
            return pos
        pos = i + 1


def _detect_func_name(source):
    """The entry kernel's name, or None: ``extern "C"`` definitions first, then the first one."""
    for pat in (r'extern\s+"C"\s+__global__\s+void\b',
                r'__global__\s+void\b'):
        for m in re.finditer(pat, source):
            name = re.match(r'\s*(\w+)',
                            source[_skip_kernel_attrs(source, m.end()):])
            if name:
                return name.group(1)
    return None


def _cubin_entry_names(data):
    """Kernel .text section names; malformed ELF yields no entries."""
    return [name[6:] for name, _base, _off, _size in iter_sections(data)
            if name.startswith('.text.')]


_MANGLED_BUILTIN = {
    "v": "void", "b": "bool", "c": "char", "a": "signed char", "h": "unsigned char",
    "s": "short", "t": "unsigned short", "i": "int", "j": "unsigned int",
    "l": "long", "m": "unsigned long", "x": "long long", "y": "unsigned long long",
    "f": "float", "d": "double",
}
# Integer literal suffixes by mangled type; others show as a cast, so
# ``(char)4`` never reads ``4``.
_LITERAL_SUFFIX = {"i": "", "j": "u", "l": "l", "m": "ul", "x": "ll", "y": "ull"}


def _mangled_source_name(sym, i):
    """<length><identifier> at ``sym[i]`` -> (identifier, next index), or None."""
    m = re.match(r"(\d+)", sym[i:])
    if not m:
        return None
    n = int(m.group(1))
    start = i + len(m.group(1))
    if n <= 0 or start + n > len(sym):
        return None
    ident = sym[start:start + n]
    if ident.startswith("_GLOBAL__N"):
        ident = "(anonymous namespace)"
    return ident, start + n


def _mangled_template_args(sym, i):
    """Read supported I...E builtin/class/integer arguments, else return None."""
    if sym[i:i + 1] != "I":
        return None
    i += 1
    args = []
    while i < len(sym) and sym[i] != "E":
        c = sym[i]
        if c == "L":
            m = re.match(r"L([bcahstijlmxy])(n?)(\d+)E", sym[i:])
            if not m:
                return None
            kind, neg, digits = m.groups()
            value = ("-" if neg else "") + digits
            if kind == "b":
                args.append("true" if digits != "0" else "false")
            elif kind in _LITERAL_SUFFIX:
                args.append(value + _LITERAL_SUFFIX[kind])
            else:
                args.append(f"({_MANGLED_BUILTIN[kind]}){value}")
            i += len(m.group(0))
        elif c in _MANGLED_BUILTIN:
            args.append(_MANGLED_BUILTIN[c])
            i += 1
        elif c.isdigit():
            got = _mangled_source_name(sym, i)
            if got is None:
                return None
            args.append(got[0])
            i = got[1]
        else:
            return None
    if i >= len(sym):
        return None
    return args, i + 1


# Longer symbols show bare, bounding the work on a hostile cubin (a 2 MB nested name).
_MANGLED_MAX = 1024


def mangled_kernel_name(sym):
    """A kernel symbol's C++ name for display: the template-id (``layernorm_fwd<128, 8>``) or
    the qualified name; None for extern "C", over-long or unreadable symbols."""
    if not isinstance(sym, str) or not sym.startswith("_Z") or len(sym) > _MANGLED_MAX:
        return None
    try:
        return _mangled_kernel_name(sym)
    except (ValueError, KeyError, IndexError):
        return None


def _mangled_kernel_name(sym):
    i = 2
    if sym[i:i + 1] == "L":                 # internal linkage
        i += 1
    parts = []
    nested = sym[i:i + 1] == "N"
    if nested:
        i += 1
        while i < len(sym) and sym[i] in "rVK":
            i += 1
    while i < len(sym) and (not parts or nested) and sym[i] not in "EI":
        got = _mangled_source_name(sym, i)
        if got is None:
            return None
        parts.append(got[0])
        i = got[1]
    if not parts:
        return None
    base = "::".join(parts)
    got = _mangled_template_args(sym, i) if sym[i:i + 1] == "I" else None
    return f"{base}<{', '.join(got[0])}>" if got else base


def kernel_name_hint(name, entries):
    """What a refusal of func_name ``name`` adds: the cubin's mangled entries with their C++
    names and how C++ kernels are named. Empty when every entry is extern "C". Display only."""
    mangled = sorted(e for e in entries if isinstance(e, str) and e.startswith("_Z"))
    if not mangled:
        return ""

    def show(e):
        cxx = mangled_kernel_name(e)
        return f"{e} ({cxx})" if cxx else e
    return ("Its C++ (mangled) entries: " + "; ".join(show(e) for e in mangled) + ". "
            + CXX_NAME_RULE)


# How a C++ kernel is named in func_names.
CXX_NAME_RULE = (
    "A kernel that is not extern \"C\" (a template, or one in a namespace) is "
    "named by its mangled symbol (_Z...), exactly as the cubin lists it; a "
    "template is in the cubin only once instantiated (template __global__ void "
    "k<128, 8>(...);), each instance under its own symbol. Pass that symbol, or "
    "declare the kernel extern \"C\" (for a template, an extern \"C\" wrapper "
    "kernel per instance).")


# Validate toolkit overrides before they reach -I as C strings.
_CUDA_HOME_MAX_LEN = 1024


def _validate_cuda_home(val):
    """A safe existing toolkit path, or None, so NVRTC reports the missing header."""
    if not isinstance(val, str):
        return None
    if not val:
        return None
    if len(val) > _CUDA_HOME_MAX_LEN:
        return None
    # Before isdir, which handles an embedded NUL inconsistently.
    for ch in val:
        if ch == "\x00" or (ord(ch) < 0x20) or ord(ch) == 0x7F:
            return None
    if not os.path.isdir(val):
        return None
    return val


def _cuda_include_opts(inc_dir):
    """Toolkit include options plus cccl, where CUDA 13 moved cuda/std (NVRTC does not add it)."""
    opts = [f"-I{inc_dir}"]
    cccl = os.path.join(inc_dir, "cccl")
    if os.path.isdir(cccl):
        opts.append(f"-I{cccl}")
    return opts


def _detect_cuda_include():
    """NVRTC's CUDA include options: under a toolkit epoch its root's headers alone
    (rsi_core.toolkit.cuda_home), else the first of /usr/local/cuda, the newest /usr/local/cuda-*,
    $CUDA_HOME and $CUDA_PATH that holds cuda_fp16.h."""
    from rsi_core import toolkit
    root = toolkit.cuda_home(lambda: None)
    if root is not None:
        inc = os.path.join(root, "include")
        return _cuda_include_opts(inc) if os.path.isfile(os.path.join(inc, "cuda_fp16.h")) else None
    for pattern in ["/usr/local/cuda/include",
                    "/usr/local/cuda-*/include"]:
        for path in sorted(_glob.glob(pattern), reverse=True):
            if os.path.isfile(os.path.join(path, "cuda_fp16.h")):
                return _cuda_include_opts(path)
    for env in ("CUDA_HOME", "CUDA_PATH"):
        raw = os.environ.get(env)
        val = _validate_cuda_home(raw)
        if val and os.path.isfile(
                os.path.join(val, "include", "cuda_fp16.h")):
            return _cuda_include_opts(os.path.join(val, "include"))
    return None


def _make_define_header(defines):
    """Define preamble keeping float precision."""
    if not defines:
        return ""
    lines = []
    for k, v in defines.items():
        lines.append(f"#define {k} {_format_define_value(v)}")
    return "\n".join(lines) + "\n"


def _format_define_value(v):
    """C99 hex floats keep IEEE-754 bits; float32-exact values get ``f``;
    nonfinite ones are bit casts."""
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, float):
        # As math_constants.h spells CUDART_INF_F: NVRTC has no <math.h> INFINITY or NAN.
        if math.isinf(v):
            return ("__int_as_float(0x7f800000)" if v > 0
                    else "__int_as_float(0xff800000)")
        if math.isnan(v):
            return "__int_as_float(0x7fffffff)"
        # Equality loses the sign of zero: keep the original bit.
        f32_bytes = struct.pack("f", v)
        f32_val = struct.unpack("f", f32_bytes)[0]
        if (f32_val == v and
                math.copysign(1.0, f32_val) == math.copysign(1.0, v)):
            return float.hex(v) + "f"
        return float.hex(v)
    if isinstance(v, int):
        if v > 0x7FFFFFFF or v < -0x80000000:
            return f"{v}LL"
        return str(v)
    return str(v)
